#!/usr/bin/env python
"""Shared post-filter for Cool-chic's decoded images (E0042): a small residual CNN trained across
images on (decoded, original) pairs, fixed in the decoder (nothing sent) and applied after the
synthesis. The latents are fixed: the encodes are not redone with the filter in the loop.

    python scripts/postfilter/shared_filter.py configs/postfilter/E0042_shared-filter.yaml [k=v ...]

Config:
  exp_id, name, seed, threads
  train, test   lists of {set, states}: `set` an image set of overfitted.data (the originals),
                `states` a glob (or a list of globs) of Cool-chic workdirs (outputs/...) holding
                0000-decoded-<stem>.png
  filters       list of {name, hidden: [channels per hidden layer], k (kernel size)}
  steps, batch, patch, lr   training of the shared filters (Adam, cosine decay, MSE in [0, 1])
  oracle        names of the filters also fitted on each test image alone (oracle_steps): what a
                filter of that size could remove if it were sent (an upper bound, its rate not
                counted)
Writes outputs/<exp_id>/<name>/rows.csv, one row per (filter, kind, test image): psnr_in (the
decoded image), psnr_out (filtered, rounded to 8 bits) and d_psnr; kind is shared or oracle.
"""

import argparse
import glob
import math
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from overfitted.config import load_config
from overfitted.data import list_images, load_image
from overfitted.metrics.distortion import psnr, to_8bit
from overfitted.paths import PROJECT_ROOT
from overfitted.utils.runs import start_run


class ResidualFilter(nn.Module):
    """x + f(x), f a stack of k x k convolutions with ReLU; starts at the identity."""

    def __init__(self, hidden: list[int], k: int) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        c = 3
        for h in hidden:
            layers += [nn.Conv2d(c, h, k, padding=k // 2, padding_mode="replicate"), nn.ReLU()]
            c = h
        layers.append(nn.Conv2d(c, 3, k, padding=k // 2, padding_mode="replicate"))
        self.net = nn.Sequential(*layers)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)

    def macs_per_pixel(self) -> int:
        return sum(m.weight.numel() for m in self.net if isinstance(m, nn.Conv2d))


def pairs(groups: list[dict]) -> list[tuple[str, torch.Tensor, torch.Tensor]]:
    """(stem, decoded, original) for every workdir of the groups, [1, 3, H, W] in [0, 1]."""
    out = []
    for g in groups:
        originals = {p.stem: p for p in list_images(g["set"])}
        globs = [g["states"]] if isinstance(g["states"], str) else g["states"]
        dirs = []
        for pattern in globs:
            found = sorted(glob.glob(str(PROJECT_ROOT / pattern)))
            if not found:
                raise FileNotFoundError(f"no workdir matches {pattern}")
            dirs += found
        for wd in dirs:
            stem = Path(wd).parent.name
            dec = Path(wd) / f"0000-decoded-{stem}.png"
            if not dec.exists():
                raise FileNotFoundError(dec)
            x, y = load_image(dec), load_image(originals[stem])
            if x.shape != y.shape:
                raise ValueError(f"{stem}: decoded {tuple(x.shape)} vs original {tuple(y.shape)}")
            out.append((stem, x, y))
    return out


def sample(data: list, batch: int, patch: int, gen: torch.Generator) -> tuple:
    xs, ys = [], []
    for _ in range(batch):
        _, x, y = data[int(torch.randint(len(data), (1,), generator=gen))]
        h, w = x.shape[-2:]
        i = int(torch.randint(h - patch + 1, (1,), generator=gen))
        j = int(torch.randint(w - patch + 1, (1,), generator=gen))
        xs.append(x[..., i : i + patch, j : j + patch])
        ys.append(y[..., i : i + patch, j : j + patch])
    return torch.cat(xs), torch.cat(ys)


def fit(model: ResidualFilter, data: list, steps: int, c: dict, seed: int, log=None) -> float:
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=c["lr"])
    loss = torch.tensor(0.0)
    for step in range(steps):
        lr = c["lr"] * 0.5 * (1 + math.cos(math.pi * step / steps))
        for group in opt.param_groups:
            group["lr"] = lr
        x, y = sample(data, c["batch"], c["patch"], gen)
        loss = F.mse_loss(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if log is not None and (step % 250 == 0 or step == steps - 1):
            log(step, float(loss))
    return float(loss)


@torch.no_grad()
def evaluate(model: ResidualFilter, x: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    return float(psnr(x, y)), float(psnr(to_8bit(model(x)), y))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    from omegaconf import OmegaConf

    c = OmegaConf.to_container(load_config(args.config, args.overrides), resolve=True)
    torch.set_num_threads(int(c.get("threads", 8)))
    torch.manual_seed(int(c["seed"]))
    train, test = pairs(c["train"]), pairs(c["test"])
    overlap = {s for s, _, _ in train} & {s for s, _, _ in test}
    if overlap:
        raise ValueError(f"images in both the training and the test pairs: {sorted(overlap)}")
    print(f"{len(train)} training pairs, {len(test)} test pairs", flush=True)
    run = start_run(c["exp_id"], c["name"], c, job_type="analysis", tags=["postfilter"])
    rows = []
    for spec in c["filters"]:
        model = ResidualFilter(spec["hidden"], spec["k"])
        t0 = time.time()

        def log(step: int, loss: float, name: str = spec["name"]) -> None:
            run.log({f"train/{name}/mse": loss, f"train/{name}/step": step})

        fit(model, train, int(c["steps"]), c, int(c["seed"]), log)
        macs = model.macs_per_pixel()
        print(f"{spec['name']}: {macs} MAC/px, trained in {time.time() - t0:.0f}s", flush=True)
        for stem, x, y in test:
            p_in, p_out = evaluate(model, x, y)
            rows.append(
                {
                    "filter": spec["name"],
                    "kind": "shared",
                    "stem": stem,
                    "macs": macs,
                    "psnr_in": p_in,
                    "psnr_out": p_out,
                    "d_psnr": p_out - p_in,
                }
            )
            print(f"  {stem:>20} {p_in:.3f} -> {p_out:.3f} ({p_out - p_in:+.4f} dB)", flush=True)
        if spec["name"] in (c.get("oracle") or []):
            for stem, x, y in test:
                own = ResidualFilter(spec["hidden"], spec["k"])
                fit(own, [(stem, x, y)], int(c["oracle_steps"]), c, int(c["seed"]))
                p_in, p_out = evaluate(own, x, y)
                rows.append(
                    {
                        "filter": spec["name"],
                        "kind": "oracle",
                        "stem": stem,
                        "macs": macs,
                        "psnr_in": p_in,
                        "psnr_out": p_out,
                        "d_psnr": p_out - p_in,
                    }
                )
                print(f"  oracle {stem:>13} {p_out - p_in:+.4f} dB", flush=True)
        pd.DataFrame(rows).to_csv(run.out_dir / "rows.csv", index=False)
    df = pd.DataFrame(rows)
    table = df.pivot_table(index="stem", columns=["filter", "kind"], values="d_psnr")
    print(table.round(4).to_string(), flush=True)
    run.finish(
        {
            f"{f}/{k}/mean_d_psnr": v
            for (f, k), v in df.groupby(["filter", "kind"])["d_psnr"].mean().items()
        }
    )


if __name__ == "__main__":
    main()
