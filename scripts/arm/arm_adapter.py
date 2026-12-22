#!/usr/bin/env python
"""E0046: how many per-image parameters does E0044's shared ARM need, and which ones? On fixed
latents (as in E0044), the frozen shared ARM gets a small per-image adapter, fitted on the test
state's own symbols (in-sample, as E0044's finetune):

  gain        one amplitude per grid (n_grids, 10 for HOP): the ARM reads the grid's spatial
              context divided by e^a_g, and its mu and scale are multiplied by e^a_g (an image's
              latents may sit at another amplitude: the synthesis absorbs any gain). The IFCE's
              inputs (coarser grids) are left as they are.
  scale       one log-scale offset per grid
  mu          one mu offset per grid
  bias        every bias of the ARM and the IFCE (BitFit-like)
  head        the output layer and the stabiliser
  full        every parameter (E0044's finetune, at this script's steps and lr)
  Kinds combine with "+", e.g. gain+scale. cfg "kinds" lists them, each with its steps and lr.

Rows (one per test state and kind):
  n_adapter       per-image parameters
  d_latent_pct    latent bits vs the state's own ARM [%]
  d_total_pct     whole rate when only the adapter is sent, at cfg bits_per_param bits each,
                  instead of the ARM and IFCE: (bits + n_adapter*bpp - own - arm_param_bits)/total
  d_total_free_pct  the same with the adapter free

    python scripts/arm/arm_adapter.py configs/arm/E0046_arm-adapter.yaml
"""

import argparse
import copy
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from omegaconf import OmegaConf

from overfitted.config import load_config
from overfitted.paths import PROJECT_ROOT
from overfitted.utils.runs import start_run

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shared_arm import SharedArm, arm_inputs, bits_of, fit, workdirs  # noqa: E402


class Adapted(nn.Module):
    """A frozen SharedArm with a per-image adapter of the given kind."""

    def __init__(self, base: SharedArm, kind: str, n_grids: int):
        super().__init__()
        parts = set(kind.split("+"))
        unknown = parts - {"gain", "scale", "mu", "bias", "head", "full"}
        if unknown:
            raise ValueError(f"unknown adapter parts {sorted(unknown)} in {kind!r}")
        self.base = copy.deepcopy(base)
        for name, p in self.base.named_parameters():
            p.requires_grad_(
                "full" in parts
                or ("bias" in parts and name.endswith("bias"))
                or ("head" in parts and name.startswith(("out.", "stab.")))
            )

        def per_grid(on: bool):
            return nn.Parameter(torch.zeros(n_grids)) if on else None

        self.gain = per_grid("gain" in parts)
        self.dscale = per_grid("scale" in parts)
        self.dmu = per_grid("mu" in parts)

    def n_adapter(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, ctx, coarse, grid):
        log_gain = self.gain[grid] if self.gain is not None else None
        if log_gain is not None:
            ctx = ctx * torch.exp(-log_gain)[:, None]
        mu, scale = self.base(ctx, coarse, grid)
        if log_gain is not None:
            mu = mu * torch.exp(log_gain)
            scale = scale * torch.exp(log_gain)
        if self.dscale is not None:
            scale = scale * torch.exp(self.dscale[grid])
        if self.dmu is not None:
            mu = mu + self.dmu[grid]
        return mu, scale


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    c = OmegaConf.to_container(cfg, resolve=True)
    device = c.get("device", "cuda")
    torch.set_num_threads(int(c.get("threads", 8)))
    bpp = float(c.get("bits_per_param", 8.0))
    ck = torch.load(PROJECT_ROOT / c["shared_arm"], map_location="cpu", weights_only=False)
    spec, shape = ck["spec"], ck["shape"]
    base = SharedArm(
        shape["n_ctx"],
        shape["n_ifce_in"],
        shape["ifce_out"],
        int(spec["hidden"]),
        int(spec.get("layers", 2)),
        shape["n_grids"],
        bool(spec.get("grid_onehot", False)),
    )
    base.load_state_dict(ck["state_dict"])
    base.to(device).eval()
    test_dirs = workdirs(c["test_states"])
    print(f"{len(test_dirs)} test states, shared ARM {c['shared_arm']}", flush=True)
    run = start_run(c["exp_id"], c["name"], c, job_type="analysis", tags=["arm", "adapter"])
    rows = []
    for i, wd in enumerate(test_dirs):
        t0 = time.time()
        d = arm_inputs(wd)
        meta = d["meta"]
        own = float(d["own_bits"].sum())

        def row(kind: str, n_adapter: int, bits: float, meta=meta, own=own) -> dict:
            par, total = meta["arm_param_bits"], meta["total_bits"]
            return {
                "set": meta["set"],
                "stem": meta["stem"],
                "lmbda": meta["lmbda"],
                "kind": kind,
                "n_adapter": n_adapter,
                "bits": bits,
                "own_bits": own,
                "arm_param_bits": par,
                "total_bits": total,
                "d_latent_pct": 100 * (bits - own) / own,
                "d_total_pct": 100 * (bits + n_adapter * bpp - own - par) / total,
                "d_total_free_pct": 100 * (bits - own - par) / total,
            }

        shared_bits = float(bits_of(base, d, device).sum())
        rows.append(row("shared", 0, shared_bits))
        msg = [f"shared {rows[-1]['d_latent_pct']:+.2f}%"]
        for j, k in enumerate(c["kinds"]):
            torch.manual_seed(int(c["seed"]))
            m = Adapted(base, k["kind"], shape["n_grids"]).to(device)
            fit(m, d, int(k["steps"]), float(k["lr"]), int(c["batch"]), device, int(c["seed"]) + j)
            m.eval()
            bits = float(bits_of(m, d, device).sum())
            rows.append(row(k["kind"], m.n_adapter(), bits))
            r = rows[-1]
            msg.append(
                f"{k['kind']}({r['n_adapter']}) {r['d_latent_pct']:+.2f}%"
                f" ({r['d_total_pct']:+.2f}%)"
            )
        print(
            f"[{i + 1}/{len(test_dirs)}] {meta['stem']} lmbda-{meta['lmbda']:g}: "
            + ", ".join(msg)
            + f" {time.time() - t0:.0f}s",
            flush=True,
        )
        if run.wandb_run is not None:
            state_rows = rows[-1 - len(c["kinds"]) :]
            last = {f"d_latent/{r['kind']}": r["d_latent_pct"] for r in state_rows}
            run.wandb_run.log({"state": i, **last})
    df = pd.DataFrame(rows)
    out = run.out_dir / "rows.csv"
    df.to_csv(out, index=False)
    summary = (
        df.groupby(["kind", "lmbda"])[["n_adapter", "d_latent_pct", "d_total_pct"]].mean().round(3)
    )
    print(summary.to_string(), flush=True)
    if run.wandb_run is not None:
        import wandb

        run.wandb_run.log({"rows": wandb.Table(dataframe=df)})
    run.finish({"rows": str(out), "n_test": len(test_dirs)})


if __name__ == "__main__":
    main()
