#!/usr/bin/env python
"""H-N, training-free: how much does a non-local means filter on Cool-chic's decoded image help?

    python scripts/dd/nlm_headroom.py E0011 'outputs/E0001/kodak/*/lmbda-*'

For every finished encode (its decoded PNG and the original image), filter the decoded image with
non-local means (search window (2R+1)^2, patch (2P+1)^2, weight exp(-d / h^2), d = mean squared
RGB patch difference summed over channels) for a sweep of h and record the PSNR change. The best h
of an image is an oracle choice of one scalar (its rate is negligible). A decoder-side non-local
mechanism that is not trained end to end can be no better than this filter family: a large gain
here would motivate H-N (non-local borrowing in the synthesis), a small one says the decoded image
has little non-local redundancy left that a simple filter can exploit.
Writes outputs/<exp_id>/<name>/nlm.csv (one row per state and (R, P, h)) and logs it to wandb.
"""

import argparse
import glob
import math
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
import wandb
from omegaconf import OmegaConf

from overfitted.data import load_image
from overfitted.utils.runs import start_run

HS = [0.005, 0.01, 0.015, 0.02, 0.03, 0.05]
WINDOWS = [(7, 2), (10, 3), (15, 3)]


@torch.no_grad()
def nlm(y: torch.Tensor, radius: int, patch: int, hs: list[float]) -> list[torch.Tensor]:
    """Non-local means of y [1, 3, H, W] for several h at once (one pass over the offsets)."""
    _, _, h, w = y.shape
    m = radius + patch
    yp = F.pad(y, (m, m, m, m), mode="reflect")
    center = yp[..., radius : radius + h + 2 * patch, radius : radius + w + 2 * patch]
    num = [torch.zeros_like(y) for _ in hs]
    den = [torch.zeros(1, 1, h, w, device=y.device) for _ in hs]
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            sh = yp[
                ...,
                radius + dy : radius + dy + h + 2 * patch,
                radius + dx : radius + dx + w + 2 * patch,
            ]
            d = F.avg_pool2d(((center - sh) ** 2).sum(1, keepdim=True), 2 * patch + 1, stride=1)
            q = sh[..., patch : patch + h, patch : patch + w]
            for i, hh in enumerate(hs):
                wgt = torch.exp(-d / (hh * hh))
                num[i] += wgt * q
                den[i] += wgt
    return [n / d for n, d in zip(num, den, strict=True)]


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    return -10.0 * math.log10(float(((a - b) ** 2).mean()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("exp_id")
    ap.add_argument("states", nargs="+", help="glob(s) of finished cc_encode workdirs")
    ap.add_argument("--name", default="nlm-kodak")
    ap.add_argument("--max_gb", type=float, default=1.0)
    args = ap.parse_args()
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, args.max_gb * 2**30 / total))
    paths = sorted({p for g in args.states for p in glob.glob(g)})
    paths = [p for p in paths if glob.glob(f"{p}/*results_decoder.tsv")]
    cfg = {**vars(args), "hs": HS, "windows": WINDOWS, "n_states": len(paths)}
    run = start_run(args.exp_id, args.name, cfg, job_type="analysis", tags=["nlm", "H-N"])
    rows = []
    for wd in paths:
        image = OmegaConf.load(Path(wd) / "config.yaml").image
        dec = glob.glob(f"{wd}/*-decoded-*.png")[0]
        x = load_image(image, "cuda")
        y = load_image(dec, "cuda")
        base = psnr(x, y)
        parts = Path(wd).parts
        for r, p in WINDOWS:
            for hh, out in zip(HS, nlm(y, r, p, HS), strict=True):
                rows.append(
                    {
                        "stem": parts[-2],
                        "lmbda": float(parts[-1].split("-", 1)[1]),
                        "radius": r,
                        "patch": p,
                        "h": hh,
                        "psnr_dec": base,
                        "dpsnr": psnr(x, out.clamp(0, 1)) - base,
                    }
                )
        mine = rows[-len(WINDOWS) * len(HS) :]
        best = max(mine, key=lambda rw: rw["dpsnr"])
        print(
            f"{parts[-2]} {parts[-1]} psnr {base:.2f} best {best['dpsnr']:+.3f} dB "
            f"(R{best['radius']} P{best['patch']} h{best['h']})",
            flush=True,
        )
    df = pd.DataFrame(rows)
    df.to_csv(run.out_dir / "nlm.csv", index=False)
    best = df.loc[df.groupby(["stem", "lmbda"]).dpsnr.idxmax()]
    run.wandb_run.log({"nlm": wandb.Table(dataframe=df), "best": wandb.Table(dataframe=best)})
    run.finish(
        {"mean_best_dpsnr": float(best.dpsnr.mean()), "max_best_dpsnr": float(best.dpsnr.max())}
    )
    print(best.groupby("lmbda").dpsnr.describe().round(3), flush=True)


if __name__ == "__main__":
    main()
