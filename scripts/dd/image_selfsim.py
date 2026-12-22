#!/usr/bin/env python
"""Approximate non-local self-similarity of natural images (pixel domain).

For every textured BxB block on a B-grid (luma std >= --min_std), search the best match among
earlier blocks (raster order of their top-left corner, on a stride-S lattice, offsets within
--radius, no overlap with the target) and record the relative error
    rel = ||target - match||^2 / ||target - mean(target)||^2
(0 = exact copy, 1 = no better than a flat block). Per image: the share of textured blocks with
rel below 0.05 / 0.1 / 0.2 / 0.3 and the median rel. It characterises how much non-local
redundancy a causal dictionary could find in the image, independently of any codec.

    python scripts/dd/image_selfsim.py E0009 kodak clic2020-pro-valid --radii 64 0

writes outputs/<exp_id>/<name>/image_selfsim.csv (one row per image, columns r<radius>_*) and logs
the table to wandb (job_type analysis).
"""

import argparse

import pandas as pd
import torch
import wandb

from overfitted.data import list_images, load_image
from overfitted.utils.runs import start_run


@torch.no_grad()
def selfsim(img: torch.Tensor, block: int, stride: int, radius: int, min_std: float) -> dict:
    x = img[0] * 255.0  # [3, H, W]
    _, h, w = x.shape
    luma = 0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2]
    # candidate lattice: every stride-th top-left corner
    cand = torch.nn.functional.unfold(x[None], block, stride=stride)[0].T  # [Nc, 3B^2]
    nyc = (h - block) // stride + 1
    nxc = (w - block) // stride + 1
    ar = {"device": x.device, "dtype": torch.int32}
    cy = (torch.arange(nyc, **ar) * stride).repeat_interleave(nxc)
    cx = (torch.arange(nxc, **ar) * stride).repeat(nyc)
    # targets: the block grid
    tgt = torch.nn.functional.unfold(x[None], block, stride=block)[0].T  # [Nt, 3B^2]
    nyt, nxt = (h - block) // block + 1, (w - block) // block + 1
    ty = (torch.arange(nyt, **ar) * block).repeat_interleave(nxt)
    tx = (torch.arange(nxt, **ar) * block).repeat(nyt)
    lum_t = torch.nn.functional.unfold(luma[None, None], block, stride=block)[0].T
    textured = lum_t.std(1) >= min_std
    energy = ((tgt - tgt.mean(1, keepdim=True)) ** 2).sum(1).clamp_min(1e-6)
    rel = torch.full((len(tgt),), float("inf"), device=x.device)
    cand_sq = (cand**2).sum(1)
    radius = radius if radius > 0 else max(h, w)
    for s in range(0, len(tgt), 64):
        sl = slice(s, s + 64)
        # candidates are in raster order: the rows that can be causal and near for some target
        # of the chunk are one contiguous range (a view, no copy)
        lo = int(torch.searchsorted(cy, int(ty[sl].min()) - radius))
        hi = int(torch.searchsorted(cy, int(ty[sl].max()), right=True))
        c = slice(lo, hi)
        d2 = (tgt[sl] ** 2).sum(1, keepdim=True) + cand_sq[c][None] - 2 * tgt[sl] @ cand[c].T
        dy = cy[c][None] - ty[sl, None]
        dx = cx[c][None] - tx[sl, None]
        causal = (dy < 0) | ((dy == 0) & (dx < 0))
        no_overlap = (dy.abs() >= block) | (dx.abs() >= block)
        near = (dy.abs() <= radius) & (dx.abs() <= radius)
        d2 = d2.masked_fill(~(causal & no_overlap & near), float("inf"))
        rel[sl] = d2.min(1).values.clamp_min(0) / energy[sl]
    r = rel[textured & torch.isfinite(rel)]
    out = {"h": h, "w": w, "n_blocks": len(tgt), "textured_share": float(textured.float().mean())}
    for t in (0.05, 0.1, 0.2, 0.3):
        out[f"share_rel_lt_{t}"] = float((r < t).float().mean()) if len(r) else float("nan")
    out["median_rel"] = float(r.median()) if len(r) else float("nan")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("exp_id")
    ap.add_argument("sets", nargs="+")
    ap.add_argument("--name", default="image-selfsim")
    ap.add_argument("--block", type=int, default=16)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument(
        "--radii",
        type=int,
        nargs="+",
        default=[64, 0],
        help="max |dy|, |dx| of a match [px]; <= 0: whole image",
    )
    ap.add_argument("--min_std", type=float, default=8.0, help="textured block: luma std >= this")
    ap.add_argument("--max_gb", type=float, default=1.5, help="cap of this process's GPU memory")
    args = ap.parse_args()
    # the GPU is shared with training jobs: fail here rather than starve them
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, args.max_gb * 2**30 / total))
    run = start_run(args.exp_id, args.name, vars(args), job_type="analysis", tags=["selfsim"])
    rows = []
    for name in args.sets:
        for path in list_images(name):
            img = load_image(path, "cuda")
            row = {"set": name, "stem": path.stem}
            for r in args.radii:
                out = selfsim(img, args.block, args.stride, r, args.min_std)
                for k in ("h", "w", "n_blocks", "textured_share"):
                    row[k] = out.pop(k)
                row.update({f"r{r}_{k}": v for k, v in out.items()})
            rows.append(row)
            last = {k[len(f"r{args.radii[-1]}_") :]: v for k, v in row.items()}
            print(
                f"{name:>20} {path.stem:>32} {row['w']}x{row['h']} textured "
                f"{row['textured_share']:.2f} r{args.radii[-1]} "
                f"rel<0.1 {last['share_rel_lt_0.1']:.3f} rel<0.3 {last['share_rel_lt_0.3']:.3f} "
                f"median {last['median_rel']:.3f}",
                flush=True,
            )
    df = pd.DataFrame(rows)
    df.to_csv(run.out_dir / "image_selfsim.csv", index=False)
    run.wandb_run.log({"images": wandb.Table(dataframe=df)})
    summary = {}
    for name, g in df.groupby("set"):
        for c in g.columns:
            if c.startswith("r") and "_" in c:
                summary[f"{name}/{c}_median"] = float(g[c].median())
    run.finish(summary)
    print(df.groupby("set")[[c for c in df.columns if c.startswith("r")]].median().T, flush=True)
    print(f"wrote {run.out_dir}", flush=True)


if __name__ == "__main__":
    main()
