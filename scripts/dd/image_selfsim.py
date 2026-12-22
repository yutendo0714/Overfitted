#!/usr/bin/env python
"""Approximate non-local self-similarity of natural images (pixel domain).

For every textured BxB block on a B-grid, search the best match among earlier blocks (top-left
corner earlier in raster order, on a stride-S lattice, |dy|, |dx| <= radius, no overlap with the
target) and record the relative error
    rel = ||target - match||^2 / ||target - mean(target)||^2
(0 = exact copy, 1 = no better than a flat block). Per image and measure: the share of textured
blocks with rel below 0.05 / 0.1 / 0.2 / 0.3 and the median rel. It characterises how much
non-local redundancy a causal dictionary could find in the image, independently of any codec.

Measures (MEASURES):
  g16  RGB, 16x16 blocks, stride 4, whole image: repetition of any content, smooth areas included
  l16  same within 64 px
  d8   details only (RGB minus a Gaussian blur, sigma 2), 8x8 blocks, stride 1, within 32 px:
       repetition of fine structure at the scale of the latent DD search (radius 32 at y0)

    python scripts/dd/image_selfsim.py E0009 kodak clic2020-pro-valid --measures g16 d8

writes outputs/<exp_id>/<name>/image_selfsim.csv (one row per image, columns <measure>_*) and
logs the table to wandb (job_type analysis).
"""

import argparse
import math

import pandas as pd
import torch
import torch.nn.functional as F
import wandb

from overfitted.data import list_images, load_image
from overfitted.utils.runs import start_run

MEASURES = {
    "g16": {"highpass": 0.0, "block": 16, "stride": 4, "radius": 0, "min_std": 8.0},
    "l16": {"highpass": 0.0, "block": 16, "stride": 4, "radius": 64, "min_std": 8.0},
    "d8": {"highpass": 2.0, "block": 8, "stride": 1, "radius": 32, "min_std": 4.0},
}


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur of [N, C, H, W] with reflect padding."""
    r = math.ceil(3 * sigma)
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-(t**2) / (2 * sigma**2))
    k = k / k.sum()
    c = x.shape[1]
    x = F.pad(x, (r, r, r, r), mode="reflect")
    x = F.conv2d(x, k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(x, k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)


@torch.no_grad()
def selfsim(
    img: torch.Tensor,
    block: int,
    stride: int,
    radius: int,
    min_std: float,
    highpass: float = 0.0,
) -> dict:
    """img: [1, 3, H, W] in [0, 1]. Textured: luma std of the filtered block >= min_std."""
    x = img * 255.0
    if highpass > 0:
        x = x - gaussian_blur(x, highpass)
    x = x[0]
    _, h, w = x.shape
    radius = radius if radius > 0 else max(h, w)
    luma = 0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2]
    nyt, nxt = h // block, w // block
    ncx = (w - block) // stride + 1
    # bound the unfolded candidates of one chunk to ~128 MB, whatever the image size
    rows_per_chunk = max(1, int(128 * 2**20 // (ncx * 3 * block * block * 4)))
    ar = {"device": x.device, "dtype": torch.int32}
    tx = torch.arange(nxt, **ar) * block
    rels, textured = [], []
    # one row of target blocks at a time: its candidates are the lattice rows that can be causal
    # and near, unfolded from a band of the image (memory ~ band, not the whole image)
    for by in range(nyt):
        ty = by * block
        tgt = F.unfold(x[None, :, ty : ty + block, : nxt * block], block, stride=block)[0].T
        lum = F.unfold(luma[None, None, ty : ty + block, : nxt * block], block, stride=block)[0]
        textured.append(lum.T.std(1) >= min_std)
        energy = ((tgt - tgt.mean(1, keepdim=True)) ** 2).sum(1).clamp_min(1e-6)
        tsq = (tgt**2).sum(1, keepdim=True)
        best = torch.full((nxt,), float("inf"), device=x.device)
        # candidate lattice rows that can be causal and near, in chunks of `rows_per_chunk` rows
        k_lo = math.ceil(max(0, ty - radius) / stride)
        k_hi = ty // stride + 1  # top-left rows k * stride <= ty
        for k0 in range(k_lo, k_hi, rows_per_chunk):
            k1 = min(k0 + rows_per_chunk, k_hi)
            band = x[None, :, k0 * stride : (k1 - 1) * stride + block]
            if band.shape[2] < block:
                continue
            cand = F.unfold(band, block, stride=stride)[0].T  # lattice rows k0 .. k1 - 1
            ncy = (band.shape[2] - block) // stride + 1
            cy = ((k0 + torch.arange(ncy, **ar)) * stride).repeat_interleave(ncx)
            cx = (torch.arange(ncx, **ar) * stride).repeat(ncy)
            d2 = tsq + (cand**2).sum(1)[None] - 2 * tgt @ cand.T
            dy = cy[None] - ty
            dx = cx[None] - tx[:, None]
            causal = (dy < 0) | ((dy == 0) & (dx < 0))
            no_overlap = (dy.abs() >= block) | (dx.abs() >= block)
            near = (dy.abs() <= radius) & (dx.abs() <= radius)
            d2 = d2.masked_fill(~(causal & no_overlap & near), float("inf"))
            best = torch.minimum(best, d2.min(1).values)
        rels.append(best.clamp_min(0) / energy)
    rel, tex = torch.cat(rels), torch.cat(textured)
    r = rel[tex & torch.isfinite(rel)]
    out = {"h": h, "w": w, "n_blocks": len(rel), "textured_share": float(tex.float().mean())}
    for t in (0.05, 0.1, 0.2, 0.3):
        out[f"share_rel_lt_{t}"] = float((r < t).float().mean()) if len(r) else float("nan")
    out["median_rel"] = float(r.median()) if len(r) else float("nan")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("exp_id")
    ap.add_argument("sets", nargs="+")
    ap.add_argument("--name", default="image-selfsim")
    ap.add_argument("--measures", nargs="+", default=list(MEASURES), choices=list(MEASURES))
    ap.add_argument("--max_gb", type=float, default=1.5, help="cap of this process's GPU memory")
    args = ap.parse_args()
    # the GPU is shared with training jobs: fail here rather than starve them
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, args.max_gb * 2**30 / total))
    cfg = {**vars(args), "measure_defs": {m: MEASURES[m] for m in args.measures}}
    run = start_run(args.exp_id, args.name, cfg, job_type="analysis", tags=["selfsim"])
    rows = []
    for name in args.sets:
        for path in list_images(name):
            img = load_image(path, "cuda")
            row = {"set": name, "stem": path.stem}
            for m in args.measures:
                out = selfsim(img, **MEASURES[m])
                row["h"], row["w"] = out.pop("h"), out.pop("w")
                row.update({f"{m}_{k}": v for k, v in out.items()})
            rows.append(row)
            stats = " ".join(
                f"{m}: rel<0.3 {row[f'{m}_share_rel_lt_0.3']:.3f} med {row[f'{m}_median_rel']:.3f}"
                for m in args.measures
            )
            print(f"{name:>20} {path.stem:>32} {row['w']}x{row['h']} {stats}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(run.out_dir / "image_selfsim.csv", index=False)
    run.wandb_run.log({"images": wandb.Table(dataframe=df)})
    summary = {}
    cols = [c for c in df.columns if c.split("_")[0] in args.measures]
    for name, g in df.groupby("set"):
        for c in cols:
            summary[f"{name}/{c}_median"] = float(g[c].median())
    run.finish(summary)
    print(df.groupby("set")[cols].median().T, flush=True)
    print(f"wrote {run.out_dir}", flush=True)


if __name__ == "__main__":
    main()
