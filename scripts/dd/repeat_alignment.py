#!/usr/bin/env python
"""Do exact pixel repeats become latent repeats? (E0007, hypothesis H-S4)

Cool-chic's synthesis input at a pixel is [y0, up(y1), ..., up(y6)]: the coarse grids are
upsampled from a fixed lattice, so the representation is not shift-equivariant. Two identical
image regions at offset d can only get identical latents if d is aligned with the coarse
lattices. For every state this script finds exact repeats of non-flat BxB pixel blocks (the
target block on a B-grid, the source anywhere earlier in raster order), and measures, per grid
y_k whose lattice the offset respects (d divisible by 2^k), the share of identical quantized
latents between the two blocks, grouped by the alignment of d (largest a with 2^a | dy, dx).

    python scripts/dd/repeat_alignment.py 'outputs/E0007/mlscid/*/lmbda-*' \
        --out outputs/E0007/analysis/repeat_alignment.csv
"""

import argparse
import csv
import glob
import re
from collections import defaultdict
from pathlib import Path

import torch

from overfitted.coolchic.state import extract_state
from overfitted.data import load_image


def find_repeats(img: torch.Tensor, block: int) -> list[tuple[int, int, int, int]]:
    """(ty, tx, sy, sx): target block on the block grid, earliest identical source block."""
    x = (img[0] * 255).round().double()
    _, h, w = x.shape
    cols = torch.nn.functional.unfold(x[None], block)[0].T  # [(h-B+1)(w-B+1), 3B^2]
    gen = torch.Generator(device="cpu").manual_seed(0)
    proj = torch.randn(cols.shape[1], 2, dtype=torch.float64, generator=gen).to(x.device)
    hsh = cols @ proj
    key = torch.round(hsh[:, 0] * 1e3) * 1e7 + torch.round(hsh[:, 1] * 1e3)
    n = cols.shape[0]
    wo = w - block + 1
    pos = torch.arange(n, device=x.device)
    uniq, inv = torch.unique(key, return_inverse=True)
    first = torch.full((len(uniq),), n, device=x.device, dtype=torch.long)
    first = first.scatter_reduce(0, inv, pos, "amin")
    flat = cols.std(1) == 0
    out = []
    for ty in range(0, h - block + 1, block):
        for tx in range(0, w - block + 1, block):
            t = ty * wo + tx
            src = int(first[inv[t]])
            if src < t and not bool(flat[t]):
                out.append((ty, tx, src // wo, src % wo))
    return out


def alignment(dy: int, dx: int, max_a: int = 6) -> int:
    a = 0
    while a < max_a and dy % (2 ** (a + 1)) == 0 and dx % (2 ** (a + 1)) == 0:
        a += 1
    return a


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("states", nargs="+")
    ap.add_argument("--block", type=int, default=16)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    device = "cuda"
    rows = []
    paths = sorted({p for g in args.states for p in glob.glob(g)})
    paths = [p for p in paths if glob.glob(f"{p}/*results_decoder.tsv")]
    for path in paths:
        st = extract_state(Path(path))
        param = (Path(path) / "0000-param.txt").read_text()
        image = re.search(r"\binput='([^']+)'", param).group(1)
        img = load_image(image, device)
        reps = find_repeats(img, args.block)
        # per alignment class a and grid k: identical latents / compared latents
        acc: dict[tuple[int, str], list[int]] = defaultdict(lambda: [0, 0])
        n_pairs: dict[int, int] = defaultdict(int)
        for ty, tx, sy, sx in reps:
            dy, dx = ty - sy, tx - sx
            a = alignment(dy, dx)
            n_pairs[a] += 1
            for g in st.grids:
                if g.is_hyper:
                    continue
                f = 2**g.downsampling
                if dy % f or dx % f or args.block < f:
                    continue  # this grid's lattice is not respected by the offset
                y = torch.as_tensor(g.y, device=device)
                b = args.block // f
                t_blk = y[ty // f : ty // f + b, tx // f : tx // f + b]
                s_blk = y[sy // f : sy // f + b, sx // f : sx // f + b]
                same = int((t_blk == s_blk).sum())
                acc[(a, g.name)][0] += same
                acc[(a, g.name)][1] += t_blk.numel()
        parts = Path(path).parts
        for (a, gname), (same, tot) in sorted(acc.items()):
            rows.append(
                {
                    "set": parts[-3],
                    "stem": parts[-2],
                    "lmbda_tag": parts[-1],
                    "align": a,
                    "grid": gname,
                    "n_pairs": n_pairs[a],
                    "identical_share": same / tot if tot else float("nan"),
                    "n_latents": tot,
                }
            )
        msg = " ".join(
            f"a{a}:{n_pairs[a]}/y0={acc[(a, 'y0')][0] / max(acc[(a, 'y0')][1], 1):.2f}"
            for a in sorted(n_pairs)
        )
        print(f"{parts[-2]:>10} {parts[-1]:>12} repeats={len(reps)} {msg}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "set",
                "stem",
                "lmbda_tag",
                "align",
                "grid",
                "n_pairs",
                "identical_share",
                "n_latents",
            ],
        )
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
