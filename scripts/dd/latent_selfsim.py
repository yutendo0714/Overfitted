#!/usr/bin/env python
"""How self-similar are Cool-chic's quantized latents?

For every state (finished cc_encode workdir) and grid, compare on the non-zero symbols:
  arm_top1      round(mu) == y (the ARM's own best guess)
  <rule>_top1   the first candidate of a causal rule equals y (search: best key match)
  <rule>_anyk   one of the k candidates equals y (an oracle choice; upper bound of a copy)
and, on the non-zero symbols the ARM gets wrong (round(mu) != y: where the bits are),
  <rule>_top1_armwrong / <rule>_anyk_armwrong
which is what a dictionary can add to the ARM (compare with the random-candidate rule), plus
the exact repeat rate of 3x3 latent patches (not all zero) at an earlier causal position within
the search radius. If pixel-domain repeats survive into the latents, the search rules
should beat the ARM on the non-zero symbols of self-similar images (e.g. to stratify natural
images by their latent self-similarity).

    python scripts/dd/latent_selfsim.py 'outputs/E0001/kodak/*/lmbda-*' \
        --out outputs/<exp_id>/analysis/latent_selfsim.csv
"""

import argparse
import csv
import glob
from pathlib import Path

import torch

from overfitted.coolchic.state import extract_state
from overfitted.dd.causal import Gatherer, causal_offsets
from overfitted.dd.headroom import gather_candidates, prepare

RULES = [
    {"name": "left", "kind": "window", "radius": 1, "k": 1},
    {"name": "rand8-r32", "kind": "random", "radius": 32, "k": 8},
    {"name": "tmpl-r32", "kind": "search", "key": "tmpl", "radius": 32, "k": 8},
    {"name": "coarse+tmpl-r32", "kind": "search", "key": "coarse+tmpl", "radius": 32, "k": 8},
]


def patch_repeat_rate(t: torch.Tensor, radius: int = 32) -> float:
    """Share of non-zero 3x3 patches with an identical patch at an earlier causal position."""
    h, w = t.shape
    if h < 3 or w < 3:
        return float("nan")
    patches = torch.nn.functional.unfold(t[None, None].float(), 3)[0].T.view(h - 2, w - 2, 9)
    nz = patches.abs().sum(-1) > 0
    offs = causal_offsets(w - 2, radius)
    g = Gatherer((h - 2, w - 2), offs, t.device)
    hit = torch.zeros(h - 2, w - 2, dtype=torch.bool, device=t.device)
    flat = torch.nn.functional.pad(patches.permute(2, 0, 1), (g.r, g.r, g.r, g.r))
    # offsets per chunk: [9, chunk, H, W] float32 candidates of at most ~128 MB, whatever the size
    chunk = max(1, int(2**25 // (9 * (h - 2) * (w - 2))))
    for k in range(0, len(offs), chunk):
        idx = torch.arange(k, min(k + chunk, len(offs)), device=t.device)
        off_idx = idx.view(-1, 1, 1).expand(-1, h - 2, w - 2)
        q, valid = g.flat_index(off_idx)
        cand = flat.flatten(1)[:, q]  # [9, K, H, W]
        same = (cand == patches.permute(2, 0, 1)[:, None]).all(0) & valid
        hit |= same.any(0)
    return float(hit[nz].float().mean()) if nz.any() else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("states", nargs="+", help="glob(s) of state workdirs")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--grids", nargs="*", default=None, help="only these grids (e.g. y0 y1)")
    ap.add_argument("--max_gb", type=float, default=2.0, help="cap of this process's GPU memory")
    args = ap.parse_args()
    device = "cuda"
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, args.max_gb * 2**30 / total))
    rows = []
    paths = sorted({p for g in args.states for p in glob.glob(g)})
    paths = [p for p in paths if glob.glob(f"{p}/*results_decoder.tsv")]  # finished only
    for path in paths:
        st = extract_state(Path(path))
        parts = Path(path).parts
        for gi in prepare(st, device, arm="fp"):
            if args.grids and gi.grid.name not in args.grids:
                continue
            nz = gi.t != 0
            n_nz = int(nz.sum())
            row = {
                "set": parts[-3],
                "stem": parts[-2],
                "lmbda_tag": parts[-1],
                "grid": gi.grid.name,
                "n_symbols": gi.t.numel(),
                "frac_nonzero": n_nz / gi.t.numel(),
                "bits_share": float(gi.grid.rate_fp.sum() / st.latent_bits("fp")),
                "arm_top1": float((torch.round(gi.mu) == gi.t)[nz].float().mean())
                if n_nz
                else float("nan"),
                "patch_repeat_3x3": patch_repeat_rate(gi.t),
            }
            wrong = nz & (torch.round(gi.mu) != gi.t)
            row["n_armwrong"] = int(wrong.sum())
            for rule in RULES:
                c = gather_candidates(gi, rule)
                cols = [
                    f"{rule['name']}_{m}"
                    for m in ("top1", "anyk", "top1_armwrong", "anyk_armwrong")
                ]
                if c is None or not n_nz:
                    row.update(dict.fromkeys(cols, float("nan")))
                    continue
                eq = (c.vals["y"] == gi.t[None]) & c.valid
                row[cols[0]] = float(eq[0][nz].float().mean())
                row[cols[1]] = float(eq.any(0)[nz].float().mean())
                has_wrong = bool(wrong.any())
                row[cols[2]] = float(eq[0][wrong].float().mean()) if has_wrong else float("nan")
                row[cols[3]] = float(eq.any(0)[wrong].float().mean()) if has_wrong else float("nan")
                del c, eq
                torch.cuda.empty_cache()
            rows.append(row)
            print(
                f"{row['stem']:>10} {row['lmbda_tag']:>12} {row['grid']:>3} "
                f"nz={row['frac_nonzero']:.3f} bits={row['bits_share']:.3f} "
                f"arm={row['arm_top1']:.3f} "
                f"srch={row['coarse+tmpl-r32_top1']:.3f}/{row['coarse+tmpl-r32_anyk']:.3f} "
                f"rand={row['rand8-r32_anyk']:.3f} | ARM wrong: "
                f"srch={row['coarse+tmpl-r32_top1_armwrong']:.3f}/"
                f"{row['coarse+tmpl-r32_anyk_armwrong']:.3f} "
                f"rand={row['rand8-r32_top1_armwrong']:.3f}/{row['rand8-r32_anyk_armwrong']:.3f} "
                f"rep3={row['patch_repeat_3x3']:.3f}",
                flush=True,
            )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
