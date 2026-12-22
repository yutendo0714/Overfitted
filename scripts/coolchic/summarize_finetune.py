#!/usr/bin/env python
"""Paired summary of a fine-tune batch (E0006 / E0007): each variant against J0+ (j0p).

    python scripts/coolchic/summarize_finetune.py outputs/E0006/results.csv [--ref j0p]

For every state (image x lambda) the RD-cost change dJ (end vs the quantized start, %) of each
variant is compared with the mean dJ of the reference seeds. The noise of a paired difference
is estimated from the reference seeds: sd(seed0 - seed1) / sqrt(2) per run.
Prints per-state rows, then mean / median / win count per variant and per lambda, and the
mean learnt DD mixture weights per grid.
"""

import argparse
import math
import statistics as stats
from collections import defaultdict
from pathlib import Path

import pandas as pd

GRIDS = ["y0", "y1", "y2", "y3", "y4", "h4", "y5", "h5", "y6", "h6"]  # Kodak / 10-grid layout


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("results", type=Path)
    ap.add_argument("--ref", default="j0p")
    args = ap.parse_args()
    df = pd.read_csv(args.results)
    df = df.drop_duplicates(subset=["stem", "lmbda", "variant", "seed"], keep="last")
    ref = df[df.variant == args.ref]
    ref_mean = ref.groupby(["stem", "lmbda"]).dJ_pct.mean()
    pairs = ref.pivot_table(index=["stem", "lmbda"], columns="seed", values="dJ_pct")
    if pairs.shape[1] >= 2:
        d = (pairs.iloc[:, 0] - pairs.iloc[:, 1]).dropna()
        noise = d.std() / math.sqrt(2) if len(d) > 1 else float("nan")
        print(
            f"reference {args.ref}: {len(d)} seed pairs, |seed0 - seed1| mean "
            f"{d.abs().mean():.3f} pt, per-run noise sd ~ {noise:.3f} pt of dJ"
        )
    variants = [v for v in df.variant.unique() if v != args.ref]
    print(
        f"\n{'stem':>10} {'lmbda':>7} {'ref dJ%':>8} "
        + " ".join(f"{v + ' -ref':>16} {'(arm)':>7}" for v in variants)
    )
    diffs: dict[str, list] = defaultdict(list)
    for (stem, lmbda), r in ref_mean.items():
        line = f"{stem:>10} {lmbda:>7g} {r:>+8.3f} "
        for v in variants:
            row = df[(df.variant == v) & (df.stem == stem) & (df.lmbda == lmbda)]
            if row.empty:
                line += f"{'-':>16} {'-':>7} "
                continue
            dv = float(row.dJ_pct.iloc[-1]) - r
            da = float(row.dJ_arm_pct.iloc[-1]) - r
            diffs[v].append((lmbda, dv, da))
            line += f"{dv:>+16.3f} {da:>+7.2f} "
        print(line)
    print("\nvariant - reference, in points of dJ% (negative = the variant lowers the RD cost)")
    for v in variants:
        vals = [x[1] for x in diffs[v]]
        arms = [x[2] for x in diffs[v]]
        if not vals:
            continue
        wins = sum(x < 0 for x in vals)
        print(
            f"  {v:>14}: n={len(vals)} mean {stats.mean(vals):+.3f} median "
            f"{stats.median(vals):+.3f} wins {wins}/{len(vals)} | same latents, ARM only: "
            f"mean {stats.mean(arms):+.3f}"
        )
        for lm in sorted({x[0] for x in diffs[v]}, reverse=True):
            sub = [x[1] for x in diffs[v] if x[0] == lm]
            print(f"  {'':>14}  lmbda {lm:g}: mean {stats.mean(sub):+.3f} (n={len(sub)})")
    alpha_cols = [c for c in df.columns if c.startswith("dd_alpha_g")]
    if alpha_cols:
        print("\nmean learnt alpha (at b = 1) / gamma / slope per grid")
        for v in variants:
            sub = df[df.variant == v]
            if sub[alpha_cols].isna().all().all():
                continue
            print(f"  {v}")
            for i, g in enumerate(GRIDS):
                cols = [f"dd_alpha_g{i}", f"dd_gamma_g{i}", f"dd_slope_g{i}"]
                if cols[0] not in sub:
                    continue
                a, gm = sub[cols[0]].mean(), sub[cols[1]].mean()
                sl = sub[cols[2]].mean() if cols[2] in sub else float("nan")
                print(f"    {g:>3}: alpha {a:.3f}  gamma {gm:.2f}  slope {sl:+.2f}")


if __name__ == "__main__":
    main()
