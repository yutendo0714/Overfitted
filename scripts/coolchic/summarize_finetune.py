#!/usr/bin/env python
"""Paired summary of a fine-tune batch (e.g. E0006): each variant against J0+ (j0p).

    python scripts/coolchic/summarize_finetune.py outputs/E0006/results.csv [...] [--ref j0p]

Several results files are pooled (e.g. control variants run later from the same start states).

For every state (image x lambda) the RD-cost change of each variant is compared with the mean
of the reference seeds, at two points:
  float      J of the float networks at the end of the fine-tune vs the float start (dJf). The
             primary metric: Cool-chic's NN quantization picks discrete quantization steps, which
             moves the NN rate by ~0.002 bpp between otherwise identical runs (seed pairs differ
             by ~0.5 pt after quantization but < 0.01 pt before it).
  quantized  J after quantize_model + rdoq_model vs the quantized start (dJ), the deployable one.
For DD variants "(arm)" is the same latents and networks coded with the plain ARM.
The noise of a paired difference is estimated from the reference seeds: sd(seed0 - seed1) /
sqrt(2) per run. Prints per-state rows, mean / median / wins per variant and lambda, and the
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
    ap.add_argument("results", type=Path, nargs="+")
    ap.add_argument("--ref", default="j0p")
    args = ap.parse_args()
    df = pd.concat([pd.read_csv(p) for p in args.results], ignore_index=True)
    df = df[df["variant"].notna()]  # an experiment may also hold its encodes (E0013)
    df = df.drop_duplicates(subset=["stem", "lmbda", "variant", "seed"], keep="last")
    has_dd = df["end_float_dd_J"].notna() if "end_float_dd_J" in df else False
    end_f = df["end_float_arm_J"].where(~has_dd, df.get("end_float_dd_J"))
    df["dJf_pct"] = 100.0 * (end_f / df["start_float_arm_J"] - 1.0)
    df["dJf_arm_pct"] = 100.0 * (df["end_float_arm_J"] / df["start_float_arm_J"] - 1.0)
    for metric, arm_metric, title in (
        ("dJf_pct", "dJf_arm_pct", "float networks (primary)"),
        ("dJ_pct", "dJ_arm_pct", "after NN quantization"),
    ):
        print(f"\n===== {title}: {metric} =====")
        report(df, args.ref, metric, arm_metric)
    report_dd_params(df, args.ref)


def report(df: pd.DataFrame, ref_name: str, metric: str, arm_metric: str) -> None:
    ref = df[df.variant == ref_name]
    ref_mean = ref.groupby(["stem", "lmbda"])[metric].mean()
    pairs = ref.pivot_table(index=["stem", "lmbda"], columns="seed", values=metric)
    if pairs.shape[1] >= 2:
        d = (pairs.iloc[:, 0] - pairs.iloc[:, 1]).dropna()
        noise = d.std() / math.sqrt(2) if len(d) > 1 else float("nan")
        print(
            f"reference {ref_name}: {len(d)} seed pairs, |seed0 - seed1| mean "
            f"{d.abs().mean():.3f} pt, per-run noise sd ~ {noise:.3f} pt"
        )
    variants = [v for v in df.variant.unique() if v != ref_name]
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
            dv = float(row[metric].iloc[-1]) - r
            da = float(row[arm_metric].iloc[-1]) - r
            diffs[v].append((lmbda, dv, da))
            line += f"{dv:>+16.3f} {da:>+7.2f} "
        print(line)
    print(f"\nvariant - reference, points of {metric} (negative: lower RD cost than reference)")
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


def report_dd_params(df: pd.DataFrame, ref_name: str) -> None:
    variants = [v for v in df.variant.unique() if v != ref_name]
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
