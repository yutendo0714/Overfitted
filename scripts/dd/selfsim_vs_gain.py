#!/usr/bin/env python
"""Does the DD gain of an image track its self-similarity? (H-S3, E0010)

    python scripts/dd/selfsim_vs_gain.py \
        --finetune outputs/E0006/results.csv outputs/E0010/results.csv \
        --selfsim outputs/E0009/image-selfsim/image_selfsim.csv --lmbda 0.001 \
        [--anatomy outputs/E0002/kodak-all/grids.csv] [--chosen-on kodim01 kodim03 kodim08 kodim13]

Per image: the paired gain of every DD variant over the reference (variant - mean of the
reference seeds, points of the float-level dJf, negative = better; as in summarize_finetune.py)
and of s32-learn over w2-learn (the non-local part). Then the Spearman rank correlation of each
gain with each image measure (E0009 columns, and the y0 bits share / ARM top-1 of the state if
--anatomy is given). --chosen-on lists the images whose results were seen when the d8 measure was
chosen: the correlation is also reported without them (the held-out check).
"""

import argparse
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

MEASURES = [
    "d8_median_rel",
    "d8_share_rel_lt_0.3",
    "d8_textured_share",
    "g16_median_rel",
    "g16_share_rel_lt_0.3",
    "l16_median_rel",
    "g16_textured_share",
]


def gains(paths: list[Path], lmbda: float, ref: str) -> pd.DataFrame:
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    df = df[(df.lmbda - lmbda).abs() < 1e-12]
    df = df.drop_duplicates(subset=["stem", "lmbda", "variant", "seed"], keep="last")
    has_dd = df["end_float_dd_J"].notna()
    end_f = df["end_float_arm_J"].where(~has_dd, df["end_float_dd_J"])
    df = df.assign(dJf_pct=100.0 * (end_f / df["start_float_arm_J"] - 1.0))
    ref_mean = df[df.variant == ref].groupby("stem")["dJf_pct"].mean()
    out = pd.DataFrame({"ref_dJf": ref_mean})
    for v in sorted(set(df.variant) - {ref}):
        out[v] = df[df.variant == v].groupby("stem")["dJf_pct"].mean() - ref_mean
    if {"s32-learn", "w2-learn"} <= set(out.columns):
        out["s32-w2"] = out["s32-learn"] - out["w2-learn"]
    return out


def anatomy(path: Path, lmbda: float) -> pd.DataFrame:
    g = pd.read_csv(path)
    g = g[(g.lmbda - lmbda).abs() < 1e-12]
    tot = g.groupby("stem").bits_fp.sum()
    y0 = g[g.grid == "y0"].set_index("stem")
    return pd.DataFrame(
        {
            "y0_bits_share": y0.bits_fp / tot,
            "y0_arm_top1": y0.arm_top1,
            "y0_frac_zero": y0.frac_zero,
        }
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--finetune", type=Path, nargs="+", required=True)
    ap.add_argument("--selfsim", type=Path, required=True)
    ap.add_argument("--set", default="kodak")
    ap.add_argument("--lmbda", type=float, default=0.001)
    ap.add_argument("--ref", default="j0p")
    ap.add_argument("--anatomy", type=Path)
    ap.add_argument("--chosen-on", nargs="*", default=[])
    ap.add_argument("--out", type=Path, help="write the joined per-image table here")
    args = ap.parse_args()

    gn = gains(args.finetune, args.lmbda, args.ref)
    ss = pd.read_csv(args.selfsim)
    ss = ss[ss.set == args.set].set_index("stem")
    measures = [m for m in MEASURES if m in ss.columns]
    tab = gn.join(ss[measures], how="inner")
    if args.anatomy:
        an = anatomy(args.anatomy, args.lmbda)
        tab = tab.join(an, how="left")
        measures += list(an.columns)
    targets = [c for c in gn.columns if c != "ref_dJf"]
    tab = tab.sort_values("d8_median_rel")
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    print(f"lambda {args.lmbda:g}, {len(tab)} images, gains in points of dJf (negative = better)")
    print(tab[["ref_dJf", *targets, *measures]].round(3).to_string())
    if args.out:
        tab.to_csv(args.out)

    def corr_table(sub: pd.DataFrame, title: str) -> None:
        print(f"\nSpearman rho (n={len(sub)}) {title}")
        print(f"{'measure':>22} " + " ".join(f"{t:>12}" for t in targets))
        for m in measures:
            cells = []
            for t in targets:
                d = sub[[m, t]].dropna()
                if len(d) < 4:
                    cells.append(f"{'-':>12}")
                    continue
                rho, p = spearmanr(d[m], d[t])
                cells.append(f"{rho:+.2f} p{p:.3f}".rjust(12))
            print(f"{m:>22} " + " ".join(cells))

    corr_table(tab, "all images")
    if args.chosen_on:
        held = tab.drop(index=[s for s in args.chosen_on if s in tab.index])
        seen = ", ".join(args.chosen_on)
        corr_table(held, f"without the images seen when d8 was chosen ({seen})")


if __name__ == "__main__":
    main()
