#!/usr/bin/env python
"""BD-rate of Cool-chic encodes against a baseline over the lambdas (P02, Q-N1).

    python scripts/coolchic/bd_table.py \
        --runs E0055=outputs/E0055/results.csv E0001=outputs/E0001/results.csv \
        --base E0001: [--side dec] [--lmbdas 1e-4 4e-4 1e-3 4e-3 2e-2] [--images kodim01 ...]

Labels as in variant_table.py: <run>:<variant> (empty variant for runs without variants). The
baseline of an image at a lambda is the mean MSE and the mean rate of the --base labels that have
it. For every label and every image that has all the lambdas (the label and the baseline):
BD-rate (pchip, over the overlap of PSNR) and BD-PSNR, and the J change per lambda
(J = MSE + lambda * rate). Then, over the images that every label has: the mean of the per-image
BD-rates, the BD-rate of the dataset curves (MSE averaged over the images then converted to PSNR,
rate = total bits / total pixels: the Cool-chic way), and the mean dJ per lambda.
--side dec (default): the decoded image and the bitstream; enc: the encoder-side estimate.
"""

import argparse

import numpy as np
import pandas as pd

from overfitted.metrics.bdrate import bd_psnr, bd_rate
from overfitted.paths import PROJECT_ROOT


def load(runs: list[str], side: str) -> pd.DataFrame:
    out = []
    for spec in runs:
        label, path = spec.split("=", 1)
        r = pd.read_csv(PROJECT_ROOT / path, dtype={"seq_name": str})
        if "variant" not in r:
            r["variant"] = ""
        r["variant"] = r["variant"].astype(object).where(r["variant"].notna(), "")
        r["label"] = label + ":" + r["variant"].astype(str)
        psnr, rate = ("enc_psnr_db", "enc_rate_bpp") if side == "enc" else ("psnr_db", "rate_bpp")
        r["psnr"], r["rate"] = r[psnr], r[rate]
        out.append(r[["label", "seq_name", "lmbda", "n_pixels", "psnr", "rate"]])
    df = pd.concat(out, ignore_index=True)
    df["lmbda"] = df.lmbda.round(10)
    df = df.drop_duplicates(["label", "seq_name", "lmbda"], keep="last")
    df["mse"] = 10 ** (-df.psnr / 10)
    return df


def baseline(df: pd.DataFrame, labels: list[str]) -> pd.DataFrame:
    b = df[df.label.isin(labels)]
    g = b.groupby(["seq_name", "lmbda"])
    out = g.agg(mse=("mse", "mean"), rate=("rate", "mean"), n_pixels=("n_pixels", "first"))
    out["psnr"] = -10 * np.log10(out.mse)
    out["label"] = "base"
    return out.reset_index()


def curve(g: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    g = g.sort_values("lmbda")
    return g.rate.to_numpy(), g.psnr.to_numpy()


def dataset_curve(g: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    rates, psnrs = [], []
    for _, x in g.groupby("lmbda"):
        psnrs.append(-10 * np.log10(x.mse.mean()))
        rates.append((x.rate * x.n_pixels).sum() / x.n_pixels.sum())
    return np.array(rates), np.array(psnrs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--base", nargs="+", required=True)
    ap.add_argument("--side", choices=["enc", "dec"], default="dec")
    ap.add_argument("--lmbdas", nargs="+", type=float, default=[1e-4, 4e-4, 1e-3, 4e-3, 2e-2])
    ap.add_argument("--images", nargs="+")
    args = ap.parse_args()
    lmbdas = sorted(round(v, 10) for v in args.lmbdas)
    df = load(args.runs, args.side)
    df = df[df.lmbda.isin(lmbdas)]
    if args.images:
        df = df[df.seq_name.isin(args.images)]
    base_labels = [b if ":" in b else b + ":" for b in args.base]
    missing = set(base_labels) - set(df.label)
    if missing:
        raise SystemExit(f"no rows for the baseline labels {sorted(missing)}")
    base = baseline(df, base_labels)
    complete = base.groupby("seq_name").lmbda.nunique()
    base = base[base.seq_name.isin(complete[complete == len(lmbdas)].index)]
    rows = []
    for label, d in df[~df.label.isin(base_labels)].groupby("label"):
        for stem, g in d.groupby("seq_name"):
            if g.lmbda.nunique() < len(lmbdas) or stem not in set(base.seq_name):
                continue
            b = base[base.seq_name == stem]
            ra, qa = curve(b)
            rt, qt = curve(g)
            row = {
                "label": label,
                "seq_name": stem,
                "bd_rate": bd_rate(ra, qa, rt, qt),
                "bd_psnr": bd_psnr(ra, qa, rt, qt),
            }
            jb = b.set_index("lmbda")
            jt = g.set_index("lmbda")
            for lm in lmbdas:
                j_b = jb.mse[lm] + lm * jb.rate[lm]
                j_t = jt.mse[lm] + lm * jt.rate[lm]
                row[f"dJ@{lm:g}"] = 100 * (j_t / j_b - 1)
            rows.append(row)
    if not rows:
        raise SystemExit("no label has every lambda on an image of the baseline")
    res = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print(f"baseline: mean of {', '.join(base_labels)} ({args.side}); lambdas {lmbdas}\n")
    print("BD-rate [%] per image (pchip; negative = fewer bits at equal PSNR)")
    print(res.pivot(index="seq_name", columns="label", values="bd_rate").round(2).to_string())
    n_labels = res.label.nunique()
    per = res.groupby("seq_name").label.nunique()
    common = sorted(per[per == n_labels].index)
    print(f"\nover the {len(common)} images every label has: {', '.join(common)}")
    c = res[res.seq_name.isin(common)]
    summ = c.groupby("label")[["bd_rate", "bd_psnr", *[f"dJ@{lm:g}" for lm in lmbdas]]].mean()
    summ.insert(1, "n_better", c.assign(b=c.bd_rate < 0).groupby("label").b.sum())
    ra, qa = dataset_curve(base[base.seq_name.isin(common)])
    summ.insert(
        1,
        "bd_rate_dataset",
        [
            bd_rate(ra, qa, *dataset_curve(df[(df.label == lab) & df.seq_name.isin(common)]))
            for lab in summ.index
        ],
    )
    print(summ.round(3).to_string())


if __name__ == "__main__":
    main()
