#!/usr/bin/env python
"""Per-image J (MSE + lambda * rate) of Cool-chic encodes against a baseline (E0033, E0040).

    python scripts/coolchic/variant_table.py --lmbda 0.001 \
        --runs E0033=outputs/E0033/results.csv E0001=outputs/E0001/results.csv \
        --base E0033:hop E0001: [--side enc] [--published third_party/.../image-kodak.tsv]

Every row of a run's results.csv (encode_batch) is labelled <run>:<variant> (the variant is empty
for the runs without variants, such as E0001). The baseline of an image is the mean J of the
labels given by --base. Reported per label: dJ [%] per image and the mean over the images that
every label has, the change of rate [%] and of PSNR [dB], the network rate and the decoder MAC/px.
--side enc uses the encoder-side PSNR and rate (results_encoder.tsv; the DD's rate is not in the
bitstreams), dec the decoded image and the bitstream (as the published results).
--published adds the label "published" (decoded side only).
"""

import argparse

import numpy as np
import pandas as pd

from overfitted.paths import PROJECT_ROOT


def load(runs: list[str], lmbda: float, side: str) -> pd.DataFrame:
    out = []
    for spec in runs:
        label, path = spec.split("=", 1)
        r = pd.read_csv(PROJECT_ROOT / path, dtype={"seq_name": str})
        r = r[np.isclose(r.lmbda, lmbda)].copy()
        if "variant" not in r:
            r["variant"] = ""
        r["variant"] = r["variant"].fillna("")
        r["label"] = label + ":" + r["variant"].astype(str)
        psnr, rate = ("enc_psnr_db", "enc_rate_bpp") if side == "enc" else ("psnr_db", "rate_bpp")
        r["psnr"], r["rate"] = r[psnr], r[rate]
        for c in ("enc_nn_bpp", "mac_per_pixel"):
            if c not in r:
                r[c] = np.nan
        out.append(r[["label", "seq_name", "psnr", "rate", "enc_nn_bpp", "mac_per_pixel"]])
    return pd.concat(out, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--base", nargs="+", required=True)
    ap.add_argument("--lmbda", type=float, default=1e-3)
    ap.add_argument("--side", choices=["enc", "dec"], default="enc")
    ap.add_argument("--published")
    args = ap.parse_args()
    df = load(args.runs, args.lmbda, args.side)
    if args.published:
        p = pd.read_csv(PROJECT_ROOT / args.published, sep="\t", dtype={"seq_name": str})
        p = p[np.isclose(p.lmbda, args.lmbda)]
        df = pd.concat(
            [
                df,
                pd.DataFrame(
                    {
                        "label": "published",
                        "seq_name": p.seq_name,
                        "psnr": p.psnr_db,
                        "rate": p.rate_bpp,
                    }
                ),
            ],
            ignore_index=True,
        )
    df = df.drop_duplicates(["label", "seq_name"], keep="last")
    df["J"] = 10 ** (-df.psnr / 10) + args.lmbda * df.rate
    base_labels = [b if ":" in b else b + ":" for b in args.base]
    missing = set(base_labels) - set(df.label)
    if missing:
        raise SystemExit(f"no rows for the baseline labels {sorted(missing)}")
    jb = df[df.label.isin(base_labels)].pivot(index="seq_name", columns="label", values="J")
    jb = jb.dropna()
    base = jb.mean(axis=1)
    if len(base_labels) > 1:
        spread = 100 * (jb[base_labels[0]] / jb[base_labels[1]] - 1)
        print(f"baseline spread {base_labels[0]} vs {base_labels[1]} [%]:")
        print(spread.round(2).to_string(), "\n")
    df = df[df.seq_name.isin(base.index)].copy()
    df["dJ_pct"] = 100 * (df.J / df.seq_name.map(base) - 1)
    rb = df[df.label.isin(base_labels)].groupby("seq_name").rate.mean()
    pb = df[df.label.isin(base_labels)].groupby("seq_name").psnr.mean()
    df["dR_pct"] = 100 * (df.rate / df.seq_name.map(rb) - 1)
    df["dPSNR"] = df.psnr - df.seq_name.map(pb)
    pd.set_option("display.width", 200)
    piv = df.pivot(index="seq_name", columns="label", values="dJ_pct")
    print(f"dJ [%] vs the mean of {', '.join(base_labels)} (lambda {args.lmbda:g}, {args.side})")
    print(piv.round(2).to_string())
    common = piv.dropna().index
    print(f"\nmean over the {len(common)} images every label has: {', '.join(common)}")
    summ = (
        df[df.seq_name.isin(common)]
        .groupby("label")[["dJ_pct", "dR_pct", "dPSNR", "enc_nn_bpp", "mac_per_pixel"]]
        .mean()
    )
    summ["n_better"] = (
        df[df.seq_name.isin(common)].assign(b=lambda d: d.dJ_pct < 0).groupby("label").b.sum()
    )
    print(summ.round(4).to_string())
    every = df.groupby("label")[["dJ_pct"]].agg(["mean", "count"])
    print("\nmean over each label's own images:")
    print(every.round(3).to_string())


if __name__ == "__main__":
    main()
