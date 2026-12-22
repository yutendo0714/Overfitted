#!/usr/bin/env python
"""Compare our Cool-chic encodes with the published Cool-chic RD points (BD-rate, pchip).

    python scripts/coolchic/compare_published.py outputs/E0001/results.csv \
        [--published third_party/Cool-Chic/results/v5.0/image-kodak.tsv] [--variant ...]

Reports, for images having all lambdas in both sets:
  * per-image BD-rate (ours vs published; negative = ours needs fewer bits),
  * the dataset curve averaged the Cool-chic way (MSE averaged over images then converted to
    PSNR; rate = total bits / total pixels) and its BD-rate,
  * the same with per-image PSNR / bpp averaged (C3 way).
Our rate is the decoded bitstream rate (file size), as in the published TSVs.
"""

import argparse

import numpy as np
import pandas as pd

from overfitted.metrics.bdrate import bd_psnr, bd_rate
from overfitted.paths import PROJECT_ROOT

PUBLISHED = PROJECT_ROOT / "third_party/Cool-Chic/results/v5.0/image-kodak.tsv"


def dataset_curve(df: pd.DataFrame, how: str) -> tuple[np.ndarray, np.ndarray]:
    rates, psnrs = [], []
    for _, g in df.groupby("lmbda"):
        if how == "coolchic":
            mse = (10 ** (-g.psnr_db / 10)).mean()
            psnrs.append(-10 * np.log10(mse))
            rates.append((g.rate_bpp * g.n_pixels).sum() / g.n_pixels.sum())
        else:
            psnrs.append(g.psnr_db.mean())
            rates.append(g.rate_bpp.mean())
    return np.array(rates), np.array(psnrs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("results")
    ap.add_argument("--published", default=str(PUBLISHED))
    args = ap.parse_args()

    ours = pd.read_csv(args.results)
    ours = ours.drop_duplicates(["seq_name", "lmbda"], keep="last")
    pub = pd.read_csv(args.published, sep="\t")
    lmbdas = sorted(set(ours.lmbda) & set(pub.lmbda))
    full = [
        s
        for s in sorted(set(ours.seq_name) & set(pub.seq_name))
        if set(ours[ours.seq_name == s].lmbda) >= set(lmbdas)
        and set(pub[pub.seq_name == s].lmbda) >= set(lmbdas)
    ]
    ours = ours[ours.seq_name.isin(full) & ours.lmbda.isin(lmbdas)]
    pub = pub[pub.seq_name.isin(full) & pub.lmbda.isin(lmbdas)]
    print(f"{len(full)} images with all {len(lmbdas)} lambdas: {', '.join(full)}\n")

    rows = []
    for s in full:
        o = ours[ours.seq_name == s].sort_values("lmbda")
        p = pub[pub.seq_name == s].sort_values("lmbda")
        rows.append(
            {
                "image": s,
                "bd_rate_%": bd_rate(p.rate_bpp, p.psnr_db, o.rate_bpp, o.psnr_db),
                "bd_psnr_dB": bd_psnr(p.rate_bpp, p.psnr_db, o.rate_bpp, o.psnr_db),
                "ours_bpp@1e-3": float(o[o.lmbda == 1e-3].rate_bpp.iloc[0]),
                "pub_bpp@1e-3": float(p[p.lmbda == 1e-3].rate_bpp.iloc[0]),
                "ours_psnr@1e-3": float(o[o.lmbda == 1e-3].psnr_db.iloc[0]),
                "pub_psnr@1e-3": float(p[p.lmbda == 1e-3].psnr_db.iloc[0]),
            }
        )
    per = pd.DataFrame(rows)
    print(per.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(
        f"\nmean of per-image BD-rate: {per['bd_rate_%'].mean():+.2f}%  "
        f"(median {per['bd_rate_%'].median():+.2f}%)"
    )
    for how in ("coolchic", "c3"):
        r_o, p_o = dataset_curve(ours, how)
        r_p, p_p = dataset_curve(pub, how)
        print(
            f"dataset curve ({how} averaging): BD-rate {bd_rate(r_p, p_p, r_o, p_o):+.2f}%, "
            f"BD-PSNR {bd_psnr(r_p, p_p, r_o, p_o):+.3f} dB"
        )


if __name__ == "__main__":
    main()
