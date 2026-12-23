"""Summary of the per-layer steps (E0055 estimates, E0056 bitstreams) against the NN share of J.

    python scripts/coolchic/layer_summary.py --e0055 outputs/E0055/kodak-a outputs/E0055/kodak-b \\
        --e0056 outputs/E0056/kodak --share outputs/E0053/kodak/states.csv

Per lambda: the mean dJ [%] of every E0055 variant (against the saved state), the E0056 decoded
dJ, the NN share of J (E0053, the same E0001 states) and the ratio of the gain to that share.
Then per image and lambda, the same columns. Reads the per-state JSON files, so it works while
the runs are still going.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from overfitted.coolchic.layer_quant import eg0


def e0055_rows(dirs: list[Path]) -> pd.DataFrame:
    rows = []
    for d in dirs:
        for f in sorted(d.glob("*/lmbda-*.json")):
            res = json.loads(f.read_text())
            row = {"stem": f.parent.name, "lmbda": res["lmbda"]}
            for variant, r in res["rows"].items():
                row[variant] = r["dJ_vs_saved_pct"]
            rows.append(row)
    return pd.DataFrame(rows)


def e0056_rows(dirs: list[Path]) -> pd.DataFrame:
    rows = []
    for d in dirs:
        for f in sorted(d.glob("*/lmbda-*/result.json")):
            res = json.loads(f.read_text())
            rows.append(
                {
                    "stem": f.parent.parent.name,
                    "lmbda": res["lmbda"],
                    "bitstream": res["dJ_pct"],
                    "bitstream_enc": res["enc_dJ_pct"],
                    "table_bits": sum(eg0(v) for v in res["table_symbols"]),
                    "ref_psnr": res["ref"]["psnr"],
                    "ref_bpp": res["ref"]["bpp"],
                    "layer_psnr": res["layer"]["psnr"],
                    "layer_bpp": res["layer"]["bpp"],
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--e0055", nargs="*", type=Path, default=[])
    ap.add_argument("--e0056", nargs="*", type=Path, default=[])
    ap.add_argument("--share", type=Path, required=True, help="E0053 states.csv")
    args = ap.parse_args()
    share = pd.read_csv(args.share)[["stem", "lmbda", "nn_pct"]]
    df = None
    for part in (e0055_rows(args.e0055), e0056_rows(args.e0056)):
        if part.empty:
            continue
        df = part if df is None else df.merge(part, on=["stem", "lmbda"], how="outer")
    if df is None:
        raise SystemExit("no results yet")
    df = df.merge(share, on=["stem", "lmbda"], how="left")
    # the decoded gain where the bitstream exists, else the estimate
    gain = df["layer+rdoq"] if "layer+rdoq" in df else df["bitstream"]
    if "bitstream" in df and "layer+rdoq" in df:
        gain = df["bitstream"].fillna(df["layer+rdoq"])
    df["gain_per_share"] = -gain / df["nn_pct"]
    cols = [c for c in df.columns if c not in ("stem", "lmbda")]
    by_l = df.groupby("lmbda")[cols].mean()
    by_l.insert(0, "n", df.groupby("lmbda").size())
    pd.set_option("display.width", 250)
    print(by_l.round(3).to_string())
    print()
    print(df.sort_values(["lmbda", "stem"]).round(3).to_string(index=False))
    if "layer_bpp" in df:
        bd_report(df.dropna(subset=["layer_bpp"]))


def bd_report(df: pd.DataFrame) -> None:
    """BD-rate of the bitstreams with steps per layer against the states' own, per image with
    all its lambdas (pchip), and of the dataset curve (mean MSE, rate pooled over pixels: the
    images of one set have the same size)."""
    import numpy as np

    from overfitted.metrics.bdrate import bd_psnr, bd_rate

    n_l = df.lmbda.nunique()
    rows = []
    for stem, g in df.groupby("stem"):
        if len(g) < n_l or n_l < 4:
            continue
        g = g.sort_values("lmbda")
        rows.append(
            {
                "stem": stem,
                "bd_rate_pct": bd_rate(g.ref_bpp, g.ref_psnr, g.layer_bpp, g.layer_psnr),
                "bd_psnr_db": bd_psnr(g.ref_bpp, g.ref_psnr, g.layer_bpp, g.layer_psnr),
            }
        )
    if not rows:
        return
    full = df[df.stem.isin([r["stem"] for r in rows])]

    def pooled(prefix: str):
        g = full.groupby("lmbda")
        mse = g[f"{prefix}_psnr"].apply(lambda x: np.mean(10 ** (-x / 10)))
        return g[f"{prefix}_bpp"].mean().to_numpy(), (-10 * np.log10(mse)).to_numpy()

    (ra, qa), (rt, qt) = pooled("ref"), pooled("layer")
    rows.append({"stem": "dataset", "bd_rate_pct": bd_rate(ra, qa, rt, qt),
                 "bd_psnr_db": bd_psnr(ra, qa, rt, qt)})  # fmt: skip
    print(f"\nBD against the states' own bitstreams ({n_l} lambdas):")
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
