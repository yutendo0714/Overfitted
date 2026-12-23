"""Tables for E0059 (layer_sensitivity.py): steps from a formula, from separate probes and from
cheap local searches, against the full search of E0056.

    python scripts/coolchic/layer_sens_table.py outputs/E0059/kodak-a outputs/E0059/kodak-b

1. Per lambda, the mean dJ [%] of every plan against the saved state (and the number of states).
2. Per lambda, how far each plan's steps are from the search's: the mean |shift - search shift| over
   the groups (simple, and weighted by the number of parameters).
3. The share of the search's gain (after RDOQ) that the cheap plans keep (H-SE4, H-SE5).
4. The sensitivity per parameter (s / n) per group, as the median over the states of each lambda
   relative to the median of the group's module, and the shifts each plan picks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

PLANS = ("formula", "separable", "formula+cd1", "module+cd1")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("dirs", nargs="+", type=Path)
    args = ap.parse_args()
    rows, groups = [], []
    for d in args.dirs:
        for f in sorted(d.glob("*/lmbda-*.json")):
            res = json.loads(f.read_text())
            stem, lm = f.parent.name, res["lmbda"]
            rows.append({"stem": stem, "lmbda": lm,
                         **{k: v["dJ_vs_saved_pct"] for k, v in res["rows"].items()}})  # fmt: skip
            for key, g in res["groups"].items():
                groups.append({"stem": stem, "lmbda": lm, "group": key,
                               **{k: v for k, v in g.items() if k != "probes"}})  # fmt: skip
    df, gdf = pd.DataFrame(rows), pd.DataFrame(groups)
    pd.set_option("display.width", 250)
    cols = ["formula", "formula+rdoq", "separable", "search", "formula+cd1", "formula+cd1+rdoq",
            "module+cd1", "module+cd1+rdoq", "search+rdoq"]  # fmt: skip
    t = df.groupby("lmbda")[cols].mean()
    t.insert(0, "n", df.groupby("lmbda").size())
    print("1. mean dJ [%] against the saved state\n")
    print(t.round(3).to_string())

    print("\n2. |shift - search shift| per group (mean; _w: weighted by parameters)\n")
    out = {}
    for p in PLANS:
        e = (gdf[f"{p}_shift"] - gdf.search_shift).abs()
        out[p] = e.groupby(gdf.lmbda).mean()
        out[p + "_w"] = (e * gdf.n).groupby(gdf.lmbda).sum() / gdf.n.groupby(gdf.lmbda).sum()
    print(pd.DataFrame(out).round(2).to_string())

    print("\n3. share of the search's gain after RDOQ (per lambda: ratio of the means; and the")
    print("   mean difference to the search in pt, with the number of states within 0.1 pt)\n")
    share = {}
    for p in ("formula+rdoq", "formula+cd1+rdoq", "module+cd1+rdoq"):
        g = df.groupby("lmbda")
        share[p + " share"] = g[p].mean() / g["search+rdoq"].mean()
        diff = df[p] - df["search+rdoq"]
        share[p + " diff"] = diff.groupby(df.lmbda).mean()
        share[p + " <=0.1"] = (diff <= 0.1).groupby(df.lmbda).sum()
    print(pd.DataFrame(share).round(3).to_string())
    diff = df["module+cd1+rdoq"] - df["search+rdoq"]
    print(f"\n   module+cd1+rdoq - search+rdoq, all {len(df)} states: mean {diff.mean():+.3f} pt")

    print("\n4. sensitivity per parameter relative to its module's median (median over states)")
    gdf["module"] = gdf.group.str.split(".").str[0]
    gdf["rel_s"] = gdf.s_per_param / gdf.groupby(["stem", "lmbda", "module"]).s_per_param.transform(
        "median"
    )
    agg = gdf.groupby(["group"]).agg(
        n=("n", "first"),
        rel_s=("rel_s", "median"),
        search=("search_shift", "mean"),
        formula=("formula_shift", "mean"),
        separable=("separable_shift", "mean"),
    )
    print(agg.round(2).to_string())


if __name__ == "__main__":
    main()
