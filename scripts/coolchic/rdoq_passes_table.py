"""Tables for E0058 (rdoq_passes.py): what the 2nd and 3rd RDOQ pass add, per lambda.

    python scripts/coolchic/rdoq_passes_table.py outputs/E0058/kodak-a outputs/E0058/kodak-b

Per lambda and kind (module: Cool-chic's steps, layer: steps per layer): the mean dJ [%] against
the saved state after 1, 2 and 3 passes, the gains of the 2nd and 3rd pass [pt], the spread of a
single pass with another order (|seed 0 - seed 100|, the control) and the number of states.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("dirs", nargs="+", type=Path)
    args = ap.parse_args()
    recs = []
    for d in args.dirs:
        for f in sorted(d.glob("*/lmbda-*.json")):
            res = json.loads(f.read_text())
            rows = {
                k: v["dJ_vs_saved_pct"] for k, v in res["rows"].items() if "dJ_vs_saved_pct" in v
            }
            for kind in ("module", "layer"):
                if f"{kind}+rdoq3" not in rows:
                    continue
                r1, r2, r3 = (rows[f"{kind}+rdoq{i}"] for i in (1, 2, 3))
                recs.append(
                    {
                        "lmbda": res["lmbda"],
                        "kind": kind,
                        "stem": f.parent.name,
                        "pass1": r1,
                        "pass2": r2,
                        "pass3": r3,
                        "gain2": r2 - r1,
                        "gain3": r3 - r2,
                        "order_spread": abs(r1 - rows[f"{kind}+rdoq1-s100"]),
                    }
                )
    df = pd.DataFrame(recs)
    if df.empty:
        raise SystemExit("no results yet")
    g = df.groupby(["lmbda", "kind"])
    t = g[["pass1", "pass2", "pass3", "gain2", "gain3", "order_spread"]].mean()
    t.insert(0, "n", g.size())
    t["gain2_neg"] = g["gain2"].apply(lambda x: f"{(x < 0).sum()}/{len(x)}")
    pd.set_option("display.width", 200)
    print(t.round(3).to_string())
    # does the gain of the extra passes depend on the kind (H-RP2)?
    w = df.pivot_table(index=["lmbda", "stem"], columns="kind", values="pass3")
    w1 = df.pivot_table(index=["lmbda", "stem"], columns="kind", values="pass1")
    extra = (w - w1).dropna()
    if not extra.empty:
        extra["diff"] = extra["layer"] - extra["module"]
        print("\n(pass3 - pass1), layer minus module [pt], per lambda:")
        print(extra.groupby("lmbda")["diff"].agg(["mean", "min", "max", "count"]).round(3))


if __name__ == "__main__":
    main()
