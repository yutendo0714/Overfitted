"""E0057: the per-layer steps on top of other states, against a common baseline (decoded J).

    python scripts/coolchic/stack_table.py outputs/E0057/E0051-own-l1-16 \\
        outputs/E0057/E0054-qat-s0 --base E0001= E0049=hop --lmbda 0.02

For every requant_layer.py output directory (one source state per image): the J of the source
bitstream and of the requantized one (both decoded, result.json "ref" and "layer"), as dJ [%]
against the baseline of the image (the mean J of the --base runs, <exp>=<variant> rows of
outputs/<exp>/results.csv), and the gain of the requantization against the source bitstream.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from overfitted.paths import PROJECT_ROOT


def base_j(specs: list[str], lmbda: float) -> pd.Series:
    js = []
    for spec in specs:
        exp, variant = spec.split("=", 1)
        r = pd.read_csv(PROJECT_ROOT / "outputs" / exp / "results.csv", dtype={"seq_name": str})
        r = r[np.isclose(r.lmbda, lmbda)]
        if "variant" in r:
            r = r[r.variant.fillna("") == variant]
        js.append(r.groupby("seq_name")["loss"].mean() / 1000)
    return pd.concat(js, axis=1).mean(axis=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--base", nargs="+", required=True)
    ap.add_argument("--lmbda", type=float, default=0.02)
    args = ap.parse_args()
    base = base_j(args.base, args.lmbda)
    rows = []
    for d in args.dirs:
        for f in sorted(d.glob(f"*/lmbda-{args.lmbda:g}/result.json")):
            res = json.loads(f.read_text())
            stem = f.parent.parent.name
            rows.append(
                {
                    "state": d.name,
                    "stem": stem,
                    "state_vs_base": 100 * (res["ref"]["loss"] / base[stem] - 1),
                    "layer_vs_base": 100 * (res["layer"]["loss"] / base[stem] - 1),
                    "layer_gain": res["dJ_pct"],
                    "shift": res.get("shift", 0),
                }
            )
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    for col in ("state_vs_base", "layer_vs_base", "layer_gain"):
        t = df.pivot(index="state", columns="stem", values=col)
        t["mean"] = t.mean(axis=1)
        t["n"] = t.notna().sum(axis=1) - 1
        print(f"\n{col} [%]")
        print(t.round(2).to_string())


if __name__ == "__main__":
    main()
