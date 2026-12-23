"""E0067: per-parameter sensitivity s/n of each group, compared between sets of states.

    python scripts/coolchic/sens_compare.py 10k=outputs/E0067/e0001 10k-b=outputs/E0067/e0033 \\
        100k=outputs/E0067/e0040 --ref 10k --lmbda 0.001

Each set is a layer_sensitivity.py output directory (its groups.csv: one row per image and
group with n, s and s_per_param). For every group: the geometric mean over the images of s/n in
each set, and the geometric mean of the per-image ratio set / ref (with the number of images
where the ratio is above 1). Groups where s <= 0 in an image are left out of that image's ratio.
Then, per set, the ratio of the linear branch (and of the ARM output layer) to the large hidden
layers, as E0059 reported it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HIDDEN = {
    "arm": ["arm.weight.mlp.0", "arm.weight.mlp.2"],
    "synthesis": ["synthesis.weight.main_branch.0", "synthesis.weight.main_branch.2"],
}
OTHERS = {
    "arm": ["arm.weight.stabiliser_branch", "arm.weight.mlp.4"],
    "synthesis": [
        "synthesis.weight.stabiliser_branch",
        "synthesis.weight.main_branch.4",
        "synthesis.weight.main_branch.6",
    ],
}


def gmean(x: pd.Series) -> float:
    x = x[x > 0]
    return float(np.exp(np.log(x).mean())) if len(x) else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("sets", nargs="+", help="name=dir")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--lmbda", type=float, default=0.001)
    args = ap.parse_args()

    frames = []
    for spec in args.sets:
        name, d = spec.split("=", 1)
        g = pd.read_csv(Path(d) / "groups.csv")
        g = g[np.isclose(g.lmbda, args.lmbda)]
        frames.append(g.assign(set=name))
    df = pd.concat(frames)
    sets = [s.split("=", 1)[0] for s in args.sets]
    sp = df.pivot_table(index=["group", "stem"], columns="set", values="s_per_param")
    n = df.groupby("group")["n"].first()

    rows = []
    for group, sub in sp.groupby(level="group", sort=False):
        r = {"group": group, "n": int(n[group])}
        for s in sets:
            r[s] = gmean(sub[s])
        for s in sets:
            if s == args.ref:
                continue
            ok = (sub[s] > 0) & (sub[args.ref] > 0)
            ratio = sub[s][ok] / sub[args.ref][ok]
            r[f"{s}/{args.ref}"] = gmean(ratio)
            r[f"{s}>{args.ref}"] = f"{int((ratio > 1).sum())}/{int(ok.sum())}"
        rows.append(r)
    out = pd.DataFrame(rows).set_index("group")
    order = [g for g in df.group.drop_duplicates()]
    out = out.loc[order]
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(f"s/n (geometric mean over images, lmbda={args.lmbda:g}) and ratios to {args.ref}")
        print(out.to_string(float_format=lambda v: f"{v:.3g}"))

    print("\nratio of s/n to the mean of the large hidden layers (geometric means over images)")
    lines = []
    for module, hidden in HIDDEN.items():
        for s in sets:
            sub = sp[s].unstack("group")
            h = np.exp(np.log(sub[hidden]).mean(axis=1))  # per image
            for other in OTHERS[module]:
                lines.append(
                    {"module": module, "group": other, "set": s, "ratio": gmean(sub[other] / h)}
                )
    lr = pd.DataFrame(lines).pivot_table(index=["module", "group"], columns="set", values="ratio")
    print(lr[sets].to_string(float_format=lambda v: f"{v:.3g}"))


if __name__ == "__main__":
    main()
