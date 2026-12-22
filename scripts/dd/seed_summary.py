#!/usr/bin/env python
"""Shared heads over training seeds (E0032's rule: compare shared heads with three seeds).

    python scripts/dd/seed_summary.py s0=outputs/E0026/feedback/rows.csv \\
        s1=outputs/E0026/feedback-s1/rows.csv s2=outputs/E0026/feedback-s2/rows.csv \\
        [--mode univ] [--metric d_net_pct] [--pair s8-tmpl-fb/mixr-fc8:s8-tmpl/mixr-fc8 ...]

Each argument label=path is one seed's rows.csv of scripts/dd/universal_head.py; label=run:seed
(e.g. n82:s0=outputs/E0031/n82-s0/rows.csv) names heads "run|refs/head", to compare runs (E0031's
training subsets) seed by seed. Per head
(refs/head) and group of test states (kodak6: Kodak dev; big4: 0828, 0845, 0892, vita; other2:
the other large ones), the mean of the metric over the group's states is taken per seed, then
the mean and sd over the seeds. --pair A:B: A - B per seed (paired by seed: the same training
subsets), with its mean, sd and the per-seed values, and the wins of A over all states x seeds.
Metric in % of the main-latent ARM bits (negative: fewer bits than the ARM).

    python scripts/dd/seed_summary.py --sparse outputs/E0036/eval/rows.csv --rule "tmpl&b>-3" \
        [--pair gated_fc8:dense_fc8 ...]

--sparse: one rows.csv of scripts/dd/sparse_dd.py whose heads are named <kind>-s<seed>_<size>
(E0036 / E0037); the metric is minus the bits saved under the gate --rule (saved_pct x
gain_kept, negative: fewer bits), the heads are <kind>_<size> and the seeds s<seed>; with the
mean fraction of the symbols the gate keeps.
"""

import argparse
import statistics as st

import pandas as pd

BIG4 = {"0828", "0845", "0892", "vita-vilcina-3055"}
GROUPS = ("kodak6", "big4", "other2")


def group_of(stem: str) -> str:
    return "kodak6" if stem.startswith("kodim") else ("big4" if stem in BIG4 else "other2")


def load(runs: list[str], mode: str) -> pd.DataFrame:
    parts = []
    for item in runs:
        label, path = item.split("=", 1)
        run, _, seed = label.rpartition(":")
        d = pd.read_csv(path, dtype={"stem": str, "set": str})
        d = d[d["mode"] == mode].copy()
        d["seed"] = seed
        d["run"] = run
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    df["key"] = df["refs"] + "/" + df["head"]
    df.loc[df["run"] != "", "key"] = df["run"] + "|" + df["key"]
    df["group"] = [group_of(s) for s in df["stem"]]
    return df


def load_sparse(path: str, rule: str) -> pd.DataFrame:
    d = pd.read_csv(path, dtype={"stem": str, "set": str})
    d = d[d["rule"] == rule].copy()
    if d.empty:
        raise ValueError(f"no rows of the rule {rule!r} in {path}")
    parsed = d["head"].str.extract(r"^(?P<kind>.+)-(?P<seed>s\d+)_(?P<size>.+)$")
    if parsed.isna().any().any():
        raise ValueError("sparse heads must be named <kind>-s<seed>_<size>")
    d["key"] = parsed["kind"] + "_" + parsed["size"]
    d["seed"] = parsed["seed"]
    d["gated"] = -d["saved_pct"] * d["gain_kept"]
    d["group"] = [group_of(s) for s in d["stem"]]
    return d


def fmt(xs: list[float]) -> str:
    sd = st.stdev(xs) if len(xs) > 1 else float("nan")
    return f"{st.mean(xs):+.3f} ± {sd:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("runs", nargs="*", help="label=rows.csv, one per seed")
    ap.add_argument("--mode", default="univ")
    ap.add_argument("--metric", default="d_net_pct")
    ap.add_argument("--pair", action="append", default=[], help="A:B as refs/head")
    ap.add_argument("--sparse", help="a rows.csv of sparse_dd.py instead of the runs")
    ap.add_argument("--rule", default="tmpl&b>-3", help="the gate (with --sparse)")
    args = ap.parse_args()
    if args.sparse:
        df, args.metric, args.mode = load_sparse(args.sparse, args.rule), "gated", args.rule
        kept = df.groupby("group")["kept"].mean()
        print("kept fraction: " + ", ".join(f"{g} {kept[g]:.3f}" for g in GROUPS if g in kept))
    else:
        df = load(args.runs, args.mode)
    seeds = list(dict.fromkeys(df["seed"]))
    gm = df.groupby(["key", "group", "seed"])[args.metric].mean()
    print(f"{args.metric} ({args.mode}), mean ± sd over seeds {seeds} of the group means")
    print(f"{'head':32s}" + "".join(f"{g:>18s}" for g in GROUPS))
    for key in sorted(df["key"].unique()):
        cells = []
        for g in GROUPS:
            xs = [gm[(key, g, s)] for s in seeds if (key, g, s) in gm]
            cells.append(fmt(xs) if xs else "-")
        print(f"{key:32s}" + "".join(f"{c:>18s}" for c in cells))
    for pair in args.pair:
        a, b = pair.split(":")
        print(f"\n{a} - {b} (pt of % of the ARM bits; per seed {seeds})")
        per = df.pivot_table(index=["seed", "stem"], columns="key", values=args.metric)
        wins = int((per[a] < per[b]).sum())
        for g in GROUPS:
            diffs = [gm[(a, g, s)] - gm[(b, g, s)] for s in seeds if (a, g, s) in gm]
            if diffs:
                vals = ", ".join(f"{x:+.3f}" for x in diffs)
                print(f"  {g:8s} {fmt(diffs)}  ({vals})")
        print(f"  A better on {wins}/{len(per)} states x seeds")


if __name__ == "__main__":
    main()
