#!/usr/bin/env python
"""Summaries of an E0003 sweep (rows.csv.gz written by scripts/dd/headroom.py).

    python scripts/dd/summarize_headroom.py outputs/E0003/sweep-v1/rows.csv.gz [--top 20]

Rate changes are relative to B0 (ARM only) on the same symbols:
    main  = non-hyperlatent grids (what the proposal calls the main latent)
    all   = every latent grid
    file  = change of the whole bitstream size implied by the latent change (estimate)
A configuration uses one alpha for every grid ("fixed"), or the best alpha per grid chosen by the
encoder and signalled (~3 bits per grid, counted) ("per-grid").
Means are over states (image x lambda), i.e. image-level paired comparisons.
"""

import argparse
import math

import pandas as pd

KEYS = ["family", "rule", "value", "weight", "wparam", "width", "wdparam"]


def load(path: str) -> tuple[pd.DataFrame, list[str]]:
    df = pd.read_csv(path)
    for k in KEYS:
        df[k] = df[k].astype(str).replace("nan", "-")
    acols = [c for c in df.columns if c.startswith("a0") or c.startswith("a1")]
    return df, acols


def per_state(df: pd.DataFrame, acols: list[str], subset: str) -> pd.DataFrame:
    """Bits per (state, config) summed over grids, for each alpha and for per-grid alpha.

    A configuration without a row for some grid (e.g. a coarse-key search on the coarsest grid,
    which has no coarser grid to key on) codes that grid with the ARM: its B0 bits are added, so
    that every configuration is summed over the same grids as the base.
    """
    d = df if subset == "all" else df[~df.is_hyper.astype(bool)]
    b0 = d[d.family == "B0"].set_index(["stem", "lmbda", "grid"])["base_bits"]
    g = d.groupby(["stem", "lmbda", *KEYS], dropna=False)
    fixed = g[acols].sum()
    per_grid = g.apply(lambda x: x[acols].min(axis=1).sum() + 3 * len(x), include_groups=False)
    out = fixed.copy()
    out["per_grid"] = per_grid
    # ARM bits of the grids a configuration has no row for
    have = d.groupby(["stem", "lmbda", *KEYS], dropna=False).grid.apply(set)
    all_grids = b0.reset_index().groupby(["stem", "lmbda"]).grid.apply(set)
    missing = [
        sum(b0[(k[0], k[1], gr)] for gr in all_grids[(k[0], k[1])] - grids)
        for k, grids in have.items()
    ]
    out[acols] = out[acols].add(pd.Series(missing, index=have.index), axis=0)
    out["per_grid"] = out["per_grid"] + pd.Series(missing, index=have.index)
    base = d[d.family == "B0"].groupby(["stem", "lmbda"])["base_bits"].sum()
    out = out.join(base.rename("base"), on=["stem", "lmbda"])
    return out.reset_index()


def summarize(df: pd.DataFrame, acols: list[str], subset: str) -> pd.DataFrame:
    ps = per_state(df, acols, subset)
    cols = [*acols, "per_grid"]
    for c in cols:
        ps[f"d_{c}"] = 100 * (ps[c] / ps["base"] - 1)
    agg = ps.groupby(KEYS)[[f"d_{c}" for c in cols]].mean()
    agg["best_fixed_alpha"] = agg[[f"d_{c}" for c in acols]].idxmin(axis=1).str[2:]
    agg["dR_fixed"] = agg[[f"d_{c}" for c in acols]].min(axis=1)
    agg["dR_per_grid"] = agg["d_per_grid"]
    return agg[["best_fixed_alpha", "dR_fixed", "dR_per_grid"]].sort_values("dR_fixed")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("rows")
    ap.add_argument("--top", type=int, default=20)
    args = ap.parse_args()
    df, acols = load(args.rows)
    n_states = df.groupby(["stem", "lmbda"]).ngroups
    print(f"{n_states} states, {df.groupby(KEYS).ngroups} configurations\n")
    for subset in ("main", "all"):
        s = summarize(df, acols, subset)
        print(f"== {subset} latents: top {args.top} (mean dR % over states) ==")
        print(s.head(args.top).to_string(float_format=lambda v: f"{v:+.3f}"))
        best_rule = s.reset_index().groupby("rule").head(1).set_index("rule")
        print(f"\n== {subset}: best per rule ==")
        print(best_rule.to_string(float_format=lambda v: f"{v:+.3f}" if not math.isnan(v) else "-"))
        print()


if __name__ == "__main__":
    main()
