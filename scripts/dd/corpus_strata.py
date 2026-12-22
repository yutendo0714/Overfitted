#!/usr/bin/env python
"""Where the sparse DD helps among natural images (E0041): per-image savings of the shared heads,
against the image's content scale (E0030's corpus: downscaled or cropped), its pixel-domain
self-similarity (image_selfsim.py) and its rate.

    python scripts/dd/corpus_strata.py --sparse outputs/E0041/eval/rows.csv \\
        --controls outputs/E0041/controls/rows.csv \\
        --selfsim outputs/E0041/image-selfsim/image_selfsim.csv \\
        --encodes outputs/E0030/results.csv [--rule "tmpl&b>-3"] \\
        [--ref-sparse outputs/E0037/eval/rows.csv --ref-controls outputs/E0026/feedback/rows.csv] \\
        [--out outputs/E0041/strata.csv]

Per image, in % of the main-latent ARM bits (negative: fewer bits), each the mean over the seeds
of a kind of head (sparse_dd.py names: <kind>-s<seed>_<size>):
  fbg8 / fbg32   the sparse heads (kind fbg) under the gate --rule: -saved_pct x gain_kept
  dense8         the dense heads (kind densefb, fc8) on every symbol: -saved_pct
  dense8_gate    the same heads under the gate
  kept           the share of the symbols the gate keeps
  self           the control without a dictionary (universal_head.py rows of --controls:
                 refs self-fb, head param1-arm32, d_net_pct)
The corpus groups are <source>-<mode> from the stem (div2k | clic, ds | crop); the reference
states of --ref-sparse / --ref-controls (Kodak dev 6, E0013's large 6) are listed by their set.
Prints the group medians, the ds - crop differences per source (permutation p-value of the
difference of the medians), Spearman's rho of the savings with the self-similarity measures, the
rate and the kept share (over the corpus and within each mode), and the extremes.
"""

import argparse
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HEAD = re.compile(r"^(?P<kind>.+)-s(?P<seed>\d+)_(?P<size>.+)$")
MEASURES = [
    "d8_share_rel_lt_0.3",
    "d8_median_rel",
    "l16_share_rel_lt_0.3",
    "g16_share_rel_lt_0.3",
    "d8_textured_share",
    "rate_bpp",
    "kept",
]
SAVINGS = ["fbg8", "fbg32", "dense8", "dense8_gate", "self"]


def per_image_sparse(path: str, rule: str) -> pd.DataFrame:
    """fbg8 / fbg32 / dense8 / dense8_gate / kept per (set, stem) from sparse_dd.py rows."""
    d = pd.read_csv(path)
    parts = d["head"].str.extract(HEAD)
    if parts["kind"].isna().any():
        bad = sorted(d.loc[parts["kind"].isna(), "head"].unique())
        raise ValueError(f"head names not <kind>-s<seed>_<size>: {bad}")
    d = pd.concat([d, parts], axis=1)
    g = d[d["rule"] == rule]
    if g.empty:
        raise ValueError(f"no rows of the rule {rule!r} in {path}")
    out = {}
    for size, col in (("fc8", "fbg8"), ("fc32", "fbg32")):
        s = g[(g["kind"] == "fbg") & (g["size"] == size)]
        out[col] = (-s["saved_pct"] * s["gain_kept"]).groupby([s["set"], s["stem"]]).mean()
    s = g[(g["kind"] == "densefb") & (g["size"] == "fc8")]
    out["dense8"] = (-s["saved_pct"]).groupby([s["set"], s["stem"]]).mean()
    out["dense8_gate"] = (-s["saved_pct"] * s["gain_kept"]).groupby([s["set"], s["stem"]]).mean()
    out["kept"] = g.groupby(["set", "stem"])["kept"].mean()
    seed0 = s[s["seed"] == "0"]
    out["dense8_s0"] = (-seed0["saved_pct"]).groupby([seed0["set"], seed0["stem"]]).mean()
    return pd.DataFrame(out)


def per_image_controls(path: str) -> pd.DataFrame:
    """self (self-fb param1-arm32) and the check s8-tmpl-fb mixr-fc8 per (set, stem)."""
    d = pd.read_csv(path)
    d = d[d["mode"] == "univ"]
    out = {}
    s = d[(d["refs"] == "self-fb") & (d["head"] == "param1-arm32")]
    out["self"] = s.groupby(["set", "stem"])["d_net_pct"].mean()
    s = d[(d["refs"] == "s8-tmpl-fb") & (d["head"] == "mixr-fc8")]
    out["check_dense8_s0"] = s.groupby(["set", "stem"])["d_net_pct"].mean()
    return pd.DataFrame(out)


def group_of(row: pd.Series) -> str:
    if row["set"] == "ovf-train-768":
        source = row["stem"].split("-")[0]
        mode = row["stem"].rsplit("-", 1)[1]
        return f"{source}-{mode}"
    return row["set"]


def perm_p(a: np.ndarray, b: np.ndarray, n: int = 20000, seed: int = 0) -> float:
    """Two-sided permutation p-value of median(a) - median(b)."""
    rng = np.random.default_rng(seed)
    obs = abs(np.median(a) - np.median(b))
    both = np.concatenate([a, b])
    hits = 0
    for _ in range(n):
        rng.shuffle(both)
        hits += abs(np.median(both[: len(a)]) - np.median(both[len(a) :])) >= obs - 1e-12
    return (hits + 1) / (n + 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--sparse", required=True)
    ap.add_argument("--controls")
    ap.add_argument("--selfsim")
    ap.add_argument("--encodes")
    ap.add_argument("--rule", default="tmpl&b>-3")
    ap.add_argument("--ref-sparse")
    ap.add_argument("--ref-controls")
    ap.add_argument("--out")
    args = ap.parse_args()

    df = per_image_sparse(args.sparse, args.rule)
    if args.controls:
        df = df.join(per_image_controls(args.controls), how="left")
    if args.ref_sparse:
        ref = per_image_sparse(args.ref_sparse, args.rule)
        if args.ref_controls:
            ref = ref.join(per_image_controls(args.ref_controls), how="left")
        df = pd.concat([df, ref[~ref.index.isin(df.index)]])
    df = df.reset_index()
    if args.selfsim:
        ss = pd.read_csv(args.selfsim)
        cols = ["stem"] + [c for c in MEASURES if c in ss.columns]
        df = df.merge(ss[cols], on="stem", how="left")
    if args.encodes:
        enc = pd.read_csv(args.encodes)
        key = "stem" if "stem" in enc.columns and enc["stem"].notna().all() else "seq_name"
        enc = enc[enc["lmbda"] == 0.001].groupby(key)[["rate_bpp", "psnr_db"]].mean()
        df = df.merge(enc, left_on="stem", right_index=True, how="left")
    df["group"] = df.apply(group_of, axis=1)

    if "check_dense8_s0" in df and df["check_dense8_s0"].notna().any():
        diff = (df["dense8_s0"] - df["check_dense8_s0"]).abs().max()
        print(
            f"check: densefb-s0 (sparse_dd.py) vs s8-tmpl-fb mixr-fc8 (universal_head.py), "
            f"max |difference| {diff:.2e} pt over {df['check_dense8_s0'].notna().sum()} images"
        )
    df["retained"] = df["dense8_gate"] / df["dense8"]

    cols = [c for c in SAVINGS + ["retained", "kept", "rate_bpp"] if c in df]
    print(f"\nper group (rule {args.rule}): median (mean); % of the main-latent ARM bits")
    rows = []
    for grp, g in df.groupby("group", sort=False):
        r = {"group": grp, "n": len(g)}
        for c in cols:
            r[c] = f"{g[c].median():+.3f} ({g[c].mean():+.3f})"
        rows.append(r)
    print(pd.DataFrame(rows).to_string(index=False))

    corpus = df[df["set"] == "ovf-train-768"]
    if not corpus.empty:
        print("\nds - crop per source: difference of the group medians, permutation p (two-sided)")
        for source in ("div2k", "clic"):
            ds = corpus[corpus["group"] == f"{source}-ds"]
            cr = corpus[corpus["group"] == f"{source}-crop"]
            line = [f"{source}:"]
            for c in [c for c in SAVINGS + ["kept", "rate_bpp"] if c in corpus]:
                a, b = ds[c].dropna().to_numpy(), cr[c].dropna().to_numpy()
                if len(a) and len(b):
                    line.append(f"{c} {np.median(a) - np.median(b):+.3f} (p {perm_p(a, b):.3f})")
            print("  " + "  ".join(line))

        print("\nSpearman rho of the savings (negative = fewer bits) with the measures")
        for subset, g in [("corpus", corpus)] + [
            (mode, corpus[corpus["group"].str.endswith(mode)]) for mode in ("-ds", "-crop")
        ]:
            print(f"  {subset} (n={len(g)})")
            for s in [s for s in SAVINGS if s in g and g[s].notna().any()]:
                parts = []
                for m in [m for m in MEASURES if m in g]:
                    ok = g[[s, m]].dropna()
                    rho, p = spearmanr(ok[s], ok[m])
                    parts.append(f"{m} {rho:+.2f} (p {p:.3f})")
                print(f"    {s:>11}: " + ", ".join(parts))

        show = [
            c
            for c in [
                "group",
                "fbg8",
                "fbg32",
                "dense8",
                "self",
                "kept",
                "rate_bpp",
                "d8_share_rel_lt_0.3",
                "g16_share_rel_lt_0.3",
            ]
            if c in corpus
        ]
        order = corpus.sort_values("fbg8")
        print("\nlargest savings (fbg8)")
        print(order[["stem"] + show].head(8).round(3).to_string(index=False))
        print("\nsmallest savings (fbg8)")
        print(order[["stem"] + show].tail(8).round(3).to_string(index=False))

    if args.out:
        df.to_csv(args.out, index=False)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
