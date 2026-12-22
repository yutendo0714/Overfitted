"""E0043: lambda transfer of the shared DD heads (fixed latents).

Part A (--transfer: sparse_dd rows.csv files of heads trained at lambda 1e-3, read at every
lambda): per head kind (the head name without its seed), the mean over the images of the change
of the main-latent bits [%] (negative = fewer bits) by lambda, as the mean +- SD over seeds.
Sparse heads (names in --sparse-kinds) are read under the gate (--rule: saved_pct x gain_kept),
the others on every symbol.
Also the share of the symbols the gate keeps and the saving as a share of the encoder's whole rate.

Part C (--matrix, sparse_dd rows of the leave-one-out heads of part B, named m<lambda>_<size>):
the training-lambda x test-lambda matrix of the mean over the images, and the transfer loss
(each entry minus the diagonal entry of its test lambda; positive = worse than a head trained at
the test lambda on the same images).

    python scripts/dd/lambda_transfer.py --transfer outputs/E0043/transfer/rows.csv \
        --matrix 'outputs/E0043/matrix-*/rows.csv'
"""

import argparse
import glob
import re

import numpy as np
import pandas as pd

from overfitted.paths import PROJECT_ROOT


def total_bits(set_: str, stem: str, tag: str) -> float:
    """Whole encoder-side rate of E0001's state [bits]."""
    wd = PROJECT_ROOT / "outputs" / "E0001" / set_ / stem / tag
    tsv = pd.read_csv(wd / "0000-results_encoder.tsv", sep=r"\s+")
    return float(tsv.rate_bpp.iloc[0] * tsv.n_pixels.iloc[0])


def value_rows(df: pd.DataFrame, sparse_kinds: set[str], rule: str) -> pd.DataFrame:
    """One row per (head, stem, lmbda): d_pct (main latents, negative = fewer bits), d_total_pct
    (share of the whole encoder rate) and kept (share of the symbols under the gate)."""
    df = df.copy()
    df["kind"] = [re.sub(r"-s\d+_", "_", h) for h in df["head"]]
    df["seed"] = [int(m.group(1)) if (m := re.search(r"-s(\d+)_", h)) else 0 for h in df["head"]]
    g = df[df.rule == rule].copy()
    sparse = g.kind.isin(sparse_kinds)
    share = np.where(sparse, g.gain_kept, 1.0)
    g["d_pct"] = -g.saved_pct * share
    g["saved_used"] = g.saved_bits * share
    tot = {
        k: total_bits(*k)
        for k in g[["set", "stem", "tag"]].drop_duplicates().itertuples(index=False)
    }
    g["d_total_pct"] = [
        -100 * s / tot[(a, b, tag)]
        for s, a, b, tag in zip(g.saved_used, g["set"], g.stem, g.tag, strict=True)
    ]
    return g[["kind", "seed", "head", "stem", "lmbda", "d_pct", "d_total_pct", "kept"]]


def transfer_table(v: pd.DataFrame, col: str) -> pd.DataFrame:
    """kind x lambda: mean over images per seed, then mean +- SD over seeds (as text)."""
    per_seed = v.groupby(["kind", "seed", "lmbda"])[col].mean()
    m = per_seed.groupby(["kind", "lmbda"]).agg(["mean", "std", "count"]).reset_index()
    m["txt"] = [
        f"{a:+.3f}" + (f" ± {s:.3f}" if n > 1 else "")
        for a, s, n in zip(m["mean"], m["std"], m["count"], strict=True)
    ]
    return m.pivot(index="kind", columns="lmbda", values="txt")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--transfer", nargs="+")
    ap.add_argument("--matrix")
    ap.add_argument("--rule", default="tmpl&b>-3")
    ap.add_argument(
        "--sparse-kinds", default="fbg_fc8,fbg_fc32,spn82_fc8,spn82_fc32,spn82_fc32-bsd"
    )
    ap.add_argument("--out")
    args = ap.parse_args()
    sparse = set(args.sparse_kinds.split(","))
    pd.set_option("display.width", 200)
    if args.transfer:
        df = pd.concat(
            [pd.read_csv(f, dtype={"stem": str, "set": str}) for f in args.transfer],
            ignore_index=True,
        )
        v = value_rows(df, sparse, args.rule)
        print("A: main-latent bits [%] (mean over images; mean ± SD over seeds)")
        print(transfer_table(v, "d_pct").to_string())
        print("\nA: share of the whole encoder rate [%]")
        print(transfer_table(v, "d_total_pct").to_string())
        kept = v[v.kind.isin(sparse)].groupby("lmbda")["kept"].mean()
        print("\nkept under the gate (mean over images):", kept.round(3).to_dict())
        print("\nA: per image (seed mean), main-latent [%]")
        per = v.groupby(["kind", "stem", "lmbda"])["d_pct"].mean().unstack("lmbda")
        print(per.round(3).to_string())
        # change from lambda 1e-3, per seed: the transfer of more training images (H-LT4)
        ps = v.groupby(["kind", "seed", "lmbda"])["d_pct"].mean().unstack("lmbda")
        ref = ps[1e-3]
        dif = ps.sub(ref, axis=0).groupby("kind").agg(["mean", "std"])
        print("\nA: G(lambda) - G(1e-3) [pt] (mean, SD over seeds)")
        print(dif.round(3).to_string())
        if args.out:
            v.to_csv(args.out, index=False)
    if args.matrix:
        files = sorted(glob.glob(str(PROJECT_ROOT / args.matrix)))
        df = pd.concat([pd.read_csv(f, dtype={"stem": str, "set": str}) for f in files])
        df = df[df.rule == args.rule].copy()  # any rule: every row has the same saved_pct
        df["train_lmbda"] = [float(h.split("_")[0][1:]) for h in df["head"]]
        df["size"] = [h.split("_", 1)[1] for h in df["head"]]
        df["d_pct"] = -df.saved_pct
        print(f"\nC: {len(files)} images; main-latent bits [%], rows = training lambda")
        for size, g in df.groupby("size"):
            mat = g.groupby(["train_lmbda", "lmbda"])["d_pct"].mean().unstack("lmbda")
            print(f"\n{size}: mean over images")
            print(mat.round(3).to_string())
            diag = pd.Series({lam: mat.loc[lam, lam] for lam in mat.columns if lam in mat.index})
            print(f"{size}: transfer loss (entry - diagonal of its test lambda) [pt]")
            print(mat.sub(diag, axis=1).round(3).to_string())
            per = g.pivot_table(index=["stem", "train_lmbda"], columns="lmbda", values="d_pct")
            print(f"{size}: per image")
            print(per.round(3).to_string())


if __name__ == "__main__":
    main()
