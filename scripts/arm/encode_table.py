#!/usr/bin/env python
"""E0045: encoder-side RD cost of the shared-ARM encodes and their controls against HOP.

For every image of outputs/<exp>/<set>/<image>/<variant>/rep<k>/lmbda-<l>/ and the plain HOP of
E0001 (same image and lambda), from results_encoder.tsv:

  J = MSE + lambda * rate (Cool-chic's loss / 1000; rate in bpp, the network rate included as
      Cool-chic counts it: 0 for a frozen ARM that is not sent)
  dJ_pct       vs E0001's HOP [%]
  dJ_free_pct  vs E0001's HOP without its ARM + IFCE bits [%] (a per-image ARM sent for free: no
               such codec, a reference)
and the parts: PSNR, latent / network / ARM + IFCE bpp.

    python scripts/arm/encode_table.py --exp E0045 --lmbda 0.02
    python scripts/arm/encode_table.py --exp E0048 --also E0045:hop E0045:hop-armmop \
        --hop E0001 E0045:hop

--also EXP:VARIANT adds another experiment's runs as rows (labelled EXP:VARIANT). --hop names the
HOP samples (E0001, or EXP:VARIANT) whose mean J gives dJ_hop_pct (default: --base alone), as one
from-scratch encode varies by about 1% (E0045).

--true-nn replaces Cool-chic's estimate of the network rate by the bits its bitstream would spend
(overfitted.coolchic.nn_rate: the estimate counts nothing for a zero parameter, the code one bit
or more; this matters for sparse networks such as E0048's L1 difference). A run whose ARM + IFCE
rate is 0 (a frozen shared ARM, not sent) has only its synthesis and upsampling counted.
"""

import argparse
from pathlib import Path

import pandas as pd

from overfitted.paths import OUTPUT_ROOT

ARM_COLS = [
    "residue_arm_weight_rate_bpp",
    "residue_arm_bias_rate_bpp",
    "residue_ifce_weight_rate_bpp",
    "residue_ifce_bias_rate_bpp",
]


TRUE_NN = False  # --true-nn


def read_state(wd: Path) -> dict | None:
    tsv = wd / "0000-results_encoder.tsv"
    if not tsv.is_file():
        return None
    r = pd.read_csv(tsv, sep=r"\s+").iloc[0]
    lmbda = float(r["lmbda"])
    arm = float(sum(r[c] for c in ARM_COLS))
    nn = float(r["nn_bpp"])
    J = float(r["loss"]) / 1000
    if TRUE_NN:
        from overfitted.coolchic.nn_rate import true_nn_bits

        n_pixels = float(r["n_pixels"])
        sent = ("upsampling", "synthesis") + (("arm", "ifce") if arm > 0 else ())
        bits = true_nn_bits(wd, modules=sent)
        true_nn = bits["total"] / n_pixels
        true_arm = (bits.get("arm", 0) + bits.get("ifce", 0)) / n_pixels
        J += lmbda * (true_nn - nn)
        nn, arm = true_nn, (true_arm if arm > 0 else 0.0)
    return {
        "J": J,
        "J_free": J - lmbda * arm,
        "psnr": float(r["psnr_db"]),
        "rate_bpp": float(r["latent_bpp"]) + nn,
        "latent_bpp": float(r["latent_bpp"]),
        "nn_bpp": nn,
        "arm_bpp": arm,
    }


def run_dir(spec: str, set_: str, image: str, tag: str) -> Path:
    """outputs/<EXP>/<set>/<image>/<tag> for a bare EXP (E0001's layout), else
    outputs/<EXP>/<set>/<image>/<VARIANT>/rep0/<tag>."""
    exp, _, variant = spec.partition(":")
    if not variant:
        return OUTPUT_ROOT / exp / set_ / image / tag
    return OUTPUT_ROOT / exp / set_ / image / variant / "rep0" / tag


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--exp", default="E0045")
    ap.add_argument("--set", default="kodak")
    ap.add_argument("--lmbda", type=float, default=0.02)
    ap.add_argument("--base", default="E0001")
    ap.add_argument("--also", nargs="*", default=[], help="EXP:VARIANT runs to add as rows")
    ap.add_argument("--hop", nargs="*", default=None, help="HOP samples for dJ_hop_pct")
    ap.add_argument("--true-nn", action="store_true", help="the bitstream's network bits")
    a = ap.parse_args()
    global TRUE_NN
    TRUE_NN = a.true_nn
    if a.true_nn:
        print("network rate: the bits of Cool-chic's exp-Golomb code (--true-nn)")
    hops = a.hop if a.hop else [a.base]
    tag = f"lmbda-{a.lmbda:g}"
    rows = []
    for wd in sorted((OUTPUT_ROOT / a.exp / a.set).glob(f"*/*/rep*/{tag}")):
        r = read_state(wd)
        if r is None:
            continue
        image, variant, rep = wd.parts[-4], wd.parts[-3], wd.parts[-2]
        base = read_state(OUTPUT_ROOT / a.base / a.set / image / tag)
        if base is None:
            continue
        rows.append(
            {
                "image": image,
                "variant": f"{variant}/{rep}" if rep != "rep0" else variant,
                **r,
                "dJ_pct": 100 * (r["J"] / base["J"] - 1),
                "dJ_free_pct": 100 * (r["J"] / base["J_free"] - 1),
            }
        )
        bases = {row["image"] for row in rows if row["variant"] == f"{a.base}:hop"}
        if image not in bases:
            rows.append(
                {
                    "image": image,
                    "variant": f"{a.base}:hop",
                    **base,
                    "dJ_pct": 0.0,
                    "dJ_free_pct": 100 * (base["J"] / base["J_free"] - 1),
                }
            )
            for spec in a.also:
                o = read_state(run_dir(spec, a.set, image, tag))
                if o is not None:
                    rows.append(
                        {
                            "image": image,
                            "variant": spec,
                            **o,
                            "dJ_pct": 100 * (o["J"] / base["J"] - 1),
                            "dJ_free_pct": 100 * (o["J"] / base["J_free"] - 1),
                        }
                    )
    if not rows:
        print("no finished states")
        return
    df = pd.DataFrame(rows)
    hop_j = {}
    for image in df["image"].unique():
        js = [read_state(run_dir(h, a.set, image, tag)) for h in hops]
        js = [j["J"] for j in js if j is not None]
        hop_j[image] = sum(js) / len(js) if js else float("nan")
        print(f"{image}: HOP mean over {len(js)} of {hops}: J = {hop_j[image]:.6g}")
    df["dJ_hop_pct"] = [100 * (j / hop_j[i] - 1) for i, j in zip(df["image"], df["J"], strict=True)]
    pd.set_option("display.width", 200)
    cols = ["psnr", "latent_bpp", "nn_bpp", "arm_bpp", "rate_bpp", "dJ_pct", "dJ_hop_pct"]
    cols += ["dJ_free_pct"]
    for image, g in df.groupby("image"):
        print(f"\n{image} ({tag}, encoder side)")
        print(g.set_index("variant")[cols].round(4).to_string())
    full = df.groupby("variant").filter(lambda g: g["image"].nunique() == df["image"].nunique())
    if not full.empty:
        print(f"\nmean over the {df['image'].nunique()} images")
        print(full.groupby("variant")[cols].mean().round(4).to_string())


if __name__ == "__main__":
    main()
