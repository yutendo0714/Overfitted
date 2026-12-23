"""Tables for E0060 (qat_finetune.py): J of each variant against the saved state, per image.

    python scripts/coolchic/qat_ft_table.py outputs/E0060/kodak-a outputs/E0060/kodak-b

For every variant, dJ (%) of the encoder-side J against `saved` after RDOQ (`<variant>+rdoq`)
and before it, the change in NN bits, PSNR and latent rate, and for fine-tuned variants the
iteration that gave the best rounded J.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean


def load(dirs: list[str], lmbda: str) -> dict[str, dict]:
    states = {}
    for d in dirs:
        for f in sorted(Path(d).glob(f"*/lmbda-{lmbda}.json")):
            states[f.parent.name] = json.loads(f.read_text())["rows"]
    return states


def pct(a: float, b: float) -> float:
    return (a / b - 1.0) * 100.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--lmbda", default="0.02")
    args = ap.parse_args()

    states = load(args.dirs, args.lmbda)
    images = list(states)
    variants = [v for v in next(iter(states.values())) if v != "saved" and not v.endswith("+rdoq")]
    print(f"{len(images)} states: {' '.join(images)}\n")

    head = "| variant | " + " | ".join(images) + " | mean | improved |"
    print("dJ (%) after RDOQ, vs saved\n")
    print(head)
    print("|---" * (len(images) + 3) + "|")
    for v in variants:
        vals = [
            pct(s[v + "+rdoq"]["loss"], s["saved"]["loss"]) if v + "+rdoq" in s else None
            for s in states.values()
        ]
        done = [x for x in vals if x is not None]
        cells = ["—" if x is None else f"{x:+.2f}" for x in vals]
        m = f"**{mean(done):+.2f}**" if done else "—"
        improved = f"{sum(x < 0 for x in done)}/{len(done)}"
        print(f"| {v} | " + " | ".join(cells) + f" | {m} | {improved} |")

    print("\ndJ (%) before RDOQ, vs saved\n")
    print(head)
    print("|---" * (len(images) + 3) + "|")
    for v in variants:
        vals = [pct(s[v]["loss"], s["saved"]["loss"]) if v in s else None for s in states.values()]
        done = [x for x in vals if x is not None]
        cells = ["—" if x is None else f"{x:+.2f}" for x in vals]
        m = f"{mean(done):+.2f}" if done else "—"
        improved = f"{sum(x < 0 for x in done)}/{len(done)}"
        print(f"| {v} | " + " | ".join(cells) + f" | {m} | {improved} |")

    print("\nmeans after RDOQ (states where the variant finished)\n")
    print("| variant | n | NN bits | dNN bits | table | dPSNR (dB) | latent bpp (%) | best itr |")
    print("|---|---|---|---|---|---|---|---|")
    for v in variants:
        rows = [(s[v + "+rdoq"], s["saved"], s[v]) for s in states.values() if v + "+rdoq" in s]
        if not rows:
            continue
        nn = mean(r["nn_bits"] for r, _, _ in rows)
        dnn = mean(r["nn_bits"] - b["nn_bits"] for r, b, _ in rows)
        table = mean(r["table_bits"] for r, _, _ in rows)
        dpsnr = mean(r["psnr"] - b["psnr"] for r, b, _ in rows)
        dlat = mean(pct(r["latent_bpp"], b["latent_bpp"]) for r, b, _ in rows)
        itrs = [str(p["best_itr"]) for _, _, p in rows if "best_itr" in p]
        print(
            f"| {v} | {len(rows)} | {nn:,.0f} | {dnn:+,.0f} | {table:.0f} | {dpsnr:+.3f} | "
            f"{dlat:+.2f} | {' '.join(itrs) or '—'} |"
        )

    lmbda = float(args.lmbda)
    print("\ndJ after RDOQ split into its terms (pt of the saved J, mean over states)\n")
    print("| variant | NN rate | latent rate | distortion | total |")
    print("|---|---|---|---|---|")
    for v in variants:
        parts = []
        for s in states.values():
            if v + "+rdoq" not in s:
                continue
            r, b = s[v + "+rdoq"], s["saved"]
            j = b["loss"]
            d_nn = lmbda * (r["nn_bpp"] - b["nn_bpp"]) / j * 100
            d_lat = lmbda * (r["latent_bpp"] - b["latent_bpp"]) / j * 100
            d_tot = pct(r["loss"], j)
            parts.append((d_nn, d_lat, d_tot - d_nn - d_lat, d_tot))
        if parts:
            m = [mean(p[i] for p in parts) for i in range(4)]
            print(f"| {v} | " + " | ".join(f"{x:+.2f}" for x in m) + " |")


if __name__ == "__main__":
    main()
