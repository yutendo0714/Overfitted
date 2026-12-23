"""Pick the network format per state: Cool-chic's own bitstream, the requantized one in
Cool-chic's format (module steps), or the one with steps per layer (E0061's two runs).

    python scripts/coolchic/format_select.py --layer outputs/E0061/layer-a outputs/E0061/layer-b \\
        --module outputs/E0061/module-a outputs/E0061/module-b

Both formats are requant_layer.py outputs of the same states (result.json per <stem>/lmbda-<x>).
The encoder picks, per state, the option with the lowest encoder-side J (its own estimate, the
exact bits of the bitstream it writes: "keep" = the source bitstream, its enc_saved J); the table
reports the decoded J of the pick against the source bitstream (dJ, %), and how often each option
is picked. Signalling the pick costs at most 2 bits (not counted: 1e-5 % of J). Then the
BD-rate of every option against the source bitstreams, per image with all its lambdas (pchip)
and of the dataset curve (mean MSE, rate pooled: the images of one set have the same size).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

OPTIONS = ("keep", "module", "layer")


def load(dirs: list[Path], fmt: str) -> pd.DataFrame:
    rows = []
    for d in dirs:
        for f in sorted(d.glob("*/lmbda-*/result.json")):
            r = json.loads(f.read_text())
            rows.append(
                {
                    "stem": f.parent.parent.name,
                    "lmbda": r["lmbda"],
                    "ref_loss": r["ref"]["loss"],
                    "ref_psnr": r["ref"]["psnr"],
                    "ref_bpp": r["ref"]["bpp"],
                    "keep_enc": r["enc_saved"]["loss"],
                    f"{fmt}_enc": r["enc_layer"]["loss"],
                    f"{fmt}_loss": r["layer"]["loss"],
                    f"{fmt}_psnr": r["layer"]["psnr"],
                    f"{fmt}_bpp": r["layer"]["bpp"],
                    f"{fmt}_shift": r.get("shift"),
                    f"{fmt}_enc_dJ": r["enc_dJ_pct"],
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    from overfitted.metrics.bdrate import bd_rate

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--layer", nargs="+", type=Path, required=True)
    ap.add_argument("--module", nargs="+", type=Path, required=True)
    args = ap.parse_args()

    lay, mod = load(args.layer, "layer"), load(args.module, "module")
    keys = ["stem", "lmbda"]
    df = lay.merge(mod.drop(columns=["ref_loss", "ref_psnr", "ref_bpp", "keep_enc"]), on=keys)
    if df.empty:
        raise SystemExit("no state has both formats yet")
    df["keep_loss"], df["keep_psnr"], df["keep_bpp"] = df.ref_loss, df.ref_psnr, df.ref_bpp
    enc = df[[f"{o}_enc" for o in OPTIONS]].to_numpy()
    df["pick"] = [OPTIONS[i] for i in enc.argmin(axis=1)]
    for col in ("loss", "psnr", "bpp"):
        df[f"best_{col}"] = [df.at[i, f"{p}_{col}"] for i, p in zip(df.index, df.pick, strict=True)]
    for o in ("module", "layer", "best"):
        df[f"dJ_{o}"] = 100 * (df[f"{o}_loss"] / df.ref_loss - 1)
    # the oracle on the decoded J (what a perfect encoder-side estimate would pick)
    dec = np.stack([df.ref_loss, df.module_loss, df.layer_loss], axis=1)
    df["dJ_oracle"] = 100 * (dec.min(axis=1) / df.ref_loss - 1)

    pd.set_option("display.width", 200)
    g = df.groupby("lmbda")
    out = g[["dJ_module", "dJ_layer", "dJ_best", "dJ_oracle"]].mean()
    out.insert(0, "n", g.size())
    for o in OPTIONS:
        out[f"pick_{o}"] = g.pick.apply(lambda s, o=o: int((s == o).sum()))
    out["worse_layer"] = g.dJ_layer.apply(lambda s: int((s > 0).sum()))
    out["worse_best"] = g.dJ_best.apply(lambda s: int((s > 1e-9).sum()))
    print("mean dJ against the source bitstreams [%] (decoded), and the picks")
    print(out.round(3).to_string())
    per = pd.DataFrame(index=out.index)
    for fmt in ("module", "layer"):
        per[f"{fmt}_shift1"] = g[f"{fmt}_shift"].apply(lambda s: int((s == 1).sum()))
        per[f"{fmt}_better"] = g[f"dJ_{fmt}"].apply(lambda s: int((s < 0).sum()))
        per[f"{fmt}_dec-enc"] = (df[f"dJ_{fmt}"] - df[f"{fmt}_enc_dJ"]).groupby(df.lmbda).mean()
    print("\nper format: states with the +1 shift, better than the source, decoded - estimate")
    print(per.round(3).to_string())

    n_l = df.lmbda.nunique()
    rows = []
    for stem, s in df.groupby("stem"):
        if len(s) < n_l or n_l < 4:
            continue
        s = s.sort_values("lmbda")
        row = {"stem": stem}
        for o in ("module", "layer", "best"):
            row[o] = bd_rate(s.ref_bpp, s.ref_psnr, s[f"{o}_bpp"], s[f"{o}_psnr"])
        rows.append(row)
    if not rows:
        return
    full = df[df.stem.isin([r["stem"] for r in rows])]

    def pooled(prefix: str):
        gg = full.groupby("lmbda")
        mse = gg[f"{prefix}_psnr"].apply(lambda x: np.mean(10 ** (-x / 10)))
        return gg[f"{prefix}_bpp"].mean().to_numpy(), (-10 * np.log10(mse)).to_numpy()

    ra, qa = pooled("ref")
    row = {"stem": "dataset"}
    for o in ("module", "layer", "best"):
        rt, qt = pooled(o)
        row[o] = bd_rate(ra, qa, rt, qt)
    rows.append(row)
    print(f"\nBD-rate against the source bitstreams [%] ({n_l} lambdas)")
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
