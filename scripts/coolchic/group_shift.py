"""E0064: the shift of the steps chosen per group instead of for all networks at once.

With the latents fixed (hardround) during the fine-tune and RDOQ, the RD cost splits into
    E = lmbda * latent rate + lmbda / N * (ARM + IFCE bits)          (the entropy model)
    S = MSE + lmbda / N * (synthesis + upsampling bits)               (the synthesis)
    T = lmbda / N * table bits
and E depends only on the ARM and IFCE parameters, S only on the synthesis and upsampling ones.
So the trials that shift every group by the same amount (E0061's `trials`, E0060's layer+<k>+ft)
also give the cost of shifting the two groups by different amounts: E of one trial plus S of the
other (T: the mean of the two trials' tables). Reads the per-state files, so it works while the
runs are still going.

    python scripts/coolchic/group_shift.py --e0061 outputs/E0061/layer-a outputs/E0061/layer-b \\
        --e0060 outputs/E0060/kodak-a outputs/E0060/kodak-b
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

N_PX = {"kodak": 512 * 768}


def terms(r: dict, lmbda: float, n_px: int) -> tuple[float, float, float]:
    mse = r["loss"] - lmbda * (r["latent_bpp"] + r["nn_bpp"])
    e = lmbda * r["latent_bpp"] + lmbda / n_px * (r["bits_arm"] + r["bits_ifce"])
    s = mse + lmbda / n_px * (r["bits_upsampling"] + r["bits_synthesis"])
    t = lmbda / n_px * r["table_bits"]
    return e, s, t


def e0061_states(dirs: list[Path], n_px: int) -> list[dict]:
    out = []
    for d in dirs:
        for f in sorted(d.glob("*/lmbda-*/result.json")):
            res = json.loads(f.read_text())
            if res.get("format", "layer") != "layer" or not res.get("trials"):
                continue
            lm = res["lmbda"]
            trials = {int(k): terms(v, lm, n_px) for k, v in res["trials"].items()}
            out.append({"src": "E0061", "stem": f.parent.parent.name, "lmbda": lm,
                        "ref": res["enc_saved"]["loss"], "trials": trials})  # fmt: skip
    return out


def e0060_states(dirs: list[Path], n_px: int) -> list[dict]:
    out = []
    for d in dirs:
        for f in sorted(d.glob("*/lmbda-*.json")):
            res = json.loads(f.read_text())
            lm, rows = res["lmbda"], res["rows"]
            trials = {}
            for k in range(-2, 5):
                r = rows.get(f"layer+{k}+ft+rdoq")
                if r is not None:
                    trials[k] = terms(r, lm, n_px)
            if len(trials) >= 2:
                out.append({"src": "E0060", "stem": f.parent.name, "lmbda": lm,
                            "ref": rows["saved"]["loss"], "trials": trials})  # fmt: skip
    return out


def analyse(st: dict) -> dict:
    tr, ref = st["trials"], st["ref"]
    uni = min(tr, key=lambda k: sum(tr[k]))

    def cost(a: int, b: int) -> float:  # group E shifted by a, group S by b
        return tr[a][0] + tr[b][1] + (tr[a][2] + tr[b][2]) / 2

    be, bs = min(((a, b) for a in tr for b in tr), key=lambda ab: cost(*ab))
    group = cost(be, bs)
    base = 0 if 0 in tr else min(tr)

    def pt(x: float) -> float:
        return 100 * x / ref

    return {
        "src": st["src"],
        "stem": st["stem"],
        "lmbda": st["lmbda"],
        "uniform": uni,
        "best_E": be,
        "best_S": bs,  # the pair of the lowest predicted cost, the table counted as the mean
        "split": be != bs,
        "dJ_uniform": pt(sum(tr[uni]) - ref),
        "dJ_group": pt(group - ref),
        "gain_pt": pt(group - sum(tr[uni])),
        # what one step coarser does to each group, against the trial with no shift
        "E_shift1_pt": pt(tr[1][0] - tr[base][0]) if 1 in tr else float("nan"),
        "S_shift1_pt": pt(tr[1][1] - tr[base][1]) if 1 in tr else float("nan"),
        "T_shift1_pt": pt(tr[1][2] - tr[base][2]) if 1 in tr else float("nan"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--e0061", nargs="*", type=Path, default=[])
    ap.add_argument("--e0060", nargs="*", type=Path, default=[])
    ap.add_argument("--dataset", default="kodak")
    args = ap.parse_args()
    n_px = N_PX[args.dataset]
    states = e0061_states(args.e0061, n_px) + e0060_states(args.e0060, n_px)
    if not states:
        raise SystemExit("no results yet")
    df = pd.DataFrame([analyse(s) for s in states])
    pd.set_option("display.width", 250)
    print(df.sort_values(["src", "lmbda", "stem"]).round(3).to_string(index=False))
    g = df.groupby(["src", "lmbda"])
    summary = g[["dJ_uniform", "dJ_group", "gain_pt", "E_shift1_pt", "S_shift1_pt",
                 "T_shift1_pt"]].mean()  # fmt: skip
    summary.insert(0, "n", g.size())
    summary.insert(1, "n_split", g["split"].sum())
    print()
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
