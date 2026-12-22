#!/usr/bin/env python
"""E0016: how far is Cool-chic's coding of the network parameters from their entropy?

    python scripts/coolchic/nn_code_redundancy.py E0016 'outputs/E0001/kodak/*/lmbda-*'

Cool-chic 5.0.1 quantizes the weights and the biases of every module (arm, upsampling,
synthesis, ifce) with a step chosen per (module, weight / bias) and writes the integers with a
static exp-Golomb code whose order is also chosen per (module, weight / bias). This script decodes
the integers from bitstream.cool and, per state and per (module, kind), compares
    eg    exp-Golomb bits (what the bitstream spends; checked against nn_n_bytes)
    h0    n * H(empirical pmf): an ideal static model whose description is free (lower bound)
    kt    sequential adaptive coding with the Krichevsky-Trofimov estimator over [min, max]
          (+ 16 bits to send the range): achievable without any side information
    lap   a zero-mean discretised Laplace with the best scale of a 64-value grid (+ 6 bits)
The integers stay the ones Cool-chic chose for exp-Golomb (quantization steps and RDOQ): a coder
change alone. A better code would also move the RD choice of the steps, not measured here.
Writes outputs/<exp_id>/<name>/{modules,states}.csv and logs them to wandb.
"""

import argparse
import glob
import math
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd
import wandb

from overfitted.coolchic import import_coolchic
from overfitted.coolchic.state import _read_bitstream
from overfitted.utils.runs import start_run

LAPLACE_SCALES = np.exp(np.linspace(math.log(0.05), math.log(500.0), 64))


def eg_bits(x: np.ndarray, k: int) -> np.ndarray:
    """Length of the signed exp-Golomb code of order k (Cool-chic's mapping)."""
    u = np.where(x <= 0, -2 * x, 2 * x - 1) + (1 << k) - 1  # as in encode_exp_golomb
    return 2 * np.floor(np.log2(u + 1)).astype(np.int64) + 1 - k


def h0_bits(x: np.ndarray) -> float:
    _, c = np.unique(x, return_counts=True)
    p = c / c.sum()
    return float(-(c * np.log2(p)).sum())


def kt_bits(x: np.ndarray) -> float:
    """Code length of the sequential KT estimator (order independent) over [min, max]."""
    lo, hi = int(x.min()), int(x.max())
    a = hi - lo + 1
    _, c = np.unique(x, return_counts=True)
    n = len(x)
    ln = math.lgamma(n + a / 2) - math.lgamma(a / 2)
    ln -= sum(math.lgamma(ci + 0.5) - math.lgamma(0.5) for ci in c)
    return ln / math.log(2) + 16.0


def laplace_bits(x: np.ndarray) -> float:
    def cdf(v, b):
        return 0.5 + 0.5 * np.sign(v) * (1 - np.exp(-np.abs(v) / b))

    xs = x.astype(np.float64)
    best = math.inf
    for b in LAPLACE_SCALES:
        p = np.clip(cdf(xs + 0.5, b) - cdf(xs - 0.5, b), 2**-30, 1.0)
        best = min(best, float(-np.log2(p).sum()))
    return best + 6.0


def decode_integers(workdir: Path) -> tuple[list[dict], int, int]:
    """Integers per (module, kind) in bitstream order, with their exp-Golomb order and step."""
    from coolchic.bitstream.neuralnet.expgolomb import decode_exp_golomb
    from coolchic.component.core.coolchic import (
        instantiate_arm_from_cc_param,
        instantiate_ifce_from_cc_param,
        instantiate_syn_from_cc_param,
        instantiate_ups_from_cc_param,
    )
    from coolchic.component.core.types import DescriptorCoolChic, DescriptorNN

    path = workdir / "bitstream.cool"
    raw, cc_header, bytes_nn, n_nn, _ = _read_bitstream(path)
    param = cc_header.get_coolchic_parameter()
    empty = {
        "arm": instantiate_arm_from_cc_param(param),
        "upsampling": instantiate_ups_from_cc_param(param),
        "synthesis": instantiate_syn_from_cc_param(param),
        "ifce": instantiate_ifce_from_cc_param(param),
    }
    cnt_d = cc_header.get_value("nn_expgol_cnt")
    step_d = cc_header.get_value("nn_q_step")
    blocks, count = [], []
    for fnn in fields(DescriptorCoolChic):
        module = empty.get(fnn.name)
        if module is None:
            continue
        for fwb in fields(DescriptorNN):
            n = sum(v.numel() for v in module.get_param(which=fwb.name).values())
            k = int(cnt_d.get_value(fnn.name, fwb.name))
            blocks.append(
                {
                    "module": fnn.name,
                    "kind": fwb.name,
                    "n": n,
                    "eg_order": k,
                    "q_step": float(step_d.get_value(fnn.name, fwb.name)),
                }
            )
            count += [k] * n
    values = decode_exp_golomb(bytes_nn, cc_header.get_value("nn_n_bit_pad"), count)
    ptr = 0
    for b in blocks:
        b["x"] = np.asarray(values[ptr : ptr + b["n"]], dtype=np.int64)
        ptr += b["n"]
    assert ptr == len(values)
    return blocks, 8 * len(raw), 8 * n_nn


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("exp_id")
    ap.add_argument("states", nargs="+")
    ap.add_argument("--name", default="kodak")
    args = ap.parse_args()
    import_coolchic()
    paths = sorted({p for g in args.states for p in glob.glob(g)})
    paths = [Path(p) for p in paths if (Path(p) / "bitstream.cool").exists()]
    run = start_run(args.exp_id, args.name, vars(args), job_type="analysis", tags=["nn-rate"])
    mod_rows, state_rows = [], []
    for wd in paths:
        meta = {"set": wd.parts[-3], "stem": wd.parts[-2], "lmbda": float(wd.name.split("-", 1)[1])}
        blocks, file_bits, nn_bits = decode_integers(wd)
        eg_total, rows = 0.0, []
        for b in blocks:
            x = b.pop("x")
            row = {**meta, **b}
            if b["n"] == 0:
                continue
            row["eg"] = float(eg_bits(x, b["eg_order"]).sum())
            row["h0"] = h0_bits(x)
            row["kt"] = kt_bits(x)
            row["lap"] = laplace_bits(x)
            row["zero_frac"] = float((x == 0).mean())
            row["max_abs"] = int(np.abs(x).max())
            eg_total += row["eg"]
            rows.append(row)
        mod_rows += rows
        # the bitstream pads the exp-Golomb message to whole bytes
        assert 0 <= nn_bits - eg_total < 8, (wd, nn_bits, eg_total)
        st = pd.DataFrame(rows)
        best = st[["kt", "lap"]].min(axis=1).sum()
        state_rows.append(
            {
                **meta,
                "file_bits": file_bits,
                "nn_bits": nn_bits,
                "nn_share": nn_bits / file_bits,
                "eg": eg_total,
                "h0": st.h0.sum(),
                "kt": st.kt.sum(),
                "lap": st.lap.sum(),
                "best": best,
                "save_nn_pct": 100 * (eg_total - best) / eg_total,
                "save_file_pct": 100 * (eg_total - best) / file_bits,
                "save_h0_file_pct": 100 * (eg_total - st.h0.sum()) / file_bits,
            }
        )
        s = state_rows[-1]
        print(
            f"{meta['stem']:>10} {wd.name:>13} nn {s['nn_share']:6.1%} of the file | "
            f"best adaptive saves {s['save_nn_pct']:5.1f}% of the NN bits = "
            f"{s['save_file_pct']:5.2f}% of the file (h0 bound {s['save_h0_file_pct']:5.2f}%)",
            flush=True,
        )
    mdf, sdf = pd.DataFrame(mod_rows), pd.DataFrame(state_rows)
    mdf.to_csv(run.out_dir / "modules.csv", index=False)
    sdf.to_csv(run.out_dir / "states.csv", index=False)
    by_l = sdf.groupby("lmbda")[["nn_share", "save_nn_pct", "save_file_pct", "save_h0_file_pct"]]
    print(by_l.mean().round(4), flush=True)
    m = mdf.groupby(["lmbda", "module", "kind"])[["n", "eg", "h0", "kt", "lap"]].sum()
    m["kt_vs_eg_pct"] = 100 * (m.kt / m.eg - 1)
    m["lap_vs_eg_pct"] = 100 * (m.lap / m.eg - 1)
    print(m.round(1).to_string(), flush=True)
    run.wandb_run.log({"modules": wandb.Table(dataframe=mdf), "states": wandb.Table(dataframe=sdf)})
    run.finish(
        {
            f"lmbda_{lm:g}/{c}": float(v)
            for lm, row in by_l.mean().iterrows()
            for c, v in row.items()
        }
    )


if __name__ == "__main__":
    main()
