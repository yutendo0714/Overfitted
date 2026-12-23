#!/usr/bin/env python
"""E0053: how much of Cool-chic's J the networks take: the rate of each sent network and the cost
of quantizing them, per finished encode and per lambda.

    python scripts/coolchic/nn_share.py E0053 'outputs/E0001/kodak/*/lmbda-*'

J = MSE + lambda * (latent bits + NN bits) / pixels (Cool-chic's loss / 1000), with the NN bits of
the code itself (nn_rate.true_nn_bits; Cool-chic's estimate misses one bit per zero) and MSE and
latent rate after quantization + RDOQ (encode.log, as results_encoder.tsv). Per encode:
    nn_pct, arm_pct, ifce_pct, syn_pct, ups_pct
                lambda * module bits / pixels / J: the share of J that goes into sending the
                module, i.e. how much J would drop if the module were free (an oracle bound)
    quant_pct   J after quantization + RDOQ without the NN rate, minus J of the full-precision
                model at the end of training, over J: what quantizing the networks costs in
                distortion and latent rate, i.e. the most that quantization-aware training of the
                weights could recover besides the rate
Writes outputs/<exp_id>/<name>/states.csv and logs the per-lambda means to wandb.
"""

import argparse
import glob
import re
from pathlib import Path

import pandas as pd
import wandb

from overfitted.coolchic.nn_rate import true_nn_bits
from overfitted.utils.runs import start_run

COLS = ["loss", "nn_bpp", "latent_bpp", "dist_db", "psnr_db", "rate_bpp"]


def _row(line: str) -> dict:
    return dict(zip(COLS, map(float, line.split()[: len(COLS)]), strict=True))


def parse_log(path: Path) -> tuple[dict, dict] | None:
    """(full-precision results at the end of the last training phase, results after RDOQ)."""
    lines = path.read_text().splitlines()
    starts = [i for i, s in enumerate(lines) if s.startswith("Time quantize_model()")]
    ends = [i for i, s in enumerate(lines) if s.startswith("Time rdoq_model()")]
    if not starts or not ends:
        return None
    iq, ir = starts[-1], ends[-1]
    ie = max(i for i in range(iq) if lines[i].startswith("Results at the end of the phase"))
    assert lines[ie + 3].split()[: len(COLS)] == COLS, path
    fp = _row(lines[ie + 4])
    j = ir - 1
    while not re.match(r"^\s*\d", lines[j]):  # last RDOQ row
        j -= 1
    return fp, _row(lines[j])


def mse(db: float) -> float:
    return 10 ** (-db / 10)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("exp_id")
    ap.add_argument("workdirs", nargs="+", help="globs of finished cc_encode.py workdirs")
    ap.add_argument("--name", default="kodak")
    args = ap.parse_args()
    paths = sorted({Path(p) for g in args.workdirs for p in glob.glob(g)})
    paths = [p for p in paths if (p / "0000-frame_encoder.pt").exists()]
    run = start_run(args.exp_id, args.name, vars(args), job_type="analysis", tags=["nn-rate"])
    rows = []
    for wd in paths:
        parsed = parse_log(wd / "encode.log")
        if parsed is None:
            continue
        fp, q = parsed
        res = pd.read_csv(wd / "0000-results_encoder.tsv", sep=r"\s+")
        px = int(res.n_pixels.iloc[0])
        lm = float(res.lmbda.iloc[0])
        # the log's last RDOQ row is what results_encoder.tsv reports
        assert abs(q["psnr_db"] - float(res.psnr_db.iloc[0])) < 1e-3, wd
        bits = true_nn_bits(wd)
        j_lat = mse(q["psnr_db"]) + lm * q["latent_bpp"]
        j = j_lat + lm * bits["total"] / px
        j_fp = mse(fp["psnr_db"]) + lm * fp["latent_bpp"]
        row = {
            "set": wd.parts[-3],
            "stem": wd.parts[-2],
            "lmbda": lm,
            "j": 1000 * j,
            "nn_bits": bits["total"],
            "nn_pct": 100 * lm * bits["total"] / px / j,
            "quant_pct": 100 * (j_lat - j_fp) / j,
            "dpsnr_quant": q["psnr_db"] - fp["psnr_db"],
            "dlatent_quant_pct": 100 * (q["latent_bpp"] / fp["latent_bpp"] - 1),
            "nn_rate_share_pct": 100 * bits["total"] / (bits["total"] + q["latent_bpp"] * px),
        }
        for short, module in [
            ("arm", "arm"),
            ("ifce", "ifce"),
            ("syn", "synthesis"),
            ("ups", "upsampling"),
        ]:
            row[f"{short}_pct"] = 100 * lm * bits.get(module, 0) / px / j
        rows.append(row)
        print(
            f"{row['stem']:>10} lmbda={lm:<7g} NN {row['nn_pct']:5.1f}% of J "
            f"(arm {row['arm_pct']:4.1f} ifce {row['ifce_pct']:4.1f} syn {row['syn_pct']:4.1f} "
            f"ups {row['ups_pct']:4.1f}) quantization {row['quant_pct']:5.2f}%",
            flush=True,
        )
    df = pd.DataFrame(rows)
    df.to_csv(run.out_dir / "states.csv", index=False)
    cols = [
        "nn_pct",
        "arm_pct",
        "ifce_pct",
        "syn_pct",
        "ups_pct",
        "quant_pct",
        "dpsnr_quant",
        "dlatent_quant_pct",
        "nn_rate_share_pct",
    ]
    g = df.groupby("lmbda")
    table = g[cols].mean()
    table.insert(0, "n", g.size())
    table["quant_pct_max"] = g.quant_pct.max()
    print(table.round(3).to_string(), flush=True)
    run.wandb_run.log({"states": wandb.Table(dataframe=df)})
    run.finish({f"lmbda_{lm:g}/{c}": float(v) for lm, r in table.iterrows() for c, v in r.items()})


if __name__ == "__main__":
    main()
