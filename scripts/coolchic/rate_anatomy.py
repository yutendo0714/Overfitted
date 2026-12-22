#!/usr/bin/env python
"""E0002: where do Cool-chic's bits go, and how well does its ARM fit the latents?

    python scripts/coolchic/rate_anatomy.py configs/coolchic/E0002_rate-anatomy.yaml

For every finished cc_encode.py workdir listed in the config, writes one row per latent grid to
outputs/<exp_id>/<name>/grids.csv and one row per state to states.csv:

* sizes: bitstream bytes split into header / NN / latents (+ NN bits per module from the TSV),
  latent bits per grid as estimated (float ARM), with the coded fixed-point ARM, and coded total;
* symbols: count, fraction of zeros, mean |y|, ARM top-1 accuracy round(mu) == y;
* concentration: share of the grid's bits carried by symbols costing > 2 bits, and their count;
* calibration: best global scale factor s for b (and the bits saved), heavier-tail mixture,
  and the gap to an empirical conditional histogram over (mu - round(mu), log b) bins.
"""

import argparse
import glob
import math

import pandas as pd
import torch

from overfitted.config import load_config
from overfitted.coolchic.encode import _read_ws_table
from overfitted.coolchic.state import extract_state
from overfitted.dd.mixture import bits, laplace_bin
from overfitted.paths import PROJECT_ROOT
from overfitted.utils.runs import start_run

SCALES = [0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.25, 1.4]


def empirical_conditional_bits(t, mu, b, n_frac=8, n_scale=16):
    """Bits under a histogram of (t - round(mu)) conditioned on (mu - round(mu), log2 b) bins.

    Fitted on the same symbols (optimistic, no model cost): a mis-specification indicator only.
    """
    r = (t - torch.round(mu)).long()
    frac = ((mu - torch.round(mu) + 0.5) * n_frac).long().clamp(0, n_frac - 1)
    lb = torch.log2(b)
    edges = torch.quantile(
        lb.flatten()[:: max(1, lb.numel() // 200000)],
        torch.linspace(0, 1, n_scale + 1, device=b.device)[1:-1],
    )
    sbin = torch.bucketize(lb, edges)
    cell = (frac * n_scale + sbin).flatten()
    r = r.flatten().clamp(-64, 63) + 64
    counts = torch.zeros(n_frac * n_scale, 128, device=t.device)
    counts.index_put_((cell, r), torch.ones_like(r, dtype=torch.float), accumulate=True)
    p = counts[cell, r] / counts[cell].sum(1)
    return float(-torch.log2(p).sum())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)

    workdirs = []
    for pattern in cfg.states:
        workdirs += sorted(glob.glob(str(PROJECT_ROOT / pattern)))
    workdirs = [w for w in workdirs if glob.glob(f"{w}/*results_decoder.tsv")]
    print(f"{len(workdirs)} states", flush=True)
    run = start_run(cfg.exp_id, cfg.name, dict(cfg), job_type="analysis", tags=["anatomy"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    grid_rows, state_rows = [], []
    for i, wd in enumerate(workdirs):
        st = extract_state(wd)
        parts = wd.rstrip("/").split("/")
        stem, lmbda = parts[-2], float(parts[-1].split("-", 1)[1])
        enc = _read_ws_table(next(iter(glob.glob(f"{wd}/*results_encoder.tsv"))))[-1]
        srow = {
            "stem": stem,
            "lmbda": lmbda,
            "n_pixels": st.n_pixels,
            "bytes_total": st.bytes_total,
            "bytes_header": st.bytes_header,
            "bytes_nn": st.bytes_nn,
            "bytes_latent": st.bytes_latent,
            "latent_bits_float": st.latent_bits("float"),
            "latent_bits_fp": st.latent_bits("fp"),
        }
        for k, v in enc.items():
            if k.startswith("residue_") and k.endswith("_rate_bpp"):
                srow["nn_bits_" + k[len("residue_") : -len("_rate_bpp")]] = float(v) * st.n_pixels
        state_rows.append(srow)
        for g in st.grids:
            t = g.y.to(device).float()
            mu, b = g.mu.to(device), g.scale.to(device)
            p = laplace_bin(t, mu, b)
            bb = bits(p)
            row = {
                "stem": stem,
                "lmbda": lmbda,
                "grid": g.name,
                "grid_index": g.index,
                "is_hyper": g.is_hyper,
                "n_symbols": t.numel(),
                "bits_float": float(bb.sum()),
                "bits_fp": float(g.rate_fp.sum()),
                "frac_zero": float((t == 0).float().mean()),
                "mean_abs": float(t.abs().mean()),
                "max_abs": float(t.abs().max()),
                "arm_top1": float((torch.round(mu) == t).float().mean()),
                "mean_log2_b": float(torch.log2(b).mean()),
                "bits_gt2_share": float(bb[bb > 2].sum() / bb.sum().clamp_min(1e-9)),
                "frac_gt2": float((bb > 2).float().mean()),
            }
            sc = {s: float(bits(laplace_bin(t, mu, b * s)).sum()) for s in SCALES}
            best_s = min(sc, key=sc.get)
            row["best_scale"] = best_s
            row["scale_gain_bits"] = sc[1.0] - sc[best_s]
            tail = {
                a: float(bits((1 - a) * p + a * laplace_bin(t, mu, 4 * b)).sum())
                for a in (0.01, 0.03, 0.1)
            }
            row["tail_gain_bits"] = sc[1.0] - min(tail.values())
            if t.numel() >= 4096:
                row["emp_cond_bits"] = empirical_conditional_bits(t, mu, b)
            else:
                row["emp_cond_bits"] = math.nan
            grid_rows.append(row)
        print(f"[{i + 1}/{len(workdirs)}] {stem} lmbda={lmbda:g}", flush=True)

    gdf, sdf = pd.DataFrame(grid_rows), pd.DataFrame(state_rows)
    gdf.to_csv(run.out_dir / "grids.csv", index=False)
    sdf.to_csv(run.out_dir / "states.csv", index=False)
    run.wandb_run.log(
        {
            "grids": __import__("wandb").Table(dataframe=gdf),
            "states": __import__("wandb").Table(dataframe=sdf),
        }
    )
    run.finish({"n_states": len(sdf)})
    print(f"wrote {run.out_dir}", flush=True)


if __name__ == "__main__":
    main()
