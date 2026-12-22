#!/usr/bin/env python
"""E0003: training-free Dynamic Dictionary headroom on fixed Cool-chic latents.

    python scripts/dd/headroom.py configs/dd/E0003_sweep-v1.yaml [key=value ...]

For every Cool-chic state (a finished cc_encode.py workdir) and every latent grid, re-score the
symbols under the ARM + dictionary mixtures of the sweep (src/overfitted/dd/headroom.py) and
write one row per (state, grid, configuration) with the ideal bits for each alpha to
outputs/<exp_id>/<name>/rows.csv.gz. Summaries are made by scripts/dd/summarize_headroom.py.
"""

import argparse
import glob
import time

import pandas as pd
import torch

from overfitted.config import load_config
from overfitted.coolchic.state import extract_state
from overfitted.dd.headroom import prepare, sweep_grid
from overfitted.paths import PROJECT_ROOT
from overfitted.utils.runs import start_run


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    from omegaconf import OmegaConf

    sweep = OmegaConf.to_container(cfg, resolve=True)

    workdirs = []
    for pattern in cfg.states:
        workdirs += sorted(glob.glob(str(PROJECT_ROOT / pattern)))
    workdirs = [w for w in workdirs if glob.glob(f"{w}/*results_decoder.tsv")]
    print(f"{len(workdirs)} states", flush=True)

    run = start_run(cfg.exp_id, cfg.name, sweep, job_type="analysis", tags=["dd", "headroom"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    all_rows = []
    t0 = time.time()
    for i, wd in enumerate(workdirs):
        ts = time.time()
        state = extract_state(wd)
        parts = wd.rstrip("/").split("/")
        meta = {
            "stem": parts[-2],
            "lmbda": float(parts[-1].split("-", 1)[1]),
            "n_pixels": state.n_pixels,
            "bytes_total": state.bytes_total,
            "bytes_nn": state.bytes_nn,
            "bytes_latent": state.bytes_latent,
            "bytes_header": state.bytes_header,
        }
        for gi in prepare(state, device, arm=cfg.arm):
            for row in sweep_grid(gi, sweep, seed=int(cfg.seed)):
                all_rows.append({**meta, **row})
            torch.cuda.empty_cache()
        print(
            f"[{i + 1}/{len(workdirs)}] {meta['stem']} lmbda={meta['lmbda']:g} "
            f"{time.time() - ts:.1f}s",
            flush=True,
        )
    df = pd.DataFrame(all_rows)
    out = run.out_dir / "rows.csv.gz"
    df.to_csv(out, index=False)
    print(f"wrote {out} ({len(df)} rows) in {(time.time() - t0) / 60:.1f} min", flush=True)
    run.finish({"n_states": len(workdirs), "n_rows": len(df), "rows": str(out)})


if __name__ == "__main__":
    main()
