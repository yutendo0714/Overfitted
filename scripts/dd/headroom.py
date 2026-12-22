#!/usr/bin/env python
"""E0003: training-free Dynamic Dictionary headroom on fixed Cool-chic latents.

    python scripts/dd/headroom.py configs/dd/E0003_sweep-v1.yaml [key=value ...]

For every Cool-chic state (a finished cc_encode.py workdir) and every latent grid, re-score the
symbols under the ARM + dictionary mixtures of the sweep (src/overfitted/dd/headroom.py) and
write one row per (state, grid, configuration) with the ideal bits for each alpha to
outputs/<exp_id>/<name>/rows.csv.gz. Summaries are made by scripts/dd/summarize_headroom.py.

Each state is written to outputs/<exp_id>/<name>/parts/<stem>_<lmbda-tag>.csv.gz as soon as it is
done; a restarted sweep skips the states that already have a part. A state that runs out of GPU
memory (the GPU is shared with training jobs) is retried after a pause. The config key max_gb caps
the GPU memory of the process.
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

MAX_ATTEMPTS = 10
RETRY_S = 60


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
    if device == "cuda" and cfg.get("max_gb"):  # share the GPU with training jobs
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, float(cfg.max_gb) * 2**30 / total))
    parts_dir = run.out_dir / "parts"
    parts_dir.mkdir(exist_ok=True)
    parts = []
    t0 = time.time()
    for i, wd in enumerate(workdirs):
        ts = time.time()
        wparts = wd.rstrip("/").split("/")
        part = parts_dir / f"{wparts[-2]}_{wparts[-1]}.csv.gz"
        parts.append(part)
        if part.exists():
            print(f"[{i + 1}/{len(workdirs)}] {part.name} already done", flush=True)
            continue
        for attempt in range(MAX_ATTEMPTS):
            try:
                rows = state_rows(wd, sweep, cfg, device)
                break
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                if attempt == MAX_ATTEMPTS - 1:
                    raise
                print(f"  out of GPU memory, retry {attempt + 1} in {RETRY_S}s", flush=True)
                time.sleep(RETRY_S)
        tmp = part.with_name(part.name + ".tmp")
        pd.DataFrame(rows).to_csv(tmp, index=False, compression="gzip")
        tmp.replace(part)
        print(
            f"[{i + 1}/{len(workdirs)}] {wparts[-2]} {wparts[-1]} {time.time() - ts:.1f}s",
            flush=True,
        )
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    out = run.out_dir / "rows.csv.gz"
    df.to_csv(out, index=False)
    print(f"wrote {out} ({len(df)} rows) in {(time.time() - t0) / 60:.1f} min", flush=True)
    run.finish({"n_states": len(workdirs), "n_rows": len(df), "rows": str(out)})


def state_rows(wd: str, sweep: dict, cfg, device: str) -> list[dict]:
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
    rows = []
    for gi in prepare(state, device, arm=cfg.arm):
        for row in sweep_grid(gi, sweep, seed=int(cfg.seed)):
            rows.append({**meta, **row})
        torch.cuda.empty_cache()
    return rows


if __name__ == "__main__":
    main()
