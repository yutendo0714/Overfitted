#!/usr/bin/env python
"""E0005: learned upper-bound probe on fixed Cool-chic latents (src/overfitted/dd/probe.py).

    python scripts/dd/probe.py configs/dd/E0005_probe.yaml

For every state and every probe configuration, fits a residual corrector on top of Cool-chic's
ARM and reports bits before / after, either on the same symbols ("insample": upper bound that
includes memorisation, parameters not charged) or on held-out 16x16 blocks with early stopping
("holdout": generalisable structure). Writes outputs/<exp_id>/<name>/rows.csv.
"""

import argparse
import dataclasses
import glob
import time

import pandas as pd
import torch
from omegaconf import OmegaConf

from overfitted.config import load_config
from overfitted.coolchic.state import extract_state
from overfitted.dd.probe import build_features, fit
from overfitted.paths import PROJECT_ROOT
from overfitted.utils.runs import start_run


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    probes = OmegaConf.to_container(cfg.probes, resolve=True)

    workdirs = []
    for pattern in cfg.states:
        workdirs += sorted(glob.glob(str(PROJECT_ROOT / pattern)))
    workdirs = [w for w in workdirs if glob.glob(f"{w}/*results_decoder.tsv")]
    print(f"{len(workdirs)} states x {len(probes)} probes", flush=True)
    run = start_run(
        cfg.exp_id, cfg.name, OmegaConf.to_container(cfg), job_type="analysis", tags=["probe"]
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []
    for i, wd in enumerate(workdirs):
        ts = time.time()
        st = extract_state(wd)
        parts = wd.rstrip("/").split("/")
        stem, lmbda = parts[-2], float(parts[-1].split("-", 1)[1])
        cache = {}
        for pr in probes:
            key = (tuple(pr["groups"]), pr.get("ctx_radius", 4))
            if key not in cache:
                cache[key] = build_features(st, device, groups=key[0], ctx_radius=key[1])
            data = cache[key]
            if pr.get("crude"):  # sanity check: start from mu = 0, constant scale
                data = dataclasses.replace(
                    data,
                    mu=torch.zeros_like(data.mu),
                    log_b=torch.full_like(data.log_b, float(data.log_b.mean())),
                )
            fit_kw = {k: pr[k] for k in ("hidden", "layers", "n_mix", "steps", "lr") if k in pr}
            holdout = pr["mode"] == "holdout"
            r = fit(data, holdout=holdout, eval_every=25 if holdout else 0, **fit_kw)
            main_names = [n for n in data.names if n.startswith("y")]
            row = {
                "stem": stem,
                "lmbda": lmbda,
                "probe": pr["name"],
                "mode": pr["mode"],
                "n_params": r["n_params"],
                "old_all": r["old/all"],
                "new_all": r["new/all"],
                "old_main": sum(r[f"old/{n}"] for n in main_names),
                "new_main": sum(r[f"new/{n}"] for n in main_names),
                "old_y0": r["old/y0"],
                "new_y0": r["new/y0"],
                "best_new_all": r.get("best_new/all"),
                "best_step": r.get("best_step"),
            }
            rows.append(row)
        print(
            f"[{i + 1}/{len(workdirs)}] {stem} lmbda={lmbda:g} {time.time() - ts:.0f}s", flush=True
        )
    df = pd.DataFrame(rows)
    df["dR_all"] = 100 * (df.new_all / df.old_all - 1)
    df["dR_best_all"] = 100 * (df.best_new_all / df.old_all - 1)
    df.to_csv(run.out_dir / "rows.csv", index=False)
    summary = df.groupby(["probe", "mode"])[["dR_all", "dR_best_all"]].mean()
    print(summary.to_string(float_format=lambda v: f"{v:+.3f}"))
    import wandb

    run.wandb_run.log({"rows": wandb.Table(dataframe=df)})
    run.finish({"n_states": len(workdirs)})


if __name__ == "__main__":
    main()
