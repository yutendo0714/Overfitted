#!/usr/bin/env python
"""Fine-tune finished Cool-chic encodings with several variants (J0+ / J2 / J3 pairs).

    python scripts/coolchic/finetune_batch.py configs/coolchic/E0006_dd-finetune.yaml [k=v ...]

Config: exp_id, image_set, images, lmbdas, source (state workdir template with {set}, {stem},
{lmbda_tag}, relative to outputs/), variants (name, dd, n_soft, n_hard, lr, lr_hard, sr_temp,
noise, modules, seeds, no_compile), n_workers, threads_per_job, wandb_mode.
Each job runs scripts/coolchic/finetune.py in
outputs/<exp_id>/<set>/<stem>/<variant>/seed<k>/<lmbda_tag>/; when it finishes, its training curve
and numbers go to a wandb run (group = exp_id, job_type = finetune) and a row to
outputs/<exp_id>/results.csv. Finished jobs are skipped and jobs whose source state is not
finished yet are left for a later invocation, so the same command can be rerun.
Jobs are ordered lambda-major, then state-major (all variants of one state run together).
"""

import argparse
import concurrent.futures as cf
import json
import signal
import sys
import time
from pathlib import Path

from omegaconf import OmegaConf

from overfitted.config import load_config
from overfitted.coolchic.encode import parse_training_log, run_encode, stop_all, write_csv
from overfitted.coolchic.finetune import FinetuneJob, finetune_job_to_dict, read_finetune
from overfitted.data import list_images
from overfitted.paths import OUTPUT_ROOT
from overfitted.utils.runs import start_run

sys.path.insert(0, str(Path(__file__).resolve().parent))
from encode_batch import append_row, lmbda_tag  # noqa: E402


def build_jobs(cfg) -> list[FinetuneJob]:
    paths = list_images(cfg.image_set)
    by_stem = {p.stem: p for p in paths}
    stems = list(cfg.images) if cfg.get("images") else [p.stem for p in paths]
    jobs = []
    for lmbda in cfg.lmbdas:  # lambda-major: the first lambda of the list is complete first
        for stem in stems:
            tag = lmbda_tag(float(lmbda))
            state = OUTPUT_ROOT / cfg.source.format(set=cfg.image_set, stem=stem, lmbda_tag=tag)
            for v in cfg.variants:
                dd = OmegaConf.to_container(v.dd, resolve=True) if v.get("dd") else None
                for seed in v.get("seeds") or [0]:
                    workdir = (
                        OUTPUT_ROOT / cfg.exp_id / cfg.image_set / stem / v.name / f"seed{seed}"
                    ) / tag
                    jobs.append(
                        FinetuneJob(
                            image=by_stem[stem],
                            lmbda=float(lmbda),
                            state=state,
                            workdir=workdir,
                            dd=dd,
                            n_soft=int(v.get("n_soft", cfg.get("n_soft", 2000))),
                            n_hard=int(v.get("n_hard", cfg.get("n_hard", 500))),
                            lr=float(v.get("lr", cfg.get("lr", 2e-3))),
                            lr_hard=float(v.get("lr_hard", cfg.get("lr_hard", 1e-4))),
                            sr_temp=_pair(v.get("sr_temp", cfg.get("sr_temp"))),
                            noise=_pair(v.get("noise", cfg.get("noise"))),
                            modules=str(v.get("modules", cfg.get("modules", "all"))),
                            seed=int(seed),
                            no_compile=bool(v.get("no_compile", False)),
                        )
                    )
    return jobs


def _pair(v) -> tuple[float, float] | None:
    return None if v is None else (float(v[0]), float(v[1]))


def job_name(job: FinetuneJob, cfg) -> str:
    return str(job.workdir.relative_to(OUTPUT_ROOT / cfg.exp_id))


def log_job(cfg, job: FinetuneJob, timing: dict) -> dict:
    name = job_name(job, cfg)
    curve = parse_training_log(job.log_path)
    write_csv(job.workdir / "train_curve.csv", curve)
    res = read_finetune(job)
    parts = name.split("/")  # <set>/<stem>/<variant>/seed<k>/<lmbda_tag>
    res.update(
        {
            "image_set": cfg.image_set,
            "stem": job.image.stem,
            "variant": parts[2],
            "seed": job.seed,
            "dd": json.dumps(job.dd, sort_keys=True) if job.dd else "",
            "state": str(job.state.relative_to(OUTPUT_ROOT)),
            **timing,
        }
    )
    run = start_run(
        cfg.exp_id,
        name,
        {**finetune_job_to_dict(job), "batch": OmegaConf.to_container(cfg, resolve=True)},
        job_type="finetune",
        tags=[cfg.image_set, "coolchic", "finetune", lmbda_tag(job.lmbda), parts[2]],
        mode=cfg.get("wandb_mode"),
    )
    for r in curve:
        if r["stage"].startswith("train"):
            run.log(
                {f"train/{k}": v for k, v in r.items() if k not in ("stage", "itr")}
                | {"train/phase": int(r["stage"][5:])},
                step=int(r["itr"]),
            )
    run.finish(res)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("overrides", nargs="*", help="OmegaConf dotlist overrides, e.g. n_workers=2")
    ap.add_argument("--dry-run", action="store_true", help="print the jobs and exit")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)

    jobs = build_jobs(cfg)
    todo = [j for j in jobs if not j.is_done()]
    waiting = [j for j in todo if not j.state_ready()]
    todo = [j for j in todo if j.state_ready()]
    print(
        f"{cfg.exp_id}: {len(jobs)} jobs, {len(jobs) - len(todo) - len(waiting)} done, "
        f"{len(waiting)} waiting for their source state, {len(todo)} to run",
        flush=True,
    )
    if args.dry_run:
        for j in todo:
            print(" ".join(j.command()))
        return

    def _interrupt(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _interrupt)
    signal.signal(signal.SIGHUP, _interrupt)

    results_csv = OUTPUT_ROOT / cfg.exp_id / "results.csv"
    results_csv.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    n_done = 0
    pool = cf.ThreadPoolExecutor(max_workers=int(cfg.n_workers))
    futures = {pool.submit(run_encode, j, cfg.get("threads_per_job")): j for j in todo}
    try:
        for fut in cf.as_completed(futures):
            job = futures[fut]
            timing = fut.result()
            if timing["returncode"] is None:
                if timing.get("skipped") == "claimed":
                    print(f"skip {job_name(job, cfg)}: run by another driver", flush=True)
                continue
            n_done += 1
            tag = f"[{n_done}/{len(todo)}] {job_name(job, cfg)}"
            if timing["returncode"] != 0 or not job.is_done():
                print(f"{tag} FAILED rc={timing['returncode']} log={job.log_path}", flush=True)
                continue
            res = log_job(cfg, job, timing)
            append_row(results_csv, res)
            print(
                f"{tag} dJ={res['dJ_pct']:+.3f}% dJ_arm={res['dJ_arm_pct']:+.3f}% "
                f"dPSNR={res['dPSNR_db']:+.3f} wall={timing['wall_s']:.0f}s "
                f"elapsed={(time.time() - t_start) / 60:.1f}min",
                flush=True,
            )
    except KeyboardInterrupt:
        stop_all()
        pool.shutdown(wait=True, cancel_futures=True)
        try:
            print("interrupted: running fine-tunes stopped (their workdirs stay incomplete)")
        except OSError:
            pass
        raise SystemExit(130) from None
    pool.shutdown(wait=True)
    if waiting:
        print(f"{len(waiting)} jobs still wait for their source state: rerun later", flush=True)
    print(f"done in {(time.time() - t_start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
