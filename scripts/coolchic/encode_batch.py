#!/usr/bin/env python
"""Encode a set of images x lambdas with Cool-chic, several encodes in parallel on one GPU.

    python scripts/coolchic/encode_batch.py configs/coolchic/E0001_kodak-baseline.yaml \
        [key=value ...]

Each (image, lambda) job runs cc_encode.py in outputs/<exp_id>/<set>/<stem>/lmbda-<l>/. When a job
finishes, its training curve and final numbers go to its own wandb run (group = exp_id) and a row
is appended to outputs/<exp_id>/results.csv. Jobs whose decoder TSV already exists are skipped,
so a stopped batch can be restarted with the same command. Several drivers can share one job
list (e.g. a second one started later with more workers): a job being run by another driver is
skipped (claim file in its workdir).

Job order: image-major (all lambdas of an image together, the default) or, with
order=lambda-major, every image of the first lambda of `lmbdas` before the next lambda.
"""

import argparse
import concurrent.futures as cf
import csv
import json
import signal
import time
from pathlib import Path

from omegaconf import OmegaConf

from overfitted.config import load_config
from overfitted.coolchic.encode import (
    EncodeJob,
    job_to_dict,
    parse_training_log,
    read_results,
    run_encode,
    stop_all,
    write_csv,
)
from overfitted.data import list_images
from overfitted.paths import OUTPUT_ROOT
from overfitted.utils.runs import start_run


def lmbda_tag(lmbda: float) -> str:
    return f"lmbda-{lmbda:g}"


def variants(cfg) -> list[dict]:
    """{name, dd, reps, dec_cfg, extra_args, shared_arm} per variant; a config without `variants`
    is a single plain variant. A variant may set its own dec_cfg / extra_args (default: the
    config's), e.g. another decoder configuration or a larger ARM (E0033), and a frozen shared
    ARM that is not sent (shared_arm: a scripts/arm/shared_arm.py model, E0045; {image} and
    {lmbda} in its path are filled per job), switched to after a training phase (arm_switch,
    E0047), or an ARM sent as a difference from a shared one (delta_arm, E0048), decodable and
    with the exact network rate (delta_codec, E0051; {} for the defaults), an L1 rate proxy
    on the synthesis (syn_l1: {bits: ...}, E0052), and quantization-aware training of the sent
    networks (qat: {shift: ..., modules: [...]}, E0054)."""
    default_reps = int(cfg.get("repeats") or 1)
    base = {"dec_cfg": cfg.dec_cfg, "extra_args": list(cfg.get("extra_args") or [])}
    if not cfg.get("variants"):
        return [
            {
                "name": None,
                "dd": None,
                "reps": default_reps,
                "shared_arm": None,
                "arm_switch": None,
                "delta_arm": None,
                "delta_codec": None,
                "syn_l1": None,
                "qat": None,
                **base,
            }
        ]
    out = []
    for v in cfg.variants:
        dd = OmegaConf.to_container(v.dd, resolve=True) if v.get("dd") else None
        out.append(
            {
                "name": str(v.name),
                "dd": dd,
                "reps": int(v.get("repeats") or default_reps),
                "dec_cfg": v.get("dec_cfg") or base["dec_cfg"],
                "extra_args": list(v.get("extra_args") or base["extra_args"]),
                "shared_arm": v.get("shared_arm"),
                "arm_switch": (
                    OmegaConf.to_container(v.arm_switch, resolve=True)
                    if v.get("arm_switch")
                    else None
                ),
                "delta_arm": (
                    OmegaConf.to_container(v.delta_arm, resolve=True)
                    if v.get("delta_arm")
                    else None
                ),
                "delta_codec": (
                    OmegaConf.to_container(v.delta_codec, resolve=True)
                    if v.get("delta_codec") is not None
                    else None
                ),
                "syn_l1": (
                    OmegaConf.to_container(v.syn_l1, resolve=True) if v.get("syn_l1") else None
                ),
                "qat": OmegaConf.to_container(v.qat, resolve=True) if v.get("qat") else None,
            }
        )
    return out


def shared_arm_path(template: str | None, stem: str, lmbda: float) -> str | None:
    """A variant's shared_arm may name the image and lambda, e.g. the image's own ARM as an
    oracle: "outputs/E0045/arms/own-{image}-lmbda-{lmbda}.pt" (E0045)."""
    if template is None:
        return None
    return str(template).format(image=stem, lmbda=f"{float(lmbda):g}")


def job_tag(job: EncodeJob, cfg) -> str:
    """Path of the job relative to outputs/<exp_id>/: <set>/<stem>[/<variant>/rep<k>]/lmbda-<l>."""
    return str(job.workdir.relative_to(OUTPUT_ROOT / cfg.exp_id))


def build_jobs(cfg) -> list[EncodeJob]:
    paths = list_images(cfg.image_set)
    by_stem = {p.stem: p for p in paths}
    stems = list(cfg.images) if cfg.get("images") else [p.stem for p in paths]
    vs = variants(cfg)
    jobs = []
    # rep-major, then image-major: a first complete pass before any repeat
    for rep in range(max(v["reps"] for v in vs)):
        for stem in stems:
            for v in vs:
                if rep >= v["reps"]:
                    continue
                for lmbda in cfg.lmbdas:
                    workdir = OUTPUT_ROOT / cfg.exp_id / cfg.image_set / stem
                    if v["name"] is not None:
                        workdir = workdir / v["name"] / f"rep{rep}"
                    workdir = workdir / lmbda_tag(lmbda)
                    jobs.append(
                        EncodeJob(
                            image=by_stem[stem],
                            lmbda=float(lmbda),
                            workdir=workdir,
                            dec_cfg=v["dec_cfg"],
                            n_itr=int(cfg.n_itr),
                            extra_args=list(v["extra_args"]),
                            dd=v["dd"],
                            shared_arm=shared_arm_path(v["shared_arm"], stem, lmbda),
                            arm_switch=v["arm_switch"],
                            delta_arm=v["delta_arm"],
                            delta_codec=v["delta_codec"],
                            syn_l1=v["syn_l1"],
                            qat=v["qat"],
                        )
                    )
    if cfg.get("order", "image-major") == "lambda-major":
        # all images of the first lambda of the list first (stable: image order kept inside)
        rank = {float(lm): i for i, lm in enumerate(cfg.lmbdas)}
        jobs.sort(key=lambda j: rank[j.lmbda])
    return jobs


def append_row(path: Path, row: dict) -> None:
    """Add a row to a CSV, rewriting it with the union of columns if the schema grew."""
    rows = list(csv.DictReader(path.open())) if path.exists() else []
    rows.append({k: "" if v is None else v for k, v in row.items()})
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def log_job(cfg, job: EncodeJob, timing: dict) -> dict:
    stem = job.image.stem
    name = job_tag(job, cfg)
    curve = parse_training_log(job.log_path)
    write_csv(job.workdir / "train_curve.csv", curve)
    res = read_results(job)
    parts = name.split("/")
    res.update(
        {
            "image_set": cfg.image_set,
            "stem": stem,
            "variant": parts[2] if len(parts) == 5 else "",
            "rep": parts[3] if len(parts) == 5 else "",
            "dd": json.dumps(job.dd, sort_keys=True) if job.dd else "",
            **timing,
        }
    )
    run = start_run(
        cfg.exp_id,
        name,
        {**job_to_dict(job), "batch": dict(cfg)},
        job_type="encode",
        tags=[cfg.image_set, "coolchic", lmbda_tag(job.lmbda)],
        mode=cfg.get("wandb_mode"),
    )
    train_rows = [r for r in curve if r["stage"].startswith("train")]
    for r in train_rows:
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
    print(f"{cfg.exp_id}: {len(jobs)} jobs, {len(jobs) - len(todo)} already done", flush=True)
    if args.dry_run:
        for j in todo:
            print(" ".join(j.command()))
        return

    def _interrupt(signum, frame):
        raise KeyboardInterrupt

    # tmux kill-window sends SIGHUP; kill sends SIGTERM: stop the encodes in all cases
    signal.signal(signal.SIGTERM, _interrupt)
    signal.signal(signal.SIGHUP, _interrupt)

    results_csv = OUTPUT_ROOT / cfg.exp_id / "results.csv"
    t_start = time.time()
    n_done = 0
    pool = cf.ThreadPoolExecutor(max_workers=int(cfg.n_workers))
    futures = {pool.submit(run_encode, j, cfg.get("threads_per_job")): j for j in todo}
    try:
        for fut in cf.as_completed(futures):
            job = futures[fut]
            timing = fut.result()
            if timing["returncode"] is None:  # stopping, or finished/run by another driver
                if timing.get("skipped") == "claimed":
                    print(f"skip {job_tag(job, cfg)}: run by another driver", flush=True)
                continue
            n_done += 1
            tag = f"[{n_done}/{len(todo)}] {job_tag(job, cfg)}"
            if timing["returncode"] != 0 or not job.is_done():
                print(f"{tag} FAILED rc={timing['returncode']} log={job.log_path}", flush=True)
                continue
            res = log_job(cfg, job, timing)
            append_row(results_csv, res)
            elapsed = time.time() - t_start
            print(
                f"{tag} psnr={res['psnr_db']:.3f} bpp={res['rate_bpp']:.4f} "
                f"wall={timing['wall_s']:.0f}s elapsed={elapsed / 60:.1f}min",
                flush=True,
            )
    except KeyboardInterrupt:
        # stop first: stdout may be a pipe (tee) that died with the same Ctrl-C
        stop_all()
        pool.shutdown(wait=True, cancel_futures=True)
        try:
            print("interrupted: running encodes stopped (their workdirs stay incomplete)")
        except OSError:
            pass
        raise SystemExit(130) from None
    pool.shutdown(wait=True)
    print(f"done in {(time.time() - t_start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
