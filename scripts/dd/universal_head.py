#!/usr/bin/env python
"""E0022: a DD head shared by every image, trained offline on other images (no rate cost).

    python scripts/dd/universal_head.py configs/dd/E0022_universal-head.yaml [key=value ...]

E0019 / E0021 fitted the gate (or the parametric head) on each image and paid for its parameters,
which cancels the gain on Kodak-size images. The head's inputs are normalised decoder-side
features (the ARM's mu and b, the candidates relative to them), so it may transfer between images;
then it can be a fixed part of the decoder, like the Laplace, and costs nothing.

1. For every reference rule, the symbols of the training states (a random subset of each) are
   pooled, and every head of that rule is fitted on the pool (Adam, cosine).
2. Every test state is scored with the shared heads as they are ("univ"), and after adapting only
   the bias of the last layer on the image ("univ+bias", paid at bits_per_param per bias).
One row per (state, references, head, mode) to outputs/<exp_id>/<name>/rows.csv (parts/ per test
state); the heads go to heads/<refs>_<head>.pt, training curves and in-sample gains to wandb.
cfg "heads_from": the name of an earlier run of the experiment whose heads are evaluated on
other test states (no training; e.g. other lambdas).
"""

import argparse
import copy
import glob
import time
from pathlib import Path

import pandas as pd
import torch

from overfitted.config import load_config
from overfitted.coolchic.state import extract_state
from overfitted.dd import learned_gate as lg
from overfitted.dd.headroom import prepare
from overfitted.dd.mixture import bits
from overfitted.paths import PROJECT_ROOT
from overfitted.utils.runs import start_run


def workdirs(patterns: list[str]) -> list[str]:
    out = []
    for pattern in patterns:
        out += sorted(glob.glob(str(PROJECT_ROOT / pattern)))
    return [w for w in out if glob.glob(f"{w}/*results_decoder.tsv")]


def load(wd: str, cfg: dict, device: str):
    """Main-latent grids of a state and its metadata."""
    st = extract_state(Path(wd))
    parts = wd.rstrip("/").split("/")
    meta = {"set": parts[-3], "stem": parts[-2], "lmbda": float(parts[-1].split("-", 1)[1])}
    grids = [gi for gi in prepare(st, device, arm=cfg["arm"]) if not gi.grid.is_hyper]
    meta |= {
        "n_pixels": st.n_pixels,
        "arm_bits": sum(float(bits(gi.p_arm).sum()) for gi in grids),
        "n_symbols": sum(g.t.numel() for g in grids),
    }
    return grids, meta


def collect(grids, ref: dict, cfg: dict) -> lg.Symbols:
    rule = None if ref["rule"] is None else dict(ref["rule"])
    return lg.collect(
        grids,
        rule,
        value=cfg["value"],
        T=float(cfg["T"]),
        seed=int(cfg["seed"]),
        level_by=cfg["level_by"],
        feedback=list(ref.get("feedback", [])),
        feedback_radius=int(ref.get("feedback_radius", 8)),
    )


def all_names(ref: dict):
    """The columns of the collected x: the features, then the causal feedback (E0026)."""
    base = lg.FEATURES_SELF if ref["rule"] is None else lg.FEATURES_DICT
    order = lg.FEEDBACK_SELF if ref["rule"] is None else lg.FEEDBACK
    fb = [n for n in order if n in ref.get("feedback", [])]
    return (*base, *fb)


def heads_of(ref: dict, cfg: dict) -> list[dict]:
    return [h for h in cfg["heads"] if ref["name"] in h["refs"]]


def load_heads(ref: dict, cfg: dict, heads_dir: Path, device: str) -> dict | None:
    """The heads of `ref` saved by an earlier run (None unless all of them are there)."""
    out = {}
    for spec in heads_of(ref, cfg):
        f = heads_dir / f"{ref['name']}_{spec['name']}.pt"
        if not f.exists():
            return None
        ck = torch.load(f, map_location=device)
        if ck["spec"] != spec:
            raise ValueError(f"{f} was trained with another spec: {ck['spec']}")
        model = lg.make_head(
            spec, ck["n_in"], alpha0=float(cfg["alpha0"]), g0=float(cfg["gamma0"])
        ).to(device)
        model.load_state_dict(ck["state_dict"])
        out[spec["name"]] = (spec, model.eval(), ck["d_train"])
    return out


def train(ref: dict, cfg: dict, train_dirs: list[str], device: str, run) -> dict:
    """Shared heads of the reference rule `ref`, fitted on the pooled training states
    (or those of the run cfg["heads_from"] of the same experiment: evaluation only)."""
    src = cfg.get("heads_from")
    heads_dir = run.out_dir / "heads" if not src else run.out_dir.parent / src / "heads"
    done = load_heads(ref, cfg, heads_dir, device)
    if done is not None:
        print(f"  {ref['name']}: heads from {heads_dir}", flush=True)
        return done
    if src:
        raise FileNotFoundError(f"heads_from: not every head of {ref['name']} is in {heads_dir}")
    t0 = time.time()
    pool, n_state, stems = [], int(cfg["train_per_state"]), []
    for i, wd in enumerate(train_dirs):
        grids, meta = load(wd, cfg, device)
        s = collect(grids, ref, cfg)
        pool.append(lg.to_device(lg.subsample(s, n_state, seed=int(cfg["seed"]) + i), "cpu"))
        stems.append(meta["stem"])
        del grids, s
        torch.cuda.empty_cache()
    s_all = lg.to_device(lg.concat(pool), device)
    del pool
    print(
        f"  {ref['name']}: pooled {s_all.n} symbols of {len(stems)} states {time.time() - t0:.0f}s",
        flush=True,
    )
    arm_bits = float(bits(s_all.p_arm).sum())
    heads = {}
    for spec in heads_of(ref, cfg):
        t1 = time.time()
        sh, _ = lg.head_symbols(s_all, spec, all_names(ref))
        torch.manual_seed(int(cfg["seed"]))
        model = lg.make_head(
            spec, sh.x.shape[1], alpha0=float(cfg["alpha0"]), g0=float(cfg["gamma0"])
        ).to(device)
        hist = lg.fit(
            sh,
            model,
            steps=int(cfg["train_steps"]),
            lr=float(cfg["train_lr"]),
            batch=int(cfg["batch"]),
        )
        mix = lg.total_bits(sh, model)
        d_train = 100 * (mix - arm_bits) / arm_bits
        key = f"{ref['name']}_{spec['name']}"
        torch.save(
            {
                "spec": spec,
                "ref": ref,
                "n_in": sh.x.shape[1],
                "state_dict": model.state_dict(),
                "d_train": d_train,
                "train_stems": stems,
                # what the candidates and the head's outputs mean (coolchic.dd_patch cfg "head")
                "cfg": {k: cfg[k] for k in ("value", "T", "alpha0", "gamma0", "level_by")},
            },
            run.out_dir / "heads" / f"{key}.pt",
        )
        every = max(1, len(hist) // 200)
        for j in range(0, len(hist), every):
            run.wandb_run.log({f"train/{key}": hist[j], "train_step": j})
        run.wandb_run.summary[f"d_train_pct/{key}"] = d_train
        print(
            f"  {ref['name']:>6} {spec['name']:>12} pooled d={d_train:+.3f}% "
            f"({model.n_params()} par, loss {hist[0]:.4f}->{hist[-1]:.4f}) "
            f"{time.time() - t1:.0f}s",
            flush=True,
        )
        heads[spec["name"]] = (spec, model.eval(), d_train)
        del sh
    del s_all
    torch.cuda.empty_cache()
    return heads


def test_rows(wd: str, cfg: dict, trained: dict, device: str) -> list[dict]:
    grids, meta = load(wd, cfg, device)
    arm_bits = meta["arm_bits"]
    rows = []
    for ref in cfg["refs"]:
        if not heads_of(ref, cfg):
            continue
        t0 = time.time()
        s = collect(grids, ref, cfg)
        for name, (spec, shared, d_train) in trained[ref["name"]].items():
            sh, _ = lg.head_symbols(s, spec, all_names(ref))
            univ = lg.total_bits(sh, shared)
            model = copy.deepcopy(shared).train()
            for p in model.parameters():
                p.requires_grad_(False)
            bias = lg.output_bias(model)
            bias.requires_grad_(True)
            lg.fit(
                sh,
                model,
                steps=int(cfg["adapt_steps"]),
                lr=float(cfg["adapt_lr"]),
                batch=int(cfg["batch"]),
                params=[bias],
            )
            adapted = lg.total_bits(sh, model)
            n_bias = bias.numel()
            for mode, mix, n_paid in (("univ", univ, 0), ("univ+bias", adapted, n_bias)):
                cost = n_paid * float(cfg["bits_per_param"])
                rows.append(
                    {
                        **meta,
                        "refs": ref["name"],
                        "head": name,
                        "kind": spec.get("head", "mix"),
                        "mode": mode,
                        "n_params": shared.n_params(),
                        "n_paid": n_paid,
                        "mix_bits": mix,
                        "param_bits": cost,
                        "d_pct": 100 * (mix - arm_bits) / arm_bits,
                        "d_net_pct": 100 * (mix + cost - arm_bits) / arm_bits,
                        "d_train_pct": d_train,
                    }
                )
            print(
                f"  {meta['stem']:>18} {ref['name']:>6} {name:>12} "
                f"univ={rows[-2]['d_pct']:+.3f}% +bias={rows[-1]['d_net_pct']:+.3f}% (net)",
                flush=True,
            )
            del sh, model
        print(f"  {ref['name']} {time.time() - t0:.0f}s", flush=True)
        del s
        torch.cuda.empty_cache()
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    from omegaconf import OmegaConf

    c = OmegaConf.to_container(cfg, resolve=True)
    train_dirs, test_dirs = workdirs(c["train_states"]), workdirs(c["test_states"])
    overlap = {w.split("/")[-2] for w in train_dirs} & {w.split("/")[-2] for w in test_dirs}
    if overlap:
        raise ValueError(f"images in both the training and the test states: {sorted(overlap)}")
    print(f"{len(train_dirs)} training states, {len(test_dirs)} test states", flush=True)
    run = start_run(c["exp_id"], c["name"], c, job_type="analysis", tags=["dd", "gate"])
    device = "cuda"
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, float(c["max_gb"]) * 2**30 / total))
    (run.out_dir / "heads").mkdir(exist_ok=True)
    run.wandb_run.define_metric("train_step")
    run.wandb_run.define_metric("train/*", step_metric="train_step")
    trained = {}
    for ref in c["refs"]:
        if heads_of(ref, c):
            trained[ref["name"]] = train(ref, c, train_dirs, device, run)
    parts_dir = run.out_dir / "parts"
    parts_dir.mkdir(exist_ok=True)
    parts = []
    for i, wd in enumerate(test_dirs):
        wp = wd.rstrip("/").split("/")
        part = parts_dir / f"{wp[-2]}_{wp[-1]}.csv"
        parts.append(part)
        if part.exists():
            print(f"[{i + 1}/{len(test_dirs)}] {part.name} already done", flush=True)
            continue
        ts = time.time()
        torch.cuda.reset_peak_memory_stats()
        rows = test_rows(wd, c, trained, device)
        pd.DataFrame(rows).to_csv(part.with_suffix(".tmp"), index=False)
        part.with_suffix(".tmp").replace(part)
        peak = torch.cuda.max_memory_allocated() / 2**30
        print(
            f"[{i + 1}/{len(test_dirs)}] {wp[-2]} {wp[-1]} {time.time() - ts:.0f}s "
            f"(peak {peak:.2f} GB)",
            flush=True,
        )
    text = {"stem": str, "set": str}  # "0828" stays a name
    df = pd.concat([pd.read_csv(p, dtype=text) for p in parts], ignore_index=True)
    out = run.out_dir / "rows.csv"
    df.to_csv(out, index=False)
    import wandb

    run.wandb_run.log({"rows": wandb.Table(dataframe=df)})
    piv = df.pivot_table(index=["stem"], columns=["refs", "head", "mode"], values="d_net_pct")
    print(piv.round(3).to_string(), flush=True)
    run.finish({"n_train": len(train_dirs), "n_test": len(test_dirs), "rows": str(out)})


if __name__ == "__main__":
    main()
