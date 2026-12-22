#!/usr/bin/env python
"""E0022: a DD head shared by every image, trained offline on other images (no rate cost).

    python scripts/dd/universal_head.py configs/dd/E0022_universal-head.yaml [key=value ...]

E0019 / E0021 fitted the gate (or the parametric head) on each image and paid for its parameters,
which cancels the gain on Kodak-size images. The head's inputs are normalised decoder-side
features (the ARM's mu and b, the candidates relative to them), so it may transfer between images;
then it can be a fixed part of the decoder, like the Laplace, and costs nothing.

1. For every reference rule, the symbols of the training states (a random subset of each) are
   pooled, and every head of that rule is fitted on the pool (Adam, cosine).
2. Every test state is scored with the shared heads as they are ("univ"), and after adapting some
   of their parameters to the image (cfg "adapt", paid at bits_per_param per adapted parameter).
   Default: only the bias of the last layer ("univ+bias", E0022). E0027 adds every bias, the last
   layer and all the parameters (learned_gate.adapt_params), and "scratch": a head of the same
   spec fitted on the image alone from its usual start (E0021's per-image head, all paid).
One row per (state, references, head, mode) to outputs/<exp_id>/<name>/rows.csv (parts/ per test
state); the heads go to heads/<refs>_<head>.pt, training curves and in-sample gains to wandb.
cfg "heads_from": an earlier run whose heads are evaluated on other test states (no training):
its name in this experiment (e.g. other lambdas) or "<exp_id>/<name>" of another experiment.
cfg "loo_states" (E0028): states that are both trained on and tested, leave-one-image-out: each
is tested with heads trained on train_states + the other loo_states (heads/loo-<stem>/), and
test_states with heads trained on train_states + all of them. The training subset of a state is
drawn once (its seed is its position in train_states + loo_states) and reused by every fold.
cfg "train_gate" (E0036): train only on the symbols a sparse DD keeps, {log2b: tau, skip_flat:
bool} as dd_patch's gate_log2b / skip_flat (evaluate such heads with scripts/dd/sparse_dd.py):
train_per_state of the kept symbols, or with "after: true" the kept ones of the ungated subset
(the symbols an ungated head of the same seed sees there)."""

import argparse
import glob
import time
from pathlib import Path

import pandas as pd
import torch

from overfitted.config import load_config
from overfitted.coolchic.state import extract_state
from overfitted.dd import learned_gate as lg
from overfitted.dd.headroom import _template, prepare
from overfitted.dd.mixture import bits
from overfitted.paths import PROJECT_ROOT
from overfitted.utils.runs import start_run


def workdirs(patterns: list[str]) -> list[str]:
    """Finished states matching the patterns; a pattern without wildcards must be finished
    (e.g. a training state whose encode is still running is an error, not silently left out)."""
    out = []
    for pattern in patterns:
        found = sorted(glob.glob(str(PROJECT_ROOT / pattern)))
        done = [w for w in found if glob.glob(f"{w}/*results_decoder.tsv")]
        if not done and not any(ch in pattern for ch in "*?["):
            raise FileNotFoundError(f"not a finished state: {pattern}")
        out += done
    return out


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
        cand_extra=bool(ref.get("cand_extra", False)),  # heads' spec "cand_extra" (E0032)
    )


def gate_keep(grids, s: lg.Symbols, gate: dict) -> torch.Tensor:
    """The symbols a sparse DD keeps (dd_patch gate_log2b / skip_flat, E0034), in the order of
    collect (grid by grid, raster)."""
    keep = torch.ones(s.n, dtype=torch.bool, device=s.b.device)
    if gate.get("log2b") is not None:
        keep &= torch.log2(s.b) > float(gate["log2b"])
    if gate.get("skip_flat"):
        flat = torch.cat([(_template(gi) == 0).all(0).flatten() for gi in grids])
        keep &= ~flat.to(keep.device)
    return keep


def all_names(ref: dict):
    """The columns of the collected x: the features, then the causal feedback (E0026)."""
    base = lg.FEATURES_SELF if ref["rule"] is None else lg.FEATURES_DICT
    order = lg.FEEDBACK_SELF if ref["rule"] is None else lg.FEEDBACK
    fb = [n for n in order if n in ref.get("feedback", [])]
    return (*base, *fb)


def heads_of(ref: dict, cfg: dict) -> list[dict]:
    return [h for h in cfg["heads"] if ref["name"] in h["refs"]]


def _no_refs(spec: dict) -> dict:
    """A head's spec without the list of references it was trained for."""
    return {k: v for k, v in spec.items() if k != "refs"}


def load_heads(ref: dict, cfg: dict, heads_dir: Path, device: str) -> dict | None:
    """The heads of `ref` saved by an earlier run (None unless all of them are there)."""
    out = {}
    for spec in heads_of(ref, cfg):
        f = heads_dir / f"{ref['name']}_{spec['name']}.pt"
        if not f.exists():
            return None
        ck = torch.load(f, map_location=device)
        if _no_refs(ck["spec"]) != _no_refs(spec):
            raise ValueError(f"{f} was trained with another spec: {ck['spec']}")
        if ck["ref"] != ref:
            raise ValueError(f"{f} was trained with other references: {ck['ref']}")
        other = {k: (v, cfg[k]) for k, v in ck["cfg"].items() if v != cfg[k]}
        if other:
            raise ValueError(f"{f} was trained with other settings (saved, here): {other}")
        model = lg.make_head(
            spec,
            ck["n_in"],
            alpha0=float(cfg["alpha0"]),
            g0=float(cfg["gamma0"]),
            n_codes=ck.get("n_codes", 1),
        ).to(device)
        model.load_state_dict(ck["state_dict"])
        out[spec["name"]] = (spec, model.eval(), ck["d_train"])
    return out


def heads_dir_of(cfg: dict, run, fold: str) -> Path:
    src = cfg.get("heads_from")
    if fold != "all":
        return run.out_dir / "heads" / fold
    if not src:
        return run.out_dir / "heads"
    if "/" in src:  # "<exp_id>/<name>"
        return run.out_dir.parent.parent / src / "heads"
    return run.out_dir.parent / src / "heads"


def train(
    ref: dict,
    cfg: dict,
    train_dirs: list[str],
    device: str,
    run,
    fold: str = "all",
    cache: dict | None = None,
    order: dict | None = None,
) -> dict:
    """Shared heads of the reference rule `ref`, fitted on the pooled training states
    (or those of the run cfg["heads_from"]: evaluation only). cache: (ref, state) -> training
    subset, kept between folds; order: state -> its seed offset (default: its position)."""
    heads_dir = heads_dir_of(cfg, run, fold)
    done = load_heads(ref, cfg, heads_dir, device)
    if done is not None:
        print(f"  {ref['name']}: heads from {heads_dir}", flush=True)
        return done
    if cfg.get("heads_from"):
        raise FileNotFoundError(f"heads_from: not every head of {ref['name']} is in {heads_dir}")
    heads_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    pool, n_state, stems = [], int(cfg["train_per_state"]), []
    for i, wd in enumerate(train_dirs):
        key = (ref["name"], wd)
        if cache is None or key not in cache:
            grids, meta = load(wd, cfg, device)
            s = collect(grids, ref, cfg)
            seed = int(cfg["seed"]) + (i if order is None else order[wd])
            gate = cfg.get("train_gate")
            if not gate:
                idx = lg.subsample_index(s.n, n_state, seed)
            elif gate.get("after"):  # the kept symbols of the ungated subset (E0036's control)
                idx = lg.subsample_index(s.n, n_state, seed)
                idx = idx[gate_keep(grids, s, gate).cpu()[idx]]
            else:  # n_state of the kept symbols
                kept = torch.nonzero(gate_keep(grids, s, gate).cpu()).flatten()
                idx = kept[lg.subsample_index(kept.numel(), n_state, seed)]
            sub = lg.to_device(lg.select(s, idx.to(s.t.device)), "cpu"), meta["stem"]
            if cache is not None:
                cache[key] = sub
            del grids, s
            torch.cuda.empty_cache()
        else:
            sub = cache[key]
        pool.append(lg.with_image(sub[0], i))  # the image of every symbol (image codes)
        stems.append(sub[1])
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
            spec,
            sh.x.shape[1],
            alpha0=float(cfg["alpha0"]),
            g0=float(cfg["gamma0"]),
            n_codes=len(train_dirs),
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
        tag = key if fold == "all" else f"{fold}_{key}"
        torch.save(
            {
                "spec": spec,
                "ref": ref,
                "n_in": sh.x.shape[1],
                "n_codes": len(train_dirs),
                "state_dict": model.state_dict(),
                "d_train": d_train,
                "train_stems": stems,
                "train_gate": cfg.get("train_gate"),
                # what the candidates and the head's outputs mean (coolchic.dd_patch cfg "head")
                "cfg": {k: cfg[k] for k in ("value", "T", "alpha0", "gamma0", "level_by")},
            },
            heads_dir / f"{key}.pt",
        )
        every = max(1, len(hist) // 200)
        for j in range(0, len(hist), every):
            run.wandb_run.log({f"train/{tag}": hist[j], "train_step": j})
        run.wandb_run.summary[f"d_train_pct/{tag}"] = d_train
        print(
            f"  {fold} {ref['name']:>6} {spec['name']:>12} pooled d={d_train:+.3f}% "
            f"({model.n_params()} par, loss {hist[0]:.4f}->{hist[-1]:.4f}) "
            f"{time.time() - t1:.0f}s",
            flush=True,
        )
        heads[spec["name"]] = (spec, model.eval(), d_train)
        del sh
    del s_all
    torch.cuda.empty_cache()
    return heads


def adapt_modes(cfg: dict) -> list[dict]:
    """cfg "adapt": [{name, params, lr, steps[, heads][, holdout]}] ([]: none); params: bias |
    biases | last | all | code (learned_gate.adapt_params, "+" joins groups) or scratch;
    heads: only for these heads; holdout: fitted on a random half of the symbols and scored on
    both halves (ho_* columns, against the shared head on the same half; no d_pct).
    Default (E0022): the last layer's bias, adapt_lr, adapt_steps."""
    if "adapt" in cfg:  # [] or null: the shared heads only
        modes = cfg["adapt"] or []
    else:
        modes = [
            {
                "name": "univ+bias",
                "params": "bias",
                "lr": cfg["adapt_lr"],
                "steps": cfg["adapt_steps"],
            }
        ]
    for m in modes:
        groups = m["params"].split("+")
        if m["name"] == "univ" or not (
            m["params"] == "scratch" or all(g in lg.ADAPT for g in groups)
        ):
            raise ValueError(f"bad adaptation {m}")
    return modes


def adapted(sh: lg.Symbols, spec: dict, shared, mode: dict, cfg: dict, device: str):
    """The head fitted on one image for `mode` and its number of paid parameters."""
    if mode["params"] == "scratch":
        torch.manual_seed(int(cfg["seed"]))
        model = lg.make_head(
            spec, sh.x.shape[1], alpha0=float(cfg["alpha0"]), g0=float(cfg["gamma0"])
        ).to(device)
        params = list(model.parameters())
    else:
        model = lg.for_new_image(shared).train()  # (a zero image code)
        for p in model.parameters():
            p.requires_grad_(False)
        params = lg.adapt_params(model, mode["params"])
        for p in params:
            p.requires_grad_(True)
    lg.fit(
        sh,
        model,
        steps=int(mode["steps"]),
        lr=float(mode["lr"]),
        batch=int(cfg["batch"]),
        params=params,
    )
    return model, sum(p.numel() for p in params)


def halves(s: lg.Symbols, seed: int) -> tuple[lg.Symbols, lg.Symbols]:
    """A random half of an image's symbols to fit on and the other half to score (E0029)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(s.n, generator=gen).to(s.t.device)
    h = s.n // 2
    return lg.select(s, perm[:h].sort().values), lg.select(s, perm[h:].sort().values)


def pct(s: lg.Symbols, model) -> float:
    """Bits of the symbols under the head, relative to the ARM alone [%]."""
    arm = float(bits(s.p_arm).sum())
    return 100 * (lg.total_bits(s, model) - arm) / arm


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
            new = lg.for_new_image(shared)  # with image codes: the zero code (nothing sent)
            scores = [("univ", lg.total_bits(sh, new), 0, {})]
            for mode in adapt_modes(cfg):
                if "code" in mode["params"].split("+") and not spec.get("z_dim"):
                    continue  # (a head without image codes)
                if mode.get("heads") and name not in mode["heads"]:
                    continue
                if not mode.get("holdout"):
                    model, n_paid = adapted(sh, spec, shared, mode, cfg, device)
                    scores.append((mode["name"], lg.total_bits(sh, model), n_paid, {}))
                    del model
                    continue
                # fitted on one half of the symbols, scored on the other: how much of the
                # in-sample gain is structure of the image rather than its noise (E0029)
                fit_on, score_on = halves(sh, int(cfg["seed"]))
                model, n_paid = adapted(fit_on, spec, shared, mode, cfg, device)
                ho = {
                    "ho_pct": pct(score_on, model),
                    "ho_univ_pct": pct(score_on, new),
                    "ho_fit_pct": pct(fit_on, model),
                    "ho_fit_univ_pct": pct(fit_on, new),
                }
                scores.append((mode["name"], float("nan"), n_paid, ho))
                del model, fit_on, score_on
            for mode, mix, n_paid, ho in scores:
                cost = n_paid * float(cfg["bits_per_param"])
                rows.append(
                    {
                        **meta,
                        "refs": ref["name"],
                        "head": name,
                        "kind": spec.get("head", "mix"),
                        "mode": mode,
                        "n_params": new.n_params(),
                        "n_paid": n_paid,
                        "mix_bits": mix,
                        "param_bits": cost,
                        "d_pct": 100 * (mix - arm_bits) / arm_bits,
                        "d_net_pct": 100 * (mix + cost - arm_bits) / arm_bits,
                        "d_train_pct": d_train,
                        **ho,
                    }
                )
            shown = " ".join(
                f"{r['mode']}=held-out {r['ho_pct'] - r['ho_univ_pct']:+.3f}"
                f"/in {r['ho_fit_pct'] - r['ho_fit_univ_pct']:+.3f}"
                if "ho_pct" in r
                else f"{r['mode']}={r['d_net_pct']:+.3f}%"
                for r in rows[-len(scores) :]
            )
            print(f"  {meta['stem']:>18} {ref['name']:>6} {name:>12} {shown} (net)", flush=True)
            del sh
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
    train_dirs = workdirs(c["train_states"])
    test_dirs, loo_dirs = workdirs(c.get("test_states") or []), workdirs(c.get("loo_states") or [])

    def stem(w: str) -> str:
        return w.rstrip("/").split("/")[-2]

    for a, b, what in (
        (train_dirs, test_dirs, "training and test"),
        (train_dirs, loo_dirs, "training and loo"),
        (test_dirs, loo_dirs, "test and loo"),
    ):
        overlap = {stem(w) for w in a} & {stem(w) for w in b}
        if overlap:
            raise ValueError(f"images in both the {what} states: {sorted(overlap)}")
    if loo_dirs and c.get("heads_from"):
        raise ValueError("loo_states train their own heads: no heads_from")
    folds = [("all", train_dirs + loo_dirs, test_dirs)] if test_dirs else []
    for wd in loo_dirs:
        others = [w for w in loo_dirs if stem(w) != stem(wd)]
        folds.append((f"loo-{stem(wd)}", train_dirs + others, [wd]))
    print(
        f"{len(train_dirs)} training states, {len(test_dirs)} test states, "
        f"{len(loo_dirs)} leave-one-out states",
        flush=True,
    )
    run = start_run(c["exp_id"], c["name"], c, job_type="analysis", tags=["dd", "gate"])
    device = c.get("device", "cuda")  # cpu: small checks while the GPU is busy
    if device == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, float(c["max_gb"]) * 2**30 / total))
    (run.out_dir / "heads").mkdir(exist_ok=True)
    run.wandb_run.define_metric("train_step")
    run.wandb_run.define_metric("train/*", step_metric="train_step")
    parts_dir = run.out_dir / "parts"
    parts_dir.mkdir(exist_ok=True)
    order = {w: i for i, w in enumerate(train_dirs + loo_dirs)}
    cache = {} if loo_dirs else None
    parts, n_test = [], sum(len(f[2]) for f in folds)
    for fold, fold_train, fold_test in folds:
        todo = []
        for wd in fold_test:
            wp = wd.rstrip("/").split("/")
            part = parts_dir / f"{wp[-2]}_{wp[-1]}.csv"
            parts.append(part)
            if part.exists():
                print(f"[{len(parts)}/{n_test}] {part.name} already done", flush=True)
            else:
                todo.append((len(parts), wd, part))
        if not todo:
            continue
        trained = {}
        for ref in c["refs"]:
            if heads_of(ref, c):
                trained[ref["name"]] = train(
                    ref, c, fold_train, device, run, fold=fold, cache=cache, order=order
                )
        for i, wd, part in todo:
            wp = wd.rstrip("/").split("/")
            ts = time.time()
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            rows = [r | {"fold": fold} for r in test_rows(wd, c, trained, device)]
            pd.DataFrame(rows).to_csv(part.with_suffix(".tmp"), index=False)
            part.with_suffix(".tmp").replace(part)
            peak = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0
            print(
                f"[{i}/{n_test}] {wp[-2]} {wp[-1]} {time.time() - ts:.0f}s (peak {peak:.2f} GB)",
                flush=True,
            )
        del trained
        torch.cuda.empty_cache()
    text = {"stem": str, "set": str}  # "0828" stays a name
    df = pd.concat([pd.read_csv(p, dtype=text) for p in parts], ignore_index=True)
    out = run.out_dir / "rows.csv"
    df.to_csv(out, index=False)
    import wandb

    run.wandb_run.log({"rows": wandb.Table(dataframe=df)})
    piv = df.dropna(subset=["d_net_pct"]).pivot_table(
        index=["stem"], columns=["refs", "head", "mode"], values="d_net_pct"
    )
    print(piv.round(3).to_string(), flush=True)
    run.finish(
        {"n_train": len(train_dirs), "n_test": n_test, "n_loo": len(loo_dirs), "rows": str(out)}
    )


if __name__ == "__main__":
    main()
