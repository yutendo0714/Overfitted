#!/usr/bin/env python
"""E0019: can a learned decoder-side gate tell when the dictionary is right? (fixed latents)

    python scripts/dd/learned_gate.py configs/dd/E0019_learned-gate.yaml [key=value ...]

For every state (finished cc_encode workdir) the main latent grids are scored under
    P = (1 - a(x)) P_ARM + a(x) sum_k w_k L(c_k, g(x) b)        (src/overfitted/dd/learned_gate.py)
with a, g from a gate fitted on the image itself: single (one alpha and width), linear, or an MLP,
on candidates from the key search (s32), random offsets (rand8), or none (self: one component
centred on the ARM's mu). Net bits count the gate's parameters at `bits_per_param`, except for
the "free" gate (a larger MLP, not counted: how much the features can tell at all).
One row per (state, references, gate) to outputs/<exp_id>/<name>/rows.csv; a restarted run skips
the states already written to parts/.
"""

import argparse
import dataclasses
import glob
import json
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


def state_rows(wd: str, cfg: dict, device: str) -> list[dict]:
    st = extract_state(Path(wd))
    parts = wd.rstrip("/").split("/")
    meta = {"set": parts[-3], "stem": parts[-2], "lmbda": float(parts[-1].split("-", 1)[1])}
    grids = [gi for gi in prepare(st, device, arm=cfg["arm"]) if not gi.grid.is_hyper]
    arm_bits = sum(float(bits(gi.p_arm).sum()) for gi in grids)
    n_sym = sum(g.t.numel() for g in grids)
    meta |= {"n_pixels": st.n_pixels, "arm_bits": arm_bits, "n_symbols": n_sym}
    rows = []
    for ref in cfg["refs"]:
        t0 = time.time()
        rule = None if ref["rule"] is None else dict(ref["rule"])
        s = lg.collect(grids, rule, value=cfg["value"], T=float(cfg["T"]), seed=int(cfg["seed"]))
        all_names = lg.FEATURES_SELF if rule is None else lg.FEATURES_DICT
        sg = None
        for gsp in cfg["gates"]:
            if gsp.get("refs") and ref["name"] not in gsp["refs"]:
                continue
            # a subset of the features (e.g. only the ARM's: the gate of the fine-tuned DD)
            names = [n for n in all_names if n in gsp.get("features", all_names)]
            x = s.x[:, [all_names.index(n) for n in names]]
            if gsp.get("cands"):  # + the candidate values and weights themselves (E0021)
                x = torch.cat([x, lg.candidate_inputs(s)], 1)
            sg = dataclasses.replace(s, x=x)
            head = gsp.get("head", "mix")
            torch.manual_seed(int(cfg["seed"]))
            if head in ("mix", "mixr"):  # mixr: the ARM component is refined too
                model = lg.Gate(
                    x.shape[1],
                    gsp["kind"],
                    hidden=int(gsp.get("hidden", 8)),
                    alpha0=float(cfg["alpha0"]),
                    g0=float(cfg["gamma0"]),
                    refine=head == "mixr",
                )
            elif head in ("param1", "param2"):  # Gate B: no copy of candidate values
                model = lg.ParamHead(
                    x.shape[1], gsp["kind"], hidden=int(gsp.get("hidden", 8)), n_comp=int(head[-1])
                )
            else:
                raise ValueError(f"unknown head {head!r}")
            model = model.to(device)
            hist = lg.fit(sg, model, steps=int(cfg["steps"]), lr=float(gsp.get("lr", cfg["lr"])))
            mix = lg.total_bits(sg, model)
            n_par = model.n_params()
            cost = 0.0 if gsp.get("free") else n_par * float(cfg["bits_per_param"])
            a = g = torch.full((1,), float("nan"))
            if head in ("mix", "mixr"):
                with torch.no_grad():
                    a, g = model(sg.x[: 2**20])
            coef = ""  # the linear gate's weights, to read which features it uses
            if head == "mix" and gsp["kind"] == "linear" and not gsp.get("cands"):
                wb = torch.cat([model.net.weight, model.net.bias[:, None]], 1).tolist()
                cols = [*names, "bias"]
                coef = json.dumps(
                    {o: dict(zip(cols, r, strict=True)) for o, r in zip("ag", wb, strict=True)}
                )
            row = {
                **meta,
                "refs": ref["name"],
                "gate": gsp["name"],
                "features": "+".join(names) + ("+cands" if gsp.get("cands") else ""),
                "head": head,
                "n_params": n_par,
                "free": bool(gsp.get("free", False)),
                "mix_bits": mix,
                "param_bits": cost,
                "d_pct": 100 * (mix - arm_bits) / arm_bits,
                "d_net_pct": 100 * (mix + cost - arm_bits) / arm_bits,
                "loss_first": hist[0],
                "loss_last": hist[-1],
                "alpha_mean": float(a.mean()),
                "alpha_p90": float(a.quantile(0.9)),
                "gamma_mean": float(g.mean()),
                "coef": coef,
            }
            rows.append(row)
            print(
                f"  {meta['stem']:>18} {ref['name']:>6} {gsp['name']:>8} "
                f"d={row['d_pct']:+.3f}% net={row['d_net_pct']:+.3f}% "
                f"({n_par} par) a~{row['alpha_mean']:.3f} g~{row['gamma_mean']:.2f}",
                flush=True,
            )
        print(f"  {ref['name']} {time.time() - t0:.0f}s", flush=True)
        del s, sg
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
    workdirs = []
    for pattern in c["states"]:
        workdirs += sorted(glob.glob(str(PROJECT_ROOT / pattern)))
    workdirs = [w for w in workdirs if glob.glob(f"{w}/*results_decoder.tsv")]
    print(f"{len(workdirs)} states", flush=True)
    run = start_run(c["exp_id"], c["name"], c, job_type="analysis", tags=["dd", "gate"])
    device = "cuda"
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, float(c["max_gb"]) * 2**30 / total))
    parts_dir = run.out_dir / "parts"
    parts_dir.mkdir(exist_ok=True)
    parts = []
    for i, wd in enumerate(workdirs):
        wp = wd.rstrip("/").split("/")
        part = parts_dir / f"{wp[-2]}_{wp[-1]}.csv"
        parts.append(part)
        if part.exists():
            print(f"[{i + 1}/{len(workdirs)}] {part.name} already done", flush=True)
            continue
        ts = time.time()
        rows = state_rows(wd, c, device)
        pd.DataFrame(rows).to_csv(part.with_suffix(".tmp"), index=False)
        part.with_suffix(".tmp").replace(part)
        print(f"[{i + 1}/{len(workdirs)}] {wp[-2]} {wp[-1]} {time.time() - ts:.0f}s", flush=True)
    text = {"stem": str, "set": str}  # "0828" stays a name
    df = pd.concat([pd.read_csv(p, dtype=text) for p in parts], ignore_index=True)
    out = run.out_dir / "rows.csv"
    df.to_csv(out, index=False)
    import wandb

    run.wandb_run.log({"rows": wandb.Table(dataframe=df)})
    piv = df.pivot_table(index=["stem"], columns=["refs", "gate"], values="d_net_pct")
    print(piv.round(3).to_string(), flush=True)
    run.finish({"n_states": len(workdirs), "rows": str(out)})


if __name__ == "__main__":
    main()
