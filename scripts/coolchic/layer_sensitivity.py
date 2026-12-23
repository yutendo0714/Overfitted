"""How sensitive is the RD cost to the quantization of each layer, and do steps from that
sensitivity reproduce the searched steps per layer (E0056)?

For each saved state (a cc_encode.py workdir with the full-precision networks), for each group g
of layer_quant (a layer and kind of ARM / IFCE / synthesis, the upsampling module per kind):

  probes     round g alone to steps base_g * 2^j (base_g: the saved module step, j from -2 up,
             within Cool-chic's possible steps; every other parameter at full precision) and
             measure D_g(j) = J_noNN - J_noNN(full precision), J_noNN being the RD cost without
             the network bits (MSE + lmbda * latent rate), and the exact bits of g at that step
             (best exp-Golomb order). The probes stop once D_g exceeds ten times the cost of all
             of g's bits at base_g, or at j = --max-shift.
  s_g        fit of D_g(j) ~ s_g * step^2 / 12 (least squares through 0, probes j <= --fit-max),
             i.e. the cost of a unit variance of uniform rounding noise on g.

Steps per group:
  formula    the high-rate optimum of s_g step^2 / 12 + lmbda n_g (c - log2 step) / N:
             step_g = sqrt(6 lmbda n_g / (N ln2 s_g)), rounded to a power of 2 (log scale)
  separable  argmin_j D_g(j) + lmbda (bits_g(j) + table_g(j)) / N over the probes (the measured
             curves, as if the groups did not interact)
  search     E0056's plan (coordinate descent with the full J of all groups quantized)

  formula+cd1  formula, then one sweep of coordinate descent with +-1 step (layer_quant.search,
             radius 1: about 60 forwards instead of the search's 450 or so)
  module+cd1   the same local sweep from the module steps (control: a cheap search alone)

Each plan is evaluated with every group quantized (best orders, the table counted) before RDOQ,
and formula, formula+cd1 and module+cd1 also after one RDOQ pass (seed 0, as E0056). The J of
saved and of the search plan after RDOQ come from the state and from E0056.

Writes outputs/<exp_id>/<name>/<stem>/lmbda-<x>.json (a rerun skips the states with a result)
and states.csv, and logs the table to wandb.

--probes-only (E0067) stops after the probes and s_g (no plans, no --search needed): about 15 s
per state instead of 5 min. --variant / --rep read encode_batch states (<runs>/<stem>/<variant>/
rep<r>/lmbda-<x>/), e.g. the 100k-iteration HOP of E0040.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import OrderedDict
from pathlib import Path

import torch

from overfitted.coolchic import import_coolchic
from overfitted.coolchic import layer_quant as lq
from overfitted.coolchic.nn_rate import expgolomb_bits


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("exp_id")
    ap.add_argument("--runs", type=Path, required=True, help="e.g. outputs/E0001/kodak")
    ap.add_argument("--images", nargs="+", required=True, help="stems under --runs")
    ap.add_argument("--lmbdas", nargs="+", type=float, required=True)
    ap.add_argument("--search", type=Path, help="E0056 outputs, e.g. outputs/E0056/kodak")
    ap.add_argument("--probes-only", action="store_true", help="only the probes and s_g")
    ap.add_argument("--variant", help="encode_batch variant: <runs>/<stem>/<variant>/rep<r>/")
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--dataset", default="kodak", help="for overfitted.data.list_images")
    ap.add_argument("--name", default="kodak", help="run name: outputs/<exp_id>/<name>/")
    ap.add_argument("--min-shift", type=int, default=-2)
    ap.add_argument("--max-shift", type=int, default=8)
    ap.add_argument("--fit-max", type=int, default=2, help="fit s_g on probes j <= fit-max")
    ap.add_argument("--seed", type=int, default=0, help="RDOQ order")
    args = ap.parse_args()
    if args.search is None and not args.probes_only:
        ap.error("--search is required unless --probes-only")
    return args


def best_bits(ints: torch.Tensor) -> tuple[int, int]:
    """(bits, order) of the cheapest exp-Golomb order."""
    costs = [(int(expgolomb_bits(ints, k).sum()), k) for k in lq.ORDERS]
    return min(costs)


def table_cost(j: int, dk: int) -> int:
    """Approximate table bits of a group overriding its base by (j, dk) (the 'over' flag and the
    two symbols; 1 bit if it keeps the base)."""
    if j == 0 and dk == 0:
        return lq.eg0(0)
    return lq.eg0(1) + lq.eg0(j) + lq.eg0(dk)


def probe(fe, frame, lmbda, cc, plan: lq.Plan, fp, j0: float, args) -> dict:
    """Probes of every group: {key: [(j, D, bits, order), ...]} (D in J units)."""
    from coolchic.nnquant.quantstep import POSSIBLE_Q_STEP

    n_px = frame.data.data.shape[-2] * frame.data.data.shape[-1]
    out = {}
    for g in plan.groups:
        base_q, base_k = plan.base[(g.module, g.kind)]
        allowed = {round(math.log2(float(s))) for s in POSSIBLE_Q_STEP.get_value(g.module, g.kind)}
        x = torch.cat([fp[g.module][n].flatten() for n in g.names])
        bits0, _ = best_bits(torch.round(x / base_q))
        stop = 10 * lmbda * bits0 / n_px
        rows = []
        for j in range(args.min_shift, args.max_shift + 1):
            e = round(math.log2(base_q)) + j
            if e not in allowed:
                continue
            q = 2.0**e
            ints = torch.round(x / q)
            if ints.abs().max() > lq.MAX_INT:
                continue
            p = OrderedDict((k, v.clone()) for k, v in fp[g.module].items())
            for n in g.names:
                p[n] = torch.round(fp[g.module][n] / q) * q
            getattr(cc, g.module).set_param(p)
            d = lq.full_rd(fe, frame, lmbda, 0.0)["loss"] - j0
            bits, k = best_bits(ints)
            rows.append((j, d, bits, k))
            if d > stop:
                break
        getattr(cc, g.module).set_param(fp[g.module])
        out[g.key] = rows
    return out


def fit_s(rows, base_q: float, fit_max: int) -> float:
    pts = [(((base_q * 2.0**j) ** 2) / 12, d) for j, d, _, _ in rows if j <= fit_max]
    num = sum(x * d for x, d in pts)
    den = sum(x * x for x, _ in pts)
    return num / den if den > 0 else 0.0


def set_plan(plan: lq.Plan, steps: dict[str, float]) -> None:
    """Steps per group; orders the cheapest (payload + table, layer_quant.best_order); a step
    that needs too large integers is made coarser."""
    for g in plan.groups:
        plan.step[g.key] = steps[g.key]
    for m in plan.modules:
        while not plan.quantize(m):
            for g in plan.module_groups(m):
                x = torch.cat([plan.fp[m][n].flatten() for n in g.names])
                if (x / plan.step[g.key]).round().abs().max() > lq.MAX_INT:
                    plan.step[g.key] *= 2
    for g in plan.groups:
        plan.best_order(g, plan.integers(g))


def process_state(args, frame, state: Path, search: dict | None, lmbda: float) -> dict:
    from coolchic.component.frame import load_frame_encoder
    from coolchic.nnquant.quantstep import POSSIBLE_Q_STEP

    t0 = time.time()
    device = frame.data.data.device
    n_px = frame.data.data.shape[-2] * frame.data.data.shape[-1]
    fe = load_frame_encoder(str(state / "0000-frame_encoder.pt"))
    fe.to_device(device)
    fe.set_to_eval()
    cc = fe.coolchic_enc["residue"]
    saved = lq.Plan(cc, split=())
    saved.from_module_search()
    j_saved = lq.evaluate(fe, frame, lmbda, saved)
    module = lq.Plan(cc)  # the module steps as the bases of the format
    module.from_module_search()
    cc._load_full_precision_param()
    fp = {m: getattr(cc, m).get_param() for m in cc.modules_to_send}
    j0 = lq.full_rd(fe, frame, lmbda, 0.0)["loss"]
    plan = lq.Plan(cc, fp)
    plan.base = dict(module.base)
    probes = probe(fe, frame, lmbda, cc, plan, fp, j0, args)
    t_probe = time.time() - t0

    groups = {}
    steps = {"formula": {}, "separable": {}}
    if search is not None:
        steps["search"] = {}
    for g in plan.groups:
        base_q, base_k = plan.base[(g.module, g.kind)]
        rows = probes[g.key]
        n = sum(fp[g.module][nm].numel() for nm in g.names)
        s = fit_s(rows, base_q, args.fit_max)
        allowed = sorted(
            round(math.log2(float(q))) for q in POSSIBLE_Q_STEP.get_value(g.module, g.kind)
        )
        lo = max(allowed[0], round(math.log2(base_q)) + args.min_shift)
        hi = min(allowed[-1], round(math.log2(base_q)) + args.max_shift)
        if s > 0:
            e = round(0.5 * math.log2(6 * lmbda * n / (n_px * math.log(2) * s)))
        else:
            e = hi
        steps["formula"][g.key] = 2.0 ** min(max(e, lo), hi)
        split = g.module in plan.split
        sep = min(
            rows,
            key=lambda r: (
                r[1] + lmbda * (r[2] + (table_cost(r[0], r[3] - base_k) if split else 0)) / n_px
            ),
        )
        steps["separable"][g.key] = base_q * 2.0 ** sep[0]
        if search is not None:
            steps["search"][g.key] = 2.0 ** search["steps"][g.key][0]
        groups[g.key] = {
            "n": n,
            "base_log2": round(math.log2(base_q)),
            "s": s,
            "s_per_param": s / n if n else 0.0,
            "probes": rows,
            **{f"{k}_shift": round(math.log2(v[g.key] / base_q)) for k, v in steps.items()},
        }

    res = {"state": str(state), "lmbda": lmbda, "j_full_precision_noNN": j0, "groups": groups}
    rows = {"saved": j_saved}
    if search is None:  # --probes-only
        j_saved["dJ_vs_saved_pct"] = 0.0
        res["rows"] = rows
        res["seconds"] = {"probe": t_probe, "total": time.time() - t0}
        return res
    steps["module"] = {g.key: plan.base[(g.module, g.kind)][0] for g in plan.groups}
    plans = {  # name: (start, local search, RDOQ)
        "formula": ("formula", False, True),
        "separable": ("separable", False, False),
        "search": ("search", False, False),
        "formula+cd1": ("formula", True, True),
        "module+cd1": ("module", True, True),
    }
    for name, (start, local, with_rdoq) in plans.items():
        t1 = time.time()
        set_plan(plan, steps[start])
        if name == "search":  # E0056's orders, as searched
            for g in plan.groups:
                plan.order[g.key] = search["steps"][g.key][1]
        n_fwd = lq.search(fe, frame, lmbda, plan, radius=1, sweeps=1) if local else 0
        rows[name] = {**lq.evaluate(fe, frame, lmbda, plan, live=False), "forwards": n_fwd}
        if local:
            for g in plan.groups:
                base_q = plan.base[(g.module, g.kind)][0]
                groups[g.key][f"{name}_shift"] = round(math.log2(plan.step[g.key] / base_q))
        msg = f"  {name}: J {1000 * rows[name]['loss']:.4f}"
        if with_rdoq:
            lq.rdoq(fe, frame, lmbda, plan, args.seed)
            plan.check_grid()
            rows[name + "+rdoq"] = lq.evaluate(fe, frame, lmbda, plan)
            msg += f" +rdoq {1000 * rows[name + '+rdoq']['loss']:.4f}"
        print(f"{msg} ({n_fwd} forwards, {time.time() - t1:.0f}s)", flush=True)
    rows["search+rdoq"] = search["enc_layer"]
    for r in rows.values():
        r["dJ_vs_saved_pct"] = 100 * (r["loss"] / j_saved["loss"] - 1)
    res["rows"] = rows
    res["seconds"] = {"probe": t_probe, "total": time.time() - t0}
    return res


def main() -> None:
    import pandas as pd
    import wandb

    from overfitted.data import list_images
    from overfitted.utils.runs import start_run

    args = parse_args()
    import_coolchic()
    from coolchic.component.video import frame_to_device
    from coolchic.io.io import load_frame_data_from_file
    from coolchic.utils.codingstructure import CodingStructure

    device = "cuda" if torch.cuda.is_available() else "cpu"
    paths = {p.stem: p for p in list_images(args.dataset)}
    cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    run = start_run(args.exp_id, args.name, cfg, job_type="analysis", tags=["nn-rate"])
    recs, grecs = [], []
    for lmbda in args.lmbdas:
        for stem in args.images:
            out = run.out_dir / stem / f"lmbda-{lmbda:g}.json"
            if out.exists():
                res = json.loads(out.read_text())
            else:
                print(f"{stem} lmbda={lmbda:g}", flush=True)
                cs = CodingStructure(
                    n_frames=1, intra_pos=[0], p_pos=[], seq_name=stem, frame_offset=0
                )
                frame = cs.get_frame_from_coding_order(0)
                frame.set_frame_data(load_frame_data_from_file(str(paths[stem]), 0))
                frame.set_refs_data([])
                frame = frame_to_device(frame, device)
                search = None
                if not args.probes_only:
                    search = json.loads(
                        (args.search / stem / f"lmbda-{lmbda:g}" / "result.json").read_text()
                    )
                state = args.runs / stem
                if args.variant:
                    state = state / args.variant / f"rep{args.rep}"
                res = process_state(args, frame, state / f"lmbda-{lmbda:g}", search, lmbda)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(res, indent=1))
            for name, r in res["rows"].items():
                recs.append({"stem": stem, "lmbda": lmbda, "row": name, **r})
            for key, g in res["groups"].items():
                grecs.append(
                    {"stem": stem, "lmbda": lmbda, "group": key,
                     **{k: v for k, v in g.items() if k != "probes"}}
                )  # fmt: skip
    df = pd.DataFrame(recs)
    df.to_csv(run.out_dir / "states.csv", index=False)
    gdf = pd.DataFrame(grecs)
    gdf.to_csv(run.out_dir / "groups.csv", index=False)
    table = df.pivot_table(index="lmbda", columns="row", values="dJ_vs_saved_pct", aggfunc="mean")
    print(table.round(3).to_string(), flush=True)
    if args.probes_only:
        run.wandb_run.log({"groups": wandb.Table(dataframe=gdf)})
        run.finish({f"n_states_lmbda_{lm:g}": int((df.lmbda == lm).sum()) for lm in args.lmbdas})
        return
    errs = {}
    for name in ("formula", "separable", "formula+cd1", "module+cd1"):
        e = (gdf[f"{name}_shift"] - gdf.search_shift).abs()
        errs[f"{name}_err"] = e
        errs[f"{name}_err_w"] = e * gdf.n  # weighted by the number of parameters
    agree = gdf.assign(**errs).groupby("lmbda")
    summary = agree[[k for k in errs if not k.endswith("_w")]].mean()
    for k in errs:
        if k.endswith("_w"):
            summary[k] = agree[k].sum() / agree["n"].sum()
    print(summary.round(2).to_string(), flush=True)
    run.wandb_run.log({"states": wandb.Table(dataframe=df), "groups": wandb.Table(dataframe=gdf)})
    run.finish({f"lmbda_{lm:g}/{c}": float(v) for lm, r in table.iterrows() for c, v in r.items()})


if __name__ == "__main__":
    main()
