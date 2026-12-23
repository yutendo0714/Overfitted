"""Coarser NN steps after training, with a short quantization-aware fine-tune to win back the loss.

Cool-chic picks the steps of its networks after training, for full-precision networks that were
never fit to a grid (one step per module and kind; layer_quant: one per layer), and RDOQ then
moves single integers. One step coarser saves about a bit per parameter, but the plain rounding
costs more than that. Here the networks are first fine-tuned at the coarser steps (forward on the
rounded parameters, straight-through gradient), with the latents fixed, and only then rounded and
RDOQ'd. For each saved state (a cc_encode.py workdir with the full-precision networks) and each
variant <steps>+<shift>[+<ft>]:

  steps   module   Cool-chic's module steps (the state's own search; Cool-chic's format, no table)
          layer    the steps per layer of E0056 (--layer-plans; layer_quant's format, its table)
  shift   every group that many steps coarser (within Cool-chic's possible steps); or per
          module, a<n>i<n>u<n>s<n> for the ARM, IFCE, upsampling and synthesis (a module left
          out: 0), e.g. layer+s1+ft coarsens only the synthesis
  ft      ft       --ft-itr iterations of Adam on the network parameters at the rounded values
                   (straight-through), loss = distortion + lmbda * latent rate (hardround
                   latents, no gradient to them), cosine learning rate from --lr to --lr / 100,
                   keeping the parameters of the best rounded RD cost (checked every --eval-every)
          ft-fp    control: the same fine-tune on the full-precision parameters (no rounding in
                   the forward), the best rounded RD cost kept likewise
          ft-lat   as ft, and the latents trained too: rounded in the forward, the gradient of
                   softround at temperature --t-lat in the backward (Cool-chic's "ste"), learning
                   rate --lr-lat on the same cosine; the best latents are kept with the networks
          ftg      as ft, but the best point is kept per group: the ARM and IFCE parameters of
                   the lowest latent rate, the synthesis and upsampling ones of the lowest
                   distortion (with the latents fixed, the two groups do not interact, E0064)

then rounding to the steps (orders: the cheapest), RDOQ (--rdoq-passes, seed 0, 1, ...), and the
encoder-side RD cost (exact NN bits; E0056 found it within 0.01 pt of the decoded one on average).
The fine-tune runs in Cool-chic's training mode, because the eval mode rounds the decoded image
to 8 bits, which has no gradient to the synthesis.

Writes outputs/<exp_id>/<name>/<stem>/lmbda-<x>.json (a rerun skips the states with a result)
and states.csv, and logs the table to wandb.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

import torch

from overfitted.coolchic import import_coolchic
from overfitted.coolchic import layer_quant as lq

PREFIX = "coolchic_enc.residue."


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("exp_id")
    ap.add_argument("--runs", type=Path, required=True, help="e.g. outputs/E0001/kodak")
    ap.add_argument("--images", nargs="+", required=True, help="stems under --runs")
    ap.add_argument("--lmbdas", nargs="+", type=float, required=True)
    ap.add_argument("--layer-plans", type=Path, help="E0056 outputs, e.g. outputs/E0056/kodak")
    ap.add_argument("--variants", nargs="+", required=True, help="e.g. module+0 layer+1+ft")
    ap.add_argument("--dataset", default="kodak", help="for overfitted.data.list_images")
    ap.add_argument("--name", default="kodak", help="run name: outputs/<exp_id>/<name>/")
    ap.add_argument("--ft-itr", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--rdoq-passes", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0, help="RDOQ order of the first pass")
    ap.add_argument("--lr-lat", type=float, default=1e-4, help="ft-lat: latents' learning rate")
    ap.add_argument("--t-lat", type=float, default=0.3, help="ft-lat: softround temperature")
    return ap.parse_args()


SHIFT_CODES = {"a": "arm", "i": "ifce", "u": "upsampling", "s": "synthesis"}


def parse_shift(tok: str) -> dict[str, int]:
    """'1' -> every module one step coarser; 'a0s2' -> ARM 0, synthesis 2, the others 0."""
    if re.fullmatch(r"-?\d+", tok):
        return {m: int(tok) for m in SHIFT_CODES.values()}
    pairs = re.findall(r"([aius])(-?\d+)", tok)
    if not pairs or "".join(c + n for c, n in pairs) != tok:
        raise ValueError(f"shift {tok!r}")
    shift = {m: 0 for m in SHIFT_CODES.values()}
    for c, n in pairs:
        shift[SHIFT_CODES[c]] = int(n)
    return shift


FT_MODES = ("", "ft", "ft-fp", "ft-lat", "ftg")
GROUP_E = ("arm", "ifce")  # the entropy model: only the latent rate depends on it


def parse_variant(v: str) -> tuple[str, dict[str, int], str]:
    parts = v.split("+")
    steps, shift = parts[0], parse_shift(parts[1])
    ft = parts[2] if len(parts) > 2 else ""
    if steps not in ("module", "layer") or ft not in FT_MODES or len(parts) > 3:
        raise ValueError(f"variant {v!r}")
    return steps, shift, ft


def rd_no_nn(fe, frame, lmbda: float) -> torch.Tensor:
    """Distortion + lmbda * latent rate of the current forward (hardround latents)."""
    from coolchic.training.loss import loss_function

    out = fe.forward(
        reference_frames=[r.data for r in frame.refs_data],
        quantizer_noise_type="none",
        quantizer_type="hardround",
        AC_MAX_VAL=-1,
        flag_additional_outputs=False,
    )
    lo = loss_function(
        decoded_image=out.decoded_image,
        rate_latent_bit=out.rate,
        target_image=frame.data.data,
        dist_weight={"mse": 1.0},
        lmbda=lmbda,
        total_rate_nn_bit=0.0,
        compute_logs=False,
    )
    return lo.loss


def finetune(fe, frame, lmbda: float, plan: lq.Plan, mode: str, args) -> dict:
    """Fine-tune the network parameters from plan.fp at the plan's steps (mode 'ft': rounded
    forward, straight-through; 'ft-fp': full precision forward; 'ft-lat': as 'ft' with the latents
    trained too); leaves the parameters of the best rounded RD cost (without the network bits) in
    plan.fp and in the networks (and the latents of that point in the encoder, for 'ft-lat'; for
    'ftg' the point of each group's own term)."""
    params = dict(fe.named_parameters())
    lat = {k: p for k, p in params.items() if ".latent_grids." in k} if mode == "ft-lat" else {}
    step_of, nn = {}, {}
    for g in plan.groups:
        for n in g.names:
            full = PREFIX + g.module + "." + n
            step_of[full] = plan.step[g.key]
            nn[full] = params[full]
            nn[full].data.copy_(plan.fp[g.module][n])

    def rounded(ste: bool) -> dict:
        if ste:
            return {k: p + (torch.round(p / step_of[k]) * step_of[k] - p).detach()
                    for k, p in nn.items()}  # fmt: skip
        return {k: torch.round(p.detach() / step_of[k]) * step_of[k] for k, p in nn.items()}

    def score() -> tuple[float, float]:
        """(distortion, lmbda * latent rate) at the rounded parameters."""
        fe.set_to_eval()
        with torch.no_grad():
            return _rounded_rd(fe, frame, lmbda, rounded(False), parts=True)

    def snapshot(keys=None) -> dict:
        both = {**nn, **lat}
        return {k: p.detach().clone() for k, p in both.items() if keys is None or k in keys}

    e_keys = {k for k in nn if k[len(PREFIX) :].split(".")[0] in GROUP_E}
    s_keys = set(nn) - e_keys
    d0, r0 = score()
    start = d0 + r0
    best = (start, snapshot(), 0)
    best_e, best_s = (r0, snapshot(e_keys), 0), (d0, snapshot(s_keys), 0)
    if lat:  # the same cosine (to 1/100 of the start) on both learning rates
        opt = torch.optim.Adam([{"params": list(nn.values()), "lr": args.lr},
                                {"params": list(lat.values()), "lr": args.lr_lat}])  # fmt: skip
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda i: 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * i / args.ft_itr))
        )
        kw = {"quantizer_type": "ste", "soft_round_temperature": torch.tensor(args.t_lat)}
    else:
        opt = torch.optim.Adam(list(nn.values()), lr=args.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.ft_itr, eta_min=args.lr / 100)
        kw = {}
    trace = []
    for it in range(1, args.ft_itr + 1):
        fe.set_to_train()  # no 8-bit rounding of the decoded image; latents still hardround
        if mode in ("ft", "ft-lat", "ftg"):
            loss = _rounded_rd(fe, frame, lmbda, rounded(True), grad=True, **kw)
        else:
            loss = rd_no_nn(fe, frame, lmbda)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if it % args.eval_every == 0 or it == args.ft_itr:
            d, r = score()
            trace.append((it, d + r))
            if d + r < best[0]:
                best = (d + r, snapshot(), it)
            if r < best_e[0]:
                best_e = (r, snapshot(e_keys), it)
            if d < best_s[0]:
                best_s = (d, snapshot(s_keys), it)
    info = {"start": start, "best": best[0], "best_itr": best[2], "trace": trace}
    if mode == "ftg":
        best = (best_e[0] + best_s[0], {**best_e[1], **best_s[1]}, None)
        info.update(best=best[0], best_itr=f"E{best_e[2]}/S{best_s[2]}", joint_best=info["best"],
                    joint_best_itr=info["best_itr"])  # fmt: skip
    fe.set_to_eval()
    with torch.no_grad():
        for k, v in best[1].items():
            {**nn, **lat}[k].data.copy_(v)
    plan.fp = {m: getattr(plan.cc, m).get_param() for m in plan.modules}
    return info


def _kw(frame) -> dict:
    return {
        "reference_frames": [r.data for r in frame.refs_data],
        "quantizer_noise_type": "none",
        "quantizer_type": "hardround",
        "AC_MAX_VAL": -1,
        "flag_additional_outputs": False,
    }


def _rounded_rd(fe, frame, lmbda: float, params: dict, grad: bool = False, parts=False, **kw):
    """rd_no_nn with the given network parameters substituted (torch.func.functional_call);
    kw overrides the forward's arguments (e.g. the latents' quantizer). parts: the pair
    (distortion, lmbda * latent rate) instead of their sum."""
    from coolchic.training.loss import loss_function

    out = torch.func.functional_call(fe, params, args=(), kwargs={**_kw(frame), **kw})
    lo = loss_function(
        decoded_image=out.decoded_image,
        rate_latent_bit=out.rate,
        target_image=frame.data.data,
        dist_weight={"mse": 1.0},
        lmbda=lmbda,
        total_rate_nn_bit=0.0,
        compute_logs=False,
    )
    if parts:
        return lo.dist, lmbda * lo.rate_bpp
    return lo.loss if grad else float(lo.loss)


def make_plan(
    cc, fp, saved: lq.Plan, layered: lq.Plan, steps: str, shift: dict[str, int], search
) -> lq.Plan:
    from coolchic.nnquant.quantstep import POSSIBLE_Q_STEP

    plan = lq.Plan(cc, {m: {k: v.clone() for k, v in d.items()} for m, d in fp.items()},
                   split=() if steps == "module" else lq.SPLIT)  # fmt: skip
    plan.base = dict((saved if steps == "module" else layered).base)
    for g in plan.groups:
        if steps == "module":
            e = round(math.log2(plan.base[(g.module, g.kind)][0]))
        else:
            e = round(search["steps"][g.key][0])
        allowed = [round(math.log2(float(s))) for s in POSSIBLE_Q_STEP.get_value(g.module, g.kind)]
        plan.step[g.key] = 2.0 ** min(max(e + shift[g.module], min(allowed)), max(allowed))
    return plan


def finish(fe, frame, lmbda: float, plan: lq.Plan) -> bool:
    """Round to the steps (coarser where the integers would be too large) and take the cheapest
    orders."""
    for m in plan.modules:
        while not plan.quantize(m):
            for g in plan.module_groups(m):
                x = torch.cat([plan.fp[m][n].flatten() for n in g.names])
                if (x / plan.step[g.key]).round().abs().max() > lq.MAX_INT:
                    plan.step[g.key] *= 2
    for g in plan.groups:
        plan.best_order(g, plan.integers(g))
    return True


def process_state(args, frame, state: Path, search, lmbda: float) -> dict:
    from coolchic.component.frame import load_frame_encoder

    fe = load_frame_encoder(str(state / "0000-frame_encoder.pt"))
    fe.to_device(frame.data.data.device)
    fe.set_to_eval()
    cc = fe.coolchic_enc["residue"]
    saved = lq.Plan(cc, split=())
    saved.from_module_search()
    layered = lq.Plan(cc)
    layered.from_module_search()
    rows = {"saved": lq.evaluate(fe, frame, lmbda, saved)}
    print(f"  saved: J {1000 * rows['saved']['loss']:.4f}", flush=True)
    cc._load_full_precision_param()
    fp = {m: getattr(cc, m).get_param() for m in cc.modules_to_send}
    latents = [g.detach().clone() for g in cc.latent_grids]
    for v in args.variants:
        t0 = time.time()
        steps, shift, ft = parse_variant(v)
        for m in cc.modules_to_send:  # every variant starts from the full-precision networks
            getattr(cc, m).set_param(fp[m])
        with torch.no_grad():  # and from the saved latents (ft-lat changes them)
            for g, x in zip(cc.latent_grids, latents, strict=True):
                g.copy_(x)
        plan = make_plan(cc, fp, saved, layered, steps, shift, search)
        info = finetune(fe, frame, lmbda, plan, ft, args) if ft else {}
        finish(fe, frame, lmbda, plan)
        rows[v] = {**lq.evaluate(fe, frame, lmbda, plan, live=False), **info}
        for p in range(1, args.rdoq_passes + 1):
            lq.rdoq(fe, frame, lmbda, plan, args.seed + p - 1)
            plan.check_grid()
        rows[v + "+rdoq"] = lq.evaluate(fe, frame, lmbda, plan)
        rows[v + "+rdoq"]["steps"] = {
            k: round(math.log2(q)) for k, (q, _) in plan.as_dict().items()
        }
        print(
            f"  {v}: J {1000 * rows[v]['loss']:.4f} +rdoq {1000 * rows[v + '+rdoq']['loss']:.4f} "
            f"nn {rows[v + '+rdoq']['nn_bits']} psnr {rows[v + '+rdoq']['psnr']:.3f}"
            + (f" (ft best @ {info['best_itr']})" if ft else "")
            + f" [{time.time() - t0:.0f}s]",
            flush=True,
        )
    ref = rows["saved"]["loss"]
    for r in rows.values():
        r["dJ_vs_saved_pct"] = 100 * (r["loss"] / ref - 1)
    return {"state": str(state), "lmbda": lmbda, "rows": rows}


def main() -> None:
    import pandas as pd
    import wandb

    from overfitted.data import list_images
    from overfitted.utils.runs import start_run

    args = parse_args()
    for v in args.variants:
        parse_variant(v)
    import_coolchic()
    from coolchic.component.video import frame_to_device
    from coolchic.io.io import load_frame_data_from_file
    from coolchic.utils.codingstructure import CodingStructure

    device = "cuda" if torch.cuda.is_available() else "cpu"
    paths = {p.stem: p for p in list_images(args.dataset)}
    cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    run = start_run(args.exp_id, args.name, cfg, job_type="analysis", tags=["nn-rate"])
    recs = []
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
                if args.layer_plans:
                    search = json.loads(
                        (args.layer_plans / stem / f"lmbda-{lmbda:g}" / "result.json").read_text()
                    )
                res = process_state(
                    args, frame, args.runs / stem / f"lmbda-{lmbda:g}", search, lmbda
                )
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(res, indent=1))
            for name, r in res["rows"].items():
                keep = {k: v for k, v in r.items() if k not in ("trace", "steps")}
                for k in ("best_itr", "joint_best_itr"):  # ftg: "E<i>/S<j>"; one type per column
                    if k in keep:
                        keep[k] = str(keep[k])
                recs.append({"stem": stem, "lmbda": lmbda, "row": name, **keep})
    df = pd.DataFrame(recs)
    df.to_csv(run.out_dir / "states.csv", index=False)
    table = df.pivot_table(index="lmbda", columns="row", values="dJ_vs_saved_pct", aggfunc="mean")
    print(table.round(3).T.to_string(), flush=True)
    run.wandb_run.log({"states": wandb.Table(dataframe=df)})
    run.finish({f"lmbda_{lm:g}/{c}": float(v) for lm, r in table.iterrows() for c, v in r.items()})


if __name__ == "__main__":
    main()
