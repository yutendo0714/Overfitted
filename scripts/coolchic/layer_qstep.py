"""Post-training quantization steps per layer instead of per module.

Cool-chic sends one weight step and one bias step per module (ARM, IFCE, upsampling, synthesis),
each with one exp-Golomb order, chosen after training by a greedy search on the RD cost
(nnquant/quantizemodel.py), then moves single integers by RDOQ (nnquant/rdoq.py). Most of the NN
bits are the precision term (order + 1 bits for every parameter, zeros included, E0053), so a
layer that tolerates a coarser step than its module would save about a bit per parameter.

From the full-precision networks a saved state keeps, this script compares, on the RD cost
J = MSE + lmbda * bpp with hard-rounded latents and the exact exp-Golomb bits:

  saved            the state as encoded (Cool-chic's module search + its RDOQ)
  module           Cool-chic's module search again (quantize_model), before RDOQ
  module+rdoq      the same, then the RDOQ below (checks it against `saved`)
  module-cd(+rdoq) coordinate descent on the module steps (control: a better search alone)
  module+k(+rdoq)  the module steps, an order per layer where it pays (control: coding alone)
  layer(+rdoq)     steps and orders per layer, coordinate descent from the module steps

Writes outputs/<exp_id>/<name>/<stem>/lmbda-<x>.json per state (a rerun skips those) and
states.csv, and logs the table to wandb.

Signalling of per-layer choices (an extension of the header): per module and kind, one bit says
whether any layer overrides the module's step and order; if so, one bit per layer, and 9 bits
(5 for the step, 4 for the order, as the header spends per module) per overriding layer.

The RDOQ is Cool-chic's (same order of modules, same partial forwards, same early stop), with a
step per parameter: integers move by +-1..15 steps while the score improves.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import torch

from overfitted.coolchic import import_coolchic
from overfitted.coolchic.nn_rate import expgolomb_bits

OVERRIDE_BITS = 9  # 5-bit step index + 4-bit exp-Golomb order: the header's cost per module
ORDERS = range(13)  # POSSIBLE_EXP_GOL_COUNT
MAX_INT = 65535  # quantizemodel.py: a step that needs larger integers is refused


def layer_of(name: str) -> str:
    if ".parametrizations." in name:
        return name.split(".parametrizations.")[0]
    return name.rsplit(".", 1)[0]


def kind_of(name: str) -> str:
    return "weight" if ".weight" in name else "bias"  # Cool-chic's own rule (quantstep.py)


@dataclass
class Group:
    module: str
    kind: str
    layer: str  # "*" for a whole module
    names: list[str]

    @property
    def key(self) -> str:
        return f"{self.module}.{self.kind}.{self.layer}"


class Plan:
    """Steps and orders of every group, the module defaults (header), and the bit accounting."""

    def __init__(self, cc, fp: dict[str, OrderedDict], split: tuple[str, ...]):
        self.cc = cc
        self.fp = fp
        self.split = split
        self.groups: list[Group] = []
        for module in sorted(cc.modules_to_send):
            for kind in ("weight", "bias"):
                names = [n for n in fp[module] if kind_of(n) == kind]
                if not names:
                    continue
                if module in split:
                    layers = list(dict.fromkeys(layer_of(n) for n in names))
                    for lay in layers:
                        ns = [n for n in names if layer_of(n) == lay]
                        self.groups.append(Group(module, kind, lay, ns))
                else:
                    self.groups.append(Group(module, kind, "*", names))
        self.step: dict[str, float] = {}
        self.order: dict[str, int] = {}
        self.base: dict[tuple[str, str], tuple[float, int]] = {}

    def module_groups(self, module: str) -> list[Group]:
        return [g for g in self.groups if g.module == module]

    def from_module_search(self) -> None:
        """Defaults = the module steps and orders Cool-chic chose (nn_q_step, nn_expgol_cnt)."""
        for g in self.groups:
            q = float(self.cc.nn_q_step.get_value(g.module, g.kind))
            k = int(self.cc.nn_expgol_cnt.get_value(g.module, g.kind))
            self.base[(g.module, g.kind)] = (q, k)
            self.step[g.key] = q
            self.order[g.key] = k

    def integers(self, g: Group, params: OrderedDict | None = None) -> torch.Tensor:
        src = params if params is not None else self.fp[g.module]
        v = torch.cat([src[n].flatten() for n in g.names])
        return torch.round(v / self.step[g.key])

    def quantize(self, module: str) -> bool:
        """Set the module's parameters to the full-precision ones rounded to the group steps."""
        p = OrderedDict()
        for g in self.module_groups(module):
            q = self.step[g.key]
            for n in g.names:
                ints = torch.round(self.fp[module][n] / q)
                if ints.numel() and ints.abs().max() > MAX_INT:
                    return False
                p[n] = ints * q
        getattr(self.cc, module).set_param(p)
        return True

    def best_order(self, g: Group, ints: torch.Tensor) -> None:
        """Order of a group: the module default when the step is the default and that is
        cheaper than an override, else the best order (paying the override)."""
        q0, k0 = self.base[(g.module, g.kind)]
        costs = [int(expgolomb_bits(ints, k).sum()) for k in ORDERS]
        k_best = min(ORDERS, key=lambda k: costs[k])
        if self.step[g.key] == q0 and costs[k0] <= costs[k_best] + OVERRIDE_BITS:
            self.order[g.key] = k0
        else:
            self.order[g.key] = k_best

    def bits(self, module: str | None = None, live: bool = True) -> dict:
        """NN bits (payload) and header bits beyond Cool-chic's, of one module or all.
        live: integers from the module's current parameters (after RDOQ), else from fp."""
        out = {"payload": 0, "extra": 0}
        mods = [module] if module else sorted(self.cc.modules_to_send)
        for m in mods:
            params = getattr(self.cc, m).get_param() if live else None
            out[m] = 0
            for kind in ("weight", "bias"):
                gs = [g for g in self.groups if g.module == m and g.kind == kind]
                if not gs:
                    continue
                n_over = 0
                for g in gs:
                    ints = self.integers(g, params)
                    out[m] += int(expgolomb_bits(ints, self.order[g.key]).sum())
                    if (self.step[g.key], self.order[g.key]) != self.base[(m, kind)]:
                        n_over += 1
                if m in self.split:
                    out["extra"] += 1 + (len(gs) + OVERRIDE_BITS * n_over if n_over else 0)
            out["payload"] += out[m]
        out["total"] = out["payload"] + out["extra"]
        return out

    def check_grid(self) -> None:
        """Every sent parameter is an integer times the step of its group."""
        for g in self.groups:
            params = getattr(self.cc, g.module).get_param()
            v = torch.cat([params[n].flatten() for n in g.names]) / self.step[g.key]
            err = float((v - torch.round(v)).abs().max()) if v.numel() else 0.0
            assert err < 1e-3, f"{g.key}: off the grid of {self.step[g.key]} by {err}"


@torch.no_grad()
def full_rd(fe, frame, lmbda: float, nn_bits: float) -> dict:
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
        total_rate_nn_bit=nn_bits,
        compute_logs=True,
    )
    mse = lo.detailed_dist["mse"]
    return {
        "loss": float(lo.loss),
        "psnr": 10 * math.log10(1 / mse),
        "latent_bpp": sum(lo.rate_latent_bpp.values()),
        "nn_bpp": lo.total_rate_nn_bpp,
    }


def evaluate(fe, frame, lmbda: float, plan: Plan, live: bool = True) -> dict:
    b = plan.bits(live=live)
    r = full_rd(fe, frame, lmbda, b["total"])
    mods = {f"bits_{m}": b[m] for m in plan.cc.modules_to_send}
    return {**r, "nn_bits": b["payload"], "extra_bits": b["extra"], **mods}


def search(fe, frame, lmbda: float, plan: Plan, radius: int, sweeps: int) -> int:
    """Coordinate descent on the group steps (module order as Cool-chic), each candidate
    judged by the full RD cost. Returns the number of forwards."""
    from coolchic.nnquant.quantstep import POSSIBLE_Q_STEP

    for g in plan.groups:
        plan.best_order(g, plan.integers(g))
    cur = evaluate(fe, frame, lmbda, plan, live=False)["loss"]
    n = 1
    for _ in range(sweeps):
        moved = False
        for g in plan.groups:
            allowed = [float(s) for s in POSSIBLE_Q_STEP.get_value(g.module, g.kind)]
            q0, k0 = plan.step[g.key], plan.order[g.key]
            cands = [
                s for s in allowed if s != q0 and abs(math.log2(s) - math.log2(q0)) <= radius + 1e-9
            ]
            best = (cur, q0, k0)
            for s in cands:
                plan.step[g.key] = s
                if not plan.quantize(g.module):
                    continue
                plan.best_order(g, plan.integers(g))
                j = evaluate(fe, frame, lmbda, plan, live=False)["loss"]
                n += 1
                if j < best[0]:
                    best = (j, s, plan.order[g.key])
            cur, plan.step[g.key], plan.order[g.key] = best
            plan.quantize(g.module)
            moved |= best[1] != q0
        if not moved:
            break
    return n


def rdoq(fe, frame, lmbda: float, plan: Plan, seed: int) -> int:
    """Cool-chic's RDOQ with a step per parameter (that of its group). Returns the number of
    scored candidates."""
    from coolchic.nnquant.rdoq import _measure_latent_rate, flat_to_2d
    from coolchic.training.loss import loss_function

    cc = plan.cc
    torch.manual_seed(seed)
    n = 0
    with torch.no_grad():
        for module in sorted(cc.modules_to_send):
            mod = getattr(cc, module)
            for kind in ("weight", "bias"):
                param = mod.get_param(which=kind)
                if not param:
                    continue
                dict_size = {k: torch.tensor(v.size()) for k, v in param.items()}
                group_of = {nm: g for g in plan.module_groups(module) for nm in g.names}
                elem_step = torch.cat(
                    [
                        torch.full((v.numel(),), plan.step[group_of[k].key], device=v.device)
                        for k, v in param.items()
                    ]
                )
                score = _scorer(fe, frame, lmbda, plan, module, loss_function, _measure_latent_rate)
                flat = torch.cat([v.flatten() for v in param.values()])
                best = score()
                for idx in torch.randperm(flat.numel()):
                    init = float(flat[idx])
                    best_v = init
                    for sign in (-1, 1):
                        for shift in range(1, 16):
                            flat[idx] = init + sign * shift * float(elem_step[idx])
                            mod.set_param(flat_to_2d(dict_size, flat), strict=False)
                            n += 1
                            c = score()
                            if c < best:
                                best, best_v = c, float(flat[idx])
                            else:
                                break
                    flat[idx] = best_v
                    mod.set_param(flat_to_2d(dict_size, flat), strict=False)
    return n


def _scorer(fe, frame, lmbda, plan, module, loss_function, measure_latent_rate):
    """The partial forwards of rdoq.py (I-frame, RGB), with the NN bits of the plan."""
    cc = plan.cc
    if module == "arm":
        flat_latent, flat_context = cc.get_latent_context(
            cc.get_quantize_latent(quantizer_noise_type="none", quantizer_type="hardround")
        )
        return lambda: float(
            measure_latent_rate(cc.arm, flat_latent, flat_context) + plan.bits("arm")["total"]
        )
    if module == "ifce":
        from coolchic.component.core.upsampling import fixed_upsampling

        dec = cc.get_quantize_latent(quantizer_noise_type="none", quantizer_type="hardround")
        _, inter = fixed_upsampling(dec, mode="nearest")
        spatial_ctx, flat_latent = cc.get_spatial_context_flat_latent(dec)

        def s_ifce():
            ctx = torch.cat((spatial_ctx, cc.get_ifce_output(dec, inter)), dim=1)
            return float(measure_latent_rate(cc.arm, flat_latent, ctx) + plan.bits("ifce")["total"])

        return s_ifce
    if module == "synthesis":
        latent = cc.discard_hyperlatent(
            cc.get_quantize_latent(quantizer_noise_type="none", quantizer_type="hardround")
        )
        syn_in = cc.get_synthesis_input(cc.upsampling(latent))
        max_dyn = 2**frame.data.bitdepth - 1
        zero = {"residue": torch.zeros((1,), device=syn_in.device)}

        def s_syn():
            img = torch.clamp(cc.rescale_output(cc.synthesis(syn_in)), 0.0, 1.0)
            img = torch.round(img * max_dyn) / max_dyn
            lo = loss_function(
                img,
                zero,
                frame.data.data,
                {"mse": 1.0},
                lmbda=lmbda,
                total_rate_nn_bit=plan.bits("synthesis")["total"],
                compute_logs=False,
            )
            return float(lo.loss)

        return s_syn
    return lambda: evaluate(fe, frame, lmbda, plan)["loss"]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("exp_id")
    ap.add_argument("--runs", type=Path, required=True, help="e.g. outputs/E0001/kodak")
    ap.add_argument("--images", nargs="+", required=True, help="stems under --runs")
    ap.add_argument("--lmbdas", nargs="+", type=float, required=True)
    ap.add_argument("--dataset", default="kodak", help="for overfitted.data.list_images")
    ap.add_argument("--name", default="kodak", help="run name: outputs/<exp_id>/<name>/")
    ap.add_argument("--split", nargs="*", default=["arm", "ifce", "synthesis"])
    ap.add_argument("--radius", type=int, default=4, help="search +-radius exponents of 2")
    ap.add_argument("--sweeps", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0, help="RDOQ order")
    ap.add_argument("--no-rdoq", action="store_true")
    return ap.parse_args()


VARIANTS = [
    ("module", "none"),  # Cool-chic's module search, as is
    ("module-cd", "search"),  # control: a better search, still one step per module
    ("module+k", "orders"),  # control: module steps, an order per layer where it pays
    ("layer", "search"),  # steps and orders per layer
]


def process_state(args, frame, state: Path, lmbda: float) -> dict:
    from coolchic.component.frame import load_frame_encoder
    from coolchic.nnquant.quantizemodel import quantize_model

    device = frame.data.data.device
    fe = load_frame_encoder(str(state / "0000-frame_encoder.pt"))
    fe.to_device(device)
    fe.set_to_eval()
    cc = fe.coolchic_enc["residue"]
    t0 = time.time()
    rows = {}
    # saved: Cool-chic's module search + its RDOQ, as encoded
    saved = Plan(cc, {m: getattr(cc, m).get_param() for m in cc.modules_to_send}, ())
    saved.from_module_search()
    saved.check_grid()
    rows["saved"] = evaluate(fe, frame, lmbda, saved)

    # module: quantize_model again from the full-precision networks
    cc._load_full_precision_param()
    fp = {m: getattr(cc, m).get_param() for m in cc.modules_to_send}
    quantize_model(fe, frame, {"mse": 1.0}, lmbda)
    module_state = {m: getattr(cc, m).get_param() for m in cc.modules_to_send}

    for name, how in VARIANTS:
        for m, p in module_state.items():
            getattr(cc, m).set_param(p)
        plan = Plan(cc, fp, tuple(args.split) if name in ("layer", "module+k") else ())
        plan.from_module_search()
        n_fwd = 0
        if how == "search":
            n_fwd = search(fe, frame, lmbda, plan, args.radius, args.sweeps)
        elif how == "orders":
            for g in plan.groups:
                plan.best_order(g, plan.integers(g))
        plan.check_grid()
        rows[name] = {**evaluate(fe, frame, lmbda, plan), "forwards": n_fwd}
        rows[name]["steps"] = {
            g.key: [round(math.log2(plan.step[g.key]), 2), plan.order[g.key]] for g in plan.groups
        }
        print(f"  [{time.time() - t0:6.1f}s] {name}: {_fmt(rows[name])}", flush=True)
        if not args.no_rdoq:
            n_sc = rdoq(fe, frame, lmbda, plan, args.seed)
            plan.check_grid()
            rows[name + "+rdoq"] = {**evaluate(fe, frame, lmbda, plan), "scored": n_sc}
            print(f"  [{time.time() - t0:6.1f}s] {name}+rdoq: {_fmt(rows[name + '+rdoq'])}")
    ref = rows["saved"]["loss"]
    for r in rows.values():
        r["dJ_vs_saved_pct"] = 100 * (r["loss"] / ref - 1)
    return {"state": str(state), "lmbda": lmbda, "rows": rows, "seconds": time.time() - t0}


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
    flat = []
    frames = {}

    def frame_of(stem: str):
        if stem not in frames:
            cs = CodingStructure(n_frames=1, intra_pos=[0], p_pos=[], seq_name=stem, frame_offset=0)
            frame = cs.get_frame_from_coding_order(0)
            frame.set_frame_data(load_frame_data_from_file(str(paths[stem]), 0))
            frame.set_refs_data([])
            frames[stem] = frame_to_device(frame, device)
        return frames[stem]

    for lmbda in args.lmbdas:  # lambda first: the low rates (first given) come out early
        for stem in args.images:
            state = args.runs / stem / f"lmbda-{lmbda:g}"
            out_json = run.out_dir / stem / f"lmbda-{lmbda:g}.json"
            if out_json.exists():
                res = json.loads(out_json.read_text())
            else:
                print(f"{stem} lmbda={lmbda:g}", flush=True)
                res = process_state(args, frame_of(stem), state, lmbda)
                out_json.parent.mkdir(parents=True, exist_ok=True)
                out_json.write_text(json.dumps(res, indent=1))
            for variant, r in res["rows"].items():
                row = {"stem": stem, "lmbda": lmbda, "variant": variant}
                row.update({k: v for k, v in r.items() if k != "steps"})
                flat.append(row)
    df = pd.DataFrame(flat)
    df.to_csv(run.out_dir / "states.csv", index=False)
    table = df.pivot_table(index="lmbda", columns="variant", values="dJ_vs_saved_pct")
    print(table.round(2).to_string(), flush=True)
    run.wandb_run.log({"states": wandb.Table(dataframe=df)})
    run.finish(
        {f"lmbda_{lm:g}/dJ_{v}": float(x) for lm, r in table.iterrows() for v, x in r.items()}
    )


def _fmt(r: dict) -> str:
    return (
        f"J={1000 * r['loss']:.5f} PSNR={r['psnr']:.3f} lat={r['latent_bpp']:.5f} "
        f"nn={r['nn_bits']} extra={r['extra_bits']}"
    )


if __name__ == "__main__":
    main()
