"""Quantization steps per layer for Cool-chic's networks, and a bitstream that carries them.

Cool-chic 5.0.1 gives each module (ARM, IFCE, upsampling, synthesis) one weight step and one bias
step, each with one exp-Golomb order (header: 5 + 4 bits per module and kind), chosen after
training by a greedy RD search (nnquant/quantizemodel.py) and refined by RDOQ (nnquant/rdoq.py).
Here each layer of the ARM, the IFCE and the synthesis may override its module's step and order;
the upsampling (12 layers of 4 parameters) keeps one per module. E0055: J -2.8% on kodim23 at
lmbda 2e-2, without retraining.

Encoder (quantize): Cool-chic's module search, then coordinate descent on the layer steps (each
candidate judged by the full RD cost with the exact bits), then RDOQ with those steps (Cool-chic's
algorithm with a step per parameter). The plan is stored on the CoolChicEncoder for the writer.

Format: the header is Cool-chic's and carries each module's base step and order. The NN payload,
one exp-Golomb stream, starts with a table, then holds the parameters in Cool-chic's order, each
layer's integers with its own step and order. The table, in order-0 signed exp-Golomb symbols, for
every split module present (in DescriptorCoolChic's order) and kind (weight, bias):

    any                 0 or 1: does a layer of this module and kind override the base?
    if any, for each layer (in get_param order):
        over            0 or 1
        if over:        log2(step / base step), order - base order

The decoder reads the table by prefix decoding (Cool-chic's reader decodes a given number of
symbols from the start), then the parameters with the orders the table gives. The ARM and the
IFCE run in fixed point on the decoder: their integers are put on the module's finest step (exact:
the steps are powers of 2) and arm_to_fixed_point_param gets that step.

    layer_quant.quantize(frame_encoder, frame, lmbda)  # instead of quantize_model + rdoq_model
    layer_quant.install_encoder()                       # before encode_frame
    layer_quant.install_decoder()                       # before decode_frame / cc_decode.py
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass

import torch

from overfitted.coolchic.nn_rate import expgolomb_bits

MODULE_ORDER = ("arm", "ifce", "upsampling", "synthesis")  # DescriptorCoolChic's fields
SPLIT = ("arm", "ifce", "synthesis")  # modules whose layers carry their own step (the format)
FIXED_POINT = ("arm", "ifce")  # modules the decoder runs in integer arithmetic
KINDS = ("weight", "bias")
ORDERS = range(13)  # POSSIBLE_EXP_GOL_COUNT
MAX_INT = 65535  # quantizemodel.py refuses a step that needs larger integers
_ORIG: dict = {}


def layer_of(name: str) -> str:
    if ".parametrizations." in name:
        return name.split(".parametrizations.")[0]
    return name.rsplit(".", 1)[0]


def kind_of(name: str) -> str:
    return "weight" if ".weight" in name else "bias"  # Cool-chic's rule (quantstep.py)


def eg0(v: int) -> int:
    """Bits of v as an order-0 signed exp-Golomb symbol (Cool-chic's code)."""
    u = -2 * v if v <= 0 else 2 * v - 1
    return 2 * ((u + 1).bit_length() - 1) + 1


def layers(module, kind: str) -> list[tuple[str, list[str]]]:
    """(layer, parameter names) of a module and kind, in get_param (= bitstream) order."""
    out: OrderedDict[str, list[str]] = OrderedDict()
    for n in module.get_param(which=kind):
        out.setdefault(layer_of(n), []).append(n)
    return list(out.items())


def group_key(module: str, kind: str, layer: str) -> str:
    return f"{module}.{kind}.{layer if module in SPLIT else '*'}"


@dataclass
class Group:
    module: str
    kind: str
    layer: str  # "*" for a module that is not split
    names: list[str]

    @property
    def key(self) -> str:
        return f"{self.module}.{self.kind}.{self.layer}"


class Plan:
    """Steps and orders of the groups of a CoolChicEncoder's sent parameters, the module bases
    (what the header carries) and the exact bits (payload + table)."""

    def __init__(self, cc, fp: dict[str, OrderedDict] | None = None, split=SPLIT):
        self.cc = cc
        self.split = tuple(split)
        self.fp = fp if fp is not None else {m: getattr(cc, m).get_param() for m in self.modules}
        self.groups: list[Group] = []
        for module in self.modules:
            for kind in KINDS:
                lays = layers(getattr(cc, module), kind)
                if not lays:
                    continue
                if module in self.split:
                    self.groups += [Group(module, kind, lay, ns) for lay, ns in lays]
                else:
                    self.groups.append(Group(module, kind, "*", [n for _, ns in lays for n in ns]))
        self.step: dict[str, float] = {}
        self.order: dict[str, int] = {}
        self.base: dict[tuple[str, str], tuple[float, int]] = {}

    @property
    def modules(self) -> list[str]:
        return [m for m in MODULE_ORDER if m in self.cc.modules_to_send]

    def module_groups(self, module: str, kind: str | None = None) -> list[Group]:
        return [g for g in self.groups if g.module == module and kind in (None, g.kind)]

    def from_module_search(self) -> None:
        """Bases, steps and orders = the module steps and orders on the CoolChicEncoder
        (nn_q_step, nn_expgol_cnt, as Cool-chic's quantize_model leaves them)."""
        for g in self.groups:
            q = float(self.cc.nn_q_step.get_value(g.module, g.kind))
            k = int(self.cc.nn_expgol_cnt.get_value(g.module, g.kind))
            self.base[(g.module, g.kind)] = (q, k)
            self.step[g.key] = q
            self.order[g.key] = k

    def integers(self, g: Group, params: OrderedDict | None = None) -> torch.Tensor:
        src = params if params is not None else self.fp[g.module]
        return torch.round(torch.cat([src[n].flatten() for n in g.names]) / self.step[g.key])

    def quantize(self, module: str) -> bool:
        """Set the module's parameters to the full-precision ones rounded to the group steps;
        False (nothing set) if a step needs integers beyond Cool-chic's limit."""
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

    def overrides(self, g: Group) -> tuple[int, int] | None:
        """(log2 step ratio, order difference) to the base, None if the group keeps the base."""
        q0, k0 = self.base[(g.module, g.kind)]
        q, k = self.step[g.key], self.order[g.key]
        if (q, k) == (q0, k0):
            return None
        return round(math.log2(q / q0)), k - k0

    def table_symbols(self) -> list[int]:
        syms = []
        for module in self.modules:
            if module not in self.split:
                continue
            for kind in KINDS:
                gs = self.module_groups(module, kind)
                if not gs:
                    continue
                over = [self.overrides(g) for g in gs]
                syms.append(int(any(o is not None for o in over)))
                if syms[-1]:
                    for o in over:
                        syms += [0] if o is None else [1, *o]
        return syms

    def table_bits(self) -> int:
        return sum(eg0(s) for s in self.table_symbols())

    def best_order(self, g: Group, ints: torch.Tensor) -> None:
        """The order of a group with its current step: the cheapest of the payload plus, for an
        override, its table symbols (the 'any' flag of the module aside)."""
        q0, k0 = self.base[(g.module, g.kind)]
        same_step = self.step[g.key] == q0
        d_shift = round(math.log2(self.step[g.key] / q0))

        def cost(k: int) -> int:
            payload = int(expgolomb_bits(ints, k).sum())
            if g.module not in self.split:
                return payload
            if same_step and k == k0:
                return payload + eg0(0)
            return payload + eg0(1) + eg0(d_shift) + eg0(k - k0)

        self.order[g.key] = min(ORDERS, key=cost)

    def bits(self, module: str | None = None, live: bool = True) -> dict:
        """Payload bits per module (live: integers of the current parameters, e.g. after RDOQ;
        else of the full-precision ones), the table, and their total."""
        out = {"table": self.table_bits()}
        payload = 0
        for m in [module] if module else self.modules:
            params = getattr(self.cc, m).get_param() if live else None
            out[m] = 0
            for g in self.module_groups(m):
                out[m] += int(expgolomb_bits(self.integers(g, params), self.order[g.key]).sum())
            payload += out[m]
        out["payload"] = payload
        out["total"] = payload + out["table"]
        return out

    def check_grid(self) -> None:
        """Every sent parameter is an integer times the step of its group."""
        for g in self.groups:
            params = getattr(self.cc, g.module).get_param()
            v = torch.cat([params[n].flatten() for n in g.names]) / self.step[g.key]
            err = float((v - torch.round(v)).abs().max()) if v.numel() else 0.0
            if err > 1e-3:
                raise RuntimeError(f"{g.key}: off the grid of {self.step[g.key]} by {err}")

    def as_dict(self) -> dict[str, tuple[float, int]]:
        return {g.key: (self.step[g.key], self.order[g.key]) for g in self.groups}


# ----------------------------------------------------------------------------- encoder search
@torch.no_grad()
def full_rd(frame_encoder, frame, lmbda: float, nn_bits: float) -> dict:
    """Cool-chic's loss with hard-rounded latents and nn_bits as the network rate."""
    from coolchic.training.loss import loss_function

    out = frame_encoder.forward(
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


def evaluate(frame_encoder, frame, lmbda: float, plan: Plan, live: bool = True) -> dict:
    b = plan.bits(live=live)
    r = full_rd(frame_encoder, frame, lmbda, b["total"])
    mods = {f"bits_{m}": b[m] for m in plan.modules}
    return {**r, "nn_bits": b["payload"], "table_bits": b["table"], **mods}


def search(frame_encoder, frame, lmbda: float, plan: Plan, radius: int = 4, sweeps: int = 2) -> int:
    """Coordinate descent on the group steps (+-radius powers of 2 among Cool-chic's possible
    steps), each candidate judged by the full RD cost. Returns the number of forwards."""
    from coolchic.nnquant.quantstep import POSSIBLE_Q_STEP

    for g in plan.groups:
        plan.best_order(g, plan.integers(g))
    cur = evaluate(frame_encoder, frame, lmbda, plan, live=False)["loss"]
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
                j = evaluate(frame_encoder, frame, lmbda, plan, live=False)["loss"]
                n += 1
                if j < best[0]:
                    best = (j, s, plan.order[g.key])
            cur, plan.step[g.key], plan.order[g.key] = best
            plan.quantize(g.module)
            moved |= best[1] != q0
        if not moved:
            break
    return n


def _scorer(frame_encoder, frame, lmbda: float, plan: Plan, module: str):
    """rdoq.py's partial forwards (I-frame, RGB), with the network bits of the plan."""
    from coolchic.nnquant.rdoq import _measure_latent_rate
    from coolchic.training.loss import loss_function

    cc = plan.cc
    if module == "arm":
        flat_latent, flat_context = cc.get_latent_context(
            cc.get_quantize_latent(quantizer_noise_type="none", quantizer_type="hardround")
        )
        return lambda: float(
            _measure_latent_rate(cc.arm, flat_latent, flat_context) + plan.bits("arm")["total"]
        )
    if module == "ifce":
        from coolchic.component.core.upsampling import fixed_upsampling

        dec = cc.get_quantize_latent(quantizer_noise_type="none", quantizer_type="hardround")
        _, inter = fixed_upsampling(dec, mode="nearest")
        spatial_ctx, flat_latent = cc.get_spatial_context_flat_latent(dec)

        def s_ifce():
            ctx = torch.cat((spatial_ctx, cc.get_ifce_output(dec, inter)), dim=1)
            rate = _measure_latent_rate(cc.arm, flat_latent, ctx)
            return float(rate + plan.bits("ifce")["total"])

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
    return lambda: evaluate(frame_encoder, frame, lmbda, plan)["loss"]


def rdoq(frame_encoder, frame, lmbda: float, plan: Plan, seed: int = 0) -> int:
    """Cool-chic's RDOQ (modules in sorted order, partial forwards, integers moved by +-1..15
    steps while the score improves) with the step of each parameter's group. Returns the number
    of scored candidates."""
    from coolchic.nnquant.rdoq import flat_to_2d

    cc = plan.cc
    torch.manual_seed(seed)
    n = 0
    with torch.no_grad():
        for module in sorted(plan.modules):
            mod = getattr(cc, module)
            for kind in KINDS:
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
                score = _scorer(frame_encoder, frame, lmbda, plan, module)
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


def store(plan: Plan) -> None:
    """Put the plan on the CoolChicEncoder for the bitstream writer; the modules that are not
    split carry their (possibly searched) step and order in the header."""
    cc = plan.cc
    cc._layer_q = plan.as_dict()
    for g in plan.groups:
        if g.module not in plan.split:
            cc.nn_q_step.set_value(plan.step[g.key], g.module, g.kind)
            cc.nn_expgol_cnt.set_value(plan.order[g.key], g.module, g.kind)


def shift_steps(plan: Plan, shift: int) -> None:
    """Every group `shift` steps (powers of 2) coarser, within Cool-chic's possible steps."""
    from coolchic.nnquant.quantstep import POSSIBLE_Q_STEP

    for g in plan.groups:
        allowed = [round(math.log2(float(s))) for s in POSSIBLE_Q_STEP.get_value(g.module, g.kind)]
        e = round(math.log2(plan.step[g.key])) + shift
        plan.step[g.key] = 2.0 ** min(max(e, min(allowed)), max(allowed))


def round_to_plan(plan: Plan) -> None:
    """The parameters rounded to the plan's steps (a step that needs integers beyond Cool-chic's
    limit is made coarser), and the cheapest order of each group."""
    for m in plan.modules:
        while not plan.quantize(m):
            for g in plan.module_groups(m):
                x = torch.cat([plan.fp[m][n].flatten() for n in g.names])
                if (x / plan.step[g.key]).round().abs().max() > MAX_INT:
                    plan.step[g.key] *= 2
    for g in plan.groups:
        plan.best_order(g, plan.integers(g))


def _forward_kwargs(frame) -> dict:
    return {
        "reference_frames": [r.data for r in frame.refs_data],
        "quantizer_noise_type": "none",
        "quantizer_type": "hardround",
        "AC_MAX_VAL": -1,
        "flag_additional_outputs": False,
    }


def _rd_without_nn(frame_encoder, frame, lmbda: float, params: dict, parts: bool = False):
    """Distortion + lmbda * latent rate with the given network parameters substituted (parts: the
    pair (distortion, lmbda * latent rate) as floats instead)."""
    from coolchic.training.loss import loss_function

    out = torch.func.functional_call(frame_encoder, params, args=(), kwargs=_forward_kwargs(frame))
    lo = loss_function(
        decoded_image=out.decoded_image,
        rate_latent_bit=out.rate,
        target_image=frame.data.data,
        dist_weight={"mse": 1.0},
        lmbda=lmbda,
        total_rate_nn_bit=0.0,
        compute_logs=False,
    )
    return (lo.dist, lmbda * lo.rate_bpp) if parts else lo.loss


ENTROPY_MODEL = ("arm", "ifce")  # with the latents fixed, only the latent rate depends on these


def finetune(
    frame_encoder, frame, lmbda: float, plan: Plan, itr: int = 300, lr: float = 1e-4,
    eval_every: int = 25, select: str = "joint",
) -> dict:  # fmt: skip
    """Quantization-aware fine-tune of the sent networks at the plan's steps (E0060), from
    plan.fp: Adam on the network parameters, the forward on the rounded values (straight-through
    gradient), loss = distortion + lmbda * latent rate (hard-rounded latents, which get no
    gradient), cosine learning rate from lr to lr / 100; the parameters of the best rounded cost
    (checked every eval_every iterations, and before the first) go to plan.fp and the networks.
    The forwards run in Cool-chic's training mode: its eval mode rounds the decoded image to 8 bits,
    which passes no gradient to the synthesis.
    select "group" (E0064, E0066) keeps the best point per group instead: the ARM and IFCE
    parameters of the lowest latent rate, the synthesis and upsampling ones of the lowest
    distortion. With the latents fixed the two terms depend on disjoint parameters, so the pair is
    at least as good as the best joint point."""
    if select not in ("joint", "group"):
        raise ValueError(f"select {select!r}")
    prefix = "coolchic_enc.residue."
    params = dict(frame_encoder.named_parameters())
    step, nn = {}, {}
    for g in plan.groups:
        for n in g.names:
            full = prefix + g.module + "." + n
            step[full] = plan.step[g.key]
            nn[full] = params[full]
            nn[full].data.copy_(plan.fp[g.module][n])

    def rounded(ste: bool) -> dict:
        if ste:
            return {k: p + (torch.round(p / step[k]) * step[k] - p).detach() for k, p in nn.items()}
        return {k: torch.round(p.detach() / step[k]) * step[k] for k, p in nn.items()}

    def score() -> tuple[float, float]:
        frame_encoder.set_to_eval()
        with torch.no_grad():
            return _rd_without_nn(frame_encoder, frame, lmbda, rounded(False), parts=True)

    def snapshot(keys) -> dict:
        return {k: nn[k].detach().clone() for k in keys}

    e_keys = [k for k in nn if k[len(prefix) :].split(".")[0] in ENTROPY_MODEL]
    s_keys = [k for k in nn if k not in e_keys]
    d, r = score()
    start = d + r
    best = (start, snapshot(nn), 0)
    best_e, best_s = (r, snapshot(e_keys), 0), (d, snapshot(s_keys), 0)
    opt = torch.optim.Adam(list(nn.values()), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(itr, 1), eta_min=lr / 100)
    for it in range(1, itr + 1):
        frame_encoder.set_to_train()
        loss = _rd_without_nn(frame_encoder, frame, lmbda, rounded(True))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if it % eval_every == 0 or it == itr:
            d, r = score()
            if d + r < best[0]:
                best = (d + r, snapshot(nn), it)
            if r < best_e[0]:
                best_e = (r, snapshot(e_keys), it)
            if d < best_s[0]:
                best_s = (d, snapshot(s_keys), it)
    info = {"start": start, "best": best[0], "best_itr": best[2]}
    if select == "group":
        info.update(joint_best=best[0], joint_best_itr=best[2], best=best_e[0] + best_s[0],
                    best_itr=f"E{best_e[2]}/S{best_s[2]}")  # fmt: skip
        best = (info["best"], {**best_e[1], **best_s[1]}, None)
    frame_encoder.set_to_eval()
    with torch.no_grad():
        for k, v in best[1].items():
            nn[k].data.copy_(v)
    plan.fp = {m: getattr(plan.cc, m).get_param() for m in plan.modules}
    return info


def quantize(
    frame_encoder,
    frame,
    lmbda: float,
    radius: int = 4,
    sweeps: int = 2,
    seed: int = 0,
    rdoq_passes: int = 1,
    split=SPLIT,
    shifts=(0,),
    ft_itr: int = 0,
    lr: float = 1e-4,
    select: str = "joint",
) -> Plan:
    """Instead of quantize_model + rdoq_model, on a frame encoder with full-precision networks:
    Cool-chic's module search, layer steps by coordinate descent (split modules only; split=()
    keeps Cool-chic's format), then for each shift in shifts: every step that much coarser, a
    quantization-aware fine-tune at those steps (ft_itr > 0, E0060), rounding, RDOQ (rdoq_passes
    times, seeds seed, seed + 1, ...: a second pass gave a further -0.19% of J on kodim23 at lmbda
    2e-2; Cool-chic runs one); the shift of the lowest RD cost is kept. plan.trials holds the
    cost of every shift. select: how the fine-tune keeps its best point (finetune)."""
    from coolchic.nnquant.quantizemodel import quantize_model

    cc = frame_encoder.coolchic_enc["residue"]
    fp = {m: getattr(cc, m).get_param() for m in cc.modules_to_send}
    quantize_model(frame_encoder, frame, {"mse": 1.0}, lmbda)
    searched = Plan(cc, fp, split)
    searched.from_module_search()
    if split:
        search(frame_encoder, frame, lmbda, searched, radius, sweeps)
    best, trials = None, {}
    for shift in shifts:
        plan = Plan(cc, {m: {k: v.clone() for k, v in d.items()} for m, d in fp.items()}, split)
        plan.base = dict(searched.base)
        plan.step, plan.order = dict(searched.step), dict(searched.order)
        shift_steps(plan, shift)
        for m in plan.modules:
            getattr(cc, m).set_param(fp[m])
        info = {}
        if ft_itr > 0:
            info = finetune(frame_encoder, frame, lmbda, plan, ft_itr, lr, select=select)
        round_to_plan(plan)
        for i in range(rdoq_passes):
            rdoq(frame_encoder, frame, lmbda, plan, seed + i)
        plan.check_grid()
        cost = evaluate(frame_encoder, frame, lmbda, plan)
        trials[shift] = {**cost, **info}
        if best is None or cost["loss"] < best[0]:
            params = {m: getattr(cc, m).get_param() for m in plan.modules}
            best = (cost["loss"], plan, params, shift)
    _, plan, params, shift = best
    for m in plan.modules:
        getattr(cc, m).set_param(params[m])
    plan.check_grid()
    plan.trials, plan.shift = trials, shift
    store(plan)
    return plan


# ----------------------------------------------------------------------------- bitstream
def encode_network(cc_enc):
    """Cool-chic's encode_network with the table and the layer steps and orders of
    cc_enc._layer_q (without one: every layer on its module's base, a table of zeros)."""
    from coolchic.bitstream.neuralnet.expgolomb import encode_exp_golomb
    from coolchic.component.core.types import DescriptorCoolChic
    from coolchic.nnquant.expgolomb import POSSIBLE_EXP_GOL_COUNT
    from coolchic.nnquant.quantstep import POSSIBLE_Q_STEP

    if getattr(cc_enc, "_delta_arm_patched", False) and _delta_codec_active():
        raise NotImplementedError("layer steps with a delta ARM (delta_codec)")
    plan = Plan(cc_enc)
    plan.from_module_search()
    for key, (q, k) in (getattr(cc_enc, "_layer_q", None) or {}).items():
        plan.step[key], plan.order[key] = float(q), int(k)
    symbols = plan.table_symbols()
    counts = [0] * len(symbols)
    for g in plan.groups:
        params = getattr(cc_enc, g.module).get_param()
        ints = plan.integers(g, params).to(torch.int32)
        symbols += ints.tolist()
        counts += [plan.order[g.key]] * ints.numel()
    nn_q_step, nn_expgol_cnt = DescriptorCoolChic(), DescriptorCoolChic()
    for module in MODULE_ORDER:
        for kind in KINDS:
            if getattr(cc_enc, module) is None:
                q = POSSIBLE_Q_STEP.get_value(module, kind)[0]
                k = POSSIBLE_EXP_GOL_COUNT.get_value(module, kind)[0]
            else:
                q = cc_enc.nn_q_step.get_value(module, kind)
                k = cc_enc.nn_expgol_cnt.get_value(module, kind)
            nn_q_step.set_value(q, module, kind)
            nn_expgol_cnt.set_value(k, module, kind)
    data_bytes, n_pad = encode_exp_golomb(symbols, counts)
    return data_bytes, {
        "nn_expgol_cnt": nn_expgol_cnt,
        "nn_q_step": nn_q_step,
        "nn_n_bytes": len(data_bytes),
        "nn_n_bit_pad": n_pad,
    }


def read_table(data_bytes, n_pad: int, modules: dict, base_q, base_k):
    """Prefix-decode the table: {group key: (step, order)} and the number of table symbols."""
    from coolchic.bitstream.neuralnet.expgolomb import decode_exp_golomb

    counts: list[int] = []

    def read(n: int) -> list[int]:
        counts.extend([0] * n)
        return decode_exp_golomb(data_bytes, n_pad, counts)[-n:]

    plan = {}
    for module in MODULE_ORDER:
        mod = modules.get(module)
        if mod is None:
            continue
        for kind in KINDS:
            lays = layers(mod, kind)
            if not lays:
                continue
            q0 = float(base_q.get_value(module, kind))
            k0 = int(base_k.get_value(module, kind))
            any_over = read(1)[0] if module in SPLIT else 0
            for lay, _ in lays:
                q, k = q0, k0
                if any_over and read(1)[0]:
                    d_shift, d_order = read(2)
                    q, k = q0 * 2.0**d_shift, k0 + d_order
                plan[group_key(module, kind, lay)] = (q, k)
    return plan, len(counts)


def decode_network(data_bytes, descriptors, empty_arm, empty_ups, empty_syn, empty_ifce=None):
    """Cool-chic's decode_network for the format above."""
    from coolchic.bitstream.component.constants import FIXED_POINT_DTYPE
    from coolchic.bitstream.neuralnet.expgolomb import decode_exp_golomb
    from coolchic.component.core.types import DescriptorNN

    modules = {
        "arm": empty_arm,
        "ifce": empty_ifce,
        "upsampling": empty_ups,
        "synthesis": empty_syn,
    }
    n_pad = descriptors.get("nn_n_bit_pad")
    plan, n_table = read_table(
        data_bytes, n_pad, modules, descriptors.get("nn_q_step"), descriptors.get("nn_expgol_cnt")
    )
    counts = [0] * n_table
    for module in MODULE_ORDER:
        mod = modules[module]
        if mod is None:
            continue
        for kind in KINDS:
            for lay, names in layers(mod, kind):
                k = plan[group_key(module, kind, lay)][1]
                params = mod.get_param(which=kind)
                counts += [k] * sum(params[n].numel() for n in names)
    values = decode_exp_golomb(data_bytes, n_pad, counts)[n_table:]
    decoded = {}
    for module in MODULE_ORDER:
        mod = modules[module]
        if mod is None:
            continue
        mod.requires_grad_(False)
        fine = {}
        for kind in KINDS:
            lays = layers(mod, kind)
            if not lays:
                continue
            steps = {lay: plan[group_key(module, kind, lay)][0] for lay, _ in lays}
            fine[kind] = min(steps.values())
            loaded = {}
            shapes = mod.get_param(which=kind)
            for lay, names in lays:
                for n in names:
                    cnt = shapes[n].numel()
                    cur = torch.tensor(values[:cnt], dtype=FIXED_POINT_DTYPE)
                    values = values[cnt:]
                    if module in FIXED_POINT:  # integers on the module's finest step
                        cur = cur * round(steps[lay] / fine[kind])
                    else:
                        cur = cur.to(torch.float32) * steps[lay]
                    loaded[n] = torch.nn.Parameter(
                        cur.clone().reshape_as(shapes[n]), requires_grad=False
                    )
            mod.load_state_dict(loaded, strict=False, assign=True)
        if module in FIXED_POINT:
            desc = DescriptorNN(weight=fine.get("weight"), bias=fine.get("bias"))
            for arm in getattr(mod, "arms", None) or [mod]:
                arm._lq_fine = desc
        decoded[module] = mod
    if values:
        raise RuntimeError(f"{len(values)} symbols left after the networks")
    return decoded, data_bytes


def arm_to_fixed_point_param(arm, q_steps, *args, **kwargs):
    """Cool-chic's, with the finest step of the module when decode_network put it there."""
    return _ORIG["arm_to_fixed_point_param"](
        arm, getattr(arm, "_lq_fine", q_steps), *args, **kwargs
    )


def _delta_codec_active() -> bool:
    from coolchic.bitstream.component import coolchic as bcc

    return getattr(bcc, "_delta_codec_patched", False)


def install_decoder() -> None:
    from coolchic.bitstream.component import coolchic as bcc

    if getattr(bcc, "_layer_quant_patched", False):
        return
    if _delta_codec_active():
        raise NotImplementedError("layer steps with a delta ARM (delta_codec)")
    _ORIG["decode_network"] = bcc.decode_network
    _ORIG["arm_to_fixed_point_param"] = bcc.arm_to_fixed_point_param
    bcc.decode_network = decode_network
    bcc.arm_to_fixed_point_param = arm_to_fixed_point_param
    bcc._layer_quant_patched = True


def install_encoder() -> None:
    """encode_frame writes the format; the encoder decodes the networks to code the latents."""
    from coolchic.bitstream import encode as benc

    install_decoder()
    if getattr(benc, "_layer_quant_patched", False):
        return
    _ORIG["encode_network"] = benc.encode_network
    benc.encode_network = encode_network
    benc._layer_quant_patched = True
