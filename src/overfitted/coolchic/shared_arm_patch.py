"""A shared ARM in Cool-chic's encoding loop (E0045): the ARM and IFCE of the residue Cool-chic are
set to a shared model (scripts/arm/shared_arm.py, a model of Cool-chic's own structure, i.e.
without the grid one-hot and of width = spatial context + IFCE outputs), frozen, and not counted in
the network rate (the decoder would hold them: nothing is sent).

    shared_arm_patch.enable("outputs/E0044/fixed-latent/hop.pt")

Patches, on coolchic.component.core.coolchic.CoolChicEncoder:
  * __init__ and reinitialize_parameters (every warm-up candidate is a new encoder): load the
    shared weights into self.arm / self.ifce and set requires_grad False (the optimiser then
    leaves them: their grad stays None);
  * get_network_rate: the arm and ifce entries are 0, so the training log and
    results_encoder.tsv count no bits for them.
and, on coolchic.component.video, quantize_model and rdoq_model: arm and ifce are taken out of
modules_to_send while they run. Otherwise, with no rate to pay, the q-step search would pick the
step that happens to suit the image and RDOQ would move the ARM weights freely (seen in the first
E0045 smoke run: up to 0.24 away from the shared weights), i.e. a per-image ARM again.

The shared weights are quantized once, at load, with the finest steps of Cool-chic's tables
(POSSIBLE_Q_STEP: 2^-8 for weights, 2^-16 for biases), so the encoder trains with exactly the ARM
a decoder would hold. After rdoq_model the ARM is checked to still equal them, bit for bit.
The bitstream still carries this ARM so that cc_encode.py decodes it as usual: its file size
includes those bits; compare on the encoder side (results_encoder.tsv).
"""

from pathlib import Path

import torch

_SHARED: dict | None = None


def _mapping(sd: dict) -> dict[str, str]:
    """shared_arm.SharedArm names -> Cool-chic Arm names (hidden i -> mlp.2i, out, stabiliser)."""
    n_hidden = len({k.split(".")[1] for k in sd if k.startswith("hidden.")})
    m = {}
    for i in range(n_hidden):
        for p in ("weight", "bias"):
            m[f"hidden.{i}.{p}"] = f"mlp.{2 * i}.{p}"
    for p in ("weight", "bias"):
        m[f"out.{p}"] = f"mlp.{2 * n_hidden}.{p}"
        m[f"stab.{p}"] = f"stabiliser_branch.{p}"
    return m


def _finest(module_name: str):
    """Finest (weight, bias) q-steps of Cool-chic's table for module_name, as table entries."""
    from coolchic.nnquant.quantstep import POSSIBLE_Q_STEP

    tab = POSSIBLE_Q_STEP.get_value(module_name)
    return {wb: getattr(tab, wb)[torch.argmin(getattr(tab, wb))] for wb in ("weight", "bias")}


def _quantize_state(sd: dict) -> dict:
    """Round the shared ARM/IFCE weights to the finest steps (arm and ifce share the table)."""
    q = _finest("arm")
    if any(not torch.equal(q[wb], _finest("ifce")[wb]) for wb in q):
        raise ValueError("arm and ifce q-step tables differ")
    out = {}
    for k, v in sd.items():
        step = q["bias"] if k.endswith("bias") else q["weight"]
        out[k] = torch.round(v / step) * step
    return out


def _expected(cc) -> dict[str, dict[str, torch.Tensor]]:
    """The shared (quantized) parameters, keyed as cc.arm / cc.ifce name them."""
    sd = _SHARED["state_dict"]
    exp = {"arm": {dst: sd[src] for src, dst in _mapping(sd).items()}, "ifce": {}}
    if cc.ifce is not None:
        for k, g in enumerate(_SHARED["ifce_grids"]):
            pre = f"arms.{cc.ifce.index_to_arm[g]}.mlp.0"
            for p in ("weight", "bias"):
                exp["ifce"][f"{pre}.{p}"] = sd[f"ifce.{k}.{p}"]
    return exp


def check_shared(cc) -> float:
    """Largest |difference| between cc's ARM/IFCE and the shared weights (0.0 expected)."""
    worst = 0.0
    for name, params in _expected(cc).items():
        module = getattr(cc, name)
        if module is None:
            continue
        sd = module.state_dict()
        for k, v in params.items():
            worst = max(worst, float((sd[k].detach().cpu() - v).abs().max()))
    return worst


def _set_finest_q(cc) -> None:
    """nn_q_step / nn_expgol_cnt of arm and ifce for the bitstream writer: the finest steps
    (the weights are on that grid already) and the cheapest exp-Golomb count for them."""
    from coolchic.component.core.coolchic import exp_golomb_nbins
    from coolchic.component.core.types import DescriptorNN
    from coolchic.nnquant.expgolomb import POSSIBLE_EXP_GOL_COUNT

    for name in ("arm", "ifce"):
        module = getattr(cc, name, None)
        if module is None or name not in cc.modules_to_send:
            continue
        q = _finest(name)
        cnt = {}
        for wb in ("weight", "bias"):
            params = module.get_param(which=wb)
            v = torch.cat([p.detach().flatten() for p in params.values()]) / q[wb]
            cands = POSSIBLE_EXP_GOL_COUNT.get_value(name, wb)
            cnt[wb] = int(min(cands, key=lambda c: float(exp_golomb_nbins(v, count=int(c)))))
        cc.nn_q_step.set_value(DescriptorNN(weight=q["weight"], bias=q["bias"]), name)
        cc.nn_expgol_cnt.set_value(DescriptorNN(**cnt), name)


def _without_shared(fn):
    """Run quantize_model / rdoq_model with arm and ifce out of modules_to_send."""

    def wrapped(frame_encoder, *args, **kwargs):
        saved = {}
        for key, cc in frame_encoder.coolchic_enc.items():
            saved[key] = list(cc.modules_to_send)
            cc.modules_to_send = [m for m in cc.modules_to_send if m not in ("arm", "ifce")]
        try:
            out = fn(frame_encoder, *args, **kwargs)
        finally:
            for key, cc in frame_encoder.coolchic_enc.items():
                cc.modules_to_send = saved[key]
        for cc in out.coolchic_enc.values():
            worst = check_shared(cc)
            if worst != 0.0:
                raise RuntimeError(f"{fn.__name__} moved the shared ARM (max |diff| {worst})")
            _set_finest_q(cc)
        return out

    wrapped.__name__ = f"shared_arm_{fn.__name__}"
    return wrapped


def _load_into(cc) -> None:
    if _SHARED is None or cc.arm is None:
        return
    sd, ifce_grids = _SHARED["state_dict"], _SHARED["ifce_grids"]
    arm_sd = cc.arm.state_dict()
    with torch.no_grad():
        for src, dst in _mapping(sd).items():
            if dst not in arm_sd or arm_sd[dst].shape != sd[src].shape:
                raise ValueError(
                    f"shared ARM {src} {tuple(sd[src].shape)} does not fit the ARM's {dst} "
                    f"{tuple(arm_sd[dst].shape) if dst in arm_sd else None}"
                )
            getattr_path(cc.arm, dst).copy_(sd[src].to(arm_sd[dst].device))
        if cc.ifce is not None:
            for k, g in enumerate(ifce_grids):
                lin = cc.ifce.arms[cc.ifce.index_to_arm[g]].mlp[0]
                lin.weight.copy_(sd[f"ifce.{k}.weight"].to(lin.weight.device))
                lin.bias.copy_(sd[f"ifce.{k}.bias"].to(lin.bias.device))
    for module in (cc.arm, cc.ifce):
        if module is not None:
            module.requires_grad_(False)


def getattr_path(module, dotted: str):
    obj = module
    for part in dotted.split("."):
        obj = obj[int(part)] if part.isdigit() else getattr(obj, part)
    return obj


def enable(path: str | Path) -> None:
    global _SHARED
    from coolchic.component.core import coolchic as ccmod
    from coolchic.component.core.types import DescriptorNN

    ck = torch.load(path, map_location="cpu", weights_only=False)
    spec, shape = ck["spec"], ck["shape"]
    if spec.get("grid_onehot"):
        raise ValueError(f"{path}: a grid one-hot does not fit Cool-chic's ARM")
    ifce_grids = [g for g, c in enumerate(shape["n_ifce_in"]) if c > 0]
    _SHARED = {
        "state_dict": _quantize_state(ck["state_dict"]),
        "ifce_grids": ifce_grids,
        "path": str(path),
    }

    cls = ccmod.CoolChicEncoder
    if getattr(cls, "_shared_arm_patched", False):
        return
    init, reinit, rate = cls.__init__, cls.reinitialize_parameters, cls.get_network_rate

    def __init__(self, *args, **kwargs):
        init(self, *args, **kwargs)
        _load_into(self)

    def reinitialize_parameters(self):
        reinit(self)
        _load_into(self)

    def get_network_rate(self):
        per_module, _ = rate(self)
        for name in ("arm", "ifce"):
            per_module.set_value(DescriptorNN(weight=0.0, bias=0.0), name)
        return per_module, per_module.sum()

    cls.__init__ = __init__
    cls.reinitialize_parameters = reinitialize_parameters
    cls.get_network_rate = get_network_rate
    cls._shared_arm_patched = True

    from coolchic.component import video

    video.quantize_model = _without_shared(video.quantize_model)
    video.rdoq_model = _without_shared(video.rdoq_model)
