"""A shared ARM in Cool-chic's encoding loop (E0045): the ARM and IFCE of the residue Cool-chic are
set to a shared model (scripts/arm/shared_arm.py, a model of Cool-chic's own structure, i.e.
without the grid one-hot and of width = spatial context + IFCE outputs), frozen, and not counted in
the network rate (the decoder would hold them: nothing is sent).

    shared_arm_patch.enable("outputs/E0044/fixed-latent/hop.pt")

Patches, on coolchic.component.core.coolchic.CoolChicEncoder:
  * __init__ and reinitialize_parameters (every warm-up candidate is a new encoder): load the
    shared weights into self.arm / self.ifce and set requires_grad False (the optimiser then
    leaves them: their grad stays None);
  * get_network_rate: the arm and ifce entries are 0, so the training log, the choice of the
    quantization steps (quantize_model; with no rate, the finest step wins) and
    results_encoder.tsv count no bits for them.
The bitstream still carries the (finely quantized) ARM so that cc_encode.py decodes it as usual:
its file size includes those bits; compare on the encoder side (results_encoder.tsv).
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
    _SHARED = {"state_dict": ck["state_dict"], "ifce_grids": ifce_grids, "path": str(path)}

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
