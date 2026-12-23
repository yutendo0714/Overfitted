"""The residue ARM + IFCE sent as a difference from a shared ARM that the decoder holds (E0048).

    delta_arm_patch.enable("outputs/E0044/fixed-latent/hop.pt")

ArmLinear (Cool-chic's linear layer of the ARM and of the IFCE) gets two non-persistent buffers,
w_s and b_s (zeros unless set), and computes with weight + w_s and bias + b_s. In every
CoolChicEncoder, at construction and at each reinitialisation (every warm-up candidate is a new
encoder), the ARM's and the IFCE's layers get the shared weights (quantized once on the finest
q-step grid, as in shared_arm_patch) in w_s / b_s, and their parameters, now the difference, are
set to zero: the ARM starts at the shared one and trains as usual (nothing is frozen; SOAP's weight
decay now pulls towards the shared ARM instead of towards zero). Everything Cool-chic does with
the parameters then sees the difference: the q-step search and RDOQ work on it, the exp-Golomb
network rate counts its bits (what would be sent), and the saved frame_encoder.pt holds it (the
shared ARM is named in delta_arm.json next to it, written by cc_encode_dd.py).

With init_only, the ARM's parameters start at the shared weights instead and w_s / b_s stay zero:
the same start, coded as usual (the control that separates the start from the coding).

With l1_bits > 0, lmbda * l1_bits / n_pixels * sum |p| over the ARM's and the IFCE's parameters is
added to the training loss: each layer passes its weight and bias through _L1Grad, the identity
whose backward adds mu * sign(p) (every ArmLinear runs once per training forward, so the term is
counted once). It lives in the forward, so every warm-up candidate and deep copy has it, and it is
traced by torch.compile (Cool-chic compiles the frame encoder for the main phases; tensor hooks
registered from the forward were replayed at every compiled call and piled up, the first version's
bug). A rate proxy for what is sent, l1_bits bits per unit of |p| (Cool-chic trains with no
network rate at all). 64 is about two bits per step of 1/32 near zero. With a shared ARM the
parameters are the difference (pulled towards the shared ARM); with path None there is no shared
ARM and the L1 pulls Cool-chic's own ARM towards zero (the control: sparsity alone).

The bitstream is not supported (its fixed-point ARM needs the weights on the sent q-step grid,
which the shared weights plus the difference are not): encode with --nobitstream and compare on
the encoder side (results_encoder.tsv).
"""

from pathlib import Path

import torch

from overfitted.coolchic import shared_arm_patch as sap

_SHARED: dict | None = None


def _layers(cc) -> list[tuple[object, str]]:
    """(ArmLinear, shared name prefix) for the ARM's and the IFCE's layers of cc."""
    n_hidden = len(cc.arm.mlp) // 2  # [linear, relu] * n_hidden + [linear]
    out = [(cc.arm.mlp[2 * i], f"hidden.{i}") for i in range(n_hidden)]
    out += [(cc.arm.mlp[2 * n_hidden], "out"), (cc.arm.stabiliser_branch, "stab")]
    if cc.ifce is not None:
        for k, g in enumerate(sorted(cc.ifce.index_to_arm)):
            out.append((cc.ifce.arms[cc.ifce.index_to_arm[g]].mlp[0], f"ifce.{k}"))
    return out


def _set_start(cc) -> None:
    if _SHARED is None or cc.arm is None:
        return
    h, w = cc.param.img_size
    mu = _SHARED["lmbda"] * _SHARED["l1_bits"] / (h * w) if _SHARED["l1_bits"] else 0.0
    sd = _SHARED["state_dict"]
    if sd is not None:
        grids = sorted(cc.ifce.index_to_arm) if cc.ifce is not None else []
        if grids != _SHARED["ifce_grids"]:
            raise ValueError(f"IFCE on grids {grids}, the shared ARM's on {_SHARED['ifce_grids']}")
    with torch.no_grad():
        for layer, name in _layers(cc):
            layer.l1_mu = mu
            if sd is None:
                continue
            w, b = sd[f"{name}.weight"], sd[f"{name}.bias"]
            if tuple(layer.weight.shape) != tuple(w.shape):
                raise ValueError(
                    f"shared {name}.weight {tuple(w.shape)} does not fit "
                    f"{tuple(layer.weight.shape)}"
                )
            dev = layer.weight.device
            if _SHARED["init_only"]:
                layer.weight.copy_(w.to(dev))
                layer.bias.copy_(b.to(dev))
                layer.w_s.zero_()
                layer.b_s.zero_()
            else:
                layer.w_s = w.to(dev).clone()
                layer.b_s = b.to(dev).clone()
                layer.weight.zero_()
                layer.bias.zero_()


class _L1Grad(torch.autograd.Function):
    """Identity forward; backward adds mu * sign(p): the gradient of mu * sum |p|."""

    @staticmethod
    def forward(ctx, p: torch.Tensor, mu: float) -> torch.Tensor:
        ctx.save_for_backward(p)
        ctx.mu = mu
        return p.view_as(p)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        (p,) = ctx.saved_tensors
        return grad + ctx.mu * torch.sign(p), None


def absolute_state(cc) -> dict:
    """cc's ARM + IFCE as absolute weights (difference + shared), in SharedArm names."""
    out = {}
    for layer, name in _layers(cc):
        out[f"{name}.weight"] = (layer.weight + layer.w_s).detach().cpu()
        out[f"{name}.bias"] = (layer.bias + layer.b_s).detach().cpu()
    return out


def enable(
    path: str | Path | None,
    init_only: bool = False,
    l1_bits: float = 0.0,
    lmbda: float | None = None,
) -> None:
    """Send the ARM as a difference from the shared ARM at path (None: no shared ARM, only the
    L1 rate proxy, which then needs l1_bits > 0). lmbda: the encode's lambda, needed for l1_bits."""
    global _SHARED
    from coolchic.component.core import arm as armmod
    from coolchic.component.core import coolchic as ccmod

    if l1_bits < 0:
        raise ValueError(f"l1_bits must be >= 0, got {l1_bits}")
    if l1_bits and lmbda is None:
        raise ValueError("l1_bits needs the encode's lmbda")
    if path is None and not l1_bits:
        raise ValueError("no shared ARM and no L1: nothing to do")
    if path is None and init_only:
        raise ValueError("init_only needs a shared ARM")
    state_dict, ifce_grids = None, []
    if path is not None:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        spec, shape = ck["spec"], ck["shape"]
        if spec.get("grid_onehot"):
            raise ValueError(f"{path}: a grid one-hot does not fit Cool-chic's ARM")
        state_dict = sap._quantize_state(ck["state_dict"])
        ifce_grids = [g for g, c in enumerate(shape["n_ifce_in"]) if c > 0]
    _SHARED = {
        "state_dict": state_dict,
        "ifce_grids": ifce_grids,
        "path": None if path is None else str(path),
        "init_only": bool(init_only),
        "l1_bits": float(l1_bits),
        "lmbda": None if lmbda is None else float(lmbda),
    }

    lin = armmod.ArmLinear
    if not getattr(lin, "_delta_patched", False):
        lin_init = lin.__init__

        def lin_init_patched(self, in_channels, out_channels, residual=False):
            lin_init(self, in_channels, out_channels, residual)
            self.register_buffer("w_s", torch.zeros(out_channels, in_channels), persistent=False)
            self.register_buffer("b_s", torch.zeros(out_channels), persistent=False)

        def lin_forward(self, x):
            w, b = self.weight, self.bias
            mu = getattr(self, "l1_mu", 0.0)
            if mu and torch.is_grad_enabled():
                w, b = _L1Grad.apply(w, mu), _L1Grad.apply(b, mu)
            w_s = getattr(self, "w_s", None)  # None: a layer built before the patch
            if w_s is None:
                y = torch.nn.functional.linear(x, w, bias=b)
            else:
                y = torch.nn.functional.linear(x, w + w_s, bias=b + self.b_s)
            return y + x if self.residual else y

        lin.__init__ = lin_init_patched
        lin.forward = lin_forward
        lin._delta_patched = True

    cls = ccmod.CoolChicEncoder
    if getattr(cls, "_delta_arm_patched", False):
        return
    init, reinit = cls.__init__, cls.reinitialize_parameters

    def __init__(self, *args, **kwargs):
        init(self, *args, **kwargs)
        _set_start(self)

    def reinitialize_parameters(self):
        reinit(self)
        _set_start(self)

    cls.__init__ = __init__
    cls.reinitialize_parameters = reinitialize_parameters
    cls._delta_arm_patched = True
