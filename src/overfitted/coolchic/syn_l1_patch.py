"""The L1 rate proxy of delta_arm_patch on the synthesis too (E0052).

    syn_l1_patch.enable(bits=16, lmbda=0.02)

Cool-chic trains with no network rate. At low rates the synthesis is about 40% of the network bits
(E0001: ARM 44%, synthesis 41%, IFCE 6%) and the network about 40-47% of the rate (lambda 2e-2).
An L1 on the ARM alone (delta_arm_patch with path None) took a quarter off the ARM's bits with no
cost in latent rate at a weak strength (E0048, kodim23, c = 4). This puts the same term,
lmbda * bits / n_pixels * sum |p|, on the weights and biases of every trainable SynthesisConv2d
(the main branch and the linear stabiliser; the output transform is fixed and left out): each
layer passes them through delta_arm_patch._L1Grad, the identity whose backward adds mu * sign(p),
so the term is traced by torch.compile and counted once per training forward. mu is set on the
layers of every CoolChicEncoder at construction and at each reinitialisation (warm-up candidates).
The parameters stay Cool-chic's own: the bitstream is unchanged.
"""

import torch
import torch.nn.functional as F

from overfitted.coolchic.delta_arm_patch import _L1Grad

_CFG: dict | None = None


def _set_mu(cc) -> None:
    from coolchic.component.core.synthesis import SynthesisConv2d

    if _CFG is None or cc.synthesis is None:
        return
    h, w = cc.param.img_size
    mu = _CFG["lmbda"] * _CFG["bits"] / (h * w)
    for m in cc.synthesis.modules():
        if isinstance(m, SynthesisConv2d):
            m.l1_mu = mu if m.weight.requires_grad else 0.0


def enable(bits: float, lmbda: float) -> None:
    """L1 of bits per unit of |p| on the synthesis, for an encode at lmbda."""
    global _CFG
    from coolchic.component.core import coolchic as ccmod
    from coolchic.component.core import synthesis as synmod

    if bits <= 0:
        raise ValueError(f"bits must be > 0, got {bits}")
    _CFG = {"bits": float(bits), "lmbda": float(lmbda)}

    conv = synmod.SynthesisConv2d
    if not getattr(conv, "_syn_l1_patched", False):

        def forward(self, x):
            padded_x = F.pad(x, (self.pad, self.pad, self.pad, self.pad), mode="replicate")
            w, b = self.weight, self.bias
            mu = getattr(self, "l1_mu", 0.0)
            if mu and torch.is_grad_enabled():
                w, b = _L1Grad.apply(w, mu), _L1Grad.apply(b, mu)
            y = F.conv2d(padded_x, w, b, groups=self.groups)
            return y + x if self.residual else y

        conv.forward = forward
        conv._syn_l1_patched = True

    cls = ccmod.CoolChicEncoder
    if getattr(cls, "_syn_l1_patched", False):
        return
    init, reinit = cls.__init__, cls.reinitialize_parameters

    def __init__(self, *args, **kwargs):
        init(self, *args, **kwargs)
        _set_mu(self)

    def reinitialize_parameters(self):
        reinit(self)
        _set_mu(self)

    cls.__init__ = __init__
    cls.reinitialize_parameters = reinitialize_parameters
    cls._syn_l1_patched = True
