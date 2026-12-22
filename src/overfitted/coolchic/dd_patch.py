"""Put a Dynamic Dictionary mixture into Cool-chic's latent rate, for joint RD optimisation.

`enable(cfg)` replaces Cool-chic's `compute_rate` (used by the training / test forward and by
the RDOQ of the network parameters) with

    rate = -log2 max((1 - alpha) P_ARM + alpha P_dict, 2^-16)

where P_dict is a mixture of Laplace bins centred on causal neighbours of the same grid (window
rule of src/overfitted/dd/headroom.py, computed with shifts so it is differentiable and
torch.compile friendly). Gradients flow to the coded symbol, to its candidates and to the ARM:
the latents can reorganise themselves to be predictable from the dictionary.

cfg keys: alpha, radius, value (raw | cres | nres), weight (uniform | exp), T, gamma (component
scale = gamma * b of the coded symbol), grids ("all" or list of Cool-chic grid indices).
Only the rate model changes: the bitstream written by cc_encode.py stays ARM-only, so its file
size is the ARM rate of the DD-trained latents; the encoder TSV reports the DD (ideal) rate.
"""

import math

import torch
import torch.nn.functional as F
from torch import Tensor

from ..dd.causal import causal_offsets

CONFIG: dict | None = None
_SIZES: list[tuple[int, int]] | None = None
_ORIGINAL = None


def _laplace_bin(t, mu, scale):
    def cdf(x):
        s = x - mu
        return 0.5 - 0.5 * s.sign() * torch.expm1(-s.abs() / scale)

    return cdf(t + 0.5) - cdf(t - 0.5)


def _shifts(x: Tensor, offsets: list[tuple[int, int]], r: int) -> Tensor:
    """[K, H, W]: x at p + offset (zero outside the grid)."""
    h, w = x.shape
    xp = F.pad(x[None, None], (r, r, r, r))[0, 0]
    return torch.stack([xp[r + dy : r + dy + h, r + dx : r + dx + w] for dy, dx in offsets])


def _grid_rate(x: Tensor, mu: Tensor, scale: Tensor, cfg: dict) -> Tensor:
    h, w = x.shape
    offsets = causal_offsets(w, int(cfg["radius"]))
    p_arm = _laplace_bin(x, mu, scale)
    if not offsets:
        return -torch.log2(torch.clamp_min(p_arm, 2**-16))
    r = int(cfg["radius"])
    valid = _shifts(torch.ones_like(x), offsets, r)  # 1 inside, 0 outside
    vals = _shifts(x, offsets, r)
    value = cfg.get("value", "raw")
    if value == "raw":
        centers = vals
    else:
        mus = _shifts(mu, offsets, r)
        if value == "cres":
            centers = mu[None] + (vals - mus)
        elif value == "nres":
            scs = _shifts(scale, offsets, r).clamp_min(1e-3)
            centers = mu[None] + scale[None] * (vals - mus) / scs
        else:
            raise ValueError(value)
    if cfg.get("weight", "uniform") == "exp":
        d = torch.tensor([math.hypot(dy, dx) for dy, dx in offsets], device=x.device)
        wk = torch.exp(-d / float(cfg["T"])).view(-1, 1, 1) * valid
    else:
        wk = valid
    total = wk.sum(0)
    has = total > 0
    wk = wk / total.clamp_min(1e-12)
    p_dict = (wk * _laplace_bin(x[None], centers, float(cfg["gamma"]) * scale[None])).sum(0)
    a = torch.where(has, torch.full_like(x, float(cfg["alpha"])), torch.zeros_like(x))
    p = (1 - a) * p_arm + a * p_dict
    return -torch.log2(torch.clamp_min(p, 2**-16))


def dd_compute_rate(x: Tensor, expectation: Tensor, scale: Tensor) -> Tensor:
    """Drop-in replacement for coolchic.component.core.arm.compute_rate."""
    if CONFIG is None or _SIZES is None or x.numel() != sum(h * w for h, w in _SIZES):
        return _ORIGINAL(x, expectation, scale)
    grids = CONFIG.get("grids", "all")
    out, ptr = [], 0
    for i, (h, w) in enumerate(_SIZES):
        n = h * w
        xi, mi, si = (v[ptr : ptr + n].view(h, w) for v in (x, expectation, scale))
        if grids == "all" or i in grids:
            out.append(_grid_rate(xi, mi, si, CONFIG).reshape(-1))
        else:
            out.append(_ORIGINAL(xi, mi, si).reshape(-1))
        ptr += n
    return torch.cat(out)


def enable(cfg: dict) -> None:
    """Patch Cool-chic (call after import_coolchic(), before building the encoder)."""
    global CONFIG, _ORIGINAL
    import coolchic.component.core.arm as arm_mod
    import coolchic.component.core.coolchic as cc_mod
    import coolchic.nnquant.rdoq as rdoq_mod

    CONFIG = dict(cfg)
    if _ORIGINAL is None:
        _ORIGINAL = arm_mod.compute_rate
    cc_mod.compute_rate = dd_compute_rate
    rdoq_mod.compute_rate = dd_compute_rate

    orig_init = cc_mod.CoolChicEncoder.__init__

    def init(self, param):
        global _SIZES
        orig_init(self, param)
        _SIZES = [tuple(s[-2:]) for s in param.size_per_latent]

    cc_mod.CoolChicEncoder.__init__ = init
