"""Put a Dynamic Dictionary mixture into Cool-chic's latent rate, for joint RD optimisation.

`enable(cfg)` replaces Cool-chic's `compute_rate` (used by the training / test forward and by
the RDOQ of the network parameters) with

    rate = -log2 max((1 - alpha) P_ARM + alpha P_dict, 2^-16)

where P_dict is a mixture of Laplace bins centred on causal neighbours of the same grid (window
rule of src/overfitted/dd/headroom.py, computed with shifts so it is differentiable and
torch.compile friendly). Gradients flow to the coded symbol, to its candidates and to the ARM:
the latents can reorganise themselves to be predictable from the dictionary.

cfg keys: alpha, radius, value (raw | cres | nres), weight (uniform | exp), T, gamma (component
scale = gamma * b of the coded symbol), grids ("all" or list of Cool-chic grid indices), and
    rule: "window" (default) or "search": top-k candidates within `radius` found by a key
          (key: "coarse+tmpl" | "coarse" | "tmpl") on the hard-rounded latents, as the decoder
          would; k: number of candidates; refresh: training steps between searches (the
          candidate positions are held between refreshes, their values stay differentiable).
          At evaluation (no grad) the search is redone whenever the latents changed.
          torch.compile must be disabled for "search" (cc_encode_dd.py does it).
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


_CACHE: dict[int, tuple] = {}  # grid index -> (fingerprint, q, valid, dist, r)
_TRAIN_STEP = 0
TEMPLATE_OFFSETS = [(0, -1), (-1, 0), (-1, -1), (-1, 1)]


def _fingerprint(x: Tensor) -> float:
    """Cheap content hash of the rounded latents (fixed pseudo-random weights, no RNG state)."""
    pattern = torch.frac(torch.sin(torch.arange(x.numel(), device=x.device) * 12.9898) * 43758.5)
    return float((torch.round(x).flatten() * pattern).sum())


@torch.no_grad()
def _search(grids_r: list[Tensor], i: int, cfg: dict):
    from ..dd.causal import Gatherer, search_topk

    g = grids_r[i]
    h, w = g.shape
    offs = causal_offsets(w, int(cfg["radius"]))
    if not offs:
        return None
    feats = []
    key = cfg.get("key", "coarse+tmpl")
    if "coarse" in key:
        for j in range(i + 1, len(grids_r)):  # coarser grids are decoded before grid i
            k = int(round(math.log2(h / grids_r[j].shape[0])))
            ys = torch.arange(h, device=g.device) >> k
            xs = torch.arange(w, device=g.device) >> k
            feats.append(grids_r[j][ys][:, xs])
    if "tmpl" in key:
        gt = Gatherer((h, w), TEMPLATE_OFFSETS, g.device)
        vals, valid = gt.gather({"y": g}, gt.all_offsets())
        feats += list(torch.where(valid, vals["y"], torch.zeros_like(vals["y"])))
    if not feats:
        return None
    gath = Gatherer((h, w), offs, g.device)
    idx, dist = search_topk(gath, torch.stack(feats), int(cfg["k"]))
    q, valid = gath.flat_index(idx)
    return q, valid, dist, gath.r


def _search_candidates(xi: Tensor, mi: Tensor, si: Tensor, i: int, grids_r: list[Tensor]):
    """Values (differentiable), validity and distances of the searched candidates of grid i."""
    global _CACHE
    fp = _fingerprint(xi.detach())
    cached = _CACHE.get(i)
    training = torch.is_grad_enabled()
    refresh = int(CONFIG.get("refresh", 200))
    stale = cached is None or (
        (training and _TRAIN_STEP % refresh == 0) or (not training and cached[0] != fp)
    )
    if stale:
        found = _search(grids_r, i, CONFIG)
        _CACHE[i] = cached = (fp, *found) if found is not None else (fp, None, None, None, 0)
    _, q, valid, dist, r = cached
    if q is None:
        return None

    def take(v):
        return F.pad(v[None, None], (r, r, r, r))[0, 0].flatten()[q]

    return take(xi), take(mi), take(si), valid.float(), dist


def _mixture_rate(x, mu, scale, p_arm, vals, mus, scs, valid, dist, cfg):
    value = cfg.get("value", "raw")
    if value == "raw":
        centers = vals
    elif value == "cres":
        centers = mu[None] + (vals - mus)
    elif value == "nres":
        centers = mu[None] + scale[None] * (vals - mus) / scs.clamp_min(1e-3)
    else:
        raise ValueError(value)
    if cfg.get("weight", "uniform") == "exp":
        wk = torch.exp(-dist / float(cfg["T"])) * valid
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
    if (
        CONFIG is None
        or _SIZES is None
        or torch.jit.is_tracing()  # fvcore FLOP counting traces the model: keep the ARM only
        or x.numel() != sum(h * w for h, w in _SIZES)
    ):
        return _ORIGINAL(x, expectation, scale)
    global _TRAIN_STEP
    grids = CONFIG.get("grids", "all")
    search = CONFIG.get("rule", "window") == "search"
    if search:
        offs = [0]
        for h, w in _SIZES:
            offs.append(offs[-1] + h * w)
        grids_r = [
            torch.round(x[offs[j] : offs[j + 1]].detach()).view(h, w)
            for j, (h, w) in enumerate(_SIZES)
        ]
    out, ptr = [], 0
    for i, (h, w) in enumerate(_SIZES):
        n = h * w
        xi, mi, si = (v[ptr : ptr + n].view(h, w) for v in (x, expectation, scale))
        cand = None
        if (grids == "all" or i in grids) and search:
            cand = _search_candidates(xi, mi, si, i, grids_r)
        if (grids == "all" or i in grids) and not search:
            out.append(_grid_rate(xi, mi, si, CONFIG).reshape(-1))
        elif cand is not None:
            p_arm = _laplace_bin(xi, mi, si)
            out.append(_mixture_rate(xi, mi, si, p_arm, *cand, CONFIG).reshape(-1))
        else:
            out.append(_ORIGINAL(xi, mi, si).reshape(-1))
        ptr += n
    if torch.is_grad_enabled():
        _TRAIN_STEP += 1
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
