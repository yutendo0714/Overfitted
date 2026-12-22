"""Training-free Dynamic Dictionary headroom on fixed Cool-chic latents (E0003, proposal §12.3).

For one decoded Cool-chic state, every latent grid is re-scored under
    P = (1 - alpha) P_ARM + alpha P_dict
for a sweep of candidate rules x value representations x weights x widths x alpha, and the
ideal rate (bits, Cool-chic's estimate formula) is returned per grid and configuration.
The latents, ARM and synthesis are untouched, so the image quality is unchanged.

Candidate rules (all causal in Cool-chic's decoding order, see causal.py):
    window  all offsets within a square radius (rows above + current row)
    random  K random causal offsets within a radius (control for the choice of references)
    search  top-K offsets within a radius by a decoder-side key:
              coarse  values of all coarser, already decoded grids (nearest upsampled)
              tmpl    the 4 nearest causal neighbours in the same grid
              armp    the ARM's own (mu, log b) at that position
Values (centres of the dictionary components):
    raw   y_q                                  (proposal §5)
    cres  mu_p + (y_q - mu_q)                  centred residual (§7.1)
    nres  mu_p + b_p (y_q - mu_q) / b_q        normalised residual (§7.2)
Weights: uniform, or exp(-d / T) with d the spatial distance (window/random) or the key distance
(search). Widths: gamma * b_p (relative to the ARM scale) or a fixed scale s.

Controls without any memory:
    arm-tail   (1 - a) L(mu, b) + a L(mu, g b)   heavier tails only
    arm-scale  L(mu, s b)                        global scale calibration
    uniform    (1 - a) P_ARM + a / 128
"""

from dataclasses import dataclass
from itertools import product

import torch
from torch import Tensor

from ..coolchic.state import CoolchicState, GridState
from .causal import Gatherer, causal_offsets, random_offsets, search_topk
from .mixture import bits, dict_prob, laplace_bin, mix_bits, normalize

TEMPLATE_OFFSETS = [(0, -1), (-1, 0), (-1, -1), (-1, 1)]


@dataclass
class GridInputs:
    grid: GridState
    t: Tensor  # [H, W] symbols (float)
    mu: Tensor
    b: Tensor
    p_arm: Tensor
    coarse: Tensor | None  # [D, H, W] coarser decoded grids, nearest upsampled

    @property
    def shape(self) -> tuple[int, int]:
        return tuple(self.t.shape)


def prepare(state: CoolchicState, device, arm: str = "float") -> list[GridInputs]:
    """Per-grid tensors on `device`. arm="float" (encoder estimate) or "fp" (bitstream)."""
    out = []
    for g in state.grids:
        mu = (g.mu if arm == "float" else g.mu_fp).to(device)
        b = (g.scale if arm == "float" else g.scale_fp).to(device)
        t = g.y.to(device).float()
        coarser = [c for c in state.grids if c.index > g.index]  # decoded before g
        feats = []
        h, w = g.shape
        for c in sorted(coarser, key=lambda c: c.index):
            k = c.downsampling - g.downsampling
            ys = torch.arange(h, device=device) >> k
            xs = torch.arange(w, device=device) >> k
            feats.append(c.y.to(device).float()[ys][:, xs])
        out.append(
            GridInputs(
                grid=g,
                t=t,
                mu=mu,
                b=b,
                p_arm=laplace_bin(t, mu, b),
                coarse=torch.stack(feats) if feats else None,
            )
        )
    return out


def _template(gi: GridInputs) -> Tensor:
    g = Gatherer(gi.shape, TEMPLATE_OFFSETS, gi.t.device)
    vals, valid = g.gather({"y": gi.t}, g.all_offsets())
    return torch.where(valid, vals["y"], torch.zeros_like(vals["y"]))


def _key(gi: GridInputs, key: str) -> Tensor | None:
    parts = []
    for name in key.split("+"):
        if name == "coarse":
            if gi.coarse is None:
                return None
            parts.append(gi.coarse)
        elif name == "tmpl":
            parts.append(_template(gi))
        elif name == "armp":
            parts.append(torch.stack([gi.mu, torch.log2(gi.b)]))
        else:
            raise ValueError(f"unknown key {name!r}")
    return torch.cat(parts)


@dataclass
class Candidates:
    rule: str
    off_idx: Tensor  # [K, H, W], -1 = none
    dist: Tensor  # [K, H, W] distance used by "exp" weights
    vals: dict[str, Tensor]  # y, mu, b at the candidates
    valid: Tensor  # [K, H, W]


HASH_TEMPLATES = {  # causal neighbours whose values must match exactly (rule kind "hash")
    "2": [(0, -1), (-1, 0)],
    "4": [(0, -1), (-1, 0), (-1, -1), (-1, 1)],
    "6": [(0, -1), (-1, 0), (-1, -1), (-1, 1), (0, -2), (-2, 0)],
}


def hash_candidates(gi: GridInputs, rule: dict) -> Candidates | None:
    """The k most recent earlier positions (raster order) whose causal template (rule
    "template": 2, 4 or 6 neighbours, default 4) has exactly the same values, anywhere in the
    causal past. A decoder finds them with a hash chain at O(k) per symbol (as LZ77), whatever
    the distance (E0025). dist = log2(1 + spatial distance), for the weights and features."""
    h, w = gi.shape
    n, k = h * w, int(rule["k"])
    offs = HASH_TEMPLATES[str(rule.get("template", "4"))]
    g = Gatherer((h, w), offs, gi.t.device)
    vals, valid = g.gather({"y": gi.t}, g.all_offsets())
    tm = torch.where(valid, vals["y"], torch.zeros_like(vals["y"])).round().long().flatten(1)
    _, key = torch.unique(tm, dim=1, return_inverse=True)  # [N] template id
    idx = torch.arange(n, device=gi.t.device)
    order = torch.argsort(key * n + idx)  # grouped by template, raster order inside a group
    sk = key[order]
    q = torch.full((k, n), -1, dtype=torch.long, device=gi.t.device)
    for j in range(1, k + 1):  # the j-th previous member of the group: an earlier position
        same = torch.zeros_like(sk, dtype=torch.bool)
        same[j:] = sk[j:] == sk[:-j]
        prev = torch.full_like(order, -1)
        prev[j:] = order[:-j]
        q[j - 1, order] = torch.where(same, prev, torch.full_like(prev, -1))
    ok = q >= 0
    qq = q.clamp_min(0)
    dy = idx.div(w, rounding_mode="floor")[None] - qq.div(w, rounding_mode="floor")
    dx = (idx % w)[None] - qq % w
    dist = torch.where(ok, torch.log2(1 + torch.sqrt((dy * dy + dx * dx).float())), torch.inf)
    flat = {"y": gi.t.flatten(), "mu": gi.mu.flatten(), "b": gi.b.flatten()}
    zero = torch.zeros_like(gi.t.flatten())[qq]
    out = {name: torch.where(ok, v[qq], zero).view(k, h, w) for name, v in flat.items()}
    return Candidates(rule["name"], q.view(k, h, w), dist.view(k, h, w), out, ok.view(k, h, w))


def gather_candidates(gi: GridInputs, rule: dict, seed: int = 0) -> Candidates | None:
    h, w = gi.shape
    kind = rule["kind"]
    if kind == "hash":
        return hash_candidates(gi, rule)
    offs = causal_offsets(w, int(rule["radius"]))
    if not offs:
        return None
    g = Gatherer((h, w), offs, gi.t.device)
    if kind == "window":
        off_idx = g.all_offsets()
        d_sp = torch.tensor([(dy * dy + dx * dx) ** 0.5 for dy, dx in offs], device=gi.t.device)
        dist = d_sp.view(-1, 1, 1).expand_as(off_idx)
    elif kind == "random":
        gen = torch.Generator().manual_seed(seed + 1009 * gi.grid.index)
        off_idx = random_offsets(g, int(rule["k"]), gen)
        d_sp = torch.tensor([(dy * dy + dx * dx) ** 0.5 for dy, dx in offs], device=gi.t.device)
        dist = d_sp[off_idx.clamp_min(0)]
    elif kind == "search":
        feat = _key(gi, rule["key"])
        if feat is None:
            return None
        off_idx, dist = search_topk(g, feat, int(rule["k"]))
    else:
        raise ValueError(kind)
    vals, valid = g.gather({"y": gi.t, "mu": gi.mu, "b": gi.b}, off_idx)
    return Candidates(rule["name"], off_idx, dist, vals, valid)


def centers(gi: GridInputs, c: Candidates, value: str) -> Tensor:
    if value == "raw":
        return c.vals["y"]
    if value == "cres":
        return gi.mu[None] + (c.vals["y"] - c.vals["mu"])
    if value == "nres":
        return gi.mu[None] + gi.b[None] * (c.vals["y"] - c.vals["mu"]) / c.vals["b"].clamp_min(1e-3)
    raise ValueError(value)


def weight_variants(spec: list[dict]) -> list[tuple[str, float | None]]:
    out = []
    for wsp in spec:
        if wsp["name"] == "uniform":
            out.append(("uniform", None))
        else:
            out += [("exp", float(T)) for T in wsp["T"]]
    return out


def width_variants(spec: list[dict]) -> list[tuple[str, float]]:
    out = []
    for wd in spec:
        if wd["name"] == "rel":
            out += [("rel", float(gm)) for gm in wd["gamma"]]
        else:
            out += [("abs", float(s)) for s in wd["s"]]
    return out


@torch.no_grad()
def sweep_grid(gi: GridInputs, cfg: dict, seed: int = 0) -> list[dict]:
    """All configurations of `cfg` on one grid. One row per config, bits per alpha in columns."""
    alphas = [float(a) for a in cfg["alphas"]]
    base_bits = float(bits(gi.p_arm).sum())
    rows = [
        {"family": "B0", "rule": "arm", "bits": base_bits, **{f"a{a:g}": base_bits for a in alphas}}
    ]

    def emit(family, rule, value, weight, wparam, width, wdparam, p_dict, has):
        row = {
            "family": family,
            "rule": rule,
            "value": value,
            "weight": weight,
            "wparam": wparam,
            "width": width,
            "wdparam": wdparam,
            "cover": float(has.float().mean()),
        }
        for a in alphas:
            row[f"a{a:g}"] = float(mix_bits(gi.p_arm, p_dict, a, has).sum())
        rows.append(row)

    for rule in cfg["rules"]:
        cand = gather_candidates(gi, rule, seed)
        if cand is None:
            continue
        for value in cfg["values"]:
            ctr = centers(gi, cand, value)
            for (weight, wparam), (width, wdparam) in product(
                weight_variants(cfg["weights"]), width_variants(cfg["widths"])
            ):
                raw_w = (
                    torch.ones_like(cand.dist)
                    if weight == "uniform"
                    else torch.exp(-cand.dist / wparam)
                )
                w, has = normalize(raw_w, cand.valid)
                scale = (
                    gi.b[None] * wdparam if width == "rel" else torch.full_like(gi.b[None], wdparam)
                )
                p_dict = dict_prob(gi.t, ctr, scale, w)
                emit("dict", rule["name"], value, weight, wparam, width, wdparam, p_dict, has)
        del cand, ctr

    ones = torch.ones_like(gi.t, dtype=torch.bool)
    for gm in cfg.get("controls", {}).get("arm_tail", []):
        emit(
            "ctrl",
            "arm-tail",
            "-",
            "-",
            None,
            "rel",
            float(gm),
            laplace_bin(gi.t, gi.mu, gi.b * float(gm)),
            ones,
        )
    emit("ctrl", "uniform", "-", "-", None, "-", None, torch.full_like(gi.t, 1 / 128), ones)
    for s in cfg.get("controls", {}).get("arm_scale", []):
        b_s = float(bits(laplace_bin(gi.t, gi.mu, gi.b * float(s))).sum())
        rows.append(
            {
                "family": "ctrl",
                "rule": "arm-scale",
                "wdparam": float(s),
                "bits": b_s,
                **{f"a{a:g}": b_s for a in alphas},
            }
        )
    for r in rows:
        r.update(
            grid=gi.grid.name,
            grid_index=gi.grid.index,
            is_hyper=gi.grid.is_hyper,
            n_symbols=gi.t.numel(),
            base_bits=base_bits,
        )
    return rows
