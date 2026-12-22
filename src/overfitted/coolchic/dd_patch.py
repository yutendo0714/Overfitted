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
          Controls with the same mixture machinery (E0015):
          "random": k random causal offsets within `radius` per position, drawn from a fixed
          seed (cfg "seed", default 0) so the decoder could draw the same; distance = spatial
          distance (only used with weight "exp"). Same caching as "search", no compile.
          "self": no dictionary, one component L(mu, gamma * b) at the ARM mean, i.e. a
          two-scale mixture of the ARM distribution with the same alpha / gate / gamma.
Shared head (E0022/E0023, cfg "head": a head file written by scripts/dd/universal_head.py,
heads/<refs>_<name>.pt): a mixture head (mix: alpha and width; mixr: also a refinement
L(mu + b d, b e^s) of the ARM component) trained offline on other images, fixed in the decoder
and not paid for. It reads the decoder-side features and candidates of every symbol (detached,
like gate_features) and replaces the per-grid alpha / gamma. cfg "head_adapt": "none" (default)
or "bias" (a learnable offset of its last layer's bias, a few numbers per image, to be paid).
The candidate settings (rule, radius, k, key, value, T, weight exp) must be the head's own.
cfg grids: "main" puts the DD on the non-hyper grids only (where E0022's heads were trained).
Sparse DD (E0034), with a head: cfg "gate_log2b" tau keeps the head's mixture only on the
symbols with log2(b) > tau, and cfg "skip_flat" only where the template (the four causal
neighbours) is not all zero; the other symbols get the plain ARM (no refinement either), so a
decoder would search and run the head only on the kept symbols. cfg "gate_random" p (control,
E0035): a fixed pseudo-random subset with probability p per symbol (seeded by cfg "gate_seed"
and the grid index, so a decoder could draw it too).

Only the rate model changes: the bitstream written by cc_encode.py stays ARM-only, so its file
size is the ARM rate of the DD-trained latents; the encoder TSV reports the DD (ideal) rate.

Hard dictionary (hypothesis H-M, cfg["hard"] = true): during Cool-chic's softround phase the
coded value and its neighbours are soft-rounded and noisy, which blurs their integer differences
and makes "copy a neighbour" look more likely than it is for the integer symbols the decoder
sees (a learnable alpha grows under softround and shrinks under hardround, E0006). With hard,
the dictionary part (the coded value and the candidate values) uses straight-through hard
rounding: round() in the forward pass, identity in the backward pass. The ARM part keeps
Cool-chic's soft value; the search key always uses hard-rounded latents.

Learnable mixture (hypothesis H-D): cfg["learn"] lists which of
    alpha    per-grid mixture weight        alpha_i = sigmoid(logit(alpha0) + a_i [+ s_i log2 b])
    gate     per-grid slope s_i of the mixture weight in log2 of the ARM scale b
    gamma    per-grid component width       gamma_i = gamma0 exp(g_i)
    weights  per-grid logits added to the candidate log-weights (per offset for the window
             rule, per rank for the search rule)
    features per-grid (or shared) coefficients of decoder-side features x of the candidate set
             (cfg["gate_features"], names of overfitted.dd.learned_gate.FEATURES_DICT, e.g.
             log_dist, spread; FEATURES_SELF for the self rule; not for the window rule) in the
             mixture weight and the width (E0019):
             alpha_i = sigmoid(... + c_i . x),  gamma_i = gamma0 exp(g_i + clip(e_i . x, +-4))
are trained with the rest of the encoder (cfg["param_scale"] multiplies the raw parameters, i.e.
scales their effective step size). cfg["shared"] = true uses one alpha / slope / gamma for all
grids (3 numbers to send instead of 3 per grid; E0017). They live in a `dd` sub-module
(DDParams) of every CoolChicEncoder, in the SOAP weight group whose weight decay pulls them back
to the configured values, and get_param() includes them so that Cool-chic's best-model reloads
keep them. A wrapper around CoolChicEncoder.forward points the rate function at the parameters
of the encoder being run. Every test() during training prints "[dd] {json}" with the current
values and cc_encode_dd.py writes the final ones to <workdir>/dd_params.json. Their own rate (a
few floats per grid) is not counted. Without "learn" no sub-module is created and nothing else
changes.
"""

import json
import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..dd.causal import causal_offsets

CONFIG: dict | None = None
_SIZES: list[tuple[int, int]] | None = None
_DS: list[int] | None = None  # log2 downsampling of every grid (Cool-chic order)
_HYPER: list[bool] | None = None  # hyperlatent flags (entropy model only)
_ORIGINAL = None
_ACTIVE: "DDParams | None" = None  # parameters of the encoder whose forward is running
LEARNABLE = ("alpha", "gate", "gamma", "weights", "features")


class DDParams(nn.Module):
    """Per-grid DD mixture parameters of one CoolChicEncoder (zeros = the configured values).

    Parameters that are not learned are buffers, so the optimiser never sees them.
    """

    def __init__(self, n_cand: list[int], cfg: dict):
        super().__init__()
        learn = set(cfg.get("learn", []))
        if learn - set(LEARNABLE):
            raise ValueError(f"unknown learnable DD parameters: {sorted(learn - set(LEARNABLE))}")
        self.learn = sorted(learn)
        self.shared = bool(cfg.get("shared", False))
        self.n_grids = len(n_cand)
        # raw parameters are multiplied by this: a larger effective step size than the encoder's
        # lr (useful when fine-tuning at a small lr) without a separate optimiser group
        self.scale = float(cfg.get("param_scale", 1.0))
        self.alpha0 = float(cfg["alpha"])
        self.gamma0 = float(cfg["gamma"])
        self.logit0 = math.log(self.alpha0 / (1.0 - self.alpha0))
        n = 1 if self.shared else len(n_cand)
        self._add("alpha_logit", n, "alpha" in learn)
        self._add("alpha_slope", n, "gate" in learn)
        self._add("log_gamma", n, "gamma" in learn)
        self.feat_names = list(cfg.get("gate_features", []))
        if ("features" in learn) != bool(self.feat_names):
            raise ValueError('learn "features" goes with a non-empty cfg["gate_features"]')
        for name in ("feat_a", "feat_g"):  # coefficients in the alpha logit / the log width
            t = torch.zeros(n, len(self.feat_names))
            if "features" in learn:
                self.register_parameter(name, nn.Parameter(t))
            else:
                self.register_buffer(name, t)
        for i, k in enumerate(n_cand):
            if k > 0:
                self._add(f"w_logit_{i}", k, "weights" in learn)
        self.head = None
        if cfg.get("head"):
            self._load_head(cfg)
        elif (
            cfg.get("gate_log2b") is not None
            or cfg.get("gate_random") is not None
            or (cfg.get("skip_flat"))
        ):
            raise ValueError("gate_log2b / skip_flat / gate_random (sparse DD) need a head")

    def _load_head(self, cfg: dict) -> None:
        """The shared head of cfg["head"]: kept out of the module tree (no parameter, not in the
        state dict: it is part of the decoder, not of the image), plus its bias offset."""
        from pathlib import Path

        from ..dd import learned_gate as lg
        from ..paths import PROJECT_ROOT

        if self.learn or self.feat_names:
            raise ValueError("a shared head replaces learn / gate_features: use head_adapt")
        path = Path(cfg["head"])
        ck = torch.load(
            path if path.is_absolute() else PROJECT_ROOT / path,
            map_location="cpu",
            weights_only=False,
        )
        spec, ref, hc = ck["spec"], ck["ref"], ck["cfg"]
        kind = spec.get("head", "mix")
        if kind not in ("mix", "mixr") or ref["rule"] is None:
            raise ValueError(f"{path}: only dictionary mixture heads (mix, mixr) can be used")
        if spec.get("z_dim"):
            raise ValueError(f"{path}: heads with image codes (E0029) are not supported here yet")
        rule = ref["rule"]
        want = {
            "rule": rule["kind"],
            "radius": int(rule["radius"]),
            "k": int(rule["k"]),
            "value": hc["value"],
            "T": float(hc["T"]),
            "weight": "exp",
        }
        if rule["kind"] == "search":
            want["key"] = rule["key"]
        got = {
            k: type(v)(cfg[k]) if k in cfg and isinstance(v, int | float) else cfg.get(k)
            for k, v in want.items()
        }
        if got != want:
            raise ValueError(f"{path} was trained with {want}, the DD config has {got}")
        model = lg.make_head(spec, int(ck["n_in"]), alpha0=hc["alpha0"], g0=hc["gamma0"])
        model.load_state_dict(ck["state_dict"])
        model.requires_grad_(False)
        object.__setattr__(self, "head", model)
        self.head_path = str(cfg["head"])
        self.head_kind = kind
        # inputs in the order of universal_head.all_names + head_symbols: the features, the
        # causal feedback (E0026), then the candidates
        sel = spec.get("features")
        fb = list(ref.get("feedback") or [])
        if set(fb) - set(lg.FEEDBACK):
            raise ValueError(
                f"{path}: unknown feedback features {sorted(set(fb) - set(lg.FEEDBACK))}"
            )
        self.head_names = [n for n in lg.FEATURES_DICT if sel is None or n in sel]
        self.head_feedback = [n for n in lg.FEEDBACK if n in fb and (sel is None or n in sel)]
        self.head_fb_radius = int(ref.get("feedback_radius", 8))
        self.head_cands = bool(spec.get("cands"))
        extra = list(spec.get("cand_extra") or [])  # per-candidate inputs (E0032)
        if extra and not self.head_cands:
            raise ValueError(f"{path}: cand_extra goes with cands")
        if set(extra) - set(lg.CAND_EXTRA):
            raise ValueError(
                f"{path}: unknown candidate inputs {sorted(set(extra) - set(lg.CAND_EXTRA))}"
            )
        self.head_cand_extra = extra
        n_cand_in = (2 + len(extra)) * int(rule["k"]) * self.head_cands
        n_in = len(self.head_names) + len(self.head_feedback) + n_cand_in
        if n_in != int(ck["n_in"]):
            raise ValueError(f"{path}: {ck['n_in']} inputs, the DD would give it {n_in}")
        self.head_level_by = hc["level_by"]
        self.head_g0 = float(hc["gamma0"])
        # feedback of a sparse DD (E0037): only from the positions searched under this gate,
        # which must be the DD's own gate
        self.head_fb_gate = ref.get("feedback_gate") if self.head_feedback else None
        if self.head_fb_gate:
            g = self.head_fb_gate
            mine = (cfg.get("gate_log2b"), bool(cfg.get("skip_flat")))
            theirs = (g.get("log2b"), bool(g.get("skip_flat")))
            if (
                mine[1] != theirs[1]
                or (mine[0] is None) != (theirs[0] is None)
                or (mine[0] is not None and float(mine[0]) != float(theirs[0]))
            ):
                raise ValueError(f"{path}: feedback for the gate {g}, the DD's gate is {mine}")
        adapt = cfg.get("head_adapt", "none")
        if adapt not in ("none", "bias"):
            raise ValueError(f"unknown head_adapt {adapt!r}")
        self._add("head_bias", lg.output_bias(model).numel(), adapt == "bias")

    def head_outputs(
        self, feats: Tensor, centres: Tensor, w: Tensor, mu: Tensor, b: Tensor, extra=()
    ):
        """[n_out, H, W] outputs of the shared head (alpha logit, log width, [d, s]); extra:
        the per-candidate inputs [K, H, W] in the order of the head's cand_extra."""
        head = self.head
        if next(head.parameters()).device != feats.device:
            head.to(feats.device)
        xin = [feats.flatten(1)]
        if self.head_cands:  # learned_gate.candidate_inputs
            off = ((centres - mu[None]) / b[None]).clamp(-8, 8) / 4 * (w > 0)
            xin += [off.flatten(1), w.flatten(1)] + [e.flatten(1) for e in extra]
        x = torch.cat(xin).T
        raw = head._raw(x) + self.scale * self.head_bias
        return raw.T.reshape(-1, *mu.shape)

    def _add(self, name: str, n: int, learnable: bool) -> None:
        t = torch.zeros(n)
        if learnable:
            self.register_parameter(name, nn.Parameter(t))
        else:
            self.register_buffer(name, t)

    def _g(self, i: int) -> int:
        return 0 if self.shared else i

    def alpha(self, i: int, scale: Tensor, feats: Tensor | None = None) -> Tensor:
        z = self.logit0 + self.scale * self.alpha_logit[self._g(i)]
        if "gate" in self.learn:
            z = z + self.scale * self.alpha_slope[self._g(i)] * torch.log2(scale)
        if feats is not None and self.feat_names:
            z = z + self.scale * torch.tensordot(self.feat_a[self._g(i)], feats, dims=1)
        return torch.sigmoid(z)

    def gamma(self, i: int, feats: Tensor | None = None) -> Tensor:
        lg = self.scale * self.log_gamma[self._g(i)]
        if feats is not None and self.feat_names:
            lg = lg + (self.scale * torch.tensordot(self.feat_g[self._g(i)], feats, dims=1)).clamp(
                -4, 4
            )
        return self.gamma0 * torch.exp(lg)

    def w_logit(self, i: int) -> Tensor | None:
        w = getattr(self, f"w_logit_{i}", None)
        return None if w is None else self.scale * w

    @torch.no_grad()
    def summary(self) -> dict:
        s = self.scale
        rep = self.n_grids if self.shared else 1  # report one value per grid either way
        out = {
            "alpha": torch.sigmoid(self.logit0 + s * self.alpha_logit).tolist() * rep,
            "gamma": (self.gamma0 * torch.exp(s * self.log_gamma)).tolist() * rep,
        }
        if "gate" in self.learn:
            out["slope"] = (s * self.alpha_slope).tolist() * rep
        if self.feat_names:
            out["gate_features"] = self.feat_names
            out["feat_alpha"] = (s * self.feat_a).tolist() * rep
            out["feat_gamma"] = (s * self.feat_g).tolist() * rep
        if self.head is not None:
            out = {"head": self.head_path, "head_kind": self.head_kind}
            if self.head_feedback:
                out["head_feedback"] = self.head_feedback
            if self.head_fb_gate:
                out["head_fb_gate"] = self.head_fb_gate
            if self.head_cand_extra:
                out["head_cand_extra"] = self.head_cand_extra
            out["head_bias"] = (s * self.head_bias).tolist()
            return out
        if "weights" in self.learn:
            out["w_logit"] = {
                name.removeprefix("w_logit_"): (s * t).tolist()
                for name, t in self.state_dict().items()
                if name.startswith("w_logit_")
            }
        return out


def _alpha(i: int, scale: Tensor, feats: Tensor | None = None):
    return float(CONFIG["alpha"]) if _ACTIVE is None else _ACTIVE.alpha(i, scale, feats)


def _gamma(i: int, feats: Tensor | None = None):
    return float(CONFIG["gamma"]) if _ACTIVE is None else _ACTIVE.gamma(i, feats)


def _weights(base_logw: Tensor | None, valid: Tensor, i: int) -> Tensor:
    """Normalised candidate weights [K, H, W] from log-weights [K, 1, 1] / [K, H, W] or None
    (uniform), restricted to the valid candidates, plus the learnt per-candidate logits."""
    extra = None if _ACTIVE is None else _ACTIVE.w_logit(i)
    if base_logw is None and extra is None:
        wk = valid
    else:
        logw = torch.zeros_like(valid) if base_logw is None else base_logw.expand_as(valid)
        if extra is not None:
            logw = logw + extra.view(-1, 1, 1)
        logw = torch.where(valid > 0, logw, torch.full_like(logw, -1e4))
        wk = torch.exp(logw - logw.amax(0, keepdim=True)) * valid
    return wk / wk.sum(0).clamp_min(1e-12)


def _ste_round(x: Tensor) -> Tensor:
    """round(x) in the forward pass, identity gradient."""
    return x + (torch.round(x) - x).detach()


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


def _grid_rate(x: Tensor, mu: Tensor, scale: Tensor, cfg: dict, i: int) -> Tensor:
    h, w = x.shape
    offsets = causal_offsets(w, int(cfg["radius"]))
    p_arm = _laplace_bin(x, mu, scale)
    if not offsets:
        return -torch.log2(torch.clamp_min(p_arm, 2**-16))
    r = int(cfg["radius"])
    valid = _shifts(torch.ones_like(x), offsets, r)  # 1 inside, 0 outside
    x_dd = _ste_round(x) if cfg.get("hard") else x  # value seen by the dictionary part
    vals = _shifts(x_dd, offsets, r)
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
    has = valid.sum(0) > 0
    if _ACTIVE is None:  # fixed mixture: exactly the original computation
        if cfg.get("weight", "uniform") == "exp":
            d = torch.tensor([math.hypot(dy, dx) for dy, dx in offsets], device=x.device)
            wk = torch.exp(-d / float(cfg["T"])).view(-1, 1, 1) * valid
        else:
            wk = valid
        wk = wk / wk.sum(0).clamp_min(1e-12)
    else:
        base = None
        if cfg.get("weight", "uniform") == "exp":
            d = torch.tensor([math.hypot(dy, dx) for dy, dx in offsets], device=x.device)
            base = (-d / float(cfg["T"])).view(-1, 1, 1)
        wk = _weights(base, valid, i)
    p_dict = (wk * _laplace_bin(x_dd[None], centers, _gamma(i) * scale[None])).sum(0)
    a = torch.where(has, _alpha(i, scale) * torch.ones_like(x), torch.zeros_like(x))
    p = (1 - a) * p_arm + a * p_dict
    return -torch.log2(torch.clamp_min(p, 2**-16))


_CACHE: dict[int, tuple] = {}  # grid index -> (fingerprint, q, valid, dist, r, spatial dist)
_RAND_KEEP: dict[tuple, Tensor] = {}  # (grid index, shape) -> the gate_random subset
SEARCHED = ("search", "random")  # rules whose candidate positions are cached between refreshes
RULES = ("window", *SEARCHED, "self")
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
    if cfg.get("rule") == "random":
        from ..dd.causal import random_offsets

        gath = Gatherer((h, w), offs, g.device)
        gen = torch.Generator().manual_seed(int(cfg.get("seed", 0)) + 1009 * i)
        idx = random_offsets(gath, int(cfg["k"]), gen)
        q, valid = gath.flat_index(idx)
        d_sp = torch.tensor([math.hypot(dy, dx) for dy, dx in offs], device=g.device)
        sd = d_sp[idx.clamp_min(0)]
        return q, valid, sd, gath.r, sd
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
    d_sp = torch.tensor([math.hypot(dy, dx) for dy, dx in offs], device=g.device)
    return q, valid, dist, gath.r, d_sp[idx.clamp_min(0)]


def _search_candidates(xi: Tensor, mi: Tensor, si: Tensor, i: int, grids_r: list[Tensor]):
    """Values (differentiable), validity, key distances and spatial distances of the searched
    candidates of grid i."""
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
        _CACHE[i] = cached = (fp, *found) if found is not None else (fp, None, None, None, 0, None)
    _, q, valid, dist, r, sd = cached
    if q is None:
        return None

    def take(v):
        return F.pad(v[None, None], (r, r, r, r))[0, 0].flatten()[q]

    x_dd = _ste_round(xi) if CONFIG.get("hard") else xi
    return take(x_dd), take(mi), take(si), valid.float(), dist, sd


def _mixture_rate(x, mu, scale, p_arm, vals, mus, scs, valid, dist, sd, cfg, i):
    x_dd = _ste_round(x) if cfg.get("hard") else x  # value seen by the dictionary part
    value = cfg.get("value", "raw")
    if value == "raw":
        centers = vals
    elif value == "cres":
        centers = mu[None] + (vals - mus)
    elif value == "nres":
        centers = mu[None] + scale[None] * (vals - mus) / scs.clamp_min(1e-3)
    else:
        raise ValueError(value)
    has = valid.sum(0) > 0
    if _ACTIVE is None:  # fixed mixture: exactly the original computation
        if cfg.get("weight", "uniform") == "exp":
            wk = torch.exp(-dist / float(cfg["T"])) * valid
        else:
            wk = valid
        wk = wk / wk.sum(0).clamp_min(1e-12)
    else:
        base = -dist / float(cfg["T"]) if cfg.get("weight", "uniform") == "exp" else None
        wk = _weights(base, valid, i)
    if _ACTIVE is not None and _ACTIVE.head is not None:
        return _head_rate(x, x_dd, mu, scale, p_arm, centers, wk, has, dist, i, scs, valid, sd)
    feats = None
    if _ACTIVE is not None and _ACTIVE.feat_names:  # decoder-side gate features (E0019)
        from ..dd.learned_gate import gate_features

        ctr = None if cfg.get("rule") == "self" else centers.detach()
        feats = gate_features(
            mu.detach(), scale.detach(), ctr, wk.detach(), dist, i / 10, _ACTIVE.feat_names
        )
    width = (_gamma(i, feats) * scale)[None]
    p_dict = (wk * _laplace_bin(x_dd[None], centers, width)).sum(0)
    a = torch.where(has, _alpha(i, scale, feats) * torch.ones_like(x), torch.zeros_like(x))
    p = (1 - a) * p_arm + a * p_dict
    return -torch.log2(torch.clamp_min(p, 2**-16))


def _head_rate(x, x_dd, mu, scale, p_arm, centers, wk, has, dist, i, scs, valid, sd):
    """The mixture of the shared head (E0023): alpha, width [and the ARM refinement] per symbol,
    from the same detached inputs as in the fixed-latent analysis (learned_gate.Gate.bits).
    scs / valid / sd: the candidates' own ARM widths, validity and spatial distances (E0032)."""
    from ..dd.learned_gate import feedback_features, gate_features

    d = _ACTIVE
    level = (_DS[i] if d.head_level_by == "ds" else i) / 10
    m, b, c, w = mu.detach(), scale.detach(), centers.detach(), wk.detach()
    feats = gate_features(m, b, c, w, dist, level, d.head_names)
    keep = _sparse_keep(x, b, i)
    if d.head_feedback:  # from the decoded symbols around (E0026)
        t = torch.round(x.detach())
        searched = keep if d.head_fb_gate else None  # (E0037)
        fb = feedback_features(t, m, c, w, d.head_fb_radius, d.head_feedback, keep=searched)
        feats = torch.cat([feats, fb])
    extra = []
    for e in d.head_cand_extra:  # as learned_gate.collect(cand_extra=True)
        if e == "b":
            rel = torch.log2(scs.detach().clamp_min(1e-6) / b[None])
            extra.append(rel.clamp(-4, 4) / 4 * valid)
        elif sd is None:
            raise ValueError("candidate input 'sd': the rule gives no spatial distances")
        else:
            extra.append(torch.log1p(sd) / 4 * valid)
    out = d.head_outputs(feats, c, w, m, b, extra)
    p_plain = p_arm
    a = torch.where(has, torch.sigmoid(out[0]), torch.zeros_like(x))
    width = d.head_g0 * torch.exp(out[1].clamp(-4, 4)) * scale
    if d.head_kind == "mixr":
        p_arm = _laplace_bin(
            x, mu + scale * out[2].clamp(-8, 8), scale * torch.exp(out[3].clamp(-4, 4))
        )
    p_dict = (wk * _laplace_bin(x_dd[None], centers, width[None])).sum(0)
    p = (1 - a) * p_arm + a * p_dict
    if keep is not None:
        p = torch.where(keep, p, p_plain)
    return -torch.log2(torch.clamp_min(p, 2**-16))


def _sparse_keep(x: Tensor, b: Tensor, i: int) -> Tensor | None:
    """Symbols on which a sparse DD runs (cfg gate_log2b / skip_flat / gate_random, E0034 /
    E0035) on grid i; None: all."""
    keep = None
    tau = CONFIG.get("gate_log2b")
    if tau is not None:
        keep = torch.log2(b) > float(tau)
    p = CONFIG.get("gate_random")
    if p is not None:
        key = (i, tuple(x.shape))
        if key not in _RAND_KEEP:
            g = torch.Generator().manual_seed(1000 * int(CONFIG.get("gate_seed", 0)) + i)
            _RAND_KEEP[key] = (torch.rand(x.shape, generator=g) < float(p)).to(x.device)
        keep = _RAND_KEEP[key] if keep is None else keep & _RAND_KEEP[key]
    if CONFIG.get("skip_flat"):
        tmpl = _shifts(torch.round(x.detach()), TEMPLATE_OFFSETS, 1)
        busy = (tmpl != 0).any(0)
        keep = busy if keep is None else keep & busy
    return keep


def _on(i: int) -> bool:
    grids = CONFIG.get("grids", "all")
    if grids == "main":
        return _HYPER is not None and not _HYPER[i]
    return grids == "all" or i in grids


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
    rule = CONFIG.get("rule", "window")
    search = rule in SEARCHED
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
        on = _on(i)
        if on and search:
            cand = _search_candidates(xi, mi, si, i, grids_r)
        elif on and rule == "self":
            one = torch.ones_like(xi)[None]
            cand = (mi[None], mi[None], si[None], one, torch.zeros_like(one), None)
        if on and rule == "window":
            out.append(_grid_rate(xi, mi, si, CONFIG, i).reshape(-1))
        elif cand is not None:
            p_arm = _laplace_bin(xi, mi, si)
            out.append(_mixture_rate(xi, mi, si, p_arm, *cand, CONFIG, i).reshape(-1))
        else:
            out.append(_ORIGINAL(xi, mi, si).reshape(-1))
        ptr += n
    if search and torch.is_grad_enabled():  # (no-op for the compiled window rule)
        _TRAIN_STEP += 1
    return torch.cat(out)


def enable(cfg: dict) -> None:
    """Patch Cool-chic (call after import_coolchic(), before building the encoder)."""
    global CONFIG, _ORIGINAL
    if cfg.get("rule", "window") not in RULES:
        raise ValueError(f"unknown DD rule {cfg.get('rule')!r}, expected one of {RULES}")
    if cfg.get("gate_features") and cfg.get("rule", "window") == "window":
        raise ValueError("gate_features need the search, random or self rule")
    if cfg.get("head") and cfg.get("rule", "window") not in SEARCHED:
        raise ValueError("a shared head needs the search or random rule")
    import coolchic.component.core.arm as arm_mod
    import coolchic.component.core.coolchic as cc_mod
    import coolchic.nnquant.rdoq as rdoq_mod

    CONFIG = dict(cfg)
    _RAND_KEEP.clear()
    if _ORIGINAL is None:
        _ORIGINAL = arm_mod.compute_rate
    cc_mod.compute_rate = dd_compute_rate
    rdoq_mod.compute_rate = dd_compute_rate

    orig_init = cc_mod.CoolChicEncoder.__init__

    def init(self, param):
        global _SIZES, _DS, _HYPER
        orig_init(self, param)
        _SIZES = [tuple(s[-2:]) for s in param.size_per_latent]
        img_h = param.img_size[0]
        _DS = [int(math.ceil(math.log2(img_h / h))) if h else 0 for h, _ in _SIZES]
        _HYPER = [bool(f) for f in param.flag_is_hyperlatent]
        if CONFIG.get("learn") or CONFIG.get("head"):
            self.dd = DDParams(_n_candidates(_SIZES, CONFIG, _HYPER), CONFIG)

    cc_mod.CoolChicEncoder.__init__ = init
    if not (CONFIG.get("learn") or CONFIG.get("head")):
        return

    orig_get_param = cc_mod.CoolChicEncoder.get_param
    orig_forward = cc_mod.CoolChicEncoder.forward

    def get_param(self):
        param = orig_get_param(self)
        if getattr(self, "dd", None) is not None:
            param.update({f"dd.{k}": v.detach().clone() for k, v in self.dd.state_dict().items()})
        return param

    def forward(self, *args, **kwargs):
        global _ACTIVE
        _ACTIVE = getattr(self, "dd", None)
        return orig_forward(self, *args, **kwargs)

    cc_mod.CoolChicEncoder.get_param = get_param
    cc_mod.CoolChicEncoder.forward = forward

    import coolchic.training.train as train_mod

    orig_test = train_mod.test

    def test_and_report(*args, **kwargs):
        out = orig_test(*args, **kwargs)
        if _ACTIVE is not None:
            print("[dd] " + json.dumps(_rounded(_ACTIVE.summary())), flush=True)
        return out

    train_mod.test = test_and_report


def _n_candidates(
    sizes: list[tuple[int, int]], cfg: dict, hyper: list[bool] | None = None
) -> list[int]:
    grids = cfg.get("grids", "all")
    out = []
    for i, (_, w) in enumerate(sizes):
        rule = cfg.get("rule", "window")
        n = 1 if rule == "self" else len(causal_offsets(w, int(cfg.get("radius", 0))))
        if grids == "main":
            if hyper is None:
                raise ValueError('grids "main" needs the hyperlatent flags')
            on = not hyper[i]
        else:
            on = grids == "all" or i in grids
        if not on:
            n = 0
        elif rule in SEARCHED and n:
            n = int(cfg["k"])
        out.append(n)
    return out


def _rounded(obj, nd: int = 5):
    if isinstance(obj, float):
        return round(obj, nd)
    if isinstance(obj, list):
        return [_rounded(v, nd) for v in obj]
    if isinstance(obj, dict):
        return {k: _rounded(v, nd) for k, v in obj.items()}
    return obj


def dump(path) -> bool:
    """Write the DD parameters of the last encoder run (if learnable) to a JSON file."""
    if _ACTIVE is None:
        return False
    out = {"config": CONFIG, "sizes": _SIZES, **_rounded(_ACTIVE.summary(), 6)}
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    return True
