"""A learned decoder-side gate for the ARM + dictionary mixture on fixed latents (E0019).

    P(t) = (1 - a(x)) L(t; mu, b) + a(x) sum_k w_k L(t; c_k, g(x) b)
    a(x) = sigmoid(f_0(x)),  g(x) = g0 * exp(f_1(x))

x: decoder-side features of a symbol (the ARM's mu and b, its candidate set; see `features`),
f: a constant ("single": one alpha and one width for the whole image, E0017's shared setting),
an affine map ("linear") or a small MLP ("mlp"). Fitted per image on every symbol of the main
grids, as Overfitted Image Compression fits everything else; its parameters are paid for.

E0014 binned the symbols by three discrete candidate statistics (agree x exact x same) and found
that an alpha per bin hardly beats one alpha. Here the gate sees continuous features and can learn
interactions. Without a dictionary ("self": the only component is L(t; mu, g(x) b), centred on
the ARM's mu) the same gate gives a reference-free learned scale mixture (E0015's self control);
with random candidates it gives the memory-free control of the references.
"""

import copy
import dataclasses
import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .causal import causal_offsets
from .headroom import GridInputs, _template, centers, gather_candidates
from .mixture import P_MIN, laplace_bin, normalize

FEATURES_DICT = (
    "log2_b",
    "frac_mu",
    "mean_off",
    "spread",
    "agree",
    "same",
    "top_off",
    "log_dist",
    "has",
    "level",
)
FEATURES_SELF = ("log2_b", "frac_mu", "level")
# causal feedback (E0026): how the dictionary and the ARM did on the decoded symbols nearby
# (rows y-R..y-1 at columns x-R..x+R, and row y at x-R..x-1), appended after the features above
FEEDBACK = ("hit_local", "arm_hit_local", "rescue_local", "fa_local", "armwrong_n")
FEEDBACK_SELF = ("arm_hit_local", "armwrong_n")


def causal_box_sum(v: Tensor, r: int) -> Tensor:
    """[H, W] sums of v over the causal window of every position: the r rows above at columns
    x-r..x+r, and the current row at x-r..x-1 (cut at the borders). O(1) per position."""
    h, w = v.shape
    rows = torch.cat([v.new_zeros(1, w), v.cumsum(0)])  # rows[y] = sum of rows < y
    # rows y-r..y-1: rows[y] - rows[y - r] (rows[0] = 0 for y < r)
    above = rows[:h] - torch.cat([v.new_zeros(min(r, h), w), rows[: max(h - r, 0)]])[:h]
    cols = torch.nn.functional.pad(above.cumsum(1), (1, 0))  # [H, W+1]
    lo = (torch.arange(w, device=v.device) - r).clamp(0, w)
    hi = (torch.arange(w, device=v.device) + r + 1).clamp(0, w)
    box_above = cols[:, hi] - cols[:, lo]
    row = torch.nn.functional.pad(v.cumsum(1), (1, 0))  # row[y, x] = sum of v[y, :x]
    left = row[:, torch.arange(w, device=v.device)] - row[:, lo]
    return box_above + left


def feedback_features(
    t: Tensor,
    mu: Tensor,
    ctr: Tensor | None,
    w: Tensor | None,
    r: int,
    names,
    keep: Tensor | None = None,
) -> Tensor:
    """[F, H, W] causal feedback features (FEEDBACK / FEEDBACK_SELF restricted to `names`):
    local rates of hits of the top candidate and of the ARM's mode on the decoded symbols around
    (computed from decoded values only, so the decoder can compute them too). keep [H, W]: the
    positions a sparse DD searches (E0037); the dictionary's rates count only those."""
    arm_ok = (torch.round(mu) == t).to(t.dtype)
    ones = torch.ones_like(t)
    n_all = causal_box_sum(ones, r)
    out = {"arm_hit_local": causal_box_sum(arm_ok, r) / n_all.clamp_min(1)}
    n_wrong = causal_box_sum(1 - arm_ok, r)
    out["armwrong_n"] = torch.log1p(n_wrong) / 4
    if ctr is not None:
        has = (w.sum(0) > 0).to(t.dtype)
        if keep is not None:
            has = has * keep.to(t.dtype)
        top = w.argmax(0, keepdim=True)
        hit = (torch.round(torch.gather(ctr, 0, top)[0]) == t).to(t.dtype) * has
        out["hit_local"] = causal_box_sum(hit, r) / causal_box_sum(has, r).clamp_min(1)
        out["rescue_local"] = causal_box_sum(hit * (1 - arm_ok), r) / causal_box_sum(
            has * (1 - arm_ok), r
        ).clamp_min(1)
        out["fa_local"] = causal_box_sum((1 - hit) * has * arm_ok, r) / causal_box_sum(
            has * arm_ok, r
        ).clamp_min(1)
    order = FEEDBACK if ctr is not None else FEEDBACK_SELF
    unknown = set(names) - set(order)
    if unknown:
        raise ValueError(f"unknown feedback features {sorted(unknown)}")
    return torch.stack([out[k] for k in order if k in names])


def sparse_keep(gi: GridInputs, gate: dict) -> Tensor:
    """[H, W] the positions a sparse DD keeps (E0034; coolchic.dd_patch gate_log2b / skip_flat):
    gate {log2b: tau, skip_flat: bool}: log2(b) > tau, and the template not all zero."""
    keep = torch.ones_like(gi.t, dtype=torch.bool)
    if gate.get("log2b") is not None:
        keep &= torch.log2(gi.b) > float(gate["log2b"])
    if gate.get("skip_flat"):
        keep &= (_template(gi) != 0).any(0)
    return keep


@dataclass
class Symbols:
    """Flat tensors over the symbols of several grids. centres / w: [K, N] (K = 1 for self)."""

    t: Tensor
    mu: Tensor
    b: Tensor
    p_arm: Tensor
    centres: Tensor
    w: Tensor
    has: Tensor
    x: Tensor  # [N, F] features
    img: Tensor | None = None  # [N] index of the symbol's image in a pool (image codes, E0029)
    # per candidate [K, N] (E0032): log2 of its own ARM width relative to the symbol's (clipped
    # to +-4, / 4) and log1p of its spatial distance / 4 (zero where there is no candidate)
    cb: Tensor | None = None
    csd: Tensor | None = None

    @property
    def n(self) -> int:
        return self.t.numel()


def gate_features(
    mu: Tensor,
    b: Tensor,
    ctr: Tensor | None,
    w: Tensor | None,
    dist: Tensor | None,
    level: float,
    names=None,
) -> Tensor:
    """[F, ...] decoder-side features of the symbols with ARM (mu, b) [...] and candidate centres,
    normalised weights and distances [K, ...] (None: no dictionary, FEATURES_SELF), in the order
    of FEATURES_DICT / FEATURES_SELF restricted to `names`. Shared by the fixed-latent analysis
    (E0019) and the fine-tuned DD (coolchic.dd_patch, cfg "gate_features")."""
    log2_b = torch.log2(b).clamp(-8, 8) / 4
    frac = 2 * (mu - torch.round(mu)).abs()
    lev = torch.full_like(mu, level)
    if ctr is None:
        out = dict(zip(FEATURES_SELF, (log2_b, frac, lev), strict=True))
    else:
        off = (ctr - mu[None]) / b[None]  # [K, ...] candidate centres relative to the ARM
        mean = (w * off).sum(0)
        spread = torch.sqrt((w * (off - mean[None]) ** 2).sum(0) + 1e-8)
        top = w.argmax(0, keepdim=True)
        r1 = torch.round(torch.gather(ctr, 0, top)[0])
        agree = (w * (torch.round(ctr) == r1[None])).sum(0)
        same = (r1 == torch.round(mu)).float()
        top_off = (r1 - torch.round(mu)).abs().clamp_max(3) / 3
        d1 = torch.gather(dist, 0, top)[0]
        d1 = torch.where(torch.isfinite(d1), d1, torch.zeros_like(d1))  # search: inf = none
        has = (w.sum(0) > 0).to(mu.dtype)
        cand = {  # zero where the symbol has no candidate
            "mean_off": mean.clamp(-4, 4) / 2,
            "spread": spread.clamp_max(8) / 2,
            "agree": agree,
            "same": same,
            "top_off": top_off,
            "log_dist": torch.log1p(d1.clamp_min(0)) / 4,
        }
        out = {"log2_b": log2_b, "frac_mu": frac, **{k: v * has for k, v in cand.items()}}
        out |= {"has": has, "level": lev}
    order = FEATURES_SELF if ctr is None else FEATURES_DICT
    names = order if names is None else names
    unknown = set(names) - set(order)
    if unknown:
        raise ValueError(f"unknown gate features {sorted(unknown)}")
    return torch.stack([out[k] for k in order if k in names])


def features(
    gi: GridInputs,
    ctr: Tensor | None,
    w: Tensor | None,
    dist: Tensor | None,
    level_by: str = "index",
) -> Tensor:
    """[H*W, F] features of one grid (FEATURES_DICT with candidates, else FEATURES_SELF).
    level_by: "index" (Cool-chic's grid index / 10, hyperlatents interleaved: E0019-E0021, the
    fine-tuned DD) or "ds" (the grid's log2 downsampling / 10: the same meaning in every image
    size, for heads shared across images, E0022)."""
    if level_by not in ("index", "ds"):
        raise ValueError(f"unknown level_by {level_by!r}")
    level = (gi.grid.index if level_by == "index" else gi.grid.downsampling) / 10
    f = gate_features(gi.mu, gi.b, ctr, w, dist, level)
    return f.flatten(1).T


def collect(
    grids: list[GridInputs],
    rule: dict | None,
    value: str = "cres",
    T: float = 4.0,
    seed: int = 0,
    level_by: str = "index",
    feedback: list[str] | None = None,
    feedback_radius: int = 8,
    cand_extra: bool = False,
    feedback_gate: dict | None = None,
) -> Symbols:
    """Symbols of `grids` with their candidates under `rule` (None: self, no dictionary).
    feedback: names of causal feedback features (FEEDBACK) appended to x (E0026);
    cand_extra: also the candidates' own ARM widths and spatial distances (Symbols.cb / csd);
    feedback_gate: the dictionary's feedback only from the positions a sparse DD with this gate
    searches (sparse_keep, E0037)."""
    if cand_extra and (rule is None or rule["kind"] == "hash"):
        raise ValueError("cand_extra: for the search / random / window rules")
    parts, extras = [], []
    for gi in grids:
        if rule is None:
            ctr, w, dist = gi.mu[None], torch.ones_like(gi.mu)[None], None
            has = torch.ones_like(gi.mu, dtype=torch.bool)
            x = features(gi, None, None, None, level_by)
        else:
            c = gather_candidates(gi, rule, seed)
            if c is None:  # no causal offset at all (tiny grid): ARM only
                ctr = gi.mu[None]
                w = torch.zeros_like(gi.mu)[None]
                dist = torch.zeros_like(gi.mu)[None]
                cb = csd = torch.zeros_like(gi.mu)[None]
            else:
                ctr = centers(gi, c, value)
                w, _ = normalize(torch.exp(-c.dist / T), c.valid)
                dist = c.dist
                if cand_extra:
                    on = c.valid.to(gi.mu.dtype)
                    rel = torch.log2(c.vals["b"].clamp_min(1e-6) / gi.b[None])
                    cb = rel.clamp(-4, 4) / 4 * on
                    offs = causal_offsets(gi.shape[1], int(rule["radius"]))
                    d_sp = torch.tensor(
                        [math.hypot(dy, dx) for dy, dx in offs], device=gi.mu.device
                    )
                    csd = torch.log1p(d_sp[c.off_idx.clamp_min(0)]) / 4 * on
            has = w.sum(0) > 0
            x = features(gi, ctr, w, dist, level_by)
            del c
            if cand_extra:
                extras.append((cb.flatten(1), csd.flatten(1)))
        if feedback:
            dict_part = None if rule is None else (ctr, w)
            keep = sparse_keep(gi, feedback_gate) if feedback_gate and dict_part else None
            fb = feedback_features(
                gi.t, gi.mu, *(dict_part or (None, None)), feedback_radius, feedback, keep=keep
            )
            x = torch.cat([x, fb.flatten(1).T], 1)
        parts.append((gi.t, gi.mu, gi.b, gi.p_arm, ctr.flatten(1), w.flatten(1), has.flatten(), x))
    k = max(p[4].shape[0] for p in parts)

    def pad(a: Tensor) -> Tensor:  # [k_i, n] -> [k, n] with zero weights
        return torch.cat([a, a.new_zeros(k - a.shape[0], a.shape[1])]) if a.shape[0] < k else a

    return Symbols(
        t=torch.cat([p[0].flatten() for p in parts]),
        mu=torch.cat([p[1].flatten() for p in parts]),
        b=torch.cat([p[2].flatten() for p in parts]),
        p_arm=torch.cat([p[3].flatten() for p in parts]),
        centres=torch.cat([pad(p[4]) for p in parts], 1),
        w=torch.cat([pad(p[5]) for p in parts], 1),
        has=torch.cat([p[6] for p in parts]),
        x=torch.cat([p[7] for p in parts]),
        cb=torch.cat([pad(e[0]) for e in extras], 1) if cand_extra else None,
        csd=torch.cat([pad(e[1]) for e in extras], 1) if cand_extra else None,
    )


class Gate(nn.Module):
    """f(x) -> (alpha, width multiplier). kind: single | linear | mlp (hidden units).

    refine=True (E0021, "mixr"): two more outputs (d, s) also refine the ARM component,
    (1 - alpha) L(mu + b d, b e^s) + alpha sum_k w_k L(c_k, g b), the dictionary counterpart of
    the two-component parametric head (same inputs, one output fewer)."""

    def __init__(
        self,
        n_in: int,
        kind: str,
        hidden: int = 8,
        alpha0: float = 0.05,
        g0: float = 0.5,
        refine: bool = False,
        z_dim: int = 0,
        n_codes: int = 1,
        z_reg: float = 0.0,
    ):
        super().__init__()
        self.kind, self.g0, self.refine = kind, g0, refine
        bias = torch.tensor([math.log(alpha0 / (1 - alpha0)), 0.0] + [0.0, 0.0] * refine)
        # image codes (E0029, an auto-decoder): z_dim numbers per image appended to the inputs,
        # one row per training image (Symbols.img); a new image gets its own row, fitted and sent
        self.z_dim, self.z_reg = int(z_dim), float(z_reg)
        if self.z_dim and kind == "single":
            raise ValueError("image codes need inputs: a linear or mlp gate")
        if self.z_dim:
            self.codes = nn.Parameter(torch.zeros(int(n_codes), self.z_dim))
        n_x = n_in + self.z_dim
        if kind == "single":
            self.net = None
            self.bias = nn.Parameter(bias)
        elif kind in ("linear", "mlp"):
            last = nn.Linear(n_x if kind == "linear" else hidden, len(bias))
            nn.init.zeros_(last.weight)
            with torch.no_grad():
                last.bias.copy_(bias)
            self.net = (
                last if kind == "linear" else nn.Sequential(nn.Linear(n_x, hidden), nn.SiLU(), last)
            )
        else:
            raise ValueError(f"unknown gate {kind!r}")

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        out = self._raw(x)
        return torch.sigmoid(out[:, 0]), self.g0 * torch.exp(out[:, 1].clamp(-4, 4))

    def _raw(self, x: Tensor) -> Tensor:
        return self.bias.expand(x.shape[0], -1) if self.net is None else self.net(x)

    def inputs(self, s: "Symbols", sl: slice = slice(None)) -> Tensor:
        """The head's inputs: the symbols' x [and their image's code]."""
        x = s.x[sl]
        if not self.z_dim:
            return x
        if s.img is None:  # one image: the first code
            z = self.codes[:1].expand(x.shape[0], -1)
        else:
            z = self.codes[s.img[sl]]
        return torch.cat([x, z], 1)

    def penalty(self) -> Tensor | float:
        """Added to the mean bits per symbol in fit(): keeps the codes near 0, where a new image
        starts."""
        return self.z_reg * self.codes.pow(2).sum(1).mean() if self.z_dim else 0.0

    def bits(self, s: "Symbols", sl: slice = slice(None)) -> Tensor:
        out = self._raw(self.inputs(s, sl))
        a = torch.sigmoid(out[:, 0])
        g = self.g0 * torch.exp(out[:, 1].clamp(-4, 4))
        p_arm = None
        if self.refine:
            b = s.b[sl]
            mu = s.mu[sl] + b * out[:, 2].clamp(-8, 8)
            p_arm = laplace_bin(s.t[sl], mu, b * torch.exp(out[:, 3].clamp(-4, 4)))
        return mixture_bits(s, a, g, sl, p_arm=p_arm)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def mixture_bits(
    s: Symbols,
    alpha: Tensor,
    gamma: Tensor,
    sl: slice = slice(None),
    p_arm: Tensor | None = None,
) -> Tensor:
    """Bits of the symbols `sl` under the gated mixture (Cool-chic's estimate formula).
    p_arm: the (refined) ARM component's probabilities of these symbols, default the ARM's."""
    t, b = s.t[sl], s.b[sl]
    p_dict = (s.w[:, sl] * laplace_bin(t[None], s.centres[:, sl], (gamma * b)[None])).sum(0)
    a = torch.where(s.has[sl], alpha, torch.zeros_like(alpha))
    p = (1 - a) * (s.p_arm[sl] if p_arm is None else p_arm) + a * p_dict
    return -torch.log2(p.clamp_min(P_MIN))


class ParamHead(nn.Module):
    """Parametric control of Gate B (E0021): the same inputs, but no copy of candidate values.

    n_comp 1: L(t; mu + b d, b e^s), a refinement of the ARM's Laplace;
    n_comp 2: (1 - pi) L(t; mu + b d1, b e^s1) + pi L(t; mu + b d2, b e^s2) with free centres
    (the MLP must regress where a second mode is; the dictionary puts it on a decoded value).
    Starts at the ARM (d = s = 0; second component pi0, twice as wide).
    """

    def __init__(self, n_in: int, kind: str, hidden: int = 8, n_comp: int = 1, pi0: float = 0.05):
        super().__init__()
        if n_comp not in (1, 2):
            raise ValueError("n_comp must be 1 or 2")
        self.n_comp = n_comp
        n_out = 2 if n_comp == 1 else 5
        last = nn.Linear(n_in if kind == "linear" else hidden, n_out)
        nn.init.zeros_(last.weight)
        with torch.no_grad():
            last.bias.zero_()
            if n_comp == 2:
                last.bias[3] = math.log(2.0)
                last.bias[4] = math.log(pi0 / (1 - pi0))
        if kind == "linear":
            self.net = last
        elif kind == "mlp":
            self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.SiLU(), last)
        else:
            raise ValueError(f"unknown head {kind!r}")

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)

    def bits(self, s: Symbols, sl: slice = slice(None)) -> Tensor:
        out = self(s.x[sl])
        t, mu, b = s.t[sl], s.mu[sl], s.b[sl]

        def comp(d, ls):
            return laplace_bin(t, mu + b * d.clamp(-8, 8), b * torch.exp(ls.clamp(-4, 4)))

        p = comp(out[:, 0], out[:, 1])
        if self.n_comp == 2:
            pi = torch.sigmoid(out[:, 4])
            p = (1 - pi) * p + pi * comp(out[:, 2], out[:, 3])
        return -torch.log2(p.clamp_min(P_MIN))

    def n_params(self) -> int:
        return sum(q.numel() for q in self.parameters())


CAND_EXTRA = ("b", "sd")


def candidate_inputs(s: Symbols, extra=()) -> Tensor:
    """[N, 2K (+ K per extra)]: the candidate centres relative to the ARM, (c_k - mu) / b
    (clipped to +-8, / 4), and their weights w_k: what the dictionary reads, for a model that is
    not a mixture. extra (E0032): "b" each candidate's own ARM width, "sd" its spatial distance."""
    off = ((s.centres - s.mu[None]) / s.b[None]).clamp(-8, 8) / 4 * (s.w > 0)
    parts = [off, s.w]
    for e in extra:
        if e not in CAND_EXTRA:
            raise ValueError(f"unknown candidate input {e!r}")
        v = s.cb if e == "b" else s.csd
        if v is None:
            raise ValueError(f"the symbols were collected without the candidates' {e!r}")
        parts.append(v)
    return torch.cat(parts).T


def with_inputs(s: Symbols, x: Tensor) -> Symbols:
    return dataclasses.replace(s, x=x)


def head_symbols(s: Symbols, spec: dict, all_names) -> tuple[Symbols, list[str]]:
    """The symbols with the inputs of the head `spec`: the features named in spec["features"]
    (default all of `all_names`, the columns of s.x), plus the candidates (spec["cands"])."""
    names = [n for n in all_names if n in spec.get("features", all_names)]
    x = s.x[:, [list(all_names).index(n) for n in names]]
    if spec.get("cands"):
        x = torch.cat([x, candidate_inputs(s, spec.get("cand_extra", ()))], 1)
    elif spec.get("cand_extra"):
        raise ValueError("cand_extra goes with cands")
    return with_inputs(s, x), names


def make_head(
    spec: dict, n_in: int, alpha0: float = 0.05, g0: float = 0.25, n_codes: int = 1
) -> nn.Module:
    """A Gate (spec["head"] mix / mixr) or a ParamHead (param1 / param2) of kind spec["kind"].
    spec["z_dim"] (Gate only): image codes of that size, n_codes of them (E0029)."""
    head = spec.get("head", "mix")
    hidden = int(spec.get("hidden", 8))
    if head in ("mix", "mixr"):
        return Gate(
            n_in,
            spec["kind"],
            hidden=hidden,
            alpha0=alpha0,
            g0=g0,
            refine=head == "mixr",
            z_dim=int(spec.get("z_dim", 0)),
            n_codes=n_codes,
            z_reg=float(spec.get("z_reg", 0.0)),
        )
    if spec.get("z_dim"):
        raise ValueError("image codes: only for the mixture heads (mix, mixr)")
    if head in ("param1", "param2"):
        return ParamHead(n_in, spec["kind"], hidden=hidden, n_comp=int(head[-1]))
    raise ValueError(f"unknown head {head!r}")


def for_new_image(model: nn.Module) -> nn.Module:
    """A copy of a shared head for one new image: its image codes replaced by one zero code."""
    model = copy.deepcopy(model)
    if getattr(model, "z_dim", 0):
        model.codes = nn.Parameter(model.codes.new_zeros(1, model.z_dim))
    return model


def output_bias(model: nn.Module) -> nn.Parameter:
    """The bias of the head's last layer (a Gate "single" is only that): what a shared head
    adapts to one image at a cost of a few parameters (E0022)."""
    net = getattr(model, "net", None)
    if net is None:
        return model.bias
    return (net if isinstance(net, nn.Linear) else net[-1]).bias


ADAPT = ("bias", "biases", "last", "all", "code")


def adapt_params(model: nn.Module, which: str) -> list[nn.Parameter]:
    """The parameters of a shared head that one image adapts and pays for (E0027).
    bias: the last layer's bias (E0022); biases: every bias (BitFit); last: the last layer;
    all: every parameter; code: the image code (E0029); "a+b": both groups.
    A Gate "single" has only its bias."""
    if "+" in which:
        out: list[nn.Parameter] = []
        for part in which.split("+"):
            out += [p for p in adapt_params(model, part) if all(p is not q for q in out)]
        return out
    if which == "code":
        if not getattr(model, "z_dim", 0):
            raise ValueError("the head has no image code")
        return [model.codes]
    net = getattr(model, "net", None)
    if which == "all" or net is None:
        if which not in ADAPT:
            raise ValueError(f"unknown adaptation {which!r}")
        return list(model.parameters())
    last = net if isinstance(net, nn.Linear) else net[-1]
    if which == "bias":
        return [last.bias]
    if which == "biases":
        return [p for n, p in model.named_parameters() if n.endswith("bias")]
    if which == "last":
        return [last.weight, last.bias]
    raise ValueError(f"unknown adaptation {which!r}")


def total_bits(s: Symbols, model: nn.Module, chunk: int = 2**20) -> float:
    with torch.no_grad():
        tot = 0.0
        for i in range(0, s.n, chunk):
            tot += float(model.bits(s, slice(i, i + chunk)).sum())
    return tot


def fit(
    s: Symbols,
    model: nn.Module,
    steps: int = 400,
    lr: float = 2e-2,
    batch: int | None = 2**20,
    params=None,
) -> list[float]:
    """Adam on the mean bits per symbol (random mini-batches of `batch` symbols, None: all).
    `model` is a Gate (mixture) or a ParamHead; both have bits(symbols, slice).
    params: the parameters to fit (default all of the model's)."""
    opt = torch.optim.Adam(model.parameters() if params is None else params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    gen = torch.Generator(device=s.t.device).manual_seed(0)
    hist = []
    for _ in range(steps):
        sub = s if batch is None or batch >= s.n else _subset(s, batch, gen)
        loss = model.bits(sub).mean()
        if hasattr(model, "penalty"):
            loss = loss + model.penalty()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        hist.append(float(loss.detach()))
    return hist


def _subset(s: Symbols, n: int, gen: torch.Generator) -> Symbols:
    idx = torch.randint(0, s.n, (n,), device=s.t.device, generator=gen)
    return select(s, idx)


def select(s: Symbols, idx: Tensor) -> Symbols:
    """The symbols `idx` (an index tensor on s's device)."""
    return Symbols(
        t=s.t[idx],
        mu=s.mu[idx],
        b=s.b[idx],
        p_arm=s.p_arm[idx],
        centres=s.centres[:, idx],
        w=s.w[:, idx],
        has=s.has[idx],
        x=s.x[idx],
        img=None if s.img is None else s.img[idx],
        cb=None if s.cb is None else s.cb[:, idx],
        csd=None if s.csd is None else s.csd[:, idx],
    )


def subsample_index(n_all: int, n: int, seed: int = 0) -> Tensor:
    """The indices subsample() draws: n of range(n_all) without replacement, sorted (all of them
    if n >= n_all)."""
    if n >= n_all:
        return torch.arange(n_all)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randperm(n_all, generator=gen)[:n].sort().values


def subsample(s: Symbols, n: int, seed: int = 0) -> Symbols:
    """n symbols drawn without replacement (all of them if n >= s.n), in their original order."""
    if n >= s.n:
        return s
    return select(s, subsample_index(s.n, n, seed).to(s.t.device))


def to_device(s: Symbols, device) -> Symbols:
    return Symbols(
        **{
            f.name: None if getattr(s, f.name) is None else getattr(s, f.name).to(device)
            for f in dataclasses.fields(s)
        }
    )


def with_image(s: Symbols, i: int) -> Symbols:
    """The symbols marked as those of image i of a pool (image codes, E0029)."""
    return dataclasses.replace(s, img=torch.full_like(s.t, i, dtype=torch.long))


def concat(parts: list[Symbols]) -> Symbols:
    """The symbols of several states (images) as one set: pooled training of a shared head.
    Candidate sets are padded to the largest K with zero weights."""
    k = max(p.centres.shape[0] for p in parts)

    def pad(a: Tensor) -> Tensor:
        return torch.cat([a, a.new_zeros(k - a.shape[0], a.shape[1])]) if a.shape[0] < k else a

    return Symbols(
        t=torch.cat([p.t for p in parts]),
        mu=torch.cat([p.mu for p in parts]),
        b=torch.cat([p.b for p in parts]),
        p_arm=torch.cat([p.p_arm for p in parts]),
        centres=torch.cat([pad(p.centres) for p in parts], 1),
        w=torch.cat([pad(p.w) for p in parts], 1),
        has=torch.cat([p.has for p in parts]),
        x=torch.cat([p.x for p in parts]),
        img=torch.cat([p.img for p in parts]) if all(p.img is not None for p in parts) else None,
        cb=torch.cat([pad(p.cb) for p in parts], 1)
        if all(p.cb is not None for p in parts)
        else None,
        csd=(
            torch.cat([pad(p.csd) for p in parts], 1)
            if all(p.csd is not None for p in parts)
            else None
        ),
    )
