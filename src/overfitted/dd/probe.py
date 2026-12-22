"""Learned upper-bound probe: how much of the fixed latents is still predictable? (E0005)

A residual corrector is fitted to the latents of ONE image and evaluated on the same symbols:

    (mu', log b') = (mu_ARM, log b_ARM) + MLP(features),   last layer initialised to zero,

so training starts exactly at Cool-chic's rate. Feature groups (all computable by the decoder):

    base     grid one-hot, mu_ARM, log2 b_ARM
    ctx      causal neighbours of the same grid within a radius (zero outside)
    coarse   co-located values of every coarser grid (what the IFCE sees)
    lookahd  3x3 neighbourhoods of the two next-coarser grids around the co-located position
             (already decoded, but positions "ahead" of the symbol are not used by the ARM)
    dd       top-K candidates found by a coarse+template key search: y_q, y_q - mu_q, distance

The corrector's own parameters are NOT charged: this bounds what any context model using these
inputs (a Dynamic Dictionary included) could gain on fixed latents. Laplace or a mixture of M
Laplace components (weights / offsets / scales predicted) can be used as output family.
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from ..coolchic.state import CoolchicState
from .causal import Gatherer, causal_offsets, search_topk
from .headroom import GridInputs, _key, prepare
from .mixture import P_MIN, laplace_bin

GROUPS = ("base", "ctx", "coarse", "lookahd", "dd")
MAX_COARSE = 9


@dataclass
class ProbeData:
    x: Tensor  # [N, F] features
    t: Tensor  # [N] symbols
    mu: Tensor  # [N] ARM mean
    log_b: Tensor  # [N] ARM log scale (natural log)
    grid: Tensor  # [N] grid index
    block: Tensor  # [N] parity of the 16x16 block containing the symbol (0/1), for held-out tests
    names: list[str]  # grid names by index
    n_symbols: dict  # grid name -> count


def _neighbourhood(g: GridInputs, coarse_grid, radius: int = 1) -> Tensor:
    """[(2r+1)^2, H, W] values of a coarser grid around the co-located position (zero outside)."""
    h, w = g.shape
    k = coarse_grid.downsampling - g.grid.downsampling
    y = coarse_grid.y.to(g.t.device).float()
    hc, wc = y.shape
    ys = (torch.arange(h, device=g.t.device) >> k).view(h, 1)
    xs = (torch.arange(w, device=g.t.device) >> k).view(1, w)
    out = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            yy, xx = ys + dy, xs + dx
            inside = (yy >= 0) & (yy < hc) & (xx >= 0) & (xx < wc)
            v = y[yy.clamp(0, hc - 1), xx.clamp(0, wc - 1)]
            out.append(torch.where(inside, v, torch.zeros_like(v)))
    return torch.stack(out)


@torch.no_grad()
def build_features(
    state: CoolchicState,
    device,
    groups: tuple[str, ...] = GROUPS,
    ctx_radius: int = 4,
    dd_k: int = 8,
    dd_radius: int = 32,
) -> ProbeData:
    gis = prepare(state, device)
    n_grids = len(gis)
    names = [g.grid.name for g in gis]
    xs, ts, mus, lbs, gids, blks = [], [], [], [], [], []
    for gi in gis:
        h, w = gi.shape
        feats = []
        onehot = torch.zeros(n_grids, h, w, device=device)
        onehot[gi.grid.index] = 1
        if "base" in groups:
            feats += [onehot, gi.mu[None], torch.log2(gi.b)[None]]
        if "ctx" in groups:
            offs = causal_offsets(max(w, 10), ctx_radius)  # same offsets for every grid
            g = Gatherer((h, w), offs, device)
            vals, valid = g.gather({"y": gi.t}, g.all_offsets())
            feats.append(torch.where(valid, vals["y"], torch.zeros_like(vals["y"])))
        if "coarse" in groups:
            c = torch.zeros(MAX_COARSE, h, w, device=device)
            if gi.coarse is not None:
                c[: gi.coarse.shape[0]] = gi.coarse[:MAX_COARSE]
            feats.append(c)
        if "lookahd" in groups:
            coarser = sorted(
                [c.grid for c in gis if c.grid.index > gi.grid.index], key=lambda c: c.index
            )[:2]
            la = torch.zeros(18, h, w, device=device)
            for j, cg in enumerate(coarser):
                la[9 * j : 9 * (j + 1)] = _neighbourhood(gi, cg)
            feats.append(la)
        if "dd" in groups:
            dd = torch.zeros(3 * dd_k, h, w, device=device)
            key = _key(gi, "coarse+tmpl") if gi.coarse is not None else _key(gi, "tmpl")
            offs = causal_offsets(w, dd_radius)
            if offs:
                g = Gatherer((h, w), offs, device)
                idx, dist = search_topk(g, key, dd_k)
                vals, valid = g.gather({"y": gi.t, "mu": gi.mu}, idx)
                zero = torch.zeros_like(vals["y"])
                dd[:dd_k] = torch.where(valid, vals["y"], zero)
                dd[dd_k : 2 * dd_k] = torch.where(valid, vals["y"] - vals["mu"], zero)
                dd[2 * dd_k :] = torch.where(valid, torch.log1p(dist.clamp_max(1e3)), zero - 1)
            feats.append(dd)
        x = torch.cat(feats).reshape(-1, h * w).T
        xs.append(x)
        ts.append(gi.t.reshape(-1))
        mus.append(gi.mu.reshape(-1))
        lbs.append(torch.log(gi.b).reshape(-1))
        gids.append(torch.full((h * w,), gi.grid.index, device=device))
        yy = torch.arange(h, device=device).view(h, 1) // 16
        xx = torch.arange(w, device=device).view(1, w) // 16
        blks.append(((yy + xx) % 2).reshape(-1))
    return ProbeData(
        x=torch.cat(xs),
        t=torch.cat(ts),
        mu=torch.cat(mus),
        log_b=torch.cat(lbs),
        grid=torch.cat(gids),
        block=torch.cat(blks),
        names=names,
        n_symbols={n: int(g.t.numel()) for n, g in zip(names, gis, strict=True)},
    )


class Corrector(nn.Module):
    """MLP giving corrections to the ARM's Laplace, or an M-component Laplace mixture."""

    def __init__(self, n_in: int, hidden: int = 64, layers: int = 2, n_mix: int = 1):
        super().__init__()
        self.n_mix = n_mix
        dims = [n_in] + [hidden] * layers
        body = []
        for a, b in zip(dims[:-1], dims[1:], strict=True):
            body += [nn.Linear(a, b), nn.GELU()]
        self.body = nn.Sequential(*body)
        n_out = 2 if n_mix == 1 else 3 * n_mix  # (dmu, dlogb) or (logit, dmu, dlogb) x M
        self.head = nn.Linear(dims[-1], n_out)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        if n_mix > 1:  # spread the components a little so they can specialise
            with torch.no_grad():
                self.head.bias[n_mix : 2 * n_mix] = torch.linspace(-0.5, 0.5, n_mix)

    def prob(self, x: Tensor, t: Tensor, mu: Tensor, log_b: Tensor) -> Tensor:
        o = self.head(self.body(x))
        if self.n_mix == 1:
            m = mu + o[:, 0]
            b = torch.exp((log_b + o[:, 1]).clamp(-7, 7))
            return laplace_bin(t, m, b)
        m_ = self.n_mix
        w = torch.softmax(o[:, :m_], dim=1)
        m = mu[:, None] + o[:, m_ : 2 * m_]
        b = torch.exp((log_b[:, None] + o[:, 2 * m_ :]).clamp(-7, 7))
        return (w * laplace_bin(t[:, None], m, b)).sum(1)


def fit(
    data: ProbeData,
    hidden: int = 64,
    layers: int = 2,
    n_mix: int = 1,
    steps: int = 3000,
    lr: float = 3e-3,
    batch: int | None = None,
    seed: int = 0,
    holdout: bool = False,
    eval_every: int = 0,
    weight_decay: float = 0.0,
) -> dict:
    """Fit a corrector and return bits per grid before / after.

    holdout=False: fit and evaluate on all symbols (upper bound, may include memorisation).
    holdout=True: fit on the 16x16 blocks of parity 0, evaluate on parity 1 (bits are reported
    for the evaluation half only, "old" on the same half). Note the ARM itself was fitted on all
    symbols, so this is conservative for the corrector.
    eval_every > 0 (with holdout): also report the best held-out total over training
    ("best_new/all", "best_step"): early stopping chosen on the evaluation half (optimistic).
    """
    torch.manual_seed(seed)
    dev = data.x.device
    xm, xs = data.x.mean(0), data.x.std(0).clamp_min(1e-3)
    x = (data.x - xm) / xs
    model = Corrector(x.shape[1], hidden, layers, n_mix).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    train_idx = (data.block == 0).nonzero().squeeze(1) if holdout else None
    ev_idx = (data.block == 1).nonzero().squeeze(1) if holdout else None
    n = x.shape[0]
    best = (float("inf"), -1)
    for step in range(steps):
        if eval_every and ev_idx is not None and step % eval_every == 0:
            with torch.no_grad():
                pe = model.prob(x[ev_idx], data.t[ev_idx], data.mu[ev_idx], data.log_b[ev_idx])
                be = float(-torch.log2(pe.clamp_min(P_MIN)).sum())
            best = min(best, (be, step))
        if train_idx is not None:
            idx = (
                train_idx
                if not batch
                else train_idx[torch.randint(0, train_idx.numel(), (batch,), device=dev)]
            )
        else:
            idx = torch.randint(0, n, (batch,), device=dev) if batch else slice(None)
        p = model.prob(x[idx], data.t[idx], data.mu[idx], data.log_b[idx])
        loss = -torch.log2(p.clamp_min(P_MIN)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        p_new = torch.cat(
            [
                model.prob(
                    x[s : s + 2**18],
                    data.t[s : s + 2**18],
                    data.mu[s : s + 2**18],
                    data.log_b[s : s + 2**18],
                )
                for s in range(0, n, 2**18)
            ]
        )
        p_old = laplace_bin(data.t, data.mu, torch.exp(data.log_b))
        b_new = -torch.log2(p_new.clamp_min(P_MIN))
        b_old = -torch.log2(p_old.clamp_min(P_MIN))
        out = {"n_params": sum(p.numel() for p in model.parameters())}
        ev = (data.block == 1) if holdout else torch.ones_like(data.block, dtype=torch.bool)
        for gi, name in enumerate(data.names):
            m = (data.grid == gi) & ev
            out[f"old/{name}"] = float(b_old[m].sum())
            out[f"new/{name}"] = float(b_new[m].sum())
        out["old/all"] = float(b_old[ev].sum())
        out["new/all"] = float(b_new[ev].sum())
        if best[1] >= 0:
            out["best_new/all"], out["best_step"] = best
    return out
