"""Decoding-order causality and candidate gathering on one latent grid.

Cool-chic decodes a grid of width W > 9 in wavefront order, step(y, x) = x + 10 y; narrower grids
in raster order. A symbol at q = p + (dy, dx) is decoded before p iff
    wavefront: dx + 10 dy < 0        raster: dy * W + dx < 0
which does not depend on p, so a candidate rule is a set of offsets plus an in-bounds check.

Candidates are described by an offset index per position: `off_idx[k, y, x]` points into an
offsets list (or is -1 for "no candidate"). `gather` turns that into values of any per-position
map (symbols, ARM mean / scale, ...) together with a validity mask.
"""

import torch
from torch import Tensor

WAVEFRONT_PERIOD = 10


def decoded_before(dy: int, dx: int, width: int) -> bool:
    """Is p + (dy, dx) decoded before p in a grid of this width (ignoring bounds)?"""
    if width <= WAVEFRONT_PERIOD - 1:
        return dy * width + dx < 0
    return dx + WAVEFRONT_PERIOD * dy < 0


def causal_offsets(
    width: int, radius: int, *, max_dy: int = 0, metric: str = "chebyshev"
) -> list[tuple[int, int]]:
    """Offsets within `radius` that are decoded before the current position, nearest first.

    max_dy=0 keeps rows above and the current row (the wavefront also allows dy > 0 with
    dx <= -11; enable with max_dy > 0). metric "euclidean" gives a disc instead of a square.
    """
    offs = []
    for dy in range(-radius, max_dy + 1):
        for dx in range(-radius, radius + 1):
            if (dy, dx) == (0, 0) or not decoded_before(dy, dx, width):
                continue
            if metric == "euclidean" and dy * dy + dx * dx > radius * radius:
                continue
            offs.append((dy, dx))
    # deterministic order: by distance, then raster position (used for tie-breaking)
    offs.sort(key=lambda o: (o[0] ** 2 + o[1] ** 2, o[0], o[1]))
    return offs


def _pad(x: Tensor, r: int, fill: float) -> Tensor:
    return torch.nn.functional.pad(x[None, None].float(), (r, r, r, r), value=fill)[0, 0]


class Gatherer:
    """Gather per-position maps at p + offsets[k] for a grid of shape (H, W)."""

    def __init__(self, shape: tuple[int, int], offsets: list[tuple[int, int]], device):
        self.h, self.w = shape
        self.offsets = offsets
        self.r = max([max(abs(dy), abs(dx)) for dy, dx in offsets], default=0)
        self.device = device
        off = torch.tensor(offsets or [(0, 0)], device=device)
        self.dy, self.dx = off[:, 0], off[:, 1]
        hp, wp = self.h + 2 * self.r, self.w + 2 * self.r
        self.wp = wp
        ys = torch.arange(self.h, device=device).view(self.h, 1)
        xs = torch.arange(self.w, device=device).view(1, self.w)
        self.base = (ys + self.r) * wp + (xs + self.r)  # [H, W] flat index of p in padded map
        inside = torch.zeros(hp, wp, dtype=torch.bool, device=device)
        inside[self.r : self.r + self.h, self.r : self.r + self.w] = True
        self.inside = inside.flatten()

    def flat_index(self, off_idx: Tensor) -> tuple[Tensor, Tensor]:
        """[K, H, W] offset indices -> flat indices into the padded map, and validity."""
        safe = off_idx.clamp_min(0)
        q = self.base[None] + self.dy[safe] * self.wp + self.dx[safe]
        valid = (off_idx >= 0) & self.inside[q]
        return q, valid

    def gather(self, maps: dict[str, Tensor], off_idx: Tensor) -> tuple[dict[str, Tensor], Tensor]:
        q, valid = self.flat_index(off_idx)
        out = {k: _pad(v, self.r, 0.0).flatten()[q] for k, v in maps.items()}
        return out, valid

    def all_offsets(self) -> Tensor:
        """off_idx selecting every offset at every position: [M, H, W]."""
        m = len(self.offsets)
        return torch.arange(m, device=self.device).view(m, 1, 1).expand(m, self.h, self.w)


def random_offsets(
    gatherer: Gatherer, k: int, generator: torch.Generator, max_tries: int = 4
) -> Tensor:
    """K random causal candidates per position, drawn among the gatherer's offsets.

    Out-of-bounds draws are redrawn a few times; what remains invalid is dropped (index -1).
    """
    m = len(gatherer.offsets)
    shape = (k, gatherer.h, gatherer.w)
    idx = torch.randint(0, m, shape, generator=generator, device="cpu").to(gatherer.device)
    for _ in range(max_tries):
        _, valid = gatherer.flat_index(idx)
        if valid.all():
            break
        redraw = torch.randint(0, m, shape, generator=generator, device="cpu").to(gatherer.device)
        idx = torch.where(valid, idx, redraw)
    _, valid = gatherer.flat_index(idx)
    return torch.where(valid, idx, torch.full_like(idx, -1))


@torch.no_grad()
def search_topk(
    gatherer: Gatherer,
    feat: Tensor,
    k: int,
    *,
    chunk: int | None = None,
    tie_eps: float = 1e-4,
    max_elems: int = 2**24,
) -> tuple[Tensor, Tensor]:
    """For each position, the K offsets whose feature vector is closest (squared L2) to its own.

    feat: [D, H, W] features computable by the decoder at every position (e.g. upsampled coarser
    grids, causal templates). Out-of-bounds candidates are never selected. Ties are broken by
    spatial distance (offsets are sorted nearest first, and tie_eps * |offset|^2 is added).
    Returns (off_idx [K, H, W] with -1 when fewer than K candidates exist, dist [K, H, W]).
    """
    d_dim = feat.shape[0]
    fp = torch.stack([_pad(f, gatherer.r, 0.0).flatten() for f in feat])  # [D, HpWp]
    center = feat.reshape(d_dim, 1, gatherer.h, gatherer.w)
    m = len(gatherer.offsets)
    # keep [chunk, H, W] temporaries around max_elems elements (2**24: a few hundred MB peak,
    # so that the search can share the GPU with several Cool-chic encodes)
    if chunk is None:
        chunk = max(1, max_elems // (gatherer.h * gatherer.w))
    inf = torch.tensor(float("inf"), device=feat.device)
    best_d = torch.full((k, gatherer.h, gatherer.w), float("inf"), device=feat.device)
    best_i = torch.full((k, gatherer.h, gatherer.w), -1, dtype=torch.long, device=feat.device)
    for s in range(0, m, chunk):
        idx = torch.arange(s, min(s + chunk, m), device=feat.device)
        off_idx = idx.view(-1, 1, 1).expand(-1, gatherer.h, gatherer.w)
        q, valid = gatherer.flat_index(off_idx)
        d = torch.zeros(q.shape, device=feat.device)
        for j in range(d_dim):  # accumulate per feature: never materialise [D, C, H, W]
            d += (fp[j][q] - center[j]) ** 2
        d = d + tie_eps * (gatherer.dy[idx] ** 2 + gatherer.dx[idx] ** 2).view(-1, 1, 1)
        d = torch.where(valid, d, inf)
        all_d = torch.cat([best_d, d])
        all_i = torch.cat([best_i, off_idx])
        best_d, sel = torch.topk(all_d, k, dim=0, largest=False)
        best_i = torch.gather(all_i, 0, sel)
    best_i = torch.where(torch.isfinite(best_d), best_i, torch.full_like(best_i, -1))
    return best_i, best_d
