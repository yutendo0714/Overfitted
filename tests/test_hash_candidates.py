"""hash_candidates: the k most recent earlier positions with exactly the same causal template."""

import math
from types import SimpleNamespace

import pytest
import torch

from overfitted.dd.headroom import HASH_TEMPLATES, GridInputs, gather_candidates
from overfitted.dd.mixture import laplace_bin


def _grid(h=9, w=11, seed=0) -> GridInputs:
    g = torch.Generator().manual_seed(seed)
    t = torch.randint(-1, 2, (h, w), generator=g).float()  # few values: many exact matches
    mu = t + 0.3 * torch.randn(h, w, generator=g)
    b = 0.3 + torch.rand(h, w, generator=g)
    grid = SimpleNamespace(index=0, downsampling=0, name="y0", is_hyper=False)
    return GridInputs(grid=grid, t=t, mu=mu, b=b, p_arm=laplace_bin(t, mu, b), coarse=None)


def _template(t: torch.Tensor, y: int, x: int, offs) -> tuple:
    h, w = t.shape
    return tuple(
        float(t[y + dy, x + dx]) if 0 <= y + dy < h and 0 <= x + dx < w else 0.0 for dy, dx in offs
    )


@pytest.mark.parametrize("template", ["2", "4", "6"])
def test_hash_candidates_match_brute_force(template):
    gi = _grid()
    h, w = gi.shape
    k = 3
    c = gather_candidates(gi, {"name": "h", "kind": "hash", "k": k, "template": template})
    offs = HASH_TEMPLATES[template]
    q = c.off_idx.view(k, -1)
    for p in range(h * w):
        y, x = divmod(p, w)
        key = _template(gi.t, y, x, offs)
        earlier = [r for r in range(p - 1, -1, -1) if _template(gi.t, *divmod(r, w), offs) == key]
        want = earlier[:k] + [-1] * (k - len(earlier[:k]))
        assert q[:, p].tolist() == want, p
        for j, r in enumerate(want):
            if r < 0:
                assert not c.valid.view(k, -1)[j, p] and math.isinf(c.dist.view(k, -1)[j, p])
                continue
            ry, rx = divmod(r, w)
            assert c.vals["y"].view(k, -1)[j, p] == gi.t[ry, rx]
            assert c.vals["mu"].view(k, -1)[j, p] == gi.mu[ry, rx]
            d = math.log2(1 + math.hypot(y - ry, x - rx))
            assert c.dist.view(k, -1)[j, p] == pytest.approx(d, rel=1e-5)
