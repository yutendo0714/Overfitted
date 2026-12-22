"""learned_gate: well-formed features, a constant gate is the fixed mixture, fitting helps."""

from types import SimpleNamespace

import pytest
import torch

from overfitted.dd import learned_gate as lg
from overfitted.dd.headroom import GridInputs, centers, gather_candidates
from overfitted.dd.mixture import laplace_bin, mix_bits, normalize

RULE = {"name": "win1", "kind": "window", "radius": 1}


def _grid(h: int, w: int, index: int, seed: int) -> GridInputs:
    g = torch.Generator().manual_seed(seed)
    t = torch.randint(-2, 3, (h, w), generator=g).float()
    mu = t + 0.6 * torch.randn(h, w, generator=g)
    b = 0.3 + torch.rand(h, w, generator=g)
    grid = SimpleNamespace(index=index, name=f"y{index}", is_hyper=False)
    return GridInputs(grid=grid, t=t, mu=mu, b=b, p_arm=laplace_bin(t, mu, b), coarse=None)


@pytest.fixture
def grids():
    return [_grid(16, 20, 0, 0), _grid(8, 10, 1, 1)]


def test_feature_shapes(grids):
    s = lg.collect(grids, RULE, value="raw", T=1.0)
    n = sum(gi.t.numel() for gi in grids)
    assert s.x.shape == (n, len(lg.FEATURES_DICT))
    assert torch.isfinite(s.x).all()
    s0 = lg.collect(grids, None)
    assert s0.x.shape == (n, len(lg.FEATURES_SELF))
    assert s0.centres.shape == (1, n)


def test_search_features_are_finite(grids):
    # the first positions have fewer than k candidates: their key distance is inf
    rule = {"name": "s2", "kind": "search", "key": "tmpl", "radius": 2, "k": 4}
    s = lg.collect(grids, rule, value="cres", T=4.0)
    assert torch.isfinite(s.x).all()
    assert (~s.has).any()


def test_single_gate_is_the_fixed_mixture(grids):
    s = lg.collect(grids, RULE, value="raw", T=1.0)
    gate = lg.Gate(s.x.shape[1], "single", alpha0=0.1, g0=0.5)
    got = lg.total_bits(s, gate)
    want = 0.0
    for gi in grids:
        c = gather_candidates(gi, RULE)
        w, has = normalize(torch.exp(-c.dist / 1.0), c.valid)
        p_dict = (w * laplace_bin(gi.t[None], centers(gi, c, "raw"), 0.5 * gi.b[None])).sum(0)
        want += float(mix_bits(gi.p_arm, p_dict, 0.1, has).sum())
    assert got == pytest.approx(want, rel=1e-5)


@pytest.mark.parametrize("kind", ["single", "linear", "mlp"])
def test_fit_does_not_increase_bits(grids, kind):
    s = lg.collect(grids, RULE, value="raw", T=1.0)
    gate = lg.Gate(s.x.shape[1], kind, hidden=4)
    before = lg.total_bits(s, gate)
    lg.fit(s, gate, steps=60, lr=2e-2, batch=None)
    assert lg.total_bits(s, gate) <= before + 1e-3


def test_param_head_starts_at_the_arm(grids):
    s = lg.collect(grids, RULE, value="raw", T=1.0)
    x = torch.cat([s.x, lg.candidate_inputs(s)], 1)
    assert x.shape[1] == s.x.shape[1] + 2 * s.centres.shape[0]
    s2 = lg.with_inputs(s, x)
    head = lg.ParamHead(x.shape[1], "mlp", hidden=4, n_comp=1)
    arm = float(-torch.log2(s.p_arm.clamp_min(2**-16)).sum())
    assert lg.total_bits(s2, head) == pytest.approx(arm, rel=1e-6)
    for n_comp in (1, 2):
        head = lg.ParamHead(x.shape[1], "mlp", hidden=4, n_comp=n_comp)
        before = lg.total_bits(s2, head)
        lg.fit(s2, head, steps=60, lr=2e-2, batch=None)
        assert lg.total_bits(s2, head) <= before + 1e-3


def test_refined_mixture_starts_at_the_plain_one(grids):
    s = lg.collect(grids, RULE, value="raw", T=1.0)
    plain = lg.Gate(s.x.shape[1], "mlp", hidden=4, alpha0=0.1, g0=0.5)
    refined = lg.Gate(s.x.shape[1], "mlp", hidden=4, alpha0=0.1, g0=0.5, refine=True)
    assert lg.total_bits(s, refined) == pytest.approx(lg.total_bits(s, plain), rel=1e-6)
    before = lg.total_bits(s, refined)
    lg.fit(s, refined, steps=60, lr=2e-2, batch=None)
    assert lg.total_bits(s, refined) <= before + 1e-3
