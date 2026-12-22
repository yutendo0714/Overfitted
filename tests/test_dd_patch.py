"""dd_patch: the learnable mixture starts exactly at the fixed one and is differentiable."""

import pytest
import torch

from overfitted.coolchic import dd_patch


def _plain_rate(x, mu, scale):
    return -torch.log2(torch.clamp_min(dd_patch._laplace_bin(x, mu, scale), 2**-16))


@pytest.fixture
def grids():
    torch.manual_seed(0)
    sizes = [(8, 12), (4, 6), (2, 3)]
    n = sum(h * w for h, w in sizes)
    x = torch.randint(-3, 4, (n,)).float()
    mu = x + 0.3 * torch.randn(n)
    scale = 0.3 + torch.rand(n)
    old = (dd_patch.CONFIG, dd_patch._SIZES, dd_patch._ORIGINAL, dd_patch._ACTIVE)
    dd_patch._SIZES = sizes
    dd_patch._ORIGINAL = _plain_rate
    yield sizes, x, mu, scale
    dd_patch.CONFIG, dd_patch._SIZES, dd_patch._ORIGINAL, dd_patch._ACTIVE = old


CFG = {"alpha": 0.1, "radius": 2, "value": "raw", "weight": "exp", "T": 1.0, "gamma": 0.5}


@pytest.mark.parametrize("weight", ["exp", "uniform"])
def test_learnable_starts_at_fixed(grids, weight):
    sizes, x, mu, scale = grids
    cfg = CFG | {"weight": weight}
    dd_patch.CONFIG = cfg
    dd_patch._ACTIVE = None
    fixed = dd_patch.dd_compute_rate(x, mu, scale)
    learn = cfg | {"learn": ["alpha", "gate", "gamma", "weights"], "param_scale": 10.0}
    dd_patch.CONFIG = learn
    dd_patch._ACTIVE = dd_patch.DDParams(dd_patch._n_candidates(sizes, learn), learn)
    learnt = dd_patch.dd_compute_rate(x, mu, scale)
    assert torch.allclose(fixed, learnt, atol=1e-5)
    assert not torch.allclose(fixed, _plain_rate(x, mu, scale))  # the DD does something


def test_learnable_gradients(grids):
    sizes, x, mu, scale = grids
    cfg = CFG | {"learn": ["alpha", "gate", "gamma", "weights"]}
    dd_patch.CONFIG = cfg
    prm = dd_patch.DDParams(dd_patch._n_candidates(sizes, cfg), cfg)
    dd_patch._ACTIVE = prm
    dd_patch.dd_compute_rate(x, mu, scale).sum().backward()
    for name, p in prm.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    assert prm.alpha_logit.grad.abs().sum() > 0
    summary = prm.summary()
    assert len(summary["alpha"]) == len(sizes)
    assert summary["alpha"][0] == pytest.approx(0.1, abs=1e-6)


def test_frozen_parameters_are_buffers(grids):
    sizes, *_ = grids
    cfg = CFG | {"learn": ["alpha"]}
    prm = dd_patch.DDParams(dd_patch._n_candidates(sizes, cfg), cfg)
    assert [n for n, _ in prm.named_parameters()] == ["alpha_logit"]
    assert "log_gamma" in prm.state_dict()


@pytest.mark.parametrize("rule", ["window", "search"])
def test_hard_dictionary(grids, rule):
    """hard: same rate on integer latents; on soft latents the dictionary sees rounded values."""
    sizes, x, mu, scale = grids
    cfg = CFG | {"rule": rule, "k": 4, "key": "tmpl", "refresh": 1}
    dd_patch.CONFIG = cfg
    dd_patch._ACTIVE = None
    dd_patch._CACHE.clear()
    soft = dd_patch.dd_compute_rate(x, mu, scale)
    dd_patch.CONFIG = cfg | {"hard": True}
    dd_patch._CACHE.clear()
    hard = dd_patch.dd_compute_rate(x, mu, scale)
    assert torch.allclose(soft, hard)  # x is integer-valued in the fixture
    xs = (x + 0.3 * torch.rand_like(x) - 0.15).requires_grad_(True)
    dd_patch._CACHE.clear()
    r_hard = dd_patch.dd_compute_rate(xs, mu, scale)
    dd_patch.CONFIG = cfg
    dd_patch._CACHE.clear()
    r_soft = dd_patch.dd_compute_rate(xs, mu, scale)
    assert not torch.allclose(r_hard, r_soft)
    r_hard.sum().backward()
    assert xs.grad is not None and torch.isfinite(xs.grad).all() and xs.grad.abs().sum() > 0


def test_random_rule_is_seeded(grids):
    """random: the same seed gives the same candidates, another seed other ones."""
    sizes, x, mu, scale = grids
    cfg = CFG | {"rule": "random", "k": 4, "weight": "uniform", "refresh": 1}
    dd_patch.CONFIG = cfg
    dd_patch._ACTIVE = None
    rates = []
    for seed in (0, 0, 1):
        dd_patch.CONFIG = cfg | {"seed": seed}
        dd_patch._CACHE.clear()
        rates.append(dd_patch.dd_compute_rate(x, mu, scale))
    assert torch.equal(rates[0], rates[1])
    assert not torch.allclose(rates[0], rates[2])
    assert not torch.allclose(rates[0], _plain_rate(x, mu, scale))
    found = dd_patch._search([torch.round(x[:96]).view(8, 12)], 0, cfg)
    assert found is not None and found[1].float().mean() > 0.5  # mostly in-bounds candidates


def test_self_rule_is_a_scale_mixture(grids):
    """self: (1 - alpha) L(mu, b) + alpha L(mu, gamma b), and its parameters get gradients."""
    sizes, x, mu, scale = grids
    cfg = {"alpha": 0.1, "gamma": 0.5, "rule": "self"}
    dd_patch.CONFIG = cfg
    dd_patch._ACTIVE = None
    rate = dd_patch.dd_compute_rate(x, mu, scale)
    lap = dd_patch._laplace_bin
    p = 0.9 * lap(x, mu, scale) + 0.1 * lap(x, mu, 0.5 * scale)
    assert torch.allclose(rate, -torch.log2(p.clamp_min(2**-16)), atol=1e-5)
    learn = cfg | {"learn": ["alpha", "gate", "gamma"], "param_scale": 10.0}
    dd_patch.CONFIG = learn
    assert dd_patch._n_candidates(sizes, learn) == [1, 1, 1]
    prm = dd_patch.DDParams(dd_patch._n_candidates(sizes, learn), learn)
    dd_patch._ACTIVE = prm
    learnt = dd_patch.dd_compute_rate(x, mu, scale)
    assert torch.allclose(rate, learnt, atol=1e-5)
    learnt.sum().backward()
    assert prm.alpha_logit.grad.abs().sum() > 0 and prm.log_gamma.grad.abs().sum() > 0


def test_unknown_rule_is_refused():
    with pytest.raises(ValueError):
        dd_patch.enable({"alpha": 0.1, "gamma": 0.5, "rule": "rand"})


def test_shared_parameters(grids):
    """shared: 3 numbers for all grids, same start, gradients from every grid, per-grid report."""
    sizes, x, mu, scale = grids
    cfg = CFG | {"learn": ["alpha", "gate", "gamma"], "param_scale": 10.0}
    dd_patch.CONFIG = cfg
    dd_patch._ACTIVE = dd_patch.DDParams(dd_patch._n_candidates(sizes, cfg), cfg)
    per_grid = dd_patch.dd_compute_rate(x, mu, scale)
    shared = dd_patch.DDParams(dd_patch._n_candidates(sizes, cfg), cfg | {"shared": True})
    assert [p.numel() for p in shared.parameters()] == [1, 1, 1]
    dd_patch._ACTIVE = shared
    rate = dd_patch.dd_compute_rate(x, mu, scale)
    assert torch.allclose(per_grid, rate, atol=1e-6)
    rate.sum().backward()
    assert shared.alpha_logit.grad.abs().sum() > 0
    summary = shared.summary()
    assert len(summary["alpha"]) == len(sizes) == len(summary["slope"]) == len(summary["gamma"])


@pytest.mark.parametrize("rule", ["search", "self"])
def test_feature_gate_starts_at_the_plain_gate(grids, rule):
    """gate_features: zero coefficients = the plain gate; the coefficients get gradients."""
    sizes, x, mu, scale = grids
    base = CFG | {
        "rule": rule,
        "k": 4,
        "key": "tmpl",
        "refresh": 1,
        "value": "cres",
        "learn": ["alpha", "gate", "gamma"],
        "param_scale": 10.0,
        "shared": True,
    }
    names = ["log2_b", "frac_mu", "level"] if rule == "self" else ["spread", "agree", "log_dist"]
    dd_patch.CONFIG = base
    dd_patch._CACHE.clear()
    dd_patch._ACTIVE = dd_patch.DDParams(dd_patch._n_candidates(sizes, base), base)
    plain = dd_patch.dd_compute_rate(x, mu, scale)
    cfg = base | {"learn": [*base["learn"], "features"], "gate_features": names}
    dd_patch.CONFIG = cfg
    dd_patch._CACHE.clear()
    prm = dd_patch.DDParams(dd_patch._n_candidates(sizes, cfg), cfg)
    assert prm.feat_a.shape == (1, 3)
    dd_patch._ACTIVE = prm
    rate = dd_patch.dd_compute_rate(x, mu, scale)
    assert torch.allclose(plain, rate, atol=1e-6)
    rate.sum().backward()
    assert prm.feat_a.grad.abs().sum() > 0 and prm.feat_g.grad.abs().sum() > 0
    summary = prm.summary()
    assert summary["gate_features"] == names and len(summary["feat_alpha"]) == len(sizes)


def test_feature_gate_config_is_checked():
    with pytest.raises(ValueError):
        dd_patch.DDParams([4, 4], {"alpha": 0.1, "gamma": 0.5, "learn": ["features"]})
    with pytest.raises(ValueError):  # the window rule has no candidate distances
        dd_patch.enable({"alpha": 0.1, "gamma": 0.5, "gate_features": ["log_dist"]})
