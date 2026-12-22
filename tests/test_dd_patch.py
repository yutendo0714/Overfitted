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
