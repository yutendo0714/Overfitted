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
    old = (
        dd_patch.CONFIG,
        dd_patch._SIZES,
        dd_patch._ORIGINAL,
        dd_patch._ACTIVE,
        dd_patch._DS,
        dd_patch._HYPER,
    )
    dd_patch._SIZES = sizes
    dd_patch._ORIGINAL = _plain_rate
    dd_patch._DS = [0, 1, 2]
    dd_patch._HYPER = [False, False, False]
    yield sizes, x, mu, scale
    (
        dd_patch.CONFIG,
        dd_patch._SIZES,
        dd_patch._ORIGINAL,
        dd_patch._ACTIVE,
        dd_patch._DS,
        dd_patch._HYPER,
    ) = old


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


SEARCH = {"rule": "search", "k": 4, "key": "tmpl", "radius": 2, "refresh": 1, "value": "cres"}


def _save_head(
    path, head="mixr", k=4, randomise=False, feedback=(), n_in=None, cand_extra=(), fb_gate=None
):
    from overfitted.dd import learned_gate as lg

    spec = {"name": "h", "head": head, "kind": "mlp", "hidden": 4, "cands": True}
    if cand_extra:
        spec["cand_extra"] = list(cand_extra)
    n_in = n_in or len(lg.FEATURES_DICT) + len(feedback) + (2 + len(cand_extra)) * k
    torch.manual_seed(1)
    model = lg.make_head(spec, n_in, alpha0=0.1, g0=0.5)
    if randomise:
        torch.nn.init.normal_(model.net[-1].weight, std=0.3)
    rule = {"name": "s", "kind": "search", "key": "tmpl", "radius": 2, "k": k}
    torch.save(
        {
            "spec": spec,
            "ref": {"name": "s", "rule": rule, "feedback": list(feedback), "feedback_radius": 3}
            | ({"feedback_gate": fb_gate} if fb_gate else {}),
            "n_in": n_in,
            "state_dict": model.state_dict(),
            "cfg": {"value": "cres", "T": 1.0, "alpha0": 0.1, "gamma0": 0.5, "level_by": "ds"},
        },
        path,
    )
    return model


@pytest.mark.parametrize("head", ["mix", "mixr"])
def test_shared_head_starts_at_the_plain_mixture(grids, tmp_path, head):
    """A head with a zero last layer outputs alpha0 / gamma0 (and no refinement): the plain DD."""
    sizes, x, mu, scale = grids
    plain = CFG | SEARCH | {"learn": ["alpha"]}
    dd_patch.CONFIG = plain
    dd_patch._CACHE.clear()
    dd_patch._ACTIVE = dd_patch.DDParams(dd_patch._n_candidates(sizes, plain), plain)
    want = dd_patch.dd_compute_rate(x, mu, scale)
    _save_head(tmp_path / "h.pt", head)
    cfg = CFG | SEARCH | {"head": str(tmp_path / "h.pt"), "head_adapt": "bias"}
    dd_patch.CONFIG = cfg
    dd_patch._CACHE.clear()
    prm = dd_patch.DDParams(dd_patch._n_candidates(sizes, cfg), cfg)
    dd_patch._ACTIVE = prm
    got = dd_patch.dd_compute_rate(x, mu, scale)
    assert torch.allclose(want, got, atol=1e-6)
    assert [n for n, _ in prm.named_parameters()] == ["head_bias"]  # the head is not a parameter
    assert "head_bias" in prm.state_dict() and not any("net" in k for k in prm.state_dict())


def test_shared_head_bias_gets_gradients(grids, tmp_path):
    sizes, x, mu, scale = grids
    _save_head(tmp_path / "h.pt", "mixr", randomise=True)
    cfg = CFG | SEARCH | {"head": str(tmp_path / "h.pt"), "head_adapt": "bias"}
    dd_patch.CONFIG = cfg
    dd_patch._CACHE.clear()
    prm = dd_patch.DDParams(dd_patch._n_candidates(sizes, cfg), cfg)
    dd_patch._ACTIVE = prm
    mu = mu.clone().requires_grad_(True)
    rate = dd_patch.dd_compute_rate(x, mu, scale)
    rate.sum().backward()
    assert prm.head_bias.grad.abs().sum() > 0 and mu.grad.abs().sum() > 0
    assert all(p.grad is None for p in prm.head.parameters())
    summary = prm.summary()
    assert summary["head"] == str(tmp_path / "h.pt") and summary["head_kind"] == "mixr"
    assert len(summary["head_bias"]) == 4


GATE = {"log2b": -0.5, "skip_flat": True}


@pytest.mark.parametrize(
    "feedback,cand_extra,fb_gate",
    [
        ((), (), None),
        (("hit_local", "arm_hit_local", "armwrong_n"), (), None),
        ((), ("b", "sd"), None),
        (("hit_local",), ("sd",), None),
        (("hit_local", "rescue_local", "arm_hit_local"), (), GATE),
    ],
)
def test_shared_head_matches_the_fixed_latent_analysis(
    grids, tmp_path, feedback, cand_extra, fb_gate
):
    """Per symbol, the DD rate with a head = learned_gate's bits of the same head (E0022),
    also with causal feedback features (E0026), per-candidate inputs (E0032), and a sparse DD
    whose feedback counts only the searched positions (E0037; the ARM elsewhere)."""
    from types import SimpleNamespace

    from overfitted.dd import learned_gate as lg
    from overfitted.dd.headroom import GridInputs
    from overfitted.dd.mixture import laplace_bin

    sizes, x, mu, scale = grids
    model = _save_head(
        tmp_path / "h.pt",
        "mixr",
        randomise=True,
        feedback=feedback,
        cand_extra=cand_extra,
        fb_gate=fb_gate,
    )
    if feedback or cand_extra:  # the feedback / extra candidate columns must matter
        torch.nn.init.normal_(model.net[0].weight, std=0.5)
        torch.save(
            torch.load(tmp_path / "h.pt") | {"state_dict": model.state_dict()}, tmp_path / "h.pt"
        )
    cfg = CFG | SEARCH | {"head": str(tmp_path / "h.pt")}
    if fb_gate:
        with pytest.raises(ValueError):  # the feedback's gate must be the DD's own
            dd_patch.DDParams(dd_patch._n_candidates(sizes, cfg), cfg)
        cfg = cfg | {"gate_log2b": fb_gate["log2b"], "skip_flat": fb_gate["skip_flat"]}
    dd_patch.CONFIG = cfg
    dd_patch._CACHE.clear()
    dd_patch._ACTIVE = dd_patch.DDParams(dd_patch._n_candidates(sizes, cfg), cfg)
    with torch.no_grad():
        got = dd_patch.dd_compute_rate(x, mu, scale)
    ptr, grid_inputs = 0, []
    for i, (h, w) in enumerate(sizes):
        t, m, b = (v[ptr : ptr + h * w].view(h, w) for v in (x, mu, scale))
        g = SimpleNamespace(index=i, downsampling=i, name=f"y{i}", is_hyper=False)
        grid_inputs.append(
            GridInputs(grid=g, t=t, mu=m, b=b, p_arm=laplace_bin(t, m, b), coarse=None)
        )
        ptr += h * w
    rule = {"name": "s", "kind": "search", "key": "tmpl", "radius": 2, "k": 4}
    names = [n for n in lg.FEEDBACK if n in feedback]
    s = lg.collect(
        grid_inputs,
        rule,
        value="cres",
        T=1.0,
        level_by="ds",
        feedback=names,
        feedback_radius=3,
        cand_extra=bool(cand_extra),
        feedback_gate=fb_gate,
    )
    spec = {"head": "mixr", "kind": "mlp", "hidden": 4, "cands": True}
    if cand_extra:
        spec["cand_extra"] = list(cand_extra)
    sh, _ = lg.head_symbols(s, spec, (*lg.FEATURES_DICT, *names))
    with torch.no_grad():
        want = model.bits(sh)
    if fb_gate:
        keep = torch.cat([lg.sparse_keep(gi, fb_gate).flatten() for gi in grid_inputs])
        assert 0 < int(keep.sum()) < keep.numel()
        want = torch.where(keep, want, -torch.log2(s.p_arm.clamp_min(2**-16)))
        # the gated feedback differs from the ungated one
        s_all = lg.collect(
            grid_inputs,
            rule,
            value="cres",
            T=1.0,
            level_by="ds",
            feedback=names,
            feedback_radius=3,
        )
        assert not torch.allclose(s_all.x, s.x)
    assert torch.allclose(got, want, atol=1e-4)
    if feedback:
        assert dd_patch._ACTIVE.summary()["head_feedback"] == names
    if cand_extra:
        assert dd_patch._ACTIVE.summary()["head_cand_extra"] == list(cand_extra)
        # the extra columns are used: without them (zeroed) the rates differ
        sh0 = lg.with_inputs(sh, sh.x.clone())
        sh0.x[:, -len(cand_extra) * 4 :] = 0
        with torch.no_grad():
            assert not torch.allclose(model.bits(sh0), want, atol=1e-4)


@pytest.mark.parametrize(
    "sparse", [{"gate_log2b": -0.5}, {"skip_flat": True}, {"gate_random": 0.4, "gate_seed": 3}]
)
def test_sparse_head_keeps_the_arm_elsewhere(grids, tmp_path, sparse):
    """Sparse DD (E0034): the head's rate on the kept symbols, the plain ARM rate elsewhere."""
    sizes, x, mu, scale = grids
    _save_head(tmp_path / "h.pt", "mixr", randomise=True)
    cfg = CFG | SEARCH | {"head": str(tmp_path / "h.pt")}
    dd_patch.CONFIG = cfg
    dd_patch._CACHE.clear()
    dd_patch._ACTIVE = dd_patch.DDParams(dd_patch._n_candidates(sizes, cfg), cfg)
    with torch.no_grad():
        dense = dd_patch.dd_compute_rate(x, mu, scale)
    dd_patch.CONFIG = cfg | sparse
    dd_patch._CACHE.clear()
    dd_patch._RAND_KEEP.clear()
    dd_patch._ACTIVE = dd_patch.DDParams(dd_patch._n_candidates(sizes, cfg), cfg | sparse)
    with torch.no_grad():
        got = dd_patch.dd_compute_rate(x, mu, scale)
    plain = _plain_rate(x, mu, scale)
    keep, ptr = [], 0
    for i, (h, w) in enumerate(sizes):
        t, b = (v[ptr : ptr + h * w].view(h, w) for v in (x, scale))
        if "gate_log2b" in sparse:
            k = torch.log2(b) > sparse["gate_log2b"]
        elif "gate_random" in sparse:
            g = torch.Generator().manual_seed(1000 * 3 + i)
            k = torch.rand((h, w), generator=g) < 0.4
        else:
            k = (dd_patch._shifts(torch.round(t), dd_patch.TEMPLATE_OFFSETS, 1) != 0).any(0)
        keep.append(k.flatten())
        ptr += h * w
    keep = torch.cat(keep)
    assert 0 < int(keep.sum()) < keep.numel()  # both cases occur
    assert torch.allclose(got, torch.where(keep, dense, plain), atol=1e-6)


def test_shared_head_config_is_checked(grids, tmp_path):
    sizes = grids[0]
    _save_head(tmp_path / "h.pt")
    for bad in ({"k": 8}, {"value": "raw"}, {"T": 4.0}, {"weight": "uniform"}, {"key": "coarse"}):
        cfg = CFG | SEARCH | {"head": str(tmp_path / "h.pt")} | bad
        with pytest.raises(ValueError):
            dd_patch.DDParams(dd_patch._n_candidates(sizes, cfg), cfg)
    cfg = CFG | SEARCH | {"head": str(tmp_path / "bad.pt")}
    for kw in ({"n_in": 99}, {"feedback": ("hit_local", "nope")}, {"cand_extra": ("b", "nope")}):
        _save_head(tmp_path / "bad.pt", **kw)
        with pytest.raises(ValueError):  # inputs that the DD does not compute
            dd_patch.DDParams(dd_patch._n_candidates(sizes, cfg), cfg)
    cfg = CFG | SEARCH | {"head": str(tmp_path / "h.pt"), "learn": ["alpha"]}
    with pytest.raises(ValueError):  # the head replaces the per-grid parameters
        dd_patch.DDParams(dd_patch._n_candidates(sizes, cfg), cfg)
    with pytest.raises(ValueError):
        dd_patch.enable(CFG | {"head": str(tmp_path / "h.pt")})  # window rule
    for gate in ({"gate_log2b": 0.0}, {"skip_flat": True}, {"gate_random": 0.5}):
        with pytest.raises(ValueError):  # sparse DD without a head
            cfg = CFG | SEARCH | gate
            dd_patch.DDParams(dd_patch._n_candidates(sizes, cfg), cfg)


def test_main_grids_only(grids):
    sizes, x, mu, scale = grids
    dd_patch._HYPER = [False, True, False]
    cfg = CFG | SEARCH | {"grids": "main"}
    dd_patch.CONFIG = cfg
    dd_patch._ACTIVE = None
    dd_patch._CACHE.clear()
    rate = dd_patch.dd_compute_rate(x, mu, scale)
    n0, n1 = sizes[0][0] * sizes[0][1], sizes[1][0] * sizes[1][1]
    arm = _plain_rate(x, mu, scale)
    assert torch.allclose(rate[n0 : n0 + n1], arm[n0 : n0 + n1])  # the hyper grid: ARM only
    assert not torch.allclose(rate[:n0], arm[:n0])
    assert dd_patch._n_candidates(sizes, cfg, dd_patch._HYPER)[1] == 0
