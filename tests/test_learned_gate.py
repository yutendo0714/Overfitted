"""learned_gate: well-formed features, a constant gate is the fixed mixture, fitting helps."""

import math
from types import SimpleNamespace

import pytest
import torch

from overfitted.dd import learned_gate as lg
from overfitted.dd.headroom import GridInputs, centers, gather_candidates
from overfitted.dd.mixture import laplace_bin, mix_bits, normalize

RULE = {"name": "win1", "kind": "window", "radius": 1}


def _grid(h: int, w: int, index: int, seed: int, ds: int | None = None) -> GridInputs:
    ds = index if ds is None else ds
    g = torch.Generator().manual_seed(seed)
    t = torch.randint(-2, 3, (h, w), generator=g).float()
    mu = t + 0.6 * torch.randn(h, w, generator=g)
    b = 0.3 + torch.rand(h, w, generator=g)
    grid = SimpleNamespace(index=index, downsampling=ds, name=f"y{ds}", is_hyper=False)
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


def test_level_by_downsampling():
    # a hyperlatent between the two main grids: index 2 is the second main grid, downsampling 1
    grids = [_grid(16, 20, 0, 0, ds=0), _grid(8, 10, 2, 1, ds=1)]
    lev = lg.FEATURES_DICT.index("level")
    by_index = lg.collect(grids, RULE, value="raw", T=1.0).x[:, lev]
    by_ds = lg.collect(grids, RULE, value="raw", T=1.0, level_by="ds").x[:, lev]
    n0 = grids[0].t.numel()
    assert torch.equal(by_index[n0:], torch.full_like(by_index[n0:], 0.2))
    assert torch.equal(by_ds[n0:], torch.full_like(by_ds[n0:], 0.1))
    assert torch.equal(by_index[:n0], by_ds[:n0])
    with pytest.raises(ValueError):
        lg.collect(grids, RULE, level_by="size")


def test_concat_and_subsample(grids):
    a = lg.collect(grids[:1], RULE, value="raw", T=1.0)
    b = lg.collect(grids[1:], RULE, value="raw", T=1.0)
    both = lg.collect(grids, RULE, value="raw", T=1.0)
    cat = lg.concat([a, b])
    for f in ("t", "mu", "b", "p_arm", "centres", "w", "has", "x"):
        assert torch.equal(getattr(cat, f), getattr(both, f)), f
    sub = lg.subsample(both, 50, seed=3)
    assert sub.n == 50 and sub.centres.shape == (both.centres.shape[0], 50)
    assert torch.equal(sub.t, lg.subsample(both, 50, seed=3).t)
    assert lg.subsample(both, both.n + 1) is both
    idx = lg.subsample_index(both.n, 50, seed=3)  # the same draw (universal_head's train_gate)
    assert torch.equal(lg.select(both, idx).t, sub.t) and torch.equal(idx, idx.sort().values)
    assert torch.equal(lg.subsample_index(7, 9), torch.arange(7))
    # padding: a set with fewer candidates (search, k = 2) pooled with the window's gets zeros
    rule = {"name": "s2", "kind": "search", "key": "tmpl", "radius": 2, "k": 2}
    few = lg.collect(grids[:1], rule, value="raw", T=1.0)
    assert few.centres.shape[0] == 2 < b.centres.shape[0]
    mixed = lg.concat([few, b])
    assert mixed.centres.shape[0] == b.centres.shape[0]
    assert (mixed.w[2:, : few.n] == 0).all()


@pytest.mark.parametrize("head", ["mix", "mixr", "param1", "param2"])
def test_bias_only_adaptation(grids, head):
    s = lg.collect(grids, RULE, value="raw", T=1.0)
    spec = {"head": head, "kind": "mlp", "hidden": 4, "cands": True}
    sh, names = lg.head_symbols(s, spec, lg.FEATURES_DICT)
    assert names == list(lg.FEATURES_DICT)
    assert sh.x.shape[1] == len(lg.FEATURES_DICT) + 2 * s.centres.shape[0]
    torch.manual_seed(0)
    model = lg.make_head(spec, sh.x.shape[1])
    lg.fit(sh, model, steps=20, lr=0.05)  # a "shared" head
    before = {k: v.clone() for k, v in model.state_dict().items()}
    for q in model.parameters():
        q.requires_grad_(False)
    bias = lg.output_bias(model)
    bias.requires_grad_(True)
    b0 = lg.total_bits(sh, model)
    lg.fit(sh, model, steps=30, lr=0.02, params=[bias])
    assert lg.total_bits(sh, model) <= b0 + 1e-3
    after = model.state_dict()
    changed = [k for k in before if not torch.equal(before[k], after[k])]
    assert changed == ["net.2.bias"]


@pytest.mark.parametrize("head", ["mixr", "param2"])
def test_adapt_params(grids, head):
    s = lg.collect(grids, RULE, value="raw", T=1.0)
    spec = {"head": head, "kind": "mlp", "hidden": 4, "cands": True}
    sh, _ = lg.head_symbols(s, spec, lg.FEATURES_DICT)
    model = lg.make_head(spec, sh.x.shape[1])
    n_out = 4 if head == "mixr" else 5
    plain = ("bias", "biases", "last", "all")
    count = {w: sum(p.numel() for p in lg.adapt_params(model, w)) for w in plain}
    assert count == {
        "bias": n_out,
        "biases": 4 + n_out,
        "last": 4 * n_out + n_out,
        "all": model.n_params(),
    }
    single = lg.make_head({"head": "mix", "kind": "single"}, sh.x.shape[1])
    assert all(lg.adapt_params(single, w) == [single.bias] for w in plain)
    with pytest.raises(ValueError):
        lg.adapt_params(model, "first")
    with pytest.raises(ValueError):
        lg.adapt_params(single, "first")


@pytest.mark.parametrize("r", [1, 2, 5])
def test_causal_box_sum(r):
    g = torch.Generator().manual_seed(r)
    v = torch.rand(7, 9, generator=g)
    got = lg.causal_box_sum(v, r)
    h, w = v.shape
    for y in range(h):
        for x in range(w):
            want = sum(
                float(v[yy, xx])
                for yy in range(max(0, y - r), y + 1)
                for xx in range(max(0, x - r), min(w, x + r + 1))
                if yy < y or xx < x
            )
            assert float(got[y, x]) == pytest.approx(want, abs=1e-5), (y, x)


def test_gated_feedback(grids):
    """keep (E0037): all kept = the ungated feedback; none kept = no dictionary hits counted."""
    gi = grids[0]
    c = gather_candidates(gi, RULE, 0)
    ctr = centers(gi, c, "raw")
    w, _ = normalize(torch.exp(-c.dist), c.valid)
    names = ["hit_local", "arm_hit_local", "rescue_local", "fa_local"]
    base = lg.feedback_features(gi.t, gi.mu, ctr, w, 3, names)
    ones = torch.ones_like(gi.t, dtype=torch.bool)
    assert torch.equal(lg.feedback_features(gi.t, gi.mu, ctr, w, 3, names, keep=ones), base)
    none = lg.feedback_features(gi.t, gi.mu, ctr, w, 3, names, keep=~ones)
    dict_rows = [0, 2, 3]  # FEEDBACK order: hit_local, arm_hit_local, rescue_local, fa_local
    assert torch.equal(none[1], base[1]) and float(none[dict_rows].abs().sum()) == 0.0


def test_feedback_features_are_causal(grids):
    """Changing a symbol changes the feedback features only at later positions."""
    rule = {"name": "s2", "kind": "search", "key": "tmpl", "radius": 2, "k": 4}
    names = list(lg.FEEDBACK)
    a = lg.collect(grids[:1], rule, value="raw", T=1.0, feedback=names, feedback_radius=3)
    assert a.x.shape[1] == len(lg.FEATURES_DICT) + len(names)
    fb = a.x[:, len(lg.FEATURES_DICT) :]
    assert torch.isfinite(fb).all() and (fb[:, :4] >= 0).all() and (fb[:, :4] <= 1).all()
    gi = grids[0]
    h, w = gi.t.shape
    p = (h // 2) * w + w // 2
    t2 = gi.t.clone().flatten()
    t2[p] += 3
    g2 = lg.GridInputs(grid=gi.grid, t=t2.view(h, w), mu=gi.mu, b=gi.b, p_arm=gi.p_arm, coarse=None)
    b = lg.collect([g2], rule, value="raw", T=1.0, feedback=names, feedback_radius=3)
    fb2 = b.x[:, len(lg.FEATURES_DICT) :]
    # the feedback of positions up to p (raster order) sees only symbols before them
    assert torch.equal(fb[: p + 1], fb2[: p + 1])
    s0 = lg.collect(grids[:1], None, feedback=list(lg.FEEDBACK_SELF))
    assert s0.x.shape[1] == len(lg.FEATURES_SELF) + len(lg.FEEDBACK_SELF)


def test_image_codes(grids):
    """Codes per image of a pool (E0029): routed by Symbols.img, kept through select / concat /
    to_device, a new image starts at a zero code, and only the code is adapted."""
    a = lg.with_image(lg.collect(grids[:1], RULE, value="raw", T=1.0), 0)
    b = lg.with_image(lg.collect(grids[1:], RULE, value="raw", T=1.0), 1)
    pool = lg.concat([a, b])
    assert pool.img.tolist() == [0] * a.n + [1] * b.n
    assert torch.equal(lg.select(pool, torch.tensor([0, pool.n - 1])).img, torch.tensor([0, 1]))
    assert lg.to_device(pool, "cpu").img is not None and lg.to_device(a, "cpu").x.shape == a.x.shape
    assert lg.concat([a, lg.collect(grids[1:], RULE, value="raw", T=1.0)]).img is None
    spec = {"head": "mixr", "kind": "mlp", "hidden": 4, "cands": True, "z_dim": 2, "z_reg": 0.1}
    sh, _ = lg.head_symbols(pool, spec, lg.FEATURES_DICT)
    assert torch.equal(sh.img, pool.img)
    model = lg.make_head(spec, sh.x.shape[1], n_codes=2)
    plain = lg.make_head({k: v for k, v in spec.items() if k != "z_dim"}, sh.x.shape[1])
    assert model.n_params() == plain.n_params() + 2 * 4 + 2 * 2  # first layer + the codes
    with torch.no_grad():
        model.codes.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    x = model.inputs(sh)
    assert torch.equal(x[: a.n, -2:], torch.tensor([1.0, 2.0]).expand(a.n, 2))
    assert torch.equal(x[a.n :, -2:], torch.tensor([3.0, 4.0]).expand(b.n, 2))
    assert float(model.penalty().detach()) == pytest.approx(0.1 * (5 + 25) / 2)
    torch.manual_seed(0)
    lg.fit(sh, model, steps=20, lr=0.05)  # a "shared" head (its last layer no longer zero)
    new = lg.for_new_image(model)
    assert new.codes.shape == (1, 2) and not new.codes.any() and model.codes.any()
    assert [p.shape for p in lg.adapt_params(new, "code")] == [(1, 2)]
    assert len(lg.adapt_params(new, "code+bias")) == 2
    assert len(lg.adapt_params(new, "all+code")) == len(list(new.parameters()))
    one = lg.with_inputs(sh, sh.x)  # a single new image: no img needed
    one = lg.Symbols(**{**one.__dict__, "img": None})
    before = {k: v.clone() for k, v in new.state_dict().items()}
    for q in new.parameters():
        q.requires_grad_(False)
    new.codes.requires_grad_(True)
    b0 = lg.total_bits(one, new)
    lg.fit(one, new, steps=20, lr=0.05, params=[new.codes])
    assert lg.total_bits(one, new) <= b0 + 1e-3
    changed = [k for k in before if not torch.equal(before[k], new.state_dict()[k])]
    assert changed == ["codes"]
    with pytest.raises(ValueError):
        lg.adapt_params(plain, "code")
    with pytest.raises(ValueError):
        lg.make_head({"head": "param1", "kind": "mlp", "z_dim": 2}, 4)


def test_candidate_extras(grids):
    """Per candidate (E0032): its own ARM width relative to the symbol's and its spatial
    distance, checked against the window rule's offsets; kept through select / concat."""
    from overfitted.dd.causal import causal_offsets

    s = lg.collect(grids, RULE, value="raw", T=1.0, cand_extra=True)
    plain = lg.collect(grids, RULE, value="raw", T=1.0)
    assert plain.cb is None and torch.equal(s.x, plain.x) and torch.equal(s.w, plain.w)
    assert s.cb.shape == s.csd.shape == s.centres.shape
    gi = grids[0]
    h, w = gi.t.shape
    offs = causal_offsets(w, 1)  # the window rule: every causal offset, in this order
    for y, x in ((0, 3), (5, 7), (15, 19)):
        i = y * w + x
        for k, (dy, dx) in enumerate(offs):
            yy, xx = y + dy, x + dx
            if not (0 <= yy < h and 0 <= xx < w):
                assert s.cb[k, i] == 0 and s.csd[k, i] == 0 and s.w[k, i] == 0
                continue
            rel = torch.log2(gi.b[yy, xx] / gi.b[y, x]).clamp(-4, 4) / 4
            assert float(s.cb[k, i]) == pytest.approx(float(rel), abs=1e-6)
            sd = math.log1p(math.hypot(dy, dx)) / 4
            assert float(s.csd[k, i]) == pytest.approx(sd, abs=1e-6)
    spec = {"head": "mixr", "kind": "mlp", "hidden": 4, "cands": True, "cand_extra": ["b", "sd"]}
    sh, _ = lg.head_symbols(s, spec, lg.FEATURES_DICT)
    k = s.centres.shape[0]
    assert sh.x.shape[1] == len(lg.FEATURES_DICT) + 4 * k
    assert torch.equal(sh.x[:, -k:], s.csd.T) and torch.equal(sh.x[:, -2 * k : -k], s.cb.T)
    sub = lg.select(s, torch.tensor([1, 5]))
    assert torch.equal(sub.cb, s.cb[:, [1, 5]]) and torch.equal(sub.csd, s.csd[:, [1, 5]])
    both = lg.concat([s, s])
    assert both.cb.shape == (k, 2 * s.n)
    with pytest.raises(ValueError):  # not collected
        lg.head_symbols(plain, spec, lg.FEATURES_DICT)
    with pytest.raises(ValueError):
        lg.collect(grids, None, cand_extra=True)
