import torch

from overfitted.coolchic import import_coolchic
from overfitted.dd.causal import (
    Gatherer,
    causal_offsets,
    decoded_before,
    random_offsets,
    search_topk,
)
from overfitted.dd.mixture import bits, dict_prob, laplace_bin, mix_bits, normalize


def _coolchic_order(h, w):
    import_coolchic()
    from coolchic.bitstream.component.latent import generate_coding_order

    return generate_coding_order((1, h, w), 9).view(h, w)


def test_decoded_before_matches_coolchic_coding_order():
    for h, w in [(8, 12), (16, 24), (5, 7), (3, 9), (6, 10), (32, 48)]:
        order = _coolchic_order(h, w)
        for y in range(h):
            for x in range(w):
                for dy in range(-h + 1, h):
                    for dx in range(-w + 1, w):
                        qy, qx = y + dy, x + dx
                        if not (0 <= qy < h and 0 <= qx < w) or (dy, dx) == (0, 0):
                            continue
                        truth = bool(order[qy, qx] < order[y, x])
                        assert decoded_before(dy, dx, w) == truth, (h, w, y, x, dy, dx)


def _check_causal(off_idx, g, h, w):
    order = _coolchic_order(h, w)
    _, valid = g.flat_index(off_idx)
    for k, y, x in (valid).nonzero().tolist():
        dy, dx = g.offsets[off_idx[k, y, x]]
        assert 0 <= y + dy < h and 0 <= x + dx < w
        assert order[y + dy, x + dx] < order[y, x]


def test_gather_window_values_and_validity():
    h, w = 7, 12
    grid = torch.arange(h * w, dtype=torch.float32).view(h, w)
    offs = causal_offsets(w, 3)
    g = Gatherer((h, w), offs, "cpu")
    vals, valid = g.gather({"y": grid}, g.all_offsets())
    for k, (dy, dx) in enumerate(offs):
        for y in range(h):
            for x in range(w):
                inside = 0 <= y + dy < h and 0 <= x + dx < w
                assert bool(valid[k, y, x]) == inside
                if inside:
                    assert vals["y"][k, y, x] == grid[y + dy, x + dx]
    _check_causal(g.all_offsets(), g, h, w)


def test_random_and_search_candidates_are_causal():
    h, w = 9, 14
    torch.manual_seed(0)
    offs = causal_offsets(w, 6)
    g = Gatherer((h, w), offs, "cpu")
    rnd = random_offsets(g, 5, torch.Generator().manual_seed(1))
    _check_causal(rnd, g, h, w)
    feat = torch.randn(3, h, w)
    idx, dist = search_topk(g, feat, 4, chunk=7)
    _check_causal(idx, g, h, w)
    # top-k really are the k smallest distances among valid candidates
    all_idx = g.all_offsets()
    q, valid = g.flat_index(all_idx)
    vals, _ = g.gather({f"f{i}": feat[i] for i in range(3)}, all_idx)
    d = sum((vals[f"f{i}"] - feat[i][None]) ** 2 for i in range(3))
    d = torch.where(valid, d, torch.tensor(float("inf")))
    ref = torch.topk(d, 4, dim=0, largest=False).values
    got = torch.where(idx >= 0, dist, torch.tensor(float("inf")))
    finite = torch.isfinite(ref)
    assert torch.allclose(got[finite], ref[finite], atol=1e-2)


def test_mixture_reduces_to_arm_and_sums_to_one():
    t = torch.tensor([0.0, 1.0, -2.0])
    mu = torch.tensor([0.2, 0.7, -1.0])
    b = torch.tensor([0.5, 1.0, 2.0])
    p_arm = laplace_bin(t, mu, b)
    centers = torch.tensor([[0.0, 1.0, 3.0], [1.0, 1.0, -2.0]])
    w, has = normalize(torch.ones(2, 3), torch.ones(2, 3, dtype=torch.bool))
    p_d = dict_prob(t, centers, b, w)
    assert torch.allclose(mix_bits(p_arm, p_d, 0.0, has), bits(p_arm))
    # a full pmf over the support sums to ~1
    support = torch.arange(-200, 201, dtype=torch.float32)
    pm = 0.7 * laplace_bin(support, torch.tensor(0.3), torch.tensor(1.5)) + 0.3 * laplace_bin(
        support, torch.tensor(-4.0), torch.tensor(0.2)
    )
    assert abs(pm.sum().item() - 1.0) < 1e-5
