"""coolchic.delta_arm_patch (E0048): the ARM starts at the shared ARM, its parameters are the
difference, and its bits are the shared ARM's own."""

import sys

import pytest
import torch

from overfitted.paths import PROJECT_ROOT

STATE = PROJECT_ROOT / "outputs/E0001/kodak/kodim01/lmbda-0.001"
pytestmark = pytest.mark.skipif(
    not (STATE / "0000-frame_encoder.pt").exists(), reason="E0001 state not available"
)


def test_delta_arm_starts_at_the_shared_arm(tmp_path):
    sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "arm"))
    from shared_arm import SharedArm, arm_inputs, bits_of

    from overfitted.coolchic import delta_arm_patch, import_coolchic
    from overfitted.coolchic import shared_arm_patch as sap

    import_coolchic()
    from coolchic.component.frame import load_frame_encoder

    d = arm_inputs(str(STATE))
    torch.manual_seed(3)
    m = SharedArm(d["n_ctx"], d["n_ifce_in"], d["ifce_out"], 20, 2, d["n_grids"], False)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.05 * torch.randn_like(p))
    shape = {k: d[k] for k in ("n_grids", "n_ifce_in", "ifce_out", "n_ctx")}
    spec = {"name": "t", "hidden": 20, "layers": 2, "grid_onehot": False}
    ck = tmp_path / "shared.pt"
    torch.save({"spec": spec, "shape": shape, "state_dict": m.state_dict()}, ck)
    q = sap._quantize_state(m.state_dict())
    m.load_state_dict(q)  # the reference: the shared ARM on the finest grid

    delta_arm_patch.enable(ck)
    fe = load_frame_encoder(str(STATE / "0000-frame_encoder.pt"))  # loads E0001's own ARM
    fe.set_to_eval()
    fe.to_device("cpu")
    cc = fe.coolchic_enc["residue"]
    delta_arm_patch._set_start(cc)  # back to the shared start
    assert all(float(v.abs().max()) == 0.0 for v in cc.arm.get_param().values())
    assert all(float(v.abs().max()) == 0.0 for v in cc.ifce.get_param().values())
    absolute = delta_arm_patch.absolute_state(cc)
    assert all(torch.equal(absolute[k], q[k]) for k in absolute)

    latents = cc.get_quantize_latent(
        quantizer_noise_type="none", quantizer_type="hardround", AC_MAX_VAL=64
    )
    ours = bits_of(m, d, "cpu")
    with torch.no_grad():
        delta_bits, _, _ = cc.get_rate_latent(latents)
    assert torch.allclose(delta_bits.float(), ours, atol=1e-3)

    # init_only: the parameters hold the shared weights, nothing is added
    delta_arm_patch._SHARED["init_only"] = True
    delta_arm_patch._set_start(cc)
    assert torch.equal(cc.arm.mlp[0].weight.detach(), q["hidden.0.weight"])
    assert float(cc.arm.mlp[0].w_s.abs().max()) == 0.0
    with torch.no_grad():
        init_bits, _, _ = cc.get_rate_latent(latents)
    assert torch.allclose(init_bits.float(), ours, atol=1e-3)
    delta_arm_patch._SHARED = None


def test_l1_rate_proxy_adds_mu_sign_to_the_gradient():
    import copy

    from overfitted.coolchic import delta_arm_patch, import_coolchic

    import_coolchic()
    from coolchic.component.frame import load_frame_encoder

    delta_arm_patch.enable(None, l1_bits=64.0, lmbda=0.02)
    try:
        fe = load_frame_encoder(str(STATE / "0000-frame_encoder.pt"))  # E0001's own ARM
        fe.to_device("cpu")
        cc = fe.coolchic_enc["residue"]
        delta_arm_patch._set_start(cc)  # no shared ARM: the weights stay, l1_mu is set
        h, w = cc.param.img_size
        mu = 0.02 * 64.0 / (h * w)
        layers = [layer for layer, _ in delta_arm_patch._layers(cc)]
        n_params = sum(p.numel() for layer in layers for p in (layer.weight, layer.bias))
        assert n_params == 1086  # HOP's ARM + IFCE, all of them under the L1
        assert all(layer.l1_mu == pytest.approx(mu) for layer in layers)
        assert float(cc.arm.mlp[0].weight.detach().abs().max()) > 0  # E0001's ARM, not zeroed

        torch.manual_seed(0)
        layer = cc.arm.mlp[0]
        x = torch.randn(7, layer.weight.shape[1])

        def reference(m, x):
            w0 = m.weight.detach().clone().requires_grad_(True)
            b0 = m.bias.detach().clone().requires_grad_(True)
            y = torch.nn.functional.linear(x, w0, b0)
            ((y + x if m.residual else y) ** 2).sum().backward()
            return w0.grad + mu * torch.sign(w0.detach()), b0.grad + mu * torch.sign(b0.detach())

        def ours(f, m, x):
            m.weight.grad, m.bias.grad = None, None
            (f(x) ** 2).sum().backward()
            return m.weight.grad, m.bias.grad

        gw, gb = reference(layer, x)
        for _ in range(3):  # counted once per forward, however many forwards
            ow, ob = ours(layer, layer, x)
            assert torch.allclose(ow, gw) and torch.allclose(ob, gb)
        twin = copy.deepcopy(layer)  # warm-up keeps a deep copy
        ow, ob = ours(twin, twin, x)
        assert torch.allclose(ow, gw) and torch.allclose(ob, gb)
        with torch.no_grad():  # no gradient, no term (quantization, RDOQ, test)
            y = torch.nn.functional.linear(x, layer.weight, layer.bias)
            assert torch.equal(layer(x), y + x if layer.residual else y)

        if torch.cuda.is_available():  # as Cool-chic compiles the frame encoder for training
            g = copy.deepcopy(layer).cuda()
            xg = x.cuda()
            gw, gb = reference(g, xg)
            compiled = torch.compile(g, dynamic=False, mode="reduce-overhead", fullgraph=True)
            for _ in range(4):
                ow, ob = ours(compiled, g, xg)
                assert torch.allclose(ow, gw, atol=1e-6) and torch.allclose(ob, gb, atol=1e-6)
    finally:
        delta_arm_patch._SHARED = None
