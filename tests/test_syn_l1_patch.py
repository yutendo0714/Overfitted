"""coolchic.syn_l1_patch (E0052): the L1 rate proxy on the synthesis adds mu * sign(p) to the
gradient of every trainable synthesis layer, once per forward, eagerly and compiled."""

import copy

import pytest
import torch

from overfitted.paths import PROJECT_ROOT

STATE = PROJECT_ROOT / "outputs/E0001/kodak/kodim01/lmbda-0.001"
pytestmark = pytest.mark.skipif(
    not (STATE / "0000-frame_encoder.pt").exists(), reason="E0001 state not available"
)


def test_synthesis_l1_adds_mu_sign_to_the_gradient():
    import torch.nn.functional as F

    from overfitted.coolchic import import_coolchic, syn_l1_patch

    import_coolchic()
    from coolchic.component.core.synthesis import SynthesisConv2d
    from coolchic.component.frame import load_frame_encoder

    syn_l1_patch.enable(bits=16.0, lmbda=0.02)
    try:
        fe = load_frame_encoder(str(STATE / "0000-frame_encoder.pt"))  # built after enable
        fe.to_device("cpu")
        cc = fe.coolchic_enc["residue"]
        h, w = cc.param.img_size
        mu = 0.02 * 16.0 / (h * w)
        layers = [m for m in cc.synthesis.modules() if isinstance(m, SynthesisConv2d)]
        trained = [m for m in layers if m.weight.requires_grad]
        assert cc.synthesis.output_transform.l1_mu == 0.0  # fixed, not under the L1
        assert all(m.l1_mu == pytest.approx(mu) for m in trained)
        n_params = sum(p.numel() for m in trained for p in (m.weight, m.bias))
        assert n_params == 735 - 12  # HOP's synthesis without the 3x3 + 3 output transform

        torch.manual_seed(0)
        layer = next(m for m in trained if m.kernel_size == 3 and m.residual)
        x = torch.randn(1, layer.in_channels, 9, 11)

        def reference(m, x):
            w0 = m.weight.detach().clone().requires_grad_(True)
            b0 = m.bias.detach().clone().requires_grad_(True)
            y = F.conv2d(F.pad(x, (m.pad,) * 4, mode="replicate"), w0, b0)
            ((y + x if m.residual else y) ** 2).sum().backward()
            return w0.grad + mu * torch.sign(w0.detach()), b0.grad + mu * torch.sign(b0.detach())

        def ours(f, m, x):
            m.weight.grad, m.bias.grad = None, None
            (f(x) ** 2).sum().backward()
            return m.weight.grad, m.bias.grad

        gw, gb = reference(layer, x)
        for _ in range(3):
            ow, ob = ours(layer, layer, x)
            assert torch.allclose(ow, gw, atol=1e-6) and torch.allclose(ob, gb, atol=1e-6)
        twin = copy.deepcopy(layer)
        ow, ob = ours(twin, twin, x)
        assert torch.allclose(ow, gw, atol=1e-6) and torch.allclose(ob, gb, atol=1e-6)
        with torch.no_grad():
            y = F.conv2d(F.pad(x, (layer.pad,) * 4, mode="replicate"), layer.weight, layer.bias)
            assert torch.equal(layer(x), y + x)

        if torch.cuda.is_available():
            g = copy.deepcopy(layer).cuda()
            xg = x.cuda()
            gw, gb = reference(g, xg)
            compiled = torch.compile(g, dynamic=False, mode="reduce-overhead", fullgraph=True)
            for _ in range(4):
                ow, ob = ours(compiled, g, xg)
                assert torch.allclose(ow, gw, atol=1e-5) and torch.allclose(ob, gb, atol=1e-5)
    finally:
        syn_l1_patch._CFG = None
