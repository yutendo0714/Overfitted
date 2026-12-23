"""coolchic.nn_qat_patch (E0054): uniform noise of the q-step on the sent networks' parameters in
training forwards only, on top of delta_arm_patch's and syn_l1_patch's forwards (L1, shared ARM),
whatever the order the patches are enabled in, eagerly and compiled."""

import copy
import math

import pytest
import torch
import torch.nn.functional as F

from overfitted.coolchic.nn_qat_patch import LOG2_STEP, base_step, steps
from overfitted.paths import PROJECT_ROOT

STATE = PROJECT_ROOT / "outputs/E0001/kodak/kodim01/lmbda-0.02"
needs_state = pytest.mark.skipif(
    not (STATE / "0000-frame_encoder.pt").exists(), reason="E0001 state not available"
)
LMBDA = 0.02


def test_base_step_follows_hops_medians():
    for i, lm in enumerate((1e-4, 4e-4, 1e-3, 4e-3, 2e-2)):
        for module, kinds in LOG2_STEP.items():
            for kind, ys in kinds.items():
                assert base_step(module, kind, lm) == 2.0 ** math.floor(ys[i] + 0.5)
    assert base_step("synthesis", "weight", 2e-3) == 2.0**-8  # halfway between -9 and -8, up
    assert base_step("ifce", "bias", 2e-2) == 2.0**-4  # -4.5 rounds up
    assert base_step("arm", "weight", 1.0) == 2.0**-6  # clamped
    assert base_step("arm", "weight", 1e-6) == 2.0**-8
    s = steps(LMBDA, 1, ("arm", "synthesis"))
    assert set(s) == {"arm", "synthesis"}
    assert s["arm"]["weight"] == 2.0**-5 and s["synthesis"]["bias"] == 2.0**-6


@pytest.fixture
def restore_patches():
    """Undo the class patches and module settings of the three patches after the test."""
    from overfitted.coolchic import delta_arm_patch, import_coolchic, nn_qat_patch, syn_l1_patch

    import_coolchic()
    from coolchic.component import video
    from coolchic.component.core import arm as armmod
    from coolchic.component.core import coolchic as ccmod
    from coolchic.component.core import synthesis as synmod

    classes = {
        video: ["train", "quantize_model", "_qat_patched"],
        armmod.ArmLinear: ["__init__", "forward", "_delta_patched", "_qat_patched"],
        synmod.SynthesisConv2d: ["forward", "_syn_l1_patched", "_qat_patched"],
        ccmod.CoolChicEncoder: [
            "__init__",
            "reinitialize_parameters",
            "_delta_arm_patched",
            "_syn_l1_patched",
            "_qat_patched",
        ],
    }
    saved = {c: {n: vars(c)[n] for n in ns if n in vars(c)} for c, ns in classes.items()}
    globs = (nn_qat_patch._CFG, delta_arm_patch._SHARED, syn_l1_patch._CFG)
    noise_on, mode = nn_qat_patch._NOISE_ON, nn_qat_patch._MODE
    yield
    nn_qat_patch._NOISE_ON, nn_qat_patch._MODE = noise_on, mode
    for c, names in classes.items():
        for n in names:
            if n in saved[c]:
                setattr(c, n, saved[c][n])
            elif n in vars(c):
                delattr(c, n)
    nn_qat_patch._CFG, delta_arm_patch._SHARED, syn_l1_patch._CFG = globs


def _encoder():
    from coolchic.component.frame import load_frame_encoder

    fe = load_frame_encoder(str(STATE / "0000-frame_encoder.pt"))  # built after the patches
    fe.to_device("cpu")
    return fe.coolchic_enc["residue"]


def _sum_grads(f, m, x):
    """Gradients of sum(f(x)): for a linear layer they do not depend on the noise."""
    m.weight.grad, m.bias.grad = None, None
    f(x).sum().backward()
    return m.weight.grad.clone(), m.bias.grad.clone()


@needs_state
def test_noise_in_training_forwards_only(restore_patches):
    from coolchic.component.core.synthesis import SynthesisConv2d

    from overfitted.coolchic import nn_qat_patch
    from overfitted.coolchic.delta_arm_patch import _layers

    q = nn_qat_patch.enable(LMBDA, shift=1)
    cc = _encoder()
    for layer, name in _layers(cc):
        module = "ifce" if name.startswith("ifce.") else "arm"
        assert layer.qat_q_w == q[module]["weight"] and layer.qat_q_b == q[module]["bias"]
    convs = [m for m in cc.synthesis.modules() if isinstance(m, SynthesisConv2d)]
    assert cc.synthesis.output_transform.qat_q_w == 0.0  # fixed, not trained
    assert all(m.qat_q_w == q["synthesis"]["weight"] for m in convs if m.weight.requires_grad)

    torch.manual_seed(0)
    lin = _layers(cc)[0][0]
    eye = torch.eye(lin.weight.shape[1])
    clean = F.linear(eye, lin.weight, lin.bias).detach()
    clean = clean + eye if lin.residual else clean
    with torch.no_grad():
        assert torch.equal(lin(eye), clean)
    y1, y2 = lin(eye).detach(), lin(eye).detach()
    bound = (q["arm"]["weight"] + q["arm"]["bias"]) / 2
    for y in (y1, y2):
        assert 0 < (y - clean).abs().max() <= bound + 1e-7
    assert not torch.equal(y1, y2)  # fresh noise at every forward
    gw, gb = _sum_grads(lin, lin, eye)
    lin.qat_q_w = lin.qat_q_b = 0.0
    assert torch.equal(lin(eye).detach(), clean)
    rw, rb = _sum_grads(lin, lin, eye)
    assert torch.allclose(gw, rw) and torch.allclose(gb, rb)

    conv = next(m for m in convs if m.weight.requires_grad and m.kernel_size == 3)
    x = torch.randn(1, conv.in_channels, 9, 11)
    with torch.no_grad():
        ref = F.conv2d(F.pad(x, (conv.pad,) * 4, mode="replicate"), conv.weight, conv.bias)
        ref = ref + x if conv.residual else ref
        assert torch.equal(conv(x), ref)
    assert not torch.equal(conv(x).detach(), ref)


@needs_state
@pytest.mark.parametrize("qat_first", [True, False])
def test_l1_and_noise_together_in_any_order(restore_patches, qat_first):
    from coolchic.component.core.arm import ArmLinear
    from coolchic.component.core.synthesis import SynthesisConv2d

    from overfitted.coolchic import delta_arm_patch, nn_qat_patch, syn_l1_patch
    from overfitted.coolchic.delta_arm_patch import _layers

    if qat_first:
        nn_qat_patch.enable(LMBDA, shift=0)
    delta_arm_patch.enable(None, l1_bits=16.0, lmbda=LMBDA)
    syn_l1_patch.enable(16.0, LMBDA)
    if not qat_first:
        nn_qat_patch.enable(LMBDA, shift=0)
    assert ArmLinear.forward is nn_qat_patch.lin_forward
    assert SynthesisConv2d.forward is nn_qat_patch.conv_forward
    cc = _encoder()
    h, w = cc.param.img_size
    mu = LMBDA * 16.0 / (h * w)
    lin = _layers(cc)[1][0]
    assert lin.l1_mu == pytest.approx(mu) and lin.qat_q_w > 0
    assert torch.count_nonzero(lin.w_s) == 0  # no shared ARM: buffers stay zero

    eye = torch.eye(lin.weight.shape[1])
    gw, gb = _sum_grads(lin, lin, eye)
    w0 = lin.weight.detach().clone().requires_grad_(True)
    b0 = lin.bias.detach().clone().requires_grad_(True)
    y = F.linear(eye, w0, b0)
    (y + eye if lin.residual else y).sum().backward()
    assert torch.allclose(gw, w0.grad + mu * torch.sign(w0.detach()), atol=1e-6)
    assert torch.allclose(gb, b0.grad + mu * torch.sign(b0.detach()), atol=1e-6)

    conv = next(
        m
        for m in cc.synthesis.modules()
        if isinstance(m, SynthesisConv2d) and m.weight.requires_grad
    )
    assert conv.l1_mu == pytest.approx(mu) and conv.qat_q_w > 0


@needs_state
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_compiled_noise_is_fresh_and_gradients_exact(restore_patches):
    from overfitted.coolchic import delta_arm_patch, nn_qat_patch
    from overfitted.coolchic.delta_arm_patch import _layers

    nn_qat_patch.enable(LMBDA, shift=2)
    delta_arm_patch.enable(None, l1_bits=16.0, lmbda=LMBDA)
    cc = _encoder()
    h, w = cc.param.img_size
    mu = LMBDA * 16.0 / (h * w)
    lin = copy.deepcopy(_layers(cc)[0][0]).cuda()
    eye = torch.eye(lin.weight.shape[1], device="cuda")
    w0 = lin.weight.detach().clone().requires_grad_(True)
    b0 = lin.bias.detach().clone().requires_grad_(True)
    y = F.linear(eye, w0, b0)
    (y + eye if lin.residual else y).sum().backward()
    rw = w0.grad + mu * torch.sign(w0.detach())
    rb = b0.grad + mu * torch.sign(b0.detach())
    with torch.no_grad():
        clean = lin(eye).clone()
    compiled = torch.compile(lin, dynamic=False, mode="reduce-overhead", fullgraph=True)
    outs = []
    for _ in range(4):
        gw, gb = _sum_grads(compiled, lin, eye)
        assert torch.allclose(gw, rw, atol=1e-5) and torch.allclose(gb, rb, atol=1e-5)
        outs.append(compiled(eye).detach().clone())
    bound = (lin.qat_q_w + lin.qat_q_b) / 2
    for a, b in zip(outs, outs[1:], strict=False):
        assert not torch.equal(a, b)
    assert all(0 < (o - clean).abs().max() <= bound + 1e-6 for o in outs)
    with torch.no_grad():
        assert torch.allclose(compiled(eye), clean)


@needs_state
def test_noise_switches_on_at_a_main_phase_and_off_for_quantization(restore_patches):
    from coolchic.component import video

    from overfitted.coolchic import nn_qat_patch
    from overfitted.coolchic.delta_arm_patch import _layers

    seen = []
    video.train = lambda **kw: seen.append(("train", nn_qat_patch._NOISE_ON))
    video.quantize_model = lambda **kw: seen.append(("quantize", nn_qat_patch._NOISE_ON))
    nn_qat_patch.enable(LMBDA, shift=0, from_phase=1)
    assert not nn_qat_patch._NOISE_ON  # warm-up
    cc = _encoder()
    lin = _layers(cc)[0][0]
    eye = torch.eye(lin.weight.shape[1])
    with torch.no_grad():
        clean = lin(eye).clone()
    assert torch.equal(lin(eye).detach(), clean)
    video.train()  # main phase 0
    assert torch.equal(lin(eye).detach(), clean)
    video.train()  # main phase 1
    assert not torch.equal(lin(eye).detach(), clean)
    with torch.no_grad():
        assert torch.equal(lin(eye), clean)  # noise: training forwards only
    video.quantize_model()
    assert seen == [("train", False), ("train", True), ("quantize", False)]
    assert torch.equal(lin(eye).detach(), clean)

    seen.clear()
    nn_qat_patch.enable(LMBDA, shift=2, mode="ste")  # from the warm-up on
    nn_qat_patch._set_steps(cc)  # 2^-4: the state's ARM weights are on a 2^-5 grid
    assert nn_qat_patch._NOISE_ON
    with torch.no_grad():
        assert not torch.equal(lin(eye), clean)  # rounding: validation forwards too
    video.train()
    video.quantize_model()
    assert seen == [("train", True), ("quantize", False)]
    with torch.no_grad():
        assert torch.equal(lin(eye), clean)


@needs_state
def test_ste_rounds_to_the_step_and_passes_the_gradient(restore_patches):
    from overfitted.coolchic import nn_qat_patch
    from overfitted.coolchic.delta_arm_patch import _layers

    with pytest.raises(ValueError):
        nn_qat_patch.enable(LMBDA, shift=1, mode="soft")
    q = nn_qat_patch.enable(LMBDA, shift=1, mode="ste")
    cc = _encoder()
    lin = _layers(cc)[0][0]
    eye = torch.eye(lin.weight.shape[1])
    qw, qb = q["arm"]["weight"], q["arm"]["bias"]
    ref = F.linear(eye, torch.round(lin.weight / qw) * qw, torch.round(lin.bias / qb) * qb)
    ref = ref + eye if lin.residual else ref
    assert torch.allclose(lin(eye).detach(), ref.detach(), atol=1e-6)
    assert torch.equal(lin(eye).detach(), lin(eye).detach())  # deterministic
    gw, gb = _sum_grads(lin, lin, eye)
    lin.qat_q_w = lin.qat_q_b = 0.0
    rw, rb = _sum_grads(lin, lin, eye)
    assert torch.allclose(gw, rw) and torch.allclose(gb, rb)  # straight through
