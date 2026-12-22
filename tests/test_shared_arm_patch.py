"""The shared ARM (scripts/arm/shared_arm.py) loaded into Cool-chic's ARM and IFCE by
coolchic.shared_arm_patch gives the same bits as the shared model itself (E0045)."""

import sys

import pytest
import torch

from overfitted.paths import PROJECT_ROOT

STATE = PROJECT_ROOT / "outputs/E0001/kodak/kodim01/lmbda-0.001"
pytestmark = pytest.mark.skipif(
    not (STATE / "0000-frame_encoder.pt").exists(), reason="E0001 state not available"
)


def test_shared_arm_loaded_into_coolchic_gives_the_same_bits():
    sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "arm"))
    from shared_arm import SharedArm, arm_inputs, bits_of

    from overfitted.coolchic import import_coolchic, shared_arm_patch

    import_coolchic()
    from coolchic.component.frame import load_frame_encoder

    d = arm_inputs(str(STATE))
    torch.manual_seed(0)
    m = SharedArm(d["n_ctx"], d["n_ifce_in"], d["ifce_out"], 20, 2, d["n_grids"], False)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.05 * torch.randn_like(p))
    ifce_grids = [g for g, c in enumerate(d["n_ifce_in"]) if c > 0]
    shared_arm_patch._SHARED = {"state_dict": m.state_dict(), "ifce_grids": ifce_grids}
    fe = load_frame_encoder(str(STATE / "0000-frame_encoder.pt"))
    fe.set_to_eval()
    fe.to_device("cpu")
    cc = fe.coolchic_enc["residue"]
    shared_arm_patch._load_into(cc)
    assert not any(p.requires_grad for p in cc.arm.parameters())
    latents = cc.get_quantize_latent(
        quantizer_noise_type="none", quantizer_type="hardround", AC_MAX_VAL=64
    )
    with torch.no_grad():
        cc_bits, _, _ = cc.get_rate_latent(latents)
    ours = bits_of(m, d, "cpu")
    # float32: a few symbols far in the tail differ by < 1e-3 bit
    assert torch.allclose(cc_bits.float(), ours, atol=1e-3)
    assert abs(float(cc_bits.sum()) / float(ours.sum()) - 1) < 1e-6
    shared_arm_patch._SHARED = None


def test_quantize_and_rdoq_leave_the_shared_arm_alone():
    """quantize_model / rdoq_model run without arm and ifce in modules_to_send; afterwards the ARM
    still equals the (finely quantized) shared weights and carries the finest q-steps."""
    sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "arm"))
    from shared_arm import SharedArm, arm_inputs

    from overfitted.coolchic import import_coolchic, shared_arm_patch

    import_coolchic()
    from coolchic.component.frame import load_frame_encoder

    d = arm_inputs(str(STATE))
    torch.manual_seed(1)
    m = SharedArm(d["n_ctx"], d["n_ifce_in"], d["ifce_out"], 20, 2, d["n_grids"], False)
    ifce_grids = [g for g, c in enumerate(d["n_ifce_in"]) if c > 0]
    sd = shared_arm_patch._quantize_state(m.state_dict())
    for k, v in sd.items():
        step = 2.0**-16 if k.endswith("bias") else 2.0**-8
        assert torch.equal(torch.round(v / step) * step, v)
    shared_arm_patch._SHARED = {"state_dict": sd, "ifce_grids": ifce_grids}
    fe = load_frame_encoder(str(STATE / "0000-frame_encoder.pt"))
    fe.to_device("cpu")
    cc = fe.coolchic_enc["residue"]
    shared_arm_patch._load_into(cc)
    assert shared_arm_patch.check_shared(cc) == 0.0
    sent = list(cc.modules_to_send)

    seen = []

    def fake_rdoq(frame_encoder):
        c = frame_encoder.coolchic_enc["residue"]
        seen.append(list(c.modules_to_send))
        with torch.no_grad():  # what RDOQ would do to every module it is given
            for name in c.modules_to_send:
                for p in getattr(c, name).parameters():
                    p.add_(0.5)
        return frame_encoder

    shared_arm_patch._without_shared(fake_rdoq)(fe)
    assert "arm" not in seen[0] and "ifce" not in seen[0]
    assert cc.modules_to_send == sent
    assert shared_arm_patch.check_shared(cc) == 0.0
    assert float(cc.nn_q_step.get_value("arm", "weight")) == 2.0**-8
    assert float(cc.nn_q_step.get_value("ifce", "bias")) == 2.0**-16
    assert cc.nn_expgol_cnt.get_value("arm", "weight") is not None

    def moves_arm(frame_encoder):
        with torch.no_grad():
            frame_encoder.coolchic_enc["residue"].arm.mlp[0].weight.add_(2.0**-8)
        return frame_encoder

    with pytest.raises(RuntimeError, match="moved the shared ARM"):
        shared_arm_patch._without_shared(moves_arm)(fe)
    shared_arm_patch._SHARED = None
