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
