"""coolchic.delta_codec (E0051): the delta ARM on the sent q-step grid, written and decoded with
the shared ARM, and the exact network rate."""

import sys

import pytest
import torch

from overfitted.paths import PROJECT_ROOT

STATE = PROJECT_ROOT / "outputs/E0001/kodak/kodim01/lmbda-0.001"
pytestmark = pytest.mark.skipif(
    not (STATE / "0000-frame_encoder.pt").exists(), reason="E0001 state not available"
)


@pytest.fixture
def restore_coolchic():
    """delta_codec.install patches Cool-chic's modules: put everything back afterwards."""
    from overfitted.coolchic import delta_arm_patch, delta_codec, import_coolchic

    import_coolchic()
    from coolchic.bitstream.component import coolchic as bcc
    from coolchic.component import video
    from coolchic.component.core import coolchic as ccmod
    from coolchic.nnquant import quantizemodel, rdoq

    saved = [
        (ccmod, "exp_golomb_nbins"),
        (quantizemodel, "exp_golomb_nbins"),
        (rdoq, "exp_golomb_nbins"),
        (quantizemodel, "_quantize_parameters"),
        (video, "quantize_model"),
        (video, "_delta_codec_patched"),
        (bcc, "decode_network"),
        (bcc, "_delta_codec_patched"),
    ]
    values = [(m, a, getattr(m, a, None)) for m, a in saved]
    yield
    for m, a, v in values:
        setattr(m, a, v)
    delta_codec._SHARED = None
    delta_codec._ENC.clear()
    delta_arm_patch._SHARED = None


def _shared_file(tmp_path):
    sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "arm"))
    from shared_arm import SharedArm, arm_inputs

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
    return ck


def _sparse_difference(cc) -> None:
    """Parameters as an L1-trained difference: mostly zero."""
    torch.manual_seed(5)
    with torch.no_grad():
        for module in (cc.arm, cc.ifce):
            for p in module.parameters():
                keep = torch.rand_like(p) < 0.2
                p.copy_(torch.where(keep, 0.1 * torch.randn_like(p), torch.zeros_like(p)))


def _start(tmp_path):
    from coolchic.component.frame import load_frame_encoder

    from overfitted.coolchic import delta_arm_patch, delta_codec

    ck = _shared_file(tmp_path)
    delta_arm_patch.enable(ck)
    fe = load_frame_encoder(str(STATE / "0000-frame_encoder.pt"))
    fe.set_to_eval()
    fe.to_device("cpu")
    cc = fe.coolchic_enc["residue"]
    delta_arm_patch._set_start(cc)
    _sparse_difference(cc)
    delta_codec.install(ck)
    delta_codec._ENC.clear()  # as video.quantize_model does before the search
    delta_codec._ENC.update(delta_codec.module_refs(cc.arm, cc.ifce, delta_codec._SHARED))
    for reg in delta_codec._ENC.values():
        delta_codec._check_start(reg)
    return cc


def _steps(module: str, i: int, j: int | None = None):
    """Entries i (weight) and j (bias, default i) of Cool-chic's q-step table of module."""
    from coolchic.component.core.types import DescriptorNN
    from coolchic.nnquant.quantstep import POSSIBLE_Q_STEP

    tab = POSSIBLE_Q_STEP.get_value(module)
    return DescriptorNN(weight=tab.weight[i], bias=tab.bias[i if j is None else j])


def test_exact_rate_counts_the_zeros(restore_coolchic):
    from coolchic.component.core.coolchic import exp_golomb_nbins

    from overfitted.coolchic.delta_codec import exact_expgolomb_nbins
    from overfitted.coolchic.nn_rate import expgolomb_bits

    torch.manual_seed(0)
    n = torch.randint(-40, 41, (500,)).float()
    for k in (0, 1, 3, 5):
        assert float(exact_expgolomb_nbins(n, k)) == float(expgolomb_bits(n, k).sum())
    sparse = torch.tensor([0.0] * 80 + [1.0] * 10 + [-1.0] * 10)
    # order 0: the estimate is exact on +-1 and misses the one bit of each zero
    assert float(exact_expgolomb_nbins(sparse, 0)) == float(exp_golomb_nbins(sparse, 0)) + 80


def test_quantization_puts_the_shared_weights_on_the_sent_grid(tmp_path, restore_coolchic):
    from coolchic.nnquant import quantizemodel

    from overfitted.coolchic import delta_codec

    cc = _start(tmp_path)
    assert quantizemodel._quantize_parameters is delta_codec._quantize_parameters
    for module, i in (("arm", 2), ("ifce", 4)):
        mod = getattr(cc, module)
        reg = delta_codec._ENC[module]
        d = mod.get_param()
        qs = _steps(module, i)
        out = quantizemodel._quantize_parameters(d, qs)
        assert out is not None and set(out) == set(reg)
        mod.set_param(out)
        for name, (layer, buf, s) in reg.items():
            kind = "weight" if name.endswith("weight") else "bias"
            q = getattr(qs, kind)
            n, n_s = torch.round((s + d[name]) / q), torch.round(s / q)
            assert torch.equal(getattr(layer, buf), n_s * q)
            assert torch.equal(out[name], (n - n_s) * q)
            # the forward's weight: the full weight on the grid, as the decoder computes it
            assert torch.equal(getattr(layer, kind).detach() + getattr(layer, buf), n * q)
        zeros = sum(int((v == 0).sum()) for v in out.values())
        assert zeros > 0.5 * sum(v.numel() for v in out.values())  # the difference stays sparse
    # a module without shared weights is quantized as Cool-chic does
    syn = cc.synthesis.get_param()
    qs = _steps("synthesis", 8, 20)  # 2^-4 for both
    out = quantizemodel._quantize_parameters(syn, qs)
    assert out is not None
    for k, v in syn.items():
        q = qs.weight if k.endswith("weight") else qs.bias
        assert torch.equal(out[k], torch.round(v / q) * q)


def test_bitstream_sends_the_difference_and_decodes_the_full_arm(tmp_path, restore_coolchic):
    from coolchic.bitstream.component import coolchic as bcc
    from coolchic.bitstream.neuralnet.neuralnet import encode_network
    from coolchic.component.core.coolchic import (
        instantiate_arm_from_cc_param,
        instantiate_ifce_from_cc_param,
        instantiate_syn_from_cc_param,
        instantiate_ups_from_cc_param,
    )
    from coolchic.component.core.types import DescriptorNN
    from coolchic.nnquant import quantizemodel

    from overfitted.coolchic import delta_codec

    cc = _start(tmp_path)
    full = {}
    for module, i in (("arm", 2), ("ifce", 4)):
        mod = getattr(cc, module)
        qs = _steps(module, i)
        mod.set_param(quantizemodel._quantize_parameters(mod.get_param(), qs))
        cc.nn_q_step.set_value(qs, module)
        cc.nn_expgol_cnt.set_value(DescriptorNN(weight=0, bias=0), module)
        for name, (layer, buf, _) in delta_codec._ENC[module].items():
            q = qs.weight if name.endswith("weight") else qs.bias
            w = getattr(layer, "weight" if name.endswith("weight") else "bias").detach()
            full[(module, name)] = torch.round((w + getattr(layer, buf)) / q).to(torch.int64)

    data, desc = encode_network(cc)
    _, total_bits = cc.get_network_rate()  # the exact count of what is sent
    assert int(total_bits) + desc["nn_n_bit_pad"] == 8 * len(data)

    p = cc.param
    decoded, _ = bcc.decode_network(
        data,
        desc,
        instantiate_arm_from_cc_param(p),
        instantiate_ups_from_cc_param(p),
        instantiate_syn_from_cc_param(p),
        instantiate_ifce_from_cc_param(p),
    )
    for (module, name), n in full.items():
        got = dict(decoded[module].named_parameters())[name].detach().to(torch.int64)
        assert torch.equal(got, n), (module, name)
    for k, v in cc.synthesis.get_param().items():  # decoded (and dequantized) as usual
        assert torch.allclose(dict(decoded["synthesis"].named_parameters())[k], v)
