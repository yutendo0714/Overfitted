"""coolchic.nn_rate: the code length of Cool-chic's own exp-Golomb writer, and the network bits of a
real bitstream (E0048)."""

import pytest
import torch

from overfitted.coolchic import import_coolchic
from overfitted.coolchic.nn_rate import expgolomb_bits, true_nn_bits
from overfitted.paths import PROJECT_ROOT

STATE = PROJECT_ROOT / "outputs/E0001/kodak/kodim23/lmbda-0.02"


@pytest.mark.parametrize("k", [0, 1, 2, 3, 5, 8])
def test_expgolomb_bits_match_coolchic_writer(k):
    import_coolchic()
    from coolchic.bitstream.neuralnet.expgolomb import encode_exp_golomb

    torch.manual_seed(k)
    n = torch.cat([torch.arange(-40, 41), torch.randint(-3000, 3000, (200,))])
    ours = expgolomb_bits(n, k)
    for v, b in zip(n.tolist(), ours.tolist(), strict=True):
        msg, pad = encode_exp_golomb([v], [k])
        assert b == 8 * len(msg) - pad, (v, k)
    assert int(ours[n == 0][0]) == k + 1  # Cool-chic's estimate counts k for a zero


@pytest.mark.skipif(not (STATE / "bitstream.cool").exists(), reason="E0001 state not available")
def test_true_nn_bits_match_the_bitstream():
    from overfitted.coolchic.state import _read_bitstream

    import_coolchic()
    bits = true_nn_bits(STATE)
    _, header, _, n_nn, _ = _read_bitstream(STATE / "bitstream.cool")
    # all the parameters are one exp-Golomb message, padded once to whole bytes
    assert bits["total"] + header.get_value("nn_n_bit_pad") == 8 * n_nn
    assert bits["params"] == 1881  # HOP: ARM 924, IFCE 162, synthesis 735, upsampling 60
    assert set(bits) >= {"arm", "ifce", "synthesis", "upsampling", "total", "zeros", "params"}
