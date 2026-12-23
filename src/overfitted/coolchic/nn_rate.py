"""The network rate as Cool-chic's bitstream spends it (E0048).

Cool-chic estimates the rate of the quantized network parameters with
`exp_golomb_nbins`: 2 floor(log2(2|n| / 2^k + 1)) + k + (n != 0) bits for an integer n coded with
an exp-Golomb code of order k. Its bitstream (`bitstream/neuralnet/expgolomb.py`) writes the same
code, which spends k + 1 bits on a zero, where the estimate counts k: the estimate misses one bit
per zero parameter (and is up to two bits high on a few nonzero ones). That is negligible for
Cool-chic's own, dense networks (a few % of zeros) but not for a sparse difference (E0048's L1
leaves 90% of zeros), so the comparisons count the bits of the code itself:

    true_nn_bits(workdir)  ->  {"arm": ..., "ifce": ..., "synthesis": ..., "upsampling": ...,
                                "total": ..., "zeros": ..., "params": ...}

from the quantized parameters, q-steps and exp-Golomb orders saved in 0000-frame_encoder.pt.
"""

from pathlib import Path

import torch

from overfitted.coolchic import import_coolchic


def expgolomb_bits(n: torch.Tensor, k: int) -> torch.Tensor:
    """Code length of the signed integers n with Cool-chic's exp-Golomb code of order k (the sign
    as the least significant bit: 0, 1, -1, 2, -2, ... -> 0, 1, 2, 3, 4, ...)."""
    n = n.round().to(torch.int64)
    x = torch.where(n <= 0, -2 * n, 2 * n - 1) + (2**k - 1)
    # floor(log2(x + 1)) from the binary exponent: exact on every device (CUDA's log2 gives
    # 2.9999999999999996 for 8, which floor turns into 2: two bits short, E0051)
    _, e = torch.frexp((x + 1).double())
    return 2 * (e.to(torch.int64) - 1) + 1 - k


def true_nn_bits(
    workdir: str | Path, cc_name: str = "residue", modules: tuple[str, ...] | None = None
) -> dict:
    """Bits of the sent modules (default: the frame encoder's modules_to_send; a frozen shared
    ARM that is not sent must be left out by naming the modules)."""
    import_coolchic()
    from coolchic.component.frame import load_frame_encoder

    fe = load_frame_encoder(str(Path(workdir) / "0000-frame_encoder.pt"))
    cc = fe.coolchic_enc[cc_name]
    out = {"zeros": 0, "params": 0}
    total = 0
    for module in modules or cc.modules_to_send:
        bits = 0
        for kind in ("weight", "bias"):
            q = cc.nn_q_step.get_value(module, kind)
            k = cc.nn_expgol_cnt.get_value(module, kind)
            # as the bitstream gathers them (bitstream/neuralnet/neuralnet.py)
            ps = list(getattr(cc, module).get_param(which=kind).values())
            if not ps or q is None or k is None:
                continue
            n = torch.cat([p.detach().flatten() for p in ps]) / float(q)
            bits += int(expgolomb_bits(n, int(k)).sum())
            out["zeros"] += int((n.round() == 0).sum())
            out["params"] += n.numel()
        out[module] = bits
        total += bits
    out["total"] = total
    return out
