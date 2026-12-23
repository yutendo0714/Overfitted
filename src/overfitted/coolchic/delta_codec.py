"""A decodable delta ARM (E0051): the residue ARM + IFCE sent as integers relative to a shared ARM
that the decoder holds, on the q-step grid of the bitstream, and the network rate counted as the
bitstream spends it.

Training is delta_arm_patch's: the ARM's and the IFCE's parameters are the difference d from the
shared weights s (buffers w_s / b_s), optionally with the L1 rate proxy. That patch alone cannot
write a bitstream: Cool-chic's decoder runs the ARM in integer arithmetic on the sent integers
(the weights must be q * n for the sent q-step q), and s + q * round(d / q) is not on that grid.
This module changes what happens after training:

- Quantization (quantizemodel._quantize_parameters, which the q-step search calls for every
  candidate pair of steps and once more for the chosen one): a parameter with a shared weight gets
  n = round((s + d) / q), the integer Cool-chic would send for its own ARM with the full weight
  s + d, and n_s = round(s / q). The layer's buffer becomes q * n_s and its parameter
  q * (n - n_s): the forward computes q * n, the decoder's weight, and everything that reads the
  parameters (the exp-Golomb order search, RDOQ's shifts, the network rate, encode_network) sees
  n - n_s, the integers that are sent.
- Bitstream: decode_network (in encode_decode_coolchic, which both the encoder's latent coding
  and the decoder run) adds n_s = round(s / q) to the decoded ARM / IFCE integers, q from the
  header. The decoder holds the shared ARM file, as it would hold the DD's shared head.
- Rate (exact_rate): Cool-chic's estimate exp_golomb_nbins counts k bits for a zero coded with
  order k, where the bitstream spends k + 1 (and is up to two bits high on some nonzero values,
  nn_rate). With a sparse difference the estimate is far off (E0048: the ARM's bits x3), and it is
  what the q-step / order search minimises. exact_rate replaces it, in the search, RDOQ and the
  network rate, by the code length of the bitstream (nn_rate.expgolomb_bits).

    delta_codec.install("outputs/E0044/fixed-latent/hop.pt")      # encoder: after delta_arm_patch
    delta_codec.install_decoder("outputs/E0044/fixed-latent/hop.pt")  # cc_decode: the same file

install(None, exact_rate=True) only replaces the rate (the control: Cool-chic's own ARM, or the
own-ARM L1 of delta_arm_patch, with the exact rate). For an init_only encode (the parameters are
the ARM itself) there is no reference: the encoder treats the ARM as usual.
"""

from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import torch

from overfitted.coolchic import delta_arm_patch as dap
from overfitted.coolchic import shared_arm_patch as sap
from overfitted.coolchic.nn_rate import expgolomb_bits

_MAX_SENT = 65535  # Cool-chic's limit on |round(param / q)| (quantizemodel._quantize_parameters)
_SHARED: dict[str, torch.Tensor] | None = None  # shared ARM + IFCE (SharedArm names), finest grid
_ENC: dict[str, dict[str, tuple]] = {}  # module -> param name -> (layer, buffer name, shared)


def exact_expgolomb_nbins(symbol: torch.Tensor, count: int = 0) -> torch.Tensor:
    """Drop-in for Cool-chic's exp_golomb_nbins: the bits of its bitstream's code."""
    return expgolomb_bits(symbol, int(count)).sum().to(torch.float32)


def load_shared(path: str | Path) -> dict[str, torch.Tensor]:
    """The shared ARM + IFCE of path as delta_arm_patch puts it in w_s / b_s (finest q-step grid),
    in SharedArm names (hidden.i, out, stab, ifce.k)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck["spec"].get("grid_onehot"):
        raise ValueError(f"{path}: a grid one-hot does not fit Cool-chic's ARM")
    return sap._quantize_state(ck["state_dict"])


def module_refs(arm, ifce, shared: dict[str, torch.Tensor]) -> dict[str, dict[str, tuple]]:
    """module ("arm" / "ifce") -> parameter name (as get_param names it) -> (layer, buffer name,
    shared weight), for the layers of an ARM and an IFCE (delta_arm_patch's layer order)."""
    names = {}
    for module_name, module in (("arm", arm), ("ifce", ifce)):
        if module is not None:
            names.update({id(m): (module_name, n) for n, m in module.named_modules()})
    out: dict[str, dict[str, tuple]] = {"arm": {}, "ifce": {}}
    for layer, sname in dap._layers(SimpleNamespace(arm=arm, ifce=ifce)):
        module_name, prefix = names[id(layer)]
        for kind, buf in (("weight", "w_s"), ("bias", "b_s")):
            s = shared[f"{sname}.{kind}"]
            if tuple(s.shape) != tuple(getattr(layer, kind).shape):
                raise ValueError(f"shared {sname}.{kind} {tuple(s.shape)} does not fit {prefix}")
            out[module_name][f"{prefix}.{kind}"] = (layer, buf, s)
    return out


def _registry_for(names) -> dict[str, tuple] | None:
    keys = set(names)
    for reg in _ENC.values():
        if reg and keys == set(reg):
            return reg
    return None


def _quantize_parameters(fp_param, q_step):
    """quantizemodel._quantize_parameters with the shared weights on the q grid (module doc)."""
    from coolchic.nnquant.quantstep import get_q_step_from_parameter_name

    reg = _registry_for(fp_param.keys())
    q_param = OrderedDict()
    for k, v in fp_param.items():
        q = get_q_step_from_parameter_name(k, q_step)
        if reg is None:
            n = torch.round(v / q)
            if n.numel() != 0 and n.abs().max() > _MAX_SENT:
                return None
            q_param[k] = n * q
            continue
        layer, buf, s = reg[k]
        s = s.to(device=v.device, dtype=v.dtype)
        n = torch.round((s + v) / q)
        n_s = torch.round(s / q)
        if n.numel() != 0 and max(n.abs().max(), (n - n_s).abs().max()) > _MAX_SENT:
            return None
        getattr(layer, buf).copy_(n_s * q)
        q_param[k] = (n - n_s) * q
    return q_param


def _check_start(reg: dict[str, tuple]) -> None:
    """The buffers must hold the shared weights when the quantization starts."""
    for name, (layer, buf, s) in reg.items():
        b = getattr(layer, buf)
        if not torch.equal(b.detach().cpu(), s):
            err = float((b.detach().cpu() - s).abs().max())
            raise RuntimeError(f"{name}: buffer {buf} is not the shared weight (max diff {err})")


def _add_shared_integers(decoded: dict, descriptors: dict) -> None:
    """Add n_s = round(s / q) to the decoded (integer) ARM / IFCE parameters."""
    refs = module_refs(decoded.get("arm"), decoded.get("ifce"), _SHARED)
    q_steps = descriptors["nn_q_step"]
    with torch.no_grad():
        for module_name, reg in refs.items():
            if not reg:
                continue
            params = dict(decoded[module_name].named_parameters())
            for name, (_, _, s) in reg.items():
                kind = "weight" if name.endswith("weight") else "bias"
                q = q_steps.get_value(module_name, kind)
                p = params[name]
                p.add_(torch.round(s / q).to(p.dtype))


def install_decoder(path: str | Path) -> None:
    """decode_network adds the shared integers (the decoder side; install does it too)."""
    global _SHARED
    from coolchic.bitstream.component import coolchic as bcc

    _SHARED = load_shared(path)
    if getattr(bcc, "_delta_codec_patched", False):
        return
    orig = bcc.decode_network

    def decode_network(data_bytes, descriptors, empty_arm, empty_ups, empty_syn, empty_ifce=None):
        decoded, rest = orig(data_bytes, descriptors, empty_arm, empty_ups, empty_syn, empty_ifce)
        _add_shared_integers(decoded, descriptors)
        return decoded, rest

    bcc.decode_network = decode_network
    bcc._delta_codec_patched = True


def _install_exact_rate() -> None:
    from coolchic.component.core import coolchic as ccmod
    from coolchic.nnquant import quantizemodel, rdoq

    for mod in (ccmod, quantizemodel, rdoq):
        mod.exp_golomb_nbins = exact_expgolomb_nbins


def install(path: str | Path | None, exact_rate: bool = True) -> None:
    """Encoder side, after delta_arm_patch.enable(path, ...): quantize and write the ARM + IFCE
    as integers relative to the shared ARM at path (None: no shared ARM, only exact_rate)."""
    if path is None:
        if not exact_rate:
            raise ValueError("no shared ARM and no exact rate: nothing to do")
        _install_exact_rate()
        return
    if dap._SHARED is None or dap._SHARED["state_dict"] is None or dap._SHARED["init_only"]:
        raise ValueError("install(path) needs delta_arm_patch.enable(path) with a difference")
    install_decoder(path)
    for k, v in _SHARED.items():
        if not torch.equal(v, dap._SHARED["state_dict"][k]):
            raise ValueError(f"{path}: {k} differs from delta_arm_patch's shared ARM")
    if exact_rate:
        _install_exact_rate()

    from coolchic.component import video
    from coolchic.nnquant import quantizemodel

    quantizemodel._quantize_parameters = _quantize_parameters
    if getattr(video, "_delta_codec_patched", False):
        return
    orig = video.quantize_model

    def quantize_model(frame_encoder, *args, **kwargs):
        cc = frame_encoder.coolchic_enc["residue"]
        _ENC.clear()
        _ENC.update(module_refs(cc.arm, cc.ifce, _SHARED))
        for reg in _ENC.values():
            _check_start(reg)
        return orig(frame_encoder, *args, **kwargs)

    video.quantize_model = quantize_model
    video._delta_codec_patched = True
