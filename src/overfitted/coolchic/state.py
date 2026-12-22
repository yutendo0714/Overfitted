"""Read a finished Cool-chic encode back as analysable tensors.

`extract_state(workdir)` loads `0000-frame_encoder.pt` and `bitstream.cool` from a cc_encode.py
workdir and returns, for every latent grid, the quantized symbols and the probability model the
codec uses for them:

* the floating-point ARM (mu, scale), i.e. what Cool-chic's encoder uses to estimate the rate
  (`rate_float` reproduces `latent_bpp` of results_encoder.tsv), and
* the fixed-point ARM actually used by the range coder (mu, scale after the 1/256 tables),
  computed in one batch per grid: every causal context value is already decoded when the
  wavefront decoder reaches a symbol, so the batch gives exactly the bitstream's parameters.

Grids are listed in Cool-chic's order (index 0 = finest). Decoding goes from the last index to 0;
within a grid it follows the wavefront order step(y, x) = x + 10 y (see `wavefront_step`).
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor

from . import import_coolchic

AC_MAX_VAL = 64  # symbols are clamped to [-64, 63] before entropy coding
WAVEFRONT_PERIOD = 10  # ARM mask size (9) + 1


@dataclass
class GridState:
    index: int  # Cool-chic grid index, 0 = finest
    downsampling: int  # log2 of the downsampling factor w.r.t. the image
    is_hyper: bool  # hyperlatent: entropy-model only, not fed to the synthesis
    y: Tensor  # [H, W] int64 quantized symbols
    mu: Tensor  # [H, W] float ARM expectation
    scale: Tensor  # [H, W] float ARM Laplace scale b
    mu_fp: Tensor  # [H, W] fixed-point ARM expectation (as coded)
    scale_fp: Tensor  # [H, W] fixed-point ARM scale (as coded)
    rate_float: Tensor  # [H, W] bits, Cool-chic estimate (Laplace bin, p >= 2^-16)
    rate_fp: Tensor  # [H, W] bits, same formula with the fixed-point parameters

    @property
    def shape(self) -> tuple[int, int]:
        return tuple(self.y.shape)

    @property
    def name(self) -> str:
        return f"{'h' if self.is_hyper else 'y'}{self.downsampling}"


@dataclass
class CoolchicState:
    workdir: Path
    img_size: tuple[int, int]
    n_pixels: int
    grids: list[GridState]
    bytes_total: int  # bitstream.cool size
    bytes_nn: int  # neural-network parameters
    bytes_latent: int  # range-coded latents
    bytes_header: int  # everything else (video/frame/cool-chic headers)
    nn_q_step: dict = field(default_factory=dict)

    @property
    def decoding_order(self) -> list[GridState]:
        return sorted(self.grids, key=lambda g: -g.index)

    def latent_bits(self, which: str = "float") -> float:
        return float(sum(getattr(g, f"rate_{which}").sum() for g in self.grids))


def wavefront_step(h: int, w: int) -> Tensor:
    """[H, W] decoding step of each symbol inside a grid (symbols with equal step are parallel)."""
    if w <= WAVEFRONT_PERIOD - 1:  # narrow grids are coded in raster order
        return torch.arange(h * w).view(h, w)
    return torch.arange(w).view(1, w) + WAVEFRONT_PERIOD * torch.arange(h).view(h, 1)


def laplace_bin_prob(t: Tensor, mu: Tensor, scale: Tensor) -> Tensor:
    """P(t) of a Laplace(mu, scale) integrated over [t - 0.5, t + 0.5] (no clamping)."""

    def cdf(x):
        s = x - mu
        return 0.5 - 0.5 * s.sign() * torch.expm1(-s.abs() / scale)

    return cdf(t + 0.5) - cdf(t - 0.5)


def coolchic_rate_bits(t: Tensor, mu: Tensor, scale: Tensor) -> Tensor:
    """Cool-chic's rate estimate: -log2 of the Laplace bin probability, floored at 2^-16."""
    return -torch.log2(torch.clamp_min(laplace_bin_prob(t, mu, scale), 2**-16))


def _read_bitstream(path: Path):
    from coolchic.bitstream.header.header import CoolChicHeader, FrameHeader, VideoHeader

    raw = path.read_bytes()
    rest = VideoHeader().read_header(raw)
    rest = FrameHeader().read_header(rest)
    cc_header = CoolChicHeader()
    rest = cc_header.read_header(rest)
    n_nn = cc_header.get_value("nn_n_bytes")
    n_lat = cc_header.get_value("n_bytes_latent")
    bytes_nn = rest[:n_nn]
    return raw, cc_header, bytes_nn, n_nn, n_lat


def _fixed_point_params(cc_header, bytes_nn: bytes):
    """Decode the NN from the bitstream and return the fixed-point ARM / IFCE parameters."""
    from coolchic.bitstream.component.armint import arm_to_fixed_point_param
    from coolchic.bitstream.neuralnet.neuralnet import decode_network
    from coolchic.component.core.coolchic import (
        instantiate_arm_from_cc_param,
        instantiate_ifce_from_cc_param,
        instantiate_syn_from_cc_param,
        instantiate_ups_from_cc_param,
    )

    param = cc_header.get_coolchic_parameter()
    descriptors = {
        k: cc_header.get_value(k)
        for k in ["nn_expgol_cnt", "nn_n_bytes", "nn_q_step", "nn_n_bit_pad"]
    }
    modules, _ = decode_network(
        bytes_nn,
        descriptors,
        instantiate_arm_from_cc_param(param),
        instantiate_ups_from_cc_param(param),
        instantiate_syn_from_cc_param(param),
        instantiate_ifce_from_cc_param(param),
    )
    q_step = cc_header.get_value("nn_q_step")
    arm_fp = arm_to_fixed_point_param(
        modules.get("arm"),
        q_step.arm,
        n_inter_ft_ctx=param.output_feature_ifce,
        subtract_last_layer=True,
    )
    ifce = modules.get("ifce")
    ifce_fp = {}
    if ifce is not None:
        for grid_idx, arm_idx in ifce.index_to_arm.items():
            ifce_fp[grid_idx] = arm_to_fixed_point_param(
                ifce.arms[arm_idx],
                q_step.ifce,
                subtract_last_layer=False,
                n_inter_ft_ctx=0,
                no_residual_layer=True,
            )
    return param, arm_fp, ifce_fp, q_step


@torch.no_grad()
def _fixed_point_mu_scale(param, arm_fp, ifce_fp, latents_int: list[Tensor]):
    """Bitstream-exact (mu, scale) for every symbol of every grid, one batch per grid."""
    from coolchic.bitstream.component.armint import MU_LOG_SCALE_MIN_FIXED_POINT, fixed_point_arm
    from coolchic.bitstream.component.constants import (
        FIXED_POINT_DTYPE,
        N_FRAC_BIT_INTER_FT_CTX,
        N_FRAC_BIT_MU_SCALE,
        N_POSSIBLE_MU,
        PATH_MU_SCALE_TABLE,
        WEIGHT_SHIFT,
    )
    from coolchic.component.core.arm import (
        _get_mask_size_ctx,
        _get_neighbor,
        _get_non_zero_pixel_ctx_index,
    )
    from coolchic.component.core.upsampling import fixed_upsampling

    table = np.load(PATH_MU_SCALE_TABLE).astype(np.float32)
    all_mu, all_scale = table[:N_POSSIBLE_MU], table[N_POSSIBLE_MU:]
    mask_size = _get_mask_size_ctx()
    ctx_idx = _get_non_zero_pixel_ctx_index(param.spatial_context_arm)

    out = {}
    coded: list[Tensor] = []  # already decoded grids, finest first (like Cool-chic)
    for idx in range(param.n_latent_grids - 1, -1, -1):
        h, w = param.size_per_latent[idx][-2:]
        y = latents_int[idx].view(1, 1, h, w).to(FIXED_POINT_DTYPE)
        # spatial context, zero padded (same values the wavefront decoder sees)
        spatial = _get_neighbor(y.float(), ctx_idx, mask_size).view(h * w, -1)
        context = spatial.round().to(FIXED_POINT_DTYPE)
        if param.flag_ifce:
            if param.input_features_ifce[idx] == 0 or not coded:
                inter = torch.zeros((h * w, param.output_feature_ifce), dtype=FIXED_POINT_DTYPE)
            else:
                ups, _ = fixed_upsampling(coded, mode="nearest")
                ups = ups.to(FIXED_POINT_DTYPE)
                hu, wu = ups.shape[-2:]
                w_i, b_i, ws_i, bs_i = ifce_fp[idx]
                feat = fixed_point_arm(
                    rearrange(ups, "1 c h w -> (h w) c"),
                    w_i,
                    b_i,
                    ws_i,
                    bs_i,
                    output_shift=2 * WEIGHT_SHIFT - N_FRAC_BIT_INTER_FT_CTX,
                )
                feat = rearrange(feat, "(h w) c -> 1 c h w", h=hu, w=wu)
                feat = F.interpolate(feat.float(), scale_factor=2, mode="nearest")
                feat = feat.to(FIXED_POINT_DTYPE)[:, :, :h, :w]
                inter = rearrange(feat, "1 c h w -> (h w) c")
            context = torch.cat((context, inter), dim=1)
        w_a, b_a, ws_a, bs_a = arm_fp
        mu_scale = fixed_point_arm(
            context, w_a, b_a, ws_a, bs_a, output_shift=2 * WEIGHT_SHIFT - N_FRAC_BIT_MU_SCALE
        )
        idx_ms = (mu_scale - MU_LOG_SCALE_MIN_FIXED_POINT).numpy()
        mu = torch.from_numpy(all_mu.take(idx_ms[:, 0], mode="clip")).view(h, w)
        scale = torch.from_numpy(all_scale.take(idx_ms[:, 1], mode="clip")).view(h, w)
        out[idx] = (mu, scale)
        coded.insert(0, y.float())
    return out


@torch.no_grad()
def extract_state(workdir: str | Path, cc_name: str = "residue") -> CoolchicState:
    """Load a finished cc_encode.py workdir (see module docstring)."""
    import_coolchic()
    from coolchic.component.frame import load_frame_encoder

    workdir = Path(workdir)
    fe = load_frame_encoder(str(workdir / "0000-frame_encoder.pt"))
    fe.set_to_eval()
    fe.to_device("cpu")
    cc = fe.coolchic_enc[cc_name]
    p = cc.param

    latents = cc.get_quantize_latent(
        quantizer_noise_type="none", quantizer_type="hardround", AC_MAX_VAL=AC_MAX_VAL
    )
    flat_rate, flat_mu, flat_scale = cc.get_rate_latent(latents)

    raw, cc_header, bytes_nn, n_nn, n_lat = _read_bitstream(workdir / "bitstream.cool")
    fparam, arm_fp, ifce_fp, q_step = _fixed_point_params(cc_header, bytes_nn)
    latents_int = [lat.round().to(torch.int64).view(-1) for lat in latents]
    fp = _fixed_point_mu_scale(fparam, arm_fp, ifce_fp, latents_int)

    grids, cnt = [], 0
    for i, size in enumerate(p.size_per_latent):
        h, w = size[-2:]
        n = h * w
        y = latents_int[i].view(h, w)
        mu_fp, scale_fp = fp[i]
        down = int(round(np.log2(p.img_size[0] / h))) if h else 0
        grids.append(
            GridState(
                index=i,
                downsampling=int(np.ceil(np.log2(p.img_size[0] / h))) if h else down,
                is_hyper=bool(p.flag_is_hyperlatent[i]),
                y=y,
                mu=flat_mu[cnt : cnt + n].view(h, w).clone(),
                scale=flat_scale[cnt : cnt + n].view(h, w).clone(),
                mu_fp=mu_fp,
                scale_fp=scale_fp,
                rate_float=flat_rate[cnt : cnt + n].view(h, w).clone(),
                rate_fp=coolchic_rate_bits(y.float(), mu_fp, scale_fp),
            )
        )
        cnt += n

    return CoolchicState(
        workdir=workdir,
        img_size=tuple(p.img_size),
        n_pixels=int(p.img_size[0] * p.img_size[1]),
        grids=grids,
        bytes_total=len(raw),
        bytes_nn=int(n_nn),
        bytes_latent=int(n_lat),
        bytes_header=len(raw) - int(n_nn) - int(n_lat),
        nn_q_step={k: getattr(q_step, k) for k in vars(q_step)} if q_step else {},
    )
