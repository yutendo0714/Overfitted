"""Distortion metrics on RGB tensors in [0, 1].

Report quality on the 8-bit reconstruction a decoder would actually output: apply `to_8bit` first.
"""

import torch


def to_8bit(x: torch.Tensor) -> torch.Tensor:
    """Clamp to [0, 1] and round to the 256 levels of an 8-bit image (stays float in [0, 1])."""
    return x.clamp(0, 1).mul(255).round().div(255)


def mse(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.mean((x.float() - y.float()) ** 2)


def psnr(x: torch.Tensor, y: torch.Tensor, max_val: float = 1.0) -> torch.Tensor:
    """PSNR in dB over all elements (one image per call for per-image PSNR)."""
    return 10 * torch.log10(max_val**2 / mse(x, y))


def ms_ssim(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """MS-SSIM (pytorch_msssim, 5 scales, data_range=1) on [N, 3, H, W] tensors."""
    from pytorch_msssim import ms_ssim as _ms_ssim

    return _ms_ssim(x.float(), y.float(), data_range=1.0)
