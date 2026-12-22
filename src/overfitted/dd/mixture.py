"""Probabilities and rates for the ARM + Dynamic Dictionary mixture (proposal §5.1).

    P_mix(t) = (1 - alpha) P_ARM(t) + alpha * sum_k w_k L_bin(t; c_k, s_k)
    L_bin(t; c, s) = F(t + 0.5; c, s) - F(t - 0.5; c, s),  F = Laplace CDF

Rates follow Cool-chic's estimate: bits = -log2 max(P, 2^-16).
"""

import torch
from torch import Tensor

P_MIN = 2.0**-16


def laplace_bin(t: Tensor, mu: Tensor, scale: Tensor) -> Tensor:
    """Laplace(mu, scale) probability mass of the unit bin centred on t (broadcasting)."""

    def cdf(x):
        s = x - mu
        return 0.5 - 0.5 * s.sign() * torch.expm1(-s.abs() / scale)

    return cdf(t + 0.5) - cdf(t - 0.5)


def bits(p: Tensor) -> Tensor:
    return -torch.log2(torch.clamp_min(p, P_MIN))


def normalize(weights: Tensor, valid: Tensor) -> tuple[Tensor, Tensor]:
    """Zero invalid weights and normalise over dim 0. Returns (w, has_any)."""
    w = torch.where(valid, weights, torch.zeros_like(weights))
    total = w.sum(0, keepdim=True)
    has_any = total[0] > 0
    return w / total.clamp_min(1e-30), has_any


def dict_prob(t: Tensor, centers: Tensor, scale: Tensor, w: Tensor) -> Tensor:
    """sum_k w_k L_bin(t; centers_k, scale_k).

    t [N...], centers / w [K, N...], scale broadcastable to centers.
    """
    return (w * laplace_bin(t.unsqueeze(0), centers, scale)).sum(0)


def mix_bits(p_arm: Tensor, p_dict: Tensor, alpha: float | Tensor, has_dict: Tensor) -> Tensor:
    """Bits under (1 - a) P_ARM + a P_dict, with a = alpha where a dictionary exists, else 0."""
    a = torch.where(has_dict, torch.as_tensor(alpha, device=p_arm.device), 0.0)
    return bits((1 - a) * p_arm + a * p_dict)
