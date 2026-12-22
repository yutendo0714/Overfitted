import math

import numpy as np
import pytest
import torch

from overfitted.metrics import bd_psnr, bd_rate, psnr, to_8bit

RATES = np.array([0.1, 0.2, 0.4, 0.8, 1.6])
PSNRS = np.array([28.0, 30.5, 33.0, 35.6, 38.1])


def test_psnr_known_value():
    x = torch.zeros(1, 3, 8, 8)
    assert math.isclose(psnr(x, x + 0.1).item(), 20.0, rel_tol=1e-5)  # mse 0.01


def test_psnr_identical_is_inf():
    x = torch.rand(1, 3, 8, 8)
    assert math.isinf(psnr(x, x).item())


def test_to_8bit_levels():
    y = to_8bit(torch.tensor([-0.5, 0.0, 0.5, 1.0, 1.5]))
    assert torch.allclose(y, torch.tensor([0.0, 0.0, 128 / 255, 1.0, 1.0]))


@pytest.mark.parametrize("method", ["pchip", "cubic"])
def test_bd_rate_same_curve_is_zero(method):
    assert abs(bd_rate(RATES, PSNRS, RATES, PSNRS, method)) < 1e-9


@pytest.mark.parametrize("method", ["pchip", "cubic"])
def test_bd_rate_uniform_saving(method):
    assert math.isclose(bd_rate(RATES, PSNRS, 0.9 * RATES, PSNRS, method), -10.0, rel_tol=1e-9)


@pytest.mark.parametrize("method", ["pchip", "cubic"])
def test_bd_psnr_uniform_gain(method):
    assert math.isclose(bd_psnr(RATES, PSNRS, RATES, PSNRS + 0.5, method), 0.5, rel_tol=1e-9)


def test_bd_rate_rejects_disjoint_curves():
    with pytest.raises(ValueError):
        bd_rate(RATES, PSNRS, RATES, PSNRS + 20)
