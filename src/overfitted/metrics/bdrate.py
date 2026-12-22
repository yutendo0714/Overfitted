"""Bjontegaard delta metrics between two rate-distortion curves.

    bd_rate(r_anchor, q_anchor, r_test, q_test)  -> % rate change of test vs. anchor, equal quality
    bd_psnr(r_anchor, q_anchor, r_test, q_test)  -> quality change (e.g. dB) of test at equal rate

Negative BD-rate means the test codec needs fewer bits. Rates are in any consistent unit (bpp);
quality is PSNR in dB (or any metric where higher is better).

Methods:
  "pchip" (default): piecewise cubic Hermite interpolation, integrated exactly. Matches the
      JVET/AOM CTC spreadsheets and most recent learned-compression papers.
  "cubic": the original VCEG-M33 least-squares cubic polynomial fit.
Both integrate over the overlap of the two curves only.
"""

import numpy as np
from scipy.interpolate import PchipInterpolator

_METHODS = ("pchip", "cubic")


def bd_rate(r_anchor, q_anchor, r_test, q_test, method: str = "pchip") -> float:
    q_a, q_t = np.asarray(q_anchor, float), np.asarray(q_test, float)
    lo, hi = _overlap(q_a, q_t)
    log_r_a = _integral(q_a, np.log(np.asarray(r_anchor, float)), lo, hi, method)
    log_r_t = _integral(q_t, np.log(np.asarray(r_test, float)), lo, hi, method)
    return float((np.exp((log_r_t - log_r_a) / (hi - lo)) - 1.0) * 100.0)


def bd_psnr(r_anchor, q_anchor, r_test, q_test, method: str = "pchip") -> float:
    lr_a, lr_t = np.log(np.asarray(r_anchor, float)), np.log(np.asarray(r_test, float))
    lo, hi = _overlap(lr_a, lr_t)
    q_a = _integral(lr_a, np.asarray(q_anchor, float), lo, hi, method)
    q_t = _integral(lr_t, np.asarray(q_test, float), lo, hi, method)
    return float((q_t - q_a) / (hi - lo))


def _overlap(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    lo, hi = max(a.min(), b.min()), min(a.max(), b.max())
    if hi <= lo:
        raise ValueError("the two curves do not overlap on the integration axis")
    return float(lo), float(hi)


def _integral(x: np.ndarray, y: np.ndarray, lo: float, hi: float, method: str) -> float:
    """Integral over [lo, hi] of the curve y(x) fitted with `method`."""
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, got {method!r}")
    order = np.argsort(x)
    x, y = x[order], y[order]
    if len(x) < 4:
        raise ValueError("need at least 4 rate-distortion points per curve")
    if method == "pchip":
        if np.any(np.diff(x) <= 0):
            raise ValueError("pchip needs strictly increasing values on the integration axis")
        return float(PchipInterpolator(x, y).integrate(lo, hi))
    antiderivative = np.polyint(np.polyfit(x, y, 3))
    return float(np.polyval(antiderivative, hi) - np.polyval(antiderivative, lo))
