"""Standard test functions used as external references for active learning.

Four-branch series system
    g = min{3 + 0.1 (x1 - x2)^2 - (x1 + x2)/sqrt(2),
            3 + 0.1 (x1 - x2)^2 + (x1 + x2)/sqrt(2),
            (x1 - x2) + k/sqrt(2),
            (x2 - x1) + k/sqrt(2)},  k = 6,
    the reference benchmark of AK-MCS and the U learning function (Echard,
    Gayton and Lemaire, 2011), originally from Waarts (2000) and
    Schueremans and Van Gemert (2005).  Failure is g <= 0.  Inputs are
    independent normal; we use a standard deviation of 1.5 so that the
    screening prevalence (about 7%) is comparable to the GMB benchmarks.

Borehole function
    f = 2 pi Tu (Hu - Hl) / (ln(r/rw) [1 + 2 L Tu / (ln(r/rw) rw^2 Kw) + Tu/Tl]),
    water flow through a borehole (Harper and Gupta, 1983; Morris, Mitchell
    and Ylvisaker, 1993), with the usual uniform input ranges.  The radius
    rw and the length L are discretised into three levels each, giving nine
    categorical configurations and six continuous inputs, as is common for
    constructing mixed-variable test problems.  Failure is a flow rate above
    a fixed threshold, g = f_crit - f <= 0.
"""

from __future__ import annotations

from math import sqrt

import numpy as np


def normal_ppf(p: np.ndarray) -> np.ndarray:
    """Inverse standard normal CDF (Acklam's rational approximation,
    relative error below 1.2e-9)."""

    p = np.asarray(p, dtype=float)
    if np.any((p <= 0.0) | (p >= 1.0)):
        raise ValueError("p must lie in (0, 1)")
    a = (-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00)
    b = (-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00)
    lo, hi = 0.02425, 1.0 - 0.02425
    out = np.empty_like(p)
    m = p < lo
    q = np.sqrt(-2.0 * np.log(p[m]))
    out[m] = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
             ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    m = p > hi
    q = np.sqrt(-2.0 * np.log(1.0 - p[m]))
    out[m] = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
              ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    m = (p >= lo) & (p <= hi)
    q = p[m] - 0.5
    r = q * q
    out[m] = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
             (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    return out


class FourBranch:
    """Four-branch series system on independent N(0, sd^2) inputs."""

    name = "four_branch"
    configurations = 1
    continuous_dimension = 2

    def __init__(self, k: float = 6.0, input_sd: float = 1.5) -> None:
        self.k = k
        self.sd = input_sd

    def physical(self, unit: np.ndarray, levels: np.ndarray) -> np.ndarray:
        return self.sd * normal_ppf(unit)

    def encode(self, unit: np.ndarray, levels: np.ndarray) -> np.ndarray:
        # GP inputs: physical coordinates mapped from [-6, 6] to [0, 1].
        return self.physical(unit, levels) / 12.0 + 0.5

    def margin(self, unit: np.ndarray, levels: np.ndarray) -> np.ndarray:
        x = self.physical(unit, levels)
        x1, x2 = x[:, 0], x[:, 1]
        s = sqrt(2.0)
        branches = (3.0 + 0.1 * (x1 - x2) ** 2 - (x1 + x2) / s,
                    3.0 + 0.1 * (x1 - x2) ** 2 + (x1 + x2) / s,
                    (x1 - x2) + self.k / s,
                    (x2 - x1) + self.k / s)
        return np.minimum.reduce(branches)


class MixedBorehole:
    """Borehole flow with rw and L as three-level categorical factors."""

    name = "borehole_mixed"
    rw_levels = (0.05, 0.10, 0.15)
    length_levels = (1120.0, 1400.0, 1680.0)
    ranges = {  # continuous inputs, usual uniform ranges
        "r": (100.0, 50000.0), "Tu": (63070.0, 115600.0), "Hu": (990.0, 1110.0),
        "Tl": (63.1, 116.0), "Hl": (700.0, 820.0), "Kw": (9855.0, 12045.0),
    }
    configurations = 9
    continuous_dimension = 6

    def __init__(self, critical_flow: float) -> None:
        self.critical_flow = critical_flow

    def physical(self, unit: np.ndarray, levels: np.ndarray) -> dict[str, np.ndarray]:
        values = {name: lo + unit[:, i] * (hi - lo) for i, (name, (lo, hi)) in enumerate(self.ranges.items())}
        values["rw"] = np.asarray(self.rw_levels)[levels[:, 0]]
        values["L"] = np.asarray(self.length_levels)[levels[:, 1]]
        return values

    def encode(self, unit: np.ndarray, levels: np.ndarray) -> np.ndarray:
        return unit

    def flow(self, unit: np.ndarray, levels: np.ndarray) -> np.ndarray:
        v = self.physical(unit, levels)
        lr = np.log(v["r"] / v["rw"])
        return 2.0 * np.pi * v["Tu"] * (v["Hu"] - v["Hl"]) / (
            lr * (1.0 + 2.0 * v["L"] * v["Tu"] / (lr * v["rw"] ** 2 * v["Kw"]) + v["Tu"] / v["Tl"]))

    def margin(self, unit: np.ndarray, levels: np.ndarray) -> np.ndarray:
        return self.critical_flow - self.flow(unit, levels)


def configuration_levels(benchmark) -> np.ndarray:
    if benchmark.configurations == 1:
        return np.zeros((1, 1), dtype=int)
    return np.asarray([(i, j) for i in range(3) for j in range(3)], dtype=int)
