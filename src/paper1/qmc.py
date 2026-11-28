"""Small deterministic Halton implementation used when SciPy is unavailable."""

from __future__ import annotations

import numpy as np


_PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)


def _radical_inverse(index: int, base: int) -> float:
    inverse = 1.0 / base
    factor = inverse
    value = 0.0
    while index:
        index, digit = divmod(index, base)
        value += digit * factor
        factor *= inverse
    return value


def halton(n: int, dimension: int, *, skip: int = 0) -> np.ndarray:
    """Return ``n`` points from a Halton sequence in ``[0, 1)^dimension``."""

    if n < 1:
        raise ValueError("n must be positive")
    if dimension < 1 or dimension > len(_PRIMES):
        raise ValueError(f"dimension must be in [1, {len(_PRIMES)}]")
    result = np.empty((n, dimension), dtype=float)
    for row, index in enumerate(range(skip + 1, skip + n + 1)):
        for column, base in enumerate(_PRIMES[:dimension]):
            result[row, column] = _radical_inverse(index, base)
    return result


def scale_unit(value: float, lower: float, upper: float) -> float:
    return lower + value * (upper - lower)

