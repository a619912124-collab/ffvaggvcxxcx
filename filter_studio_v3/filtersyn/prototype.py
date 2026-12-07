"""Chebyshev low-pass prototype element values (g-values).

References:
- Matthaei, Young, Jones, "Microwave Filters, Impedance-Matching
  Networks, and Coupling Structures"
- Cameron, "Microwave Filters for Communication Systems"
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Prototype:
    """Low-pass prototype g-values, g[0]..g[order+1]."""

    order: int
    ripple_db: float
    epsilon: float
    g: tuple


def ripple_to_epsilon(ripple_db: float) -> float:
    """Convert passband ripple (dB) to the Chebyshev epsilon factor."""
    if ripple_db <= 0:
        raise ValueError("ripple_db must be > 0")
    return math.sqrt(10.0 ** (ripple_db / 10.0) - 1.0)


def chebyshev_prototype(order: int, ripple_db: float) -> Prototype:
    """g-values of a doubly-terminated Chebyshev low-pass prototype.

    Odd order  -> equal terminations (g[order+1] = 1).
    Even order -> unequal terminations,
    g[order+1] = (sqrt(1 + eps^2) + eps)^2, derived from the DC
    reflection coefficient of the even-order Chebyshev response
    (T_n(0) = +/-1 for even n, so |S11(0)|^2 = eps^2/(1+eps^2)).
    """
    if order < 1:
        raise ValueError("order must be >= 1")
    eps = ripple_to_epsilon(ripple_db)
    eta = math.sinh(math.asinh(1.0 / eps) / order)
    a = [math.sin((2 * k - 1) * math.pi / (2 * order)) for k in range(1, order + 1)]
    g = [1.0]
    g.append(2.0 * a[0] / eta)
    for k in range(2, order + 1):
        b_prev = eta ** 2 + math.sin((k - 1) * math.pi / order) ** 2
        g.append(4.0 * a[k - 1] * a[k - 2] / (b_prev * g[k - 1]))
    if order % 2 == 1:
        g.append(1.0)
    else:
        g.append((math.sqrt(1.0 + eps ** 2) + eps) ** 2)
    return Prototype(order, ripple_db, eps, tuple(g))
