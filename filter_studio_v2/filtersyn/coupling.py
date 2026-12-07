"""Coupling-matrix synthesis: prototype -> bandpass couplings.

Outputs the physical quantities a cavity / waveguide designer needs:
- inter-resonator coupling coefficients kappa[i, i+1] = FBW / sqrt(g_i g_{i+1})
- normalized couplings kappa / FBW = 1 / sqrt(g_i g_{i+1})
- external quality factors Qe1 = g0 g1 / FBW, Qe2 = gN g_{N+1} / FBW
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .prototype import Prototype, chebyshev_prototype


@dataclass(frozen=True)
class FilterSpec:
    """Bandpass filter specification."""

    order: int
    ripple_db: float
    f0: float        # center frequency, Hz
    bandwidth: float # passband bandwidth, Hz

    @property
    def fbw(self) -> float:
        """Fractional bandwidth."""
        return self.bandwidth / self.f0


@dataclass
class Synthesis:
    """Result of bandpass synthesis."""

    spec: FilterSpec
    prototype: Prototype
    g: tuple                 # g[0..order+1]
    kappa: np.ndarray        # order x order, physical inter-resonator couplings
    kappa_normalized: np.ndarray  # kappa / FBW
    qe1: float               # external Q, input
    qe2: float               # external Q, output


def synthesize(spec: FilterSpec) -> Synthesis:
    """Synthesize a direct-topology (tridiagonal) coupling matrix."""
    proto = chebyshev_prototype(spec.order, spec.ripple_db)
    g = proto.g
    n = spec.order
    fbw = spec.fbw

    kappa = np.zeros((n, n))
    for i in range(1, n):
        kappa[i - 1, i] = kappa[i, i - 1] = fbw / math.sqrt(g[i] * g[i + 1])

    qe1 = g[0] * g[1] / fbw
    qe2 = g[n] * g[n + 1] / fbw

    return Synthesis(
        spec=spec,
        prototype=proto,
        g=g,
        kappa=kappa,
        kappa_normalized=kappa / fbw,
        qe1=qe1,
        qe2=qe2,
    )
