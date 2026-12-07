"""Validate synthesis kernel against the analytic Chebyshev response."""
from __future__ import annotations

import numpy as np
import pytest

from filtersyn.prototype import chebyshev_prototype
from filtersyn.coupling import FilterSpec, synthesize
from filtersyn.response import ideal_s_parameters


def chebyshev_t(n, x):
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    inside = np.abs(x) <= 1
    out[inside] = np.cos(n * np.arccos(x[inside]))
    out[~inside] = np.cosh(n * np.arccosh(np.abs(x[~inside]))) * np.sign(x[~inside])
    return out


def test_g_table_n5_01db():
    p = chebyshev_prototype(5, 0.1)
    expected = [1.1468, 1.3712, 1.9750, 1.3712, 1.1468]
    for got, exp in zip(p.g[1:6], expected):
        assert abs(got - exp) < 2e-4


def test_g_table_n4_01db():
    # even order: unequal termination g5 = 1.3554
    p = chebyshev_prototype(4, 0.1)
    expected = [1.1088, 1.3062, 1.7704, 0.8181]
    for got, exp in zip(p.g[1:5], expected):
        assert abs(got - exp) < 2e-4
    assert abs(p.g[5] - 1.3554) < 2e-4


@pytest.mark.parametrize("order", [2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("ripple_db", [0.01, 0.1, 0.5])
def test_ideal_response_matches_analytic(order, ripple_db):
    spec = FilterSpec(order=order, ripple_db=ripple_db, f0=1e9, bandwidth=100e6)
    syn = synthesize(spec)

    f = np.linspace(0.8e9, 1.2e9, 801)
    s11, s21 = ideal_s_parameters(f, spec.f0, syn.kappa, syn.qe1, syn.qe2)

    eps = syn.prototype.epsilon
    x = f / spec.f0 - spec.f0 / f
    omega = x / spec.fbw
    s21_sq_analytic = 1.0 / (1.0 + eps ** 2 * chebyshev_t(order, omega) ** 2)

    assert np.allclose(np.abs(s21) ** 2, s21_sq_analytic, rtol=1e-6, atol=1e-10)


@pytest.mark.parametrize("order", [2, 3, 4, 5, 6, 7])
def test_lossless_unitary(order):
    spec = FilterSpec(order=order, ripple_db=0.1, f0=1e9, bandwidth=100e6)
    syn = synthesize(spec)
    f = np.linspace(0.7e9, 1.3e9, 601)
    s11, s21 = ideal_s_parameters(f, spec.f0, syn.kappa, syn.qe1, syn.qe2)
    assert np.allclose(np.abs(s11) ** 2 + np.abs(s21) ** 2, 1.0, atol=1e-9)


def test_odd_order_matched_at_center():
    spec = FilterSpec(order=5, ripple_db=0.1, f0=1e9, bandwidth=100e6)
    syn = synthesize(spec)
    f = np.array([spec.f0])
    s11, _ = ideal_s_parameters(f, spec.f0, syn.kappa, syn.qe1, syn.qe2)
    assert abs(s11[0]) < 1e-9


def test_even_order_dc_reflection():
    # T_n(0) = +/-1 for even n -> |S11(f0)| = eps/sqrt(1+eps^2)
    spec = FilterSpec(order=4, ripple_db=0.1, f0=1e9, bandwidth=100e6)
    syn = synthesize(spec)
    f = np.array([spec.f0])
    s11, _ = ideal_s_parameters(f, spec.f0, syn.kappa, syn.qe1, syn.qe2)
    expected = syn.prototype.epsilon / np.sqrt(1 + syn.prototype.epsilon ** 2)
    assert abs(abs(s11[0]) - expected) < 1e-9
