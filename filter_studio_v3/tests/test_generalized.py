"""Validate generalized Chebyshev synthesis pipeline."""
from __future__ import annotations

import time

import numpy as np
import pytest

from filtersyn.generalized import (
    generalized_polynomials,
    synthesize_general,
    cm_response,
    epf_to_y,
    y_to_transversal,
)


def chebyshev_t(n, x):
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    inside = np.abs(x) <= 1
    out[inside] = np.cos(n * np.arccos(x[inside]))
    out[~inside] = np.cosh(n * np.arccosh(np.abs(x[~inside]))) * np.sign(x[~inside])
    return out


@pytest.mark.parametrize("order", [3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("rl_db", [20.0, 22.0, 26.0])
def test_no_zeros_matches_pure_chebyshev(order, rl_db):
    """m=0 generalized pipeline must reproduce the analytic response."""
    p = generalized_polynomials(order, rl_db, ())
    w = np.linspace(-4.0, 4.0, 401)
    s = 1j * w

    # analytic: |S21|^2 = 1/(1+eps_std^2 T_N^2)
    eps_std = 1.0 / np.sqrt(10.0 ** (rl_db / 10.0) - 1.0)
    s21_sq_ref = 1.0 / (1.0 + eps_std ** 2 * chebyshev_t(order, w) ** 2)

    s21 = p.s21(s)
    assert np.allclose(np.abs(s21) ** 2, s21_sq_ref, rtol=1e-6, atol=1e-10)

    # unitarity: |S11|^2 + |S21|^2 = 1
    s11 = p.s11(s)
    assert np.allclose(np.abs(s11) ** 2 + np.abs(s21) ** 2, 1.0, atol=1e-9)

    # E must be Hurwitz (all roots in LHP)
    roots_e = np.roots(p.E)
    assert np.all(np.real(roots_e) < 0)


@pytest.mark.parametrize("order,rl_db,zeros", [
    (4, 22.0, [1.3217, 1.8082]),            # Cameron's classic 4-2 example
    (5, 20.0, [-2.0, 2.0]),
    (6, 23.0, [1.5, -1.8, 2.2]),
    (7, 20.0, [1.35, 1.9, -2.5, 3.2]),
    (8, 25.0, [-1.6, 1.6]),
])
def test_with_zeros_properties(order, rl_db, zeros):
    p = generalized_polynomials(order, rl_db, tuple(zeros))
    w_band = np.linspace(-0.999, 0.999, 2001)
    s = 1j * w_band

    s11 = p.s11(s)
    s21 = p.s21(s)

    # 1. unitarity
    assert np.allclose(np.abs(s11) ** 2 + np.abs(s21) ** 2, 1.0, atol=1e-8)

    # 2. equiripple: |S11| touches the RL level (at least twice)
    s11_db = 20 * np.log10(np.abs(s11) + 1e-300)
    best = np.max(s11_db)
    assert abs(best + rl_db) < 0.02, f"ripple peak {best:.3f} vs RL {-rl_db}"

    # 3. transmission zeros hit the prescribed spots
    for z in zeros:
        val = np.abs(p.s21(1j * np.array([z]))[0])
        assert val < 1e-7, f"no TZ at Omega={z}, |S21|={val}"

    # 4. N-m zeros at infinity: S21 ~ 1/w^(N-m)
    w_hi = 50.0
    val = abs(p.s21(1j * w_hi))
    assert val < 1e3 / w_hi ** (order - len(zeros) - 1)
    assert abs(val) < 1e6 / w_hi ** (order - len(zeros))


@pytest.mark.parametrize("order,rl_db,zeros,topology", [
    (4, 22.0, [1.3217, 1.8082], "folded"),
    (4, 22.0, [], "folded"),
    (5, 20.0, [], "folded"),
    (6, 23.0, [1.5, -1.8], "folded"),
    (6, 23.0, [1.5, -1.8], "arrow"),
    (6, 22.0, [], "folded"),
    (7, 20.0, [1.35, -2.5], "folded"),
    (8, 25.0, [-1.6, 1.6], "folded"),
    (8, 22.0, [], "arrow"),
])
def test_coupling_matrix_reproduces_polynomials(order, rl_db, zeros, topology):
    """End-to-end: matrix response == polynomial response."""
    syn = synthesize_general(order, rl_db, tuple(zeros), topology=topology)
    m = syn.matrix
    assert np.allclose(m, np.real(m), atol=1e-7)

    # even orders: FULL (N+2) equal-termination network, no port reactance
    if order % 2 == 0:
        assert not syn.warnings, syn.warnings
        assert syn.matrix.shape[0] == order + 2
        assert syn.n_active == order
        assert syn.port_caps == (0.0, 0.0)

    w = np.linspace(-3.0, 3.0, 241)
    s11_m, s21_m = syn.response(w)
    s21_p = syn.polys.s21(1j * w)
    s11_p = syn.polys.s11(1j * w)

    # |S21| matches; complex S21 may carry a constant phase (physically void)
    assert np.allclose(np.abs(s21_m), np.abs(s21_p), rtol=1e-5, atol=1e-8)
    assert np.allclose(s11_m, s11_p, rtol=1e-5, atol=1e-8)
    # unitarity of the matrix response
    assert np.allclose(np.abs(s11_m) ** 2 + np.abs(s21_m) ** 2, 1.0,
                       atol=1e-8)


@pytest.mark.parametrize("order,zeros", [
    (4, ()),
    (4, (1.6, -1.6)),
    (4, (2.5,)),                       # asymmetric single zero
    (6, (1.9, -1.9)),
    (6, (1.5, -1.8, 2.2)),
    (8, (1.7, -1.7)),
])
def test_even_order_full_n2_convention(order, zeros):
    """Even orders: equal-termination N+2 network (S21 up to a constant phase)."""
    syn = synthesize_general(order, 22.0, zeros)
    assert syn.port_caps == (0.0, 0.0)
    assert syn.n_active == order
    assert syn.matrix.shape[0] == order + 2
    assert not syn.warnings

    w = np.linspace(-3.0, 3.0, 301)
    s11, s21 = syn.response(w)
    s21_p = syn.polys.s21(1j * w)
    s11_p = syn.polys.s11(1j * w)
    # S11 complex-exact
    assert np.max(np.abs(s11 - s11_p)) < 1e-7
    # |S21| exact
    assert np.max(np.abs(np.abs(s21) - np.abs(s21_p))) < 1e-7
    # S21 differs from the polynomial by a CONSTANT unit phase only
    # (the sign-normalized display matrix may add a 180 deg flip when the
    # raw mainline product is negative - physically void)
    c = np.vdot(s21_p, s21) / np.vdot(s21_p, s21_p)
    assert abs(abs(c) - 1.0) < 1e-6
    assert np.max(np.abs(s21 - c * s21_p)) < 1e-6
    # the RAW optimization output likewise matches the polynomials up to a
    # CONSTANT unit phase.  The fit targets |S21| on purpose (fitting s21 as
    # a complex number stalls at ~1e-1 whenever the solution lands on the
    # other branch), so the branch - and with it the constant phase - is
    # whatever the optimizer walks into; it is physically void.
    if zeros:
        from filtersyn.generalized import synthesize_even_n2, cm_response
        m_raw, _ = synthesize_even_n2(order, 22.0, zeros)
        _, s21r = cm_response(m_raw, w)
        c_raw = np.vdot(s21_p, s21r) / np.vdot(s21_p, s21_p)
        assert abs(abs(c_raw) - 1.0) < 1e-6
        assert np.max(np.abs(s21r - c_raw * s21_p)) < 1e-6


@pytest.mark.parametrize("order", [4, 5, 6, 7, 8])
def test_m0_matrix_matches_phase1_gvalues(order):
    """m=0 folded matrix must match the Phase-1 g-value synthesis.

    Works for every order: even-order prototypes synthesize the full N+2
    network under the -90 deg S21 phase convention, which IS the phase-1
    admittance-inverter ladder (M01 = 1/sqrt(FBW*Qe) etc.).
    """
    from filtersyn.coupling import FilterSpec, synthesize

    rl = 22.0
    ripple = -10.0 * np.log10(1.0 - 10.0 ** (-rl / 10.0))
    spec = FilterSpec(order=order, ripple_db=ripple, f0=1e9, bandwidth=100e6)
    ref = synthesize(spec)

    syn = synthesize_general(order, rl, (), topology="folded")
    m = syn.matrix
    n2 = order + 2
    assert m.shape[0] == n2

    # Qe from normalized matrix: Qe = 1/(FBW * M[0,1]^2)
    fbw = 0.1
    qe1 = 1.0 / (fbw * m[0, 1] ** 2)
    qe2 = 1.0 / (fbw * m[n2 - 1, order] ** 2)
    assert abs(qe1 - ref.qe1) < 1e-6 * abs(ref.qe1)
    assert abs(qe2 - ref.qe2) < 1e-6 * abs(ref.qe2)

    # mainline couplings |M[i,i+1]| == |kappa|/FBW (the returned matrix is
    # sign-normalized to a positive mainline; even-order ladders may need
    # node sign flips there)
    for i in range(1, order):
        assert abs(abs(m[i, i + 1]) - abs(ref.kappa[i - 1, i] / fbw)) < 1e-7


def test_folded_structure_is_sparse():
    """Folded matrix: mainline + fold cross couplings (+ diagonals).

    The rotation sequence (per the MATLAB reference) leaves the fold
    couplings in the i+j = n2-1 family (classical anti-diagonal) and/or
    the adjacent i+j = n2 family; both are valid folded topologies.

    Diagonal entries are always allowed: internal resonators may be
    detuned (asymmetric zeros) and ports may carry self-coupling
    M[0,0] / M[L,L].  Note that even orders produce an (N-1)+2 matrix,
    so n2 is read from the matrix shape, not order+2.
    """
    syn = synthesize_general(6, 22.0, (1.5, -1.8), topology="folded")
    m = syn.matrix
    n2 = m.shape[0]
    allowed = {(i, i) for i in range(n2)}   # port self-coupling + detuning
    allowed.update(((0, 1), (1, 0), (n2 - 1, n2 - 2), (n2 - 2, n2 - 1)))
    for i in range(1, n2 - 1):
        allowed.add((i, i + 1))
        allowed.add((i + 1, i))
        for j in (n2 - 1 - i, n2 - i):  # fold families
            if j > i + 1:
                allowed.add((i, j))
                allowed.add((j, i))
    for i in range(n2):
        for j in range(n2):
            if (i, j) not in allowed and abs(m[i, j]) > 1e-6:
                pytest.fail(f"unexpected entry M[{i}][{j}] = {m[i, j]}")


@pytest.mark.parametrize("order,zeros", [
    (8, [1.6]), (8, [1.25]), (8, [1.6, 2.2]),
    (10, [1.6]), (10, [-1.6]), (10, [2.4]),
    (10, [1.6, -1.9]), (10, [1.6, 2.2]), (10, [1.5, -1.7, 2.2]),
    (12, [1.6]), (12, [1.6, -1.9]),
])
def test_high_even_order_n2_converges_fast(order, zeros):
    """Even N+2 used to stall for N >= 8 and fall back to port reactance.

    Two causes, both fixed: the complex S21 target could not be met when the
    solution carried an extra 180 deg (now |S21|), and a flat 0.9 mainline
    start left the simplex at a fixed ~1.7e-2 residual whatever the zeros
    were (now: continuation from the analytic ladder).  Regression guard for
    both - and for the 35-60 s the failing retries used to burn.
    """
    t0 = time.time()
    syn = synthesize_general(order, 22.0, zeros)
    dt = time.time() - t0

    assert not syn.warnings, syn.warnings
    assert syn.matrix.shape[0] == order + 2
    assert syn.n_active == order
    assert syn.port_caps == (0.0, 0.0)
    assert dt < 15.0, f"N={order} took {dt:.1f} s"

    w = np.linspace(-3.0, 3.0, 721)
    s11, s21 = syn.response(w)
    assert np.max(np.abs(s11 - syn.polys.s11(1j * w))) < 1e-6
    assert np.max(np.abs(np.abs(s21)
                         - np.abs(syn.polys.s21(1j * w)))) < 1e-6
