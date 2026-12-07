"""Tests for prescribed-topology synthesis (filtersyn.topology)."""
import numpy as np
import pytest

from filtersyn.topology import synthesize_custom


CASES = [
    # (label, order, zeros, edges)
    ("CT N=3 (1-3)",                 3, (-1.8,),        [(1, 3)]),
    ("CQ N=4 classic (1-4, 2-3)",     4, (1.6, -1.6),   [(1, 4), (2, 3)]),
    ("CQ N=4 variant (1-3, 1-4)",    4, (1.6, -1.6),   [(1, 3), (1, 4)]),
    ("CT chain N=6 (1-3, 4-6)",      6, (-2.2, 2.2),   [(1, 3), (4, 6)]),
    ("CQ N=6 even (1-4, 3-5)",       6, (1.9, -1.9),   [(1, 4), (3, 5)]),
    ("boxed 2-5 N=7",                 7, (-1.5, 1.5),   [(2, 5)]),
]


@pytest.mark.parametrize("label,order,zeros,edges", CASES)
def test_custom_topology_reproduces_response(label, order, zeros, edges):
    s = synthesize_custom(order, 22.0, zeros, edges)
    w = np.linspace(-3.5, 3.5, 721)
    s21_t = s.polys.s21(1j * w)
    s11_t = s.polys.s11(1j * w)
    s11, s21 = s.response(w)
    # |S21| exact; complex S21 may carry a constant phase (even-order
    # -90 deg convention plus possible 180 deg from the sign-normalized
    # display matrix) which is physically void
    assert np.max(np.abs(np.abs(s21) - np.abs(s21_t))) < 1e-7, label
    assert np.max(np.abs(s11 - s11_t)) < 1e-7, label
    assert s.rmse < 1e-8, (label, s.rmse)
    # matrix must be real
    assert np.isrealobj(s.matrix)


@pytest.mark.parametrize("label,order,zeros,edges", CASES)
def test_custom_topology_structure(label, order, zeros, edges):
    """Only mainline, user edges and resonator detuning may be nonzero."""
    s = synthesize_custom(order, 22.0, zeros, edges)
    m = s.matrix
    n2 = m.shape[0]
    allowed = {(k, k + 1) for k in range(n2 - 1)}
    allowed |= {(min(i, j), max(i, j)) for i, j in edges}
    allowed |= {(k, k) for k in range(1, n2 - 1)}
    for i in range(n2):
        for j in range(n2):
            if i == j:
                continue
            key = (min(i, j), max(i, j))
            if key not in allowed and abs(m[i, j]) > 1e-9:
                pytest.fail(f"{label}: stray entry M[{i}][{j}] = {m[i, j]}")


@pytest.mark.parametrize("label,order,zeros,edges", CASES)
def test_custom_topology_even_full_n2(label, order, zeros, edges):
    """Even orders return the FULL (N+2) equal-termination network."""
    if order % 2:
        pytest.skip("odd order")
    s = synthesize_custom(order, 22.0, zeros, edges)
    assert s.matrix.shape[0] == order + 2, label
    assert s.n_active == order, label
    assert s.port_caps == (0.0, 0.0), label
    assert not any("端口" in w for w in s.warnings), (label, s.warnings)


def test_custom_topology_matches_ct_analytic_qe():
    """CT external Q equals the folded/analytic synthesis (same prototype)."""
    from filtersyn.generalized import synthesize_general
    s = synthesize_custom(3, 22.0, (-1.8,), [(1, 3)])
    ref = synthesize_general(3, 22.0, (-1.8,), topology="folded")
    m, r = s.matrix, ref.matrix
    n2 = m.shape[0]
    assert abs(m[0, 1]) - abs(r[0, 1]) < 1e-9
    assert abs(abs(m[n2 - 1, n2 - 2]) - abs(r[n2 - 1, n2 - 2])) < 1e-9


def test_custom_topology_insufficient_edges_warns():
    """2 finite zeros cannot be realized by a single short (1,3) bypass."""
    s = synthesize_custom(4, 22.0, (1.6, -1.6), [(1, 3)], restarts=2, iters=80)
    assert s.rmse > 1e-6
    assert any("拟合残差" in w for w in s.warnings)


def test_custom_topology_edge_validation():
    with pytest.raises(ValueError):
        synthesize_custom(4, 22.0, (), [(1, 9)])          # out of range
    # reversed order is auto-normalized, mainline entries ignored
    s = synthesize_custom(3, 22.0, (-1.8,), [(3, 1)])
    assert s.rmse < 1e-6 and s.edges == [(1, 3)]
    s2 = synthesize_custom(3, 22.0, (-1.8,), [(2, 1)])   # mainline -> ignored
    assert (1, 2) not in s2.edges and s2.edges == []
    # 'S' / 'L' port strings are accepted (port-to-resonator bypass is
    # realizable when it spans a single resonator: S-2 or 2-L for N=3)
    s3 = synthesize_custom(3, 22.0, (-1.8,), [("S", 2)])
    assert s3.rmse < 1e-6 and s3.edges == [(0, 2)]
    s4 = synthesize_custom(3, 22.0, (1.8,), [(2, "L")])
    assert s4.rmse < 1e-6 and s4.edges == [(2, 4)]
    # S-L direct coupling cannot realize a single TZ on this prototype
    s5 = synthesize_custom(3, 22.0, (-1.8,), [("S", "L")], restarts=2, iters=80)
    assert s5.rmse > 1e-6 and any("拟合残差" in w for w in s5.warnings)


def test_unrecognized_custom_topology_is_refused_not_lm_fitted():
    """User decision 2026-10-25: an unrecognized (kind=CUSTOM) bypass set
    must fail FAST with an actionable message instead of burning the
    multi-start LM for seconds (mid-edit transients like retyping 1-3 as
    3-5 made the GUI feel frozen).  Supported forms keep working."""
    with pytest.raises(ValueError, match="不支持自定义耦合拓扑"):
        synthesize_custom(7, 22.0, (1.6, 2.2), [(0, 2), (1, 4)])
    with pytest.raises(ValueError, match="不支持自定义耦合拓扑"):
        synthesize_custom(7, 22.0, (1.6, 2.2, 2.6), [(1, 4), (2, 6), (4, 6)])
    # invalid self-edge also rejected up front
    with pytest.raises(ValueError, match="非法耦合边"):
        synthesize_custom(7, 22.0, (1.6,), [(3, 3)])
    # supported forms unaffected (fast paths)
    assert synthesize_custom(7, 22.0, (1.4, -2.1, 2.6),
                             [(0, 2), (3, 5), (6, 8)]).rmse < 1e-7
    assert synthesize_custom(6, 22.0, (1.6, 2.2),
                             [(1, 3), (1, 4)]).rmse < 1e-7


def test_custom_topology_allpole_via_empty_edges():
    """No bypass couplings -> plain Chebyshev mainline, matches phase-1."""
    s = synthesize_custom(5, 22.0, (), [])
    from filtersyn.generalized import synthesize_general
    ref = synthesize_general(5, 22.0, (), topology="folded")
    m, r = s.matrix, ref.matrix
    for i in range(m.shape[0] - 1):
        assert abs(abs(m[i, i + 1]) - abs(r[i, i + 1])) < 1e-6
