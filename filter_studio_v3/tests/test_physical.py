"""CWG physical mapping: does the coupling matrix map to sane dimensions?"""
import math

import pytest

from filtersyn.generalized import synthesize_general
from filtersyn.physical import (cwg_geometry, cwg_footprint_q,
                                resonator_depth, hole_diameter,
                                q_from_diameter, CWG_ER, CWG_HEIGHT_MM)


def test_depth_follows_half_wave_condition():
    """The blind hole is a half-wave resonator: d = c/(2 f0 sqrt(er))."""
    d = resonator_depth(2.4e9, CWG_ER)
    assert 4.0 < d * 1e3 < 4.6          # ~4.4 mm for the classic CWG band
    # round-trip: the depth must resonate back at f0
    f_back = 299792458.0 / (2 * d * math.sqrt(CWG_ER))
    assert abs(f_back - 2.4e9) < 1.0     # Hz


def test_hole_diameter_inverts_q():
    """diameter(Q) and Q(diameter) are inverses."""
    q = 1000.0
    w = hole_diameter(q, resonator_depth(2.4e9, CWG_ER), CWG_ER)
    assert abs(q_from_diameter(w, resonator_depth(2.4e9, CWG_ER), CWG_ER) - q) < 1e-6


def test_geometry_from_real_synthesis():
    """A real N=5 synthesis maps to manufacturable CWG dimensions."""
    syn = synthesize_general(5, 22.0, [2.60, 2.95])
    g = cwg_geometry(order=5, f0_hz=2.074e9, q_loaded=1000,
                     couplings=syn.matrix, qe=30)
    # hole fits inside the block thickness
    assert g.hole_depth_mm < CWG_HEIGHT_MM
    assert 0.3 < g.hole_dia_mm < 3.0
    # requested loaded Q is honoured by the geometry
    assert abs(g.q_geom - 1000.0) < 1e-6
    # one centre per resonator, in two rows
    assert len(g.centres) == 5
    ys = {round(y, 1) for _, y in g.centres}
    assert len(ys) == 2                  # staggered two-row layout
    # every gap is above the manufacturing minimum
    assert all(gap >= 0.30 - 1e-9 for gap in g.gaps_mm)
    assert len(g.gaps_mm) == 4           # N-1 chain couplings
    # block comfortably contains the holes
    assert g.block_w_mm > g.hole_dia_mm
    assert g.block_d_mm > g.hole_dia_mm


def test_stronger_coupling_gives_smaller_gap():
    """Gap must decrease monotonically with coupling strength."""
    from filtersyn.physical.cwg import _coupling_gap
    m_max = 1.0
    strong = _coupling_gap(1.0, m_max)
    weak = _coupling_gap(0.2, m_max)
    assert strong < weak
    assert strong >= 0.30 - 1e-9


def test_fixed_footprint_q_rolls_up_as_one_over_n():
    """Holding the block constant, Q ~ 1/N (the Q(N)=Q_ref*N_ref/N rule)."""
    a = cwg_footprint_q(5, 2.074e9, block_w_mm=12.0, block_d_mm=4.0)
    b = cwg_footprint_q(10, 2.074e9, block_w_mm=12.0, block_d_mm=4.0)
    assert b["q_geom"] < a["q_geom"]                    # more cavities -> lower Q
    assert abs(a["q_geom"] * 5 - b["q_geom"] * 10) / (a["q_geom"] * 5) < 0.02


def test_rejects_bad_order():
    with pytest.raises(ValueError):
        cwg_geometry(order=0, f0_hz=2e9, q_loaded=1000, couplings=None)
