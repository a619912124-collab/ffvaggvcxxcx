"""HFSS s2p round-trip: read the user's simulation, re-solve the dimensions."""
import math
import os
import tempfile

import numpy as np
import pytest

from filtersyn.generalized import synthesize_general
from filtersyn.hfss.s2p import read_touchstone, extract_resonances
from filtersyn.physical import cwg_geometry, bind_to_measurement, CWG_ER

C = 299792458.0


def _write_s2p(path, freq, s11, s21):
    with open(path, "w") as fh:
        fh.write("! test\n# GHz S MA R 50\n")
        for i in range(len(freq)):
            fh.write(f"{freq[i]/1e9:.6f} {abs(s11[i]):.6f} "
                     f"{np.angle(s11[i], deg=True):.4f} {abs(s21[i]):.6f} "
                     f"{np.angle(s21[i], deg=True):.4f}\n")


def test_s2p_read_roundtrip():
    """What we write as Touchstone MA is what we read back."""
    tmp = tempfile.NamedTemporaryFile(suffix=".s2p", delete=False)
    tmp.close()
    try:
        freq = np.linspace(1.9e9, 2.2e9, 101)
        s11 = 0.1 + 0j
        s21 = 0.9 - 0.1j
        _write_s2p(tmp.name, freq, np.full(101, s11), np.full(101, s21))
        f, a11, a21 = read_touchstone(tmp.name)
        assert len(f) == 101
        assert abs(f[0] - 1.9e9) < 1.0
        assert abs(abs(a11[0]) - 0.1) < 1e-6
        assert abs(abs(a21[0]) - np.hypot(0.9, 0.1)) < 1e-6
    finally:
        os.unlink(tmp.name)


def test_extracts_n_resonances():
    """A synthesized N=5 filter's s2p yields 5 resonance notches."""
    tmp = tempfile.NamedTemporaryFile(suffix=".s2p", delete=False)
    tmp.close()
    try:
        syn = synthesize_general(5, 22.0, [])
        f0, fbw = 2.074e9, 0.07
        freq = np.linspace(f0 * 0.85, f0 * 1.15, 1601)
        om = (freq / f0 - f0 / freq) / fbw
        s11, s21 = syn.response(om)
        _write_s2p(tmp.name, freq, s11, s21)
        f, a11, a21 = read_touchstone(tmp.name)
        res = extract_resonances(f, a11, a21, n_expected=5)
        assert len(res) == 5
        # all resonances must sit inside the swept passband neighbourhood
        for r in res:
            assert 1.9e9 < r["f0"] < 2.25e9
            assert r["Q"] > 0
    finally:
        os.unlink(tmp.name)


def test_frequency_binding_is_exact():
    """d_new = d_built*(f_meas/f_target) puts the hole back on target."""
    f_target = 2.074e9
    d_built = 5.00                                   # mm actually built
    f_meas = C / (2 * (d_built * 1e-3) * math.sqrt(CWG_ER))
    geom = cwg_geometry(order=1, f0_hz=f_target, q_loaded=1000, couplings=None)
    geom.hole_depth_mm = d_built
    geom.hole_dia_mm = 1.30
    row = bind_to_measurement(geom, [{"f0": f_meas, "Q": 800}],
                              [{"f0": f_target, "Q": 1000}])[0]
    f_new = C / (2 * (row["depth_mm"] * 1e-3) * math.sqrt(CWG_ER))
    assert abs(f_new - f_target) / f_target < 1e-9   # exact under half-wave


def test_q_binding_raises_q_with_bigger_hole():
    """Low measured Q -> the solver enlarges the hole (Q ~ volume)."""
    geom = cwg_geometry(order=1, f0_hz=2.074e9, q_loaded=1000, couplings=None)
    row = bind_to_measurement(geom, [{"f0": 2.074e9, "Q": 700}],
                              [{"f0": 2.074e9, "Q": 1000}])[0]
    assert row["hole_dia_mm"] > geom.hole_dia_mm


def test_binding_reports_every_resonator():
    geom = cwg_geometry(order=4, f0_hz=2.074e9, q_loaded=1000, couplings=None)
    meas = [{"f0": 2.08e9, "Q": 900}] * 4
    targ = [{"f0": 2.074e9, "Q": 1000}] * 4
    rows = bind_to_measurement(geom, meas, targ)
    assert len(rows) == 4
    assert [r["resonator"] for r in rows] == [1, 2, 3, 4]
