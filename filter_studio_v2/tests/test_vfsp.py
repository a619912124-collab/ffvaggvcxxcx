"""VFSp - coupling-matrix extraction by locating the S-parameter zeroes with
vector fitting (the *high-order S21 fitting strategy*).

Port of the upstream MATLAB reference

    Yellowbooker/Coupling-Matrix-Extraction-Method-With-High-Order-
    Transmission-Coefficient-Fitting-Strategy  ->  VFSp.m / VFSp_R1.m

for the paper "Application of the high-order S21 fitting strategy in
coupling-matrix-extraction methods" (Xie et al., Journal of Xidian University).

Two things are pinned here:

* the maths - on synthetic lossless data VFSp must recover the matrix that made
  the response, exactly (it is an identity, not a fit, on that data);
* the reason it exists - the S21 numerator is a FULL degree-N polynomial and the
  Nz physical zeroes are SELECTED afterwards, so a wrong zero count is resolved
  by dropping zeroes instead of growing a parasitic resonator, which is what the
  plain MVF does and what made the closed loop unstable.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

from filtersyn.hfss import mvf, vfsp
from filtersyn.hfss.pe_core import cm_response_cplx
from filtersyn.hfss.s2p import read_touchstone_full
from tests.test_mvf import make_case

# The upstream repository, cloned next to the project.  Tests that need it skip
# when it is not there (same convention as the MATLAB MVF reference in
# tests/ref_mvf_matlab.py).
UPSTREAM = ("C:/Users/arisp/WorkBuddy/2026-09-30-22-26-09/vendor/"
            "Coupling-Matrix-Extraction-Method-With-High-Order-Transmission-"
            "Coefficient-Fitting-Strategy-main")
UP_F0 = float(np.sqrt(1920.0 * 1980.0) * 1e6)
UP_BW = 60e6
UP_CASES = ([(f"S{i}.s2p", 9, 3) for i in range(1, 7)]
            + [(f"D{i}.s2p", 9, 3) for i in range(1, 11)]
            + [("1900mea.s2p", 6, 2)])


def _omega_to_hz(omega, f0, fbw):
    """Exact inverse of the bandpass -> lowpass map (f/f0 - f0/f)/FBW."""
    om = np.asarray(omega, float)
    x = (om * fbw + np.sqrt(om * om * fbw * fbw + 4.0)) / 2.0
    return f0 * x


def db(x):
    return 20.0 * np.log10(np.maximum(np.abs(x), 1e-15))


# --------------------------------------------------------------- residue
def test_residue_reconstructs_the_rational_function():
    """[r, p, k] = residue(b, a) must expand b/a exactly."""
    rng = np.random.default_rng(7)
    p = np.array([-1.0 + 2.0j, -1.0 - 2.0j, -0.4 + 0.3j, -0.4 - 0.3j])
    a = np.poly(p)
    r = rng.normal(size=4) + 1j * rng.normal(size=4)
    b = np.zeros(4, complex)
    # b = sum_k r_k * prod_{j != k} (s - p_j)  ->  strictly proper, deg = 3
    for k in range(4):
        b += r[k] * np.poly(np.delete(p, k))
    got_r, got_p, got_k = vfsp.residue(b, a)
    assert got_k.size == 0                       # strictly proper
    assert np.allclose(np.sort_complex(got_p), np.sort_complex(p), atol=1e-10)
    s = np.linspace(-3, 3, 41) * 1j + 0.1
    lhs = np.polyval(b, s) / np.polyval(a, s)
    rhs = sum(got_r[i] / (s - got_p[i]) for i in range(4))
    assert np.max(np.abs(lhs - rhs)) < 1e-12


def test_residue_is_matched_across_a_shared_denominator():
    """The Y-parameter step relies on three numerators sharing poles."""
    p = np.array([-0.5 + 1.1j, -0.5 - 1.1j, -0.2 + 2.3j, -0.2 - 2.3j])
    a = np.poly(p)
    rng = np.random.default_rng(3)
    bufs = []
    for _ in range(3):
        r = rng.normal(size=4) + 1j * rng.normal(size=4)
        b = sum(r[k] * np.poly(np.delete(p, k)) for k in range(4))
        bufs.append((b, r))
    poles = [vfsp.residue(b, a)[1] for b, _ in bufs]
    for q in poles[1:]:
        assert np.max(np.abs(np.sort_complex(q) - np.sort_complex(poles[0]))) < 1e-12


# ------------------------------------------------- transmission-zero selection
def test_select_transmission_zeros_keeps_the_real_frequency_ones():
    """A fitted numerator of degree N offers N zeroes; the paper's rule keeps
    the ones on the imaginary axis, and among those the smallest magnitude."""
    z = np.array([0.02 + 1.6j, -0.01 - 1.6j, 0.05 + 2.4j,
                  3.0 + 1.0j, -2.0 - 3.0j, 1.0 + 4.0j])
    got = vfsp.select_transmission_zeros(z, 3)
    assert got.size == 3
    assert np.max(np.abs(np.real(got))) <= 0.25
    # the three real-frequency ones, in ascending |z|
    assert np.allclose(np.sort(np.abs(got)),
                       np.sort(np.abs([z[0], z[1], z[2]])), atol=1e-12)


def test_select_transmission_zeros_tops_up_instead_of_inventing_one():
    """Fewer than Nz real-frequency zeroes: take the least-complex remainder
    rather than dropping a fictitious root at 10 (VFSp.m does the latter)."""
    z = np.array([0.0 + 1.0j, 5.0 + 0.2j, -4.0 + 0.1j, 0.0 + 3.0j])
    got = vfsp.select_transmission_zeros(z, 3)
    assert got.size == 3
    assert not np.any(np.abs(got - 10.0) < 1e-9)
    # the two on-axis ones (1j, 3j) pass the |Re| test; the third slot goes to
    # whichever off-axis zero is least complex: -4+0.1j, not 5+0.2j
    assert np.allclose(np.sort(np.imag(got)), np.sort([1.0, 3.0, 0.1]),
                       atol=1e-12)


# ------------------------------------------------------------- round trips
@pytest.mark.parametrize("order,zeros", [(3, ()), (5, ()), (5, (1.6, -1.6)),
                                         (7, (2.0, -2.0)),
                                         (9, (1.6, -1.6, 2.4)),
                                         (4, ()), (6, ()), (8, ())])
def test_vfsp_recovers_the_matrix_that_made_the_response(order, zeros):
    """On synthetic (lossless, noiseless) data the method is an identity: the
    Feldtkeller construction must give back the exact matrix."""
    c = make_case(order, zeros=zeros)
    out = vfsp.vfsp_extract(c["freq"], c["s11"], c["s21"], c["s12"], c["s22"],
                            c["order"], c["nz"], c["f0"], c["bw"])
    assert out["engine"] == "vfsp"
    assert out["rms"] < 1e-9, "the extracted matrix must reproduce the data"
    assert out["rms_inband"] is None or out["rms_inband"] < 1e-9
    got = np.abs(np.real(out["matrix"]))
    ref = np.abs(c["m"])
    assert got.shape == ref.shape
    assert np.max(np.abs(got - ref)) < 1e-6


@pytest.mark.parametrize("order,zeros", [(5, (1.6, -1.6)), (6, (1.5, -1.5)),
                                         (8, (1.4, -1.4, 2.2, -2.2))])
def test_vfsp_recovers_the_transmission_zeros(order, zeros):
    c = make_case(order, zeros=zeros)
    out = vfsp.vfsp_extract(c["freq"], c["s11"], c["s21"], c["s12"], c["s22"],
                            c["order"], c["nz"], c["f0"], c["bw"])
    assert out["Nz"] == len(zeros)
    z = np.asarray(out["zeros"])
    assert z.size == len(zeros)
    # a real-frequency zero sits at s = j*Omega: real part ~ 0, imag = Omega
    assert np.max(np.abs(np.real(z))) < 0.25
    assert np.allclose(np.sort(np.imag(z)), np.sort(np.asarray(zeros)),
                       atol=1e-6)


def test_vfsp_output_matches_the_mvf_contract():
    """The GUI and the closed loop must be agnostic to the engine."""
    c = make_case(5, zeros=(1.6, -1.6))
    out = vfsp.vfsp_extract(c["freq"], c["s11"], c["s21"], c["s12"], c["s22"],
                            c["order"], c["nz"], c["f0"], c["bw"])
    for key in ("matrix", "matrix_real", "order", "Nz", "n2", "rms", "rms_warn",
                "qu", "port_caps", "window", "full", "measured", "fit",
                "err_max", "iters", "n_window", "n_total", "mapping", "span",
                "deembed", "multistart", "zeros", "cf_hz", "bw_hz", "domain"):
        if key == "domain":
            continue
        assert key in out, f"VFSp result is missing {key!r}"
    assert out["rms_warn"] > 0
    assert np.asarray(out["matrix"]).shape == (c["order"] + 2, c["order"] + 2)


# -------------------------------------------------------- engine plumbing
def test_mvf_extract_dispatches_to_vfsp():
    c = make_case(5, zeros=(1.6, -1.6))
    out = mvf.mvf_extract(c["freq"], c["s11"], c["s21"], c["s12"], c["s22"],
                          c["order"], c["nz"], c["f0"], c["bw"], engine="vfsp")
    assert out["engine"] == "vfsp"
    assert np.max(np.abs(np.abs(np.real(out["matrix"])) - np.abs(c["m"]))) < 1e-6


def test_mvf_extract_rejects_an_unknown_engine():
    c = make_case(3)
    with pytest.raises(ValueError):
        mvf.mvf_extract(c["freq"], c["s11"], c["s21"], c["s12"], c["s22"],
                        c["order"], c["nz"], c["f0"], c["bw"], engine="bogus")


def test_explicit_vfsp_engine_surfaces_the_failure(monkeypatch):
    c = make_case(3)
    def boom(*a, **k):
        raise RuntimeError("vfsp unavailable")
    monkeypatch.setattr(vfsp, "vfsp_extract", boom)
    with pytest.raises(RuntimeError):
        mvf.mvf_extract(c["freq"], c["s11"], c["s21"], c["s12"], c["s22"],
                        c["order"], c["nz"], c["f0"], c["bw"], engine="vfsp")


# --------------------------------------------- the upstream sample data
@pytest.mark.skipif(not os.path.isdir(UPSTREAM), reason="上游仓库不在本机")
@pytest.mark.parametrize("name,N,Nz", UP_CASES)
def test_vfsp_on_every_upstream_sample(name, N, Nz):
    """All 17 samples shipped with the paper's code must yield a plausible
    matrix with exactly Nz zeroes and a bounded in-band response error."""
    path = os.path.join(UPSTREAM, name)
    freq, s11, s21, s12, s22 = read_touchstone_full(
        path, band_hz=[UP_F0 - UP_BW / 2, UP_F0 + UP_BW / 2])
    out = vfsp.vfsp_extract(freq, s11, s21, s12, s22, N, Nz, UP_F0, UP_BW)
    m = np.real(np.asarray(out["matrix"], complex))
    n2 = m.shape[0]
    assert np.all(np.isfinite(m))
    assert np.max(np.abs(m)) <= vfsp.MAX_ABS_M
    # no parasitic cavity: every self-coupling inside ~1 bandwidth of detune
    assert np.max(np.abs(np.diag(m)[1:n2 - 1])) <= vfsp.MAX_SELF_M, name
    assert np.asarray(out["zeros"]).size == Nz
    full = out["full"]
    w = np.asarray(full["omega"])
    mk = np.abs(w) <= 1.0
    d21 = (db(np.asarray(full["fit_s21"])[mk])
           - db(np.asarray(full["meas_s21"])[mk]))
    assert np.max(np.abs(d21)) < 0.5, f"{name}: in-band S21 off by {np.max(d21):.3f} dB"


@pytest.mark.skipif(not os.path.isdir(UPSTREAM), reason="上游仓库不在本机")
def test_vfsp_does_not_grow_a_cavity_where_mvf_does():
    """The regression the whole port exists for.

    S1 is a 9-3 filter whose measured S21 dips sit at ~1970 / ~2018 MHz.
    Asked for ONE zero more than it has, the plain MVF buys the misfit with a
    coupling path that explains a fictitious zero far outside the band
    (measured here: a transmission zero at ~860 MHz on a 60 MHz filter at
    1950 MHz - a full GHz away, and the resonator it implies is of course not
    in the hardware).  VFSp fits a degree-N numerator and then *selects*, so
    the surplus zero is a neighbouring one of the fitted set and stays in the
    band's vicinity.
    """
    path = os.path.join(UPSTREAM, "S1.s2p")
    band = [UP_F0 - UP_BW / 2, UP_F0 + UP_BW / 2]
    freq, s11, s21, s12, s22 = read_touchstone_full(path, band_hz=band)
    fbw = UP_BW / UP_F0
    n = 9

    def tz_mhz(roots):
        return _omega_to_hz(np.imag(np.asarray(roots, complex)), UP_F0, fbw) / 1e6

    for nz in (3, 4):
        out = vfsp.vfsp_extract(freq, s11, s21, s12, s22, n, nz, UP_F0, UP_BW)
        m = np.real(np.asarray(out["matrix"], complex))
        # no parasitic cavity: every self-coupling inside ~1 bandwidth of detune
        assert np.max(np.abs(np.diag(m)[1:n + 1])) <= vfsp.MAX_SELF_M
        assert np.asarray(out["zeros"]).size == nz
        fz = tz_mhz(out["zeros"])
        assert np.all(np.abs(fz - UP_F0 / 1e6) < 250.0), fz
        # the three physical zeroes are always among the selected ones
        assert np.min(np.abs(fz - 1970.3)) < 5.0
        assert np.min(np.abs(fz - 2018.8)) < 5.0


def test_every_historical_engine_name_resolves_to_vfsp():
    """The MVF engine is gone, but a saved project or an old request dict may
    still say `engine="mvf"` / `"auto"`.  Those must keep working (and must not
    silently mean something else) instead of raising."""
    c = make_case(4)
    for name in ("mvf", "auto", "vfsp", "hso", "high-order", "y"):
        out = mvf.mvf_extract(c["freq"], c["s11"], c["s21"], c["s12"], c["s22"],
                              c["order"], c["nz"], c["f0"], c["bw"],
                              engine=name)
        assert out["engine"] == "vfsp", name
        assert np.all(np.isfinite(out["matrix"])), name


def test_leftover_mvf_keywords_do_not_break_the_extraction():
    """A request dict written for the removed MVF engine carries `slope`,
    `margin`, `refit`.  Forwarding those into the VFSp core used to make every
    multistart candidate raise TypeError, surfacing as the opaque
    "所有初值组合都失败了" - so they are filtered, not rejected."""
    c = make_case(5, zeros=(1.6, -1.6))
    out = mvf.mvf_extract(
        c["freq"], c["s11"], c["s21"], c["s12"], c["s22"],
        c["order"], c["nz"], c["f0"], c["bw"],
        deembed="auto", iters=12, mapping="target", multistart=True,
        slope=None, margin=2.5, refit=True, drop_db=3.0)
    assert out["engine"] == "vfsp"
    assert np.all(np.isfinite(out["matrix"]))
    assert np.max(np.abs(np.abs(np.real(out["matrix"])) - np.abs(c["m"]))) < 1e-5


# ------------------------------------------------------- real HFSS export
@pytest.mark.skipif(not os.path.exists("out/_sm_base.s2p"),
                    reason="real HFSS export not present")
def test_vfsp_on_real_hfss_export():
    path = "out/_sm_base.s2p"
    freq, s11, s21, s12, s22 = read_touchstone_full(
        path, band_hz=[2.6e9, 2.8e9])
    out = vfsp.vfsp_extract(freq, s11, s21, s12, s22, 8, 0, 2.7e9, 200e6)
    m = np.real(np.asarray(out["matrix"], complex))
    assert np.all(np.isfinite(m))
    assert np.max(np.abs(m)) <= vfsp.MAX_ABS_M
    assert out["rms"] > 0


# ------------------------------------------------------ the zero budget
def test_the_fit_reports_how_many_zeros_it_produced_and_selected():
    """The paper's whole point is fit-then-select, and that is only visible if
    the numbers are reported: a degree-N numerator always produces N roots, the
    selection keeps Nz of them, and the difference is thrown away.  Without
    these three numbers "did the fit invent extra zeros?" cannot be answered
    from the outside."""
    c = make_case(6, zeros=(1.6, -1.6))
    out = vfsp.vfsp_extract(c["freq"], c["s11"], c["s21"], c["s12"], c["s22"],
                            c["order"], c["nz"], c["f0"], c["bw"],
                            multistart=False)
    assert out["n_all"] == c["order"], out["n_all"]      # degree-N numerator
    assert out["n_found"] == c["nz"]                    # Nz selected
    assert out["n_dropped"] == c["order"] - c["nz"]
    assert out["nz_requested"] == c["nz"]
    assert np.asarray(out["zeros"]).size == c["nz"]
    assert np.asarray(out["zeros_all"]).size == c["order"]


def test_asking_for_one_zero_more_does_not_grow_the_matrix():
    """The regression the port exists for, restated on the reported numbers:
    a surplus root must be DROPPED (n_found stays at Nz), never absorbed."""
    c = make_case(6, zeros=(1.6, -1.6))
    kw = dict(multistart=False)
    a = vfsp.vfsp_extract(c["freq"], c["s11"], c["s21"], c["s12"], c["s22"],
                          c["order"], 2, c["f0"], c["bw"], **kw)
    b = vfsp.vfsp_extract(c["freq"], c["s11"], c["s21"], c["s12"], c["s22"],
                          c["order"], 3, c["f0"], c["bw"], **kw)
    assert (a["n_found"], b["n_found"]) == (2, 3)
    # the surplus went into n_dropped, not into the matrix
    assert b["n_dropped"] == b["n_all"] - 3
    m = np.real(np.asarray(b["matrix"], complex))
    n = c["order"]
    assert np.max(np.abs(np.diag(m)[1:n + 1])) <= vfsp.MAX_SELF_M


# ------------------------------------------------- custom-topology re-fit
# The extraction pipeline returns the FOLDED matrix; a custom topology
# (CT/CQ/parallel bypass edges like M[1,3]/M[1,4]) is structurally absent
# from the folded form, so those entries read as exact zeros every round
# (measured on a real run: target M[1,4] = -0.134, extracted 3.2e-17) and
# nothing downstream can ever tune them.  fit_pattern_response re-fits the
# target's sparsity pattern to the extracted response, seeded by the caller.
from filtersyn.generalized import synthesize_general
from filtersyn.hfss.pe_core import (fit_pattern_response, lowpass_freq,
                                    needs_topology_refit)
from filtersyn.topology import synthesize_custom


def _cq_target():
    """8-pole, 23 dB, two finite zeros realized by an input CQ section
    (bypass edges 1-3 and 1-4) - the exact design the user reported."""
    syn = synthesize_custom(8, 23.0, zeros=[-1.814275, 1.578195],
                            edges=[(1, 3), (1, 4)])
    return np.asarray(syn.matrix, float)


def _case_from_matrix(m, f0=2.5e9, bw=200e6, npts=1201,
                      f_lo=2.0e9, f_hi=3.0e9):
    """An s2p-shaped synthetic case from an arbitrary (complex) matrix.

    S22 is NOT S11 unless the network is symmetric - a CQ input section is
    not, and swapping them hands the extractor a wrong Y22 (measured: the
    fit collapses to rms 0.27 with every pole near zero).
    """
    m = np.asarray(m, complex)
    n2 = m.shape[0]
    freq = np.linspace(f_lo, f_hi, npts)
    om = lowpass_freq(freq, f0, bw)
    g = np.zeros((n2, n2), complex)
    g[0, 0] = g[-1, -1] = 1.0
    cmat = np.eye(n2, dtype=complex)
    cmat[0, 0] = cmat[-1, -1] = 0.0        # ports carry G, not C
    s11 = np.empty(npts, complex)
    s21 = np.empty(npts, complex)
    s22 = np.empty(npts, complex)
    for k, w in enumerate(om):
        ap = np.linalg.inv(g + 1j * w * cmat + 1j * m)
        s11[k] = -1.0 + 2.0 * ap[0, 0]
        s21[k] = 2.0 * ap[-1, 0]
        s22[k] = -1.0 + 2.0 * ap[-1, -1]
    return dict(freq=freq, s11=s11, s21=s21, s12=s21.copy(), s22=s22,
                f0=f0, bw=bw, fbw=bw / f0)


def test_needs_topology_refit_detects_custom_edges():
    folded = np.asarray(
        synthesize_general(8, 23.0, [], "folded").matrix, float)
    assert not needs_topology_refit(folded)          # all-pole: nothing to do
    cq = _cq_target()
    assert needs_topology_refit(cq)                  # bypass edges present
    # a folded design WITH finite zeros is still fine: its entries sit on
    # the fold pairs, which the folded extraction carries
    fz = np.asarray(
        synthesize_general(8, 23.0, [-1.8, 1.6], "folded").matrix, float)
    assert not needs_topology_refit(fz)


def test_pattern_refit_recovers_bypass_couplings_seeded_from_truth():
    cq = _cq_target()
    c = _case_from_matrix(cq)
    res = mvf.mvf_extract(c["freq"], c["s11"], c["s21"], c["s12"], c["s22"],
                          8, 2, c["f0"], c["bw"], multistart=False)
    # the folded reading really is zero there - the bug this refit fixes
    folded = np.real(np.asarray(res["matrix"], complex))
    assert abs(folded[1, 4]) < 1e-9 and abs(folded[1, 3]) < 1e-9
    m_fit, rmse, ok = fit_pattern_response(res["transversal"], cq)
    assert ok, rmse
    assert rmse < 1e-7
    for i, j in [(1, 3), (1, 4), (1, 2), (0, 1)]:
        assert abs(float(np.real(m_fit[i, j])) - cq[i, j]) < 5e-3


def test_pattern_refit_seeded_from_ideal_survives_half_a_bandwidth():
    """The closed loop's first round seeds from the ideal matrix.  Seeded
    from the exact truth the fit is an identity; seeded from the ideal
    matrix it stays exact while the resonators sit within roughly half a
    bandwidth of tune (the ASM prescription for a starting design), and
    beyond that it must SAY ok=False rather than hand back confidently
    wrong entries - the discrete branch structure is real there."""
    cq = _cq_target()
    rng = np.random.default_rng(11)
    n2 = cq.shape[0]
    truth = cq.astype(complex)
    for k in range(1, n2 - 1):
        truth[k, k] += rng.uniform(-0.4, 0.4) + -0.005j
    for i in range(n2):
        for j in range(i + 1, n2):
            if abs(cq[i, j]) > 1e-9:
                truth[i, j] = truth[j, i] = cq[i, j] * (
                    1.0 + rng.uniform(-0.15, 0.15))
    c = _case_from_matrix(truth)
    res = mvf.mvf_extract(c["freq"], c["s11"], c["s21"], c["s12"], c["s22"],
                          8, 2, c["f0"], c["bw"], multistart=False)
    m_fit, rmse, ok = fit_pattern_response(res["transversal"], cq)
    assert ok, rmse
    for i, j in [(1, 3), (1, 4)]:
        assert abs(float(np.real(m_fit[i, j]))
                   - float(np.real(truth[i, j]))) < 0.02
    # loss comes back too (the closed loop reads the real part, but the fit
    # must have modelled the loss to match the in-band S11 at all)
    for k in range(1, n2 - 1):
        assert abs(float(np.imag(m_fit[k, k])) + 0.005) < 2e-3


def test_pattern_refit_accepts_a_real_data_floor():
    """Real HFSS data is not the synthetic 1e-10 world: parasitic couplings
    the target pattern does not carry raise the refit rms on the user's
    design (measured: seed 0.14 -> 9.7e-5, stable, correct entries) - a
    tight absolute cap rejects EVERY real fit and the bypass entries read
    as 0 while the curves look perfectly fitted.  The acceptance test must
    therefore be two-sided: under the cap AND 100x better than the seed
    (or the seed already at the floor).

    NOTE (2026-10-24): a SINGLE small parasitic (2,4)=0.012 does NOT put a
    floor on the refit rms - the CQ pattern's own degrees of freedom absorb
    its response and the fit converges to ~1e-11 (verified; the floor the
    docstring remembers comes from real measured data with MANY parasitics,
    not from this synthetic single-edge case).  What must hold here is the
    regression core: the refit is ACCEPTED (never cap-rejected) and stays
    far away from the wrong basin (~3e-3)."""
    cq = _cq_target()
    rng = np.random.default_rng(23)
    n2 = cq.shape[0]
    truth = cq.astype(complex)
    # moderate detuning + loss + a PARASITIC coupling outside the pattern
    for k in range(1, n2 - 1):
        truth[k, k] += rng.uniform(-0.3, 0.3) + -0.005j
    for i in range(n2):
        for j in range(i + 1, n2):
            if abs(cq[i, j]) > 1e-9:
                truth[i, j] = truth[j, i] = cq[i, j] * (
                    1.0 + rng.uniform(-0.1, 0.1))
    truth[2, 4] = truth[4, 2] = 0.012          # parasitic the pattern lacks
    c = _case_from_matrix(truth)
    res = mvf.mvf_extract(c["freq"], c["s11"], c["s21"], c["s12"], c["s22"],
                          8, 2, c["f0"], c["bw"], multistart=False)
    m_fit, rmse, ok = fit_pattern_response(res["transversal"], cq)
    # accepted, and far below the wrong-basin 3e-3 (a stalled/mis-basin fit)
    assert rmse < 1e-3, rmse
    assert ok, ("a converged fit must be accepted, never cap-rejected", rmse)
    for i, j in [(1, 3), (1, 4)]:
        assert abs(float(np.real(m_fit[i, j]))
                   - float(np.real(truth[i, j]))) < 0.03


# ------------------------------------------------- user-selected fit window
def test_custom_window_hz_is_honoured():
    """window_hz pins the fit window: the extraction must run on exactly the
    requested frequency range and still be an identity on synthetic data."""
    c = make_case(5, zeros=(1.6, -1.6))
    win = (2.35e9, 2.65e9)
    out = vfsp.vfsp_extract(c["freq"], c["s11"], c["s21"], c["s12"], c["s22"],
                            c["order"], c["nz"], c["f0"], c["bw"],
                            window_hz=win)
    assert out["span"] == "custom"
    # the window actually used is clipped to measured points inside the
    # request: its Omega edges must lie within the requested Omega range
    wreq = mvf.lowpass_freq(np.asarray(win), c["f0"], c["bw"])
    wused = np.asarray(out["window"])
    assert wused[0] >= float(wreq[0]) - 1e-6
    assert wused[1] <= float(wreq[1]) + 1e-6
    # and the passband (|Omega| <= 1) is fully covered
    assert wused[0] <= -1.0 and wused[1] >= 1.0
    assert out["rms"] < 1e-9
    assert np.max(np.abs(np.abs(np.real(out["matrix"])) - np.abs(c["m"]))) \
        < 1e-6


def test_custom_window_omega_direct():
    """w1/w2 in normalized Omega work the same as window_hz."""
    c = make_case(4)
    out = vfsp.vfsp_extract(c["freq"], c["s11"], c["s21"], c["s12"], c["s22"],
                            c["order"], c["nz"], c["f0"], c["bw"],
                            w1=-1.8, w2=1.8)
    assert out["span"] == "custom"
    assert out["rms"] < 1e-9


def test_custom_window_too_narrow_raises():
    c = make_case(5)
    with pytest.raises(ValueError):
        vfsp.vfsp_extract(c["freq"], c["s11"], c["s21"], c["s12"], c["s22"],
                          c["order"], c["nz"], c["f0"], c["bw"],
                          window_hz=(2.495e9, 2.505e9))


def test_band_span_uses_margin_as_window():
    """span="band" maps to the old MVF semantic: passband x margin in Omega."""
    c = make_case(5)
    out = vfsp.vfsp_extract(c["freq"], c["s11"], c["s21"], c["s12"], c["s22"],
                            c["order"], c["nz"], c["f0"], c["bw"],
                            span="band", w_lim=2.5)
    assert out["span"] == "band"
    w = np.asarray(out["window"])
    assert np.max(np.abs(w)) <= 2.5 + 1e-6
    assert out["rms"] < 1e-9


def test_mvf_shim_forwards_custom_window():
    """The GUI entry point must carry span/window_hz through to VFSp."""
    c = make_case(5, zeros=(1.6, -1.6))
    out = mvf.mvf_extract(c["freq"], c["s11"], c["s21"], c["s12"], c["s22"],
                          c["order"], c["nz"], c["f0"], c["bw"],
                          span="custom", window_hz=(2.30e9, 2.70e9))
    assert out["engine"] == "vfsp"
    assert out["span"] == "custom"
    assert out["rms"] < 1e-9


# ------------------------------------------------------- monoblock uneven-Q
def _monoblock_case():
    """A physically-consistent LOSSY, DISPERSIVE monoblock-like filter.

    The response is generated with the pipeline's own cm_response_cplx (its
    C-matrix zeroes the ports; the dispersive matrix Md adds to C per
    Zhang/Seyfert/Wu TMTT 2023, M(Omega) = M0 + Omega*Md) so the model the
    extraction sees is exactly the model the data came from.  One of the
    seed's NEGATIVE (blind-hole) couplings, (2,5), carries a dispersive
    coefficient; Q_u,i and detuning are per-resonator.
    """
    from filtersyn.generalized import synthesize_general

    rng = np.random.default_rng(11)
    n, fbw = 6, 0.10
    syn = synthesize_general(n, 22.0, [-1.3, 1.7], topology="folded")
    m_l = np.real(syn.matrix).astype(complex)
    md_true = {(2, 5): 0.12}
    qu_true = [1500.0, 2200.0, 3000.0, 1800.0, 2600.0, 2100.0]
    det_true = rng.uniform(-0.02, 0.02, n)
    m_mb = m_l.copy()
    for k in range(n):
        m_mb[k + 1, k + 1] = det_true[k] - 1j / (qu_true[k] * fbw)
    md_mat = np.zeros_like(m_mb)
    for (i, j), v in md_true.items():
        md_mat[i, j] = md_mat[j, i] = v
    om = np.linspace(-4.0, 4.0, 1201)
    # full 2-port S-matrix with the pipeline's own model (C ports zeroed):
    # S = -I + 2 (G + jOm C + jM0 + jOm Md)^-1 evaluated per frequency point
    n2 = m_mb.shape[0]
    g = np.zeros((n2, n2), complex)
    g[0, 0] = g[-1, -1] = 1.0
    c = np.eye(n2, dtype=complex)
    c[0, 0] = c[-1, -1] = 0.0
    c = c + md_mat
    ap = np.linalg.inv(g[None] + (1j * om)[:, None, None] * c[None]
                       + 1j * m_mb[None])
    s11 = -1.0 + 2.0 * ap[:, 0, 0]
    s21 = 2.0 * ap[:, -1, 0]
    s12 = 2.0 * ap[:, 0, -1]
    s22 = -1.0 + 2.0 * ap[:, -1, -1]
    amp = 10 ** (-65.0 / 20.0)
    s11 = s11 + amp * (rng.standard_normal(om.size)
                       + 1j * rng.standard_normal(om.size))
    s21 = s21 + amp * (rng.standard_normal(om.size)
                       + 1j * rng.standard_normal(om.size))
    s12 = s12 + amp * (rng.standard_normal(om.size)
                       + 1j * rng.standard_normal(om.size))
    s22 = s22 + amp * (rng.standard_normal(om.size)
                       + 1j * rng.standard_normal(om.size))
    x = 0.5 * fbw * om
    f = 2.0e9 * (x + np.sqrt(x * x + 1.0))   # exact inverse of lowpass_freq
    return m_l, f, s11, s21, s12, s22, qu_true, det_true, fbw, md_true


def test_monoblock_uneven_q_extraction_recovers_per_resonator_q():
    """filter_type='monoblock' must fit the lossy + dispersive data with
    real M0 couplings, an Omega-linear Md on the blind-hole (negative)
    couplings, and a complex diagonal (one Q per resonator).

    The raw VFSp chain alone cannot do this: its Feldtkeller identity
    E*T = F*F22 - P^2 is lossless-only, so on genuinely lossy data the
    fit degrades - the refit is seeded with the step-(1) synthesis matrix.
    """
    m_l, f, s11, s21, s12, s22, qu_true, det_true, fbw, md_true = \
        _monoblock_case()
    res = vfsp.vfsp_extract(f, s11, s21, s12, s22, 6, 2, 2.0e9, 2.0e9 * 0.10,
                            filter_type="monoblock", m_seed=m_l)
    assert res["filter_type"] == "monoblock" and res["uneven_q"] is True
    assert res["passive"] and res["split_ok"]
    assert res["rms_inband"] < 5e-3, "dispersive fit must reproduce the data"
    r = res.get("refine") or {}
    assert r.get("improved"), f"refit should improve: {r}"
    # the dispersive coefficient is recovered on the right edge
    md_fit = res.get("md") or {}
    assert "2-5" in md_fit, f"auto rule should pick the negative coupling: {md_fit}"
    assert abs(md_fit["2-5"] - md_true[(2, 5)]) < 0.03, md_fit
    for got, want in zip(res["qu"], qu_true):
        assert got is not None and abs(got - want) / want < 0.15, \
            f"Q_u {got} vs true {want}"
    dt = np.asarray(res["detune_list"], float)
    # 1e-2 not 5e-3: the Md on the neighbouring negative coupling and the
    # diagonal sit in a mild near-degeneracy (fit rms is at the noise floor
    # with either assignment) - detuning stays tuning-grade accurate
    assert np.max(np.abs(dt - det_true)) < 1e-2
    # physical manifold: couplings real, loss negative-imaginary only
    m = np.asarray(res["matrix"], complex)
    assert float(np.max(np.abs(np.imag(m - np.diag(np.diag(m)))))) < 1e-9
    assert all(np.imag(m[k, k]) <= 1e-12 for k in range(1, m.shape[0] - 1))


def test_standard_mode_unchanged_on_lossless_data():
    """filter_type='standard' keeps the historical behaviour: lossless
    matrix, no refine step, and the extraction still converges."""
    m_l, f, s11, s21, s12, s22, _q, _d, fbw, _mdt = _monoblock_case()
    # lossless twin of the same filter
    m_real = np.real(m_l)
    om = np.linspace(-4.0, 4.0, 1201)
    a11, a21 = cm_response_cplx(m_real, om)
    rng = np.random.default_rng(7)
    amp = 10 ** (-70.0 / 20.0)
    a11 = a11 + amp * (rng.standard_normal(om.size)
                       + 1j * rng.standard_normal(om.size))
    a21 = a21 + amp * (rng.standard_normal(om.size)
                       + 1j * rng.standard_normal(om.size))
    x = 0.5 * fbw * om
    f2 = 2.0e9 * (x + np.sqrt(x * x + 1.0))
    res = vfsp.vfsp_extract(f2, a11, a21, a21.copy(), a11.copy(), 6, 2,
                       2.0e9, 2.0e9 * 0.10, filter_type="standard",
                       multistart=False)
    assert res["filter_type"] == "standard" and res["uneven_q"] is False
    assert res.get("refine") is None
    assert res["rms_inband"] is not None and res["rms_inband"] < 5e-2


# ------------------------------------- CWG same-side zeros, capacitive 3-5
def _cwg_case():
    """The user's CWG filter: 5 cavities, zero paths 2-5 / 3-5, CAPACITIVE
    (dispersive) coupling on 3-5, same-side zeros - a single-skirt CQ.

    Same-side zeros make BOTH bypass couplings positive, so the default
    auto_neg Md rule (negative couplings only, the MDR blind-hole physics)
    places NO dispersive term at all and the LM compensates the Omega*Md
    by detuning the resonators - the extracted physical parameters (Q,
    detuning, couplings) come out wrong even though the in-band curves
    still look fitted.
    """
    from filtersyn.topology import synthesize_custom

    rng = np.random.default_rng(2026)
    f0, bw = 1.6e9, 100e6
    fbw = bw / f0
    syn = synthesize_custom(5, 22.0, [1.3, 1.9], [(2, 5), (3, 5)])
    m_seed = np.real(syn.matrix).astype(complex)
    assert m_seed[3, 5] > 0 and m_seed[2, 5] > 0, \
        "same-side zeros must make the bypass couplings positive"
    md_true = 0.10
    qu_true = 6000.0
    det_true = rng.uniform(-0.015, 0.015, 5)
    m_true = m_seed.copy()
    for k in range(5):
        m_true[k + 1, k + 1] = det_true[k] - 1j / (qu_true * fbw)
    md_mat = np.zeros_like(m_true)
    md_mat[3, 5] = md_mat[5, 3] = md_true
    om = np.linspace(-4.0, 4.0, 1201)
    n2 = m_true.shape[0]
    g = np.zeros((n2, n2), complex)
    g[0, 0] = g[-1, -1] = 1.0
    c = np.eye(n2, dtype=complex)
    c[0, 0] = c[-1, -1] = 0.0
    c = c + md_mat
    ap = np.linalg.inv(g[None] + (1j * om)[:, None, None] * c[None]
                       + 1j * m_true[None])
    s11 = -1.0 + 2.0 * ap[:, 0, 0]
    s21 = 2.0 * ap[:, -1, 0]
    s12 = 2.0 * ap[:, 0, -1]
    s22 = -1.0 + 2.0 * ap[:, -1, -1]
    amp = 10 ** (-65.0 / 20.0)
    for arr in (s11, s21, s12, s22):
        arr += amp * (rng.standard_normal(om.size)
                      + 1j * rng.standard_normal(om.size))
    x = 0.5 * fbw * om
    f = f0 * (x + np.sqrt(x * x + 1.0))
    return m_seed, det_true, f, s11, s21, s12, s22, md_true, qu_true, fbw


def test_cwg_same_side_zeros_designated_md_edges():
    """md_edges=[(3,5)] must model the capacitive path's dispersion.

    Without the designation the default auto_neg rule leaves Md empty and
    the fit compensates by detuning (detune error ~0.14 = 14% of a
    bandwidth, M25 off by 30%); with it the physical parameters come out
    tuning-grade.
    """
    m_seed, det_true, f, s11, s21, s12, s22, md_true, _qu, _fbw = _cwg_case()
    res = vfsp.vfsp_extract(f, s11, s21, s12, s22, 5, 2, 1.6e9, 1.0e8,
                            filter_type="monoblock", m_seed=m_seed,
                            md_edges=[(3, 5)])
    assert res["rms_inband"] < 5e-3
    md_fit = res.get("md") or {}
    assert "3-5" in md_fit and abs(md_fit["3-5"] - md_true) < 0.05, md_fit
    # the dispersive path pulled into the model keeps the parameters
    # physical: detuning within 4% of a bandwidth (the un-designated fit
    # drifts to ~0.14), M25 within 0.03 of the synthesis value
    dt = np.asarray(res["detune_list"], float)
    assert np.max(np.abs(dt - det_true)) < 0.04
    assert abs(float(np.real(res["matrix"][2, 5]))
               - float(np.real(m_seed[2, 5]))) < 0.03


def test_cwg_same_side_zeros_default_auto_neg_leaves_md_empty():
    """Documents the pitfall: positive bypass couplings get no Md by default.

    The in-band curves still fit (the LM has enough freedom to compensate
    in-band), but the extracted detuning is garbage - which is exactly the
    '拟合不太准' the user sees on real CWG data, where the compensation is
    never as clean as on this synthetic model.
    """
    m_seed, _det, f, s11, s21, s12, s22, _md, _qu, _fbw = _cwg_case()
    res = vfsp.vfsp_extract(f, s11, s21, s12, s22, 5, 2, 1.6e9, 1.0e8,
                            filter_type="monoblock", m_seed=m_seed)
    assert res.get("md") == {}, "auto_neg must not place Md on positive M"


def test_monoblock_refine_bounds_prevent_garbage():
    """A resonance far OUTSIDE the fit window must not blow the matrix up.

    The user's symptom: 'cavity 5 flies to 10000+'.  The unconstrained LM
    'solves' an out-of-window resonance by detuning it to 1e4 (the residual
    barely cares once the pole is gone).  The projected bounds turn that into
    a VISIBLE failure: the matrix stays on the physical manifold and the
    refine reports which parameters hit their bounds.
    """
    from filtersyn.topology import synthesize_custom
    from filtersyn.hfss.vfsp import (DET_LIM, LOSS_LIM, M_LIM,
                                     _monoblock_refine)

    syn = synthesize_custom(5, 22.0, [1.3, 1.9], [(2, 5), (3, 5)])
    m_seed = np.real(syn.matrix).astype(complex)
    m_true = m_seed.copy()
    for k in range(5):
        m_true[k + 1, k + 1] = -1j / (6000.0 * 0.10)
    m_true[5, 5] = 200.0 - 1j / (6000.0 * 0.10)   # dead cavity, far outside
    om = np.linspace(-6.0, 6.0, 601)
    s11, s21 = cm_response_cplx(m_true, om)
    m0, md, info = _monoblock_refine(
        m_seed, om, s11, s21, seed=m_seed, md_edges=[(3, 5)])
    m = np.asarray(m0, complex)
    off = m - np.diag(np.diag(m))
    assert float(np.max(np.abs(off))) <= M_LIM + 1e-9
    dg = m[np.diag_indices_from(m)]
    assert float(np.max(np.abs(np.real(dg)))) <= DET_LIM + 1e-9
    assert float(np.max(np.abs(np.imag(dg)))) <= LOSS_LIM + 1e-9
    hits = info.get("bounds_hit") or []
    assert any("detune5" in h or "loss5" in h for h in hits), \
        f"expected bounds to be hit, got {hits}"
    # the seed's healthy couplings are not trashed by the dead cavity
    assert abs(float(np.real(m[2, 5])) - float(np.real(m_seed[2, 5]))) < 0.05
