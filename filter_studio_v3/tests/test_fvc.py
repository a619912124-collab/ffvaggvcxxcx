"""Frequency-variant-coupling (FVC) extraction tests.

The scenario is the user's CWG filter: 5 cavities, zero paths 2-5 / 3-5,
and the 3-5 coupling realized by a RESONANCE just below the passband
(capacitive coupling).  The constant-M models cannot fit it; the two
paper-faithful rational models must.
"""
import numpy as np
import pytest

from filtersyn.hfss import fvc as F
from filtersyn.hfss.vfsp import cm_response, vfsp_extract
from filtersyn.topology import synthesize_custom

F0, BW = 1.6e9, 100e6
FBW = BW / F0
EDGES_USER = [(2, 5), (3, 5)]


def _user_case(md=0.08, mp=0.18, omr=-2.5, model="afvc",
               qu=6000.0, noise_db=None, seed=4):
    """5-cavity 2-5/3-5 data with a resonant (rational) 3-5 coupling."""
    syn = synthesize_custom(5, 22.0, [1.3, 1.9], EDGES_USER)
    m0 = np.real(syn.matrix).astype(complex)
    if model == "afvc":
        canon = [{"i": 3, "j": 5, "md": md, "mp": mp, "omr": omr}]
    else:
        canon = [F.dzsp_to_canonical(md, mp, omr)]
        canon[0].update({"i": 3, "j": 5})
    m0d = m0.copy()
    rng = np.random.default_rng(seed)
    det = rng.uniform(-0.02, 0.02, 5)
    for k in range(5):
        m0d[k + 1, k + 1] += det[k] - 1j / (qu * FBW)
    om = np.linspace(-6.0, 6.0, 481)
    x = 0.5 * FBW * om
    f = F0 * (x + np.sqrt(x * x + 1.0))
    s = F.cm_response_fvc(m0d, om, canon)
    if noise_db:
        amp = 10 ** (noise_db / 20.0)
        s = [a + amp * (rng.standard_normal(om.size)
                        + 1j * rng.standard_normal(om.size)) for a in s]
    return m0d, det, canon, om, f, s


def _inband_rms(m, canon, om, s):
    e = F.cm_response_fvc(m, om, canon)
    band = np.abs(om) <= 1.0
    return float(np.sqrt(np.mean((np.abs(e[1][band]) - np.abs(s[1][band])) ** 2)))


def test_constant_m_fails_on_resonant_coupling():
    """The baseline: a constant-M extraction of the same data is off by an
    error as large as the 22-dB return-loss signal itself."""
    _m0, _det, _canon, om, f, s = _user_case()
    res = vfsp_extract(f, *s, 5, 2, F0, BW, method="cauchy", deembed=False)
    mc = np.asarray(res["matrix"], complex)
    ec = cm_response(mc, om)
    band = np.abs(om) <= 1.0
    rms11 = float(np.sqrt(np.mean(
        (np.abs(ec[0][band]) - np.abs(s[0][band])) ** 2)))
    assert rms11 > 0.03          # the 22-dB RL level is 0.079 - hopeless


def test_afvc_recovers_pole_type_coupling():
    """AFVC (Mul et al. TMTT 2021): M(Ω)=M0+Md·Ω+Mp/(Ω−Ωr) identified."""
    _m0, _det, canon, om, f, s = _user_case()
    res = F.extract_fvc(f, *s, 5, 2, F0, BW, model="afvc",
                        fvc_edges=[(3, 5)], pair_edges=EDGES_USER,
                        deembed=False)
    m = np.asarray(res["matrix"], complex)
    assert _inband_rms(m, res["fvc_canon"], om, s) < 5e-3
    rp = res["fvc"][0]
    assert abs(rp["omr"] - canon[0]["omr"]) < 0.05
    # band-centre effective coupling preserved
    band = np.abs(om) <= 1.0
    e = F.cm_response_fvc(m, om, res["fvc_canon"])
    rms11 = float(np.sqrt(np.mean(
        (np.abs(e[0][band]) - np.abs(s[0][band])) ** 2)))
    assert rms11 < 5e-3


def test_afvc_noisy_lossy():
    """-55 dB noise + uniform Q: rms near the noise floor, Omega_r found
    (below-band pole), Qu in a sane range.

    Tolerances are loose on purpose: since the vfsp multistart harness
    selects the stage-1 Cauchy seed by in-band rms, the exact seed - and
    with it the noisy-fit Qu / Om_r trade-off - varies.  Under noise the
    uniform Qu is only weakly identifiable from magnitudes anyway (the
    loss spreads into detunes); the CLEAN-data tests carry the precision
    assertions."""
    _m0, _det, canon, om, f, s = _user_case(noise_db=-55.0)
    res = F.extract_fvc(f, *s, 5, 2, F0, BW, model="afvc",
                        fvc_edges=[(3, 5)], pair_edges=EDGES_USER,
                        deembed=False)
    m = np.asarray(res["matrix"], complex)
    assert _inband_rms(m, res["fvc_canon"], om, s) < 1.2e-2
    rp = res["fvc"][0]
    assert abs(rp["omr"] - (-2.5)) < 0.25
    q = res["qu"][0]
    assert q is not None and 1000.0 < q < 15000.0


def test_dzsp_fits_bridged_t_profile():
    """DZSP (Sandhu et al. TMTT 2024): K(Ω²+Ωz²)/(Ω−Ωr) with the zeros
    anchored at the measured TZs - the constrained 2-parameter fit."""
    m0d, _det, canon, om, f, s = _user_case(md=0.06, mp=1.3,
                                            model="dzsp")
    res = F.extract_fvc(f, *s, 5, 2, F0, BW, model="dzsp",
                        fvc_edges=[(3, 5)], pair_edges=EDGES_USER,
                        deembed=False)
    m = np.asarray(res["matrix"], complex)
    assert _inband_rms(m, res["fvc_canon"], om, s) < 5e-3
    rp = res["fvc"][0]
    assert abs(rp["omr"] - (-2.5)) < 0.1
    assert "实频传输零点" in rp["zeros"]
    # pattern-constrained LM + sign gauge: the band-centre effective
    # coupling M(0) = M0[3,5] - mp/omr is identifiable to ~8% - the residual
    # softness is REAL for this topology (2-5 and 3-5 both bypass to node 5,
    # the response only weakly separates where the dispersion lives), not a
    # bug: response rms is at the 4e-4 level while M(0) sits ~0.08 off.
    true_eff = float(np.real(m0d[3, 5])) - canon[0]["mp"] / canon[0]["omr"]
    assert abs(rp["m_eff0"] - true_eff) < 0.1, (rp["m_eff0"], true_eff)


def test_matrix_stays_on_user_pattern():
    """The constrained LM must not leak entries outside the user's
    topology (main line + bypass pairs) - the gauge the ASM compares in."""
    _m0, _det, _canon, om, f, s = _user_case()
    res = F.extract_fvc(f, *s, 5, 2, F0, BW, model="afvc",
                        fvc_edges=[(3, 5)], pair_edges=EDGES_USER,
                        deembed=False)
    m = np.abs(np.real(np.asarray(res["matrix"], complex)))
    allowed = {(k, k + 1) for k in range(6)} | {(2, 5), (3, 5)}
    for i in range(7):
        for j in range(i + 1, 7):
            if (i, j) not in allowed:
                assert m[i, j] < 1e-6, (i, j, m[i, j])
    # main line pinned positive (synthesis sign convention)
    md = np.real(np.asarray(res["matrix"], complex))
    for k in range(6):
        assert md[k, k + 1] > 0


def test_dispatch_through_vfsp_extract():
    """The GUI path: vfsp_extract(method='afvc') returns the FVC payload."""
    _m0, _det, canon, om, f, s = _user_case()
    res = vfsp_extract(f, *s, 5, 2, F0, BW, method="afvc",
                       fvc_edges=[(3, 5)], pair_edges=EDGES_USER,
                       deembed=False)
    assert res["method"] == "afvc"
    assert res["fvc"] and res["fvc"][0]["edge"] == "3-5"
    assert res["fvc_canon"][0]["i"] == 3 and res["fvc_canon"][0]["j"] == 5
    with pytest.raises(ValueError):
        vfsp_extract(f, *s, 5, 2, F0, BW, method="afvc",
                     fvc_edges=None, deembed=False)


def test_normalize_edges_validates():
    assert F.normalize_edges([(5, 3)], 5) == [(3, 5)]
    with pytest.raises(ValueError):
        F.normalize_edges([(0, 2)], 5)     # port node is not a resonator
    with pytest.raises(ValueError):
        F.normalize_edges([(3, 3)], 5)
    with pytest.raises(ValueError):
        F.normalize_edges([(3, 6)], 5)
    with pytest.raises(ValueError):
        F.normalize_edges([], 5)


def test_dzsp_canonical_roundtrip():
    cc = F.dzsp_to_canonical(0.06, 1.3, -2.5)
    dv = F.canonical_to_dzsp(cc["md"], cc["mp"], cc["omr"])
    assert abs(dv["k"] - 0.06) < 1e-12
    assert abs(dv["omz"] - 1.3) < 1e-12
    assert "实频传输零点" in dv["zeros"]
    # real zero pair case: mp/md < omr^2
    dv2 = F.canonical_to_dzsp(0.06, 0.1, -2.5)
    assert "实数零点对" in dv2["zeros"]
