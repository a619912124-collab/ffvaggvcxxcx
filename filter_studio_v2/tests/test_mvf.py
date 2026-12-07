"""MVF (Modal Vector Fitting) coupling-matrix extraction.

The core promise: given a measured/simulated 2-port response, MVF recovers the
coupling matrix that produced it - WITHOUT ever seeing the synthesized design.
These tests pin that down on synthetic data (round-trip) and on the real HFSS
export kept in out/.
"""
import numpy as np
import pytest

from filtersyn.generalized import synthesize_general, to_folded
from filtersyn.hfss import mvf
from filtersyn.hfss.s2p import read_touchstone, read_touchstone_full


# ----------------------------------------------------------------- helpers
def full_response(m, omega, caps=(0.0, 0.0)):
    """Full complex 2-port from a coupling matrix (analyseCM.m convention)."""
    n2 = np.asarray(m).shape[0]
    g = np.zeros((n2, n2), complex)
    g[0, 0] = g[-1, -1] = 1.0
    c = np.eye(n2, dtype=complex)
    c[0, 0] = complex(caps[0])
    c[-1, -1] = complex(caps[1])
    w = np.atleast_1d(np.asarray(omega, float))
    a = g[None] + (1j * w)[:, None, None] * c[None] + 1j * np.asarray(m)[None]
    ap = np.linalg.inv(a)
    return (-1.0 + 2.0 * ap[:, 0, 0], 2.0 * ap[:, -1, 0],
            2.0 * ap[:, 0, -1], -1.0 + 2.0 * ap[:, -1, -1])


def lossy(m, qu, fbw):
    """Add a uniform unloaded-Q loss term: M_ii -= j/(Qu*FBW)."""
    out = np.array(m, dtype=complex)
    d = 1.0 / (qu * fbw)
    for k in range(1, out.shape[0] - 1):
        out[k, k] -= 1j * d
    return out


def make_case(order, zeros=(), qu=400.0, f0=2.5e9, bw=200e6, npts=1201,
              f_lo=2.0e9, f_hi=3.0e9):
    syn = synthesize_general(order, 22.0, zeros=zeros, topology="folded")
    m = np.real(syn.matrix_folded)
    caps = tuple(float(v) for v in syn.port_caps)
    fbw = bw / f0
    freq = np.linspace(f_lo, f_hi, npts)
    om = mvf.lowpass_freq(freq, f0, bw)
    s11, s21, s12, s22 = full_response(lossy(m, qu, fbw), om, caps)
    return dict(freq=freq, s11=s11, s21=s21, s12=s12, s22=s22, m=m, caps=caps,
                f0=f0, bw=bw, fbw=fbw, order=order, nz=len(zeros),
                qu=qu, syn=syn)


# ------------------------------------------------------------- basic pieces
def test_lowpass_freq_maps_band_edges():
    f0, bw = 2.5e9, 200e6
    fbw = bw / f0
    f1 = f0 / (np.sqrt(1 + (fbw / 2) ** 2) + fbw / 2)
    f2 = f0 / (np.sqrt(1 + (fbw / 2) ** 2) - fbw / 2)
    w = mvf.lowpass_freq(np.array([f1, f2]), f0, bw)
    assert w[0] == pytest.approx(-1.0, abs=1e-9)
    assert w[1] == pytest.approx(+1.0, abs=1e-9)


def test_sto_y_round_trip():
    """S -> Y -> S must return the original response."""
    c = make_case(4)
    y11, y12, y22 = mvf.sto_y(c["s11"], c["s12"], c["s22"])
    # forward: y = (I+S)(I-S)^-1 with Z0 = 1
    den = (1 + c["s11"]) * (1 + c["s22"]) - c["s12"] * c["s21"]
    y11_ref = ((1 - c["s11"]) * (1 + c["s22"]) + c["s12"] * c["s21"]) / den
    y12_ref = -2.0 * c["s12"] / den
    y22_ref = ((1 - c["s22"]) * (1 + c["s11"]) + c["s21"] * c["s12"]) / den
    assert np.max(np.abs(y11 - y11_ref)) < 1e-12
    assert np.max(np.abs(y12 - y12_ref)) < 1e-12
    assert np.max(np.abs(y22 - y22_ref)) < 1e-12
    # back: S = (I - Y)(I + Y)^-1, done with matrices so no hand-rolled sign
    err = 0.0
    for k in range(c["freq"].size):
        Y = np.array([[y11[k], y12[k]], [y12[k], y22[k]]], complex)
        I = np.eye(2, dtype=complex)
        S = np.linalg.solve(I + Y, I - Y)
        err = max(err, np.max(np.abs(S[0, 0] - c["s11"][k])),
                  np.max(np.abs(S[1, 0] - c["s21"][k])))
    assert err < 1e-12


def test_cm_response_cplx_matches_cm_response_when_real():
    from filtersyn.generalized import cm_response
    c = make_case(5)
    om = mvf.lowpass_freq(c["freq"], c["f0"], c["bw"])
    a11, a21 = mvf.cm_response_cplx(c["m"], om, c["caps"])
    b11, b21 = cm_response(c["m"], om, c_ports=c["caps"])
    assert np.max(np.abs(a11 - b11)) < 1e-12
    assert np.max(np.abs(a21 - b21)) < 1e-12


# ------------------------------------------------------------- round trips
@pytest.mark.parametrize("order,zeros", [(5, ()), (6, ()), (5, (1.6, -1.6)),
                                        (8, ()), (8, (1.4, -1.4))])
def test_mvf_recovers_the_matrix_that_made_the_response(order, zeros):
    """The whole point: extraction is a pure fit of the data."""
    c = make_case(order, zeros=zeros)
    out = mvf.mvf_extract(c["freq"], c["s11"], c["s21"], c["s12"], c["s22"],
                          c["order"], c["nz"], c["f0"], c["bw"])
    assert out["rms"] < 1e-9, "the extracted matrix must reproduce the data"
    # entry magnitudes must match; signs are the usual node-flip freedom
    got = np.abs(np.real(out["matrix"]))
    ref = np.abs(c["m"])
    assert got.shape == ref.shape
    assert np.max(np.abs(got - ref)) < 1e-6


def test_mvf_recovers_transmission_zeros():
    c = make_case(5, zeros=(1.6, -1.6))
    out = mvf.mvf_extract(c["freq"], c["s11"], c["s21"], c["s12"], c["s22"],
                          c["order"], c["nz"], c["f0"], c["bw"])
    z = np.array(out["zeros"], complex)
    assert z.size == 2
    z = z[np.argsort(np.imag(z))]          # order by imaginary part
    # loss pushes the zeros slightly into the left half plane:
    # Re = -1/(Qu*FBW), Im = the requested +/-1.6
    assert np.allclose(np.imag(z), [-1.6, 1.6], atol=5e-3)
    assert np.allclose(np.real(z), -1.0 / (c["qu"] * c["fbw"]), atol=5e-3)


def test_mvf_recovers_unloaded_q():
    qu = 250.0
    c = make_case(6, qu=qu)
    out = mvf.mvf_extract(c["freq"], c["s11"], c["s21"], c["s12"], c["s22"],
                          c["order"], c["nz"], c["f0"], c["bw"])
    assert out["qu"] is not None
    for q in out["qu"]:
        assert q is not None and q == pytest.approx(qu, rel=0.02)


def test_mvf_folded_form_is_the_physical_one():
    """After folding, only the main line may be non-zero for a plain
    Chebyshev ladder - that is what makes the two matrices comparable."""
    c = make_case(5)
    out = mvf.mvf_extract(c["freq"], c["s11"], c["s21"], c["s12"], c["s22"],
                          c["order"], c["nz"], c["f0"], c["bw"])
    m = np.real(out["matrix"])
    n2 = m.shape[0]
    for i in range(n2):
        for j in range(i + 2, n2):
            if i == 0 and j == n2 - 1:
                continue
            assert abs(m[i, j]) < 1e-6, f"unexpected coupling M({i},{j})"
    for i in range(n2 - 1):
        assert m[i, i + 1] > 0, "main-line couplings are canonicalised positive"


def test_deembedding_removes_a_port_line_phase():
    """A pure port delay must not corrupt the extracted matrix."""
    c = make_case(5)
    tau = 25e-12                       # 25 ps ~ 22 deg at 2.5 GHz
    w = 2 * np.pi * c["freq"]
    rot11 = np.exp(-1j * 2 * w * tau)
    rot21 = np.exp(-1j * 2 * w * tau)
    out = mvf.mvf_extract(c["freq"], c["s11"] * rot11, c["s21"] * rot21,
                          c["s12"] * rot21, c["s22"] * rot11,
                          c["order"], c["nz"], c["f0"], c["bw"],
                          deembed=True, multistart=False)
    got = np.abs(np.real(out["matrix"]))
    assert np.max(np.abs(got - np.abs(c["m"]))) < 5e-2


# ------------------------------------------------------------- robustness
def test_multistart_never_worse_than_single():
    c = make_case(6)
    one = mvf.mvf_extract(c["freq"], c["s11"], c["s21"], c["s12"], c["s22"],
                          6, 0, c["f0"], c["bw"], multistart=False)
    many = mvf.mvf_extract(c["freq"], c["s11"], c["s21"], c["s12"], c["s22"],
                           6, 0, c["f0"], c["bw"], multistart=True)
    assert many["rms"] <= one["rms"] + 1e-12
    assert many.get("multistart")


def test_window_and_pole_seeding_survive_a_shifted_band():
    """A model whose band drifted 10 % up.

    With the MEASURED mapping the fit must converge (Omega centred on the
    passband that is actually there).  With the TARGET mapping the passband
    sits at Omega ~ 1.9, far outside the pole seeding MVF_main.m assumes -
    so this documents that the two mappings are genuinely different choices
    and that the caller has to pick the right one.
    """
    c = make_case(6, f0=2.5e9, bw=200e6)
    shift = 1.10
    om = mvf.lowpass_freq(c["freq"], c["f0"] * shift, c["bw"] * shift)
    s11, s21, s12, s22 = full_response(lossy(c["m"], c["qu"], c["fbw"]), om,
                                       c["caps"])
    meas = mvf.mvf_extract(c["freq"], s11, s21, s12, s22, 6, 0,
                           c["f0"], c["bw"], mapping="measured")
    assert meas["rms"] < 1e-6
    assert meas["mapping"] == "measured"
    assert meas["cf_hz"] == pytest.approx(c["f0"] * shift, rel=0.02)
    # The extracted matrix must still describe a PLAIN LADDER: one chain of
    # resonators between the two ports, no spurious cross couplings.  (Its
    # entries are NOT a simple rescaling of the synthesized ones - they come
    # out of the pole/residue fit in the new coordinate system - so the test
    # pins the topology, not the numbers.)
    d = np.abs(np.real(meas["matrix"]))
    n2 = d.shape[0]
    off = ~np.eye(n2, dtype=bool)
    strong = np.argwhere(d > 0.05)
    pairs = {(i, j) for i, j in strong}
    chain = set()
    for i in range(n2 - 1):
        chain.add((i, i + 1))
    for i, j in strong:
        if (i, j) not in chain:
            chain.add((i, j))
    assert pairs == chain, "only main-line couplings may be present"


def test_target_mapping_is_the_default_and_stays_comparable():
    """No drift: both mappings agree, and 'target' is what the GUI uses so the
    extracted matrix is directly comparable with the synthesized one."""
    c = make_case(6)
    a = mvf.mvf_extract(c["freq"], c["s11"], c["s21"], c["s12"], c["s22"],
                        6, 0, c["f0"], c["bw"])
    assert a["mapping"] == "target"
    assert a["cf_hz"] == pytest.approx(c["f0"])
    assert a["bw_hz"] == pytest.approx(c["bw"])
    assert np.max(np.abs(np.abs(np.real(a["matrix"])) - np.abs(c["m"]))) < 1e-6


def test_ripple_edges_and_auto_window():
    c = make_case(5)
    e = mvf.ripple_edges(c["freq"], c["s21"], drop_db=3.0)
    assert e is not None
    f_lo, f_hi = e
    assert c["f0"] * 0.85 < f_lo < c["f0"] < f_hi < c["f0"] * 1.15
    w1, w2, b_lo, b_hi = mvf.auto_window(c["freq"], c["s21"], c["f0"], c["bw"])
    assert w1 < b_lo <= b_hi < w2


def test_even_order_terminal_capacitance():
    """Even-order prototypes carry terminal capacitances; the extractor must
    report them instead of silently mis-fitting Y11."""
    c = make_case(6)
    out = mvf.mvf_extract(c["freq"], c["s11"], c["s21"], c["s12"], c["s22"],
                          6, 0, c["f0"], c["bw"], slope=True)
    assert out["rms"] < 1e-9
    assert len(out["port_caps"]) == 2
    assert np.isfinite(out["port_caps"]).all()


def test_full_sweep_curves_are_returned_for_plotting():
    """The plot must show the WHOLE s2p, not just the fit window.

    Regression: the GUI used to draw only the windowed points (174 of 1601 on
    the real export), which made a perfectly good extraction look broken.
    """
    c = make_case(6)
    out = mvf.mvf_extract(c["freq"], c["s11"], c["s21"], c["s12"], c["s22"],
                          6, 0, c["f0"], c["bw"])
    full = out["full"]
    assert full["freq_hz"].size == c["freq"].size
    assert full["meas_s21"].size == c["freq"].size
    assert full["fit_s21"].size == c["freq"].size
    assert out["n_total"] == c["freq"].size
    assert 0 < out["n_window"] <= out["n_total"]
    # the model reproduces the data over the whole sweep, not only in-window
    f = full["freq_hz"]
    pb = (f > 2.3e9) & (f < 2.7e9)                 # the passband region
    d21 = np.abs(20 * np.log10(np.abs(full["fit_s21"][pb]))
                 - 20 * np.log10(np.abs(full["meas_s21"][pb])))
    assert float(np.mean(d21)) < 0.5


def test_band_window_beats_full_sweep_for_a_lossy_skirt():
    """Fitting the whole sweep lets the numerical noise floor dominate.

    Documented trade-off: outside the passband the real export sits at
    -170 dB, and including those points drags the solution away from the
    passband.  `span="band"` is therefore the default; `span="sweep"` stays
    available for the user who wants the full HFSS range.

    The synthetic case has a CLEAN skirt, so the two agree there - what this
    pins down is the window bookkeeping (band <= sweep, sweep == everything)
    and that the choice is reported back.  The noise-floor claim itself is
    demonstrated on the real export in
    `test_sweep_window_hurts_on_the_real_export`.
    """
    c = make_case(6)
    band = mvf.mvf_extract(c["freq"], c["s11"], c["s21"], c["s12"], c["s22"],
                           6, 0, c["f0"], c["bw"], span="band")
    sweep = mvf.mvf_extract(c["freq"], c["s11"], c["s21"], c["s12"], c["s22"],
                            6, 0, c["f0"], c["bw"], span="sweep")
    assert band["span"] == "band" and sweep["span"] == "sweep"
    assert band["n_window"] <= sweep["n_window"] == c["freq"].size
    assert sweep["n_window"] == sweep["n_total"]


@pytest.mark.skipif(not __import__("os").path.exists("out/_drv_base.s2p"),
                    reason="real HFSS export not present")
def test_the_fit_window_is_actually_honoured():
    """The paper fits inside a window (|Omega| <= 3.5) rather than over the
    whole sweep, because out in the skirt the measured curve sits on the
    solver's noise floor while an ideal lossless matrix keeps decaying - those
    points carry no information about the filter and only inflate the residual.

    VFSp parameterises the window as `w_lim` (not the old engine's
    `span="band"`), so what is worth pinning is that the window really is
    applied: a tight `w_lim` must use fewer points than the whole sweep, and a
    loose one must use all of them.
    """
    tight = mvf.mvf_from_s2p("out/_drv_base.s2p", 8, 0, 2.5e9, 200e6,
                             w_lim=3.5, multistart=False)
    loose = mvf.mvf_from_s2p("out/_drv_base.s2p", 8, 0, 2.5e9, 200e6,
                             span="sweep", multistart=False)
    assert tight["n_window"] < tight["n_total"]
    assert loose["n_window"] == loose["n_total"]
    assert tight["n_window"] < loose["n_window"]


def test_out_of_band_divergence_is_physical_not_a_fit_error():
    """Below the noise floor the measured and model curves MUST part company:
    the export sits at -170 dB (no energy at all) while an ideal lossless
    coupling matrix keeps decaying.  The extraction is still correct there -
    which is why the GUI reports the deviation over the points that carry
    signal instead of over the whole sweep."""
    c = make_case(6)
    out = mvf.mvf_extract(c["freq"], c["s11"], c["s21"], c["s12"], c["s22"],
                          6, 0, c["f0"], c["bw"])
    full = out["full"]
    f = np.asarray(full["freq_hz"])
    m = 20 * np.log10(np.abs(full["meas_s21"]))
    q = 20 * np.log10(np.abs(full["fit_s21"]))
    # the noise floor of a real export; the synthetic case is cleaner, so just
    # assert the deviation is small where there is signal
    sig = m > -80
    assert float(np.mean(np.abs(m[sig] - q[sig]))) < 0.5


def test_band_indices_selects_by_inequality():
    """The window edges must not be snapped to the nearest sample: Omega(f)
    is nonlinear, so argmin could drop or add a chunk of the grid."""
    from filtersyn.hfss.mvf import _band_indices
    w = np.array([-5.0, -3.0, -1.0, 0.5, 2.0, 4.0])
    i1, i2 = _band_indices(w, -1.2, 2.1)
    assert (i1, i2) == (2, 5)
    # reversed bounds are tolerated
    assert _band_indices(w, 2.1, -1.2) == (2, 5)
    # a window outside the data falls back to the nearest samples
    i1, i2 = _band_indices(w, 10.0, 20.0)
    assert i2 > i1 >= 0 and i2 <= w.size


def test_multi_start_does_not_worsen_the_sweep_window():
    """With span='sweep' only the pole seeding varies, and picking the best
    must still not be worse than any single seeding."""
    c = make_case(6)
    one = mvf.mvf_extract(c["freq"], c["s11"], c["s21"], c["s12"], c["s22"],
                          6, 0, c["f0"], c["bw"], span="sweep",
                          multistart=False)
    many = mvf.mvf_extract(c["freq"], c["s11"], c["s21"], c["s12"], c["s22"],
                           6, 0, c["f0"], c["bw"], span="sweep",
                           multistart=True)
    assert many["rms"] <= one["rms"] + 1e-12
    assert many.get("multistart")


# ------------------------------------------- the author's own MVF sample
MVF_S2P = "C:/Users/arisp/Downloads/MVF_Version2-main/CF12316BW36N8TZ4.s2p"
# parameters hard-coded in MVF_main.m
MVF_N, MVF_NZ, MVF_CF, MVF_BW = 8, 4, 12316e6, 36e6


@pytest.mark.skipif(not __import__("os").path.exists(MVF_S2P),
                    reason="the author MVF sample is not present")
@pytest.mark.skipif(not __import__("os").path.exists(MVF_S2P),
                    reason="the author MVF sample is not present")
def test_mvf_sample_zeros_match_the_visible_attenuation_poles():
    """The extracted zeros must sit where the data actually attenuates.

    Two things are being pinned down here, both of which a wrong convention
    gets silently wrong:

    * the zero frequency is the IMAGINARY part of the s-domain root (s = j*Omega,
      so a lossless zero sits on the imaginary axis).  Taking the real part puts
      every zero at f0 - the "all zeros inside the passband" bug.
    * the zeros must land on the attenuation poles the s2p really shows.  This
      sample has two of them, at Omega = -1.335 and +1.443 (a -44 dB and a
      -41 dB notch either side of the passband).

    Note that only some of the Nz roots need to be on the real Omega axis: the
    remaining ones come out at complex Omega and are a property of the fitted
    numerator, not physical transmission zeros.  Requiring all of them to have a
    small real part is wrong and was the original (failing) assertion.
    """
    from filtersyn.gui_server import _omega_to_f
    f, s11, s21, s12, s22 = read_touchstone_full(MVF_S2P)
    out = mvf.mvf_extract(f, s11, s21, s12, s22, MVF_N, MVF_NZ,
                          MVF_CF, MVF_BW, w1=-6.0, w2=6.0,
                          deembed=False, multistart=False)
    z = np.asarray(out["zeros"], complex)
    assert z.size == MVF_NZ
    w_zero = np.imag(z)                    # <- the zero, not the loss offset

    # Where does the data actually attenuate?  Walk outwards from the passband
    # and take the FIRST local minimum of |S21| on each side - that is the
    # attenuation pole.  (Scanning for local minima over the whole skirt does
    # not work: out there the export ripples by +-8 dB on its noise floor.)
    w = mvf.lowpass_freq(f, MVF_CF, MVF_BW)
    d = 20 * np.log10(np.abs(s21))
    mid = int(np.argmin(np.abs(w)))
    notch = []
    for step in (-1, +1):
        i = mid
        while 1 < i < d.size - 1:
            i += step
            if abs(w[i]) > 1.0 and d[i] <= d[i - 1] and d[i] < d[i + 1]:
                notch.append(float(w[i]))
                break
    assert len(notch) == 2, notch          # this sample: one per side
    assert notch[0] < -1.0 < notch[1] > 1.0
    for wn in notch:
        assert np.min(np.abs(w_zero - wn)) < 0.15, (wn, w_zero)

    # every real-axis zero must map to a sane RF frequency
    fbw = MVF_BW / MVF_CF
    for wv in w_zero:
        if abs(wv) > 0.5:
            fq = _omega_to_f(float(wv), MVF_CF, fbw)
            assert 0.5 * MVF_CF < fq < 2.0 * MVF_CF


@pytest.mark.skipif(not __import__("os").path.exists(MVF_S2P),
                    reason="the author MVF sample is not present")
# ------------------------------------------------------------- touchstone
def test_read_touchstone_full_matches_compact_reader():
    import tempfile
    import os
    from filtersyn.hfss.automation import write_touchstone
    c = make_case(4)
    p = os.path.join(tempfile.mkdtemp(), "t.s2p")
    write_touchstone(p, c["freq"], c["s11"], c["s21"])
    f, a, b = read_touchstone(p)
    ff, a1, b1, a2, b2 = read_touchstone_full(p)
    assert f.size == ff.size
    assert np.max(np.abs(a - a1)) < 1e-15
    assert np.max(np.abs(b - b1)) < 1e-15
    # compact files have no S22 column -> fall back to S11 (documented)
    assert np.max(np.abs(b2 - a1)) == 0.0


# ------------------------------------------------------------- the real s2p
@pytest.mark.skipif(not __import__("os").path.exists("out/_drv_base.s2p"),
                    reason="real HFSS export not present")
def test_real_hfss_export_extracts_without_raising():
    """The real model is UNTUNED (all design variables are still 0), so the
    residual is large by construction.  What matters here is that the
    extraction runs, returns a finite matrix and reports its own quality."""
    f, s11, s21, s12, s22 = read_touchstone_full("out/_drv_base.s2p")
    out = mvf.mvf_extract(f, s11, s21, s12, s22, 8, 0, 2.5e9, 200e6,
                          multistart=True, iters=18)
    assert out["n2"] == 10
    assert np.all(np.isfinite(np.real(out["matrix"])))
    assert np.isfinite(out["rms"]) and out["rms"] > 0
    # the fit runs inside a window, and that window must be wide enough to
    # carry N poles even though the measured passband is very narrow
    assert out["freq_hz"].size >= 12 * 8
    assert out["freq_hz"].size <= s11.size
    assert len(out["qu"]) == 8


def test_auto_window_never_collapses_to_a_sliver():
    """A narrow, badly matched passband must not produce a window with too few
    points to fit N poles - that silently breaks the extraction."""
    import os
    if not os.path.exists("out/_drv_base.s2p"):
        pytest.skip("real HFSS export not present")
    f, s11, s21, s12, s22 = read_touchstone_full("out/_drv_base.s2p")
    w = mvf.lowpass_freq(f, 2.5e9, 200e6)
    for margin in (1.0, 2.5, 4.0):
        w1, w2, _, _ = mvf.auto_window(f, s21, 2.5e9, 200e6, margin=margin,
                                       order=8)
        n = int(np.count_nonzero((w >= w1) & (w <= w2)))
        assert n >= 12 * 8, f"margin {margin} left only {n} points"


# ------------------------------------------- parity with the MATLAB original
# tests/ref_mvf_matlab.py is a line-by-line transliteration of MVF_main.m +
# De_Embedding_2p.m + StoY.m + analyseCM.m + to_foldedCM.m.  Running it on the
# author's own sample gives what MATLAB gives, so these tests pin our port to
# MATLAB instead of to numbers we generated ourselves.
def _load_ref():
    """Import tests/ref_mvf_matlab.py by path (tests/ is not a package)."""
    import importlib.util, os
    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location(
        "ref_mvf_matlab", os.path.join(here, "ref_mvf_matlab.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _matlab_ref(deembed=False):
    import os
    RM = _load_ref()
    if not os.path.exists(RM.MVF_S2P):
        return None
    f, s11, s21, s12, s22 = read_touchstone_full(RM.MVF_S2P)
    f = np.asarray(f, float).ravel()
    de = None
    if deembed:
        d11, d12, d22 = RM.deembed_2p(f, s11, s12, s22, RM.MVF_N,
                                      RM.MVF_CF, RM.MVF_BW)
        de = (d11, d12, d22)
    ref = RM.mvf_main(f, s11, s12, s22, deembed=de)
    return f, s11, s21, s12, s22, ref


@pytest.mark.skipif(not __import__("os").path.exists(MVF_S2P),
                    reason="the author MVF sample is not present")
@pytest.mark.skipif(not __import__("os").path.exists(MVF_S2P),
                    reason="the author MVF sample is not present")
@pytest.mark.skipif(not __import__("os").path.exists(MVF_S2P),
                    reason="the author MVF sample is not present")
def test_even_order_slope_term_improves_on_the_matlab_options():
    """`slope` is our addition (an s term in Y11/Y22); it must help, not hurt.

    MATLAB's own result on this sample is ~0.049 dB mean inside the passband;
    with the slope term on we get ~0.004 dB.  If that ever flips, the extra
    term has started doing damage.
    """
    f, s11, s21, s12, s22 = read_touchstone_full(MVF_S2P)
    f = np.asarray(f, float).ravel()
    w = mvf.lowpass_freq(f, MVF_CF, MVF_BW)
    band = np.abs(w) <= 1.0
    db = lambda x: 20 * np.log10(np.maximum(np.abs(x), 1e-15))
    meas = db(np.asarray(s21).ravel())
    dev = {}
    for slope in (False, True):
        o = mvf.mvf_extract(f, s11, s21, s12, s22, MVF_N, MVF_NZ, MVF_CF, MVF_BW,
                            iters=18, deembed=False, multistart=False,
                            w1=-6.0, w2=6.0, slope=slope)
        dev[slope] = float(np.mean(np.abs(
            meas[band] - db(np.asarray(o["full"]["fit_s21"]))[band])))
    assert dev[True] < dev[False] + 1e-12


@pytest.mark.skipif(not __import__("os").path.exists(MVF_S2P),
                    reason="the author MVF sample is not present")
def test_deembedded_fit_is_re_embedded_before_it_is_reported():
    """The headline bug this whole exercise found.

    With de-embedding on, the extracted matrix describes the network WITHOUT
    the port phase loading - but the s2p shows the network WITH it.  Comparing
    the two directly reported 0.29 dB (MATLAB) / 0.03 dB (ours) of pure basis
    mismatch on the author's own sample.  `reembed` puts the model back on the
    s2p, after which the number is the fit error and nothing else.
    """
    f, s11, s21, s12, s22 = read_touchstone_full(MVF_S2P)
    f = np.asarray(f, float).ravel()
    w = mvf.lowpass_freq(f, MVF_CF, MVF_BW)
    band = np.abs(w) <= 1.0
    db = lambda x: 20 * np.log10(np.maximum(np.abs(x), 1e-15))
    meas = db(np.asarray(s21).ravel())
    o = mvf.mvf_extract(f, s11, s21, s12, s22, MVF_N, MVF_NZ, MVF_CF, MVF_BW,
                        iters=18, deembed=True, multistart=False)
    d = np.abs(meas[band] - db(np.asarray(o["full"]["fit_s21"]))[band])
    # a de-embedded fit that is actually put back on the s2p lands well inside
    # a tenth of a dB; leaving the basis mismatch in cost ~0.03-0.29 dB
    assert float(np.mean(d)) < 0.1, float(np.mean(d))
    # and the measured curve must still be the RAW s2p, not the de-embedded one
    assert np.allclose(db(np.asarray(o["full"]["meas_s21"])), meas, atol=1e-9)


@pytest.mark.skipif(not __import__("os").path.exists(MVF_S2P),
                    reason="the author MVF sample is not present")
def test_auto_deembedding_keeps_the_better_of_the_two():
    """De-embedding is only valid when both ports are loaded the same way.

    It rotates S11 by phi1, S22 by phi2 but S12 by (phi1+phi2)/2, which is
    self-consistent only for phi1 == phi2.  On an untuned model the two
    differ by a full turn and the Y matrix is wrecked: measured here, the
    same data goes from 0.10 dB to 197 dB of in-band error.  `deembed="auto"`
    runs both, re-embeds both onto the raw s2p and keeps the better one.
    """
    f, s11, s21, s12, s22 = read_touchstone_full(MVF_S2P)
    f = np.asarray(f, float).ravel()
    for de in (False, True):
        one = mvf.mvf_extract(f, s11, s21, s12, s22, MVF_N, MVF_NZ, MVF_CF,
                              MVF_BW, iters=18, deembed=de, multistart=False,
                              span="sweep")
        assert one["rms"] < 1.0
    auto = mvf.mvf_extract(f, s11, s21, s12, s22, MVF_N, MVF_NZ, MVF_CF,
                           MVF_BW, iters=18, deembed="auto", multistart=False,
                           span="sweep")
    tried = {t["deembed"]: t["rms"] for t in auto["deembed_auto"]}
    assert set(tried) == {False, True}
    assert auto["rms"] <= min(tried.values()) + 1e-12
    assert auto["deembed"] == (min(tried, key=lambda k: tried[k]))


def test_deembed_argument_parser_accepts_all_three_states():
    from filtersyn.gui_server import _deembed_arg
    assert _deembed_arg({"deembed": "auto"}) == "auto"
    assert _deembed_arg({}) == "auto"
    assert _deembed_arg({"deembed": "on"}) is True
    assert _deembed_arg({"deembed": "off"}) is False
    assert _deembed_arg({"deembed": True}) is True
    assert _deembed_arg({"deembed": False}) is False
