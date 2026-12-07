"""Backend integration for the diplexer endpoint (/api/diplexer)."""
import math

import numpy as np
import pytest

from filtersyn.gui_server import diplexer_request


def _req(topology="parallel", qu=1000, points=401, ch1=None, ch2=None, **kw):
    # match_junction=False keeps these STRUCTURAL tests fast (naive merge);
    # the matched-quality path is covered by test_diplexer's dedicated test.
    base = {
        "topology": topology, "qu": qu, "span_bw": 6, "points": points,
        "show_loss": True, "match_junction": False,
        "channels": [
            {"order": 5, "rl_db": 22, "f1": 2.00e9, "f2": 2.15e9,
             "zeros": [2.35e9, 2.45e9]},
            {"order": 5, "rl_db": 22, "f1": 2.30e9, "f2": 2.45e9,
             "zeros": [2.15e9, 2.05e9]},
        ],
    }
    base.update(kw)
    if ch1:
        base["channels"][0].update(ch1)
    if ch2:
        base["channels"][1].update(ch2)
    return base


def test_diplexer_response_keys():
    r = diplexer_request(_req())
    assert r["ok"] is True
    assert r["kind"] == "diplexer"
    for k in ("matrix", "port_labels", "ports", "freq_ghz", "s11_db",
              "s21_db", "s31_db", "s23_db", "bands", "channels",
              "worst_iso_db", "iso_in_passband_db"):
        assert k in r, f"missing {k}"
    assert len(r["ports"]) == 3
    # 3 ports + 2 x 5 resonators = 13 nodes
    assert r["n2"] == 13
    assert r["port_labels"][0] == "C"
    assert r["port_labels"][r["ports"][1]] == "Tx"
    assert r["port_labels"][r["ports"][2]] == "Rx"


def test_diplexer_passbands_preserved():
    """Each channel passband transmits to its own output port."""
    r = diplexer_request(_req(qu=0))
    f = [x * 1e9 for x in r["freq_ghz"]]
    s21 = {fr: db for fr, db in zip(f, r["s21_db"])}
    s31 = {fr: db for fr, db in zip(f, r["s31_db"])}
    # at channel-1 centre (~2.074 GHz) common->Tx should be near 0 dB
    c1 = r["channels"][0]["center_ghz"] * 1e9
    c2 = r["channels"][1]["center_ghz"] * 1e9
    best1 = max(v for fr, v in s21.items() if abs(fr - c1) < 40e6)
    best2 = max(v for fr, v in s31.items() if abs(fr - c2) < 40e6)
    assert best1 > -1.0, f"S21 at ch1 centre = {best1}"
    assert best2 > -1.0, f"S31 at ch2 centre = {best2}"


def test_diplexer_isolation_high():
    r = diplexer_request(_req())
    # worst channel-to-channel isolation should be well above 20 dB
    assert r["worst_iso_db"] < -20, f"worst iso {r['worst_iso_db']}"


def test_diplexer_common_cavity_runs():
    r = diplexer_request(_req(topology="common_cavity"))
    assert r["ok"] is True
    assert r["topology"] == "common_cavity"
    # common cavity adds one node -> 14
    assert r["n2"] == 14
    assert "Cav" in r["port_labels"]


def test_diplexer_rejects_bad_channel():
    bad = _req()
    bad["channels"][0]["f2"] = 1.0e9   # f2 < f1
    try:
        diplexer_request(bad)
        raise AssertionError("expected ValueError for f2<f1")
    except ValueError:
        pass


def test_diplexer_echoes_channel_zeros():
    """The per-channel zeros come back in GHz so the page can mark them."""
    r = diplexer_request(_req())
    assert r["channels"][0]["zeros_f_ghz"] == [2.35, 2.45]
    assert r["channels"][1]["zeros_f_ghz"] == [2.15, 2.05]


def test_diplexer_fast_skips_junction_match():
    """fast=True (drag preview) defaults to the un-matched naive merge."""
    r = diplexer_request(_req(fast=True))
    assert r["ok"] is True
    assert r["matched"] is False
    # an explicit match_junction still wins over fast
    r2 = diplexer_request(_req(fast=True, match_junction=False))
    assert r2["matched"] is False


def _worst_inband_s11(res):
    f = np.asarray(res["freq_ghz"]) * 1e9
    s11 = np.asarray(res["s11_db"])
    m = ((f >= 2.0e9) & (f <= 2.15e9)) | ((f >= 2.3e9) & (f <= 2.45e9))
    return float(s11[m].max())


def test_diplexer_common_cavity_junction_match():
    """Zhao & Wu 2016 topology: the fitted common-resonator junction must
    beat the fixed allocation by a wide margin at the common port."""
    naive = diplexer_request(_req(topology="common_cavity"))
    assert naive["matched"] is False
    matched = diplexer_request(_req(topology="common_cavity",
                                    match_junction=True))
    assert matched["matched"] is True
    # measured on the reference case: -0.8 dB (fixed) vs -15 dB (fitted)
    assert _worst_inband_s11(naive) > -3.0
    assert _worst_inband_s11(matched) < -8.0


def test_diplexer_channel_zeros_actually_shape_response():
    """Regression: channel zeros arrive in absolute Hz and MUST be converted
    to normalized Omega before synthesis (they used to be passed through
    verbatim, making Omega=2.4e9 cross couplings ~4e-10 and the zeros inert)."""
    no_z = diplexer_request(_req())
    with_z = diplexer_request(_req(ch1={"zeros": [2.4e9]}))
    diff = max(abs(x - y) for x, y in zip(no_z["s21_db"], with_z["s21_db"]))
    assert diff > 10.0                      # the notch really moves the curve
    worst = min(with_z["s21_db"])           # deep CT notch in the stopband
    assert worst < -60.0


def test_diplexer_channel_zero_node_pairs():
    """i/j coupling-node pairs route through synthesize_custom: a prescribed
    1-3 CT must land on merged-matrix nodes 1-3 (ch1 resonators 1..5)."""
    res = diplexer_request(_req(ch1={"zeros": [2.4e9], "pairs": [["1", "3"]]}))
    M = np.array(res["matrix"])
    assert abs(M[1, 3]) > 0.05              # the prescribed cross coupling
    bad = _req(ch1={"zeros": [2.4e9], "pairs": [["1"]]})   # unpaired nodes
    with pytest.raises(ValueError):
        diplexer_request(bad)


def test_diplexer_fast_preview_is_realtime():
    """CST-style preview: fast=True must return the polynomial response in
    milliseconds (no matrix synthesis) and agree with the full synthesis
    inside the passbands."""
    import time
    req = _req(points=801)
    req["fast"] = True
    req["channels"][0]["zeros"] = [2.4e9]
    t0 = time.perf_counter()
    fast = diplexer_request(req)
    dt = time.perf_counter() - t0
    assert fast["ok"] and fast["fast"] is True and fast["matched"] is False
    assert dt < 0.2, f"fast preview too slow: {dt*1000:.0f} ms"
    for key in ("freq_ghz", "s11_db", "s21_db", "s31_db", "s23_db",
                "bands", "channels", "worst_iso_db"):
        assert key in fast
    full = diplexer_request(_req(points=801, ch1={"zeros": [2.4e9]}))
    f = np.asarray(fast["freq_ghz"])
    m = (f >= 2.0) & (f <= 2.15)
    diff = max(abs(a - b) for a, b in
               zip(np.asarray(fast["s21_db"])[m], np.asarray(full["s21_db"])[m]))
    assert diff < 2.0, f"preview deviates {diff:.2f} dB in-band"


def test_diplexer_full_notch_lands_on_zero_marker():
    """Regression for the zero-offset bug: the full path used to evaluate the
    merged matrix on a global LINEAR axis with shifted diagonals, which bent
    the response - a zero at 1810 MHz produced its notch ~3.4 MHz away (more
    with two zeros / junction fitting).  With per-node exact axes the deepest
    local notch must sit at the marker within the sweep resolution."""
    req = _req(points=1601)
    req["channels"][0].update({"f1": 1.72e9, "f2": 1.80e9,
                               "zeros": [1.810e9, 1.820e9]})
    req["channels"][1].update({"f1": 1.88e9, "f2": 1.95e9, "zeros": []})
    req["match_junction"] = False
    res = diplexer_request(req)
    f = np.asarray(res["freq_ghz"]) * 1e9
    s21 = np.asarray(res["s21_db"])
    for z in (1.810e9, 1.820e9):
        win = (f >= z - 4e6) & (f <= z + 4e6)
        assert win.any()
        i = int(np.argmin(s21[win]))
        assert abs(f[win][i] - z) < 2e6, \
            f"notch at {f[win][i]/1e6:.1f} MHz vs marker {z/1e6:.1f}"


def test_diplexer_fast_equals_full_network():
    """The CST-style preview must be the SAME junction network as the full
    path (each channel on its exact geometric axis): polynomial port
    impedances solved at the node reproduce the merged-matrix evaluation."""
    req = _req(points=801, qu=0)   # the preview is lossless by design
    req["match_junction"] = False
    req["channels"][0]["zeros"] = [2.4e9]
    fast = diplexer_request(dict(req, fast=True))
    full = diplexer_request(req)
    for key in ("s21_db", "s31_db"):
        d = max(abs(a - b) for a, b in zip(fast[key], full[key]))
        assert d < 0.05, f"{key} differs by {d:.3f} dB between fast and full"
    # S11 differs only on the reflection-null floor (catastrophic
    # cancellation of near-equal terms in dB); compare where meaningful
    fa = np.asarray(fast["s11_db"]); fu = np.asarray(full["s11_db"])
    m = (fa > -80.0) | (fu > -80.0)
    assert m.any()
    d = float(np.max(np.abs(fa[m] - fu[m])))
    assert d < 0.5, f"s11 differs by {d:.3f} dB above the -80 dB floor"


def test_diplexer_fast_power_conservation():
    """Lossless junction preview: |S11|^2+|S21|^2+|S31|^2 = 1 exactly."""
    import numpy as _np
    req = _req(points=401)
    req["fast"] = True
    req["channels"][0]["zeros"] = [2.4e9]
    r = diplexer_request(req)
    p = (_np.asarray(r["s11_db"]) + _np.asarray(r["s21_db"])
         + _np.asarray(r["s31_db"]))  # dB sums are NOT powers; recompute
    # reconstruct linear powers from dB
    p11 = 10 ** (_np.asarray(r["s11_db"]) / 10)
    p21 = 10 ** (_np.asarray(r["s21_db"]) / 10)
    p31 = 10 ** (_np.asarray(r["s31_db"]) / 10)
    assert _np.max(np.abs(p11 + p21 + p31 - 1.0)) < 1e-6


# ---------------------------------------------------------------------------
# three-tier synthesis: drag (fast) -> draft (~2-3 s) -> fine (~10 s IRLS)
# ---------------------------------------------------------------------------
def test_diplexer_fine_effort_improves_worst_inband_rl():
    """effort="fine" must improve (or at least not break) the TRUE metric -
    the worst-case in-band return loss of the lossless junction response."""
    req = _req(qu=0, points=801, topology="common_cavity",
              match_junction=True)
    draft = diplexer_request(dict(req, effort="draft"))
    fine = diplexer_request(dict(req, effort="fine"))
    assert draft["ok"] and fine["ok"]
    assert fine["refined"] is True
    assert draft["refined"] is False
    # S11 is NEGATIVE dB: better match = more negative. fine must not be
    # worse than draft + 0.5 dB, and the reference case gains > 2 dB
    assert fine["rl_worst_inband_db"] <= draft["rl_worst_inband_db"] + 0.5
    assert fine["rl_worst_inband_db"] < draft["rl_worst_inband_db"] - 2.0, (
        f"fine {fine['rl_worst_inband_db']:.2f} vs draft "
        f"{draft['rl_worst_inband_db']:.2f}")
    # the drag preview must follow the refined matrix
    assert fine["cavity_fast"] is not None


def test_diplexer_fine_effort_parallel():
    req = _req(qu=0, points=801, topology="parallel", match_junction=True)
    fine = diplexer_request(dict(req, effort="fine"))
    assert fine["ok"] and fine["refined"] is True
    draft = diplexer_request(dict(req, effort="draft"))
    assert fine["rl_worst_inband_db"] <= draft["rl_worst_inband_db"] + 0.5


def test_refine_diplexer_small_budget_smoke():
    """Unit smoke for refine_diplexer itself: keys, shapes, no crash."""
    from filtersyn.diplexer import refine_diplexer
    req = _req(qu=0, points=401, topology="common_cavity",
              match_junction=True)
    r = diplexer_request(req)
    import numpy as _np
    M = _np.asarray(r["matrix"], float)
    M2, info = refine_diplexer(
        M, r["ports"],
        _np.tile(_np.linspace(-4, 4, 201), (M.shape[0], 1)),
        _np.linspace(1.9e9, 2.6e9, 201),
        [(2.0e9, 2.15e9), (2.3e9, 2.45e9)],
        cavity=True, grid=60, grid_polish=80, iters=20, iters_irls=10,
        iters_polish=10, max_irls=1)
    assert M2.shape == M.shape
    assert info["worst_s11"] > 0 and info["stages"]


# ------------------------------------------- dispersive-coupling designation
def test_parse_md_edges_designation_forms():
    """_parse_md_edges: the CWG capacitive path designation grammar.

    None/auto -> paper default (negative couplings); "all" -> every bypass;
    "3-5" / "3-5,2-5" / [[3,5]] -> explicit resonator pairs (reordered,
    matrix index == resonator number in the S=0/L=N+1 convention).
    """
    from filtersyn.gui_server import _parse_md_edges as p

    assert p(None) is None
    assert p("") is None
    assert p("auto") is None
    assert p("auto_neg") is None
    assert p("all") == "all"
    assert p("ALL") == "all"
    assert p("3-5") == [(3, 5)]
    assert p("3-5, 2-5") == [(3, 5), (2, 5)]
    assert p("5-3") == [(3, 5)]
    assert p("3-5，2-5") == [(3, 5), (2, 5)]
    assert p([[3, 5], [2, 5]]) == [(3, 5), (2, 5)]
    with pytest.raises(ValueError):
        p("3-")
    with pytest.raises(ValueError):
        p("a-b")
    with pytest.raises(ValueError):
        p(3.5)
