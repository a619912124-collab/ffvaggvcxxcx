"""Tests for the HFSS integration: variable classification and parsing,
target (ideal) s2p export, Touchstone parsing (5- and 9-column), the step-2
role/binding table, and the in-band deviation metric.

These do NOT need a live HFSS session.  The space-mapping loop that drives
HFSS has its own file, tests/test_spacemap.py.
"""
import os

import numpy as np
import pytest

from filtersyn.hfss.automation import (classify_variable, pyaedt_available,
                                       write_touchstone, _to_mm)
from filtersyn.hfss.target import (export_ideal_s2p, fbw_from_edges,
                                   ideal_response_real, omega_from_freq)
from filtersyn.hfss.s2p import read_touchstone, _detect_stride
from filtersyn.generalized import synthesize_general, cm_response


# --------------------------------------------------------------- variables
@pytest.mark.parametrize("name,role,idx", [
    ("r1", "f", 1), ("r8", "f", 8),
    ("r1r2", "c", 12), ("r2r3", "c", 23), ("r7r8", "c", 78),
    ("f23", "c", 23), ("k45", "c", 45),
    ("in1", "in", 1), ("in2", "in", 2), ("qe1", "in", 1),
    ("weird", "raw", 0),
])
def test_classify_variable(name, role, idx):
    assert classify_variable(name) == (role, idx)


def test_to_mm_units():
    assert _to_mm("4.6mm") == pytest.approx(4.6)
    assert _to_mm("-3mm") == pytest.approx(-3.0)
    assert _to_mm("1") == pytest.approx(1.0)
    assert _to_mm("0.46cm") == pytest.approx(4.6)
    assert _to_mm("1000um") == pytest.approx(1.0)


def test_parse_variable_list():
    from filtersyn.hfss.automation import parse_variable_list
    txt = "r1 = 4.6mm\nr2=4.5\n! comment\n$glob = 3\nf23 = -3"
    v = parse_variable_list(txt)
    assert v["r1"] == pytest.approx(4.6)
    assert v["r2"] == pytest.approx(4.5)
    assert v["f23"] == pytest.approx(-3.0)
    assert "$glob" not in v


# ------------------------------------------------------------- target s2p
def test_ideal_s2p_matches_spec(tmp_path):
    f1, f2 = 2.399e9, 2.60699e9
    f0 = np.sqrt(f1 * f2)
    fbw = fbw_from_edges(f1, f2)
    syn = synthesize_general(6, 22.0, zeros=(), topology="folded")
    out = str(tmp_path / "ideal.s2p")
    path, info = export_ideal_s2p(out, syn.matrix, f0, fbw, f1, f2, n=401)
    assert os.path.exists(path)
    fr, s11, s21 = read_touchstone(path)
    mask = (fr >= f1) & (fr <= f2)
    # worst-case RL = -20log10(MAX |S11|); using min() would read the deep
    # reflection nulls (60+ dB) instead of the equal-ripple peaks.
    rl = -20 * np.log10(np.maximum(np.abs(s11[mask]), 1e-12).max())
    # 22 dB spec should be hit (within tolerance)
    assert rl == pytest.approx(22.0, abs=0.3)
    # lossless: |S21| ~ 1 in band
    assert 20 * np.log10(np.abs(s21[mask])).max() > -0.1


def test_omega_roundtrip():
    f0, fbw = 2.5e9, 0.08
    f1, f2 = f0 * (1 - fbw / 2), f0 * (1 + fbw / 2)
    om = omega_from_freq(np.array([f1, f0, f2]), f0, fbw)
    assert om[1] == pytest.approx(0.0, abs=1e-9)
    assert om[0] < 0 < om[2]


# --------------------------------------------------------- s2p parsing
def test_read_touchstone_5col(tmp_path):
    """Compact form: freq + S11(2) + S21(2) = 5 numbers/row."""
    out = str(tmp_path / "compact.s2p")
    freq = np.linspace(2.0e9, 3.0e9, 11)
    s11 = np.full(freq.size, 0.5 + 0.1j)
    s21 = np.full(freq.size, 0.7 - 0.2j)
    with open(out, "w") as fh:
        fh.write("# GHZ S RI R 50\n")
        for k in range(freq.size):
            fh.write(f"{freq[k]/1e9} {s11[k].real} {s11[k].imag} "
                     f"{s21[k].real} {s21[k].imag}\n")
    f, a, b = read_touchstone(out)
    assert f.size == 11
    assert np.allclose(a, s11)
    assert np.allclose(b, s21)


def test_read_touchstone_9col_full_matrix(tmp_path):
    """HFSS default: freq + S11 S21 S12 S22 (4 complex) = 9 numbers/row."""
    out = str(tmp_path / "full.s2p")
    freq = np.linspace(2.0e9, 3.0e9, 7)
    s11 = np.full(freq.size, 0.3 + 0.2j)
    s21 = np.full(freq.size, 0.9 - 0.1j)
    with open(out, "w") as fh:
        fh.write("# GHz S MA R 50\n")
        for k in range(freq.size):
            # MA: magnitude, angle_deg for each of S11,S21,S12,S22
            def ma(z):
                return f"{abs(z)} {np.degrees(np.angle(z))}"
            fh.write(f"{freq[k]/1e9} {ma(s11[k])} {ma(s21[k])} "
                     f"{ma(s21[k])} {ma(s11[k])}\n")
    f, a, b = read_touchstone(out)
    assert f.size == 7
    assert f[0] == pytest.approx(2.0e9)
    assert np.allclose(a, s11, atol=1e-9)
    assert np.allclose(b, s21, atol=1e-9)


def test_option_line_without_a_reference_impedance_keeps_its_unit(tmp_path):
    """HFSS writes `# GHz S MA` as well as `# GHz S MA R 49.95`.

    Both are observed minutes apart for the SAME design.  The parser used to
    require the trailing `R <number>` and therefore dropped the whole
    declaration on the first form - unit included - handing GHz numbers on as
    if they were Hz.  That is what silently turned a perfectly good extraction
    into a coupling matrix of 1e10 entries.
    """
    from filtersyn.hfss.s2p import _parse_option_line

    assert _parse_option_line("# GHz S MA")[:1] == (1e9,)
    assert _parse_option_line("# GHz S MA R 49.950675")[:1] == (1e9,)
    assert _parse_option_line("# HZ S MA R 50")[:1] == (1.0,)
    assert _parse_option_line("# MHz S RI R 75")[:1] == (1e6,)
    # no unit token -> the Touchstone default is GHz
    assert _parse_option_line("# S MA R 50")[:1] == (1e9,)

    out = str(tmp_path / "noR.s2p")
    freq = np.linspace(2.2e9, 3.0e9, 9)
    with open(out, "w") as fh:
        fh.write("! Touchstone file exported from HFSS 2024.2.0\n# GHz S MA\n")
        for f in freq:
            fh.write(f"{f/1e9} 1.0e-1 0.0 9.0e-1 0.0 9.0e-1 0.0 1.0e-1 0.0\n")
    f, _s11, _s21 = read_touchstone(out)
    assert f[0] == pytest.approx(2.2e9)
    assert f[-1] == pytest.approx(3.0e9)


def test_a_grid_that_cannot_be_an_rf_sweep_is_refused(tmp_path):
    """A misread unit must fail loudly, not quietly.

    These numbers are GHz, but the file declares nothing, so they are taken at
    face value and land three orders of magnitude below anything an RF sweep
    can be.  Returning them would be worse than refusing: every number derived
    from the file - the coupling matrix, the residual, the in-band mask - comes
    out plausible-looking and wrong.
    """
    out = str(tmp_path / "headerless.s2p")
    with open(out, "w") as fh:
        for f in np.linspace(2.2, 3.0, 9):
            fh.write(f"{f} 1.0e-1 0.0 9.0e-1 0.0 9.0e-1 0.0 1.0e-1 0.0\n")
    with pytest.raises(ValueError, match="频率范围"):
        read_touchstone(out)


def test_a_unitless_ghz_export_is_rescued_when_the_band_is_known(tmp_path):
    """HFSS emits a unit-less GHz s2p inside a round; the band disambiguates.

    `_sm_base.s2p` was caught holding GHz numbers with no option line while the
    same round's probe file carried a proper `# HZ S MA R 50`.  With the band
    known the reader must rescale by 1e9 and read it correctly, not crash the
    loop every round.
    """
    out = str(tmp_path / "noline.s2p")
    band = (2.4e9, 2.6e9)
    with open(out, "w") as fh:
        for f in np.linspace(2.2, 3.0, 9):
            fh.write(f"{f} 1.0e-1 0.0 9.0e-1 0.0 9.0e-1 0.0 1.0e-1 0.0\n")
    note = {}
    f, _s11, _s21 = read_touchstone(out, band_hz=band, note=note)
    # 2.2 … 3.0 GHz -> 2.2e9 … 3.0e9 Hz, rescued by the GHz decade factor
    assert f[0] == pytest.approx(2.2e9)
    assert f[-1] == pytest.approx(3.0e9)
    assert note["scale"] == pytest.approx(1e9)
    assert note["opt_line"] is None


def test_a_unitless_export_outside_the_band_is_still_refused(tmp_path):
    """Known band is the only anchor; if no decade lands on it, refuse.

    A stray 1e-3 … 1e-2 grid is not an RF sweep under any scaling, even with
    the band supplied - so it must still be refused rather than read as noise.
    """
    out = str(tmp_path / "noise.s2p")
    with open(out, "w") as fh:
        for f in np.linspace(1e-3, 1e-2, 9):
            fh.write(f"{f} 1.0e-1 0.0 9.0e-1 0.0 9.0e-1 0.0 1.0e-1 0.0\n")
    with pytest.raises(ValueError, match="频率|工作频带"):
        read_touchstone(out, band_hz=(2.4e9, 2.6e9))


def test_rescue_is_only_tried_when_the_band_is_known(tmp_path):
    """No band -> a unit-less GHz file is still refused (the tripwire)."""
    out = str(tmp_path / "noline.s2p")
    with open(out, "w") as fh:
        for f in np.linspace(2.2, 3.0, 9):
            fh.write(f"{f} 1.0e-1 0.0 9.0e-1 0.0 9.0e-1 0.0 1.0e-1 0.0\n")
    with pytest.raises(ValueError, match="频率范围"):
        read_touchstone(out)


def test_detect_stride():
    assert _detect_stride(list(range(45))) == 9      # 5 rows
    assert _detect_stride(list(range(25))) == 5      # 5 rows
    assert _detect_stride(list(range(90))) == 9      # 10 rows
    assert _detect_stride(list(range(7))) is None
def test_pyaedt_flag_is_bool():
    assert isinstance(pyaedt_available(), bool)


# ------------------------------------------------- step 2: roles + binding
def test_roles_from_synthesis():
    """Every synthesised degree of freedom gets one bindable role, and the
    suggested HFSS variable name must match the user's naming (r1..r8 /
    r1r2..r7r8 / in1,in2)."""
    from filtersyn import gui_server as gs
    f1, f2 = 2.399e9, 2.60699e9
    f0 = np.sqrt(f1 * f2)
    fbw = fbw_from_edges(f1, f2)
    syn = synthesize_general(4, 22.0, zeros=(), topology="folded")
    saved = dict(gs.last_synthesis)
    try:
        gs.last_synthesis.clear()
        gs.last_synthesis.update({"f0": f0, "fbw": fbw, "f1": f1, "f2": f2,
                                  "order": 4, "rl_db": 22.0,
                                  "matrix": np.asarray(syn.matrix).tolist()})
        r = gs._hfss_roles()
        assert r["ok"] and r["order"] == 4
        kinds = [x["kind"] for x in r["roles"]]
        assert kinds.count("res") == 4
        assert kinds.count("tap") == 2
        assert kinds.count("coup") >= 3
        exp = {x["key"]: x["expect"] for x in r["roles"]}
        assert exp["f1"] == "r1" and exp["f4"] == "r4"
        assert exp["m12"] == "r1r2"
        assert exp["in1"] == "in1" and exp["in2"] == "in2"
    finally:
        gs.last_synthesis.clear()
        gs.last_synthesis.update(saved)


def test_binding_roundtrip(tmp_path, monkeypatch):
    from filtersyn import gui_server as gs
    monkeypatch.setattr(gs, "BIND_FILE", tmp_path / "bindings.json")
    j = gs._hfss_bind({"project": "P.aedt", "design": "D1",
                       "solution": "Setup1 : Sweep",
                       "binding": {"f1": "r1", "m12": ""}})
    assert j["ok"] and j["n_bound"] == 1          # empty string = unbound
    data = gs._load_bindings()
    assert data["P.aedt|D1"]["binding"]["f1"] == "r1"
    assert data["P.aedt|D1"]["solution"] == "Setup1 : Sweep"


# ------------------------------------------------- in-band deviation metric
def test_inband_dev_ignores_the_noise_floor():
    """The metric the verdict is judged by must not average the skirt in.

    A model that is exact inside the passband but (necessarily) parts company
    with the measurement on the noise floor must still read as a good fit.
    """
    from filtersyn.gui_server import _inband_dev_db
    f0, fbw = 2.5e9, 0.08
    n = 401
    f = np.linspace(2.0e9, 3.0e9, n)
    x = f / f0
    w = (x - 1.0 / x) / fbw
    band = np.abs(w) <= 1.0
    m21 = np.where(band, -0.05, -110.0)          # passband + noise floor
    f21 = np.where(band, -0.05, -160.0)          # ideal network keeps falling
    m11 = np.where(band, -20.0, -0.001)
    out = _inband_dev_db(f / 1e9, f0, fbw, m11, m21, m11, f21)
    assert out["n"] == int(band.sum()) and out["n"] > 20
    assert out["s21_mean"] < 1e-9
    assert out["s21_max"] < 1e-9
    assert abs(out["f_ghz"][0] - 2.4) < 0.01 and abs(out["f_ghz"][1] - 2.6) < 0.01


def test_inband_dev_reports_a_large_number_for_an_untuned_model():
    """...and a badly fitted band must NOT be smoothed away either."""
    from filtersyn.gui_server import _inband_dev_db
    f0, fbw = 2.5e9, 0.08
    f = np.linspace(2.0e9, 3.0e9, 401)
    x = f / f0
    w = (x - 1.0 / x) / fbw
    band = np.abs(w) <= 1.0
    m21 = np.where(band, -3.0, -110.0)
    f21 = np.where(band, -8.0, -160.0)           # 5 dB off inside the band
    out = _inband_dev_db(f / 1e9, f0, fbw, m21, m21, m21, f21)
    assert out["s21_mean"] == 5.0


# ------------------------------------------------- variable write / bounds
def test_hfss_variables_are_written_with_four_decimals():
    """A full float repr is both noise in the HFSS list and a lie to the caller.

    The finite-difference Jacobian is built from (x_perturbed, S(x)), and x
    has to be the number HFSS actually held - so the rounding has to be the
    one that happens at the write, and both sides must use it.
    """
    from filtersyn.hfss.automation import round4, VAR_DECIMALS
    assert VAR_DECIMALS == 4
    assert round4(12.345678901234567) == 12.3457
    assert round4(-3.14159265358979) == -3.1416
    assert round4(0.0) == 0.0
    assert f"{round4(4.6000000000000005)}" == "4.6"
def test_recommended_step_follows_the_available_range():
    """The step has to be a fraction of what the variable may actually move.

    This is the merge the user asked for: the bounds and the perturbation are
    one control, so a coupling window allowed to move 0.02 mm must not be
    probed by 0.5 mm (that lands on the edge and yields a ~0 Jacobian column).
    """
    from filtersyn.gui_server import recommend_step
    # a 1 mm band (value 4.6, +-0.5) is probed by 0.1 mm: 10 % of the width
    assert recommend_step(4.6, 4.1, 5.1, 0.1) == 0.1
    # a narrow band gives a proportionally small step
    assert recommend_step(4.6, 4.5, 4.7, 0.1) == 0.02
    # a 0.04 mm coupling window -> 0.004
    assert recommend_step(0.1, 0.08, 0.12, 0.1) == 0.004
    # a one-sided bound implies a mirrored band of twice that distance
    assert recommend_step(4.6, None, 5.1, 0.1) == 0.1
    assert recommend_step(4.6, 4.1, None, 0.1) == 0.1
    # no range -> 10 % of the value
    assert recommend_step(4.6, None, None, 0.1) == 0.46
    # a range that straddles zero must be measured as-is: -0.4..0.6 is a
    # 1 mm band, so the step is 0.1 - taking magnitudes would "see" 0.4..0.6
    # and get this wrong
    assert recommend_step(0.1, -0.4, 0.6, 0.1) == 0.1
    # bounds typed in the wrong order give the same answer
    assert recommend_step(4.6, 5.1, 4.1, 0.1) == 0.1
    # a value sitting outside its own range: the step lands on the near side
    # and never reaches past the edge
    out = recommend_step(4.6, 3.5, 4.0, 0.1)
    assert 0 < out <= 4.6 - 4.0
    # the floor is a flat 0.002 mm, NOT a fraction of the value: 1 % of a
    # 4.6 mm resonator is 0.046 mm, which is wider than a 0.2 mm band should
    # be probed by, and it would silently override the range
    assert recommend_step(0.02, 0.015, 0.025, 0.1) == 0.002
    assert recommend_step(4.6, 4.5, 4.7, 0.1) == 0.02
    assert recommend_step(1000.0, 999.0, 1001.0, 0.1) == 0.2
    # a zero-valued variable with no range falls back to the given default
    assert recommend_step(0.0, None, None, 0.1) == 0.1


# ------------------------------------------------- AEDT session lifecycle
# The bug: disconnect() used to just drop the Python reference, leaving the
# AEDT desktop process - and the project lock it holds - alive after the GUI
# was closed ("hfss 还是被占用中").  It must tell PyAEDT to release.
def _closed_flag(kw):
    """PyAEDT spells the "also quit AEDT" flag `close_desktop` (Design) or
    `close_on_exit` (Desktop) depending on the class.  Assert the meaning."""
    return kw.get("close_desktop", kw.get("close_on_exit"))


class _FakeHfss:
    """Stand-in for the PyAEDT Hfss object, recording how it was released."""

    def __init__(self, has_release=True):
        self.design_name = "HFSSDesign1"
        self.calls = []
        if has_release:
            self.release_desktop = lambda **kw: self.calls.append(("release", kw))


def _driver_with(fake, spawned=False):
    from filtersyn.hfss.automation import HFSSDriver
    d = HFSSDriver()
    d._hfss = fake
    d._spawned = spawned
    return d


def test_disconnect_releases_the_desktop_we_spawned():
    fake = _FakeHfss()
    d = _driver_with(fake, spawned=True)
    d.disconnect()
    assert d._hfss is None
    # we own this session, so it is closed outright
    assert fake.calls and fake.calls[0][0] == "release"
    kw = fake.calls[0][1]
    assert _closed_flag(kw) is True
    assert kw.get("close_projects") is True


def test_disconnect_never_closes_the_users_own_hfss():
    """Attached to an AEDT the user already had open: let go, do not quit."""
    fake = _FakeHfss()
    d = _driver_with(fake, spawned=False)
    d.disconnect()
    assert d._hfss is None
    kw = fake.calls[0][1]
    assert _closed_flag(kw) is False
    assert kw.get("close_projects") is False


def test_disconnect_can_be_told_to_close_explicitly():
    fake = _FakeHfss()
    # even an attached session can be closed when the user asks for it
    _driver_with(fake, spawned=False).disconnect(close_desktop=True)
    assert _closed_flag(fake.calls[0][1]) is True


def test_disconnect_is_idempotent_and_survives_a_broken_session():
    d = _driver_with(None, spawned=True)
    d.disconnect()          # no connection at all
    d.disconnect()          # second call must not raise

    class _Boom:
        design_name = "X"

        def release_desktop(self, **kw):
            raise RuntimeError("AEDT already gone")
    d2 = _driver_with(_Boom(), spawned=True)
    d2.disconnect()         # release fails -> must not propagate
    assert d2._hfss is None


def test_a_session_without_a_release_api_still_drops_the_reference():
    """Older PyAEDT builds have no release_desktop; don't crash on them."""
    fake = _FakeHfss(has_release=False)
    d = _driver_with(fake, spawned=True)
    d.disconnect()
    assert d._hfss is None


def test_aedt_running_detection_is_best_effort(monkeypatch):
    """_aedt_running must never raise, whatever tasklist does."""
    from filtersyn.hfss import automation as aut

    monkeypatch.setattr(aut.subprocess, "run",
                        lambda *a, **k: (_ for _ in ()).throw(
                            FileNotFoundError("tasklist missing")))
    assert aut._aedt_running() is False


# ------------------------------------------- "从运行的 AEDT 选取" must not wedge
class _FakeDesktop:
    """Stand-in for PyAEDT's Desktop, recording whether it was let go."""

    instances = []

    def __init__(self, **kw):
        self.kw = kw
        self.released = None
        self.project_name = "Proj1"
        self.design_name = "HFSSDesign1"
        self.project_list = ["Proj1"]
        self.working_directory = ""
        _FakeDesktop.instances.append(self)

    def design_list(self, name):
        return [("HFSSDesign1", "hfss")]

    def project_path(self, name=None):
        return "C:/x/Proj1.aedt"

    def release_desktop(self, **kw):
        self.released = kw


def _fake_desktop_env(monkeypatch, running):
    from filtersyn.hfss import automation as aut
    _FakeDesktop.instances = []
    monkeypatch.setattr(aut, "_aedt_running", lambda: running)
    monkeypatch.setattr(aut, "_import_desktop", lambda: _FakeDesktop)
    return aut


def test_picking_from_aedt_never_launches_one(monkeypatch):
    """With new_desktop=False PyAEDT starts an AEDT anyway when none is up.
    That background session holds the project, so the copy the user opens by
    hand is already in use - the reported "选完之后 HFSS 卡死".  Refuse instead.
    """
    aut = _fake_desktop_env(monkeypatch, running=False)
    out = aut.list_open_projects()
    assert not out["ok"]
    assert "不会替你启动" in out["message"], out["message"]
    assert _FakeDesktop.instances == [], "没有 AEDT 时绝不能去构造 Desktop"


def test_picking_from_aedt_releases_its_client(monkeypatch):
    """A Desktop is a live client on the user's AEDT; leaving it attached is
    what wedges the UI afterwards.  Let go - but without closing anything.
    """
    aut = _fake_desktop_env(monkeypatch, running=True)
    out = aut.list_open_projects()
    assert out["ok"], out
    assert out["projects"] and out["projects"][0]["name"] == "Proj1"
    d = _FakeDesktop.instances[0]
    assert d.released is not None, "客户端没有被释放"
    assert _closed_flag(d.released) is False
    assert d.released["close_projects"] is False


def test_the_client_is_released_even_when_reading_fails(monkeypatch):
    aut = _fake_desktop_env(monkeypatch, running=True)

    class _Broken(_FakeDesktop):
        def __init__(self, **kw):
            super().__init__(**kw)
            # the accessor must be absent, not shadowed by the base's value
            del self.project_list

    monkeypatch.setattr(aut, "_import_desktop", lambda: _Broken)
    out = aut.list_open_projects()
    assert not out["ok"]
    assert _Broken.instances[0].released is not None, "异常路径也必须释放"


# ------------------------------------------------- export freshness contract
# The loop reuses fixed s2p names across rounds, so a failed/skipped export
# leaves the PREVIOUS round's file in place.  "file exists" is then true while
# the data is stale - and the loop would fit a matrix from an old geometry,
# silently chasing a filter that isn't there.  sim_worker._verify_export is the
# single choke point that refuses to let that happen.
def test_verify_export_accepts_a_fresh_readable_s2p(tmp_path):
    from filtersyn.hfss.sim_worker import _verify_export
    f1, f2 = 2.399e9, 2.60699e9
    f0 = np.sqrt(f1 * f2)
    syn = synthesize_general(5, 22.0, zeros=(), topology="folded")
    p = str(tmp_path / "fresh.s2p")
    export_ideal_s2p(p, syn.matrix, f0, fbw_from_edges(f1, f2), f1, f2, n=401)
    ok, detail = _verify_export(p, os.path.getmtime(p) - 5.0)
    assert ok, detail
    assert "个频点" in detail


def test_verify_export_rejects_a_stale_s2p(tmp_path):
    """The exact trap: the file is there and parses fine, it is just LAST
    round's.  Freshness is the only thing that tells the two apart."""
    from filtersyn.hfss.sim_worker import _verify_export
    f1, f2 = 2.399e9, 2.60699e9
    f0 = np.sqrt(f1 * f2)
    syn = synthesize_general(5, 22.0, zeros=(), topology="folded")
    p = str(tmp_path / "stale.s2p")
    export_ideal_s2p(p, syn.matrix, f0, fbw_from_edges(f1, f2), f1, f2, n=401)
    os.utime(p, (1.0, 1.0))            # ancient
    ok, msg = _verify_export(p, os.path.getmtime(p) + 60.0)
    assert not ok
    assert "不是本轮产生的" in msg, msg


def test_verify_export_rejects_a_missing_or_unreadable_s2p(tmp_path):
    from filtersyn.hfss.sim_worker import _verify_export
    ok, msg = _verify_export(str(tmp_path / "nope.s2p"), 0.0)
    assert not ok and "没有生成" in msg
    bad = tmp_path / "bad.s2p"
    bad.write_text("this is not a touchstone file at all\n")
    ok, msg = _verify_export(str(bad), 0.0)
    assert not ok, msg
    assert ("无法解析" in msg) or ("个频点" in msg), msg


def test_sim_worker_write_action_writes_without_solving(tmp_path, monkeypatch):
    """`action: "write"` sets the design variables and nothing else.

    The restore after the Jacobian probe and the final 写入 both need this.  It
    must never trigger an analysis - and it must not demand an `out` path, which
    only a solve needs.
    """
    import json
    import filtersyn.hfss as hfss_pkg
    from filtersyn.hfss import sim_worker

    seen = {}

    class FakeDriver:
        def __init__(self, project=None, design=None, version=None):
            seen["init"] = (project, design, version)

        def connect(self, new_session=False):
            seen["session"] = new_session
            return True, "ok"

        def set_variables(self, vals):
            seen["vals"] = dict(vals)
            return len(vals)

        def simulate(self, *a, **k):
            raise AssertionError("write action must not run an analysis")

        def disconnect(self, close_desktop=None):
            seen["released"] = True

    monkeypatch.setattr(hfss_pkg, "HFSSDriver", FakeDriver)
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"action": "write", "project": "P.aedt",
                               "design": "D", "version": "2024.2",
                               "values": {"r1": 1.5, "in1": 0.515}}),
                   encoding="utf-8")
    rc = sim_worker.main(["sim_worker", str(cfg)])
    assert rc == 0
    assert seen["vals"] == {"r1": 1.5, "in1": 0.515}
    assert seen.get("released"), "must let go of the COM grip"
    assert seen["session"] is False, "must attach to the running AEDT"


def test_sim_worker_reports_a_write_failure_instead_of_raising(tmp_path,
                                                              monkeypatch):
    """A raise inside set_variables becomes a JSON failure line, so the parent
    can log it and carry on instead of losing the round."""
    import json
    import filtersyn.hfss as hfss_pkg
    from filtersyn.hfss import sim_worker

    class BadDriver:
        def __init__(self, *a, **k):
            pass

        def connect(self, new_session=False):
            return True, "ok"

        def set_variables(self, vals):
            raise RuntimeError("AEDT API Error on set_variable")

        def disconnect(self, close_desktop=None):
            pass

    monkeypatch.setattr(hfss_pkg, "HFSSDriver", BadDriver)
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"action": "write", "values": {"r1": 1.0}}),
                   encoding="utf-8")
    rc = sim_worker.main(["sim_worker", str(cfg)])
    assert rc == 1


def test_the_driver_keeps_its_whole_api():
    """A module-level `def` pasted INSIDE the class body silently truncates it:
    every method below it becomes dead code after the previous `return`, the
    file still compiles, and the failure only shows up at runtime as
    "'HFSSDriver' object has no attribute 'design_name'" - which is exactly the
    "HFSS 连接失败: " (empty message) the page showed.  Pin the public surface.
    """
    from filtersyn.hfss.automation import HFSSDriver

    for name in ("connect", "disconnect", "get_variables", "set_variables",
                 "list_setups", "simulate", "run"):
        assert callable(getattr(HFSSDriver, name, None)), \
            f"HFSSDriver.{name} is missing - the class body was cut short"
    # these are properties, not methods: they must resolve on the CLASS
    for name in ("ok", "design_name", "project_name", "project_path"):
        attr = getattr(HFSSDriver, name, None)
        assert isinstance(attr, property), \
            f"HFSSDriver.{name} is not a property (got {type(attr).__name__})"


def test_a_failed_request_carries_a_message_the_page_can_show():
    """The catch-all used to return only `error`, and the UI reads `message` -
    so the banner came out as "HFSS 连接失败: " with nothing after the colon.
    Both failure branches must now carry a human-readable `message` too.

    Assertion-by-source-text broke twice: once when the 500 branch was
    reformatted, and once when `inspect.getsource(gs.Handler.do_POST)` came
    back with somebody else's lines (linecache/module state after a full run),
    so a perfectly working handler "failed".  Assert on the AST instead: every
    error branch do_POST emits must carry `ok` plus a `message`, whatever the
    formatting or the line numbers happen to be.
    """
    import ast
    from filtersyn import gui_server as gs

    tree = ast.parse(open(gs.__file__, encoding="utf-8").read())
    cls = next(n for n in ast.walk(tree)
               if isinstance(n, ast.ClassDef) and n.name == "Handler")
    fn = next(n for n in cls.body
              if isinstance(n, ast.FunctionDef) and n.name == "do_POST")

    branches = []
    for node in ast.walk(fn):
        if not (isinstance(node, ast.Call)
                and getattr(node.func, "attr", None) == "_json"):
            continue
        if len(node.args) < 2 or not isinstance(node.args[1], ast.Dict):
            continue
        code = getattr(node.args[0], "value", None)
        if not isinstance(code, int) or code < 400:
            continue
        branches.append((code, [k.value for k in node.args[1].keys
                                if isinstance(k, ast.Constant)]))

    assert branches, "do_POST has no error branch at all - did it get renamed?"
    for code, keys in branches:
        assert "ok" in keys, f"{code} branch has no ok flag: {keys}"
        assert "message" in keys, (
            f"{code} branch carries no message for the UI: {keys}")


def test_releasing_never_falls_back_to_the_argument_free_call():
    """`release_desktop()` with no arguments is not a no-op - it is the most
    destructive form there is.

    PyAEDT 1.8.0:  Desktop.release_desktop(close_projects=True, close_on_exit=True)
                   Design.release_desktop(close_projects=True, close_desktop=True)
    Both default to True, so a bare `rel()` closes every project and QUITS AEDT.
    A "try the signatures, then give up and call it plainly" fallback would
    therefore shut down the user's own HFSS every time we dropped a handle -
    which is precisely the session the user is working in.
    """
    from filtersyn.hfss.automation import _release_session

    class Rec:
        def __init__(self):
            self.calls = []

        def release_desktop(self, *a, **k):
            self.calls.append((a, k))
            if not a and not k:
                raise AssertionError("bare release_desktop() would quit AEDT")
            return True

    for close in (False, True):
        r = Rec()
        assert _release_session(r, close) is True
        assert r.calls, "must have released something"
        assert all(a or k for a, k in r.calls), \
            f"every call must carry arguments, got {r.calls}"

    # and an object that only accepts the OLD kwarg name (Desktop in 1.8.0)
    class OldSig:
        def __init__(self):
            self.calls = []

        def release_desktop(self, close_projects=True, close_on_exit=True):
            self.calls.append((close_projects, close_on_exit))
            return True

    o = OldSig()
    assert _release_session(o, close=False) is True
    assert o.calls == [(False, False)], o.calls


def test_releasing_a_stub_that_accepts_nothing_is_not_a_crime():
    """If no typed signature fits, do NOTHING.  Dropping our reference without a
    formal release is untidy; quitting the user's desktop is not."""
    from filtersyn.hfss.automation import _release_session

    class Stub:
        def release_desktop(self):
            raise AssertionError("bare release_desktop() would quit AEDT")

    assert _release_session(Stub(), close=False) is False
