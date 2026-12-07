"""Backend integration for the diplexer endpoint (/api/diplexer)."""
import math

import numpy as np

from filtersyn.gui_server import diplexer_request


def _req(topology="parallel", qu=1000, points=401, **kw):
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
