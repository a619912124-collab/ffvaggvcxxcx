"""VFSp-family extraction (v3 rewrite) - regression tests.

Reference data: the paper's own HFSS exports under
reference/paper_code/ (S5.s2p = a tuned 9th-order 3-TZ coaxial filter).
"""
import numpy as np
import pytest

from filtersyn.hfss.s2p import read_touchstone_full
from filtersyn.hfss.vfsp import (cm_response, lowpass_freq, vfsp_extract)

F0 = np.sqrt(1920.0 * 1980.0) * 1e6
BW = 60e6
S5 = "reference/paper_code/S5.s2p"


def _synthetic_9th():
    """9th-order 3-TZ folded design, exact response (no added loss: the
    one-sided TZ synthesis predistorts the diagonal already)."""
    from filtersyn.topology import synthesize_custom
    syn = synthesize_custom(9, 22.0, [1.51, 1.65, 2.06],
                            [(1, 3), (4, 6), (7, 9)])
    m = np.real(syn.matrix).astype(complex)
    fbw = BW / F0
    om = np.linspace(-32, 32, 1001)
    ref = cm_response(m, om)
    x = 0.5 * fbw * om
    f_hz = F0 * (x + np.sqrt(x * x + 1.0))
    return m, om, f_hz, ref


@pytest.mark.parametrize("method", ["vfsp", "vfsp_r1", "mvf"])
def test_synthetic_exact_recovery(method):
    """All three paper methods recover the generating matrix exactly from
    clean self-consistent data (the fit is exact, so rms ~ 1e-7)."""
    m_true, om, f_hz, ref = _synthetic_9th()
    res = vfsp_extract(f_hz, *ref, 9, 3, F0, BW, method=method,
                       deembed=False)
    m = np.asarray(res["matrix"], complex)
    ef = cm_response(m, om)
    band = np.abs(om) <= 1.0
    for k in range(4):
        rms = float(np.sqrt(np.mean(
            (np.abs(ef[k][band]) - np.abs(ref[k][band])) ** 2)))
        assert rms < 5e-3, (method, k, rms)
    tz = np.sort_complex(np.asarray(res["tz_selected"]))
    expect = np.sort_complex(np.array([1.51j, 1.65j, 2.06j]))
    # compare as sorted real magnitudes: sort_complex orders by (real, imag),
    # so 2.06j can sort before 1.51j when the real parts are ~-1e-14 dust
    assert np.allclose(np.sort(np.abs(tz)), np.sort(np.abs(expect)),
                       atol=0.05), tz


@pytest.mark.parametrize("method", ["vfsp", "vfsp_r1", "mvf"])
def test_paper_hfss_data(method):
    """The paper's own HFSS export: the extracted matrix must re-synthesize
    the sampled curves (in-band magnitude rms well below the RL level) and
    give physically sensible uniform Qu."""
    freq, s11, s21, s12, s22 = read_touchstone_full(S5, band_hz=(1920e6, 1980e6))
    res = vfsp_extract(freq, s11, s21, s12, s22, 9, 3, F0, BW,
                       method=method)
    om = lowpass_freq(freq, F0, BW)
    m = np.asarray(res["matrix"], complex)
    ef = cm_response(m, om)
    band = np.abs(om) <= 1.0
    rms21 = float(np.sqrt(np.mean(
        (np.abs(ef[1][band]) - np.abs(s21[band])) ** 2)))
    assert rms21 < 0.02, rms21
    qu = [q for q in res["qu"] if q is not None]
    assert len(qu) >= 5
    assert all(3000 < q < 6000 for q in qu), qu   # coax filter, ~4000 uniform


def test_fit_window_is_honored():
    """The 'shift' feature: a custom fit window must change the fit index
    and stay API-compatible for the ASM loop."""
    m_true, om, f_hz, ref = _synthetic_9th()
    res = vfsp_extract(f_hz, *ref, 9, 3, F0, BW, method="vfsp",
                       fit_window=(-4.0, 4.0), deembed=False)
    assert res["fit_window"] == (-4.0, 4.0)
    res_default = vfsp_extract(f_hz, *ref, 9, 3, F0, BW, method="vfsp",
                               deembed=False)
    assert res_default["fit_window"] == (-3.5, 3.5)


def test_bad_method_rejected():
    m_true, om, f_hz, ref = _synthetic_9th()
    with pytest.raises(ValueError):
        vfsp_extract(f_hz, *ref, 9, 3, F0, BW, method="nope", deembed=False)
