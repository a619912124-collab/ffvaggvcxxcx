"""Parsing of the stopband-spec rows sent by the GUI.

Regression focus: a "stop frequency" box left blank (or holding a stray 0)
means *single-point spec*, not an invalid 0 MHz frequency.
"""
import math

import pytest

from filtersyn.gui_server import _f_to_omega, _opt_mhz, _parse_specs

F0 = math.sqrt(2.0e9 * 2.3e9)          # geometric centre of 2000-2300 MHz
FBW = 3.0e8 / F0


def _parse(specs):
    return _parse_specs({"specs": specs}, F0, FBW)


def test_zero_stop_frequency_means_single_point():
    """Regression: 0 in the 'stop' box must not raise 'must be positive'."""
    got = _parse([{"f1_mhz": 2400, "f2_mhz": 0, "db": 40}])
    assert len(got) == 1
    lo, hi, db = got[0]
    assert db == 40.0
    assert abs(lo - hi) < 1e-12          # collapsed to a single point
    assert abs(lo - _f_to_omega(2400e6, F0, FBW)) < 1e-12


@pytest.mark.parametrize("blank", ["", None])
def test_blank_stop_frequency_means_single_point(blank):
    got = _parse([{"f1_mhz": 2400, "f2_mhz": blank, "db": 40}])
    lo, hi, _ = got[0]
    assert abs(lo - hi) < 1e-12


def test_missing_stop_key_means_single_point():
    got = _parse([{"f1_mhz": 2400, "db": 40}])
    lo, hi, _ = got[0]
    assert abs(lo - hi) < 1e-12


def test_stop_below_start_is_rejected_with_index():
    with pytest.raises(ValueError, match="第 1 条.*上限小于下限"):
        _parse([{"f1_mhz": 2600, "f2_mhz": 2400, "db": 40}])


def test_negative_frequency_reports_the_offending_row_and_value():
    with pytest.raises(ValueError) as e:
        _parse([{"f1_mhz": 2400, "db": 40},
                {"f1_mhz": -5, "f2_mhz": 0, "db": 30}])
    msg = str(e.value)
    assert "第 2 条" in msg
    assert "必须为正数" in msg
    assert "-5" in msg                    # the value actually received


def test_missing_start_frequency_is_reported():
    with pytest.raises(ValueError, match="缺少起始频率"):
        _parse([{"f1_mhz": 0, "db": 40}])


def test_missing_db_is_reported():
    with pytest.raises(ValueError, match="缺少抑制要求"):
        _parse([{"f1_mhz": 2400, "db": 0}])


def test_spec_inside_passband_is_rejected():
    with pytest.raises(ValueError, match="落在通带内"):
        _parse([{"f1_mhz": 2100, "f2_mhz": 2200, "db": 40}])


def test_valid_band_maps_to_normalised_frequency():
    got = _parse([{"f1_mhz": 2400, "f2_mhz": 2600, "db": 45}])
    lo, hi, db = got[0]
    assert db == 45.0
    assert lo > 1.0 and hi > lo
    assert abs(lo - _f_to_omega(2400e6, F0, FBW)) < 1e-12
    assert abs(hi - _f_to_omega(2600e6, F0, FBW)) < 1e-12


def test_spec_below_passband_is_accepted():
    got = _parse([{"f1_mhz": 1700, "f2_mhz": 1800, "db": 40}])
    lo, hi, _ = got[0]
    assert hi < -1.0 and hi > lo


def test_no_specs_is_not_an_error():
    assert _parse([]) == []
    assert _parse_specs({}, F0, FBW) == []


@pytest.mark.parametrize("raw,expected", [
    (None, None), ("", None), (0, None), (0.0, None), (False, None),
    (2400, 2400.0), ("2400", 2400.0), (-3, -3.0), (2.5, 2.5),
])
def test_opt_mhz_blank_semantics(raw, expected):
    assert _opt_mhz(raw) == expected


def test_opt_mhz_rejects_garbage():
    with pytest.raises(ValueError, match="无法解析"):
        _opt_mhz("abc")
