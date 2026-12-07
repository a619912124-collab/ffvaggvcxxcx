"""Touchstone (.s2p) reader + resonance extraction for HFSS round-trip.

The design loop the user runs:
    synthesis (target)  ->  model it in HFSS  ->  export .s2p
        ->  read it back here  ->  extract each resonator's f / Q
        ->  recompute the physical dimensions that hit the target.

This module does the middle: parse the Touchstone file and pull out the
resonances (f0 and loaded Q) so the physical mapper can invert them.  It is
pure numpy, no pyaedt, so it also works on measured VNA data.
"""
from __future__ import annotations

import re
import numpy as np

# --------------------------------------------------------- option line
# Touchstone declaration: # <freq unit> <parameter> <format> R <ref impedance>
#
# Every field is optional and the reference impedance may be ABSENT.  HFSS
# writes both forms, and which one it emits is not stable between exports of
# the same design - observed on one machine, minutes apart:
#
#       # GHz S MA R 49.950675        (16:03 and 16:13)
#       # GHz S MA                    (in between)
#
# The regex this replaces ended in a MANDATORY `R <number>`.  On the second
# form it therefore matched nothing, the whole declaration was dropped - unit
# included - and the GHz numbers were handed on as if they were Hz.  That is a
# silent factor of 1e9, and downstream it is not subtle in the way one would
# hope: MVF returned a coupling matrix with 1e10 entries, and the closed loop's
# in-band deviation check found no samples at all and reported a 0 dB match,
# i.e. "converged", on a design it had completely misread.
_FREQ_UNITS = {"hz": 1.0, "khz": 1.0e3, "mhz": 1.0e6, "ghz": 1.0e9}
_PARAMS = ("s", "y", "z", "g", "h")
_FORMATS = ("db", "ma", "ri")

# Plausible span for a Touchstone frequency grid, in Hz.  A grid outside it
# cannot be an RF sweep, which in practice means the unit was misread.  See
# `_check_frequency_grid`.
FREQ_MIN_HZ = 1.0e3
FREQ_MAX_HZ = 1.0e14


def _parse_option_line(line):
    """Touchstone option line -> (freq_mult, param, fmt, ref_ohm), or None.

    Fields are positional but all optional, so they are read positionally and
    the reference impedance is *searched for* in what is left instead of being
    required at the end.
    """
    toks = line.lstrip("#").split()
    if not toks:
        return None
    mult, param, fmt, ref = 1.0e9, "s", "ma", 50.0    # no unit -> GHz (spec)
    i = 0
    if toks[i].lower() in _FREQ_UNITS:
        mult = _FREQ_UNITS[toks[i].lower()]
        i += 1
    if i < len(toks) and toks[i].lower() in _PARAMS:
        param = toks[i].lower()
        i += 1
    if i < len(toks) and toks[i].lower() in _FORMATS:
        fmt = toks[i].lower()
        i += 1
    m = re.search(r"(?:^|\s)r\s*([0-9]*\.?[0-9]+)", " ".join(toks[i:]), re.I)
    if m:
        try:
            ref = float(m.group(1))
        except ValueError:
            pass
    return mult, param, fmt, ref


# Decade factors to try when the file does not declare its frequency unit, or
# declares one the numbers plainly contradict, and the caller has told us which
# band the sweep is supposed to cover.  See `read_touchstone_full`.
#
# This is not a guess.  HFSS was caught emitting BOTH forms inside a single
# round of the closed loop - `_sm_base.s2p` with no option line at all holding
# GHz numbers, `_sm_probe_1.s2p` from the same round holding Hz with a proper
# `# HZ S MA R 50`.  A file cannot say which it meant when it says nothing, but
# the caller always knows which band the filter lives in, and only ONE decade
# puts the grid there.
UNIT_RESCUE = (1.0e9, 1.0e-9, 1.0e6, 1.0e-6, 1.0e3, 1.0e-3)


def _covers_band(freq, band_hz):
    """Does this grid plausibly belong to `band_hz` (f_lo, f_hi), in Hz?

    Deliberately generous - 2x of slack on each side - because an HFSS sweep
    may be narrower or wider than the filter's own band and that is fine.  What
    it rejects is a grid a decade or more away, which is the signature of a
    misread unit.
    """
    lo, hi = float(band_hz[0]), float(band_hz[1])
    f = np.asarray(freq, float)
    return bool(f.size and f.max() >= lo * 0.5 and f.min() <= hi * 2.0)


def _resolve_frequency_grid(freq, path, opt_line, band_hz, note):
    """Band-anchored unit rescue -> the final Hz grid.

    When `band_hz` is known and the grid (after the declared/assumed unit)
    does not land on it, each decade factor in `UNIT_RESCUE` is tried and the
    one that puts the sweep on the band is used.  If none does, the file is
    refused rather than read as nonsense.  Without `band_hz` there is nothing
    to anchor against, so the grid is returned untouched for `_check_frequency_grid`
    to trip on.

    The `note` dict, if given, is told what happened: `scale` (None when the
    file needed no help, else the decade factor applied) and `f_hz` (the final
    grid).  A caller can therefore report a flaky export instead of silently
    compensating for it.
    """
    f = np.asarray(freq, float)
    if band_hz is None:
        return f
    # already on the band and physically sane -> leave it alone
    if (_covers_band(f, band_hz) and f.min() > 0.0
            and f.min() >= FREQ_MIN_HZ and f.max() <= FREQ_MAX_HZ):
        return f
    for sc in UNIT_RESCUE:
        cand = f * sc
        if (cand.size and cand.min() > 0.0
                and cand.min() >= FREQ_MIN_HZ and cand.max() <= FREQ_MAX_HZ
                and _covers_band(cand, band_hz)):
            if note is not None:
                note["scale"] = sc
            return cand
    where = (f"（选项行 {opt_line!r}）" if opt_line
             else "（文件没有 # 选项行）")
    raise ValueError(
        f"{path}: 频率网格 {float(f.min()):.6g} … {float(f.max()):.6g} Hz "
        f"无法对应已知工作频带 {float(band_hz[0]):.6g} … {float(band_hz[1]):.6g} Hz"
        f"{where}，所有可能的单位换算都试过了仍不匹配")


def _check_frequency_grid(freq, path, opt_line=None):
    """Refuse a frequency grid that cannot be an RF sweep.

    This is the tripwire for a misread unit.  Without it the failure is
    perfectly quiet: a file whose GHz numbers are taken for Hz still parses,
    still produces a smooth coupling matrix, and in the closed loop the
    in-band mask simply comes out empty - which reads as a perfect match
    unless someone checks for it.  Refusing loudly is the only safe answer.
    """
    f = np.asarray(freq, float)
    if f.size == 0 or not np.all(np.isfinite(f)):
        raise ValueError(f"{path}: 频率列含非有限值")
    lo, hi = float(f.min()), float(f.max())
    if lo <= 0.0 or hi < FREQ_MIN_HZ or hi > FREQ_MAX_HZ:
        where = (f"（选项行 {opt_line!r}）" if opt_line
                 else "（文件没有 # 选项行）")
        raise ValueError(
            f"{path}: 频率范围 {lo:.6g} … {hi:.6g} Hz 不可能是射频扫频{where}，"
            "多半是 Touchstone 的频率单位没有被读到")


def read_touchstone_full(path, band_hz=None, note=None):
    """Read a 2-port Touchstone file -> (freq_hz, s11, s21, s12, s22).

    HFSS exports the FULL 2x2 matrix by default (9 numbers per frequency:
    f, S11, S21, S12, S22); some tools write the compact 5-number form.
    `read_touchstone` above only returns the first column - the MVF
    extraction needs S22 as well, hence this variant.

    Units come from the `#` option line in whatever form it takes - see
    `_parse_option_line`.  A file with NO usable option line keeps the
    historical reading: the numbers are already Hz.  The spec default is GHz,
    but such a file is out of spec either way and every file this project has
    written without the line is in Hz.

    `band_hz` - the (f_lo, f_hi) the filter lives in, in Hz - is the anchor
    that resolves the ambiguity HFSS keeps creating.  When it is given and the
    grid does not land on that band, the decadal scalings in `UNIT_RESCUE` are
    tried and the one that does is used; if none does, the file is refused
    rather than read as nonsense.  Pass a dict as `note` to be told what
    happened: it is filled with `opt_line`, `scale` (None when nothing was
    rescaled) and `f_hz`, so a caller can report a flaky export instead of
    quietly compensating for it.
    """
    with open(path, "r", errors="ignore") as fh:
        lines = [ln.split("!", 1)[0] for ln in fh]        # strip comments
    freq_mult = 1.0
    param = "s"
    fmt = "ma"
    ref = 50.0
    opt_line = None
    nums = []
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if s.startswith("#"):
            parsed = _parse_option_line(s)
            if parsed is not None:
                freq_mult, param, fmt, ref = parsed
                opt_line = s
            continue
        nums.extend(float(x) for x in s.split())
    per = _detect_stride(nums)
    if per is None:
        raise ValueError(f"{path}: 无法解析数据行（既非 5 列也非 9 列）")
    nfreq = len(nums) // per
    if nfreq < 2:
        raise ValueError(f"{path}: need at least 2 frequency points")
    a = np.array(nums[:nfreq * per]).reshape(nfreq, per)
    freq = a[:, 0] * freq_mult

    if note is not None:
        note["opt_line"] = opt_line
        note["scale"] = None
    freq = _resolve_frequency_grid(freq, path, opt_line, band_hz, note)
    _check_frequency_grid(freq, path, opt_line)
    if note is not None:
        note["f_hz"] = freq

    def conv(re_v, im_v):
        if fmt == "ri":
            return re_v + 1j * im_v
        mag = 10 ** (re_v / 20.0) if fmt == "db" else re_v
        return mag * np.exp(1j * np.deg2rad(im_v))

    if param == "y":
        y11 = conv(a[:, 1], a[:, 2])
        y21 = conv(a[:, 3], a[:, 4])
        y12 = y21.copy()
        y22 = (conv(a[:, 5], a[:, 6]) if per >= 9 else y11.copy())
        return freq, y11, y21, y12, y22
    s11 = conv(a[:, 1], a[:, 2])
    s21 = conv(a[:, 3], a[:, 4])
    if per >= 9:
        s12 = conv(a[:, 5], a[:, 6])
        s22 = conv(a[:, 7], a[:, 8])
    else:
        s12, s22 = s21.copy(), s11.copy()     # assume reciprocal / symmetric
    return freq, s11, s21, s12, s22


def read_touchstone(path, band_hz=None, note=None):
    """Read a 2-port Touchstone file -> (freq_hz, s11, s21) complex arrays."""
    freq, s11, s21, _s12, _s22 = read_touchstone_full(path, band_hz=band_hz,
                                                      note=note)
    return freq, s11, s21


def _detect_stride(nums):
    """Detect 5 vs 9 numbers per frequency (compact vs full 2-port block)."""
    n = len(nums)
    for per in (9, 5):
        if n % per == 0 and n // per >= 2:
            return per
    return None


def _refine_peak(freq, mag, i):
    """Parabolic interpolation around index i for a sub-bin peak frequency."""
    if i <= 0 or i >= len(mag) - 1:
        return freq[i]
    y0, y1, y2 = mag[i - 1], mag[i], mag[i + 1]
    denom = (y0 - 2 * y1 + y2)
    if abs(denom) < 1e-30:
        return freq[i]
    delta = 0.5 * (y0 - y2) / denom
    return freq[i] + delta * (freq[i + 1] - freq[i - 1]) / 2.0


def extract_resonances(freq, s11, s21, n_expected=None, prom_db=-3.0):
    """Find the filter resonances -> list of {f0, Q, dip_db}.

    Resonances are the minima of |S11| (equivalently the |S21| passband
    features).  Each resonance frequency is refined by parabolic interpolation
    and its loaded Q from the width where the dip rises `prom_db` above the
    minimum, Q = f0 / BW.
    """
    f = np.asarray(freq, float)
    mag11 = 20 * np.log10(np.maximum(np.abs(s11), 1e-12))
    mag21 = 20 * np.log10(np.maximum(np.abs(s21), 1e-12))
    # local minima of |S11| (resonance notches)
    mins = [i for i in range(1, len(f) - 1)
            if mag11[i] <= mag11[i - 1] and mag11[i] < mag11[i + 1]]
    if n_expected is not None and len(mins) > n_expected:
        # keep the n deepest notches (strongest resonances)
        mins = sorted(mins, key=lambda i: mag11[i])[:n_expected]
        mins.sort()
    out = []
    for i in mins:
        f0 = _refine_peak(f, mag11, i)
        floor = mag11[i]
        thr = floor + abs(prom_db)
        # walk out to prom_db on both sides
        lo = i
        while lo > 0 and mag11[lo] < thr:
            lo -= 1
        hi = i
        while hi < len(f) - 1 and mag11[hi] < thr:
            hi += 1
        bw = abs(f[hi] - f[lo])
        q = f0 / bw if bw > 0 else float("inf")
        out.append({"f0": float(f0), "Q": float(q),
                    "dip_db": float(floor),
                    "peak21_db": float(mag21[i])})
    return out


def measure_two_port(path, n_expected=None):
    """Convenience: read an s2p and return (freq, s11, s21, resonances)."""
    freq, s11, s21 = read_touchstone(path)
    res = extract_resonances(freq, s11, s21, n_expected=n_expected)
    return freq, s11, s21, res
