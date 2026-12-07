"""Ideal target response for HFSS closed-loop fitting.

Turns a synthesized normalized coupling matrix into the IDEAL bandpass
S-parameters on a REAL frequency grid (Hz) and writes them as a .s2p file.
That file is the target the HFSS measurement is fitted against.

Normalized <-> real frequency (user's convention, same as the GUI):
    Omega = (f/f0 - f0/f) / FBW          fbw = (f2 - f1)/sqrt(f1 f2)
So the coupling-matrix response `cm_response(M, Omega)` becomes a bandpass
response centred at f0 with fractional bandwidth FBW.
"""
from __future__ import annotations

import numpy as np

from ..generalized import cm_response


def omega_from_freq(freq_hz, f0_hz, fbw):
    """Real frequency (Hz) -> normalized low-pass Omega (vectorized)."""
    f = np.asarray(freq_hz, float)
    return (f / f0_hz - f0_hz / f) / fbw


def fbw_from_edges(f1_hz, f2_hz):
    return (f2_hz - f1_hz) / np.sqrt(f1_hz * f2_hz)


def ideal_response_real(freq_hz, matrix, f0_hz, fbw, c_ports=(0.0, 0.0)):
    """Ideal bandpass S11/S21 (complex) of a normalized coupling matrix.

    freq_hz : real frequencies (Hz)
    matrix  : normalized N+2 coupling matrix
    f0_hz   : centre frequency (Hz)
    fbw     : fractional bandwidth
    """
    om = omega_from_freq(freq_hz, f0_hz, fbw)
    return cm_response(np.asarray(matrix, float), om, c_ports=c_ports)


def ideal_grid(f1_hz, f2_hz, span=6.0, n=801, in_band_pts=None):
    """A frequency grid centred on the band, `span` x wide.  Returns Hz.

    The equal-ripple return-loss peaks of an N-pole Chebyshev sit at
    Omega = cos(k*pi/N) inside the band, so the in-band region carries all
    the structure and must be sampled densely; the skirts can be coarser.
    The exact band edges are pinned too.
    """
    f1_hz, f2_hz = float(f1_hz), float(f2_hz)
    f0 = np.sqrt(f1_hz * f2_hz)
    bw = f2_hz - f1_hz
    lo = max(f0 - span * bw / 2.0, f0 * 0.05)
    hi = f0 + span * bw / 2.0
    if in_band_pts is None:
        in_band_pts = max(int(n * 0.5), 51)      # half the points in band
    in_band_pts = min(in_band_pts, n - 4)
    band = np.linspace(f1_hz, f2_hz, in_band_pts)
    n_side = max((n - in_band_pts) // 2, 3)
    left = np.linspace(lo, f1_hz, n_side + 1)[:-1]
    right = np.linspace(f2_hz, hi, n_side + 1)[1:]
    return np.sort(np.concatenate([left, band, right]))


def export_ideal_s2p(out_path, matrix, f0_hz, fbw, f1_hz, f2_hz,
                     span=6.0, n=801, c_ports=(0.0, 0.0), in_band_pts=None):
    """Compute and write the ideal .s2p.  Returns (path, summary dict)."""
    from .automation import write_touchstone
    freq = ideal_grid(f1_hz, f2_hz, span=span, n=n, in_band_pts=in_band_pts)
    s11, s21 = ideal_response_real(freq, matrix, f0_hz, fbw, c_ports=c_ports)
    write_touchstone(out_path, freq, s11, s21,
                     comment=f"Filter Studio ideal f0={f0_hz/1e9:.4f}GHz "
                             f"FBW={fbw:.4f}")
    return out_path, {"n_points": int(freq.size),
                      "f_lo_ghz": float(freq[0] / 1e9),
                      "f_hi_ghz": float(freq[-1] / 1e9),
                      "f0_ghz": float(f0_hz / 1e9), "fbw": float(fbw)}
