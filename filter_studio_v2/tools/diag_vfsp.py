"""Diagnostic: run VFSp (high-order S21 fitting) and the plain MVF on the same
s2p and compare the extracted coupling matrices.

Usage:
    python tools/diag_vfsp.py                 # author's S1.s2p (9-pole, 3 TZ)
    python tools/diag_vfsp.py path.s2p N Nz f0_hz bw_hz
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from filtersyn.hfss.mvf import mvf_from_s2p                     # noqa: E402
from filtersyn.hfss.s2p import read_touchstone_full             # noqa: E402
from filtersyn.hfss.vfsp import vfsp_extract                    # noqa: E402

VEND = (ROOT.parent / "vendor" /
        "Coupling-Matrix-Extraction-Method-With-High-Order-Transmission-"
        "Coefficient-Fitting-Strategy-main")


def _db(x):
    return 20.0 * np.log10(np.maximum(np.abs(x), 1e-15))


def _zero_mhz(roots, f0, fbw):
    """Transmission-zero frequencies in MHz.

    A zero sits at s = j*Omega, so the FREQUENCY is set by the IMAGINARY part.
    The bandpass -> lowpass map is (f/f0 - f0/f)/FBW, which inverts to
    f = f0*(Om*FBW + sqrt(Om^2*FBW^2 + 4))/2; using the first-order
    approximation instead misplaces everything by tens of MHz on a narrow band.
    """
    om = np.imag(np.asarray(roots, complex))
    x = (om * fbw + np.sqrt(om * om * fbw * fbw + 4.0)) / 2.0
    return f0 * x / 1e6


def show(name, res, f0, bw):
    m = np.real(np.asarray(res["matrix"], complex))
    n2 = m.shape[0]
    fbw = bw / f0
    full = res.get("full") or {}
    inband = ""
    if full.get("freq_hz") is not None:
        w = np.asarray(full["omega"], float)
        mk = np.abs(w) <= 1.0                       # the passband
        d21 = _db(np.asarray(full["fit_s21"])[mk]) - _db(np.asarray(full["meas_s21"])[mk])
        d11 = _db(np.asarray(full["fit_s11"])[mk]) - _db(np.asarray(full["meas_s11"])[mk])
        inband = (f"  inband dB: S21 max|Δ|={np.max(np.abs(d21)):.3f} "
                  f"rms={np.sqrt(np.mean(d21**2)):.3f} | "
                  f"S11 max|Δ|={np.max(np.abs(d11)):.3f}")
    print(f"--- {name}: rms={res['rms']:.3e}  n_iter={res.get('iters')}  "
          f"|M|max={np.max(np.abs(m)):.3f}  "
          f"|Mii|max={np.max(np.abs(np.diag(m)[1:n2-1])):.3f}{inband}")
    z = np.asarray(res.get("zeros", []), complex)
    if z.size:
        fz = _zero_mhz(z, f0, fbw)
        print("    TZ (MHz): " + ", ".join(f"{v:.1f}" for v in np.sort(fz)))
    print("    diag(MHz): " + ", ".join(
        f"{f0*(1.0+float(np.real(m[i, i]))*fbw/2.0)/1e6:.1f}"
        for i in range(1, n2 - 1)))
    main = ", ".join(f"{m[i, i+1]:.4f}" for i in range(n2 - 1))
    print(f"    main: {main}")
    print(f"    ports: {m[0,0]:.4f} / {m[-1,-1]:.4f}   "
          f"in: {m[0,1]:.4f}, {m[0,-2]:.4f}")


def main():
    if len(sys.argv) >= 6:
        path = sys.argv[1]
        N, Nz = int(sys.argv[2]), int(sys.argv[3])
        f0, bw = float(sys.argv[4]), float(sys.argv[5])
    else:
        path = str(VEND / "S1.s2p")
        N, Nz = 9, 3
        f0 = float(np.sqrt(1920.0 * 1980.0) * 1e6)
        bw = 60e6
    band = [f0 - bw / 2.0, f0 + bw / 2.0]
    freq, s11, s21, s12, s22 = read_touchstone_full(path, band_hz=band)
    print(f"file={path}\nN={N} Nz={Nz} f0={f0/1e6:.1f} MHz BW={bw/1e6:.1f} MHz "
          f"pts={freq.size}  f=[{freq.min()/1e6:.1f},{freq.max()/1e6:.1f}] MHz")

    for nz in (Nz, max(Nz - 1, 0), Nz + 1):
        try:
            v = vfsp_extract(freq, s11, s21, s12, s22, N, nz, f0, bw)
            show(f"VFSp Nz={nz}", v, f0, bw)
        except Exception as exc:                                  # noqa: BLE001
            print(f"--- VFSp Nz={nz}: FAILED {type(exc).__name__}: {exc}")
        try:
            m = mvf_from_s2p(path, N, nz, f0, bw, band_hz=band)
            show(f"MVF  Nz={nz}", m, f0, bw)
        except Exception as exc:                                  # noqa: BLE001
            print(f"--- MVF  Nz={nz}: FAILED {type(exc).__name__}: {exc}")
    # what did the engine pick
    v = vfsp_extract(freq, s11, s21, s12, s22, N, Nz, f0, bw)
    print("\nVFSp zeros (all fitted, real part / mag):")
    for z in np.sort_complex(np.asarray(v["zeros_all"])):
        print(f"    {z.real:+.4f}{z.imag:+.4f}j   |z|={abs(z):.4f}")


if __name__ == "__main__":
    main()
