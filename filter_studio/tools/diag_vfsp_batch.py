"""Batch check: VFSp on every sample shipped with the upstream repository."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"C:\Users\arisp\WorkBuddy\2026-09-30-22-26-09\filter_studio")
sys.path.insert(0, str(ROOT))
V = Path(r"C:\Users\arisp\WorkBuddy\2026-09-30-22-26-09\vendor\Coupling-Matrix-"
         r"Extraction-Method-With-High-Order-Transmission-Coefficient-Fitting-"
         r"Strategy-main")

from filtersyn.hfss.mvf import mvf_from_s2p            # noqa: E402
from filtersyn.hfss.s2p import read_touchstone_full    # noqa: E402
from filtersyn.hfss.vfsp import vfsp_extract           # noqa: E402

F0 = float(np.sqrt(1920.0 * 1980.0) * 1e6)
BW = 60e6
BAND = [F0 - BW / 2, F0 + BW / 2]
CASES = ([(f"S{i}.s2p", 9, 3) for i in range(1, 7)]
         + [(f"D{i}.s2p", 9, 3) for i in range(1, 11)]
         + [("1900mea.s2p", 6, 2)])


def db(x):
    return 20 * np.log10(np.maximum(np.abs(x), 1e-15))


def zero_mhz(roots, f0, fbw):
    """TZ frequency from the IMAGINARY part of s = j*Omega (exact inverse map)."""
    om = np.imag(np.asarray(roots, complex))
    x = (om * fbw + np.sqrt(om * om * fbw * fbw + 4.0)) / 2.0
    return np.sort(f0 * x / 1e6)


def stats(res):
    full = res["full"]
    w = np.asarray(full["omega"])
    mk = np.abs(w) <= 1.0
    d21 = db(np.asarray(full["fit_s21"])[mk]) - db(np.asarray(full["meas_s21"])[mk])
    d11 = db(np.asarray(full["fit_s11"])[mk]) - db(np.asarray(full["meas_s11"])[mk])
    m = np.real(np.asarray(res["matrix"], complex))
    n2 = m.shape[0]
    fz = zero_mhz(res["zeros"], F0, BW / F0)
    return dict(rms=res["rms"], mmax=np.max(np.abs(m)),
                mii=np.max(np.abs(np.diag(m)[1:n2 - 1])),
                s21max=np.max(np.abs(d21)), s21rms=np.sqrt(np.mean(d21 ** 2)),
                s11max=np.max(np.abs(d11)),
                tz=",".join(f"{v:.0f}" for v in fz))


def main():
    rows = []
    for name, N, Nz in CASES:
        path = V / name
        freq, s11, s21, s12, s22 = read_touchstone_full(str(path), band_hz=BAND)
        try:
            row = stats(vfsp_extract(freq, s11, s21, s12, s22, N, Nz, F0, BW))
            tag = "VFSp"
        except Exception as exc:                            # noqa: BLE001
            row = {"rms": float("nan"), "mmax": -1, "mii": -1, "s21max": -1,
                   "s21rms": -1, "s11max": -1,
                   "tz": f"FAIL {type(exc).__name__}: {exc}"}
            tag = "VFSp"
        rows.append((name, tag, row))
        try:
            row = stats(mvf_from_s2p(str(path), N, Nz, F0, BW, band_hz=BAND))
            rows.append((name, "MVF", row))
        except Exception as exc:                            # noqa: BLE001
            rows.append((name, "MVF", {"rms": float("nan"), "mmax": -1, "mii": -1,
                                       "s21max": -1, "s21rms": -1, "s11max": -1,
                                       "tz": f"FAIL {type(exc).__name__}"}))
    print(f"{'file':<14}{'eng':<6}{'rms':>10}{'|M|max':>8}{'|Mii|':>7}"
          f"{'S21max':>8}{'S21rms':>8}{'S11max':>8}  TZ(MHz)")
    for name, tag, r in rows:
        print(f"{name:<14}{tag:<6}{r['rms']:>10.2e}{r['mmax']:>8.3f}"
              f"{r['mii']:>7.3f}{r['s21max']:>8.3f}{r['s21rms']:>8.3f}"
              f"{r['s11max']:>8.3f}  {r['tz']}")


if __name__ == "__main__":
    main()
