"""Coupling-matrix EXTRACTION entry point - VFSp only.

The extraction engine lives in `vfsp.py` (Xie Hanyu / Wu Bian et al., *高阶S21
拟合策略在耦合矩阵提取方法中的运用*, Xidian University Journal 2024; upstream
MATLAB `Yellowbooker/Coupling-Matrix-Extraction-Method-With-High-Order-
Transmission-Coefficient-Fitting-Strategy`).  The shared lowpass /
de-embedding / transversal-matrix substrate it builds on is `pe_core.py`.

    read .s2p (full 2x2: S11 S21 S12 S22)
      -> lowpass prototype frequency   s = j*(f/CF - CF/f)/FBW
      -> [optional] phase / magnitude de-embedding of the port loading
      -> joint vector fit of S11 / S12 / S22 with a FULL degree-N S21
         numerator (this is the paper's point: the numerator is never truncated
         to the assumed zero count)
      -> pick the Nz real-frequency zeros |Re s| <= TZ_RANGE
      -> rebuild the denominator from the Feldtkeller identity
             E * T = F * F22 - P^2
         whose 2N roots are sorted by real part and split into E (first N) and
         T (last N)
      -> residues -> transversal matrix -> rotations -> FOLDED matrix

The result is `(N+2)x(N+2)` in the SAME convention as the synthesizer
( A = G + j*Omega*C + j*M ), so it can be laid out next to the synthesized one
entry by entry.  Nothing here ever sees the synthesized matrix, so the
comparison the GUI draws is honest.

Why the older MVF engine is gone
--------------------------------
MVF fitted Y11/Y12/Y22 on common poles with an S21 numerator of degree Nz -
exactly the assumed zero count.  When that count does not match the data, the
only way to reduce the residual is to invent an extra coupling path, and the
extraction "grows" a parasitic cavity.  Measured on the author's S1 sample
(9th order, 3 zeros, 1920-1980 MHz): asking for Nz=4 threw the 4th zero to
~860 MHz, a full GHz outside the band, and the loop then chased it.  Its
in-band S11 was also the worse of the two - up to 15.7 dB error on D9 where
VFSp stays under 0.52 dB.  VFSp fits first and selects afterwards, so a wrong
count simply drops a zero.

The two function names below are kept as the stable call surface the closed
loop and the GUI already use; `engine=` is accepted and validated but no longer
selects anything - VFSp IS the extraction.
"""
from __future__ import annotations

import numpy as np

# The substrate used to live in this module; it now lives in pe_core.py.  We
# re-export it here so the many call sites (and tests) that reach for
# `mvf.lowpass_freq` / `mvf.deembed_2p` keep working.
from .pe_core import (auto_window, cm_response_cplx, deembed_2p,  # noqa: F401
                      lowpass_freq, qu_from_matrix, reembed, ripple_edges,
                      sto_y, _band_indices, _best_phase, _cauchy, _init_poles,
                      _lsq, _relocate, _sign_canonical, _vf_single)

__all__ = ["mvf_extract", "mvf_from_s2p", "DEFAULT_ENGINE", "ENGINES",
           "lowpass_freq", "sto_y", "deembed_2p", "reembed",
           "cm_response_cplx", "qu_from_matrix", "auto_window",
           "ripple_edges"]

# The historical engine names are still accepted so an old request dict (or a
# saved project) does not crash, but they all resolve to VFSp now.
DEFAULT_ENGINE = "vfsp"
ENGINES = ("vfsp",)
_ACCEPTED_ENGINE_NAMES = frozenset({
    "vfsp", "hso", "high-order", "high_order",
    "mvf", "auto", "y", "yper",
})


def _resolve_engine(name):
    """Map any historical engine name onto the only engine we ship."""
    key = str(name or DEFAULT_ENGINE).strip().lower()
    if key not in _ACCEPTED_ENGINE_NAMES:
        raise ValueError(
            f"未知的提取引擎 {name!r}。MVF 引擎已移除，现在只有 VFSp"
            f"（高阶 S21 拟合策略）；历史名称 {sorted(_ACCEPTED_ENGINE_NAMES)} "
            f"都映射到它。")
    return "vfsp"


def mvf_extract(freq_hz, s11, s21, s12, s22, N, Nz, cf_hz, bw_hz, **kw):
    """Public entry point: coupling-matrix extraction (VFSp).

    Parameters
    ----------
    freq_hz, s11, s21, s12, s22 : the measured/simulated 2x2 S-parameters
    N, Nz : filter order and the number of transmission zeros to select
    cf_hz, bw_hz : lowpass mapping centre and bandwidth

    Remaining keyword arguments are forwarded to `vfsp.vfsp_extract`, which
    owns the full list (`deembed`, `multistart`, `mapping`, `iters`, `span`,
    `w_lim`, `tz_range`, `fit_weight`, `pole_seed`, `de_seed`, ...).  With the
    default `multistart=True` several (window x pole-seed x de-embedding)
    combinations are tried and the one that reproduces the measured
    S-parameters best wins - vector fitting is non-convex, and that is what
    makes the result trustworthy on an untuned model.  The per-attempt
    residuals come back under the `multistart` key.

    `engine` is accepted for backward compatibility and ignored.
    """
    _resolve_engine(kw.pop("engine", DEFAULT_ENGINE))
    from .pe_core import ripple_edges
    from .vfsp import vfsp_extract

    mapping = str(kw.pop("mapping", "target") or "target").lower()
    drop_db = float(kw.get("drop_db", 3.0) or 3.0)
    # Resolve the mapping ONCE, here.  Recomputing it inside the multistart
    # workers would silently re-map the already-resolved (cf, BW) a second time
    # and mix two coordinate systems.
    if mapping == "measured":
        edges = ripple_edges(freq_hz, s21, drop_db=drop_db)
        if edges is not None:
            f_lo, f_hi = float(edges[0]), float(edges[1])
            cf_hz = float(np.sqrt(f_lo * f_hi))
            bw_hz = float(f_hi - f_lo)
    out = vfsp_extract(freq_hz, s11, s21, s12, s22, N, Nz, cf_hz, bw_hz,
                       mapping=mapping, **kw)
    out["engine"] = "vfsp"
    return out


def mvf_from_s2p(path, N, Nz, cf_hz, bw_hz, band_hz=None, note=None, **kw):
    """Read a Touchstone file and extract its coupling matrix.

    `band_hz` anchors the frequency-unit rescue in the reader (see
    `read_touchstone_full`): when HFSS emits a file with no usable option line,
    the filter's band is the only thing that disambiguates the unit, and the
    caller - the closed loop - always knows it.  `note`, if a dict, is filled
    with what the reader did (see `read_touchstone_full`).
    """
    from .s2p import read_touchstone_full
    freq, s11, s21, s12, s22 = read_touchstone_full(path, band_hz=band_hz,
                                                    note=note)
    out = mvf_extract(freq, s11, s21, s12, s22, N, Nz, cf_hz, bw_hz, **kw)
    out["path"] = str(path)
    if note is not None:
        out["freq_note"] = note
    return out
