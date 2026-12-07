"""VFSp - coupling-matrix extraction that LOCATES THE S-PARAMETER ZEROES BY
VECTOR FITTING, i.e. the *high-order S21 fitting strategy*.

This is a Python port of the MATLAB reference implementation shipped with

    Xie Hanyu, Wu Bian, Yang Yimin, Zhao Yutong, Cheng Yingxin, Chen Jianzhong,
    Su Tao, "Application of the high-order S21 fitting strategy in
    coupling-matrix-extraction methods", Journal of Xidian University, 2024.
    (《高阶S21拟合策略在耦合矩阵提取方法中的运用》)

    upstream code: Yellowbooker/Coupling-Matrix-Extraction-Method-With-High-
    Order-Transmission-Coefficient-Fitting-Strategy  ->  VFSp.m / VFSp_R1.m

Why it exists next to the plain MVF (`mvf.py`)
----------------------------------------------
Our MVF fits Y11/Y12/Y22 with a COMMON pole set and gives the S21 numerator a
degree of exactly ``Nz``.  When the data does not really contain ``Nz`` finite
zeroes, the least-squares fit has no way to say so and compensates by growing a
*parasitic* coupling path - that is the "拟合多一个腔" the user kept seeing.

The paper's fix is to make the S21 numerator a FULL degree-N polynomial and
leave the zero count for later:

  1. joint VF fit of S11 / S12 / S22 with a common pole set.  The S12 numerator
     carries N+1 coefficients (``A3 = [s^0 ... s^N] .* A_den``), i.e. it is
     allowed to place up to N zeroes wherever the data wants them - this is what
     makes the fit accurate *near* the transmission zeroes, where |S21| is tiny
     and a lower-order numerator simply cannot follow it.
  2. keep the ``Nz`` zeroes that look like real-frequency transmission zeroes
     (|Re z| <= TZrange) and throw the rest away, so the extracted matrix has
     the same zero count as the physical filter - no parasitic resonator.
  3. rebuild the denominator from the Feldtkeller identity
     ``E(s)·T(s) = F(s)·F22(s) - P(s)^2`` (with ``S = [F, P; P, F22]/E`` this is
     exact for an arbitrary lossy reciprocal 2-port), then take the Y-parameters
     ``y11 = (E-F+F22-T)/(E+F+F22+T)``, ``y12 = -2P/(E+F+F22+T)``,
     ``y22 = (E+F-F22-T)/(E+F+F22+T)`` and read the transversal matrix off the
     partial-fraction residues of y11 / y12 / y22.

Deliberate, documented deviations from VFSp_R1.m
------------------------------------------------
* the fit window is data-aware.  ``VFSp.m`` hard-codes ``w1 = -3.5, w2 = 3.5``
  (an index search into the sweep); we keep that as the default ``w_lim`` but
  clip it to the data and *also* offer the whole sweep, because our HFSS export
  is a user-configured span whose width we do not control.
* ``TZrange`` selection.  ``VFSp.m`` marks non-real-frequency zeroes with the
  scalar 10 and takes the ``Nz`` smallest *by magnitude*; when fewer than ``Nz``
  zeroes qualify that injects a bogus zero at 10.  We keep the same first rule
  and top up with the least-complex zeroes instead, which is strictly better
  and identical whenever the data is well behaved.
* numerical guards: ``np.sqrt`` of a vanishing residue, a vanishing ``C11(end)``
  (the S11 numerator may have no constant term), and a repeated pole in
  ``residue`` are all floored rather than allowed to produce Inf/NaN.
* multi-start over (window x pole seed) x (de-embedding on/off), the same
  data-driven "keep whichever actually reproduces the s2p" rule `mvf.py` uses.
  VFSp itself is a single-shot non-convex iteration; on an *untuned* HFSS model
  the basin matters, and this is what makes the closed loop usable.

The returned dict has exactly the shape of `mvf.mvf_extract`, so the GUI and the
ASM closed loop are agnostic to which engine ran.
"""
from __future__ import annotations

import inspect

import numpy as np

from .pe_core import (auto_window, cm_response_cplx, deembed_2p, lowpass_freq,
                      qu_from_matrix, reembed, ripple_edges, _band_indices,
                      _best_phase, _cauchy, _init_poles, _lsq, _relocate,
                      _sign_canonical)

__all__ = ["residue", "select_transmission_zeros", "vf_fit_sparams",
           "vfsp_matrix", "vfsp_extract", "vfsp_from_s2p"]

# Same physical bounds the MVF path uses (spacemap.py): a normalized coupling
# matrix lives well inside |M| <= 1, so anything above MAX_ABS_M is a broken
# extraction, and a self-coupling beyond MAX_SELF_M means the extracted resonator
# is detuned by more than ~1 bandwidth (u^2 + a u - 1 = 0 with a = M_ii * FBW).
MAX_ABS_M = 50.0
MAX_SELF_M = 2.0

TZ_RANGE = 0.25          # |Re z| below this counts as a real-frequency zero
W_LIM = 3.5              # paper's fit window: |Omega| <= 3.5
FIT_WEIGHT = 0.5         # VFSp_R1: W12 = diag(1./|S12|^0.5)

# Physical parameter caps for the dispersive (_monoblock_refine) fit - the
# paper's M(Omega) = M0 + Md*Omega is a LOWPASS NEAR-BAND model, and its
# production optimizers keep the parameters on the physical manifold.  Our
# entry-level LM must enforce the same by projection: real filters live far
# inside these caps, and a fit that wants to leave them (a resonance outside
# the window, model mismatch on a full HFSS sweep where Omega runs to
# hundreds) must fail VISIBLY - bad rms + bounds warning - never silently
# return 1e4-class garbage that still "improves" the residual by epsilon.
MD_FIT_OMEGA = 6.0       # refine only within |Omega| <= this (model domain)
M_LIM = 5.0              # |coupling| cap
DET_LIM = 5.0            # |detune| cap (a cavity >5 bandwidths off is dead)
LOSS_LIM = 5.0           # |Im M_ii| cap (Q_u floor ~ 1/(5*FBW))
MD_LIM = 1.0             # dispersive slope cap (typical values ~0.1)


# ------------------------------------------------------------------ residues
def _deconv(b, a):
    """Polynomial division, same convention as MATLAB's `deconv`."""
    b = np.asarray(b, complex).ravel()
    a = np.asarray(a, complex).ravel()
    if b.size < a.size:
        return np.zeros(0, complex), b
    q = np.zeros(b.size - a.size + 1, complex)
    r = b.copy()
    for i in range(q.size):
        q[i] = r[i] / a[0]
        r[i:i + a.size] -= q[i] * a
    return q, r[q.size:]


def residue(b, a):
    """MATLAB-compatible ``[r, p, k] = residue(b, a)``.

    Partial-fraction expansion of ``b(s)/a(s)``:

        b(s)/a(s) = k(s) + sum_i r_i / (s - p_i)

    ``b``/``a`` are coefficient vectors in DESCENDING powers (``np.poly``
    order).  Repeated poles are handled by the plain distinct-pole formula: the
    Y numerators here are generically simple-rooted, and the MATLAB reference
    does not special-case them either.
    """
    b = np.asarray(b, complex).ravel()
    a = np.asarray(a, complex).ravel()
    nz = np.flatnonzero(np.abs(a) > 0)
    if nz.size == 0:
        raise ValueError("residue: 分母多项式全为零")
    a = a[nz[0]:]
    b = b / a[0]
    a = a / a[0]
    k = np.zeros(0, complex)
    if b.size >= a.size:
        k, b = _deconv(b, a)
    if a.size <= 1:
        return np.zeros(0, complex), np.zeros(0, complex), k
    p = np.roots(a)
    if b.size == 0:
        b = np.zeros(1, complex)
    r = np.empty(p.size, complex)
    for i in range(p.size):
        others = np.delete(p, i)
        den = np.prod(p[i] - others) if others.size else 1.0 + 0j
        r[i] = np.polyval(b, p[i]) / den if abs(den) > 1e-300 else 0.0 + 0j
    return r, p, k


# ---------------------------------------------------- zero selection (§ of paper)
def select_transmission_zeros(tz_all, nz, tz_range=TZ_RANGE):
    """Keep the ``nz`` zeroes that behave like real-frequency TZs.

    The fitted S21 numerator has degree N, so it places N zeroes; a physical
    filter only has ``Nz`` of them.  The paper's rule is "|Re z| <= TZrange";
    among several candidates the smallest magnitude wins (VFSp.m sorts and takes
    the first ``Nz``).  When fewer than ``Nz`` qualify we top up with the
    least-complex remaining zeroes rather than injecting a fictitious root.
    """
    z = np.asarray(tz_all, complex).ravel()
    nz = int(nz)
    if nz <= 0 or z.size == 0:
        return np.array([], complex)
    if nz >= z.size:
        return z.copy()
    valid = np.abs(np.real(z)) <= float(tz_range)
    iv = np.flatnonzero(valid)
    if iv.size >= nz:
        cand = z[iv]
        return cand[np.argsort(np.abs(cand), kind="stable")][:nz]
    rest = z[~valid]
    order = np.argsort(np.abs(np.real(rest)), kind="stable")
    return np.concatenate([z[iv], rest[order][:nz - iv.size]])


# --------------------------------------------------- joint VF of S11/S12/S22
def vf_fit_sparams(s, s11, s12, s22, N, ak0, iters=18, fit_weight=FIT_WEIGHT,
                   ak_lim_db=-60.0, cp_lim_db=-60.0):
    """Sanathanan-Koerner / VF iteration on the three S-parameters at once.

    Model (VFSp.m lines 156-175):

        S11 = [sum_k c11_k/(s-a_k)] + c11_{N+1}
        S12 = [sum_{k=0..N} c12_k s^k] / prod_k (s-a_k)   <- N-th order numerator
        S22 = [sum_k c22_k/(s-a_k)] + c22_{N+1}

    with a SHARED pole set ``a`` relocated each round by
    ``a <- eig(diag(a) - 1 * cp^T)``.  The three blocks are stacked into one
    least-squares problem (rows weighted by ``W12 = 1/|S12|^fit_weight`` for the
    S12 block, the whole point of VFSp_R1: it lets the tiny in-band S11 values
    count).  Returns ``(ak, c11, c12, c22, log)``.
    """
    s = np.asarray(s, complex).ravel()
    s11 = np.asarray(s11, complex).ravel()
    s12 = np.asarray(s12, complex).ravel()
    s22 = np.asarray(s22, complex).ravel()
    ns = s.size
    ak = np.array(ak0, complex).ravel()
    n = ak.size
    n1 = n + 1
    tmp = ak.copy()
    log = []
    c11 = np.zeros(n1, complex)
    c12 = np.zeros(n1, complex)
    c22 = np.zeros(n1, complex)
    left = np.zeros((3 * ns, 3 * n1 + n), complex)
    right = np.zeros(3 * ns, complex)
    for _ in range(max(1, int(iters))):
        a2 = _cauchy(s, ak)                          # (ns, N)  1/(s - a_k)
        a_den = np.prod(a2, axis=1).astype(complex)  # prod_k (s - a_k)
        a3 = np.empty((ns, n1), complex)
        p = np.ones(ns, complex)
        for k in range(n1):                          # s^0 .. s^N
            a3[:, k] = p * a_den
            p = p * s
        a1 = np.hstack([a2, np.ones((ns, 1), complex)])
        wz = 1.0 / np.sqrt(np.maximum(np.abs(s12), 1e-300))
        sz = wz * s12
        left.fill(0.0)
        right.fill(0.0)
        left[0:ns, 0:n1] = a1
        left[0:ns, 3 * n1:] = -s11[:, None] * a2
        right[0:ns] = s11
        left[ns:2 * ns, n1:2 * n1] = wz[:, None] * a3
        left[ns:2 * ns, 3 * n1:] = -sz[:, None] * a2
        right[ns:2 * ns] = sz
        left[2 * ns:3 * ns, 2 * n1:3 * n1] = a1
        left[2 * ns:3 * ns, 3 * n1:] = -s22[:, None] * a2
        right[2 * ns:3 * ns] = s22
        sol = _lsq(left, right)
        c11 = sol[0:n1]
        c12 = sol[n1:2 * n1]
        c22 = sol[2 * n1:3 * n1]
        cp = sol[3 * n1:]
        if cp.size != n:
            cp = np.zeros(n, complex)
        ak_new = _relocate(ak, cp)
        err_ak = float(np.sum(np.abs(ak_new - tmp)))
        ak_db = 20.0 * np.log10(max(err_ak, 1e-300))
        cp_db = float(np.max(20.0 * np.log10(np.maximum(np.abs(cp), 1e-300))))
        log.append({"err_ak_db": ak_db, "cp_db": cp_db})
        ak = ak_new
        if err_ak > 0 and ak_db < ak_lim_db and cp_db < cp_lim_db:
            break
        tmp = ak_new
    return ak, c11, c12, c22, log


def _reflection_zeros(ak, c, floor=1e-300):
    """Zeroes of ``sum_k c_k/(s-a_k) + c_N`` (the S11 / S22 numerator).

    ``eig(diag(a) - 1 * (c_1..c_N / c_{N+1})^T)`` - VFSp.m lines 263-265.  The
    division by the constant term is the one numerically delicate spot: for an
    even-order prototype the numerator legitimately has no constant term, so it
    is floored instead of allowed to blow up.
    """
    ak = np.asarray(ak, complex).ravel()
    c = np.asarray(c, complex).ravel()
    n = ak.size
    if n == 0:
        return np.array([], complex)
    d = c[n] if c.size > n else c[-1]
    if abs(d) < floor:
        d = floor * (1.0 if d == 0 else d / abs(d))
    return np.linalg.eigvals(np.diag(ak) - np.ones((n, 1)) * (c[:n] / d)[None, :])


# -------------------------------------------------------------- core VFSp step
def vfsp_matrix(s, s11, s12, s22, N, Nz, ak0, iters=18, tz_range=TZ_RANGE,
                fit_weight=FIT_WEIGHT, ak_lim_db=-60.0, cp_lim_db=-60.0):
    """One VFSp extraction on an already-windowed, already-de-embedded response.

    Steps 1-5 of the paper's algorithm.  Returns a dict with the fitted poles,
    the polynomials F / F22 / P / E / T, all N fitted zeroes and the ``Nz``
    selected ones, the transversal + folded matrices and the Y-residues.
    """
    N = int(N)
    Nz = int(Nz)
    s = np.asarray(s, complex).ravel()
    s11 = np.asarray(s11, complex).ravel()
    s12 = np.asarray(s12, complex).ravel()
    s22 = np.asarray(s22, complex).ravel()

    ak, c11, c12, c22, log = vf_fit_sparams(
        s, s11, s12, s22, N, ak0, iters=iters, fit_weight=fit_weight,
        ak_lim_db=ak_lim_db, cp_lim_db=cp_lim_db)

    # --- 2. zeroes of S11 / S22 -> F, F22 ; zeroes of S12 -> TZ candidates --
    f = np.poly(_reflection_zeros(ak, c11))
    f22 = np.poly(_reflection_zeros(ak, c22))
    tz_all = np.roots(c12[::-1]) if N > 0 else np.array([], complex)
    tz = select_transmission_zeros(tz_all, Nz, tz_range)
    # How the zero budget went.  The degree-N numerator produces N roots; Nz of
    # them are selected.  Reporting both lets the UI say outright whether the
    # data supported the requested count - a shortfall means it did not, and a
    # large `dropped` means the surplus candidates were discarded rather than
    # being forced into the matrix (which is what grew the parasitic cavity in
    # the old MVF core).
    n_all = int(np.size(tz_all))
    n_found = int(np.size(tz))

    # --- 3. ripple factor, so that |P/F| matches the measured |S12/S11| ------
    # VFSp_R1: raise both sides to `fit_weight` (0.5) - the sqrt weighting
    # increases the influence of the small in-band S11 data.
    P = np.poly(tz) if tz.size else np.array([1.0 + 0j])
    num = np.abs(np.polyval(P, s) / np.polyval(f, s)) ** fit_weight
    den = np.abs(s12 / s11) ** fit_weight
    denom = float(np.real(np.vdot(den, den)))
    Er = (np.vdot(den, num) / denom) ** (1.0 / fit_weight) if denom > 0 \
        else 1.0 + 0j
    if (N - Nz) % 2 == 0:
        Er = Er * 1j
    if abs(Er) < 1e-300:
        Er = 1e-300 + 0j
    P = P / Er
    P = np.concatenate([np.zeros(max(N - Nz, 0), complex), P])

    # --- 4. Feldtkeller:  E * T = F * F22 - P^2 -----------------------------
    # Exact for S = [F, P; P, F22]/E (see the module docstring), and it is what
    # turns the (N+2)x(N+2) matrix into an N-pole transversal network.
    TE = np.convolve(f, f22) - np.convolve(P, P)
    allpole = np.roots(TE)
    # For the working convention (s = +j*Omega) the Feldtkeller identity
    # E*T = F*F22 - P^2 splits 2N roots as E at Re < 0 and T MIRRORED at
    # Re > 0 (verified: clean data -> exact +/- mirror pairs, response
    # passive to 1.0).  A misfit can move a root across the axis so the
    # counts are no longer N/N - the [:N] split then mixes E and T roots,
    # the Y-parameters inherit a wrong pole and the matrix can GAIN
    # (plotted S21 > 0 dB).  Count both sides and flag a broken split so
    # the multistart selector deprioritizes the candidate.
    n_left = int(np.count_nonzero(allpole.real < 0.0))
    split_ok = bool(n_left == N)
    order = np.argsort(np.real(allpole), kind="stable")
    allpole = allpole[order]
    pole_l = allpole[:N]
    pole_r = allpole[N:2 * N]
    E = np.poly(pole_l)
    T = np.poly(pole_r)

    Yd = E + f + f22 + T
    Y11n = E - f + f22 - T
    Y12n = -2.0 * P
    Y22n = E + f - f22 - T

    r11, ypole, _ = residue(Y11n, Yd)
    r12, _p, _ = residue(Y12n, Yd)
    r22, _p, _ = residue(Y22n, Yd)

    # --- 5. Y -> transversal coupling matrix --------------------------------
    n2 = N + 2
    nres = min(N, ypole.size, r11.size, r12.size, r22.size)
    m_t = np.zeros((n2, n2), complex)
    for k in range(nres):
        m_t[k + 1, k + 1] = 1j * ypole[k]
        if abs(r11[k]) >= abs(r22[k]):
            a = np.sqrt(r11[k]) if abs(r11[k]) > 1e-300 else 1e-300
            m_t[0, k + 1] = a
            m_t[n2 - 1, k + 1] = r12[k] / a
        else:
            b = np.sqrt(r22[k]) if abs(r22[k]) > 1e-300 else 1e-300
            m_t[n2 - 1, k + 1] = b
            m_t[0, k + 1] = r12[k] / b
        m_t[k + 1, 0] = m_t[0, k + 1]
        m_t[k + 1, n2 - 1] = m_t[n2 - 1, k + 1]

    from ..generalized import to_folded
    m_f = _sign_canonical(to_folded(m_t))

    return {"order": N, "Nz": Nz, "n2": n2,
            "poles": ak, "Ypole": ypole,
            "split_ok": split_ok, "n_poles_left": n_left,
            "coeffs": {"c11": c11, "c12": c12, "c22": c22},
            "poly": {"F": f, "F22": f22, "P": P, "E": E, "T": T},
            "zeros_all": tz_all, "zeros": tz,
            "n_all": n_all, "n_found": n_found,
            "n_dropped": max(0, n_all - n_found),
            "nz_requested": int(Nz),
            "residues": {"y11": r11, "y12": r12, "y22": r22},
            "transversal": m_t, "matrix": m_f,
            "matrix_real": np.real(m_f),
            "port_caps": (0.0, 0.0),
            "iters": len(log), "log": log}


# ------------------------------------------------------------- public wrapper
def _plausible(m):
    """Cheap sanity gate on an extracted matrix (mirrors spacemap's rules)."""
    m = np.asarray(m, complex)
    if m.size == 0 or not np.all(np.isfinite(m)):
        return False
    if float(np.max(np.abs(m))) > MAX_ABS_M:
        return False
    n2 = m.shape[0]
    d = np.abs(np.diag(m)[1:n2 - 1])
    return bool(d.size == 0 or float(np.max(d)) <= MAX_SELF_M)


def _inband_rms(freq_hz, f0, fbw, m11, m21, g11, g21):
    """Response rms inside the passband (|Omega| <= 1), linear units.

    The window rms below is dominated by the skirt, where |S11| ~ 1 and the
    export sits on its noise floor; it is a fine "is the model broken" flag but
    it is not comparable between engines.  This one is: it is where the filter
    actually lives.
    """
    w = lowpass_freq(np.asarray(freq_hz, float), f0, fbw * f0)
    mk = np.abs(w) <= 1.0
    if not np.any(mk):
        return None
    d11 = np.asarray(g11)[mk] - np.asarray(m11)[mk]
    d21 = np.asarray(g21)[mk] - np.asarray(m21)[mk]
    return float(np.sqrt(np.mean(np.abs(d11) ** 2)
                         + np.mean(np.abs(d21) ** 2)))


def _monoblock_refine(m_in, omega, s11_m, s21_m, port_caps=(0.0, 0.0),
                      iters=120, seed=None, alpha0=None, md_edges=None):
    """Zhang / Seyfert / Wu (TMTT 2023, dispersive box monoblock) extraction
    model, entry-level LM flavour, on the FOLDED matrix.

    Model (the paper's dispersive coupling, plus the loss a real monoblock
    measurement always carries):

        M(Omega) = M0 + Omega*Md ,   Md antisymmetric-in-value but stored
        symmetric like M, on a FEW designated entries only (the metalized
        blind-hole NEGATIVE couplings of an MDR filter - positive
        through-hole couplings measure essentially dispersion-free).

    In state space A = G + j*Omega*C + j*M0 with C = I + Md (see
    pe_core.cm_response_cplx).  Free variables: the seed's coupling pattern
    (real, for M0), the designated Md entries (real), and the resonator
    diagonals (complex: detune + loss, Im < 0 in this convention,
    cf. qu_from_matrix).

    Seeding: the raw VFSp chain degrades on genuinely lossy data (its
    Feldtkeller identity is lossless-only, measured in-band rms 0.55..0.85),
    so the user's step-(1) synthesis matrix is the basin of choice; without
    a seed the raw fit is projected onto the real-coupling manifold instead.

    ``md_edges``: which entries carry Omega*Md -
      * None / "auto_neg" (default) - the NEGATIVE bypass entries of the
        seed/raw matrix (the blind-hole couplings of an MDR monoblock);
      * "auto_bypass" / "all" - EVERY internal bypass entry (j > i+1) - the
        safe choice when the dispersive (e.g. CAPACITIVE) coupling is
        POSITIVE-signed, which happens exactly when the transmission zeros
        sit on one side of the passband (a same-side CQ pair makes both
        bypass couplings positive, so auto_neg would place NO Md at all and
        the frequency dependence goes unmodelled);
      * an explicit list of (i, j) resonator pairs - the user knows which
        physical coupling is capacitive.  Entries missing from the seed's
        coupling pattern are appended with M0 = 0 so the LM can grow them.

    The fit is a PROJECTED LM: every parameter is clipped to a physical cap
    (M_LIM / DET_LIM / LOSS_LIM / MD_LIM above), so a cavity whose resonance
    sits outside the window, or model mismatch far outside the band, surfaces
    as `bounds_hit` in the returned info + a bad rms - never as 1e4-class
    matrix garbage.  Fit only the near-band domain (caller passes |Omega| <=
    MD_FIT_OMEGA): M = M0 + Md*Omega is a lowpass near-band model.
    Returns (M0 matrix, info dict with the fitted Md); the caller keeps the
    better fit.
    """
    m_in = np.asarray(m_in, complex)
    n2 = m_in.shape[0]
    if seed is not None:
        seed = np.asarray(seed, complex)
        if seed.shape != m_in.shape:
            seed = None
    diag = list(range(1, n2 - 1))
    if seed is not None:
        free = [(i, j) for i in range(n2) for j in range(i + 1, n2)
                if abs(seed[i, j]) > 1e-9]
        v0 = [float(np.real(seed[i, j])) for i, j in free]
        d0 = [0.0] * len(diag)
        a0 = [alpha0 if alpha0 else 1e-3] * len(diag)
        md_src = seed
    else:
        free = [(i, j) for i in range(n2) for j in range(i + 1, n2)
                if abs(m_in[i, j]) > 1e-5]
        v0 = [float(np.real(m_in[i, j])) for i, j in free]
        d0 = [float(np.real(m_in[k, k])) for k in diag]
        a0 = [abs(float(np.imag(m_in[k, k]))) for k in diag]
        md_src = m_in

    explicit = (md_edges is not None
                and not (isinstance(md_edges, str)
                         and md_edges.strip().lower() in ("", "auto",
                                                          "auto_neg")))
    # dispersive entries: physics default = the NEGATIVE couplings (blind
    # holes); internal nodes only - ports do not carry dispersive coupling.
    if explicit and not (isinstance(md_edges, str)
                         and md_edges.strip().lower() in ("auto_bypass",
                                                          "all", "bypass")):
        md_list = []
        for e in md_edges:
            try:
                i, j = int(e[0]), int(e[1])
            except (TypeError, ValueError, IndexError):
                continue
            if 0 < i < j < n2 - 1:
                md_list.append((i, j))
        # designated edges are part of the model even when the seed has no
        # coupling there - append them (M0 starts at 0, the LM grows it)
        for e in md_list:
            if e not in free:
                free.append(e)
                v0.append(0.0)
    elif explicit:
        md_list = [(i, j) for (i, j) in free
                   if 0 < i and j < n2 - 1 and j > i + 1]
    else:
        md_list = [(i, j) for (i, j) in free
                   if 0 < i and j < n2 - 1 and md_src[i, j] < -1e-9]
    md_idx = [free.index(e) for e in md_list if e in free]

    def build(p):
        m0 = np.zeros((n2, n2), complex)
        nf = len(free)
        # PHYSICAL BOUNDS (projected LM: the forward map clips, so the
        # finite-difference Jacobian goes to ~0 at a bound and the LM cannot
        # push the parameter beyond it).  Without these an ill-conditioned
        # direction - typically a cavity whose resonance sits outside the
        # fit window, or model mismatch far outside the band on a full
        # HFSS sweep - lets the parameters wander to 1e4 garbage that still
        # "improves" the residual by epsilon.  Real filters live far inside
        # these caps; a fit that NEEDS to leave them is a fit that should
        # fail visibly (bad rms + warning), not silently.
        for (i, j), v in zip(free, p[:nf]):
            m0[i, j] = m0[j, i] = float(np.clip(v, -M_LIM, M_LIM))
        # loss sign: in this convention a passive resonator has Im(M_ii) < 0
        # (qu_from_matrix: Q_u = -1/(Im(M_ii)*FBW)), so the free magnitude
        # enters NEGATED - a positive loss, never a gain.
        for k, re_v, im_v in zip(diag, p[nf:nf + len(diag)],
                                 p[nf + len(diag):]):
            m0[k, k] = (float(np.clip(re_v, -DET_LIM, DET_LIM))
                        - 1j * float(np.clip(abs(im_v), 0.0, LOSS_LIM)))
        md = np.zeros((n2, n2), complex)
        nm = len(md_idx)
        # p layout = [couplings, diag_re, diag_im, Md] - the Md section
        # starts after BOTH diagonal blocks (an off-by-one-nd here silently
        # mapped the first Md params onto the loss imaginary parts and left
        # the real Md slots unused, stalling the fit at Md 0.08 vs 0.12)
        for pos, v in zip(md_idx, p[nf + 2 * len(diag):nf + 2 * len(diag) + nm]):
            i, j = free[pos]
            v = float(np.clip(v, -MD_LIM, MD_LIM))
            md[i, j] = md[j, i] = v
        return m0, md

    # which parameters ended up pinned at a bound - the honest signal that
    # the model could NOT fit the data inside the physical domain (wrong
    # mapping, a resonance outside the window, topology mismatch), instead
    # of silently returning 1e4 garbage.
    def bounds_hit(p):
        nf = len(free)
        hits = []
        for (i, j), v in zip(free, p[:nf]):
            if abs(v) >= M_LIM:
                hits.append(f"M{i}-{j}")
        for k, re_v in zip(diag, p[nf:nf + len(diag)]):
            if abs(re_v) >= DET_LIM:
                hits.append(f"detune{k}")
        for k, im_v in zip(diag, p[nf + len(diag):]):
            if abs(im_v) >= LOSS_LIM:
                hits.append(f"loss{k}")
        for pos, v in zip(md_idx, p[nf + 2 * len(diag):]):
            if abs(v) >= MD_LIM:
                hits.append(f"Md{free[pos][0]}-{free[pos][1]}")
        return hits

    s11_m = np.asarray(s11_m, complex)
    s21_m = np.asarray(s21_m, complex)

    def resid(p):
        m0, md = build(p)
        s11, s21 = cm_response_cplx(m0, omega, c_ports=port_caps, md=md)
        return np.concatenate([s11 - s11_m, s21 - s21_m]).view(float)

    p0 = np.array(v0 + d0 + a0 + [0.0] * len(md_list), float)

    def rms_of(p):
        r = resid(p)
        return float(np.sqrt(np.mean(r * r)))

    rms0 = rms_of(p0)
    from ..generalized import _lm
    # BLOCK-COORDINATE fit (measured on clean dispersive data: the one-shot
    # full LM stalls at Md 0.066 vs true 0.12 - Md, couplings and diagonals
    # are entangled enough to trap it; and an UN-guarded full release from
    # the exact solution walks away again on numerical-Jacobian noise).
    #
    # Stage 1: FREEZE the couplings at the seed's values (the step-(1)
    # synthesis already puts them in the right basin) and fit only the
    # diagonals + Md - a well-conditioned problem that converges to the
    # exact model on clean data.  Stage 2: release everything, starting
    # from stage 1, and keep the release ONLY on a real improvement.
    nc = len(free)
    pc0 = p0[:nc]

    def resid_frozen(pdm):
        p = np.concatenate([pc0, pdm])
        return resid(p)

    pdm, cost1, used1 = _lm(resid_frozen, p0[nc:], iters=iters, ftol=1e-13)
    # stage 2: full release, guarded
    p1 = np.concatenate([pc0, pdm])
    p, cost2, used2 = _lm(resid, p1, iters=iters, ftol=1e-12)
    stages = 2
    used = used1 + used2
    if cost2 < cost1 * (1.0 - 1e-6):
        cost = cost2
    else:
        p, cost = p1, cost1
    rms1 = float(np.sqrt(max(cost, 0.0) / resid(p).size))
    m0_f, md_f = build(p)
    info = {"rms_before": rms0, "rms_after": min(rms1, rms0),
            "n_free": int(p0.size), "iters": int(used), "stages": stages,
            "improved": bool(rms1 < rms0),
            "md": {f"{i}-{j}": float(np.real(md_f[i, j])) for i, j in md_list},
            "bounds_hit": bounds_hit(p),
            "model": "dispersive (Zhang/Seyfert/Wu TMTT 2023)"}
    # the caller MUST evaluate every curve as cm_response(M0, md=Md) - M0
    # alone does NOT reproduce the data (that was the silent killer: refine
    # rms 6e-4 while the Md-less curve rmse was 0.16)
    return (m0_f if info["improved"] else m_in), md_f, info


def _vfsp_core(freq_hz, s11, s21, s12, s22, N, Nz, cf_hz, bw_hz, w1=None,
               w2=None, iters=18, deembed=False, extra_order=3, line=2.0,
               tz_range=TZ_RANGE, fit_weight=FIT_WEIGHT, pole_seed="nominal",
               de_seed="matlab", w_lim=W_LIM, span="paper",
               ak_lim_db=-60.0, cp_lim_db=-60.0, filter_type="standard",
               m_seed=None, md_edges=None):
    """One VFSp pass: window -> (de-embed) -> VFSp -> verify.  No multi-start."""
    freq_hz = np.asarray(freq_hz, float)
    s11 = np.asarray(s11, complex)
    s21 = np.asarray(s21, complex)
    s12 = np.asarray(s12 if s12 is not None else s21, complex)
    s22 = np.asarray(s22 if s22 is not None else s11, complex)
    N = int(N)
    Nz = int(Nz)
    cf_hz, bw_hz = float(cf_hz), float(bw_hz)
    fbw = bw_hz / cf_hz

    w = lowpass_freq(freq_hz, cf_hz, bw_hz)
    if w1 is None or w2 is None:
        if w_lim is None or str(span).lower() in ("sweep", "full", "hfss"):
            w1, w2 = float(np.min(w)), float(np.max(w))
        else:
            # the paper's window: |Omega| <= w_lim, clipped to what we have
            w1 = max(float(np.min(w)), -abs(float(w_lim)))
            w2 = min(float(np.max(w)), abs(float(w_lim)))
            if w2 - w1 < 1.0:                    # collapsed -> use the sweep
                w1, w2 = float(np.min(w)), float(np.max(w))

    # the de-embedding sees the whole sweep, exactly like De_Embedding_2p.m
    dinfo = None
    raw11, raw21, raw12, raw22 = s11.copy(), s21.copy(), s12.copy(), s22.copy()
    if deembed:
        lo, sp = (-3.0, 5.3) if de_seed == "matlab" else \
            (float(np.min(w)) * 0.9, float(np.max(w) - np.min(w)) * 0.9)
        s11, s12, s22, dinfo = deembed_2p(
            freq_hz, raw11, raw12, raw22, N, cf_hz, bw_hz,
            extra_order=extra_order, line=line, iters=iters, seed=(lo, sp))

    s_all = 1j * w
    i1, i2 = _band_indices(w, w1, w2)
    sl = slice(i1, i2)
    if sl.stop - sl.start < 4 * (N + 1):
        sl = slice(0, freq_hz.size)
    fg, wl, sw = freq_hz[sl], w[sl], s_all[sl]
    a11, a21, a12, a22 = raw11[sl], raw21[sl], raw12[sl], raw22[sl]
    f11, f12, f22 = s11[sl], s12[sl], s22[sl]

    # VFSp.m seeds the poles over the nominal ripple span [-1, 1.1]; the
    # data-driven variant spreads them over the band the data actually shows,
    # which is what keeps the iteration in the right basin on a drifted model.
    r_lo, r_hi = ripple_edges(freq_hz, s21, drop_db=3.0) or (None, None)
    if pole_seed == "band" and r_lo is not None:
        b_lo, b_hi = lowpass_freq(np.array([r_lo, r_hi]), cf_hz, bw_hz)
        ak0 = _init_poles(N, float(b_lo) * 1.05, float(b_hi - b_lo) * 1.05)
    else:
        ak0 = _init_poles(N, -1.0, 2.1)

    core = vfsp_matrix(sw, f11, f12, f22, N, Nz, ak0, iters=iters,
                       tz_range=tz_range, fit_weight=fit_weight,
                       ak_lim_db=ak_lim_db, cp_lim_db=cp_lim_db)
    m_f = core["matrix"]
    port_caps = core["port_caps"]

    # ---- filter type: monoblock = Hu & Wu uneven-Q physicalisation --------
    # "standard" keeps the historical behaviour (lossless matrix_real is the
    # reported matrix; the complex diagonal is used only for the curves).
    # "monoblock" projects the raw VF fit onto the physical lossy manifold
    # (real couplings, complex diagonal carrying each resonator's own loss)
    # and reports the per-resonator Q_u - the quantities monoblock dielectric
    # filters need because their resonators do NOT share one Q.
    ftype = str(filter_type or "standard").strip().lower()
    monoblock = ftype in ("monoblock", "mb", "uneven", "uneven-q",
                          "dispersive")
    refine_info = None
    md_fitted = None
    if monoblock:
        # Seed: the raw VFSp fit is only usable when it actually converged on
        # the lossy data (it usually does NOT - the Feldtkeller identity behind
        # it is lossless-only); the step-(1) synthesis matrix is the right
        # basin, with a uniform-Q loss start (Q = 2500).  Model: Zhang /
        # Seyfert / Wu TMTT 2023 dispersive coupling M(Omega) = M0 + Md*Omega,
        # Md on the NEGATIVE (blind-hole) couplings of the seed by default,
        # or wherever `md_edges` says (explicit pairs / "all" bypasses) - a
        # CAPACITIVE coupling is dispersive no matter its sign, and with
        # same-side zeros the bypass couplings are positive.
        mb_seed = None
        if m_seed is not None:
            mb_seed = np.asarray(m_seed, complex)
            if mb_seed.shape != m_f.shape or not np.all(np.isfinite(mb_seed)):
                mb_seed = None
        # the dispersive model is a LOWPASS NEAR-BAND model: on a full HFSS
        # sweep the lowpass Omega runs to hundreds (f -> 0 maps Omega ->
        # -infinity) and Md*Omega swamps everything, so the refine is fitted
        # only within |Omega| <= MD_FIT_OMEGA (the paper's own domain); the
        # curves below still evaluate the model over the whole window - that
        # is the honest extrapolation the plot should show.
        wl_md = np.asarray(wl, float)
        mk = np.abs(wl_md) <= MD_FIT_OMEGA
        if int(np.count_nonzero(mk)) >= 4 * (N + 1):
            wl_md, f11_md, f12_md = wl_md[mk], f11[mk], f12[mk]
        else:                        # window itself is narrow: use it all
            wl_md, f11_md, f12_md = wl, f11, f12
        try:
            m_f, md_fitted, refine_info = _monoblock_refine(
                m_f, wl_md, f11_md, f12_md, port_caps=port_caps,
                seed=mb_seed, md_edges=md_edges,
                alpha0=(1.0 / (2500.0 * fbw)) if mb_seed is not None else None)
            if isinstance(refine_info, dict):
                refine_info["fit_omega_max"] = float(np.max(np.abs(wl_md)))
        except Exception:                                   # noqa: BLE001
            refine_info = {"error": "dispersive refine failed; raw fit kept"}
            md_fitted = None
        core["matrix"] = m_f
        core["matrix_real"] = np.real(m_f)
        core["md_matrix"] = md_fitted
        if isinstance(refine_info, dict) and refine_info.get("improved"):
            # the E/T split flag belongs to the RAW VFSp chain (whose
            # Feldtkeller identity is lossless-only and breaks on exactly
            # this data); the refined model never goes through it.  Clear
            # the stale flag so the candidate is not downgraded - the
            # passivity check below, computed on the REFINED curves, is
            # the guard that still matters.
            core["split_ok"] = True

    s11f, s21f = cm_response_cplx(m_f, wl, c_ports=port_caps, md=md_fitted)
    if dinfo is not None:
        s11f, s21f = reembed(s11f, s21f, dinfo, sl)
    ph = _best_phase(s21f, a21)
    s21f_a = s21f * ph
    err11 = float(np.max(np.abs(s11f - a11))) if a11.size else 0.0
    err21 = float(np.max(np.abs(s21f_a - a21))) if a21.size else 0.0
    rms = float(np.sqrt(np.mean(np.abs(s11f - a11) ** 2)
                        + np.mean(np.abs(s21f_a - a21) ** 2)))
    rms_ib = _inband_rms(fg, cf_hz, fbw, a11, a21, s11f, s21f_a)

    # full-sweep model curves for the plot (the matrix extrapolates outside the
    # fit window; that is a model curve, not data)
    w_all = lowpass_freq(freq_hz, cf_hz, bw_hz)
    s11_full, s21_full = cm_response_cplx(m_f, w_all, c_ports=port_caps,
                                          md=md_fitted)
    if dinfo is not None:
        s11_full, s21_full = reembed(s11_full, s21_full, dinfo, None)
    ph_full = _best_phase(s21_full, np.asarray(raw21, complex))
    # Passivity of the displayed model curve: a passive 2-port has
    # |S21| <= 1 everywhere (and |S11| <= 1 up to noise).  A candidate
    # that violates this has gained (unstable pole that survived the
    # E/T split) - the multistart selector must not let it win on
    # in-band rms alone, and the UI must say so.
    s21_peak = float(np.max(np.abs(s21_full))) if np.size(s21_full) else 0.0
    passive = bool(s21_peak <= 1.0 + 1e-3)

    out = dict(core)
    out.update({
        "cf_hz": cf_hz, "bw_hz": bw_hz, "fbw": fbw,
        "engine": "vfsp",
        "omega": wl, "freq_hz": fg,
        "passive": passive, "s21_peak": s21_peak,
        "split_ok": bool(core.get("split_ok", True)),
        "fit": {"s11": s11f, "s21": s21f_a, "s21_raw": s21f, "s21_phase": ph},
        "measured": {"s11": a11, "s21": a21, "s12": a12, "s22": a22,
                     # de-embedded window S11 (== s11 when no de-embedding
                     # ran).
                     "s11_de": f11},
        "full": {"freq_hz": freq_hz, "omega": w_all,
                 "meas_s11": s11, "meas_s21": s21,
                 "fit_s11": s11_full, "fit_s21": s21_full * ph_full},
        "err_max": {"s11": err11, "s21": err21},
        "rms": rms,
        # Same definition as the MVF key (window rms, linear units), so the two
        # engines stay comparable - but the absolute value is ~3x higher for
        # VFSp because its residue is dominated by |S11| ~ 1 in the skirt.  The
        # associated warning threshold therefore travels WITH the result rather
        # than being hard-coded at the call site.
        "rms_inband": rms_ib,
        "rms_warn": 1.5e-2,
        "qu": qu_from_matrix(m_f, fbw),
        "filter_type": "monoblock" if monoblock else "standard",
        "uneven_q": monoblock,
        # per-resonator detuning Re(M_ii): the tuning state of each cavity
        "detune_list": [float(np.real(m_f[k, k]))
                        for k in range(1, m_f.shape[0] - 1)],
        "refine": refine_info,
        # Zhang/Seyfert/Wu TMTT 2023: the fitted dispersive coefficients
        # (M(Omega) = M0 + Md*Omega on the blind-hole couplings)
        "md": (refine_info or {}).get("md") if refine_info else None,
        "deembed": dinfo,
        "window": [float(wl[0]), float(wl[-1])],
        "span": span, "w_lim": w_lim,
        "n_window": int(fg.size), "n_total": int(freq_hz.size),
    })
    return out


# The keywords `_vfsp_core` actually accepts, derived from its signature so it
# cannot drift.  `vfsp_extract` filters a request dict down to these instead of
# forwarding leftovers (e.g. the removed MVF engine's `slope` / `refit` /
# `margin`), which would make every multistart candidate raise TypeError and
# surface as the opaque "所有初值组合都失败了".
_CORE_KEYS = frozenset(inspect.signature(_vfsp_core).parameters) - {
    "freq_hz", "s11", "s21", "s12", "s22", "N", "Nz", "cf_hz", "bw_hz",
    "w1", "w2", "deembed", "pole_seed", "w_lim", "span",
}


def vfsp_extract(freq_hz, s11, s21, s12, s22, N, Nz, cf_hz, bw_hz, **kw):
    """Public entry point: VFSp with data-driven multi-start.

    Accepts (and forwards) the same keyword arguments as `_vfsp_core`, plus

      deembed   "auto" (default) tries the de-embedding on and off and keeps
                whichever actually reproduces the raw s2p - the port loading is
                only removable when the two ports are loaded the same way
      multistart  try the (window x pole-seed) grid, keep the best rms
      mapping   "target" (default) keeps Omega pinned to the design's f0/FBW so
                the matrix shares the synthesizer's normalization;
                "measured" re-centres Omega on the passband that is actually
                there (converges on a heavily drifted model, different
                normalization)

    Returns the same dict shape as `mvf.mvf_extract`.
    """
    mapping = str(kw.pop("mapping", "target") or "target").lower()
    drop_db = float(kw.pop("drop_db", 3.0) or 3.0)
    if mapping == "measured":
        edges = ripple_edges(freq_hz, s21, drop_db=drop_db)
        if edges is not None:
            cf_hz = float(np.sqrt(edges[0] * edges[1]))
            bw_hz = float(edges[1] - edges[0])

    deembed = kw.pop("deembed", "auto")
    multistart = bool(kw.pop("multistart", True))
    span = kw.pop("span", "paper")
    w_lim = kw.pop("w_lim", W_LIM)

    # A user-drawn window arrives either as normalized Omega (w1/w2) or as a
    # plain frequency range in Hz.  The Hz form must be mapped AFTER the
    # possible "measured" re-levelling of (cf, BW) above so the Omega values
    # live in the same coordinate system the fit will run in.
    w1 = kw.pop("w1", None)
    w2 = kw.pop("w2", None)
    win_hz = kw.pop("window_hz", None)
    if win_hz is not None and (w1 is None or w2 is None):
        wpair = lowpass_freq(np.asarray([float(win_hz[0]), float(win_hz[1])],
                                        float), cf_hz, bw_hz)
        w1, w2 = float(wpair[0]), float(wpair[1])
    custom = w1 is not None and w2 is not None
    if custom:
        if w2 < w1:
            w1, w2 = w2, w1
        if w2 - w1 < 0.2:
            raise ValueError(
                f"自定义拟合窗口太窄（Omega 宽度 {w2 - w1:.3f} < 0.2），"
                "请加大上下限间距")
        span = "custom"

    auto_de = str(deembed).lower() == "auto"
    des = [False, True] if auto_de else [bool(deembed)]

    # Drop anything the core does not understand.  Callers (and saved request
    # dicts) may still carry keywords that belonged to the removed MVF engine -
    # `slope`, `refit`, `margin` - and forwarding those would make EVERY
    # multistart candidate raise TypeError, which surfaced as the opaque
    # "所有初值组合都失败了".  Filtering here keeps one request dict able to
    # drive the extraction no matter how much history it carries.
    kw = {k: v for k, v in kw.items() if k in _CORE_KEYS}

    if multistart:
        if custom:
            # the window is pinned by the user; still multi-start the pole
            # seed (and de-embedding via the outer loop) - VF is non-convex
            wl_list = [None]
        else:
            wl_list = [w_lim, None] if str(span).lower() not in ("sweep",
                                                                 "full",
                                                                 "hfss") \
                else [None]
        grid = [(wl, ps) for wl in wl_list for ps in ("nominal", "band")]
    else:
        grid = [(w_lim, kw.pop("pole_seed", "nominal"))]

    best, tried = None, []
    for de in des:
        for wl, ps in grid:
            try:
                wkw = ({"w1": w1, "w2": w2} if custom
                       else {"w_lim": wl, "span": span})
                got = _vfsp_core(
                    freq_hz, s11, s21, s12, s22, N, Nz, cf_hz, bw_hz,
                    deembed=de, pole_seed=ps,
                    **{**{k: v for k, v in kw.items() if k != "pole_seed"},
                       **wkw})
            except Exception as exc:                        # noqa: BLE001
                tried.append({"deembed": de, "w_lim": wl, "seed": ps,
                              "rms": None, "error": f"{type(exc).__name__}"})
                continue
            ok = bool(np.all(np.isfinite(got["matrix"])))
            # a candidate whose displayed curve exceeds 0 dB has gained, or
            # whose E/T root split did not come out N/N (misfit) - both are
            # as unusable as an implausible matrix, however good the
            # in-band rms looks (the damage lives out of band)
            plaus = (_plausible(got["matrix"])
                     and bool(got.get("passive", True))
                     and bool(got.get("split_ok", True)))
            tried.append({"deembed": de, "w_lim": wl, "seed": ps,
                          "rms": got["rms"], "rms_inband": got.get("rms_inband"),
                          "plausible": plaus})
            if not ok:
                continue
            # Break ties on the IN-BAND residual, not the window one: the
            # window rms is dominated by |S11| ~ 1 on the noise floor and
            # happily prefers a candidate that is wrong where the filter lives.
            score = got.get("rms_inband")
            if score is None:
                score = got["rms"]
            key = (0 if plaus else 1, float(score))
            # Tie-break toward the EARLIER grid candidate (narrower window /
            # nominal seed): on clean data the last candidates' scores sit
            # within 1e-12 of each other and a strict float comparison makes
            # the wider-window candidate win by coin flip (measured: a 1-ULP
            # change in the input data flipped span="band" to the full sweep).
            # A real improvement is orders of magnitude larger, so only a
            # relative+absolute margin counts as "better"; everything else
            # keeps the candidate the grid tried first.
            tie_tol = max(1e-9, 1e-3 * abs(key[1]))
            if best is None or key[0] < best[0][0] \
                    or (key[0] == best[0][0]
                        and key[1] < best[0][1] - tie_tol):
                best = (key, got, de)
    if best is None:
        raise RuntimeError("VFSp: 所有初值组合都失败了")
    out = best[1]
    out["multistart"] = tried
    out["mapping"] = mapping
    out["span"] = span
    out["deembed"] = bool(out.get("deembed"))     # the alpha(s) actually used
    out["deembed_used"] = bool(best[2])
    if auto_de:
        out["deembed_auto"] = [{"deembed": t["deembed"], "rms": t["rms"]}
                               for t in tried]
    return out


def vfsp_from_s2p(path, N, Nz, cf_hz, bw_hz, band_hz=None, note=None, **kw):
    """Read a Touchstone file and extract its coupling matrix with VFSp."""
    from .s2p import read_touchstone_full
    freq, s11, s21, s12, s22 = read_touchstone_full(path, band_hz=band_hz,
                                                    note=note)
    out = vfsp_extract(freq, s11, s21, s12, s22, N, Nz, cf_hz, bw_hz, **kw)
    out["path"] = str(path)
    if note is not None:
        out["freq_note"] = note
    return out
