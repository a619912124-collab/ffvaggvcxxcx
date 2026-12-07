"""Shared lowpass / parameter-extraction substrate for the coupling-matrix PE.

Both extraction engines sit on the same front half of the pipeline:

    read .s2p -> lowpass prototype frequency  s = j*(f/CF - CF/f)/FBW
               -> [optional] phase / magnitude de-embedding of the port loading
               -> transversal coupling matrix, then rotations -> FOLDED matrix

That shared part lives here so the engine itself can be swapped without
touching it.  The MVF engine that used to live here - a common-pole rational
fit of Y11/Y12/Y22 (Zhao Ping, *Circuit Model Extraction of Parallel-Connected
Dual-Passband Coupled-Resonator Filters*, ported from the MVF_Version2 MATLAB)
- has been REMOVED.  When the assumed transmission-zero count does not match
the data it buys the misfit with an extra coupling path and grows a parasitic
cavity: measured on the author's S1 sample, asking for one zero more than the
filter has put that zero at ~860 MHz on a 1920-1980 MHz band, a full GHz away.
The surviving engine is VFSp (vfsp.py), which fits a FULL degree-N numerator
and then SELECTS the real-frequency zeros, so a wrong count drops a zero
instead of inventing a cavity.

The extracted matrix is `(N+2)x(N+2)` in the SAME convention as the synthesizer
( A = G + j*Omega*C + j*M ), so the two can be laid out side by side.
"""
from __future__ import annotations

import numpy as np

__all__ = ["lowpass_freq", "sto_y", "cm_response_cplx", "qu_from_matrix",
           "ripple_edges", "auto_window", "deembed_2p", "reembed",
           "fit_pattern_response", "needs_topology_refit",
           "_init_poles", "_cauchy", "_lsq", "_best_phase", "_relocate",
           "_band_indices", "_sign_canonical", "_vf_single"]


def folded_positions(n2):
    """Entries the folded canonical form can populate (upper triangle).

    Main line (i,i+1) plus the two fold families i+j = n2-1 and i+j = n2 of
    the interior nodes - the SAME index set the synthesizer frees for its
    folded topology (generalized._fold_free_indices), so a folded synthesis
    with finite zeros never trips the custom-topology refit.  Everything
    else - a bypass coupling like M[1,3] or M[1,4] - is STRUCTURALLY ZERO in
    the folded form, no matter what response is folded.
    """
    main = {(i, i + 1) for i in range(n2 - 1)}
    fold = {(i, j) for i in range(1, n2 - 1) for j in range(i + 2, n2 - 1)
            if i + j in (n2 - 1, n2)}
    return main | fold


def needs_topology_refit(m_star, thr=1e-9):
    """True when the target topology carries entries the folded form cannot.

    The PE pipeline always returns the FOLDED matrix.  For a folded /
    all-pole target that is the right basis already; for a custom topology
    (CT / CQ / parallel bypass edges) the custom entries read as exact zeros
    every round - measured on a real run: target M[1,4] = -0.134, extracted
    3.2e-17, so the loop could never tune that knob.  Those targets need the
    extraction re-fitted onto the target's own sparsity pattern.
    """
    m = np.asarray(m_star, float)
    n2 = m.shape[0]
    ok_pos = folded_positions(n2)
    for i in range(n2):
        for j in range(i + 1, n2):
            if abs(m[i, j]) > thr and (i, j) not in ok_pos:
                return True
    return False


def fit_pattern_response(m_t, m_seed, omega=None, iters=120, ftol=1e-14,
                         rmse_cap=0.05):
    """Fit a matrix with `m_seed`'s sparsity pattern to `m_t`'s response.

    `m_t` is the extracted TRANSVERSAL matrix: it realizes the extracted
    response exactly (loss included, complex diagonal), but its basis has
    nothing to do with the target topology.  Re-fitting the target's pattern
    to that response recovers the couplings in the target's own basis, which
    is what the closed loop reads.

    Free variables: the pattern's off-diagonal entries (real couplings) and
    the resonator diagonals (COMPLEX - the loss the extraction measured, so
    an in-band S11 of a real (lossy) filter is fittable at all).  S21 enters
    magnitude-only: an even-order N+2 network may carry a constant phase on
    S21 (cf. synthesize_custom), and S11 complex pins the phase regardless.

    Seeding is everything: the response of a fixed topology has several
    near-equal realizations (discrete branches - detuning assignments, CT
    sign patterns), so the solver locks whatever basin the seed sits in.
    The closed loop passes the PREVIOUS round's fit as the seed, so once one
    round lands in the right basin every later round is exact.

    The fit runs STAGED: the bypass entries (j > i+1, absent from the folded
    form - the whole reason this refit exists) are frozen for a first solve
    and released for the second; at large detunings the bypasses and the
    detunings are entangled enough to trap a one-shot fit.

    Acceptance is judged on LM CONVERGENCE, not on the rmse level: the rmse
    floor moves with the data quality (1e-10 on synthetic lossless data,
    ~1e-4 on a real HFSS extraction whose parasitics the pattern cannot
    carry, ~8e-3 with 1 % measurement noise - all measured, and in every one
    of those the ENTRIES are right), while a wrong-basin fit stalls with the
    solver still grinding (iters exhausted, rmse 3e-3 on clean data and
    entries 0.4 wrong).  So `ok` = the LM stopped on its ftol (used < iters)
    AND the rmse is under a loose garbage cap.

    Returns (m_fit, rmse, ok).
    """
    m_t = np.asarray(m_t, complex)
    seed = np.asarray(m_seed, complex)
    n2 = seed.shape[0]
    if omega is None:
        # The sampling grid must cover WHERE THE EXTRACTED RESPONSE LIVES.
        # The transversal diagonal carries the poles as m_ii = j*ypole with
        # ypole = -j*Omega_p, i.e. the pole sits at Omega = -Re(m_ii) - on a
        # mistuned design the whole passband is far off-centre (measured:
        # poles at Omega -3.4..-0.5, passband [-2.5, -1.8] on the user's
        # run), and a fixed [-3.5, 3.5] grid then samples nothing but deep
        # stopband, the fit has no information, and the LM walks the
        # couplings to |M| > 100.  Pole range +-1 plus the design band
        # covers both regimes.
        poles = -np.real(np.diag(m_t))
        poles = poles[1:-1] if poles.size > 2 else poles
        lo = min(float(np.min(poles)) - 1.0, -1.5)
        hi = max(float(np.max(poles)) + 1.0, 1.5)
        omega = np.linspace(lo, hi, 289)
    omega = np.asarray(omega, float)

    s11_t, s21_t = cm_response_cplx(m_t, omega)
    a21_t, s11_t = np.abs(s21_t), np.asarray(s11_t, complex)

    free = [(i, j) for i in range(n2) for j in range(i + 1, n2)
            if abs(seed[i, j]) > 1e-12]
    diag = list(range(1, n2 - 1))

    def build(p):
        m = np.zeros((n2, n2), complex)
        nf = len(free)
        for (i, j), v in zip(free, p[:nf]):
            m[i, j] = m[j, i] = v
        for k, re_v, im_v in zip(diag, p[nf:nf + len(diag)],
                                 p[nf + len(diag):]):
            m[k, k] = re_v + 1j * im_v
        return m

    def unpack(m):
        return np.array([float(np.real(m[i, j])) for i, j in free]
                        + [float(np.real(m[k, k])) for k in diag]
                        + [float(np.imag(m[k, k])) for k in diag])

    def resid(p):
        s11, s21 = cm_response_cplx(build(p), omega)
        return np.concatenate([np.abs(s21) - a21_t,
                               np.real(s11) - np.real(s11_t),
                               np.imag(s11) - np.imag(s11_t)])

    p0 = unpack(seed)
    from ..generalized import _lm
    bypass_idx = [k for k, (i, j) in enumerate(free) if j > i + 1]
    if bypass_idx:
        keep = np.ones(len(p0), dtype=bool)
        keep[bypass_idx] = False

        def inflate(p_sub):
            out = np.array(p0, float)
            out[keep] = p_sub
            return out

        sub, _c, _u = _lm(lambda q: resid(inflate(q)), p0[keep],
                          iters=iters, ftol=ftol)
        p0 = inflate(sub)
    p, cost, used = _lm(resid, p0, iters=iters, ftol=ftol)
    rmse = float(np.sqrt(max(cost, 0.0) / (3 * omega.size)))
    m_fit = build(p)
    ok = (used < iters) and (rmse <= rmse_cap)
    return m_fit, rmse, ok


def lowpass_freq(freq_hz, cf_hz, bw_hz):
    """Bandpass frequency (Hz) -> normalized lowpass Omega."""
    f = np.asarray(freq_hz, dtype=float)
    fbw = float(bw_hz) / float(cf_hz)
    return (f / cf_hz - cf_hz / f) / fbw


def sto_y(s11, s12, s22, z0=1.0):
    """Normalized Y-parameters of a reciprocal 2-port (StoY.m, Z0 = 1).

    Z0 = 1 makes y dimensionless (admittance x port impedance), which is the
    normalization the coupling matrix expects - independent of the reference
    impedance written in the Touchstone file (assuming both ports equal).
    """
    s11 = np.asarray(s11, complex)
    s12 = np.asarray(s12, complex)
    s22 = np.asarray(s22, complex)
    s21 = s12
    den = (z0 + s11 * z0) * (z0 + s22 * z0) - s12 * s21 * z0 * z0
    y11 = ((1 - s11) * (z0 + s22 * z0) + s21 * s12 * z0) / den
    y12 = -2.0 * s12 * z0 / den
    y22 = ((1 - s22) * (z0 + s11 * z0) + s21 * s12 * z0) / den
    return y11, y12, y22


def cm_response_cplx(m, omega, c_ports=(0.0, 0.0), md=None):
    """S11/S21 of a (possibly complex) N+2 matrix - same algebra as
    analyseCM.m / generalized.cm_response, but keeping the matrix complex so
    a lossy extracted matrix reproduces the data exactly.

    ``md`` (Zhang/Seyfert/Wu, TMTT 2023 dispersive coupling): the coupling
    varies linearly with frequency, M(Omega) = M0 + Omega*Md, which in the
    state-space form A = G + j*Omega*C + j*M0 simply adds Md to the
    capacitance matrix: C = I + Md.  Entries of Md sit between internal
    resonators (the metalized blind-hole negative couplings of a monoblock
    MDR filter), so the ports keep their C entries."""
    m = np.asarray(m, dtype=complex)
    n2 = m.shape[0]
    g = np.zeros((n2, n2), dtype=complex)
    g[0, 0] = g[-1, -1] = 1.0
    c = np.eye(n2, dtype=complex)
    c[0, 0] = complex(c_ports[0])
    c[-1, -1] = complex(c_ports[1])
    if md is not None:
        c = c + np.asarray(md, dtype=complex)
    w = np.atleast_1d(np.asarray(omega, dtype=float))
    a = (g[None, :, :] + (1j * w)[:, None, None] * c[None, :, :]
         + 1j * m[None, :, :])
    ap = np.linalg.inv(a)
    return -1.0 + 2.0 * ap[:, 0, 0], 2.0 * ap[:, -1, 0]


def qu_from_matrix(m, fbw, internal=None):
    """Unloaded Q per resonator from the imaginary part of the diagonal.

    In this convention M_ii = j*a_i ; loss puts Re(a_i) = -alpha < 0 so
        Im(M_ii) = alpha   and   Qu = 1/(alpha*FBW) = -1/(Im(M_ii)*FBW)
    """
    m = np.asarray(m, dtype=complex)
    n2 = m.shape[0]
    idx = internal or list(range(1, n2 - 1))
    out = []
    for i in idx:
        im = float(np.imag(m[i, i]))
        out.append(float(-1.0 / (im * fbw)) if abs(im) > 1e-14 else None)
    return out


def _init_poles(n, lo, span):
    """VF starting poles: evenly spread on the j*Omega axis, slightly damped."""
    n = int(n)
    if n < 1:
        return np.array([], complex)
    if n == 1:
        v = np.array([lo + span / 2.0])
    else:
        v = lo + span / (n - 1) * np.arange(n, dtype=float)
    return -0.01 * np.abs(v) + 1j * v


def ripple_edges(freq_hz, s21, drop_db=3.0):
    """-`drop_db` edges of the measured passband -> (f_lo, f_hi) in Hz.

    Only used to pick the fitting WINDOW and the VF starting poles, i.e. as
    a numerical aid; no aspect of the synthesized design enters here.
    """
    f = np.asarray(freq_hz, float)
    db = 20.0 * np.log10(np.maximum(np.abs(np.asarray(s21, complex)), 1e-12))
    if f.size < 3:
        return None
    pk = int(np.argmax(db))
    thr = db[pk] - abs(drop_db)

    def cross(i0, step):
        i = i0
        while 0 <= i + step < db.size and db[i + step] >= thr:
            i += step
        j = i + step
        if not (0 <= j < db.size):
            return float(f[i])
        if abs(db[i] - db[j]) < 1e-12:
            return float(0.5 * (f[i] + f[j]))
        t = (db[i] - thr) / (db[i] - db[j])
        return float(f[i] + t * (f[j] - f[i]))

    lo, hi = cross(pk, -1), cross(pk, +1)
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
        return None
    return lo, hi


def auto_window(freq_hz, s21, cf_hz, bw_hz, margin=2.5, drop_db=3.0,
                min_points=120, order=1, span="sweep"):
    """(w1, w2, band_lo, band_hi) in the lowpass coordinate of (cf, BW).

    `span` decides what the fit window covers:

      "band"  (default) - the measured ripple edges widened by `margin` x
          the half band.  The skirts outside the passband sit on the solver's
          numerical noise floor (S21 ~ -170 dB in the real export), and letting
          those points into the least-squares fit drags the solution away from
          the passband - measured: fitting the full sweep pushed the in-band
          S21 error from 1.5 dB to 116 dB.  So the FIT is band-limited...
      "sweep" (DEFAULT) - the WHOLE range the HFSS sweep provides, i.e. exactly
          the frequency window the user configured in HFSS.  This is what the
          user asked for: fit over the span HFSS was told to solve, and leave
          narrowing it to them.
      "band"  - the measured ripple edges widened by `margin` x the half band.
          Useful when the sweep is much wider than the filter and the extra
          skirt only adds fitting noise.

    Note this only governs the fit.  The returned curves always cover the
    whole sweep (see the "full" key), so the plot shows the complete s2p
    however the fit was windowed.

    Either way the window is widened until it holds at least `min_points`
    samples: a narrow (or badly matched) passband otherwise collapses the
    window to a handful of points and no pole count can be fitted there.
    """
    w = np.asarray(lowpass_freq(freq_hz, cf_hz, bw_hz), float)
    w_lo_all, w_hi_all = float(np.min(w)), float(np.max(w))
    edges = ripple_edges(freq_hz, s21, drop_db=drop_db)
    b_lo, b_hi = (-1.0, 1.0)
    if edges is not None:
        b_lo, b_hi = (lowpass_freq(np.array(edges, dtype=float), cf_hz, bw_hz))
    if str(span).lower() in ("sweep", "full", "hfss"):
        # fit exactly what HFSS was asked to solve
        return w_lo_all, w_hi_all, float(b_lo), float(b_hi)
    if edges is None:
        return w_lo_all, w_hi_all, b_lo, b_hi
    half = max(b_hi - b_lo, 1e-6) / 2.0
    mid = 0.5 * (b_lo + b_hi)
    w1 = mid - margin * half
    w2 = mid + margin * half
    # widen symmetrically about the band centre until there is enough data
    n_need = max(int(min_points), 12 * int(order))
    for _ in range(40):
        inside = int(np.count_nonzero((w >= w1) & (w <= w2)))
        if inside >= n_need or (w1 <= w_lo_all and w2 >= w_hi_all):
            break
        grow = 1.0 + 0.35 * (margin if inside else 1.0)
        w1 = mid - (mid - w1) * grow - (0.15 * half if inside else 0.0)
        w2 = mid + (w2 - mid) * grow + (0.15 * half if inside else 0.0)
    w1 = max(w1, w_lo_all)
    w2 = min(w2, w_hi_all)
    if w2 - w1 < half:
        w1, w2 = w_lo_all, w_hi_all
    return float(w1), float(w2), float(b_lo), float(b_hi)


def _cauchy(s, poles):
    """1/(s - a_k) columns, immune to a pole landing on a sample point.

    A relocating pole can touch the fitting grid exactly; MATLAB happily
    produces Inf there, numpy then fails inside lstsq (SVD does not
    converge).  The tiny floor keeps the column finite (its contribution is
    dropped at the LS level anyway because the row is dominated).
    """
    d = s[:, None] - np.asarray(poles, complex)[None, :]
    bad = np.abs(d) < 1e-9
    if np.any(bad):
        d = np.where(bad, 1e-9 + 0j, d)
    out = 1.0 / d
    if not np.all(np.isfinite(out)):
        out = np.where(np.isfinite(out), out, 0.0)
    return out


def _lsq(a, b):
    """lstsq that degrades gracefully instead of raising."""
    try:
        sol, *_ = np.linalg.lstsq(a, b, rcond=None)
        if np.all(np.isfinite(sol)):
            return sol
    except np.linalg.LinAlgError:
        pass
    return np.linalg.pinv(np.nan_to_num(a, nan=0.0, posinf=0.0,
                                        neginf=0.0)) @ np.nan_to_num(
                                            b, nan=0.0, posinf=0.0, neginf=0.0)


def _best_phase(model, meas):
    """Unit-modulus factor making `model` closest to `meas` (vdot optimal).

    Returns 1.0 when the two already agree in phase.  This is the standard
    phase-blind comparison for S21: the coupling-matrix S21 is only defined
    up to a constant unit phase, so a complex residual against measured data
    would be dominated by that arbitrary sign / +-j instead of by the fit.
    """
    model = np.asarray(model, complex)
    meas = np.asarray(meas, complex)
    if model.size == 0:
        return 1.0 + 0j
    v = np.vdot(model, meas)          # sum(conj(model) * meas)
    if abs(v) < 1e-300:
        return 1.0 + 0j
    return v / abs(v)


def _relocate(poles, cp):
    """Pole relocation eig(diag(a) - ones * cp^T)  (VF / Sanathanan-Koerner)."""
    a = np.diag(np.asarray(poles, complex))
    return np.linalg.eigvals(a - np.ones((a.shape[0], 1)) * np.asarray(cp, complex)[None, :])


def _band_indices(w, w1, w2):
    """Index window of the samples that fall inside [w1, w2].

    `w` comes from a nonlinear map of the frequency grid, so it is not
    uniformly spaced - taking the nearest sample to each edge (the old
    `argmin` approach) could drop or add a chunk of data.  Selecting by the
    actual inequality is exact and monotone-safe.  Falls back to the nearest
    samples when the requested window lies completely outside the data.
    """
    w = np.asarray(w, float)
    lo, hi = (w1, w2) if w1 <= w2 else (w2, w1)
    idx = np.nonzero((w >= lo) & (w <= hi))[0]
    if idx.size >= 2:
        return int(idx[0]), int(idx[-1]) + 1
    i1 = int(np.argmin(np.abs(w - lo)))
    i2 = int(np.argmin(np.abs(w - hi)))
    if i2 < i1:
        i1, i2 = i2, i1
    return i1, i2 + 1


def _sign_canonical(m, tol=1e-12):
    """Flip node signs so every main-line coupling comes out positive.

    The extracted matrix is only defined up to such flips (a similarity
    transform), so this canonicalisation is what makes it comparable to the
    synthesized matrix entry by entry.  Complex-aware: the transpose is the
    plain transpose, exactly as in the MATLAB `IM*M*IM.'`.
    """
    m = np.array(m, dtype=complex)
    n2 = m.shape[0]
    for i in range(n2 - 1):
        if float(np.real(m[i, i + 1])) < 0:
            d = np.eye(n2)
            d[i + 1, i + 1] = -1.0
            m = d @ m @ d.T
    return m


# ------------------------------------------------- single-response VF fit
def _vf_single(s, y, poles0, iters=18, ak_lim_db=-60.0, cp_lim_db=-60.0,
               fit_slope=False):
    """VF of ONE response:  y ~ sum c_i/(s-a_i) + d (+ e*s).

    Used by the phase de-embedding step.  Returns (poles, res, const, slope,
    log) where `log` carries the convergence trace.
    """
    s = np.asarray(s, complex)
    y = np.asarray(y, complex)
    n = len(poles0)
    ns = s.size
    ak = np.array(poles0, dtype=complex)
    tmp = ak.copy()
    log = []
    for _ in range(max(1, int(iters))):
        a2 = _cauchy(s, ak)                                   # (ns, n)
        cols = [a2, np.ones((ns, 1), complex)]
        if fit_slope:
            cols.append(s[:, None].astype(complex))
        a1 = np.hstack(cols)
        left = np.hstack([a1, -y[:, None] * a2])
        sol = _lsq(left, y)
        n_c = a1.shape[1]
        c = sol[:n_c]
        cp = sol[n_c:]
        if len(cp) != n:                       # rank-deficient fall-back
            cp = np.zeros(n, complex)
        # convergence metrics follow De_Embedding_2p.m: the pole step is
        # measured against the PREVIOUS pole set, not the current one
        ak_new = _relocate(ak, cp)
        err_ak = float(np.sum(np.abs(ak_new - tmp)))
        cp_db = float(np.max(20 * np.log10(np.maximum(np.abs(cp), 1e-300))))
        ak_db = 20 * np.log10(max(err_ak, 1e-300))
        log.append({"err_ak_db": ak_db, "cp_db": cp_db})
        if err_ak > 0 and ak_db < ak_lim_db and cp_db < cp_lim_db:
            ak = ak_new
            break
        tmp = ak_new
        ak = ak_new
    # final coefficients at the converged pole set
    a2 = _cauchy(s, ak)
    cols = [a2, np.ones((ns, 1), complex)]
    if fit_slope:
        cols.append(s[:, None].astype(complex))
    a1 = np.hstack(cols)
    sol, *_ = np.linalg.lstsq(a1, y, rcond=None)
    res = sol[:n]
    const = sol[n] if len(sol) > n else 0.0 + 0j
    slope = sol[n + 1] if fit_slope and len(sol) > n + 1 else 0.0 + 0j
    return ak, res, const, slope, log


# -------------------------------------------------- phase de-embedding
def _reflection_alpha(s, sxx, n_pole, line=2.0, iters=18,
                      ak_lim_db=-60.0, cp_lim_db=-60.0, seed=(-3.0, 5.3)):
    """VF-fit one reflection and split off the PORT loading as alpha(s).

    Shared by the 2-port `deembed_2p` and the 3-port `diplexer_pe`:
    the network's own poles sit inside radius `line`, so everything outside
    it belongs to the port (constant phase loading + the line).  alpha is the
    ROUND-TRIP factor of that port, e^{2j*phi_x}: a reflection is divided by
    it in full, a transmission by its square root.

    Returns (alpha, mag, phase, info) with mag clipped away from zero.
    """
    s = np.asarray(s, dtype=complex)
    n_pole = int(n_pole)
    ak0 = _init_poles(n_pole, float(seed[0]), float(seed[1]))
    ak, res, const, _slope, log = _vf_single(
        s, sxx, ak0, iters=iters, ak_lim_db=ak_lim_db, cp_lim_db=cp_lim_db)
    # zeros of the fitted reflection: eig(diag(ak) - 1*(res/d)^T)
    d = const if abs(const) > 1e-300 else 1e-300
    zeros = np.linalg.eigvals(np.diag(ak) - np.ones((n_pole, 1))
                              * (res / d)[None, :])
    zk = zeros[np.abs(zeros) >= line]
    pk = ak[np.abs(ak) >= line]
    if zk.size == 0 and pk.size == 0:
        alpha = np.ones(s.size, complex)
    else:
        num = np.poly(zk) if zk.size else np.array([1.0 + 0j])
        den = np.poly(pk) if pk.size else np.array([1.0 + 0j])
        alpha = d * np.polyval(num, s) / np.polyval(den, s)
    mag = np.maximum(np.abs(alpha), 1e-12)
    phase = np.unwrap(np.angle(alpha))
    info = {"poles": ak, "zeros": zeros, "iters": len(log),
            "n_large_pole": int(pk.size), "n_large_zero": int(zk.size)}
    return alpha, mag, phase, info


def deembed_2p(freq_hz, s11, s12, s22, N, cf_hz, bw_hz, extra_order=3,
               line=2.0, iters=18, ak_lim_db=-60.0, cp_lim_db=-60.0,
               seed=(-3.0, 5.3)):
    """Phase (+ magnitude) de-embedding of the two ports by VF.

    Each reflection is fitted with N + `extra_order` poles; the poles/zeros
    OUTSIDE radius `line` are the phase-loading contribution alpha(s).  The
    network underneath is then obtained as

        S11' = S11 / |alpha1| * exp(-j*unwrap(arg alpha1))
        S22' = S22 / |alpha2| * exp(-j*unwrap(arg alpha2))
        S21' = S21 / sqrt(|alpha1||alpha2|)
                    * exp(-j*(unwrap(arg alpha1) + unwrap(arg alpha2))/2)

    which removes the port line phase AND its frequency-dependent loading.
    Returns (s11d, s12d, s22d, info).
    """
    w = lowpass_freq(freq_hz, cf_hz, bw_hz)
    s = 1j * w
    n_pole = int(N) + int(extra_order)
    info = {}
    alphas, phases = [], []
    for name, sxx in (("s11", s11), ("s22", s22)):
        _al, mag, ph, sub = _reflection_alpha(
            s, sxx, n_pole, line=line, iters=iters,
            ak_lim_db=ak_lim_db, cp_lim_db=cp_lim_db, seed=seed)
        alphas.append(mag)
        phases.append(ph)
        info[name] = sub
    a1, a2 = alphas[0], alphas[1]
    p1, p2 = phases[0], phases[1]
    s11d = s11 / a1 * np.exp(-1j * p1)
    s22d = s22 / a2 * np.exp(-1j * p2)
    s12d = s12 / np.sqrt(a1) / np.sqrt(a2) * np.exp(-1j * (p1 * 0.5 + p2 * 0.5))
    info["alpha1_db"] = float(np.mean(20 * np.log10(a1)))
    info["alpha2_db"] = float(np.mean(20 * np.log10(a2)))
    # The loading that was removed, so a model curve can be put BACK on the
    # raw s2p.  Without this the extracted matrix is compared against a
    # measurement it was never fitted to:  S11' = S11/(|a|e^{jp}) so the
    # model has to be multiplied by |a|e^{jp} again to represent the s2p.
    # (S21 takes the geometric mean of the two ports, hence the sqrt.)
    info["alpha_mag"] = (a1, a2)
    info["alpha_phase"] = (p1, p2)
    return s11d, s12d, s22d, info


def reembed(s11m, s21m, dinfo, sl=None):
    """Undo `deembed_2p` on a MODEL curve -> comparable with the raw s2p.

    The extracted coupling matrix describes the network WITHOUT the port phase
    loading, which is exactly what you want the matrix to be - but it is not
    what the s2p shows.  Re-applying alpha puts the model back on the measured
    frequency response, so "measured" and "fitted" are the same quantity and
    the plot (and every dB deviation computed from it) finally makes sense.
    """
    if not dinfo or "alpha_mag" not in dinfo:
        return s11m, s21m
    a1, a2 = dinfo["alpha_mag"]
    p1, p2 = dinfo["alpha_phase"]
    if sl is not None:
        a1, a2, p1, p2 = a1[sl], a2[sl], p1[sl], p2[sl]
    s11m = np.asarray(s11m, complex)
    s21m = np.asarray(s21m, complex)
    return (s11m * a1 * np.exp(1j * p1),
            s21m * np.sqrt(a1 * a2) * np.exp(1j * (p1 + p2) * 0.5))


# ------------------------------------------------------- MVF extraction
