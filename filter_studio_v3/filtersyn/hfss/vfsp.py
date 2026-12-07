"""VFSp - coupling-matrix extraction by locating S-parameter zeros with
vector fitting, plus the high-order S21 fitting strategy.

Reference: Xie Hanyu, Wu Bian, Yang Yimin, Zhao Yutong, Cheng Yingxin,
Chen Jianzhong, Su Tao, "Application of the high-order S21 fitting
strategy in coupling-matrix-extraction methods", Journal of Xidian
University 51(4), 2024.  Official MATLAB source:
https://github.com/Yellowbooker/Coupling-Matrix-Extraction-Method-With-
High-Order-Transmission-Coefficient-Fitting-Strategy  (VFSp.m /
VFSp_R1.m / De_Embedding_2p_onlyarg.m / to_foldedCM.m; kept under
reference/paper_code/).

Pipeline (paper section 4 / VFSp.m operating steps):
  1. de-embed the port phase loading by a per-port VF with N+M poles
     (the all-pass factor built from the far-out zeros/poles);
  2. window the de-embedded data to the fit range (w1..w2 in the
     low-pass plane - the "shift" control the GUI exposes and the ASM
     loop reuses);
  3. common-pole VF on S11/S12/S22, the S12 numerator riding on
     pole-determined monomials of FULL degree N (the high-order S21
     strategy - the declared Nz+1 allocation is grown to N+1 exactly
     like the MATLAB code does);
  4. select the Nz effective transmission zeros among the N fitted
     ones (|Re| <= TZrange wins, ties by magnitude; the rest are
     pushed to radius 10 and only re-enter when the near-axis set is
     short);
  5. rebuild P(s) from the selected zeros, solve the ripple factor
     from |S12/S11| = |P/F| (VFSp_R1's weighted variant by default),
     form the Feldtkeller polynomial and split its 2N roots into
     E(s) / T(s);
  6. partial-fraction the characteristic Y-parameters, read the
     transversal coupling matrix off the residues, rotate to the
     canonical folded form (sign-forced main couplings).

Only real-frequency transmission zeros are supported (the paper's
scope).  Note the S-parameter data convention here: the caller passes
(s11, s21, s12, s22) - s21 is the FORWARD transmission S21 = S12(port)
of the Touchstone file; the paper's S12 is the reverse, i.e. the same
physical quantity for a reciprocal filter.  Internally everything
follows the paper's naming (S12 = transmission).
"""
from __future__ import annotations

import numpy as np

TZ_RANGE = 0.25       # |Re| below this counts as an effective (real-freq) TZ
FAR_RADIUS = 2.0      # de-embed: |zero|/|pole| beyond this = phase loading
# (v2's line=2.0 - the value that matters: with the old 10.0 the complex
# zero pair a CQ/trisection bypass produces stayed in the data, the TZ
# selection then forced bogus real-frequency zeros and the chain
# collapsed to a non-physical matrix; measured on Project101: rms
# 0.14/no-passive at 10.0 vs 0.034/passive at 2.0)
MAX_ITER = 18         # VF iteration cap
ERR_AK_DB = -60.0     # pole-move convergence (dB)
ERR_CP_DB = -60.0     # sigma-residual convergence (dB)
RIPPLE_WEIGHT = 0.5   # VFSp_R1: exponent on |P/F| and |S12/S11| for eps
DUST = 1e-4           # folded-matrix cleanup threshold (to_foldedCM.m)

# plausibility gate constants (v2 lessons; spacemap-mirroring)
MAX_ABS_M = 50.0      # no coupling entry may exceed this
MAX_SELF_M = 2.0      # no internal diagonal (detune) may exceed this


# ----------------------------------------------------------------- helpers
def _polyval(p, s):
    """np.polyval for a coefficient array ordered like MATLAB poly
    (descending powers)."""
    return np.polyval(np.asarray(p, complex), s)


def _min_norm_lstsq(a_mat, b_vec):
    """MATLAB lsqminnorm equivalent: the minimum-norm least-squares
    solution via SVD (numpy's gelsd driver)."""
    x_vec, *_ = np.linalg.lstsq(a_mat, b_vec, rcond=None)
    return x_vec


def _unwrap(angle):
    return np.unwrap(angle)


def _vf_poles_iterate(s_low, s_data, n_poles, weight12, *, ak0=None,
                      max_iter=MAX_ITER):
    """One common-pole vector-fitting stage.

    Returns (poles, [c11, c12, c22]) where c11/c22 carry N+1 partial
    fractions + direct term and c12 carries the N+1 monomial coeffs on
    the pole-determined basis (high-order S21 strategy).
    """
    ns = s_low.size
    s11, s12, s22 = s_data
    m_s11 = np.diag(s11)
    m_s12 = np.diag(s12)
    m_s22 = np.diag(s22)
    # MATLAB: W12 = diag(1./|S12|^0.5); R1 keeps the same weight in the VF
    w12 = np.diag(np.abs(s12) ** -weight12)
    w11 = np.eye(ns)
    w22 = np.eye(ns)

    ak = (np.asarray(ak0, complex).copy() if ak0 is not None
          else _initial_poles(n_poles, lo=-1.0, hi=1.1))
    tmp_ak = ak.copy()
    cp_plot = np.zeros((n_poles, max_iter))
    err_ctl = np.zeros(max_iter)
    c_blocks = None

    for it in range(max_iter):
        a2 = 1.0 / (s_low[:, None] - ak[None, :])          # (ns, N)
        a_den = np.prod(a2, axis=1)
        # pole-determined monomials for the S12 numerator: s^k/prod(s-ak),
        # k = 0..N  (the (ns, Nz+1) allocation GROWS to N+1 in MATLAB -
        # the high-order S21 fitting strategy)
        a3 = s_low[:, None] ** np.arange(n_poles + 1)[None, :] * a_den[:, None]
        a1 = np.hstack([a2, np.ones((ns, 1))])             # (ns, N+1)
        a_mat = np.diag(ak)

        left = np.block([
            [w11 @ a1, np.zeros((ns, n_poles + 1)), np.zeros((ns, n_poles + 1)),
             -w11 @ m_s11 @ a2],
            [np.zeros((ns, n_poles + 1)), w12 @ a3, np.zeros((ns, n_poles + 1)),
             -w12 @ m_s12 @ a2],
            [np.zeros((ns, n_poles + 1)), np.zeros((ns, n_poles + 1)),
             w22 @ a1, -w22 @ m_s22 @ a2],
        ])
        right = np.concatenate([w11 @ s11, w12 @ s12, w22 @ s22])

        call = _min_norm_lstsq(left, right)
        r11 = n_poles + 1
        c11 = call[:r11]
        c12 = call[r11:2 * r11]
        c22 = call[2 * r11:3 * r11]
        cp = call[3 * r11:]
        c_blocks = (c11, c12, c22)

        cp_plot[:, it] = 10 * np.log10(np.maximum(np.abs(cp), 1e-300))
        ak = np.linalg.eigvals(a_mat - np.ones((n_poles, 1)) @ cp[None, :])
        err_ctl[it] = np.sum(np.abs(ak - tmp_ak))
        if (10 * np.log10(max(err_ctl[it], 1e-300)) < ERR_AK_DB
                and np.max(cp_plot[:, it]) < ERR_CP_DB):
            break
        tmp_ak = ak.copy()

    return ak, list(c_blocks), it + 1


def _initial_poles(n_poles, lo, hi):
    t = lo + (hi - lo) / (n_poles - 1) * np.arange(n_poles)
    return -0.01 * np.abs(t) + 1j * t          # MATLAB init convention


# ------------------------------------------------------- port de-embedding
def _deembed_phase_2p(f_hz, s11, s12, s22, n, f0, bw, m_extra,
                      line_radius=FAR_RADIUS, max_iter=MAX_ITER):
    """Remove the port phase loading (De_Embedding_2p_onlyarg.m).

    Each of S11/S22 is fitted independently with N+M poles; the zeros
    and poles beyond `line_radius` belong to the loaded transmission
    line / constant phase, whose all-pass factor alpha(s) = d *
    prod(z_far)/prod(p_far) provides the phase to strip:

        S11' = S11 e^{-j a1},  S22' = S22 e^{-j a2},
        S12' = S12 e^{-j (a1 + a2)/2}.
    """
    fbw = bw / f0
    ns = f_hz.size
    w_low = (f_hz / f0 - f0 / f_hz) / fbw
    s_low = 1j * w_low

    phases = []
    for s_xx in (s11, s22):
        n_poles = n + m_extra
        ak = _initial_poles(n_poles, lo=-3.0, hi=2.3)
        m_xx = np.diag(s_xx)
        tmp_ak = ak.copy()
        poles, residues, direct = ak, None, None
        for _ in range(max_iter):
            a2 = 1.0 / (s_low[:, None] - ak[None, :])
            a1 = np.hstack([a2, np.ones((ns, 1))])
            a_mat = np.diag(ak)
            left = np.hstack([a1, -m_xx @ a2])
            call = _min_norm_lstsq(left, s_xx)
            residues = call[:n_poles]
            direct = call[n_poles]
            cp = call[n_poles + 1:]
            ak = np.linalg.eigvals(a_mat - np.ones((n_poles, 1)) @ cp[None, :])
            err = np.sum(np.abs(ak - tmp_ak))
            if (10 * np.log10(max(err, 1e-300)) < ERR_AK_DB
                    and 10 * np.log10(max(np.max(np.abs(cp)), 1e-300))
                    < ERR_CP_DB):
                break
            tmp_ak = ak.copy()
        poles = ak
        # zeros of the fitted Sxx: eig(A - b r' / d)
        zeros = np.linalg.eigvals(
            np.diag(poles) - np.ones((n_poles, 1)) @ (residues / direct)[None, :])

        z_far = zeros[np.abs(zeros) >= line_radius]
        p_far = poles[np.abs(poles) >= line_radius]
        # alpha = d * prod(z_far)/prod(p_far) needs BOTH sides; a one-sided
        # far set means the split did not find a line - strip nothing
        # (np.poly of an empty list would also crash)
        if z_far.size == 0 or p_far.size == 0:
            phases.append(np.zeros(ns))
            continue
        alpha = direct * (_polyval(np.poly(z_far), s_low)
                          / _polyval(np.poly(p_far), s_low))
        phases.append(_unwrap(np.angle(alpha)))

    ph11, ph22 = phases
    s11_d = s11 * np.exp(-1j * ph11)
    s22_d = s22 * np.exp(-1j * ph22)
    s12_d = s12 * np.exp(-1j * (ph11 + ph22) / 2.0)
    return s11_d, s12_d, s22_d


# ----------------------------------------------------------------- MVF
def _sto_y(s11, s12, s22):
    """S -> Y at Z0 = 1 ohm (StoY.m)."""
    den = ((1.0 + s11) * (1.0 + s22) - s12 * s12)
    y11 = ((1.0 - s11) * (1.0 + s22) + s12 * s12) / den
    y12 = -2.0 * s12 / den
    y22 = ((1.0 - s22) * (1.0 + s11) + s12 * s12) / den
    return y11, y12, y22


def _mvf_fit(s_low, y11, y12, y22, n, nz, k_weight=0.5, *,
             max_iter=MAX_ITER):
    """Model-based vector fitting on the Y-parameters (MVF.m, Zhao & Wu
    TMTT 2016).  The Y12 numerator rides on Nz+1 pole-determined
    monomials; W12 = diag(1/|Y12|^k) cures under-fitting.

    Returns (ak, c11, c12, c22, iters): ak = common poles, c11/c22 =
    N+1 partial fractions + direct term of Y11/Y22, c12 = Nz+1
    monomial coefficients of the Y12 numerator.
    """
    ns = s_low.size
    m_y11 = np.diag(y11)
    m_y12 = np.diag(y12)
    m_y22 = np.diag(y22)
    w12 = np.diag(np.abs(y12) ** -k_weight)
    ak = _initial_poles(n, lo=-1.0, hi=1.1)
    tmp_ak = ak.copy()

    for it in range(max_iter):
        a2 = 1.0 / (s_low[:, None] - ak[None, :])
        a_den = np.prod(a2, axis=1)
        a3 = s_low[:, None] ** np.arange(nz + 1)[None, :] * a_den[:, None]
        a1 = np.hstack([a2, np.ones((ns, 1))])
        z1 = np.zeros((ns, nz + 1))
        z2 = np.zeros((ns, n + 1))
        left = np.block([
            [a1, z1, z2, -m_y11 @ a2],
            [z2, w12 @ a3, z2, -w12 @ m_y12 @ a2],
            [z2, z1, a1, -m_y22 @ a2],
        ])
        right = np.concatenate([y11, w12 @ y12, y22])
        call = _min_norm_lstsq(left, right)
        r1 = n + 1
        c11 = call[:r1]
        c12 = call[r1:r1 + nz + 1]
        c22 = call[r1 + nz + 1:2 * r1 + nz + 1]
        cp = call[2 * r1 + nz + 1:]
        ak_new = np.linalg.eigvals(np.diag(ak) - np.ones((n, 1)) @ cp[None, :])
        err = np.sum(np.abs(ak_new - ak))
        ak = ak_new
        if (10 * np.log10(max(err, 1e-300)) < ERR_AK_DB
                and 10 * np.log10(max(np.max(np.abs(cp)), 1e-300)) < ERR_CP_DB):
            break
        tmp_ak = ak.copy()
    return ak, c11, c12, c22, it + 1


def _transversal_mvf(ak, c11, c12, c22):
    """MVF stage output -> transversal N+2 matrix (MVF.m 'Y to TCM')."""
    n = ak.size
    c12_desc = c12[::-1]
    m_t = np.zeros((n + 2, n + 2), complex)
    for i in range(n):
        # residue of the Y12 numerator at pole ak_i
        trans = np.prod([ak[i] - ak[j] for j in range(n) if j != i])
        r12 = _polyval(c12_desc, ak[i]) / trans
        m_t[i + 1, i + 1] = 1j * ak[i]
        if abs(c11[i]) >= abs(c22[i]):
            m_t[0, i + 1] = np.sqrt(c11[i])
            m_t[n + 1, i + 1] = r12 / np.sqrt(c11[i])
        else:
            m_t[n + 1, i + 1] = np.sqrt(c22[i])
            m_t[0, i + 1] = r12 / np.sqrt(c22[i])
        m_t[i + 1, 0] = m_t[0, i + 1]
        m_t[i + 1, n + 1] = m_t[n + 1, i + 1]
    m_t[0, 0] = c11[n] / 1j          # direct terms -> port self entries
    m_t[n + 1, n + 1] = c22[n] / 1j
    return m_t


# ------------------------------------------------------- Cauchy fitting
def _cauchy_high_order(s_low, s11, s12, s22, n):
    """One-shot Cauchy fit with the high-order S21 strategy (paper eq. 9,
    CauchyMethod.m):  S12*F - S11*P ~ 0 and S12*F22 - S22*P ~ 0 with BOTH
    F and P of full degree N; the coefficient vector is the null vector
    of the joint system (smallest right singular vector).

    Returns (f_poly, f22_poly, p_all_roots) with F/F22 monic (descending
    powers, np.poly convention).
    """
    ns = s_low.size
    vn = s_low[:, None] ** np.arange(n + 1)[None, :]      # ascending 1..s^N
    d11 = np.diag(s11)
    d12 = np.diag(s12)
    d22 = np.diag(s22)
    z = np.zeros((ns, n + 1))
    left = np.block([
        [d12 @ vn, z, -d11 @ vn],
        [z, d12 @ vn, -d22 @ vn],
    ])
    _, _, vt = np.linalg.svd(left, full_matrices=False)
    fgp = vt[-1]                       # null direction (up to scale)
    f_desc = fgp[:n + 1][::-1]
    g_desc = fgp[n + 1:2 * n + 2][::-1]
    p_desc = fgp[2 * n + 2:3 * n + 3][::-1]
    if abs(f_desc[0]) < 1e-12 or abs(g_desc[0]) < 1e-12:
        raise ValueError("柯西零空间退化：请检查拟合窗口与阶数设置")
    f_poly = f_desc / f_desc[0]
    f22_poly = g_desc / g_desc[0]
    return f_poly, f22_poly, np.roots(p_desc)


# --------------------------------------------------- polynomial assembly
def _select_tzs_roots(tz_all, nz, tz_range=TZ_RANGE):
    """Effective transmission zeros from the N fitted ones (paper 2.2):
    |Re| <= tz_range wins, ties by magnitude.  A shortfall is topped up
    with the LEAST-COMPLEX remaining roots - never a fictitious far root:
    a CQ/trisection bypass structure (e.g. 2-5/3-5) legitimately produces
    COMPLEX zero pairs, and the old FAR_RADIUS dummy destroyed the
    Feldtkeller split (the matrix then went non-physical, S21 gain)."""
    z = np.asarray(tz_all, complex).ravel()
    nz = int(nz)
    if nz <= 0 or z.size == 0:
        return np.array([], complex), z
    if nz >= z.size:
        return z.copy(), z
    valid = np.abs(z.real) <= float(tz_range)
    iv = np.flatnonzero(valid)
    if iv.size >= nz:
        cand = z[iv]
        sel = cand[np.argsort(np.abs(cand), kind="stable")][:nz]
    else:
        rest = z[~valid]
        order = np.argsort(np.abs(rest.real), kind="stable")
        sel = np.concatenate([z[iv], rest[order][:nz - iv.size]])
    return sel, z


def _split_feldtkeller(f, f22, p_padded):
    """TE = F F22 - P^2 -> (E, T) from the 2N roots split by Re sign.

    split_ok flags a root that moved across the axis (polynomial misfit):
    the [:N] slice then mixes E and T roots, the Y-parameters inherit a
    wrong pole and the matrix can GAIN (plotted S21 > 0 dB) - the
    multistart selector deprioritizes such a candidate (v2 lesson)."""
    te = np.convolve(f, f22) - np.convolve(p_padded, p_padded)
    # te/f/f22/p are DESCENDING-power coeffs (np.poly convention) and
    # np.roots expects exactly that - no flip.
    all_pole = np.roots(te)
    all_pole = np.sort_complex(all_pole)            # MATLAB sort by real
    # MATLAB sort('ComparisonMethod','real') sorts by real part; ties by
    # imag.  np.sort_complex sorts by real then imaginary - same.
    n = len(f) - 1
    split_ok = bool(np.count_nonzero(all_pole.real < 0.0) == n)
    pole_l = all_pole[:n]                            # Re < 0 -> E
    pole_r = all_pole[n:]                            # Re > 0 -> T
    return np.poly(pole_l), np.poly(pole_r), pole_l, pole_r, split_ok


def _yparams_to_transversal(f, f22, p_padded, e, t):
    """Characteristic polynomials -> transversal coupling matrix."""
    yd = e + f + f22 + t
    y11n = e - f + f22 - t
    y12n = -2.0 * p_padded
    y22n = e + f - f22 - t
    # all descending-power (np.poly) -> np.roots / np.polyval directly
    ypole = np.roots(yd)

    def residues(numer):
        # simple-pole partial fractions: r_k = N(p_k) / D'(p_k)
        d1 = np.polyder(yd)
        return np.polyval(numer, ypole) / np.polyval(d1, ypole)

    r11 = residues(y11n)
    r12 = residues(y12n)
    r22 = residues(y22n)

    n = len(f) - 1
    m_t = np.zeros((n + 2, n + 2), complex)
    for k in range(n):
        m_t[k + 1, k + 1] = 1j * ypole[k]
        if abs(r11[k]) >= abs(r22[k]):
            m_t[0, k + 1] = np.sqrt(r11[k])
            m_t[n + 1, k + 1] = r12[k] / np.sqrt(r11[k])
        else:
            m_t[n + 1, k + 1] = np.sqrt(r22[k])
            m_t[0, k + 1] = r12[k] / np.sqrt(r22[k])
        m_t[k + 1, 0] = m_t[0, k + 1]
        m_t[k + 1, n + 1] = m_t[n + 1, k + 1]
    return m_t


def _to_folded_cm(m_t):
    """Transversal -> canonical folded.

    Uses the golden-tested §8.4 COMPLEX Givens sweep
    (filtersyn.coupling_matrix.to_folded) - the local .real-arctan port
    broke on the complex transversal matrices that CQ/trisection zero
    pairs produce - then the sign canonicalisation (main line positive,
    which makes the matrix entry-by-entry comparable with the synthesis)
    and the to_foldedCM.m dust cleanup."""
    from filtersyn.coupling_matrix import to_folded
    m_mat = to_folded(np.array(m_t, complex))
    n2 = m_mat.shape[0]
    for i in range(n2 - 1):
        if float(np.real(m_mat[i, i + 1])) < 0:
            sgn = np.eye(n2)
            sgn[i + 1, i + 1] = -1.0
            m_mat = sgn @ m_mat @ sgn.T
    # dust cleanup
    m_mat[np.abs(m_mat) < DUST] = 0.0
    return m_mat


def _plausible_cm(m):
    """Cheap sanity gate on an extracted matrix (v2 rule, spacemap-mirroring).

    A physical N+2 coupling matrix has small entries; a fit that produced
    |M| ~ 50 or an internal diagonal of order unity has converged to
    garbage however good the in-band rms looks (the damage lives out of
    band - typically as S21 gain).
    """
    m = np.asarray(m, complex)
    if m.size == 0 or not np.all(np.isfinite(m)):
        return False
    if float(np.max(np.abs(m))) > MAX_ABS_M:
        return False
    n2 = m.shape[0]
    d = np.abs(np.diag(m)[1:n2 - 1])
    return bool(d.size == 0 or float(np.max(d)) <= MAX_SELF_M)


def _band_edges_3db(f_hz, s21):
    """Measured -3 dB band edges from the largest above-half-max run."""
    mag = np.abs(np.asarray(s21, complex))
    m = float(mag.max())
    if not m > 0:
        return None
    idx = np.where(mag >= 0.5 * m)[0]
    if idx.size < 8:
        return None
    return float(f_hz[idx[0]]), float(f_hz[idx[-1]])


# ------------------------------------------------------------- entry point
def vfsp_extract(f_hz, s11, s21, s12, s22, n, nz, f0, bw, *,
                 method="vfsp", fit_window=None, m_extra=2,
                 line_radius=FAR_RADIUS, deembed=True, tz_range=TZ_RANGE,
                 ripple_weight=None, mvf_k=0.5, max_iter=MAX_ITER,
                 fvc_edges=None, pair_edges=None, pole_hint=None):
    """Extract the folded coupling matrix from 2-port S-parameter data.

    Parameters
    ----------
    f_hz, s11, s21, s12, s22 : sampled data (frequencies in Hz; s21 is the
        forward transmission of the Touchstone file - the paper's S12).
    n, nz : filter order and number of (real-frequency) transmission zeros.
    f0, bw : center frequency / bandwidth of the low-pass mapping (Hz).
    method : fitting engine, straight from the paper's official MATLAB
        sources (reference/paper_code/):
        * "vfsp"    - VFSp.m:  common-pole VF on S11/S12/S22 with the
                      high-order S21 strategy + TZ selection; ripple
                      factor from the original unweighted equation.
        * "vfsp_r1" - VFSp_R1.m: same, with the R1 weighted ripple solve
                      (weight 0.5, increases the weight of the small
                      in-band S11 data).
        * "mvf"     - MVF.m: model-based VF on the Y-parameters (Zhao &
                      Wu TMTT 2016), W12 = 1/|Y12|^k.
        * "cauchy"  - deterministic Cauchy with the high-order S21
                      strategy (CauchyMethod.m): one SVD null-space
                      solve, no iteration.
        * "afvc"   - arbitrary frequency-variant reactive coupling
                      (Mul et al. TMTT 2021): M_ij(Om) = M0 + Md*Om +
                      Mp/(Om-Om_r) on the DESIGNATED edges; resonant
                      (capacitive) couplings whose pole sits near the
                      passband.  Requires fvc_edges (e.g. [(3, 5)]).
        * "dzsp"   - double-zero single-pole bridged-T coupling network
                      (Sandhu et al. TMTT 2024): M_ij(Om) = M0 +
                      K(Om^2+Om_z^2)/(Om-Om_r), zeros anchored at the
                      measured TZs.  Requires fvc_edges likewise.
    fit_window : (w1, w2) in the low-pass plane - the "shift" control.
        None -> (-3.5, 3.5), the paper's default.  The ASM loop passes
        the same tuple the GUI shows.
    m_extra : additional VF order for the phase de-embedding (2 for the
        9th-order example, 1 for the 6th-order one).
    mvf_k : the k exponent of the MVF weight (0.5 paper example 1).

    Returns a dict: matrix (folded, complex), transversal, tz_selected /
    tz_all (complex), detune_list, qu (per-resonator unloaded Q from the
    complex diagonal), eps, method, iters, fit_index / fit_window.
    """
    method = str(method or "vfsp").strip().lower()
    if method not in ("vfsp", "vfsp_r1", "mvf", "cauchy", "afvc", "dzsp"):
        raise ValueError(f"未知提取方法：{method}（可选 vfsp / vfsp_r1 / mvf / "
                         f"cauchy / afvc / dzsp）")
    if method in ("afvc", "dzsp"):
        # frequency-variant-coupling models (filtersyn/hfss/fvc.py): the
        # constant-M Cauchy chain provides the seed, the FVC stage refines
        # [couplings, uniform-Q diagonal, rational coupling params]
        from filtersyn.hfss.fvc import extract_fvc
        return extract_fvc(f_hz, s11, s21, s12, s22, n, nz, f0, bw,
                           model=method, fvc_edges=fvc_edges,
                           pair_edges=pair_edges, pole_hint=pole_hint,
                           fit_window=fit_window, m_extra=m_extra,
                           line_radius=line_radius, deembed=deembed,
                           tz_range=tz_range, max_iter=max_iter)
    f_hz = np.asarray(f_hz, float)
    ns = f_hz.size
    if ns < 3 * (n + 2):
        raise ValueError(f"采样点太少：{ns} < 3(N+2)={3 * (n + 2)}")
    fbw = bw / f0
    w_low = (f_hz / f0 - f0 / f_hz) / fbw

    # ---- fit window (the "shift" feature) --------------------------------
    if fit_window is None:
        w1, w2 = -3.5, 3.5
    else:
        w1, w2 = float(fit_window[0]), float(fit_window[1])
    i1 = int(np.argmin(np.abs(w_low - w1)))
    i2 = int(np.argmin(np.abs(w_low - w2)))
    if i2 < i1:
        i1, i2 = i2, i1

    iters = 0
    if method == "mvf":
        if deembed:
            s11_d, s12_d, s22_d = _deembed_phase_2p(
                f_hz, s11, s12, s22, n, f0, bw, m_extra,
                line_radius=line_radius, max_iter=max_iter)
        else:
            s11_d, s12_d, s22_d = s11, s12, s22
        sl = 1j * w_low[i1:i2 + 1]
        dat = (s11_d[i1:i2 + 1], s12_d[i1:i2 + 1], s22_d[i1:i2 + 1])
        # ---- MVF: fit the Y-parameters directly --------------------------
        y11, y12, y22 = _sto_y(*dat)
        ak, c11, c12, c22, iters = _mvf_fit(sl, y11, y12, y22, n, nz,
                                            mvf_k, max_iter=max_iter)
        m_t = _transversal_mvf(ak, c11, c12, c22)
        tz_all = np.roots(c12[::-1])
        tz, _ = _select_tzs_roots(tz_all, nz, tz_range)
        eps = None
    else:
        # ---- VFSp / VFSp_R1 / Cauchy: multistart harness -----------------
        # The bare paper chain is non-convex: on a drifted model (measured
        # band off the synthesis normalization, resonant couplings) the VF
        # lands in a non-physical basin - huge complex diagonals, S21 gain
        # out of band.  The v2 implementation ran a (deembed x pole-seed)
        # grid, screened candidates (finite + plausible matrix + passive
        # response) and kept the best IN-BAND rms; this reinstates it.
        def _chain(sl_c, dat_c, ak0):
            if method == "cauchy":
                f_poly, f22_poly, tz_all = _cauchy_high_order(sl_c, *dat_c, n)
                it_c = 0
            else:
                ak, (c11, c12, c22), it_c = _vf_poles_iterate(
                    sl_c, dat_c, n, 0.5, max_iter=max_iter, ak0=ak0)
                # reflection zeros of the fitted S11 / S22
                a_mat = np.diag(ak)
                ones_n1 = np.ones((n, 1))
                rz11 = np.linalg.eigvals(
                    a_mat - ones_n1 @ (c11[:n] / c11[n])[None, :])
                rz22 = np.linalg.eigvals(
                    a_mat - ones_n1 @ (c22[:n] / c22[n])[None, :])
                f_poly = np.poly(rz11)
                f22_poly = np.poly(rz22)
                tz_all = np.roots(c12[::-1])
            tz_c, _ = _select_tzs_roots(tz_all, nz, tz_range)
            # ---- ripple factor (eq. 13; R1 adds the 0.5-weight) ------------
            rw = 1.0 if (method == "vfsp" or ripple_weight is None) \
                else float(ripple_weight)
            p_monic = np.poly(tz_c)
            sim = np.abs(dat_c[1] / dat_c[0]) ** rw
            fit = (np.abs(_polyval(p_monic, sl_c)
                          / _polyval(f_poly, sl_c)) ** rw)
            eps_c = ((sim @ fit) / (sim @ sim)) ** (1.0 / rw)
            if (n - nz) % 2 == 0:
                eps_c = eps_c * 1j
            p_padded = p_monic / eps_c
            p_padded = np.concatenate([np.zeros(n - nz), p_padded])
            e_poly, t_poly, _pole_l, _pole_r, split_ok_c = _split_feldtkeller(
                f_poly, f22_poly, p_padded)
            m_t_c = _yparams_to_transversal(f_poly, f22_poly, p_padded,
                                            e_poly, t_poly)
            return m_t_c, tz_all, tz_c, eps_c, it_c, split_ok_c

        b3 = _band_edges_3db(f_hz, s21)
        seeds = ["nominal"]
        if b3 is not None:
            b_lo = (b3[0] / f0 - f0 / b3[0]) / fbw
            b_hi = (b3[1] / f0 - f0 / b3[1]) / fbw
            if b_hi - b_lo > 0.5:
                seeds.append("band")
        de_list = [bool(deembed), not bool(deembed)]
        om_chk = np.linspace(-6.0, 6.0, 481)
        band_m = np.abs(w_low) <= 1.0
        best, tried = None, []
        for de in de_list:
            try:
                if de:
                    d11, d12, d22 = _deembed_phase_2p(
                        f_hz, s11, s12, s22, n, f0, bw, m_extra,
                        line_radius=line_radius, max_iter=max_iter)
                else:
                    d11, d12, d22 = s11, s12, s22
            except Exception as exc:                            # noqa: BLE001
                tried.append({"deembed": de, "seed": None, "rms": None,
                              "error": type(exc).__name__})
                continue
            sl_c = 1j * w_low[i1:i2 + 1]
            dat_c = (d11[i1:i2 + 1], d12[i1:i2 + 1], d22[i1:i2 + 1])
            for sd in seeds:
                if sd == "band":
                    # data-driven seed: spread the poles over the band the
                    # data actually shows - this is what keeps the iteration
                    # in the right basin on a drifted model (v2 lesson)
                    ak0 = _initial_poles(n, b_lo * 1.05,
                                         (b_hi - b_lo) * 1.05)
                else:
                    ak0 = None                      # paper's nominal seed
                try:
                    m_t_c, tz_all_c, tz_c, eps_c, it_c, split_ok_c = _chain(
                        sl_c, dat_c, ak0)
                except Exception as exc:                        # noqa: BLE001
                    tried.append({"deembed": de, "seed": sd, "rms": None,
                                  "error": type(exc).__name__})
                    continue
                m_f = _to_folded_cm(m_t_c)
                ok = bool(np.all(np.isfinite(m_f)))
                plaus = ok and _plausible_cm(m_f)
                # de-embedding is all-pass (magnitudes untouched), so the
                # RAW |S| are the common reference for every candidate
                passive = False
                rms_in = None
                if ok:
                    e_chk = cm_response(m_f, om_chk)
                    passive = bool(np.max(np.abs(e_chk[0])) <= 1.006
                                   and np.max(np.abs(e_chk[1])) <= 1.006)
                    if band_m.any():
                        e_b = cm_response(m_f, w_low[band_m])
                        rms_in = float(np.sqrt(
                            np.mean((np.abs(e_b[0]) - np.abs(s11[band_m])) ** 2)
                            + np.mean((np.abs(e_b[1])
                                       - np.abs(s21[band_m])) ** 2)))
                score = rms_in if rms_in is not None else float("inf")
                tried.append({"deembed": de, "seed": sd, "rms": score,
                              "plausible": plaus, "passive": passive,
                              "split_ok": split_ok_c})
                if not ok:
                    continue
                # plausible + passive + clean E/T split first, then the
                # IN-BAND residual (the window rms is skirt-dominated and
                # happily prefers a candidate that is wrong where the
                # filter lives); ties keep the earlier candidate (v2 1-ULP
                # lesson)
                key = (0 if (plaus and passive and split_ok_c) else 1,
                       score)
                tie = max(1e-9, 1e-3 * abs(score))
                if best is None or key[0] < best[0][0] \
                        or (key[0] == best[0][0]
                            and score < best[0][1] - tie):
                    best = (key, {"m_t": m_t_c, "tz_all": tz_all_c,
                                  "tz": tz_c, "eps": eps_c, "iters": it_c,
                                  "deembed": de, "passive": passive,
                                  "split_ok": split_ok_c})
        if best is None:
            def _why(t):
                if t.get("error"):
                    return "%s" % t["error"]
                r = t.get("rms")
                return "rms=%s" % (None if r is None else round(r, 4))
            raise RuntimeError("VFSp: 所有初值组合都失败了: "
                               + "; ".join("deembed=%s/%s: %s"
                                           % (t["deembed"], t["seed"],
                                              _why(t)) for t in tried))
        m_t = best[1]["m_t"]
        tz_all = best[1]["tz_all"]
        tz = best[1]["tz"]
        eps = best[1]["eps"]
        iters = best[1]["iters"]
        ms_tried = tried
        deembed_used = best[1]["deembed"]
        ms_passive = best[1]["passive"]

    m_folded = _to_folded_cm(m_t)

    diag = np.diag(m_folded)[1:-1]
    detune = diag.real
    im = diag.imag
    qu = [float(-1.0 / (v * fbw)) if v < 0 else None for v in im]

    out = {
        "method": method,
        "matrix": m_folded,
        "transversal": m_t,
        "tz_selected": tz,
        "tz_all": tz_all,
        "detune_list": detune,
        "qu": qu,
        "eps": None if eps is None else complex(eps),
        "iters": iters,
        "fit_index": (i1, i2),
        "fit_window": (w1, w2),
    }
    if method != "mvf":
        out["multistart"] = ms_tried
        out["deembed_used"] = deembed_used
        out["passive"] = ms_passive
        out["split_ok"] = best[1]["split_ok"]
    return out


def cm_response(m, omega, f0=None, fbw=None):
    """Coupling-matrix S-parameters on the low-pass grid (lossy, N+2).

    Same algebra as analyseCM.m / pe_core.cm_response_cplx: A = G + j*w*C
    + j*M with G = port terminations and C = identity with the port
    diagonal zeroed.
    """
    m = np.asarray(m, complex)
    n2 = m.shape[0]
    g = np.zeros((n2, n2), complex)
    g[0, 0] = g[-1, -1] = 1.0
    c = np.eye(n2, dtype=complex)
    c[0, 0] = c[-1, -1] = 0.0
    om = np.atleast_1d(np.asarray(omega, float))
    a_mat = g[None] + 1j * om[:, None, None] * c[None] + 1j * m[None]
    p_inv = np.linalg.inv(a_mat)
    s11 = -1.0 + 2.0 * p_inv[:, 0, 0]
    s21 = 2.0 * p_inv[:, -1, 0]
    s12 = 2.0 * p_inv[:, 0, -1]
    s22 = -1.0 + 2.0 * p_inv[:, -1, -1]
    return s11, s21, s12, s22


def lowpass_freq(f_hz, f0, bw):
    """Real frequency -> low-pass omega (the paper's w_low)."""
    f_hz = np.asarray(f_hz, float)
    return (f_hz / f0 - f0 / f_hz) / (bw / f0)
