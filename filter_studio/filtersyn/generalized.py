"""Generalized Chebyshev synthesis: polynomials -> N+2 coupling matrix.

Pipeline (after R. J. Cameron, IEEE T-MTT 1999 / book Ch. 6-9):

1. U/V recursion builds the generalized Chebyshev filtering function
   C_N(w) = F(w)/P(w), equiripple in |w|<=1, with prescribed finite
   transmission zeros {Omega_k} (|Omega_k| > 1); remaining N-m zeros
   at infinity.
2. E(s) from the roots of F/epsR + jP/eps (conservation of energy).
3. Short-circuit y-parameters of the N+2 network from E, F, F22, P.
4. Partial-fraction expansion -> transversal coupling matrix.
   - constant terms of y11/y22/y12 -> M[0,0], M[L,L], M[0,L]
     (source/load self couplings and direct source-load coupling,
     as in the MATLAB reference MVF: M(1,1)=K11/1i, M(N+2,N+2)=K22/1i)
   - linear (improper) terms -> shunt capacitances at the terminal
     nodes (even-order prototypes: the equal-termination even-degree
     Chebyshev requires a reactance at the load port).
   - even order: the denominator polynomial drops to degree N-1, the
     network is (N-1)+2; the "missing" resonator is provided by the
     port reactance, so the degree-N response is fully reproduced.
5. Similarity (Givens) rotations -> folded or arrow topology.
6. Response: A = R + jw C + jM ; S21 = 2 [A^-1]_{L,1},
   S11 = -1 + 2 [A^-1]_{1,1}   (MATLAB reference analyseCM.m).

References: Cameron 1999/2003 papers; MVF_Version2 (MATLAB, public);
Yellowbooker MATLAB reference implementation, ported and adapted.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


# ---------------------------------------------------------------------------
# 1. generalized Chebyshev polynomials
# ---------------------------------------------------------------------------

def uv_recursion(order: int, zeros):
    """Cameron U/V recursion. Returns (U, V) omega-domain polynomials.

    zeros: finite transmission zeros in the omega domain (real, |z|>1,
    or complex conjugate pairs). Length m <= order - 2.
    U_N is (proportional to) the Chebyshev numerator F(omega).
    """
    m = len(zeros)
    if m > order - 2:
        raise ValueError("number of finite zeros must be <= order-2 "
                         f"(got {m} zeros, order {order})")
    zk = [complex(z) for z in zeros] + [np.inf] * (order - m)
    # first step (MATLAB initializes U_1, V_1 directly; V_0 is the zero poly)
    z0 = zk[0]
    if np.isinf(z0):
        u = np.array([1.0, 0.0])
        v = np.array([1.0])
    else:
        u = np.array([1.0, -1.0 / z0])
        v = np.array([np.sqrt(complex(1.0 - 1.0 / z0 ** 2))])
    for k in range(2, order + 1):
        z = zk[k - 1]
        if np.isinf(z):
            a = np.array([1.0, 0.0])
            b = 1.0
        else:
            a = np.array([1.0, -1.0 / z])
            b = np.sqrt(complex(1.0 - 1.0 / z ** 2))
        w2 = np.array([1.0, 0.0, -1.0])
        u2 = np.convolve(u, a) + b * np.convolve(w2, v)
        v2 = np.convolve(v, a) + b * u
        u, v = u2, v2
    return u, v


def _w_to_s(coeffs, n):
    """Map omega-domain polynomial (real coeffs, len n+1) to s-domain.

    omega = s / j  =>  coefficient of omega^(n-k) becomes coeff / j^(n-k).
    Input is padded/trimmed to length n+1 first. Returns complex array.
    """
    c = np.zeros(n + 1, dtype=complex)
    src = np.asarray(coeffs, dtype=complex)
    c[n - len(src) + 1:] = src
    powers = np.array([1j ** (n - k) for k in range(n + 1)])
    return c / powers


@dataclass
class Polys:
    """s-domain characteristic polynomials of the filter."""

    order: int
    rl_db: float
    epsilon: float
    epsilon_r: float
    E: np.ndarray    # denominator, monic, degree N
    F: np.ndarray     # S11 numerator, degree N
    F22: np.ndarray   # S22 numerator, degree N
    P: np.ndarray     # S21 numerator, degree m (padded to N+1)
    zeros: list

    def s21(self, s):
        s = np.asarray(s, dtype=complex)
        return np.polyval(self.P, s) / (self.epsilon * np.polyval(self.E, s))

    def s11(self, s):
        s = np.asarray(s, dtype=complex)
        return np.polyval(self.F, s) / (self.epsilon_r * np.polyval(self.E, s))


def generalized_polynomials(order: int, rl_db: float, zeros=()) -> Polys:
    """F/P/E polynomials of the generalized Chebyshev prototype."""
    if order < 2:
        raise ValueError("order must be >= 2")
    zeros = [complex(z) for z in zeros]
    for z in zeros:
        if abs(z.real) > 1e-12 and abs(z.imag) > 1e-12:
            raise ValueError("zeros must be real or purely imaginary "
                             "(omega-domain real or conjugate pairs)")
        if abs(z) <= 1.0:
            raise ValueError("transmission zeros must satisfy |Omega| > 1")
    if any(z.imag != 0 for z in zeros):
        # purely imaginary omega-domain zeros are not physical
        raise ValueError("omega-domain zeros must be real; "
                         "use +/-Omega values (imaginary s-domain zeros)")

    m = len(zeros)
    u, _v = uv_recursion(order, zeros)
    fw = u / u[0]                                   # F(omega), monic-ish
    pw = np.poly(zeros) if m else np.array([1.0])  # P(omega), degree m

    eps = abs(np.polyval(pw, 1.0) / np.polyval(fw, 1.0)) \
        / math.sqrt(10.0 ** (rl_db / 10.0) - 1.0)
    if m == order:
        eps_r = eps / math.sqrt(eps * eps - 1.0)    # fully canonical
    else:
        eps_r = 1.0

    # E(omega): upper-half-plane roots of F/epsR + j P/eps (and conjugates)
    pw_full = np.zeros(order + 1, dtype=complex)
    pw_full[order - m:] = pw
    qw = fw / eps_r + 1j * pw_full / eps
    r = np.roots(qw)
    root_e = np.concatenate([r, np.conj(r)])
    root_e = root_e[np.imag(root_e) > 0]
    ew = np.poly(root_e)

    es = _w_to_s(ew, order)
    fs = _w_to_s(fw, order)
    ps = _w_to_s(pw, order)
    es = es / es[0]
    fs = fs / fs[0]
    parity = np.array([(-1.0) ** (order - k) for k in range(order + 1)])
    # F22 = -F~ * (P/P~); for axis TZs this reduces to -conj(F)*parity
    # (verified numerically for all N/m combinations)
    f22 = -np.conj(fs) * parity

    return Polys(order, rl_db, eps, eps_r, es, fs, f22, ps, list(zeros))


# ---------------------------------------------------------------------------
# 3. y-parameters from polynomials
# ---------------------------------------------------------------------------

def epf_to_y(p: Polys):
    """Short-circuit admittance matrix polynomials of the N+2 network."""
    n = p.order
    parity = np.array([(-1.0) ** (n - k) for k in range(n + 1)])
    t = -np.conj(p.E) * parity
    f = p.F / p.epsilon_r
    f22 = p.F22 / p.epsilon_r
    pr = p.P / p.epsilon
    yd = p.E + f + f22 + t
    y11n = p.E - f + f22 - t
    y12n = -2.0 * pr
    y22n = p.E + f - f22 - t
    return yd, y11n, y12n, y22n


# ---------------------------------------------------------------------------
# 4. transversal coupling matrix from y-parameters
# ---------------------------------------------------------------------------

def _strip_lead(a, tol=1e-11):
    """Strip leading (highest power) coefficients that are ~0."""
    a = np.asarray(a)
    mx = np.max(np.abs(a)) if a.size else 0.0
    if mx == 0.0:
        return a[-1:].copy()
    keep = np.abs(a) > tol * mx
    if not np.any(keep):
        return a[-1:].copy()
    return a[np.argmax(keep):]


def y_to_transversal(yd, y11n, y12n, y22n, order):
    """Transversal coupling matrix + terminal capacitances from y-polys.

    Returns (m, port_caps):
      m         : (na+2)x(na+2) complex matrix, na = number of active
                  resonators (= order for odd N, order-1 for even N)
      port_caps : (c_source, c_load) shunt capacitances at the terminal
                  nodes (nonzero for even-order prototypes). They enter
                  the C matrix of the response formula as C[0,0], C[L,L].
    """
    yd = _strip_lead(yd)
    y11n = _strip_lead(y11n)
    y12n = _strip_lead(y12n)
    y22n = _strip_lead(y22n)
    d = len(yd) - 1                                  # active pole count
    if d not in (order, order - 1):
        raise ValueError(f"unexpected denominator degree {d} for order {order}")

    poles = np.roots(yd)
    dyd = np.polyder(yd)

    def split(num):
        """(polynomial part, residues) of num/yd."""
        if len(num) - 1 >= d:
            q, r = np.polydiv(num, yd)
        else:
            q, r = np.zeros(1), num
        res = np.polyval(r, poles) / np.polyval(dyd, poles)
        return _strip_lead(q), res

    q11, r11 = split(y11n)
    q12, r12 = split(y12n)
    q22, r22 = split(y22n)

    n2 = d + 2
    m = np.zeros((n2, n2), dtype=complex)
    for k in range(d):
        m[k + 1, k + 1] = 1j * poles[k]
        if abs(r11[k]) >= abs(r22[k]):
            m[0, k + 1] = np.sqrt(r11[k])
            m[n2 - 1, k + 1] = r12[k] / np.sqrt(r11[k])
        else:
            m[n2 - 1, k + 1] = np.sqrt(r22[k])
            m[0, k + 1] = r12[k] / np.sqrt(r22[k])
        m[k + 1, 0] = m[0, k + 1]
        m[k + 1, n2 - 1] = m[n2 - 1, k + 1]

    # polynomial parts -> port elements
    #   y11 = c0*s + j*M[0,0] + sum r11/(s-p)
    #   y22 = cL*s + j*M[L,L] + sum r22/(s-p)
    #   y12 =      j*M[0,L] + sum r12/(s-p)
    c0 = cl = 0.0
    m00 = mll = m0l = 0.0
    for q, which in ((q11, 1), (q22, 2), (q12, 3)):
        if len(q) == 2:                    # alpha*s + beta
            if which == 1:
                c0, m00 = float(np.real(q[0])), float(np.real(q[1] / 1j))
            elif which == 2:
                cl, mll = float(np.real(q[0])), float(np.real(q[1] / 1j))
            else:
                raise ValueError("y12 cannot have a linear term")
        elif len(q) == 1 and abs(q[0]) > 1e-12:
            if which == 1:
                m00 = float(np.real(q[0] / 1j))
            elif which == 2:
                mll = float(np.real(q[0] / 1j))
            else:
                m0l = float(np.real(q[0] / 1j))
    m[0, 0] = m00
    m[n2 - 1, n2 - 1] = mll
    m[0, n2 - 1] = m[n2 - 1, 0] = m0l
    return m, (c0, cl)


# ---------------------------------------------------------------------------
# 5. rotations / topology transforms
# ---------------------------------------------------------------------------

def _rot(m, i, j, theta):
    """Similarity transform in the (i,j) plane: M <- R M R^T (0-indexed).

    theta may be complex (MATLAB-style complex Givens rotation).
    """
    n2 = m.shape[0]
    r = np.eye(n2, dtype=complex)
    c, s = np.cos(theta), np.sin(theta)
    r[i, i] = c
    r[j, j] = c
    r[i, j] = -s
    r[j, i] = s
    return r @ m @ r.T


def to_folded(m_in: np.ndarray) -> np.ndarray:
    """Rotate the transversal matrix to the folded canonical form."""
    m = np.array(m_in, dtype=complex)
    n2 = m.shape[0]
    for i in range(1, n2 - 2):          # MATLAB i = 1 .. n2-3
        if i % 2 == 1:
            c = -1.0
            for j in range(1, n2 - 2 - i + 1):
                l = n2 - (i + 1) // 2 - j + 1
                nn = l - 1
                k = (i + 1) // 2
                theta = np.arctan(c * m[k - 1, l - 1] / m[k - 1, nn - 1])
                m = _rot(m, nn - 1, l - 1, theta)
        else:
            c = 1.0
            for j in range(1, n2 - 2 - i + 1):
                k = 3 + i // 2 + j - 2
                l = n2 - i // 2 + 1
                theta = np.arctan(c * m[k - 1, l - 1] / m[k, l - 1])
                m = _rot(m, k - 1, k, theta)
    return m


def to_arrow(m_in: np.ndarray) -> np.ndarray:
    """Rotate the transversal matrix to the arrow canonical form."""
    m = np.array(m_in, dtype=complex)
    n2 = m.shape[0]
    n = n2 - 2
    for i in range(1, n):                # MATLAB i = 1 .. N-1
        for j in range(1, n - i + 1):
            k = i                        # target element row (MATLAB k=i)
            a = n - j + 2                # MATLAB 'i' arg
            b = n + 1 - j                # MATLAB 'j' arg
            num, den = m[k - 1, a - 1], m[k - 1, b - 1]
            if abs(den) < 1e-300:        # guard: 0/0 -> no rotation
                theta = np.pi / 2 if abs(num) > 1e-300 else 0.0
            else:
                theta = np.arctan(num / den)
            m = _rot(m, a - 1, b - 1, theta)
    return m


def normalize_cm(m_in: np.ndarray, thr=1e-8) -> np.ndarray:
    """Take real part, make mainline couplings positive, zero tiny values."""
    m = np.real_if_close(np.array(m_in), tol=1000)
    m = np.real(m)
    n2 = m.shape[0]
    for i in range(n2 - 1):
        if m[i, i + 1] < 0:
            d = np.eye(n2)
            d[i + 1, i + 1] = -1.0
            m = d @ m @ d.T
    m[np.abs(m) < thr] = 0.0
    return m


# ---------------------------------------------------------------------------
# 6. response of a coupling matrix (normalized lowpass domain)
# ---------------------------------------------------------------------------

def cm_response(m: np.ndarray, omega, c_ports=(0.0, 0.0)):
    """S11/S21 of the N+2 coupling matrix at normalized frequencies.

    A = R + j*w*C + j*M with R = diag(1,0,...,0,1), C = diag(c0,1,...,1,cL)
    (same construction as the MATLAB reference analyseCM.m; the optional
    terminal capacitances c_ports appear in even-order prototypes).
    """
    omega = np.atleast_1d(np.asarray(omega, dtype=float))
    n2 = m.shape[0]
    g = np.zeros((n2, n2))            # 2-D! (1-D would broadcast over columns)
    g[0, 0] = g[-1, -1] = 1.0
    c = np.eye(n2, dtype=complex)
    c[0, 0] = complex(c_ports[0])
    c[-1, -1] = complex(c_ports[1])
    s11 = np.empty(omega.size, dtype=complex)
    s21 = np.empty(omega.size, dtype=complex)
    for k in range(omega.size):
        a = g + 1j * omega[k] * c + 1j * m
        ap = np.linalg.inv(a)
        s11[k] = -1.0 + 2.0 * ap[0, 0]
        s21[k] = 2.0 * ap[-1, 0]
    return s11, s21


def cm_response_batch(m: np.ndarray, omega, c_ports=(0.0, 0.0)):
    """Vectorized cm_response: stacked matrix inversion over all omegas."""
    w = np.asarray(omega, dtype=float)
    n2 = m.shape[0]
    g = np.zeros((n2, n2))
    g[0, 0] = g[-1, -1] = 1.0
    c = np.eye(n2)
    c[0, 0] = c_ports[0]
    c[-1, -1] = c_ports[1]
    a = g[None, :, :] + (1j * w)[:, None, None] * c[None, :, :] + 1j * m[None, :, :]
    ap = np.linalg.inv(a)
    s11 = -1.0 + 2.0 * ap[:, 0, 0]
    s21 = 2.0 * ap[:, -1, 0]
    return s11, s21


# ---------------------------------------------------------------------------
# 7. Levenberg-Marquardt (numeric Jacobian, numpy only)
# ---------------------------------------------------------------------------

def _lm(resid, p0, iters=200, ftol=1e-14):
    """Minimize ||resid(p)||^2 from p0. Returns (p, cost, iters_used)."""
    p = np.array(p0, dtype=float)
    r = resid(p)
    cost = float(r @ r)
    lam = 1e-3
    used = 0
    rel = 0.0
    for it in range(iters):
        used = it + 1
        k = p.size
        jac = np.empty((r.size, k))
        for kk in range(k):
            h = 1e-6 * max(1.0, abs(p[kk]))
            pp = p.copy()
            pp[kk] += h
            jac[:, kk] = (resid(pp) - r) / h
        grad = jac.T @ r
        jtj = jac.T @ jac
        improved = False
        for _ in range(14):                      # lambda backtracking
            a = jtj + lam * np.diag(np.maximum(np.diag(jtj), 1e-12))
            try:
                delta = np.linalg.solve(a, -grad)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            pn = p + delta
            rn = resid(pn)
            cn = float(rn @ rn)
            if cn < cost:
                rel = (cost - cn) / max(cost, 1e-300)
                p, r, cost = pn, rn, cn
                lam = max(lam * 0.25, 1e-12)
                improved = True
                break
            lam *= 8.0
        if not improved or cost < ftol or rel < 1e-12:
            break
    return p, cost, used


# ---------------------------------------------------------------------------
# 8. even-order full N+2 synthesis (-90 degree S21 phase convention)
# ---------------------------------------------------------------------------

def _sample_points(zeros, m_extra=12):
    """Normalized frequencies: in-band, out-of-band, exact zero positions.

    Out-of-band sampling is geometric near the band edge (S11 rolls off
    steeply just past |omega| = 1): the coarse legacy grid let the LM
    settle on aliased solutions that deviate between sample points (see
    _sample_points_sparse).  Port-bypass topologies can show the opposite
    preference - that is why synthesize_* retries on the sparse grid when
    the dense one does not converge.
    """
    pts = [np.linspace(-0.98, 0.98, 41),
           np.geomspace(1.02, 1.9, 16), np.linspace(1.9, 3.5, 8),
           -np.geomspace(1.02, 1.9, 16), np.linspace(-3.5, -1.9, 8)]
    for z in zeros:
        pts.append(np.array([float(np.real(z))]))
    return np.unique(np.concatenate(pts))


def _sample_points_sparse(zeros, m_extra=12):
    """Legacy coarse grid - different optimization landscape, used as a
    second attempt when the dense grid does not converge."""
    pts = [np.linspace(-0.98, 0.98, 33),
           np.linspace(1.04, 3.5, m_extra),
           np.linspace(-3.5, -1.04, m_extra)]
    for z in zeros:
        pts.append(np.array([float(np.real(z))]))
    return np.unique(np.concatenate(pts))


def _fold_free_indices(n2):
    """Mainline + resonator diagonals + both fold families (i+j = n2-1, n2)."""
    free = [(k, k + 1) for k in range(n2 - 1)]
    free += [(k, k) for k in range(1, n2 - 1)]
    for i in range(1, n2 - 1):
        for j in range(i + 2, n2 - 1):
            if i + j in (n2 - 1, n2):
                free.append((i, j))
    return free


# residual RMS above which a synthesized matrix is reported as not converged
WARN_RMS = 1e-6


def synthesize_even_n2(order, rl_db, zeros, seed=0, restarts=6,
                       iters=300, tol=1e-9):
    """Even-order prototype as a FULL (N+2) network, no port reactance.

    The classical equal-termination even-degree prototype requires a load
    reactance under the 0-degree S21 phase convention (y22 non-proper).
    Under the -90 degree convention (S21 -> -j*S21, equivalent admittance
    inverter ladder, cf. the phase-1 network model) an equal-termination
    N+2 realization with symmetric mainline exists.  |S21|, |S11| and the
    S11 phase are identical to the polynomials; S21 differs by a constant
    -90 degrees which is invisible in dB plots and group delay.

    m = 0: analytic (phase-1 Chebyshev ladder).
    m > 0: LM optimization over mainline + detuning + fold edges, tried
           on two sampling grids (dense near the band edge, then the
           coarse legacy grid - different landscapes, best kept).
    Returns (matrix, warnings).
    """
    zeros = [float(z) for z in zeros]
    n2 = order + 2

    if not zeros:
        # analytic: phase-1 Chebyshev ladder (verified to machine precision)
        from .coupling import FilterSpec, synthesize
        ripple = -10.0 * np.log10(1.0 - 10.0 ** (-rl_db / 10.0))
        spec = FilterSpec(order=order, ripple_db=ripple,
                          f0=1e9, bandwidth=1e8)
        ref = synthesize(spec)
        m = np.zeros((n2, n2))
        m[0, 1] = m[1, 0] = 1.0 / np.sqrt(0.1 * ref.qe1)
        m[n2 - 1, n2 - 2] = m[n2 - 2, n2 - 1] = 1.0 / np.sqrt(0.1 * ref.qe2)
        for i in range(1, order):
            m[i, i + 1] = m[i + 1, i] = ref.kappa[i - 1, i] / 0.1
        return m, []

    # m > 0: LM over mainline + detuning + fold edges (two grids)
    polys = generalized_polynomials(order, rl_db, zeros)
    free = _fold_free_indices(n2)
    n_main = n2 - 1

    # Seed with the analytic m = 0 ladder rather than a flat guess.  For a
    # folded realization the Chebyshev ladder mainline is already close to
    # the answer and the fold edges only have to grow from zero; a flat
    # 0.9 mainline start leaves the simplex stuck at a fixed ~1e-2 residual
    # for N >= 10 regardless of the zero positions.
    ladder, _ = synthesize_even_n2(order, rl_db, [])
    main0 = np.array([ladder[i, i + 1] for i in range(n2 - 1)])
    n_fold = len(free) - n_main

    # S21 is matched by MAGNITUDE on purpose.  A coupling matrix may carry
    # an arbitrary constant phase on S21 (-90 deg from this convention, plus
    # possibly 180 deg from the sqrt branch / mainline sign normalization);
    # it is invisible in dB and group delay, but fitting s21 as a COMPLEX
    # number makes the residual stall at ~1e-1 whenever the solution happens
    # to land on the other branch.  S11 is kept complex and pins the phase
    # (|S11|^2 + |S21|^2 = 1, so it also implies |S21|).
    n_res = 3                      # residual components per sample point

    def make_resid(omega, pl=None):
        pl = polys if pl is None else pl
        s21_t = np.abs(pl.s21(1j * omega))
        s11_t = pl.s11(1j * omega)
        base = np.zeros((n2, n2))

        def resid(p):
            m = base.copy()
            for (i, j), v in zip(free, p):
                m[i, j] = m[j, i] = v
            s11, s21 = cm_response_batch(m, omega)
            return np.concatenate([np.abs(s21) - s21_t,
                                   (s11 - s11_t).real, (s11 - s11_t).imag])
        return resid

    # ---- continuation: walk the zeros in from far away ------------------
    # A zero at |Omega| -> infinity is no zero at all, so parking them far
    # out turns the problem into the analytic ladder we already have.  Moving
    # them in over a few steps and seeding each step from the previous one
    # keeps the simplex on the right branch: a single flat start (or even six
    # random ones) converges to a fixed ~1e-2 residual for N >= 10 whatever
    # the zeros are, while this reaches 1e-12 in a couple of steps.
    FAR = 30.0
    n_steps = 4
    p_cur = np.concatenate([main0, np.zeros(n_fold)])
    for step in range(1, n_steps + 1):
        t = step / n_steps
        zc = [np.sign(z) * (abs(z) ** t * FAR ** (1.0 - t)) for z in zeros]
        pl = generalized_polynomials(order, rl_db, zc)
        om = _sample_points(zc)
        p_cur, cost, _ = _lm(make_resid(om, pl), p_cur, iters=iters)

    # polish: the last step stops on the relative-improvement criterion at
    # ~1e-9, which is already 170 dB down - but a tighter ftol usually buys
    # another few orders for free and keeps the reported RMS honest.
    om = _sample_points(zeros)
    p_pol, cost_pol, _ = _lm(make_resid(om), p_cur, iters=iters, ftol=1e-24)
    if cost_pol <= cost:
        p_cur, cost = p_pol, cost_pol

    best, best_cost, best_npts = p_cur, cost, om.size

    # ---- fallback: multistart over two sampling grids -------------------
    # only worth it when the result would actually be flagged; retrying to
    # chase 1e-9 down to 1e-12 costs 20-60 s and changes nothing on a dB plot
    if best_cost / (n_res * best_npts) >= WARN_RMS ** 2:
        for grid in (_sample_points, _sample_points_sparse):
            omega = grid(zeros)
            resid = make_resid(omega)
            rng = np.random.default_rng(seed)
            for attempt in range(max(1, restarts)):
                if attempt == 0:
                    p0 = p_cur
                else:
                    p0 = np.concatenate([
                        main0 * (1.0 + 0.25 * rng.standard_normal(n_main)),
                        0.35 * rng.standard_normal(n_fold)])
                p, cost, _ = _lm(resid, p0, iters=iters)
                if cost < best_cost:
                    best, best_cost, best_npts = p, cost, omega.size
                if best_cost / (n_res * omega.size) < tol ** 2:
                    break
            if best_cost / (n_res * best_npts) < tol ** 2:
                break

    rmse = float(np.sqrt(best_cost / (n_res * best_npts)))
    m = np.zeros((n2, n2))
    for (i, j), v in zip(free, best):
        m[i, j] = m[j, i] = v
    m[np.abs(m) < 1e-9] = 0.0
    warn = []
    if rmse > WARN_RMS:
        warn.append(f"偶数阶 N+2 优化未完全收敛（RMS = {rmse:.2e}）")
    return m, warn


# ---------------------------------------------------------------------------
# high-level synthesis
# ---------------------------------------------------------------------------

@dataclass
class GeneralSynthesis:
    order: int
    rl_db: float
    zeros: list
    polys: Polys
    matrix_transversal: np.ndarray
    matrix_folded: np.ndarray
    matrix_arrow: np.ndarray
    matrix: np.ndarray            # selected (normalized, real, cleaned)
    topology: str
    port_caps: tuple = (0.0, 0.0)
    warnings: list = field(default_factory=list)

    @property
    def n_active(self) -> int:
        """Number of active resonators in the returned matrix."""
        return self.matrix.shape[0] - 2

    def response(self, omega):
        """S11/S21 of the final (normalized, real) matrix."""
        return cm_response(self.matrix, omega, self.port_caps)


def synthesize_general(order: int, rl_db: float, zeros=(), topology="folded",
                       cleanup_thr=1e-8, even_mode="n2") -> GeneralSynthesis:
    """Full generalized Chebyshev -> coupling matrix synthesis.

    even_mode:
      "n2"         even orders return a FULL (N+2) equal-termination matrix
                   (-90 deg S21 phase convention, no port reactance) [default]
      "reactance"  even orders return the classical (N-1)+2 matrix plus
                   load-port shunt capacitance (0 deg convention)
    """
    if topology not in ("folded", "arrow", "direct"):
        raise ValueError("topology must be folded, arrow or direct")
    zeros = list(zeros)
    if topology == "direct" and zeros:
        raise ValueError("direct (tridiagonal) topology supports no "
                         "finite transmission zeros")

    warn = []
    if order % 2 == 0 and even_mode == "n2":
        m_n2, lm_warn = synthesize_even_n2(order, rl_db, zeros)
        if not lm_warn:
            m_f = m_n2
            m_a = to_arrow(m_n2)
            if topology == "arrow":
                m = normalize_cm(m_a, cleanup_thr)
            else:
                m = normalize_cm(m_f, cleanup_thr)
            return GeneralSynthesis(
                order, rl_db, zeros,
                generalized_polynomials(order, rl_db, zeros),
                m_n2, m_f, m_a, m, topology, (0.0, 0.0), [])
        # LM did not fully converge -> fall through to reactance mode
        warn.extend(lm_warn)
        warn.append("已回退到端口电抗 (N−1)+2 形式")

    polys = generalized_polynomials(order, rl_db, zeros)
    yd, y11n, y12n, y22n = epf_to_y(polys)
    m_t, port_caps = y_to_transversal(yd, y11n, y12n, y22n, order)
    m_f = to_folded(m_t)
    m_a = to_arrow(m_t)

    if topology == "folded":
        m = normalize_cm(m_f, cleanup_thr)
    elif topology == "arrow":
        m = normalize_cm(m_a, cleanup_thr)
    else:
        m = normalize_cm(m_f, cleanup_thr)

    if np.max(np.abs(np.imag(m_f))) > 1e-6:
        warn.append("folded matrix has non-negligible imaginary part")
    if abs(port_caps[0]) > 1e-9 or abs(port_caps[1]) > 1e-9:
        warn.append(f"偶数阶原型（端口电抗模式）：端口并联电容 "
                    f"C_source = {port_caps[0]:.4f}, "
                    f"C_load = {port_caps[1]:.4f}（已包含在响应计算中）")
        warn.append(f"矩阵为 (N−1)+2 网络：{order - 1} 个活跃谐振器，"
                    f"{order} 次响应由端口电抗补足")

    return GeneralSynthesis(order, rl_db, zeros, polys, m_t, m_f, m_a,
                            m, topology, port_caps, warn)
