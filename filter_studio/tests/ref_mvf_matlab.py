"""Line-by-line transliteration of MVF_Version2-main/MVF_main.m.

This exists for one purpose: to produce what MATLAB produces, so the port in
filtersyn/hfss/mvf.py can be diffed against it numerically.  Everything here
follows the m file, including its quirks - the initial poles, the argmin window
selection, the convergence test, lsqminnorm, and the fact that the coefficients
come straight out of the last SK pass with no extra refit.

Imported by tests/test_mvf.py to pin the port to MATLAB's behaviour.
"""
import numpy as np

MVF_S2P = "C:/Users/arisp/Downloads/MVF_Version2-main/CF12316BW36N8TZ4.s2p"
MVF_N, MVF_NZ = 8, 4
MVF_CF, MVF_BW = 12316e6, 36e6


# ------------------------------------------------------------------ helpers
def sto_y(z0, s11, s12, s22):
    """StoY.m, verbatim (S21 := S12)."""
    s21 = s12
    den = (z0 + s11 * z0) * (z0 + s22 * z0) - s12 * s21 * z0 * z0
    y11 = ((1 - s11) * (z0 + s22 * z0) + s21 * s12 * z0) / den
    y12 = -2 * s12 * z0 / den
    y22 = ((1 - s22) * (z0 + s11 * z0) + s21 * s12 * z0) / den
    return y11, y12, y22


def to_folded_cm(n, m):
    """to_foldedCM.m, verbatim."""
    n = n + 2
    m = np.array(m, complex)
    for i in range(1, n - 3 + 1):
        if i % 2 == 1:
            c = -1
            for j in range(1, n - 3 + 1 - i + 1):
                l = n - (i + 1) // 2 - j + 1
                nn = l - 1
                k = (i + 1) // 2
                mm = k
                theta = np.arctan(c * m[k - 1, l - 1] / m[mm - 1, nn - 1])
                r = np.eye(n, dtype=complex)
                r[nn - 1, nn - 1] = np.cos(theta)
                r[l - 1, l - 1] = r[nn - 1, nn - 1]
                r[nn - 1, l - 1] = -np.sin(theta)
                r[l - 1, nn - 1] = -r[nn - 1, l - 1]
                m = r @ m @ r.T
        else:
            c = 1
            for j in range(1, n - 3 + 1 - i + 1):
                k = 3 + i // 2 + j - 2
                mm = k + 1
                l = n - i // 2 + 1
                nn = l
                theta = np.arctan(c * m[k - 1, l - 1] / m[mm - 1, nn - 1])
                r = np.eye(n, dtype=complex)
                r[k - 1, k - 1] = np.cos(theta)
                r[mm - 1, mm - 1] = r[k - 1, k - 1]
                r[k - 1, mm - 1] = -np.sin(theta)
                r[mm - 1, k - 1] = -r[k - 1, mm - 1]
                m = r @ m @ r.T
    return m


def analyse_cm(n, f_hz, m, cf, fbw):
    """analyseCM.m, verbatim."""
    n2 = n + 2
    r = np.zeros((n2, n2))
    r[0, 0] = 1.0
    r[n2 - 1, n2 - 1] = 1.0
    w = np.eye(n2)
    w[0, 0] = 0.0
    w[n2 - 1, n2 - 1] = 0.0
    f_hz = np.asarray(f_hz, float).ravel()
    s11 = np.empty(f_hz.size, complex)
    s21 = np.empty(f_hz.size, complex)
    for k in range(f_hz.size):
        wp = (f_hz[k] / cf - cf / f_hz[k]) / fbw * 1j
        a = r + w * wp + 1j * m
        ap = np.linalg.inv(a)
        s21[k] = 2 * ap[n2 - 1, 0]
        s11[k] = -1 + 2 * ap[0, 0]
    return s11, s21


def deembed_2p(f_hz, s11, s12, s22, n, cf, bw, x_iter=18,
               ak_lim_db=-60.0, cp_lim_db=-60.0, m_extra=3, line=2.0):
    """De_Embedding_2p.m, verbatim."""
    fbw = bw / cf
    f_hz = np.asarray(f_hz, float).ravel()
    w_low = (f_hz / cf - cf / f_hz) / fbw
    s_low = 1j * w_low
    n_s = f_hz.size
    out = []
    for sxx in (np.asarray(s11, complex).ravel(), np.asarray(s22, complex).ravel()):
        n_p = n + m_extra
        ak = np.empty(n_p, complex)
        for i in range(n_p):
            r = -3 + 5.3 / (n_p - 1) * i
            ak[i] = -0.01 * abs(r) + r * 1j
        tmp_ak = ak.copy()
        res = d0 = None
        for it in range(x_iter):
            a2 = np.empty((n_s, n_p), complex)
            for i in range(n_p):
                a2[:, i] = 1.0 / (s_low - ak[i])
            a1 = np.hstack([a2, np.ones((n_s, 1), complex)])
            left = np.hstack([a1, -(sxx[:, None] * a2)])
            call, *_ = np.linalg.lstsq(left, sxx, rcond=None)
            res = call[0:n_p]
            d0 = call[n_p]
            cp = call[n_p + 1:]
            a = np.diag(ak)
            b = np.ones((n_p, 1))
            ak = np.linalg.eigvals(a - b @ cp.reshape(1, -1))
            err = float(np.sum(np.abs(ak - tmp_ak)))
            ak_db = 10 * np.log10(max(err, 1e-300))
            cp_db = float(np.max(10 * np.log10(np.maximum(np.abs(cp), 1e-300))))
            if ak_db < ak_lim_db and cp_db < cp_lim_db:
                break
            tmp_ak = ak.copy()
        zeros = np.linalg.eigvals(np.diag(ak) - np.ones((n_p, 1))
                                  @ (res / d0).reshape(1, -1))
        zk = np.array([z for z in zeros if abs(z) >= line], complex)
        pk = np.array([p for p in ak if abs(p) >= line], complex)
        if zk.size == 0 and pk.size == 0:
            alfa = np.ones(n_s, complex)
        else:
            num = np.poly(zk) if zk.size else np.array([1.0])
            den = np.poly(pk) if pk.size else np.array([1.0])
            alfa = d0 * np.polyval(num, s_low) / np.polyval(den, s_low)
        out.append(alfa)

    a1, a2 = out
    p1 = np.unwrap(np.angle(a1))
    p2 = np.unwrap(np.angle(a2))
    new11 = s11 / np.abs(a1) * np.exp(-1j * p1)
    new22 = s22 / np.abs(a2) * np.exp(-1j * p2)
    new12 = (s12 / np.sqrt(np.abs(a1)) / np.sqrt(np.abs(a2))
             * np.exp(-1j * (p1 * 0.5 + p2 * 0.5)))
    return new11, new12, new22


# ------------------------------------------------------------------ the port
def mvf_main(f_hz, s11, s12, s22, n=8, nz=4, cf=12316e6, bw=36e6,
             w1=-6.0, w2=6.0, x_iter=18, ak_lim_db=-120.0, cp_lim_db=-120.0,
             weight=True, deembed=None):
    """MVF_main.m lines 30-240, verbatim in spirit."""
    fbw = bw / cf
    f_hz = np.asarray(f_hz, float).ravel()
    w_low = (f_hz / cf - cf / f_hz) / fbw
    s_low = 1j * w_low

    if deembed is not None:
        s11, s12, s22 = deembed

    i1 = int(np.argmin(np.abs(w_low - w1)))
    i2 = int(np.argmin(np.abs(w_low - w2)))
    if i2 < i1:
        i1, i2 = i2, i1
    sl = slice(i1, i2 + 1)                      # MATLAB: S11(i1:i2)
    f_band = f_hz[sl]
    s_low = s_low[sl]
    ns = f_band.size
    a11, a12, a22 = s11[sl], s12[sl], s22[sl]

    # StoY, Z0 = 1
    y11 = np.empty(ns, complex)
    y12 = np.empty(ns, complex)
    y22 = np.empty(ns, complex)
    for k in range(ns):
        y11[k], y12[k], y22[k] = sto_y(1.0, a11[k], a12[k], a22[k])

    # initial poles
    ak = np.empty(n, complex)
    for i in range(n):
        r = -1 + 2.1 / (n - 1) * i
        ak[i] = -0.01 * abs(r) + r * 1j

    m_y12 = np.diag(y12)
    w12 = np.diag(1.0 / np.abs(y12) ** 0.5) if weight else np.eye(ns)
    tmp_ak = ak.copy()
    c11 = c12 = c22 = None
    cp = np.zeros(n, complex)
    used = x_iter
    for it in range(1, x_iter + 1):
        a2 = np.empty((ns, n), complex)
        a_den = np.ones(ns, complex)
        for i in range(n):
            a2[:, i] = 1.0 / (s_low - ak[i])
            a_den = a2[:, i] * a_den
        a3 = np.empty((ns, nz + 1), complex)
        for i in range(nz + 1):
            a3[:, i] = (s_low ** i) * a_den
        a1 = np.hstack([a2, np.ones((ns, 1), complex)])

        z_n1 = np.zeros((ns, n + 1))
        z_nz = np.zeros((ns, nz + 1))
        left = np.block([
            [a1,        z_nz,          z_n1,        -np.diag(y11) @ a2],
            [z_n1,      w12 @ a3,      z_n1,        -w12 @ m_y12 @ a2],
            [z_n1,      z_nz,          a1,          -np.diag(y22) @ a2],
        ]).astype(complex)
        right = np.concatenate([y11, w12 @ y12, y22])
        call, *_ = np.linalg.lstsq(left, right, rcond=None)   # ~ lsqminnorm

        c11 = call[0:n + 1]
        c12 = call[n + 1:n + 1 + nz + 1]
        c22 = call[n + 1 + nz + 1:2 * (n + 1) + nz + 1]
        cp = call[2 * (n + 1) + nz + 1:]

        a = np.diag(ak)
        b = np.ones((n, 1))
        ak = np.linalg.eigvals(a - b @ cp.reshape(1, -1))
        err_ctl = float(np.sum(np.abs(ak - tmp_ak)))
        ak_db = 10 * np.log10(max(err_ctl, 1e-300))
        cp_db = float(np.max(10 * np.log10(np.maximum(np.abs(cp), 1e-300))))
        used = it
        if ak_db < ak_lim_db and cp_db < cp_lim_db:
            break
        tmp_ak = ak.copy()

    # residues of Y12 at the poles
    r12 = np.empty(n, complex)
    for i in range(n):
        trans2 = np.empty(n - 1, complex)
        for j in range(1, n):
            flag = 1 if j >= i + 1 else 0     # MATLAB index1 (1-based) vs index
            trans2[j - 1] = ak[i] - ak[j - 1 + flag]
        r12[i] = np.polyval(c12[::-1], ak[i]) / np.prod(trans2)

    tz = np.roots(c12[::-1]) if nz > 0 else np.array([], complex)

    # transversal coupling matrix
    n2 = n + 2
    m = np.zeros((n2, n2), complex)
    for i in range(n):
        m[i + 1, i + 1] = 1j * ak[i]
        if abs(c11[i]) >= abs(c22[i]):
            m[0, i + 1] = np.sqrt(c11[i])
            m[n2 - 1, i + 1] = r12[i] / np.sqrt(c11[i])
        elif abs(c11[i]) < abs(c22[i]):
            m[n2 - 1, i + 1] = np.sqrt(c22[i])
            m[0, i + 1] = r12[i] / np.sqrt(c22[i])
        m[i + 1, 0] = m[0, i + 1]
        m[i + 1, n2 - 1] = m[n2 - 1, i + 1]
    k11 = c11[n]
    k22 = c22[n]
    m[0, 0] = k11 / 1j
    m[n2 - 1, n2 - 1] = k22 / 1j

    folded = to_folded_cm(n, m)
    return {
        "ak": ak, "c11": c11, "c12": c12, "c22": c22, "cp": cp,
        "r12": r12, "tz": tz, "transversal": m, "folded": folded,
        "f_band": f_band, "s_low": s_low, "iters": used,
        "y11": y11, "y12": y12, "y22": y22,
        "a1": a1, "a3": a3, "a2": a2, "k11": k11, "k22": k22,
    }


def response(n, folded, f_hz, cf, fbw):
    return analyse_cm(n, f_hz, folded, cf, fbw)
