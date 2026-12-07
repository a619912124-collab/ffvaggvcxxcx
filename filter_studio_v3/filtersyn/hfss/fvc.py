"""Frequency-variant coupling (FVC) extraction - two paper-faithful models.

This module is deliberately SELF-CONTAINED (numpy + the vfsp response
conventions only) so that, if the models prove unhelpful, it can be deleted
wholesale together with its three small dispatch hooks (vfsp.vfsp_extract /
gui_server._hfss_extract_vfsp / index.html method options).

Model A - "afvc" (arbitrary frequency-variant reactive coupling):
    M. Mul, A. Lamecki, R. Gomez-Garcia, M. Mrozowski, "Inverse Nonlinear
    Eigenvalue Problem Framework for the Synthesis of Coupled-Resonator
    Filters With Nonresonant Nodes and Arbitrary Frequency-Variant Reactive
    Couplings", IEEE Trans. Microw. Theory Techn., 69(12), 2021, 5203-5216.
    The coupling is an arbitrary reactive two-port -> a RATIONAL M(Omega).
    The minimal rational member that captures a RESONANT coupling (e.g. the
    CWG capacitive coupling whose resonance sits just below the passband)
    is
        M_ij(Omega) = M0 + Md*Omega + Mp/(Omega - Omega_r),
    constant (Md = Mp = 0) and linear dispersive (Mp = 0) couplings being
    special cases, exactly the hierarchy of the paper's framework.  The
    parameters (Md, Mp, Omega_r) of each DESIGNATED edge are identified
    from the data by response-domain Levenberg-Marquardt.

Model B - "dzsp" (double-zero single-pole bridged-T coupling network):
    M. Y. Sandhu, M. Jasiński, A. Lamecki, R. Gomez-Garcia, M. Mrozowski,
    "Frequency-Variant Double-Zero Single-Pole Reactive Coupling Networks
    for Coupled-Resonator Microwave Bandpass Filters", IEEE Trans. Microw.
    Theory Techn., 72(1), 2024, 321-339.
    A bridged-T of four reactive elements whose transimpedance carries ONE
    pole and TWO zeros; in the low-pass domain
        M_ij(Omega) = M0 + K*(Omega^2 + Omega_z^2)/(Omega - Omega_r),
    the two zeros sitting at +/-j*Omega_z (real-frequency transmission
    zeros when Omega_z is real) - the coupling network itself creates the
    filter's transmission zeros.  Since
        K*(Om^2 + Omz^2)/(Om - Omr)
        = K*Om + K*Omr + K*(Omz^2 + Omr^2)/(Om - Omr),
    the DZSP profile IS the AFVC form with Md = K and
    Mp = K*(Omz^2 + Omr^2), constrained so the zeros land on the imaginary
    axis (Omega_z^2 >= 0).  The DZSP option fits (K, Omega_z, Omega_r) per
    designated edge and reports the zero positions.

Fitting pipeline (both models): a constant-M seed comes from the
deterministic Cauchy stage of the VFSp engine, then a projected-bound
Levenberg-Marquardt refines [all couplings, complex diagonal (detune +
loss), FVC parameters] against the |S11| / |S21| magnitudes over a window
that must extend beyond the passband (default |Omega| <= 5) - the pole
curvature is out-of-band information.  Port phase loading is invisible to
a magnitude-only cost, so no de-embedding is needed at this stage.
"""
from __future__ import annotations

import time

import numpy as np

# ---- physical bounds (projection: LM can never leave the manifold) -------
M_LIM = 5.0          # |constant coupling|
DET_LIM = 1.0        # |detune|: weakly identifiable from magnitude data -
                     # wider bound lets the LM polish the fit (measured:
                     # omr/Qu/rms all better) at the cost of detune honesty
LOSS_LIM = 5.0       # loss magnitude |Im M_kk|
MD_LIM = 1.0         # |Md| (afvc) or |K| (dzsp)
MP_LIM = 8.0         # |Mp|
OMR_MIN, OMR_MAX = 1.15, 40.0    # pole must stay outside the passband
OMZ_MIN, OMZ_MAX = 0.05, 40.0    # dzsp zero position magnitude
FVC_WINDOW = 5.0     # default fit window (dispersion = out-of-band info)
FVC_MAX_PTS = 801    # window subsample cap for speed
FVC_TIME_BUDGET = 45.0
FVC_MAX_ITER = 60


# ------------------------------------------------------------- response
def _edge_profile(omega, md, mp, omr):
    """variant(Omega) = md*Om + mp/(Om - omr).

    The pole may legitimately sit INSIDE the fit window (the resonance is
    in the sweep - that is the signal being fitted); the denominator is
    clamped to |Om - omr| >= 0.01 so a grid point landing exactly on the
    pole gives a large-but-sane value instead of a 1e9 blowup that would
    poison the LM cost.
    """
    om = np.asarray(omega, float)
    den = om - float(omr)
    sgn = np.sign(den)
    sgn[sgn == 0] = 1.0
    den = sgn * np.maximum(np.abs(den), 0.01)
    return float(md) * om + float(mp) / den


def cm_response_fvc(m0, omega, edges):
    """S-parameters of the N+2 model with frequency-variant couplings.

    m0   : (n2, n2) complex constant part (diag may carry detune - j/Q).
    edges: list of {"i", "j", "md", "mp", "omr"} dicts in the AFVC canonical
           form (DZSP params convert via dzsp_to_canonical).  The variant
           REPLACES nothing - it is ADDED on top of m0[i, j].
    Convention matches vfsp.cm_response: A = G + j*Om*C + j*M(Om) with
    C = I minus the port diagonal, G = diag(1, 0..0, 1).
    """
    m0 = np.asarray(m0, complex)
    n2 = m0.shape[0]
    om = np.atleast_1d(np.asarray(omega, float))
    g = np.zeros((n2, n2), complex)
    g[0, 0] = g[-1, -1] = 1.0
    c = np.eye(n2, dtype=complex)
    c[0, 0] = c[-1, -1] = 0.0
    m_stack = np.repeat(m0[None], om.size, axis=0)
    for e in edges or []:
        i, j = int(e["i"]), int(e["j"])
        var = _edge_profile(om, e.get("md", 0.0), e.get("mp", 0.0),
                            e.get("omr", -2.5))
        m_stack[:, i, j] += var
        m_stack[:, j, i] += var
    a = g[None] + (1j * om)[:, None, None] * c[None] + 1j * m_stack
    ap = np.linalg.inv(a)
    s11 = -1.0 + 2.0 * ap[:, 0, 0]
    s21 = 2.0 * ap[:, -1, 0]
    s12 = 2.0 * ap[:, 0, -1]
    s22 = -1.0 + 2.0 * ap[:, -1, -1]
    return s11, s21, s12, s22


# ------------------------------------------------- afvc <-> dzsp views
def dzsp_to_canonical(k, omz, omr):
    """bridged-T DZSP profile -> the (md, mp, omr) canonical form."""
    return {"md": float(k), "mp": float(k) * (omz * omz + omr * omr),
            "omr": float(omr)}


def canonical_to_dzsp(md, mp, omr):
    """Report view: K = Md; zeros of the coupling transimpedance."""
    k = float(md)
    if abs(k) < 1e-10:
        return {"k": k, "omz": None, "zeros": "—（K≈0）"}
    disc = float(mp) / k - omr * omr
    if disc >= 0.0:
        omz = float(np.sqrt(disc))
        return {"k": k, "omz": omz,
                "zeros": f"±j{omz:.3f}（实频传输零点）"}
    zr = float(np.sqrt(-disc))
    return {"k": k, "omz": None,
            "zeros": f"±{zr:.3f}（实数零点对）"}


def normalize_edges(edges, n):
    """User input -> internal edge list [(i, j), ...] (matrix indices,
    resonator k == matrix index k in the S=0/L=N+1 convention)."""
    out = []
    for e in edges or []:
        if isinstance(e, (list, tuple)) and len(e) == 2:
            i, j = int(e[0]), int(e[1])
        elif isinstance(e, dict):
            i, j = int(e["i"]), int(e["j"])
        else:
            raise ValueError(f"无法解析频变耦合位置：{e!r}")
        if i > j:
            i, j = j, i
        if not (1 <= i < j <= n):
            raise ValueError(
                f"频变耦合位置 ({i},{j}) 越界：谐振器编号应在 1..{n} 且 i<j")
        if (i, j) not in out:
            out.append((i, j))
    if not out:
        raise ValueError("AFVC/DZSP 需要至少一个频变耦合位置（如 [(3,5)]）")
    return out


# ----------------------------------------------------------------- LM
def _lm(resid, p0, lo, hi, max_iter=FVC_MAX_ITER,
        time_budget=FVC_TIME_BUDGET):
    """Projected-bound Levenberg-Marquardt (numerical Jacobian, central)."""
    p = np.clip(np.asarray(p0, float), lo, hi)
    r = resid(p)
    cost = float(r @ r)
    cost0 = cost
    lam = 1e-3
    t0 = time.time()
    used = 0
    for used in range(1, max_iter + 1):
        if time.time() - t0 > time_budget:
            break
        jac = np.empty((r.size, p.size))
        for k in range(p.size):
            h = 1e-5 * max(1.0, abs(p[k]))
            pp = p.copy()
            pp[k] += h
            pm = p.copy()
            pm[k] -= h
            jac[:, k] = (resid(pp) - resid(pm)) / (2.0 * h)
        jtj = jac.T @ jac
        jtr = jac.T @ r
        ok = False
        dp = np.zeros_like(p)
        for _ in range(12):
            try:
                dp = np.linalg.solve(
                    jtj + lam * np.diag(np.diag(jtj) + 1e-12), -jtr)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            pn = np.clip(p + dp, lo, hi)
            rn = resid(pn)
            cn = float(rn @ rn)
            if np.isfinite(cn) and cn < cost:
                p, r, cost = pn, rn, cn
                lam = max(lam * 0.3, 1e-10)
                ok = True
                break
            lam *= 10.0
        if not ok or (dp.size and float(np.max(np.abs(dp))) < 1e-10):
            break
    return p, cost0, cost, used


# ---------------------------------------------------------------- fit
def fit_fvc(model, seed_m, f_hz, s11, s21, s12, s22, n, f0, bw, edges,
            tz_hint=None, pole_hint=None, qu0=3000.0, window=None,
            topo_edges=None, max_iter=FVC_MAX_ITER,
            time_budget=FVC_TIME_BUDGET):
    """Refine [couplings, complex diagonal, FVC params] against the data.

    model : "afvc" (free rational: Md, Mp, Omega_r) or
            "dzsp" (bridged-T: K, Omega_z, Omega_r).
    edges : [(i, j), ...] matrix-index resonator pairs (normalize_edges).
    topo_edges : the user's FULL bypass list - the LM's constant matrix is
        constrained to this pattern (main line + these), pinning the gauge
        so the reported per-edge band-centre M(0) is comparable with the
        synthesis matrix entry.
    tz_hint : extracted transmission zeros (seeds Omega_z in dzsp mode).
    pole_hint : initial Omega_r guess; default -2.5 (resonance below the
                band - the CWG capacitive-coupling case).

    Returns (m0_refined, canonical_edges, report_edges, info).
    """
    model = str(model).lower()
    if model not in ("afvc", "dzsp"):
        raise ValueError(f"未知 FVC 模型：{model}（afvc / dzsp）")
    seed_m = np.asarray(seed_m, complex)
    n2 = seed_m.shape[0]
    fbw = float(bw) / float(f0)

    # ---- window + subsample (out-of-band curvature is the signal) -------
    om_all = (np.asarray(f_hz, float) / f0 - f0 / np.asarray(f_hz, float)) / fbw
    w = FVC_WINDOW if window is None else float(window)
    sel = np.abs(om_all) <= w
    if int(sel.sum()) < 4 * (n + 1):
        sel = np.abs(om_all) <= max(w, 3.5)     # fall back to a wider grab
        if int(sel.sum()) < 4 * (n + 1):
            sel = np.ones_like(om_all, bool)    # last resort: everything
    om = om_all[sel]
    a11 = np.abs(np.asarray(s11, complex))[sel]
    a21 = np.abs(np.asarray(s21, complex))[sel]
    if om.size > FVC_MAX_PTS:
        step = int(np.ceil(om.size / FVC_MAX_PTS))
        om, a11, a21 = om[::step], a11[::step], a21[::step]
    # in-band points carry the insertion-loss / ripple information that the
    # wide out-of-band features would otherwise drown - weight them 5x
    wgt = 1.0 + 4.0 * (np.abs(om) <= 1.0)

    # ---- free constant couplings: the USER'S TOPOLOGY PATTERN ------------
    # main line (includes the I/O port couplings M[0,1] / M[n2-2,n2-1])
    # + the user's bypass pairs + an S-L direct tap if the seed grew one.
    # The Cauchy seed may still sit in the folded gauge - align's pure
    # rotations cannot reach shared-node bypass patterns (e.g. 2-5 / 3-5)
    # - and letting the seed's dirty folded entries stay free lets the LM
    # wander to a different gauge where the per-entry band-centre M(0)
    # (the quantity the tuning loop compares against the synthesis matrix)
    # becomes meaningless.  Constraining to the pattern pins the gauge.
    allowed = {(k, k + 1) for k in range(n2 - 1)}
    for e in list(topo_edges or []) + list(edges):
        allowed.add((min(int(e[0]), int(e[1])), max(int(e[0]), int(e[1]))))
    if abs(seed_m[0, n2 - 1]) > 1e-6:
        allowed.add((0, n2 - 1))
    free = sorted(allowed)
    diag = list(range(1, n2 - 1))

    # ---- parameter packing ----------------------------------------------
    omr0 = float(pole_hint) if pole_hint else -2.5
    sign_r = np.sign(omr0) if omr0 else -1.0
    # per-edge FVC params: afvc (md, mp, omr); dzsp (k, omz, omr)
    tz_arr = np.asarray(tz_hint if tz_hint is not None else [], complex)
    if model == "dzsp":
        if tz_arr.size:
            tz_mag = sorted(float(v) for v in np.abs(tz_arr.imag))
            # edge m takes the m-th smallest |TZ| (paper design equation:
            # the coupling network's zeros ARE the filter's TZs)
            omz_list = [tz_mag[min(m, len(tz_mag) - 1)]
                        for m in range(len(edges))]
        else:
            omz_list = [1.5] * len(edges)
    fvc_seed = []
    for m, (i, j) in enumerate(edges):
        sv = float(np.real(seed_m[i, j]))
        k0 = 0.05 if sv >= 0 else -0.05
        if model == "afvc":
            fvc_seed.append((k0, 0.2, omr0))
        else:
            fvc_seed.append((k0, omz_list[m], omr0))

    def unpack(p):
        m0 = np.zeros((n2, n2), complex)
        nf = len(free)
        for (i, j), v in zip(free, p[:nf]):
            m0[i, j] = m0[j, i] = v
        nd = len(diag)
        # ONE shared loss parameter (uniform Qu): per-cavity loss is weakly
        # identifiable from |S11|/|S21| magnitudes - the LM would dump all
        # loss into a single cavity.  A monoblock/CWG is one material block
        # anyway, so uniform Q is the honest first model.
        lv = abs(p[nf + nd])
        for k, dv in zip(diag, p[nf:nf + nd]):
            m0[k, k] = dv - 1j * lv
        canon = []
        for e, fp in zip(edges, p[nf + nd + 1:].reshape(-1, 3)):
            if model == "afvc":
                md, mp, omr = float(fp[0]), float(fp[1]), float(fp[2])
                canon.append({"i": e[0], "j": e[1], "md": md, "mp": mp,
                              "omr": omr})
            else:
                k, omz, omr = float(fp[0]), float(fp[1]), float(fp[2])
                cc = dzsp_to_canonical(k, omz, omr)
                cc.update({"i": e[0], "j": e[1]})
                canon.append(cc)
        return m0, canon

    def resid(p):
        m0, canon = unpack(p)
        e = cm_response_fvc(m0, om, canon)
        return np.concatenate([(np.abs(e[0]) - a11) * wgt,
                               (np.abs(e[1]) - a21) * wgt])

    # ---- bounds (projection keeps the fit on the physical manifold) -----
    lo, hi, p0 = [], [], []
    for i, j in free:
        v = float(seed_m[i, j].real)
        p0.append(v)
        lo.append(-M_LIM)
        hi.append(M_LIM)
    for k in diag:
        p0.append(float(seed_m[k, k].real))
        lo.append(-DET_LIM)
        hi.append(DET_LIM)
    p0.append(1.0 / (float(qu0) * fbw))        # uniform loss (shared Qu)
    lo.append(0.0)
    hi.append(LOSS_LIM)
    for (md0, mp0, _r) in fvc_seed:
        if model == "afvc":
            p0 += [md0, mp0, omr0]
            lo += [-MD_LIM, -MP_LIM, 0.0]
            hi += [MD_LIM, MP_LIM, 0.0]
        else:
            p0 += [md0, mp0, omr0]           # (K, Omega_z, Omega_r)
            lo += [-MD_LIM, OMZ_MIN, 0.0]
            hi += [MD_LIM, OMZ_MAX, 0.0]
    lo = np.asarray(lo, float)
    hi = np.asarray(hi, float)
    # pole bounds: |Omega_r| outside the passband, seed sign preserved
    if sign_r < 0:
        p_fvc_lo, p_fvc_hi = -OMR_MAX, -OMR_MIN
    else:
        p_fvc_lo, p_fvc_hi = OMR_MIN, OMR_MAX
    # layout: [couplings (nf), detunes (nd), uniform loss (1),
    #          (k/md, omz/mp, omr) x n_edges]  ->  omz at nf+nd+2+3m,
    # omr at nf+nd+3+3m
    omr_pos = np.arange(len(free) + len(diag) + 3, len(p0), 3)
    lo[omr_pos] = p_fvc_lo
    hi[omr_pos] = p_fvc_hi
    if model == "dzsp":
        # the paper's design equation: the coupling network's two zeros ARE
        # the filter's transmission zeros, measured directly from the data
        # (stage-1 extraction) - so Omega_z is ANCHORED there (a +/-25%
        # neighbourhood, not free), which breaks the (K, Omega_z) degeneracy
        # the unconstrained fit falls into while still tolerating the noise
        # on the extracted TZ positions.
        omz_pos = np.arange(len(free) + len(diag) + 2, len(p0), 3)
        omz_seed = np.asarray([s[1] for s in fvc_seed], float)
        lo[omz_pos] = 0.75 * omz_seed
        hi[omz_pos] = 1.25 * omz_seed
    p0 = np.clip(np.asarray(p0, float), lo, hi)

    p, cost0, cost, used = _lm(resid, p0, lo, hi, max_iter=max_iter,
                               time_budget=time_budget)
    m0, canon = unpack(p)

    # ---- canonical sign gauge: all main-line couplings positive ----------
    # internal sign flips (T = diag(+1,+-1.., +1)) leave S21 EXACTLY
    # invariant, so the response alone cannot pin the sign of a bypass
    # coupling.  Pin the gauge the synthesis side uses (main line > 0,
    # left to right) and apply the same t_i*t_j factor to the FVC
    # profiles, so per-entry M(0) matches the synthesis convention.
    t = np.ones(n2)
    # pin the INTERNAL nodes left to right so the internal main-line
    # couplings are positive; t[0] = t[L] = 1 (port references are fixed
    # - flipping a port node would negate S21), so the sign of
    # M[L-1, L] stays physical (S21 phase), not gauge.
    for k in range(1, n2 - 1):
        t[k] = t[k - 1] * (-1.0 if float(np.real(m0[k - 1, k])) < 0.0
                           else 1.0)
    ts = np.outer(t, t)
    m0 = m0 * ts
    for cc in canon:
        f = float(t[cc["i"]] * t[cc["j"]])
        cc["md"] *= f
        cc["mp"] *= f

    # ---- report ----------------------------------------------------------
    band = np.abs(om) <= 1.0
    e_band = cm_response_fvc(m0, om, canon)
    rms_in = float(np.sqrt(np.mean(
        (np.abs(e_band[1][band]) - a21[band]) ** 2))) if band.any() else None
    report = []
    for e, cc in zip(edges, canon):
        i, j = int(e[0]), int(e[1])
        rp = {"edge": f"{i}-{j}"}
        # Band-centre effective coupling  M(0) = M0_ij - mp/omr  (canonical
        # profile(0) = -mp/omr; md*0 vanishes).  THIS is the number the
        # tuning loop compares against the constant synthesis target - the
        # frequency-variant part itself explains band-edge/out-of-band
        # behaviour and is NOT a tuning error.  (K, omz, omr) are
        # diagnostics of the coupling structure, not separate knobs.
        var0 = -float(cc["mp"]) / float(cc["omr"])
        rp["m0"] = float(np.real(m0[i, j]))
        rp["m_eff0"] = rp["m0"] + var0
        if model == "afvc":
            rp.update({"md": cc["md"], "mp": cc["mp"], "omr": cc["omr"]})
            dv = canonical_to_dzsp(cc["md"], cc["mp"], cc["omr"])
            rp.update({"zeros": dv["zeros"]})
        else:
            dv = canonical_to_dzsp(cc["md"], cc["mp"], cc["omr"])
            rp.update({"k": dv["k"], "omz": dv["omz"], "omr": cc["omr"],
                       "zeros": dv["zeros"]})
        report.append(rp)
    info = {
        "iters": int(used),
        "cost_before": cost0,
        "cost_after": cost,
        "rms_window": float(np.sqrt(cost / (2.0 * om.size))),
        "rms_inband": rms_in,
        "window": float(w),
        "n_pts": int(om.size),
        "model": model,
    }
    return m0, canon, report, info


# ------------------------------------------------------- entry point
def extract_fvc(f_hz, s11, s21, s12, s22, n, nz, f0, bw, model="afvc",
                fvc_edges=None, pair_edges=None, pole_hint=None,
                fit_window=None, m_extra=2, line_radius=10.0, deembed=True,
                tz_range=0.25, max_iter=18, qu0=3000.0,
                fvc_max_iter=FVC_MAX_ITER,
                time_budget=FVC_TIME_BUDGET):
    """Stage 1: constant-M Cauchy seed; stage 2: topology align + FVC refine.

    pair_edges : the FULL bypass list of the user's topology (e.g. the
        zero-path pairs from the synthesis page, [(2, 5), (3, 5)]).  The
        Cauchy stage yields a FOLDED matrix (cross couplings in the folded
        slots), so the seed is first rotated onto the user's pattern with
        the Cameron §11.5 Givens alignment (response-preserving).  Defaults
        to fvc_edges (all bypasses frequency-variant).
    fvc_edges : subset of pair_edges carrying the resonant/rational profile.

    Returns a dict shaped like vfsp_extract's, plus "fvc" (report list) /
    "fvc_canon" (canonical edges for cm_response_fvc) / "fvc_model".
    """
    from filtersyn.coupling_matrix import align
    from filtersyn.hfss.vfsp import vfsp_extract

    edges = normalize_edges(fvc_edges, n)
    topo = normalize_edges(pair_edges if pair_edges else fvc_edges, n)
    for e in edges:
        if e not in topo:
            topo.append(e)
    base = vfsp_extract(f_hz, s11, s21, s12, s22, n, nz, f0, bw,
                        method="cauchy", fit_window=fit_window,
                        m_extra=m_extra, line_radius=line_radius,
                        deembed=deembed, tz_range=tz_range,
                        max_iter=max_iter)
    # folded -> the user's bypass pattern (exactly response-preserving)
    m_seed, _th, rmse, _nr = align(np.asarray(base["matrix"], complex),
                                   topo, time_budget=5.0)
    m0, canon, report, info = fit_fvc(
        model, m_seed, f_hz, s11, s21, s12, s22, n, f0, bw, edges,
        tz_hint=base["tz_selected"], pole_hint=pole_hint, qu0=qu0,
        window=None if fit_window is None else max(abs(fit_window[0]),
                                                   abs(fit_window[1])),
        topo_edges=topo, max_iter=fvc_max_iter, time_budget=time_budget)
    info["align_rmse"] = float(rmse)

    diag = np.diag(m0)[1:-1]
    qu = [float(-1.0 / (v * bw / f0)) if v < 0 else None for v in diag.imag]
    return {
        "method": model,
        "matrix": m0,
        "transversal": base["transversal"],
        "tz_selected": base["tz_selected"],
        "tz_all": base["tz_all"],
        "detune_list": diag.real,
        "qu": qu,
        "eps": base["eps"],
        "iters": info["iters"],
        "fit_index": base["fit_index"],
        "fit_window": base["fit_window"],
        "fvc_model": model,
        "fvc": report,
        "fvc_canon": canon,
        "fvc_info": info,
    }
