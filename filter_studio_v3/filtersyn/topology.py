"""Prescribed-topology synthesis by optimization.

Given the prototype (order / return loss / finite transmission zeros) and a
user-supplied coupling pattern - mainline plus arbitrary bypass couplings
(e.g. "1-3" for a CT section, "1-3 1-4" for a CQ) - solve for the real
N+2 coupling matrix whose S-response matches the exact generalized
Chebyshev polynomials ("synthesis by optimization", Cameron / Hong).

The optimizer is a self-contained Levenberg-Marquardt with a numeric
Jacobian (numpy only - no scipy dependency, important for the slow
intranet pip mirror on this machine).

Even orders use the -90 degree S21 phase convention (full N+2 network,
equal termination, no port reactance - same convention as
synthesize_even_n2 in generalized.py).  |S21| / |S11| / S11 phase match
the polynomials exactly; S21 differs by a constant -90 degrees only.

Node indexing: matrix row 0 is the source S, rows 1..n the resonators,
row n+1 the load L.  A user edge (1, 3) therefore means resonator 1 to
resonator 3.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .generalized import (synthesize_general, cm_response_batch, _lm,
                          _sample_points, _sample_points_sparse)
from .coupling_matrix import (align, canonicalize_signs, classify_pattern,
                              ct_chain_from_arrow, normalize_edges, CUSTOM,
                              TopoPattern)


# ---------------------------------------------------------------------------
# prescribed-topology via similarity (Givens) rotations
# ---------------------------------------------------------------------------
def apply_topology_rotation(m_init, edges, iters=200, ftol=1e-14,
                            time_budget=None):
    """Backward-compatible alias for ``coupling_matrix.align``.

    The implementation moved to coupling_matrix.py (the unified
    matrix+pattern module); the topology syntheses and the extraction
    alignment both go through it now.
    """
    return align(m_init, edges, iters=iters, ftol=ftol,
                 time_budget=time_budget)


# ---------------------------------------------------------------------------
# high-level prescribed-topology synthesis
# ---------------------------------------------------------------------------

@dataclass
class CustomSynthesis:
    matrix: np.ndarray                  # real (na+2)x(na+2)
    port_caps: tuple
    polys: Polys
    edges: list                         # normalized user edges (i, j), 0-based
    rmse: float                         # final residual RMS
    iterations: int
    restarts: int
    n_active: int
    pattern: TopoPattern = None         # classified topology (coupling_matrix)
    warnings: list = field(default_factory=list)

    def response(self, omega):
        return cm_response_batch(self.matrix, omega, self.port_caps)


def synthesize_custom(order: int, rl_db: float, zeros=(), edges=(),
                      restarts: int = 4, iters: int = 200,
                      tol: float = 1e-9, seed: int = 0) -> CustomSynthesis:
    """Coupling matrix with a user-prescribed bypass-coupling pattern.

    edges: iterable of (i, j) matrix indices with 0 <= i < j <= na+1 and
    j >= i+2 (adjacent entries belong to the mainline and are added
    automatically).  Index 0 = source, na+1 = load, 1..na = resonators.
    Port designations may also be passed as the strings 'S'/'L'.

    Even orders synthesize the FULL (N+2) equal-termination network
    (-90 deg S21 phase convention, port_caps = (0, 0)); if the internal
    reference optimization had to fall back to the classical reactance
    form, the (N-1)+2 matrix with port_caps is returned instead.
    """
    zeros = [float(z) for z in zeros]

    # exact prototype + reference folded matrix (initial guess source)
    syn_ref = synthesize_general(order, rl_db, zeros, topology="folded")
    polys = syn_ref.polys
    port_caps = syn_ref.port_caps
    m_ref = syn_ref.matrix
    n2 = m_ref.shape[0]
    na = n2 - 2

    # even order + full N+2 network (equal termination, no port reactance)
    # -> cm_response S21 equals -j * polys.s21 (see module docstring)
    even_n2 = (order % 2 == 0 and n2 == order + 2
               and abs(port_caps[0]) < 1e-12 and abs(port_caps[1]) < 1e-12)

    # ---- normalize / validate edges ------------------------------------
    def node(x):
        if isinstance(x, str):
            xl = x.strip().lower()
            if xl == "s":
                return 0
            if xl == "l":
                return n2 - 1
            x = int(xl)
        return int(x)

    norm_edges = []
    for e in edges:
        i, j = node(e[0]), node(e[1])
        if i > j:
            i, j = j, i
        if not (0 <= i < j <= n2 - 1):
            raise ValueError(f"非法耦合边 ({e[0]},{e[1]})：节点必须在 0..{n2 - 1} "
                             f"（S=0，谐振器 1..{na}，L={n2 - 1}）")
        if j == i + 1:
            continue                        # mainline, always present
        if (i, j) not in norm_edges:
            norm_edges.append((i, j))

    # ---- classify the bypass pattern (unified matrix module) -------------
    # One classification for the WHOLE pipeline: synthesis labels the
    # pattern here, and the extraction side re-classifies the same edge
    # list so target and extracted matrices always carry the same
    # TopoPattern semantics.
    pattern = classify_pattern(norm_edges, n2)

    # ---- classical path: all-span-2 chains (Cameron §10.3.2.3) ----------
    # Every edge (i, i+2) is a trisection at IP i+1; when the TZ count
    # matches, the whole pattern is a cascade of trisections built with
    # the book's CLOSED-FORM rotation sequence (create at the arrowhead,
    # pull/push to position - Table 10.6).  Exact, symmetric, and
    # milliseconds - no LM anywhere.  (The generic align/LM paths below
    # remain for every other pattern, incl. span>2 Boxes and CQs whose
    # TZ count does not match the bypass count.)
    if (norm_edges and len(zeros) == len(norm_edges)
            and all(j - i == 2 for (i, j) in norm_edges)):
        try:
            syn_a = synthesize_general(order, rl_db, zeros, topology="arrow")
            m_cls = ct_chain_from_arrow(np.real(syn_a.matrix),
                                        zeros, norm_edges)
            m_cls = np.real(m_cls)
            m_cls[np.abs(m_cls) < 1e-12] = 0.0
            m_cls = canonicalize_signs(m_cls)
            w_chk = _sample_points(zeros) * (1.0 + 1.234e-9)
            s11_c, s21_c = cm_response_batch(m_cls, w_chk, port_caps)
            dev = max(float(np.max(np.abs(s11_c - polys.s11(1j * w_chk)))),
                      float(np.max(np.abs(np.abs(s21_c)
                                          - np.abs(polys.s21(1j * w_chk))))))
            if dev < 1e-7:
                return CustomSynthesis(
                    matrix=m_cls, port_caps=port_caps, polys=polys,
                    edges=norm_edges, rmse=dev, iterations=0,
                    restarts=0, n_active=na, pattern=pattern,
                    warnings=[f"{pattern.name_cn}：Cameron §10.3.2.3 经典"
                              f"三节点级联构造（表 10.6 旋转序列，"
                              f"{len(norm_edges)} 段逐段解析施加，"
                              f"响应偏差 {dev:.1e}）"])
        except (ValueError, np.linalg.LinAlgError):
            pass                    # fall through to the generic paths

    # ---- CUSTOM topologies are refused, not LM-fitted --------------------
    # (user decision 2026-10-25) An unrecognized bypass set used to fall
    # through to the multi-start entry-level LM: seconds of stall and a
    # poor matrix for a topology nobody asked for.  Mid-edit transients
    # (retyping 1-3 as 3-5 passes through 1-5 / 3-3) also landed here and
    # made the page feel frozen.  Supported named forms now COVER every
    # span-2 chain (classical path above); anything still classified
    # CUSTOM is rejected immediately with an actionable message.
    if pattern.kind == CUSTOM:
        raise ValueError(
            f"不支持自定义耦合拓扑（{pattern.name_cn}："
            f"{', '.join(f'{i}-{j}' for (i, j) in norm_edges)}）。"
            f"支持的形式：留空自动折叠、CT（跨 2）、CQ（两条旁路共节点）、"
            f"Box（单旁路）、端抽头、级联三节点链（全部跨 2 且零点数=旁路数）。"
            f"如需其它拓扑请调整零点/旁路组合。")

    # ---- free variables --------------------------------------------------
    mainline = [(k, k + 1) for k in range(n2 - 1)]
    diagonals = [(k, k) for k in range(1, n2 - 1)]      # resonator detuning
    free = list(mainline) + norm_edges + diagonals
    nf = len(free)

    # ---- optional fast path: similarity-rotation initial guess ----------
    # Try to align the folded canonical matrix to the user's bypass pattern
    # via Givens rotations (Cameron §11.5).  Similarity preserves the
    # S-parameter response exactly for rotations among internal resonators;
    # port-touching rotations are skipped, so this fast path only succeeds
    # when all "extra" off-mainline / off-user entries sit among internal
    # resonators.  When it does converge to ~machine precision, the rotated
    # matrix IS the solution and the entry-level LM below is unnecessary.
    # Interactive budget: the GUI re-synthesizes on every zero release, so
    # neither the rotation search nor the entry-level LM may run for many
    # seconds.  align gets ~1.5 s; if the pattern is not realized by then the
    # entry-level LM below takes over with its own ~2.5 s deadline and an
    # honest residual warning instead of stalling the page for 20+ s.
    m_rot, _thetas, rmse_rot, _n = apply_topology_rotation(
        m_ref, norm_edges, iters=400, time_budget=0.8)
    if rmse_rot < 1e-7:
        m = np.real(m_rot)
        # Synthesis owns EXACT sparsity: zero every non-allowed entry (the
        # rotation's LM-floor strays, < rmse_rot).  Zeroing eps of coupling
        # shifts the response by O(10*eps) at deep S11 notches (measured:
        # 1.8e-8 dust -> 2.3e-5 linear S11 at a reflection zero) - that is
        # ~1e-3 dB, far below anything physical, so the shortcut decision is
        # made on the DUST SIZE alone.  (A response-deviation check was tried
        # here and rejected good matrices on unstable metrics: complex S21
        # sees the physically-void constant phase the synthesis may carry,
        # and complex S11 blows up at notch crossings.)
        allowed = {(k, k + 1) for k in range(n2 - 1)}
        allowed |= {(i, j) for (i, j) in norm_edges}
        allowed |= {(k, k) for k in range(1, n2 - 1)}
        stray_mask = np.zeros((n2, n2), dtype=bool)
        for i in range(n2):
            for j in range(i + 1, n2):
                if (i, j) not in allowed:
                    stray_mask[i, j] = stray_mask[j, i] = True
        dust = float(np.max(np.abs(m[stray_mask]))) \
            if np.any(stray_mask) else 0.0
        m[stray_mask] = 0.0
        if dust < 5e-8:
            # sign gauge: mainline couplings all positive (exact response
            # symmetry - diagonal +/-1 similarity)
            m = canonicalize_signs(m)
            return CustomSynthesis(
                matrix=m, port_caps=port_caps, polys=polys,
                edges=norm_edges, rmse=rmse_rot, iterations=0,
                restarts=0, n_active=na, pattern=pattern,
                warnings=[f"{pattern.name_cn}：相似变换解析施加（Cameron §11.5），"
                          f"{len(_thetas)} 个 Givens 旋转，"
                          f"多余耦合项残差 {rmse_rot:.1e}（响应严格保持）"])
        # cleaned matrix drifted beyond exactness -> entry-level LM refit
        # (the warm start below picks the rotation result up in a few
        # iterations; its parametrization has zero strays by construction)

    # folded reference values for initialization
    bypass_vals = [abs(m_ref[i, j]) for i in range(n2) for j in range(i + 2, n2)
                   if abs(m_ref[i, j]) > 1e-6 and not _is_port(i, n2) and not _is_port(j, n2)]
    diag_vals = [m_ref[k, k] for k in range(1, n2 - 1)]

    # ---- objective factory + multistart ---------------------------------
    def make_resid(omega):
        s11_t = polys.s11(1j * omega)
        s21_t = polys.s21(1j * omega)
        if even_n2:
            # magnitude only: an even-order N+2 matrix may carry an extra
            # constant phase on S21 (cf. synthesize_even_n2), invisible in dB
            # and group delay but enough to stall a complex fit at ~1e-1.
            # S11 stays complex and pins the phase.
            s21_t = np.abs(s21_t)
        base = np.zeros((n2, n2))

        def resid(p):
            m = base.copy()
            for (i, j), v in zip(free, p):
                m[i, j] = m[j, i] = v
            s11, s21 = cm_response_batch(m, omega, port_caps)
            d11 = s11 - s11_t
            if even_n2:
                return np.concatenate([np.abs(s21) - s21_t, d11.real, d11.imag])
            d21 = s21 - s21_t
            return np.concatenate([d21.real, d21.imag, d11.real, d11.imag])
        return resid

    def multistart(resid, omega, n_restarts, deadline=None):
        rng = np.random.default_rng(seed)
        best = None
        best_cost = np.inf
        best_it = 0
        best_attempt = 0
        for attempt in range(max(1, n_restarts)):
            # interactive budget: attempt 0 always runs (warm start usually
            # solves it); later restarts only run while the deadline holds.
            # Without this a structurally unrealizable / wrong-basin combo
            # burned 4 restarts x 200 iters = 20+ s per drag release.
            if attempt > 0 and deadline is not None \
                    and time.perf_counter() > deadline:
                break
            if attempt == 0 and rmse_rot < 1e-3:
                # similarity-rotation warm start: m_rot already has the
                # correct bypass pattern on internal edges and the exact
                # response; LM only needs to clean up the port-touching
                # extras.  This typically converges in a handful of iters.
                p0 = [m_rot[i, i + 1].real for i in range(n2 - 1)]
                p0 += [m_rot[i, j].real for (i, j) in norm_edges]
                p0 += [m_rot[k, k].real for k in range(1, n2 - 1)]
            elif attempt == 0:
                # deterministic start: folded values, bypass magnitudes
                # assigned in order with alternating signs
                p0 = [m_ref[i, i + 1] for i in range(n2 - 1)]
                p0 += [(-1) ** k * (bypass_vals[k % len(bypass_vals)] if bypass_vals else 0.3)
                       for k in range(len(norm_edges))]
                p0 += list(diag_vals)
            else:
                p0 = [m_ref[i, i + 1] * (1.0 + 0.25 * rng.standard_normal())
                      for i in range(n2 - 1)]
                p0 += [rng.standard_normal() * 0.6 for _ in norm_edges]
                p0 += [v * (1.0 + 0.5 * rng.standard_normal()) for v in diag_vals]
            p, cost, used = _lm(resid, np.array(p0), iters=iters,
                                deadline=deadline)
            if cost < best_cost:
                best, best_cost, best_it, best_attempt = p, cost, used, attempt
            if best_cost / omega.size < tol ** 2:
                break
        return best, best_cost, best_it, best_attempt

    omega = _sample_points(zeros)
    # wall-clock deadline for the whole entry-level fit (both grids): the
    # GUI re-synthesizes on every zero release and a stalled basin must not
    # hold the page hostage
    lm_deadline = time.perf_counter() + 1.8
    best, best_cost, best_it, best_attempt = multistart(make_resid(omega),
                                                        omega, restarts,
                                                        deadline=lm_deadline)
    if best_cost / omega.size >= tol ** 2:
        # landscape fallback: the coarse legacy grid weights the residual
        # differently and escapes some local minima of the dense grid
        omega_sp = _sample_points_sparse(zeros)
        b2, c2, i2, a2 = multistart(make_resid(omega_sp), omega_sp, restarts,
                                    deadline=lm_deadline)
        if c2 < best_cost:
            best, best_cost, best_it, best_attempt = b2, c2, i2, a2
            omega = omega_sp

    # |S21| only contributes one component per point in the even-N+2 case
    n_res = 3 if even_n2 else 4
    rmse = float(np.sqrt(best_cost / (n_res * omega.size)))

    m = np.zeros((n2, n2))
    for (i, j), v in zip(free, best):
        m[i, j] = m[j, i] = v
    m[np.abs(m) < 1e-9] = 0.0
    # sign gauge: mainline couplings all positive (exact response symmetry)
    m = canonicalize_signs(m)

    warn = []
    if rmse > 1e-6:
        warn.append(f"{pattern.name_cn}：拟合残差较大（RMS = {rmse:.2e}），"
                    f"该耦合方案可能无法实现这组零点，或零点位置过远。"
                    f"可尝试调整耦合组合或零点位置。")
    if abs(port_caps[0]) > 1e-9 or abs(port_caps[1]) > 1e-9:
        warn.append(f"偶数阶原型：端口并联电容 C_source = {port_caps[0]:.4f}, "
                    f"C_load = {port_caps[1]:.4f}（已包含在响应中）；"
                    f"矩阵为 (N−1)+2 网络（{na} 个活跃谐振器）")

    return CustomSynthesis(matrix=m, port_caps=port_caps, polys=polys,
                           edges=norm_edges, rmse=rmse, iterations=best_it,
                           restarts=best_attempt + 1, n_active=na,
                           pattern=pattern, warnings=warn)


def _is_port(i: int, n2: int) -> bool:
    return i == 0 or i == n2 - 1
