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

from dataclasses import dataclass, field

import numpy as np

from .generalized import (synthesize_general, cm_response_batch, _lm,
                          _sample_points, _sample_points_sparse)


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

    # ---- free variables --------------------------------------------------
    mainline = [(k, k + 1) for k in range(n2 - 1)]
    diagonals = [(k, k) for k in range(1, n2 - 1)]      # resonator detuning
    free = list(mainline) + norm_edges + diagonals
    nf = len(free)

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

    def multistart(resid, omega, n_restarts):
        rng = np.random.default_rng(seed)
        best = None
        best_cost = np.inf
        for attempt in range(max(1, n_restarts)):
            if attempt == 0:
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
            p, cost, used = _lm(resid, np.array(p0), iters=iters)
            if cost < best_cost:
                best, best_cost, best_it, best_attempt = p, cost, used, attempt
            if best_cost / omega.size < tol ** 2:
                break
        return best, best_cost, best_it, best_attempt

    omega = _sample_points(zeros)
    best, best_cost, best_it, best_attempt = multistart(make_resid(omega), omega,
                                                       restarts)
    if best_cost / omega.size >= tol ** 2:
        # landscape fallback: the coarse legacy grid weights the residual
        # differently and escapes some local minima of the dense grid
        omega_sp = _sample_points_sparse(zeros)
        b2, c2, i2, a2 = multistart(make_resid(omega_sp), omega_sp, restarts)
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

    warn = []
    if rmse > 1e-6:
        warn.append(f"自定义拓扑拟合残差较大（RMS = {rmse:.2e}）："
                    f"该耦合方案可能无法实现这组零点，或零点位置过远。"
                    f"可尝试调整耦合组合或零点位置。")
    if abs(port_caps[0]) > 1e-9 or abs(port_caps[1]) > 1e-9:
        warn.append(f"偶数阶原型：端口并联电容 C_source = {port_caps[0]:.4f}, "
                    f"C_load = {port_caps[1]:.4f}（已包含在响应中）；"
                    f"矩阵为 (N−1)+2 网络（{na} 个活跃谐振器）")

    return CustomSynthesis(matrix=m, port_caps=port_caps, polys=polys,
                           edges=norm_edges, rmse=rmse, iterations=best_it,
                           restarts=best_attempt + 1, n_active=na,
                           warnings=warn)


def _is_port(i: int, n2: int) -> bool:
    return i == 0 or i == n2 - 1
