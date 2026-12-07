"""零极点综合 -> N+2 耦合矩阵提取（Cameron §8.1-8.4）。

为什么需要这一层
----------------
PZ Studio 的综合输出是零极点（E/F/P 多项式），而物理实现（CWG 孔深/孔径/
间隙、波导膜片、HFSS 参数化）吃的是 **耦合矩阵**：主耦合 M_k,k+1、交叉耦合、
端口外部 Qe、每个谐振器的失谐量 M_kk。本模块把两者接起来。

口径（与 poly.py 完全一致，全部在归一化低通 Ω 域，Ω = s/j）
------------------------------------------------------------
PZ 的响应定义：S11 = F/E，S21 = P/(εE)，谱分解恒等式 E·E* = F² + P²/ε²
（E* = 共轭系数镜像多项式，即下半平面根）。

**矩阵口径的 S21 与 PZ 相差一个常数相位 κ = ±j**（90° 约定：矩阵的 S21 在
Ω→∞ 按 (1/jΩ)^N 衰减，PZ 的 P/(εE) 是实系数比）。S11 与 |S21| 完全一致
（已实测到 1e-13），所以提取时取 κ² = −1；相位差是参考面约定，不影响
幅度、插损、抑制余量。

y 参数（对称二端口，Y = (I−S)(I+S)⁻¹）代入 S11 = F/E、S21 = κP/(εE)：

    yd   = E + 2F + E*          （公因子 E 已约掉）
    y11n = E − E*   = y22n
    y12n = −2κP/ε

（未约前 yd = E·(E + 2F + E*)、y11n = E·(E − E*)，公因子 E 是 Y 的假极点，
约掉后 y 参数的分母次数正好是 N——这正是「N 个谐振器」的代数含义。）

横向矩阵（§8.2）
---------------
    极点 Ω_k = roots(yd)        ->  M_kk = −Ω_k        （短路自然频率）
    留数 ρ（Ω 域）              ->  s 域 r = jρ        （s = jΩ）
    M_Sk = sqrt(r11_k)，M_Lk = r12_k / sqrt(r11_k)
    多项式部分（improper 项）   ->  M_SS / M_LL / M_SL 与端口电容 c0 / cL

响应（与 filter_studio_v3 的 cm_response 同口径）：
    A = R + jΩ·C + jM，C = diag(c0, 1, …, 1, cL)，R = diag(1, 0, …, 0, 1)
    S11 = −1 + 2[A⁻¹]_SS，S21 = 2[A⁻¹]_LS

拓扑变换（§8.3.1 Givens 旋转 / §8.4.2 折叠 / §10.3 箭头）移植自
filter_studio_v3/filtersyn/coupling_matrix.py（已过黄金测试）。
"""
from __future__ import annotations

import math
import time

import numpy as np

from .poly import Synthesis, omega_to_f_scalar

__all__ = [
    "y_polynomials", "transversal_matrix", "cm_response", "to_folded",
    "to_arrow", "normalize_cm", "matrix_report", "topology_report",
    "KAPPA_DEFAULT",
    "normalize_edges", "canonicalize_signs", "align", "fit_entries",
    "realize_topology",
]

# 矩阵口径相对 PZ 口径的 S21 常数相位（κ² = −1）。符号只影响 M_Lk 的整体
# 符号（等价于把负载节点做一次符号共轭），不影响 |S21|。
KAPPA_DEFAULT = 1j

_ZERO_TOL = 1e-9

#: 拓扑外残差低于它才算「用户拓扑真的实现了综合的理想响应」。
#: 实测：能实现的拓扑残差在 1e-9~1e-13；实现不了的停在 1e-3 量级，两者差 6 个
#: 数量级，1e-6 落在中间很安全（与 ``pzsyn.topology.ACHIEVABLE_TOL`` 同值）。
ACHIEVABLE_TOL = 1e-6


# ---------------------------------------------------------------------------
# y 参数多项式
# ---------------------------------------------------------------------------

def y_polynomials(syn: Synthesis, kappa: complex = KAPPA_DEFAULT):
    """(yd, y11n, y12n) —— 对称二端口的短路导纳多项式（Ω 域，公因子已约）。

    y11 = y22 = y11n/yd，y12 = y12n/yd。
    """
    if abs(kappa * kappa + 1.0) > 1e-12:
        raise ValueError("kappa 必须是 ±j（矩阵口径的 90° 约定）")
    e = np.asarray(syn.e_omega, dtype=complex)
    f = np.asarray(syn.f_omega, dtype=complex)
    p = np.asarray(syn.p_omega, dtype=complex)
    e_star = np.conj(e)                              # 镜像多项式（共轭系数）
    yd = np.polyadd(np.polyadd(e, e_star), 2.0 * f)
    y11n = np.polysub(e, e_star)
    y12n = -2.0 * complex(kappa) * p / float(syn.eps)
    return yd, y11n, y12n


def _strip_lead(a, tol=1e-11):
    """去掉 ~0 的最高次项（返回降幂系数）。"""
    a = np.asarray(a)
    mx = np.max(np.abs(a)) if a.size else 0.0
    if mx == 0.0:
        return a[-1:].copy()
    keep = np.abs(a) > tol * mx
    if not np.any(keep):
        return a[-1:].copy()
    return a[np.argmax(keep):]


def transversal_matrix(syn: Synthesis, kappa: complex = KAPPA_DEFAULT):
    """横向（transversal）N+2 耦合矩阵。

    返回 (m, c_ports, poles)：
      m       : (N+2)x(N+2) 实矩阵（复零点时可能带复元素），节点序 S,1..N,L
      c_ports : (c_source, c_load) 端口并联电容（improper 项，偶数阶/全
                canonical 时可能非零）
      poles   : y 参数极点 Ω_k（= −M_kk）
    """
    yd, y11n, y12n = y_polynomials(syn, kappa)
    yd, y11n, y12n = _strip_lead(yd), _strip_lead(y11n), _strip_lead(y12n)
    n = len(yd) - 1
    if n < 1:
        raise ValueError("y 参数分母次数异常：阶数太小或多项式退化")
    poles = np.roots(yd)
    dyd = np.polyder(yd)

    def split(num):
        """(多项式部分, 留数) of num/yd。"""
        if len(num) - 1 >= n:
            q, r = np.polydiv(num, yd)
        else:
            q, r = np.zeros(1, dtype=complex), num
        res = np.polyval(r, poles) / np.polyval(dyd, poles)
        return _strip_lead(np.asarray(q, dtype=complex)), res

    q11, r11 = split(y11n)
    q12, r12 = split(y12n)
    r11s, r12s = 1j * r11, 1j * r12          # Ω 域留数 -> s 域留数（s = jΩ）

    n2 = n + 2
    m = np.zeros((n2, n2), dtype=complex)
    for k in range(n):
        m[k + 1, k + 1] = -poles[k]          # M_kk = −Ω_k
        ms = np.sqrt(r11s[k])
        m[0, k + 1] = m[k + 1, 0] = ms
        m[n2 - 1, k + 1] = m[k + 1, n2 - 1] = r12s[k] / ms

    # 多项式部分（Ω 域 q(Ω) = j·c·Ω + j·M_xx）-> 端口电容与端口自耦合
    c0 = cl = 0.0
    m00 = mll = m0l = 0.0
    for q, which in ((q11, "11"), (q12, "12")):
        if len(q) == 2:                       # α·Ω + β
            c0 = float(np.real(q[0] / 1j))
            m00 = float(np.real(q[1] / 1j))
        elif len(q) == 1 and abs(q[0]) > 1e-12:
            if which == "11":
                m00 = float(np.real(q[0] / 1j))
            else:
                m0l = float(np.real(q[0] / 1j))
    m[0, 0] = m00
    m[n2 - 1, n2 - 1] = mll
    m[0, n2 - 1] = m[n2 - 1, 0] = m0l

    if np.max(np.abs(np.imag(m))) < 1e-7 * max(1.0, np.max(np.abs(m))):
        m = np.real(m)
    return m, (c0, cl), poles


# ---------------------------------------------------------------------------
# 矩阵响应（与 v3 cm_response 同口径）
# ---------------------------------------------------------------------------

def cm_response(m: np.ndarray, omega, c_ports=(0.0, 0.0)):
    """N+2 耦合矩阵在归一化 Ω 处的 (S11, S21)。"""
    omega = np.atleast_1d(np.asarray(omega, dtype=float))
    n2 = m.shape[0]
    g = np.zeros((n2, n2))
    g[0, 0] = g[-1, -1] = 1.0
    c = np.eye(n2)
    c[0, 0] = c_ports[0]
    c[-1, -1] = c_ports[1]
    a = (g[None, :, :] + (1j * omega)[:, None, None] * c[None, :, :]
         + 1j * np.asarray(m, dtype=complex)[None, :, :])
    ap = np.linalg.inv(a)
    s11 = -1.0 + 2.0 * ap[:, 0, 0]
    s21 = 2.0 * ap[:, -1, 0]
    return s11, s21


# ---------------------------------------------------------------------------
# 拓扑变换（Givens 相似旋转，移植自 v3 coupling_matrix.py）
# ---------------------------------------------------------------------------

def _rot(m, i, j, theta):
    """M <- R·M·Rᵀ，R 在 (i,j) 平面内（复数安全）。"""
    n2 = m.shape[0]
    r = np.eye(n2, dtype=complex)
    c, s = np.cos(theta), np.sin(theta)
    r[i, i] = r[j, j] = c
    r[i, j] = -s
    r[j, i] = s
    return r @ m @ r.T


def _annihilation_angle(m, target, absorber, c=1.0):
    num = complex(m[target[0], target[1]])
    den = complex(m[absorber[0], absorber[1]])
    if abs(den) < 1e-300:
        if abs(num) < 1e-300:
            return 0j
        return c * np.pi / 2
    return c * np.arctan(num / den)


def _absorber_of(target, pivot, c):
    p, q = pivot
    if c < 0:
        r = target[0]
        other = q if target[1] == p else p
        return (r, other)
    col = target[1]
    other = q if target[0] == p else p
    return (other, col)


def _rot_annihilate(m, target, pivot, c=1.0):
    th = _annihilation_angle(m, target, _absorber_of(target, pivot, c), c)
    return _rot(m, pivot[0], pivot[1], th), th


def fold_support(n2: int) -> set:
    """折叠规范形允许非零的位置：主线 + 对角 + 两条折叠反对角 i+j∈{N+1,N+2}。"""
    n = n2 - 2
    sup = {(k, k + 1) for k in range(n2 - 1)}
    sup |= {(k, k) for k in range(n2)}
    for i in range(n2):
        for j in range(i + 1, n2):
            if i + j in (n + 1, n + 2):
                sup.add((i, j))
    return sup


def fold_steps(n2: int) -> list:
    """§8.4.2 / Table 8.6 的消元序列（由外向内，行列交替）。"""
    last = n2 - 1
    sup = fold_support(n2)
    steps = []
    lo, hi = 0, last
    sweep_row = True
    while lo < hi:
        if sweep_row:
            r = lo
            for j in range(hi - 1, r + 1, -1):
                if (r, j) in sup:
                    continue
                steps.append(((r, j), (j - 1, j), -1.0))
            lo += 1
        else:
            col = hi
            for i in range(lo, col - 1):
                if (i, col) in sup:
                    continue
                steps.append(((i, col), (i, i + 1), +1.0))
            hi -= 1
        sweep_row = not sweep_row
    return steps


def to_folded(m_in: np.ndarray) -> np.ndarray:
    """§8.4.2：化到折叠规范形（严格保响应）。"""
    m = np.array(m_in, dtype=complex)
    for target, pivot, c in fold_steps(m.shape[0]):
        m, _th = _rot_annihilate(m, target, pivot, c)
    return m


def arrow_steps(n2: int) -> list:
    """§10.3.2.2 / Table 10.5：化到箭头（轮辐）规范形。"""
    n = n2 - 2
    steps = []
    for r in range(0, n - 1):
        for j in range(r + 2, n + 1):
            steps.append(((r, j), (r + 1, j), -1.0))
    return steps


def to_arrow(m_in: np.ndarray) -> np.ndarray:
    m = np.array(m_in, dtype=complex)
    for target, pivot, c in arrow_steps(m.shape[0]):
        m, _th = _rot_annihilate(m, target, pivot, c)
    return m


# ---------------------------------------------------------------------------
# Levenberg-Marquardt（数值雅可比，纯 numpy）——移植自 v3 generalized._lm
# ---------------------------------------------------------------------------

def _lm(resid, p0, iters=200, ftol=1e-14, deadline=None):
    """min ‖resid(p)‖²，返回 (p, cost, iters_used)。

    ``deadline``（``time.perf_counter()`` 值）给交互调用封顶：结构上拟合不
    动时在限定时间内返回已找到的最好点，而不是把迭代预算烧光。
    """
    p = np.array(p0, dtype=float)
    r = resid(p)
    cost = float(r @ r)
    lam = 1e-3
    used = 0
    rel = 0.0
    for it in range(int(iters)):
        used = it + 1
        if deadline is not None and it and time.perf_counter() > deadline:
            break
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
        for _ in range(14):                      # lambda 回溯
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
# 拓扑实现：把折叠矩阵旋到**用户指定的旁路拓扑**（Cameron §11.5）
# ---------------------------------------------------------------------------

def normalize_edges(edges, n2: int) -> list:
    """用户边 -> 规范旁路列表：i<j、丢掉主线与对角、去重。"""
    norm = []
    for e in edges or []:
        i, j = int(e[0]), int(e[1])
        if i > j:
            i, j = j, i
        if j == i + 1 or i == j:
            continue
        if (i, j) not in norm:
            norm.append((i, j))
    return norm


def canonicalize_signs(m_in: np.ndarray) -> np.ndarray:
    """规范固定：让**所有主线耦合为正**（对角 ±1 相似，响应不变）。

    翻转谐振器 k 的符号会同时翻转碰到 k 的所有耦合，对角不变、响应不变。
    主线是一条树，所以符号序列总能沿链传播解出：s₀=+1、s_{k+1}=s_k·sign(M[k,k+1])。

    旁路 / 端口旁路的符号由此**继承** —— 规范固定之后仍为负的旁路是**物理的**
    （三节点 / CQ 环的符号宇称），不是规范自由度。

    为什么 ASM 必须做这一步：实测矩阵的符号规范由 HFSS 端口参考面决定（实测
    出现过主线 r2r3 = −153 MHz），与综合目标不一致时 x_c 的残差会差一个负号，
    闭环就会把耦合往反方向调。
    """
    m = np.array(np.real(m_in), dtype=float)
    n2 = m.shape[0]
    s = np.ones(n2)
    for k in range(n2 - 1):
        s[k + 1] = -s[k] if m[k, k + 1] < 0.0 else s[k]
    return s[:, None] * m * s[None, :]


def align(m_init, edges, iters=200, ftol=1e-14, tol=1e-9, time_budget=None):
    """用 Givens 相似旋转把矩阵对齐到用户旁路拓扑（严格保响应）。

    两级策略（每一级都是**精确**保响应的，因为旋转只作用在内部 (i,j) 平面，
    G = diag(1,0…,1) 与 C = diag(c_S,1…,c_L) 都不动）：

    * stage A —— 每条用户边一个旋转平面（端口抽头映射到端口安全的内部平面
      (1,k)/(k,n2−2)）。参数最少，对 CQ 折叠变体等「对齐型」拓扑精确。
    * stage B —— **全部**内部平面 + 随机重启。内部谐振器之间的旋转保持矩阵
      对称、保持 G/C，所以收敛到的仍是一个合法的互易耦合矩阵。旋转轨道到
      不了的拓扑（如 (2,5)+(2,4)）会诚实地停在这里，交给 ``fit_entries``。

    返回 ``(m_out, thetas, rmse, n_resid)``：rmse 是「不在用户拓扑里的旁路
    位置」的残差均方根，≈0 才代表用户拓扑真的被实现了。
    """
    n2 = m_init.shape[0]
    src, load = 0, n2 - 1
    user_edges = normalize_edges(edges, n2)
    user_set = set(user_edges)

    extra_pos_all = [(i, j) for i in range(n2) for j in range(i + 2, n2)
                     if (i, j) not in user_set]
    n_resid = len(extra_pos_all)
    if n_resid == 0:
        return (np.array(m_init, dtype=complex), [], 0.0, 0)

    def _clean(m):
        # 只清**数值尘埃**（1e-12）。不能清 LM 残差量级的项：清掉一个 ε 的
        # 条目会让响应漂 ~5ε（实测），闭环和提取对齐都读这个矩阵。
        m[np.abs(m) < 1e-12] = 0.0
        return m

    def _user_planes():
        planes = []
        for (i, j) in user_edges:
            if i == src and j != load:
                planes.append((1, j))          # S-k 抽头 -> 旋 (1,k)
            elif j == load and i != src:
                planes.append((i, n2 - 2))     # k-L 抽头 -> 旋 (k,n2-2)
            elif i == src and j == load:
                continue                       # S-L 直连：不能旋
            else:
                planes.append((i, j))
        return planes

    def _solve(planes, thetas0, iters_each):
        def build(th):
            m = np.array(m_init, dtype=complex)
            for (p, q), t in zip(planes, th):
                m = _rot(m, p, q, t)
            return m

        def resid(th):
            m = build(th)
            out = np.empty(2 * n_resid)
            for k, (p, q) in enumerate(extra_pos_all):
                v = m[p, q]
                out[2 * k] = v.real
                out[2 * k + 1] = v.imag
            return out

        th, cost, _used = _lm(resid, thetas0, iters=iters_each, ftol=ftol)
        rmse = float(np.sqrt(max(cost, 0.0) / n_resid))
        return th, build(th), rmse

    planes_a = _user_planes()
    th_a, m_a, rmse_a = _solve(planes_a, np.zeros(len(planes_a)), iters)
    if rmse_a <= tol or not planes_a:
        return _clean(m_a), list(th_a), rmse_a, n_resid

    planes_b = [(i, j) for i in range(1, n2 - 1)
                for j in range(i + 1, n2 - 1)]

    def _build_b(p):
        m = np.array(m_init, dtype=complex)
        for (pp, qq), t in zip(planes_b, p[:len(planes_b)]):
            m = _rot(m, pp, qq, t)
        return m

    def _solve_b(p0, iters_each):
        def resid(p):
            m = _build_b(p)
            out = np.empty(2 * n_resid)
            for k, (pp, qq) in enumerate(extra_pos_all):
                v = m[pp, qq]
                out[2 * k] = v.real
                out[2 * k + 1] = v.imag
            return out

        p, cost, _used = _lm(resid, p0, iters=iters_each, ftol=ftol)
        rmse = float(np.sqrt(max(cost, 0.0) / n_resid))
        return p, _build_b(p), rmse

    rng = np.random.default_rng(2026)
    best = (th_a, m_a, rmse_a)
    inits = [np.zeros(len(planes_b))]
    inits += [rng.uniform(-1.2, 1.2, len(planes_b)) for _ in range(3)]
    t_start = time.perf_counter()
    iters_cap = 600 if time_budget is not None else None
    for i0, p0 in enumerate(inits):
        if (time_budget is not None and i0 > 0
                and time.perf_counter() - t_start > time_budget):
            break
        iters_each = (max(4 * iters, 2400) if i0 == 0
                      else max(2 * iters, 1500))
        if iters_cap is not None:
            iters_each = min(iters_each, iters_cap)
        p_b, m_b, rmse_b = _solve_b(p0, iters_each)
        if rmse_b < best[2]:
            best = (p_b, m_b, rmse_b)
        if rmse_b <= tol:
            break
    p_best, m_best, rmse_best = best
    return _clean(m_best), list(p_best[:len(planes_a)]), rmse_best, n_resid


def _sample_omega(span: float = 3.0) -> np.ndarray:
    """拟合用 Ω 网格：带内密、带外几何加密（S11 在带边滚降很陡）。"""
    return np.concatenate([
        np.linspace(-0.98, 0.98, 41),
        np.geomspace(1.02, 1.9, 16), np.linspace(1.9, span, 8),
        -np.geomspace(1.02, 1.9, 16), np.linspace(-span, -1.9, 8),
    ])


def fit_entries(m_init, support, syn: Synthesis, c_ports=(0.0, 0.0),
                span: float = 3.0, iters: int = 300, deadline=None):
    """**条目级** LM：在给定支撑集上直接拟合目标响应（旋转轨道到不了时的兜底）。

    只动 ``support`` 里的条目（上三角，矩阵保持对称），目标响应取 PZ 多项式
    的 S11（复数）与 |S21|（矩阵口径的 S21 与 PZ 差一个常数相位，只比幅度）。

    返回 ``(m_out, resp_err)``：resp_err = max(|ΔS11|, |Δ|S21||)。
    """
    n2 = m_init.shape[0]
    pos = sorted({(min(i, k), max(i, k)) for (i, k) in support
                  if 0 <= i < n2 and 0 <= k < n2})
    om = _sample_omega(span)
    e = np.polyval(syn.e_omega, om)
    s11_t = np.polyval(syn.f_omega, om) / e
    s21_t = np.abs(np.polyval(syn.p_omega, om) / (syn.eps * e))

    def build(p):
        m = np.zeros((n2, n2))
        for (i, k), v in zip(pos, p):
            m[i, k] = v
            m[k, i] = v
        return m

    def resid(p):
        s11, s21 = cm_response(build(p), om, c_ports)
        d11 = s11 - s11_t
        return np.concatenate([d11.real, d11.imag,
                               np.abs(s21) - s21_t])

    p0 = np.array([float(np.real(m_init[i, k])) for (i, k) in pos], float)
    p, _cost, _used = _lm(resid, p0, iters=iters, deadline=deadline)
    m = build(p)
    s11, s21 = cm_response(m, om, c_ports)
    err = float(max(np.max(np.abs(s11 - s11_t)),
                    np.max(np.abs(np.abs(s21) - s21_t))))
    return m, err


def realize_topology(syn: Synthesis, edges, *, tol: float = 1e-9,
                     time_budget: float = 3.0) -> dict:
    """综合目标 -> **指定旁路拓扑**的耦合矩阵。

    ``to_folded`` 只保证折叠规范形（主线 + 反对角族），不保证交叉耦合落在
    物理实现的那两个窗口上。ASM 的目标矩阵必须与几何一一对应，所以要先
    「旋到用户拓扑」：主线 + 用户给的旁路（1-3、1-4 …）。

    路径：折叠 → Givens 对齐（保响应）→ 残差仍大就条目 LM 兜底 → 规范符号。

    Returns
    -------
    dict：m（实矩阵，主线全正）、method（givens / entries / folded）、
    rmse（拓扑外残差）、verify（响应自检）、c_ports
    """
    m_t, c_ports, _ = transversal_matrix(syn)
    m_f = to_folded(np.asarray(m_t, complex))
    user = normalize_edges(edges, m_f.shape[0])
    if not user:
        m = canonicalize_signs(m_f)
        return {"m": m, "method": "folded", "rmse": 0.0, "achievable": True,
                "verify": _verify(syn, m, c_ports),
                "c_ports": [float(c_ports[0]), float(c_ports[1])],
                "edges": []}

    m_a, _th, rmse, _n = align(m_f, user, time_budget=time_budget)
    m_a = np.real(m_a)
    method = "givens"
    if rmse > max(tol, 1e-6):
        # 旋转轨道到不了：条目 LM 兜底（支撑集 = 主线 + 对角 + 用户旁路）
        n2 = m_f.shape[0]
        support = {(k, k) for k in range(n2)}
        support |= {(k, k + 1) for k in range(n2 - 1)}
        support |= set(user)
        m_e, err = fit_entries(m_a, support, syn, c_ports,
                               deadline=time.perf_counter() + time_budget)
        v_a = _verify(syn, canonicalize_signs(m_a), c_ports)
        err_a = max(v_a["s11_err"], v_a["s21_mag_err"])
        if err <= err_a:
            m_a, method = m_e, "entries"
    m = canonicalize_signs(m_a)
    # **诚实报告**：旋转 + 条目 LM 都压不下拓扑外残差时，method 不能还叫
    # "givens"（那会让人以为目标已经落在用户拓扑上）。实测这种残差 1e-3 量级
    # 的矩阵：拓扑内条目对、响应也几乎对，但闭环永远到不了理想响应。
    achievable = bool(rmse <= ACHIEVABLE_TOL)
    if not achievable:
        method = "unrealizable"
    return {"m": m, "method": method, "rmse": float(rmse),
            "achievable": achievable,
            "verify": _verify(syn, m, c_ports),
            "c_ports": [float(c_ports[0]), float(c_ports[1])],
            "edges": [list(e) for e in user]}


def normalize_cm(m_in: np.ndarray, thr: float = 1e-8) -> np.ndarray:
    """取实部、主耦合改正号、清掉数值尘埃。"""
    m = np.real(np.array(m_in, dtype=complex))
    n2 = m.shape[0]
    for i in range(n2 - 1):
        if m[i, i + 1] < 0:
            d = np.eye(n2)
            d[i + 1, i + 1] = -1.0
            m = d @ m @ d.T
    m[np.abs(m) < thr] = 0.0
    return m


# ---------------------------------------------------------------------------
# 报告：矩阵 + 物理量 + 自校验
# ---------------------------------------------------------------------------

def _verify(syn: Synthesis, m: np.ndarray, c_ports, span: float = 3.0,
            points: int = 41):
    """矩阵响应 vs PZ 多项式响应：S11 复数、S21 幅度；返回误差与相位差。"""
    om = np.linspace(-span, span, int(points))
    s11_m, s21_m = cm_response(m, om, c_ports)
    e = np.polyval(syn.e_omega, om)
    s11_p = np.polyval(syn.f_omega, om) / e
    s21_p = np.polyval(syn.p_omega, om) / (syn.eps * e)
    # 相位差：取 |S21| 足够大的点求比值
    big = np.abs(s21_p) > 1e-3
    phase = 0.0
    if np.any(big):
        ratio = s21_p[big] / np.where(np.abs(s21_m[big]) > 1e-12,
                                      s21_m[big], 1.0)
        phase = float(np.degrees(np.angle(np.mean(ratio))))
    return {
        "s11_err": float(np.max(np.abs(s11_m - s11_p))),
        "s21_mag_err": float(np.max(np.abs(np.abs(s21_m) - np.abs(s21_p)))),
        "s21_phase_deg": phase,
        "points": int(points), "span": float(span),
    }


def _report_from_matrix(syn: Synthesis, m, c_ports, form: str, *,
                        verify: bool = True, extra: dict | None = None) -> dict:
    """矩阵 -> 报告（矩阵 + 每腔物理量 + 自校验）。``matrix_report`` 与
    :func:`topology_report` 共用，保证两种口径的字段完全一致。"""
    is_real = bool(np.max(np.abs(np.imag(m)))
                   < 1e-7 * max(1.0, float(np.max(np.abs(m)))))
    m_show = normalize_cm(m) if is_real else np.array(m)
    # 列表/物理量与表格用同一份矩阵（规范化的相似变换保响应，只改主耦合符号）
    m_use = m_show

    fbw = syn.bw_hz / syn.f0_hz
    n = m.shape[0] - 2
    resonators = []
    for k in range(n):
        mkk = float(np.real(m_use[k + 1, k + 1]))
        f_k = omega_to_f_scalar(-mkk, syn.f0_hz, fbw)
        resonators.append({"k": k + 1, "m_kk": mkk,
                           "f_ghz": f_k / 1e9,
                           "f_offset_mhz": (f_k - syn.f0_hz) / 1e6})

    qe1 = qe2 = None
    ms1 = float(abs(m_use[0, 1]))
    mln = float(abs(m_use[n, n + 1]))
    if ms1 > _ZERO_TOL:
        qe1 = 1.0 / (fbw * ms1 * ms1)
    if mln > _ZERO_TOL:
        qe2 = 1.0 / (fbw * mln * mln)

    mainline, cross = [], []
    for i in range(m_use.shape[0]):
        for j in range(i + 1, m_use.shape[0]):
            v = m_use[i, j]
            if abs(v) < 1e-7:
                continue
            item = {"i": i, "j": j,
                    "m": float(np.real(v)) if is_real
                    else [float(np.real(v)), float(np.imag(v))],
                    "k_phys": float(np.real(v)) * fbw}
            if j == i + 1:
                mainline.append(item)
            else:
                cross.append(item)

    out = {
        "form": form,
        "n": int(n),
        "n2": int(m.shape[0]),
        "is_real": is_real,
        "matrix": [[round(float(np.real(v)), 6) if is_real
                    else [round(float(np.real(v)), 6), round(float(np.imag(v)), 6)]
                    for v in row] for row in m_show],
        "c_ports": [float(c_ports[0]), float(c_ports[1])],
        "fbw": float(fbw),
        "f0_ghz": float(syn.f0_hz / 1e9),
        "bw_mhz": float(syn.bw_hz / 1e6),
        "resonators": resonators,
        "qe1": None if qe1 is None else float(qe1),
        "qe2": None if qe2 is None else float(qe2),
        "mainline": mainline,
        "cross": cross,
        "notes": [
            "节点序：S, 1..N, L（S=0, L=N+1）",
            "响应 A = R + jΩ·C + jM；M_kk>0 表示该腔频率低于中心",
            "S21 相对 PZ 多项式口径差一个常数相位（90° 约定），幅度一致",
        ],
    }
    if extra:
        out.update(extra)
    if verify:
        out["verify"] = _verify(syn, m, c_ports)
    return out


def matrix_report(syn: Synthesis, form: str = "folded",
                  verify: bool = True) -> dict:
    """综合结果 -> 耦合矩阵报告（矩阵 + 每腔物理量 + 自校验）。

    form: "transversal" | "folded" | "arrow"
    物理量（窄带换算，FBW = bw/f0）：
      谐振器失谐   f_k = f(Ω = −M_kk)      （本口径 M_kk>0 表示频率偏低）
      腔间耦合系数 k_ij = FBW·M_ij
      端口外部 Q   Qe = 1/(FBW·M_S1²)（源端）、1/(FBW·M_LN²)（负载端）
    """
    if form not in ("transversal", "folded", "arrow"):
        raise ValueError("form 只支持 transversal / folded / arrow")
    m_t, c_ports, _poles = transversal_matrix(syn)
    if form == "transversal":
        m = m_t
    elif form == "folded":
        m = to_folded(m_t)
    else:
        m = to_arrow(to_folded(m_t))
    return _report_from_matrix(syn, m, c_ports, form, verify=verify)


def topology_report(syn: Synthesis, edges, *, verify: bool = True,
                    time_budget: float = 3.0) -> dict:
    """综合结果 -> **指定耦合节点**（如 1-3 / 1-4）的耦合矩阵报告。

    字段与 :func:`matrix_report` 完全一致，另加 ``method`` / ``rmse`` /
    ``achievable`` / ``edges``：拓扑外残差压不下去时 ``achievable=False``
    且 ``method="unrealizable"`` —— 那说明这组零点在这个拓扑上做不出来，
    界面必须照实说，不能拿一个「拓扑内对、响应不对」的矩阵去闭环。
    """
    real = realize_topology(syn, edges, time_budget=time_budget)
    return _report_from_matrix(
        syn, real["m"], real["c_ports"], "topology", verify=verify,
        extra={"method": real["method"], "rmse": float(real["rmse"]),
               "achievable": bool(real["achievable"]),
               "edges": [list(e) for e in real["edges"]]})
