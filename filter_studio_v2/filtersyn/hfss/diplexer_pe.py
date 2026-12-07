"""三端口（双工器）电路模型提取 —— Zhao & Wu, IEEE TMTT 2016 (§II–§V).

P. Zhao and K.-L. Wu, "Model-Based Vector-Fitting Method for Circuit Model
Extraction of Coupled-Resonator Diplexers," IEEE Trans. Microw. Theory Tech.,
vol. 64, no. 6, pp. 1787-1797, June 2016.

流水线，逐节对应论文：

  §II-A  端口相位去嵌入   deembed_phase_3p    每个端口的常数相位加载 theta_x
                                             加一小段传输线 l_x（论文 Fig.1/2）
  §II-B  S -> Y          s3_to_y3            Y = (I-S)(I+S)^-1，单位参考导纳
  §III   MVF             mvf3_fit            六个 Y 元素"共极点"联合拟合：
                                             自导纳用部分分式基，互导纳用
                                             "极点定位单项式"基 s^j/prod(s-a_k)，
                                             把分子阶数钉成拓扑给出的 Nz
  §IV    横向矩阵        transversal_3p      M_kk = j*a_k，端口耦合由留数的
                                             rank-1 分解给出
  §V     相似变换        rotate_to_topology  只在谐振器节点之间做 Givens 旋转

和两端口 VFSp 的分工
--------------------
VFSp 在 S 域拟合（S21 分子满 N 阶，再挑 Nz 个实频零点）。这条路对双工器
行不通：双工器是三端口高阶系统，两个信道互相当对方的失谐负载，S 域模型的
分子阶数不再由"零点个数"决定。MVF 改在 Y 域拟合 —— Y 的极点就是网络极点，
Y 的分子阶数由拓扑直接给出（自导纳 N 阶、互导纳 = 该路径的传输零点数）。

节点编号（全文统一）
--------------------
0, 1, 2 = P1(公共口), P2(信道 1 输出), P3(信道 2 输出)
3 .. N+2 = 谐振器。旋转的支点只能取谐振器节点（论文 §V：i,j ≠ 1,2,3）。

约定与 diplexer.diplexer_response 完全一致，所以综合出来的矩阵可以直接
拿来做回环验证：

    A = G + j*Omega*C + j*M      G = 1 在端口节点，C = 1 在谐振器节点
    S[i,i] = -1 + 2*Ainv[i,i]    S[i,j] = 2*Ainv[i,j]

由此（Schur 补）Y_net = (I+S)^-1 (I-S)，与论文 (2) 的
Y = j*Mp + Mpn (s*I + j*Mn)^-1 Mpn^T 是同一个量 —— 两边的谐振器块都是
s*I + j*Mn，所以 M_kk = j*a_k，留数 r_pqk = Mpn(p,k)*Mpn(q,k) 直接可用。
"""
from __future__ import annotations

import numpy as np

from .pe_core import _init_poles, lowpass_freq

# 六个 Y 元素的固定顺序：11, 12, 13, 22, 23, 33
Y_KEYS = ("y11", "y12", "y13", "y22", "y23", "y33")
_I_SELF = (0, 3, 5)                       # y11, y22, y33
_I_TRANS = {1: 0, 2: 1, 4: 2}             # y12->nz12, y13->nz13, y23->nz23
# 论文只对 Y12 / Y13 加权：Y23 是隔离量，本来就埋在噪声底下，再加权就是把
# 噪声放大（§III-B 最后一句）。
_WEIGHTED = (1, 2)


# ---------------------------------------------------------------------------
# §II-A  端口相位去嵌入
# ---------------------------------------------------------------------------
def deembed_phase_3p(omega, S, alpha=None, N=0, extra_order=3, line=2.0,
                     iters=18):
    """剥离【已知】的每端口相位 / 幅度加载（端口校准）。

    端口加载是一个对角全通规范因子 ``D = diag(alpha_0, alpha_1, alpha_2)``
    （``|alpha_p| = 1``），作用为 ``S_meas = D S D``（按元素乘）。

    **重要**：单凭一个 S 矩阵无法唯一确定每端口的相位加载 —— 它是和节点符号
    翻转同类的连续规范自由度，耦合矩阵的紧致性、极点留数结构对它严格不变
    （见 `tests/test_diplexer_pe.py::test_deembed_recovers_phase` 的推导）。
    所以加载必须来自校准标准（已知的传输线长度）或由调用方显式提供 `alpha`；
    没有它时本函数是一个**安全空操作**，绝不改动数据（旧实现用反射 VF 估
    算出的 alpha 幅度并非 1，会把数据幅度也破坏掉，那才是真正的 bug）。

    已知每端口 ``alpha_p = e^{2j*phi_p}``（反射走往返）时，剥离为

        S'_pp = S_pp / alpha_p
        S'_pq = S_pq / sqrt(alpha_p * alpha_q)

    反射除整段（往返），传输除几何平均（单程）。`reembed_3p` 把它放回原始
    s3p，使模型曲线能跟实测比较。

    Parameters
    ----------
    alpha : (3,) 或 (m, 3) 复数，每端口加载因子（可随频率变）。None 时空操作。

    Returns
    -------
    (S_de, info)  info["alpha_mag"] / info["alpha_phase"] 供 reembed_3p 用
    """
    omega = np.asarray(omega, dtype=float)
    S = np.asarray(S, dtype=complex)
    if S.ndim != 3 or S.shape[1:] != (3, 3):
        raise ValueError("S 必须是 (m, 3, 3)")

    if alpha is None:
        info = {
            "ports": [],
            "alpha_mag": (1.0, 1.0, 1.0),
            "alpha_phase": (np.zeros(omega.size),) * 3,
            "applied": False,
        }
        return S.copy(), info

    alpha = np.asarray(alpha, dtype=complex)
    if alpha.ndim == 1:
        if alpha.size != 3:
            raise ValueError("alpha 必须是长度为 3 的每端口加载")
        alpha = np.broadcast_to(alpha, (omega.size, 3)).copy()
    elif alpha.shape != (omega.size, 3):
        raise ValueError("alpha 形状应为 (3,) 或 (len(om), 3)")
    # 全通加载幅度应为 1；防御性地裁掉偏离，避免放大噪声
    mags = np.maximum(np.abs(alpha), 1e-12)
    phases = np.unwrap(np.angle(alpha), axis=0)

    S_de = np.empty_like(S)
    for p in range(3):
        for q in range(3):
            if p == q:
                S_de[:, p, q] = (S[:, p, q] / mags[:, p]
                                 * np.exp(-1j * phases[:, p]))
            else:
                S_de[:, p, q] = (S[:, p, q]
                                 / np.sqrt(mags[:, p]) / np.sqrt(mags[:, q])
                                 * np.exp(-1j * (phases[:, p] + phases[:, q])
                                          * 0.5))
    info = {
        "ports": [],
        "alpha_mag": tuple(np.max(mags, axis=0)),
        "alpha_phase": tuple(phases.T),   # 3 个 (len(om),) 数组，每端口一条
        "applied": True,
    }
    return S_de, info


def reembed_3p(S_model, dinfo):
    """把模型曲线放回到原始（未去嵌）的 s3p 上 —— 跟 reembed 同理。

    提取出来的矩阵描述的是"去掉端口加载之后"的网络，那不是 s3p 里画的东西。
    乘回 alpha 之后，"实测"和"拟合"才是同一个量。
    """
    if not dinfo or "alpha_mag" not in dinfo:
        return S_model
    mags, phases = dinfo["alpha_mag"], dinfo["alpha_phase"]
    out = np.empty_like(np.asarray(S_model, dtype=complex))
    for p in range(3):
        for q in range(3):
            if p == q:
                out[:, p, q] = S_model[:, p, q] * mags[p] * np.exp(1j * phases[p])
            else:
                out[:, p, q] = (S_model[:, p, q] * np.sqrt(mags[p])
                                * np.sqrt(mags[q])
                                * np.exp(1j * (phases[p] + phases[q]) * 0.5))
    return out


# ---------------------------------------------------------------------------
# §II-B  S <-> Y
# ---------------------------------------------------------------------------
def s3_to_y3(S):
    """(m,3,3) S -> Y，单位参考导纳（Y = (I+S)^-1 (I-S)）。

    谐振点上 (I+S) 接近奇异，此时用 lstsq 取最小范数解，不让它抛异常 ——
    那个频点的 Y 本来就趋于无穷，拟合里它会被权重压下去。
    """
    S = np.asarray(S, dtype=complex)
    if S.ndim == 2:
        S = S[None, ...]
    m = S.shape[0]
    eye = np.eye(3)
    Y = np.empty((m, 3, 3), dtype=complex)
    for k in range(m):
        rhs = eye - S[k]
        try:
            Y[k] = np.linalg.solve(eye + S[k], rhs)
        except np.linalg.LinAlgError:
            Y[k] = np.linalg.lstsq(eye + S[k], rhs, rcond=None)[0]
    return Y


def y3_to_s3(Y):
    """(m,3,3) Y -> S（上式的逆）。"""
    Y = np.asarray(Y, dtype=complex)
    if Y.ndim == 2:
        Y = Y[None, ...]
    m = Y.shape[0]
    eye = np.eye(3)
    S = np.empty((m, 3, 3), dtype=complex)
    for k in range(m):
        rhs = eye - Y[k]
        try:
            S[k] = np.linalg.solve(eye + Y[k], rhs)
        except np.linalg.LinAlgError:
            S[k] = np.linalg.lstsq(eye + Y[k], rhs, rcond=None)[0]
    return S


# ---------------------------------------------------------------------------
# 响应（diplexer_response 的复数矩阵版本）
# ---------------------------------------------------------------------------
def cm_response_3p(M, omega, ports=(0, 1, 2)):
    """三端口 S 参数。M 允许是复数（提取出来的矩阵带损耗）。"""
    M = np.asarray(M, dtype=complex)
    n = M.shape[0]
    omega = np.atleast_1d(np.asarray(omega, dtype=float))
    pr = list(ports)
    g = np.zeros((n, n))
    c = np.eye(n)
    for p in pr:
        g[p, p] = 1.0
        c[p, p] = 0.0
    k = len(pr)
    # 整批求逆 —— 响应域拟合（LM）每次迭代要算几十条曲线，逐点循环根本跑不完
    a = (g[None, :, :] + (1j * omega)[:, None, None] * c[None, :, :]
         + 1j * M[None, :, :])
    sub = np.linalg.inv(a)[:, pr, :][:, :, pr]
    return -np.eye(k)[None, :, :] + 2.0 * sub


def _cm_response_3p_safe(M, omega, ports=(0, 1, 2)):
    """`cm_response_3p` 的逐点（2D 求逆）版本。

    批量 3D ``np.linalg.inv`` 在 OpenBLAS 多线程下偶发段错误（Heisenbug）；
    响应域拟合的 LM 每轮要算几十条曲线、反复触发，是崩溃的主要来源。逐点
    求逆只用 2D 逆（极稳定），把崩溃概率降到 0，代价是稍慢 —— 只给 LM 内部
    用。"""
    M = np.asarray(M, dtype=complex)
    n = M.shape[0]
    omega = np.atleast_1d(np.asarray(omega, dtype=float))
    pr = list(ports)
    g = np.zeros((n, n))
    c = np.eye(n)
    for p in pr:
        g[p, p] = 1.0
        c[p, p] = 0.0
    k = len(pr)
    out = np.empty((omega.size, k, k), dtype=complex)
    eye_k = np.eye(k)
    for t, w in enumerate(omega):
        a = g + (1j * w) * c + 1j * M
        ainv = np.linalg.inv(a)
        out[t] = -eye_k + 2.0 * ainv[np.ix_(pr, pr)]
    return out


# ---------------------------------------------------------------------------
# §III  MVF
# ---------------------------------------------------------------------------
def _poly_others(a, k):
    """prod_{m != k} (s - a_m) 的系数（降幂），长度 N。"""
    return np.poly(np.delete(a, k))


def _den_tilde(a, ctil):
    """sigma(s)*prod(s-a_k) = prod(s-a_k) + sum_k ctil_k*prod_{m!=k}(s-a_m)。"""
    den = np.poly(a)
    out = np.array(den, dtype=complex)
    n = a.size
    for k in range(n):
        oth = _poly_others(a, k)                    # 长度 N
        out[1:] += ctil[k] * oth                    # 对齐到 N+1（前面补 0）
    return out


def _safe_arctan(z):
    """复数 arctan，避开 +-1j 的分支点。"""
    z = complex(z)
    if abs(z.imag) > 0.999 and abs(z.imag) < 1.001 and abs(z.real) < 1e-6:
        z = complex(z.real + 1e-6, z.imag)
    if abs(z) > 1e3:
        return np.pi / 2.0 - np.arctan(1.0 / z)
    return np.arctan(z)


def _column_scaled_lstsq(amat, bvec):
    """列归一化后最小二乘，再把尺度还原回系数上。"""
    amat = np.asarray(amat, dtype=complex)
    bvec = np.asarray(bvec, dtype=complex)
    scale = np.sqrt(np.sum(np.abs(amat) ** 2, axis=0))
    scale[scale < 1e-300] = 1.0
    sol, *_ = np.linalg.lstsq(amat / scale[None, :], bvec, rcond=None)
    return sol / scale


def mvf3_fit(s, Y, N, nz, iters=25, weight=True, poles=None,
             pole_span=None, return_detail=False, drop_rel=1e3,
             min_damping=None):
    """论文 §III 式 (11)：六个 Y 元素共极点的 MVF 拟合。

    Parameters
    ----------
    s : (m,) 复频率 j*Omega
    Y : (6, m) 或 (m, 3, 3) —— 顺序 [y11, y12, y13, y22, y23, y33]
    N : 网络阶数（谐振器个数）
    nz : (nz12, nz13, nz23) 三个互导纳的分子阶数（= 各路径的传输零点数）
    weight : 是否对 Y12/Y13 加 1/sqrt(|Y|) 权重（论文式 (8)(12)）
    poles : 初始极点，None 时按论文 §III-A 的建议自动生成
    pole_span : (lo, span) 初始极点的虚部覆盖范围

    Returns
    -------
    (poles, res, const, info)
        poles : (N,) 拟合出的系统极点
        res   : (6, N) 留数 r_pqk
        const : (6,) 常数项 K_pq（自导纳有，互导纳为 0）
        info  : 收敛过程
    """
    s = np.asarray(s, dtype=complex).ravel()
    Y = np.asarray(Y, dtype=complex)
    if Y.ndim == 3:
        m = Y.shape[0]
        Yf = np.empty((6, m), dtype=complex)
        Yf[0] = Y[:, 0, 0]
        Yf[1] = Y[:, 0, 1]
        Yf[2] = Y[:, 0, 2]
        Yf[3] = Y[:, 1, 1]
        Yf[4] = Y[:, 1, 2]
        Yf[5] = Y[:, 2, 2]
        Y = Yf
    if Y.ndim != 2 or Y.shape[0] != 6:
        raise ValueError("Y 必须是 (6, m)（顺序 11,12,13,22,23,33）或 (m,3,3)")
    # 无耗网络的 Y 在 j*Omega 轴上有真极点（就是网络极点）。采样点恰好落在
    # 极点上时那里是 1/0（实测读到 4e16），附近的点则是 1/|Omega-Omega_p| 的
    # 巨大值 —— 这两类都会在不带权重的自导纳方程里一家独大，把整个最小二乘
    # 带跑（实测：11 个极点全跑到带外，紧致性 2.45）。按"相对中位数"剔除：
    # 有耗器件的 |Y| 峰值约 1/delta（几千量级，实测 1254），不会被误伤。
    m_all = s.size
    peak = np.max(np.abs(Y), axis=0)
    finite = np.isfinite(peak) & np.all(np.isfinite(Y), axis=0)
    ref = float(np.median(peak[finite])) if finite.any() else 1.0
    lim = max(float(drop_rel) * ref, 1e3)
    keep = finite & (peak < lim)
    dropped = int(m_all - int(keep.sum()))
    if int(keep.sum()) < 8 * N + 12:
        keep = finite
        dropped = int(m_all - int(keep.sum()))
    s, Y = s[keep], Y[:, keep]

    m = s.size
    N = int(N)
    nz = tuple(int(v) for v in nz)
    if any(v >= N for v in nz):
        raise ValueError("互导纳分子阶数必须小于网络阶数 N")

    if poles is None:
        if pole_span is None:
            im = np.imag(s)
            lo, hi = float(np.min(im)), float(np.max(im))
            pole_span = (lo, hi - lo)
        poles = _init_poles(N, float(pole_span[0]), float(pole_span[1]))
    a = np.array(poles, dtype=complex)

    # 默认不加阻尼地板：把极点钉离虚轴会让留数不再 rank-1（紧致性 2.45），
    # 拼出来的横向矩阵就不对了。留着这个参数只是为了方便做数值实验。
    dmin = float(min_damping or 0.0)

    wmat = {}
    for t in _WEIGHTED:
        if weight:
            wmat[t] = 1.0 / np.sqrt(np.maximum(np.abs(Y[t]), 1e-30))
        else:
            wmat[t] = np.ones(m)

    ncol_self = N + 1
    ncol_tr = [nz[0] + 1, nz[1] + 1, nz[2] + 1]
    offs = [0] * 6
    total = 0
    for t in range(6):
        offs[t] = total
        total += ncol_self if t in _I_SELF else ncol_tr[_I_TRANS[t]]
    ncol = total + N

    log = []
    best = None
    sigma = None
    for it in range(int(iters)):
        # ---- 基函数 ----
        d = s[:, None] - a[None, :]
        # 极点恰好落在采样点上时 1/(s-a) 是无穷；把零点挪开一个极小量即可
        # （起始极点按虚部等分排布时，Omega=0 这个采样点几乎必然被命中）。
        d = np.where(np.abs(d) < 1e-9, 1e-9 * (1.0 + 1j), d)
        prod = np.prod(d, axis=1)
        a2 = 1.0 / d                                   # m x N  部分分式（无常数项）
        a1 = np.hstack([a2, np.ones((m, 1))])          # m x (N+1)
        basis = {}
        for t in range(6):
            if t in _I_SELF:
                basis[t] = a1
            else:
                jj = _I_TRANS[t]
                kmax = nz[jj]
                cols = [s ** k / prod for k in range(kmax + 1)]
                basis[t] = np.vstack(cols).T           # m x (nz+1)

        rows = []
        rhs = []
        for t in range(6):
            wv = wmat.get(t, np.ones(m))
            b = basis[t] * wv[:, None]
            left = np.zeros((m, ncol), dtype=complex)
            left[:, offs[t]:offs[t] + b.shape[1]] = b
            left[:, total:] = -wv[:, None] * Y[t][:, None] * a2
            rows.append(left)
            rhs.append(wv * Y[t])
        amat = np.vstack(rows)
        bvec = np.concatenate(rhs)

        x = _column_scaled_lstsq(amat, bvec)
        ctil = x[total:]
        # ---- 极点重定位（论文式 (6)(7)）----
        a_basis = a                       # 这一轮的基函数是用这组极点搭的
        anew = np.linalg.eigvals(np.diag(a) - np.ones((N, 1)) * ctil[None, :])
        # 不稳定极点翻到左半平面（Gustavsen 的标准做法）
        bad = np.real(anew) > 0
        if np.any(bad):
            anew = np.where(bad, -np.real(anew) + 1j * np.imag(anew), anew)
        # 最小阻尼地板：无耗网络的极点正好落在 j*Omega 轴上，而采样点离它
        # 可能只有 1e-3 —— 那时基函数 1/(s-a) 本身就是 1e3~1e16，最小二乘被
        # 它自己主导（实测：只剔数据点没用，11 个极点全飞到带外）。把极点到
        # 轴的距离钉在 dmin 上，基函数就有界了。有耗器件的 Re(a) = -delta
        # （实测 -0.002）远比 -1e-3 更负，不会被这条改动碰到。
        re = np.real(anew)
        too_small = re > -dmin
        if np.any(too_small):
            anew = np.where(too_small, -dmin + 1j * np.imag(anew), anew)
        move = float(np.max(np.abs(anew - a))) if it else float("inf")
        a = anew

        # 挑"哪一轮最好"不能看带权的最小二乘残差：Y12/Y13 那两行是按
        # 1/sqrt(|Y|) 加权的，加权残差小只说明相对拟合好，而极点可能还远在
        # 别处（实测：第 0 轮加权残差 5e-14 最小，极点却全错）。这里直接把
        # 模型在采样点上算一遍、跟数据比无权重的相对误差 —— 代价只有一次
        # m*N 的矩阵乘，但它说的才是"这组极点/留数能不能复现数据"。
        sig = 1.0 + a2 @ ctil
        model = np.empty((6, m), dtype=complex)
        for t in range(6):
            model[t] = (basis[t] @ x[offs[t]:offs[t] + basis[t].shape[1]]) / sig
        wt = np.abs(Y) ** 2
        rel = float(np.sqrt(np.sum(np.abs(model - Y) ** 2)
                            / max(np.sum(wt), 1e-300)))
        wres = float(np.sqrt(np.mean(np.abs(amat @ x - bvec) ** 2)))
        # 光看复现误差还不够：抵消型留数也能把数据复现得很好（实测 loss=1e-3
        # 那一轮相对误差 2e-15，紧致性却 0.7 —— 那种解拼不出横向矩阵）。
        # 紧致性是"能不能写成耦合矩阵"的判据，必须一起看。
        _p, _r, _c = _residues_from(x, a_basis, ctil, N, nz, offs)
        comp = compactness_defect(_r)
        log.append({"iter": it, "resid": wres, "rel": rel, "pole_move": move,
                    "max_ctil": float(np.max(np.abs(ctil))),
                    "compact": comp})
        good = comp <= 1e-6
        cand = (rel, comp, x.copy(), a_basis.copy(), ctil.copy(), it)
        if best is None:
            best = cand
        elif good and best[1] > 1e-6:
            best = cand                       # 物理可实现的解优先
        elif good == (best[1] <= 1e-6) and rel < best[0]:
            best = cand

    rel, comp, x, a, ctil, it_best = best
    p, res, const = _residues_from(x, a, ctil, N, nz, offs)

    info = {"iters": len(log), "log": log, "resid": rel, "compactness": comp,
            "best_iter": it_best, "n_dropped": dropped, "n_used": int(m)}
    if return_detail:
        info["den"] = den
        info["numerators"] = True
    return p, res, const, info


def _residues_from(x, a, ctil, N, nz, offs):
    """把 MVF 的系数（+ 极点 a、分母留数 ctil）转成极点/留数形式。

    刻意绕开 np.poly / np.roots：把 11 个根展成多项式系数再求根，在极点跨
    几个数量级时会把极点算飞（实测：真极点全在虚轴上，poly->roots 往返之后
    跑出 Re(a)=+0.2 的极点，拟合残差仍是 1e-13，但留数不再 rank-1，横向
    矩阵的响应差 3.5）。这里只用"乘积"和"特征值"，没有系数<->根的往返。

    sigma(s) = 1 + Σ_k ctil_k/(s-a_k) = Π(s-a*_k)/Π(s-a_k)，
    所以有效分母就是 Π(s - a*_k)，而 a* 用特征值算（稳定）。
    """
    N = int(N)
    p = np.linalg.eigvals(np.diag(a) - np.ones((N, 1)) * ctil[None, :])
    p = np.asarray(p, dtype=complex)
    dden = np.array([np.prod(p[k] - np.delete(p, k)) for k in range(N)],
                    dtype=complex)
    # 自导纳分子 N(s) = d*Π(s-a_m) + Σ_j c_j Π_{m≠j}(s-a_m)
    prod_all = np.array([np.prod(p[k] - a) for k in range(N)], dtype=complex)
    prod_oth = np.array([[np.prod(np.delete(p[k] - a, j)) for j in range(N)]
                         for k in range(N)], dtype=complex)
    res = np.zeros((6, N), dtype=complex)
    const = np.zeros(6, dtype=complex)
    for t in range(6):
        if t in _I_SELF:
            c = x[offs[t]:offs[t] + N]
            d0 = x[offs[t] + N]
            const[t] = d0
            num = d0 * prod_all + prod_oth @ c
        else:
            jj = _I_TRANS[t]
            c = x[offs[t]:offs[t] + nz[jj] + 1]
            num = np.zeros(N, dtype=complex)
            for j in range(nz[jj] + 1):
                num = num + c[j] * p ** j
        res[t] = np.where(np.abs(dden) > 1e-300, num / dden, 0.0)
    return p, res, const


def compactness_defect(res):
    """论文式 (15) 的偏离量：r12^2 = r11*r22 等，逐极点返回最大相对误差。

    留数的"紧致性"没有在 MVF 里显式约束 —— 论文说只要端口相位去嵌得干净，
    实测数据上它会自动满足（§IV）。所以这个量是**诊断**，不是优化目标：
    数值明显偏大（> 1e-3）说明相位去嵌或阶数选错了。
    """
    res = np.asarray(res, dtype=complex)
    worst = 0.0
    for k in range(res.shape[1]):
        # 归一化用该极点最大的自留数，而不是被比较的那一项本身 —— 有的极点
        # 对某个端口几乎不耦合（如只属于一个信道的极点），拿 1e-17 量级的量
        # 做分母会把浮点噪声报成 100% 的失配。
        scale = max(abs(res[0, k]), abs(res[3, k]), abs(res[5, k]), 1e-300)
        for i, ii, jj in ((1, 0, 3), (2, 0, 5), (4, 3, 5)):
            lhs = res[i, k] ** 2
            rhs = res[ii, k] * res[jj, k]
            worst = max(worst, abs(lhs - rhs) / (scale * scale))
    return float(worst)


# ---------------------------------------------------------------------------
# §IV  三端口横向矩阵
# ---------------------------------------------------------------------------
def transversal_3p(poles, res, const):
    """论文 §IV 式 (14)：由极点/留数搭出三端口横向耦合矩阵。

    M_kk = j*a_k                       （谐振器自耦合）
    M_P,k 由留数的 rank-1 分解给出：   M_P1,k^2 = r11k, M_P1,k*M_P2,k = r12k ...
    M_Pp,Pq = K_pq / j                 （端口直接耦合块）

    取哪个自留数做开方由 |r| 最大者决定（论文给的三分支），这样数值上最稳。

    Returns
    -------
    (N+3, N+3) 复数矩阵，节点 0/1/2 是 P1/P2/P3
    """
    poles = np.asarray(poles, dtype=complex).ravel()
    res = np.asarray(res, dtype=complex)
    const = np.asarray(const, dtype=complex).ravel()
    n = poles.size
    M = np.zeros((n + 3, n + 3), dtype=complex)
    for k in range(n):
        node = 3 + k
        M[node, node] = 1j * poles[k]
        r11, r22, r33 = res[0, k], res[3, k], res[5, k]
        mags = (abs(r11), abs(r22), abs(r33))
        which = int(np.argmax(mags))
        if which == 0:
            root = np.sqrt(r11)
            M[0, node] = root
            M[1, node] = res[1, k] / root
            M[2, node] = res[2, k] / root
        elif which == 1:
            root = np.sqrt(r22)
            M[1, node] = root
            M[0, node] = res[1, k] / root
            M[2, node] = res[4, k] / root
        else:
            root = np.sqrt(r33)
            M[2, node] = root
            M[0, node] = res[2, k] / root
            M[1, node] = res[4, k] / root
        M[node, 0] = M[0, node]
        M[node, 1] = M[1, node]
        M[node, 2] = M[2, node]
    # 端口块：K = j*Mp  =>  Mp = K/j
    for p in range(3):
        M[p, p] = const[[0, 3, 5][p]] / 1j
    M[0, 1] = M[1, 0] = const[1] / 1j
    M[0, 2] = M[2, 0] = const[2] / 1j
    M[1, 2] = M[2, 1] = const[4] / 1j
    return M


# ---------------------------------------------------------------------------
# §V  相似变换
# ---------------------------------------------------------------------------
def _rot(n, i, j, c, s):
    R = np.eye(n, dtype=complex)
    R[i, i] = c
    R[i, j] = s
    R[j, i] = -s
    R[j, j] = c
    return R


def rotate(M, i, j, c=None, s=None, theta=None):
    """M' = R M R^T，R 是 (i,j) 平面上的 Givens 旋转（复数角时用转置而非共轭转置）。"""
    M = np.asarray(M, dtype=complex)
    if theta is not None:
        c = np.cos(theta)
        s = np.sin(theta)
    R = _rot(M.shape[0], int(i), int(j), complex(c), complex(s))
    return R @ M @ R.T


def theta_zero_ij(M, i, j):
    """消掉 M[i,j] 的旋转角：tan(2*theta) = 2*M_ij / (M_ii - M_jj)。"""
    den = complex(M[i, i]) - complex(M[j, j])
    num = 2.0 * complex(M[i, j])
    if abs(den) < 1e-300:
        if abs(num) < 1e-300:
            return None
        return np.pi / 4.0 + 0j
    return 0.5 * _safe_arctan(num / den)


def c_s_zero_port(M, p, i, j):
    """旋转 (i,j) 把端口 p 对节点 j 的耦合并进节点 i（M'[p,j] = 0）。

    直接用 c = M_pi/r, s = M_pj/r（r^2 = M_pi^2 + M_pj^2）构造，不走 arctan，
    复矩阵也没有分支问题。r 的符号取让它跟 M_pi 同相的那一支。
    """
    x = complex(M[p, i])
    y = complex(M[p, j])
    r2 = x * x + y * y
    if abs(r2) < 1e-300:
        return None
    r = np.sqrt(r2)
    if np.real(r * np.conj(x)) < 0:
        r = -r
    return x / r, y / r


def topology_residual(M, port_nodes, allowed, n_res_hint=None):
    """目标拓扑的偏离量：不该有的 I/O 耦合 + 不该有的谐振器间耦合。

    port_nodes : {0: [i, ...], 1: [...], 2: [...]} 每个端口允许连到的谐振器
    allowed    : 允许存在的谐振器-谐振器边 (i, j), i < j
    """
    M = np.asarray(M, dtype=complex)
    n = M.shape[0]
    worst = 0.0
    total = 0.0
    for p in range(3):
        ok = set(int(v) for v in port_nodes.get(p, ()))
        for q in range(3, n):
            if q not in ok:
                worst = max(worst, abs(M[p, q]))
                total += abs(M[p, q]) ** 2
    allowed = set((min(a, b), max(a, b)) for a, b in allowed)
    for i in range(3, n):
        for j in range(i + 1, n):
            if (i, j) not in allowed:
                worst = max(worst, abs(M[i, j]))
                total += abs(M[i, j]) ** 2
    return float(worst), float(np.sqrt(total))


def rotate_to_topology(M, port_nodes, allowed, tol=1e-8, max_pass=60):
    """论文 §V：把横向矩阵旋转到目标拓扑。

    三步（论文 §V-A）：
      Step 1  消掉不存在的 I/O 耦合 —— 这一步会在谐振器之间造出交叉耦合
      Step 2  消掉两个信道之间不该有的交叉耦合 —— 之后矩阵分块
      Step 3  各信道块内再用滤波器那套成熟配方

    Step 1 和 Step 2 会互相破坏（消端口耦合的旋转支点必然含端口已连接的节点，
    会重新散布别的端口的耦合），所以实现成交替投影：反复做 Step1/Step2，
    取历史上残差最小的一次。

    关键约束（推导见下）：支点 (i,j) 保持端口 p 的耦合支撑不变，当且仅当
    i 和 j 对 p 而言"同为允许或同为不允许"。因为
        m'_p[q] = sum_b m_p[b] R[q, b]
    而 R[q,b] 只在 q,b in {i,j} 或 q==b 时非零。所以 Step 2 只允许用满足该
    条件的支点 —— 这正是"为什么端口节点不能进支点"的严格版本。
    """
    M = np.asarray(M, dtype=complex)
    n = M.shape[0]
    port_nodes = {int(k): [int(v) for v in vs]
                  for k, vs in port_nodes.items()}
    allowed = set((min(a, b), max(a, b)) for a, b in allowed)
    nodes = list(range(3, n))

    def safe_pair(i, j):
        for vs in port_nodes.values():
            if (i in vs) != (j in vs):
                return False
        return True

    best = (np.inf, M.copy(), 0)
    for it in range(int(max_pass)):
        # ---- Step 1：I/O 耦合 ----
        for p in range(3):
            acc = port_nodes[p][0]
            ok = set(port_nodes[p])
            for q in nodes:
                if q in ok or abs(M[p, q]) <= tol:
                    continue
                cs = c_s_zero_port(M, p, acc, q)
                if cs is None:
                    continue
                M = rotate(M, acc, q, c=cs[0], s=cs[1])
        # ---- Step 2：不该有的谐振器间耦合 ----
        bad = []
        for i in nodes:
            for j in nodes:
                if j <= i:
                    continue
                if (i, j) in allowed or not safe_pair(i, j):
                    continue
                if abs(M[i, j]) > tol:
                    bad.append((abs(M[i, j]), i, j))
        bad.sort(reverse=True)
        for _v, i, j in bad:
            th = theta_zero_ij(M, i, j)
            if th is None:
                continue
            M = rotate(M, i, j, theta=th)
        w, t = topology_residual(M, port_nodes, allowed)
        if t < best[0]:
            best = (t, M.copy(), it + 1)
        if w <= tol:
            break
    worst, tot = topology_residual(best[1], port_nodes, allowed)
    info = {"worst": worst, "residual": tot, "passes": best[2],
            "ok": worst <= max(tol, 1e-6)}
    return best[1], info


# ---------------------------------------------------------------------------
# 目标拓扑：横向 -> 目标（论文 §V 的"做对"版本）
# ---------------------------------------------------------------------------
def _bilinear_gram_schmidt(vecs, tol=1e-10):
    """（双线性）Gram-Schmidt：<a,b> = a·b = Σ a_i b_i，不用共轭。"""
    out = []
    for v in vecs:
        w = np.array(v, dtype=complex)
        for u in out:
            w = w - (w @ u) * u
        n2 = w @ w
        if abs(n2) < tol:
            continue
        out.append(w / np.sqrt(n2))
    return out


def _port_rows(T):
    """端口 p 只允许连到 A_p 时，R 的第 A_p 行 = v_p/sqrt(v_p·v_p)。

    T' = T R^T 的第 p 行要 ∝ e_{A_p}，即 R v_p = β_p e_{A_p}（v_p = T[p,:]^T），
    于是 R 的那一行就是 v_p 归一化。β_p² = v_p·v_p = Σ_k r_pp,k。

    关键：三个端口的锚点行必须彼此**双线性正交**（相似变换用 R.T 而非 R.H，
    正交条件是 a·b 而非 a·conj(b)）。不这样做，一个端口的锚点节点会带上对另外
    两个端口的寄生耦合，下游 LM 要同时消掉多个交叉项常常被过度约束而发散——
    对"公共口同时喂两个信道"的并联结是致命的（实测横向矩阵对角炸到 1e4 量级）。
    """
    raw, beta = [], []
    for p in range(3):
        v = np.asarray(T[p, :], dtype=complex)
        sp = v @ v
        beta.append(np.sqrt(sp) if abs(sp) > 1e-300 else 0.0 + 0j)
        raw.append(v / beta[-1] if abs(beta[-1]) > 1e-300
                   else np.zeros(v.size, complex))
    # 双线性 Gram-Schmidt（<a,b> = a·b，不用共轭）
    out = []
    for k in range(3):
        w = raw[k].copy()
        for j in range(k):
            w = w - (w @ out[j]) * out[j]
        n2 = w @ w
        out.append(w / np.sqrt(n2) if abs(n2) > 1e-300 else raw[k])
    return out, np.array(beta)


def _complement_basis(rows, nn, want):
    """{w : w·v_p = 0 对所有 p} 的一组（双线性）标准正交基，取 `want` 个。"""
    cand = []
    for i in range(nn):
        w = np.zeros(nn, dtype=complex)
        w[i] = 1.0
        for v in rows:
            w = w - (w @ v) * v
        cand.append(w)
    return _bilinear_gram_schmidt(cand)[:want]


def _givens_product(theta, nn, pairs):
    R = np.eye(nn, dtype=complex)
    for (i, j), th in zip(pairs, theta):
        c, s = np.cos(th), np.sin(th)
        G = np.eye(nn, dtype=complex)
        G[i, i] = c
        G[i, j] = s
        G[j, i] = -s
        G[j, j] = c
        R = G @ R
    return R


def transversal_to_topology(M_tr, port_nodes, allowed, order=None,
                            iters=400, restarts=3, seed=None, tol=1e-10):
    """把三端口横向矩阵变换到目标拓扑（论文 §V 的实现）。

    横向矩阵 M = [[Mp, T],[T^T, Λ]]（Λ 对角）。相似变换只在谐振器子空间上做
    R（复数正交，R R^T = I）：

        T' = T R^T       支撑在"允许"的列上
        B  = R Λ R^T     目标稀疏

    端口那三行是**解析**定死的（见 _port_rows），不用搜：这是端口约束的全部
    内容，也是这个参数化能把 110 个未知降到几十个的原因。剩下的行只需要在
    W = {w : w·v_p = 0} 里取一组正交基，再让 O(len(slots)) 去混合。

    某个端口允许连到多个节点时（理想并联结的公共口同时连两个信道首级），
    再补一个 Givens 角给每多出来的那个节点 —— 它把端口耦合在 A_p 内部分配。

    因为 R 是正交的，Λ 的特征值（也就是响应）由构造保证不变：优化过程中响应
    始终精确，要搜的只有稀疏性。这跟"先旋转再拿响应域拟合补"完全不同 ——
    后者一旦旋转没转干净，响应就已经被破坏了。

    Returns
    -------
    (M_new, info)
    """
    from ..generalized import _lm

    M_tr = np.asarray(M_tr, dtype=complex)
    n2 = M_tr.shape[0]
    nn = n2 - 3
    if order is not None:
        M0 = reorder(M_tr, list(order))
    else:
        M0 = M_tr
    pn = {int(k): [int(v) - 3 for v in vs] for k, vs in port_nodes.items()}
    al = set((min(a, b) - 3, max(a, b) - 3) for a, b in allowed)
    T = M0[:3, 3:]
    lam = np.diag(M0)[3:]

    rows, beta = _port_rows(T)
    taken = {pn[p][0]: p for p in range(3)}
    slots = [i for i in range(nn) if i not in taken]
    free_n = len(slots)
    if free_n < 1:
        raise ValueError("拓扑至少需要 1 个非端口节点")
    W = np.array(_complement_basis(rows, nn, free_n))
    if W.shape[0] != free_n:                                 # pragma: no cover
        raise ValueError("端口耦合向量退化，无法构造补空间")

    # 初始矩阵 R0：锚点行放"正交化后的端口方向"，其余放补空间基 —— 这是一组
    # 正交基，且端口约束（R0 的锚点行 ⊥ 其它端口的耦合向量）由构造保证成立。
    # 真正把横向矩阵拧进目标稀疏拓扑，需要在**整个**谐振器子空间（含锚点方向）
    # 上做相似变换：只转 slot 子空间（旧实现，自由度只有 C(free_n,2)）自由度不够，
    # 并联结这种"公共口同时喂两个信道"的拓扑拧不进去，只会卡在局部极小
    # （实测 topology rms ~3e-2、横向矩阵对角炸到 1e4）。这里改成对全部 nn 个
    # 谐振器节点做 Givens 旋转（自由度 C(nn,2)），仍从 R0 出发，端口约束由损失
    # 项维持，谐振器块稀疏由旋转去找。
    R0 = np.zeros((nn, nn), dtype=complex)
    for idx, p in taken.items():
        R0[idx, :] = rows[p]
    for k, idx in enumerate(slots):
        R0[idx, :] = W[k]

    pairs = [(a, b) for a in range(nn) for b in range(a + 1, nn)]
    nk = len(pairs)

    def build(theta):
        return _givens_product(theta, nn, pairs) @ R0

    def resid(theta):
        R = build(theta)
        B = R @ np.diag(lam) @ R.T
        Tp = T @ R.T
        out = []
        for p in range(3):
            ok = set(pn[p])
            for q in range(nn):
                if q in ok:
                    continue
                out.append(Tp[p, q].real)
                out.append(Tp[p, q].imag)
        for i in range(nn):
            for j in range(i + 1, nn):
                if (i, j) in al:
                    continue
                out.append(B[i, j].real)
                out.append(B[i, j].imag)
        return np.array(out)

    def finish(R):
        B = R @ np.diag(lam) @ R.T
        Tp = T @ R.T
        out = np.zeros((n2, n2), dtype=complex)
        out[:3, :3] = M0[:3, :3]
        out[:3, 3:] = Tp
        out[3:, :3] = Tp.T
        out[3:, 3:] = B
        return out

    rng = np.random.default_rng(seed if seed is not None else 0)
    best = None
    ntry = max(1, int(restarts))
    for t in range(ntry):
        x0 = np.zeros(nk)
        if t:
            x0 = rng.normal(scale=0.3, size=x0.size)
        x, cost, used = _lm(resid, x0, iters=int(iters), ftol=1e-18)
        rms = float(np.sqrt(cost / max(resid(x).size, 1)))
        if best is None or rms < best[0]:
            best = (rms, x.copy(), used)
    rms, x, used = best
    R = build(x)
    M_new = finish(R)
    worst, tot = topology_residual(M_new, port_nodes, allowed)
    info = {"rms": rms, "worst": worst, "residual": tot, "used": int(used),
            "n_param": int(nk), "restarts": ntry,
            "ok": bool(worst <= max(tol * 100, 1e-6))}
    return M_new, info


# ---------------------------------------------------------------------------
# 目标拓扑拟合（旋转做不干净时的兜底，也是任意拓扑的通用路径）
# ---------------------------------------------------------------------------
def fit_pattern_3p(m_t, m_seed, omega=None, iters=200, ftol=1e-14,
                   rmse_cap=1e-3, improve_frac=0.01):
    """把 `m_seed` 稀疏模式拟合到 `m_t`（横向矩阵）的三端口响应上。

    横向矩阵精确承载响应，但它的基跟目标拓扑无关。用目标模式重拟合一次就
    能在目标自己的基里拿到耦合值 —— 跟两端口 pe_core.fit_pattern_response
    是同一件事，只是残差换成三端口的：反射取复数（相位被钉住），
    传输/隔离只取幅度（三端口同样携带任意常数相位）。

    自由变量：种子里非零的所有非对角（含端口-谐振器耦合）+ 谐振器对角
    （复数，承载提取出来的损耗）。端口对角固定为 0。
    """
    from ..generalized import _lm

    m_t = np.asarray(m_t, dtype=complex)
    seed = np.asarray(m_seed, dtype=complex)
    n2 = seed.shape[0]
    if omega is None:
        poles = -np.real(np.diag(m_t))[3:]
        lo = min(float(np.min(poles)) - 1.0, -1.5)
        hi = max(float(np.max(poles)) + 1.0, 1.5)
        omega = np.linspace(lo, hi, 241)
    omega = np.asarray(omega, dtype=float)

    s_t = cm_response_3p(m_t, omega)
    s11_t, s22_t, s33_t = (s_t[:, 0, 0], s_t[:, 1, 1], s_t[:, 2, 2])
    a12_t = np.abs(s_t[:, 0, 1])
    a13_t = np.abs(s_t[:, 0, 2])
    a23_t = np.abs(s_t[:, 1, 2])

    free = [(i, j) for i in range(n2) for j in range(i + 1, n2)
            if abs(seed[i, j]) > 1e-12]
    diag = list(range(3, n2))
    nf = len(free)

    def build(p):
        m = np.zeros((n2, n2), dtype=complex)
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
        s = _cm_response_3p_safe(build(p), omega)
        return np.concatenate([
            np.real(s[:, 0, 0]) - np.real(s11_t),
            np.imag(s[:, 0, 0]) - np.imag(s11_t),
            np.real(s[:, 1, 1]) - np.real(s22_t),
            np.imag(s[:, 1, 1]) - np.imag(s22_t),
            np.real(s[:, 2, 2]) - np.real(s33_t),
            np.imag(s[:, 2, 2]) - np.imag(s33_t),
            np.abs(s[:, 0, 1]) - a12_t,
            np.abs(s[:, 0, 2]) - a13_t,
            np.abs(s[:, 1, 2]) - a23_t,
        ])

    p0 = unpack(seed)
    r0 = float(np.sqrt(np.mean(resid(p0) ** 2)))
    p, cost, used = _lm(resid, p0, iters=iters, ftol=ftol)
    rmse = float(np.sqrt(max(cost, 0.0) / (9 * omega.size)))
    m_fit = build(p)
    ok = (used < iters) and (rmse <= rmse_cap) and \
        (rmse <= improve_frac * r0 or r0 <= rmse_cap)
    return m_fit, rmse, ok


# ---------------------------------------------------------------------------
# 目标拓扑的常用构造
# ---------------------------------------------------------------------------
def star_topology(n1, n2, junction_cross=False, tri1=(), tri2=()):
    """星结双工器的目标拓扑（节点：0/1/2 端口，3 = 公共谐振器）。

    4 .. 4+n1-1      信道 1（低频）
    4+n1 .. 4+n1+n2-1 信道 2（高频）

    P1 -> 公共谐振器；P2 -> 信道 1 末级；P3 -> 信道 2 末级。
    `tri1` / `tri2` 给每个信道额外的三节（跨一个节点的交叉耦合），
    `junction_cross` 允许两个信道首级之间的结交叉耦合。
    """
    c = 3
    ch1 = list(range(4, 4 + n1))
    ch2 = list(range(4 + n1, 4 + n1 + n2))
    port_nodes = {0: [c], 1: [ch1[-1]], 2: [ch2[-1]]}
    allowed = {(c, ch1[0]), (c, ch2[0])}
    for a, b in zip(ch1[:-1], ch1[1:]):
        allowed.add((a, b))
    for a, b in zip(ch2[:-1], ch2[1:]):
        allowed.add((a, b))
    if junction_cross:
        allowed.add((ch1[0], ch2[0]))
    for i, j in tri1:
        allowed.add((min(ch1[i], ch1[j]), max(ch1[i], ch1[j])))
    for i, j in tri2:
        allowed.add((min(ch2[i], ch2[j]), max(ch2[i], ch2[j])))
    return port_nodes, allowed


def parallel_topology(n1, n2, junction_cross=True, tri1=(), tri2=()):
    """理想并联结（无公共谐振器）：公共口直接连两个信道的首级。

    这是 filtersyn.diplexer.merge_parallel / joint_synthesize 出来的拓扑。
    节点：0/1/2 端口；3..3+n1-1 信道 1；3+n1.. 信道 2。
    """
    ch1 = list(range(3, 3 + n1))
    ch2 = list(range(3 + n1, 3 + n1 + n2))
    port_nodes = {0: [ch1[0], ch2[0]], 1: [ch1[-1]], 2: [ch2[-1]]}
    allowed = set()
    for a, b in zip(ch1[:-1], ch1[1:]):
        allowed.add((a, b))
    for a, b in zip(ch2[:-1], ch2[1:]):
        allowed.add((a, b))
    if junction_cross:
        allowed.add((ch1[0], ch2[0]))
    for i, j in tri1:
        allowed.add((min(ch1[i], ch1[j]), max(ch1[i], ch1[j])))
    for i, j in tri2:
        allowed.add((min(ch2[i], ch2[j]), max(ch2[i], ch2[j])))
    return port_nodes, allowed


def order_nodes_by_frequency(M):
    """把横向矩阵的谐振器按谐振频率升序重排（低频信道在前）。

    极点在 M_kk = j*a_k 里，a_k = -delta + j*Omega_k，所以
    Omega_k = -Re(M_kk)。返回用于重排的索引。
    """
    M = np.asarray(M, dtype=complex)
    om = -np.real(np.diag(M))[3:]
    return list(3 + np.argsort(om))


def reorder(M, order):
    """按 `order`（长度 = 谐振器个数，值 = 原节点号）重排谐振器节点。"""
    M = np.asarray(M, dtype=complex)
    n = M.shape[0]
    perm = [0, 1, 2] + [int(v) for v in order]
    idx = np.array(perm)
    return M[np.ix_(idx, idx)]


def sign_canonical(M, tol=1e-9):
    """消掉节点符号自由度（D M D^T），便于逐项比较两个矩阵。

    每个谐振器节点的符号由它与"更小编号节点"之间最大的那条耦合定正。
    """
    M = np.array(M, dtype=complex)
    n = M.shape[0]
    for k in range(3, n):
        col = np.abs(M[:k, k])
        if col.size == 0 or float(np.max(col)) < tol:
            continue
        j = int(np.argmax(col))
        if np.real(M[j, k]) < 0:
            M[k, :] = -M[k, :]
            M[:, k] = -M[:, k]
    return M


def _topology_seed(M_ord, port_nodes, allowed):
    """从已排序的横向矩阵造一个"只带目标拓扑非零项"的种子矩阵。

    transversal_to_topology 在某些拓扑（如并联结，62 个稀疏约束 > 45 个旋转
    参数）会卡在局部极小，这时改用 fit_pattern_3p 在响应域补一刀。但 fit_pattern_3p
    的稀疏模式由种子决定 —— 必须用**目标拓扑**的模式（端口耦合 + 允许的谐振器
    边 + 谐振器对角），不能用那次失败的旋转结果（那样会"成功"地拟合一个错误
    的稠密模式）。这里用 M_ord 在目标位置上的取值作为初值，给 LM 一个合理的起点。
    """
    M_ord = np.asarray(M_ord, dtype=complex)
    n2 = M_ord.shape[0]
    seed = np.zeros((n2, n2), dtype=complex)
    for p, qs in port_nodes.items():
        for q in qs:
            seed[p, q] = M_ord[p, q]
            seed[q, p] = M_ord[q, p]
    for (i, j) in allowed:
        seed[i, j] = M_ord[i, j]
        seed[j, i] = M_ord[j, i]
    for i in range(3, n2):
        seed[i, i] = M_ord[i, i]
    return seed


# ---------------------------------------------------------------------------
# 顶层入口
# ---------------------------------------------------------------------------
def diplexer_extract(freq_hz, S, N, nz, cf_hz, bw_hz, deembed=True,
                     topology=None, port_nodes=None, allowed=None,
                     iters=25, weight=True, fit_pattern=True,
                     omega=None, window=None, alpha=None):
    """从一个三端口 S 矩阵提取双工器耦合矩阵（论文 §II–§V 全流程）。

    Parameters
    ----------
    freq_hz : (m,) 物理频率
    S : (m, 3, 3) 复数 S 矩阵
    N : 谐振器总数（含公共谐振器）
    nz : (nz12, nz13, nz23) 三条传输路径的零点数
    cf_hz, bw_hz : 低通映射的中心与带宽（整个双工器跨度）
    deembed : 是否做 §II-A 的端口相位去嵌入
    topology : "star" / "parallel" / None；给了就自动排节点并旋转到该拓扑
    port_nodes, allowed : 显式拓扑（优先于 `topology`）
    fit_pattern : 旋转残差大时是否用响应域重拟合兜底

    Returns
    -------
    dict：matrix / matrix_real / transversal / poles / residues / rms ...
    """
    freq_hz = np.asarray(freq_hz, dtype=float).ravel()
    S = np.asarray(S, dtype=complex)
    if S.ndim != 3 or S.shape[1:] != (3, 3):
        raise ValueError("S 必须是 (m, 3, 3) 三端口矩阵")
    om = lowpass_freq(freq_hz, float(cf_hz), float(bw_hz))
    if omega is not None:
        om = np.asarray(omega, dtype=float)
    s = 1j * om

    de_info = None
    S_use = S
    if deembed:
        # 端口加载（线相位）是规范自由度，单凭 S 无法唯一恢复 —— 必须由校准
        # 标准提供 `alpha`（见 deembed_phase_3p 文档）。没有校准时这里是安全
        # 空操作，绝不改数据。传入 alpha 即可剥离已知加载。
        S_use, de_info = deembed_phase_3p(om, S, alpha=alpha if alpha is not None
                                         else None)

    Y = s3_to_y3(S_use)
    if window is not None:
        msk = np.abs(om) <= float(window)
        if int(msk.sum()) >= 4 * N:
            s_fit, Y_fit = s[msk], Y[msk]
        else:
            s_fit, Y_fit = s, Y
    else:
        s_fit, Y_fit = s, Y

    poles, res, const, info = mvf3_fit(
        s_fit, Y_fit, N, nz, iters=iters, weight=weight,
        pole_span=(float(np.min(np.imag(s_fit))),
                   float(np.max(np.imag(s_fit)) - np.min(np.imag(s_fit)))))

    M_tr = transversal_3p(poles, res, const)

    # 拟合质量用 S 域比，不用 Y 域：Y 在网络极点处趋于无穷，那几个点会把
    # 相对误差指标整个带偏（实测：无耗样例的横向矩阵响应差 1e-13，Y 域相对
    # 误差却报 0.86）。S 有界（|S| <= 1），比较才有意义。
    S_model = cm_response_3p(M_tr, om)
    rel = float(np.sqrt(np.mean(np.abs(S_model - S_use) ** 2)))
    db_dev = float(np.max(np.abs(
        20.0 * np.log10(np.maximum(np.abs(S_model), 1e-12))
        - 20.0 * np.log10(np.maximum(np.abs(S_use), 1e-12)))))

    out = {
        "ok": True,
        "n_res": int(N),
        "n2": int(N + 3),
        "ports": (0, 1, 2),
        "transversal": M_tr,
        "matrix": M_tr,
        "matrix_real": np.real(M_tr),
        "poles": poles,
        "residues": res,
        "const": const,
        "mvf": info,
        "deembed": de_info,
        "omega": om,
        "freq_hz": freq_hz,
        "rms_s": rel,
        "max_db_dev": db_dev,
        "y_meas": Y,
    }

    M_ord = None
    if port_nodes is None and topology:
        if not isinstance(topology, dict):
            raise ValueError(
                "topology 请用 dict：{'kind': 'star'|'parallel', "
                "'n1': .., 'n2': ..}（还要知道每个信道几个谐振器）")
        kind = str(topology.get("kind", "star"))
        n1 = int(topology["n1"])
        n2 = int(topology["n2"])
        jc = bool(topology.get("junction_cross", False))
        t1 = tuple(topology.get("tri1", ()))
        t2 = tuple(topology.get("tri2", ()))
        # 横向矩阵的谐振器顺序是按极点排的，跟拓扑无关：先按谐振频率升序，
        # 再按拓扑要求的角色重排。
        seq = list(order_nodes_by_frequency(M_tr))
        if kind == "star":
            if n1 + n2 + 1 != N:
                raise ValueError(
                    f"star 拓扑需要 n1+n2+1 = N（N={N}, n1={n1}, n2={n2}）")
            port_nodes, allowed = star_topology(
                n1, n2, junction_cross=jc, tri1=t1, tri2=t2)
            # 升序里第 n1 个（两带之间那个）当公共谐振器，其余按序分给两信道
            common = seq[n1]
            perm_res = [common] + seq[:n1] + seq[n1 + 1:]
        elif kind == "parallel":
            if n1 + n2 != N:
                raise ValueError(
                    f"parallel 拓扑需要 n1+n2 = N（N={N}, n1={n1}, n2={n2}）")
            port_nodes, allowed = parallel_topology(
                n1, n2, junction_cross=jc, tri1=t1, tri2=t2)
            perm_res = seq
        else:
            raise ValueError(f"未知拓扑: {kind}")
        M_ord = reorder(M_tr, perm_res)
    elif port_nodes is not None:
        M_ord = M_tr
    pn, al = port_nodes, allowed

    if M_ord is not None and pn is not None:
        M_new, tinfo = transversal_to_topology(M_ord, pn, al)
        out["topology"] = tinfo
        out["matrix"] = M_new
        out["matrix_real"] = np.real(M_new)
        if not tinfo["ok"] and fit_pattern:
            # 旋转卡在局部极小（并联结的稀疏约束数 > 旋转参数数时会这样）：
            # 改用 fit_pattern_3p 在响应域补一刀。但种子必须用**目标拓扑**的
            # 稀疏模式（不是那次失败的旋转结果），否则它只会"成功"地拟合一个
            # 错误的稠密模式。用 M_ord 在目标位置上的取值作初值即可。
            seed = _topology_seed(M_ord, pn, al)
            fit, rmse, ok_fit = fit_pattern_3p(M_ord, seed, omega=om)
            out["pattern_fit"] = {"rmse": rmse, "ok": ok_fit,
                                   "seed": "topology"}
            if ok_fit:
                out["matrix"] = fit
                out["matrix_real"] = np.real(fit)
        out["port_nodes"] = {str(k): v for k, v in pn.items()}
        out["allowed"] = sorted((int(a), int(b)) for a, b in al)

    # 拟合曲线（画图和 dB 偏差都用它）。矩阵描述的是去嵌之后的网络，要跟原始
    # s3p 比就得把端口加载乘回去，否则两边根本不是一个量。
    m_final = out["matrix"]
    s_fit_curve = cm_response_3p(m_final, om)
    if de_info is not None:
        s_fit_curve = reembed_3p(s_fit_curve, de_info)
    out["measured"] = {
        "s11": S[:, 0, 0], "s21": S[:, 1, 0], "s31": S[:, 2, 0],
        "s22": S[:, 1, 1], "s33": S[:, 2, 2], "s23": S[:, 2, 1],
    }
    out["fit"] = {
        "s11": s_fit_curve[:, 0, 0], "s21": s_fit_curve[:, 1, 0],
        "s31": s_fit_curve[:, 2, 0], "s22": s_fit_curve[:, 1, 1],
        "s33": s_fit_curve[:, 2, 2], "s23": s_fit_curve[:, 2, 1],
    }
    return out


# ---------------------------------------------------------------------------
# 三端口 Touchstone
# ---------------------------------------------------------------------------
def read_touchstone_3p(path, band_hz=None, note=None):
    """读 .s3p —— HFSS 三端口默认导出全矩阵（每行 f + 9 个复数 = 19 个数）。"""
    from .s2p import (_check_frequency_grid, _parse_option_line,
                      _resolve_frequency_grid)

    with open(path, "r", errors="ignore") as fh:
        lines = [ln.split("!", 1)[0] for ln in fh]
    freq_mult, param, fmt, ref = 1.0, "s", "ma", 50.0
    opt_line = None
    nums = []
    for ln in lines:
        t = ln.strip()
        if not t:
            continue
        if t.startswith("#"):
            got = _parse_option_line(t)
            if got is not None:
                freq_mult, param, fmt, ref = got
                opt_line = t
            continue
        nums.extend(float(x) for x in t.split())
    per = 1 + 2 * 9
    if len(nums) < per or len(nums) % per not in (0,):
        raise ValueError(
            f"{path}: 三端口 Touchstone 每行应含 {per} 个数"
            f"（读到 {len(nums)}，无法按 {per} 列切分）")
    nfreq = len(nums) // per
    a = np.array(nums[:nfreq * per]).reshape(nfreq, per)
    freq = a[:, 0] * freq_mult
    if note is not None:
        note["opt_line"] = opt_line
        note["scale"] = None
    freq = _resolve_frequency_grid(freq, path, opt_line, band_hz, note)
    _check_frequency_grid(freq, path, opt_line)
    if note is not None:
        note["f_hz"] = freq
    if str(param).lower() != "s":
        raise ValueError(f"{path}: 只支持 S 参数 Touchstone（读到 {param!r}）")

    def conv(re_v, im_v):
        if fmt == "ri":
            return re_v + 1j * im_v
        mag = 10 ** (re_v / 20.0) if fmt == "db" else re_v
        return mag * np.exp(1j * np.deg2rad(im_v))

    S = np.empty((nfreq, 3, 3), dtype=complex)
    for i in range(3):
        for j in range(3):
            k = 1 + 2 * (i * 3 + j)
            S[:, i, j] = conv(a[:, k], a[:, k + 1])
    return freq, S
