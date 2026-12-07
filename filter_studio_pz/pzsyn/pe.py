"""pe.py —— 从 S 参数提取零极点（PZ Studio 的「识别实测」入口）。

为什么是零极点而不是耦合矩阵
----------------------------
v2/v3 的提取链终点是耦合矩阵，那条路有两个已固化的物理结论：
  ① 节点对齐是规范自由度，只信**响应域**；
  ② 端口相位加载是 S 对角全通 `D·S·D`，单凭 S **不可恢复**。
零极点不受这两条困扰：极点是 S 的公共分母根、传输零点是 S21 分子的根，
都是**参考面无关**的物理量。所以本模块的输出可以直接和综合目标比，
这正是 ASM 闭环需要的粗模型参数 x_c。

算法
----
公共极点向量拟合（Vector Fitting，Gustavsen）直接作用在 S 参数上：

    u = j(Ω − Ω_c)/ρ                    （Ω 域仿射缩放，|u| ≤ 1，良态）
    S_k(u) = N_k(u) / D(u),  D(u) = Π(u − ã_i)
    N_k(u) = Σ_j c_kj·u^j               （分子取「极点决定单项式」基）

线性化后一次最小二乘同时解出全部 c 与分母系数 d，新极点 = eig(A − b·dᵀ)，
迭代到极点不再移动。因为分子基是 u^j/D(u)，**分子次数可以自由指定** ——
S11 取 n 次（反射零点 n 个），S21 取 nz 次（传输零点 nz 个），nz 由数据
自己挑（见 `_pick` 的肘部准则）。这比「先拟 n 个零点再挑掉多余的」干净：
多余的零点根本不会出现在模型里。

Ω ↔ u 的换算（Ω = s/j，u = j(Ω − Ω_c)/ρ）：
    Ω_p = Ω_c − jρ·ã      稳定 ã（Re<0）⟺ Im(Ω_p) > 0   ✓ 与 poly.py 一致
    F_Ω = (−jρ)^n · N_11(u(Ω))，P_Ω = (−jρ)^n · N_21(u(Ω))

ε 与 S21 的参考面相位
--------------------
S21 = P/(εE)。实测 S21 相对「PZ 口径」可以差一个常数相位（参考面约定，
综合侧与矩阵侧本身就差 κ = ±j）。这里用一次最小二乘解出复数 ε_c，
取 ε = |ε_c| 并把相位并进 P（`s21_phase_deg` 如实报告）——于是重建响应
与实测**逐点同相**，而极点/零点完全不受影响。矩阵提取若要做，需要另行
给定相位校准（见 memory：三端口/双端口都是同一条结论）。

模型阶数怎么定
--------------
n 与 nz 都可显式给定；不给则扫描并用肘部准则选「最简的、误差不超过
最优值 rms_slack 倍」的组合。所有候选都放进 `candidates` 返回，界面可以
让用户改选——**不要**把模型阶数的选择藏起来。
"""
from __future__ import annotations

import math

import numpy as np

from .poly import (Synthesis, e_s_from_omega, f_to_omega, omega_to_f_scalar,
                   prototype_pole_f_q, ripple_to_epsilon)

__all__ = ["extract_pz", "estimate_band", "band_edges_3db", "PZFit"]

VF_MAX_ITER = 30          # VF 极点迭代上限
POLE_MOVE_TOL = 1e-10     # 极点移动收敛阈值（u 域）
PASSIVE_TOL = 0.02        # 无源性门限：|S11|²+|S21|² ≤ 1 + tol
MAX_FIT_POINTS = 4000     # 拟合带内最多保留的采样点数
DEFAULT_FIT_SPAN = 3.0    # 默认只在 |Ω| ≤ 3 内拟合（限带拟合域，见 extract_pz）
MIN_PASSBAND_POINTS = 8   # 通带（|Ω| ≤ 1）内至少要有这么多采样点
W21_CLIP = 1.0e3          # S21 加权动态范围上限（相对中位数）


# ---------------------------------------------------------------------------
# 频带估计
# ---------------------------------------------------------------------------

def band_edges_3db(f_hz, s21, edge_db=3.0):
    """实测带边：|S21| 不低于峰值 edge_db dB 的最长连续段。样本太少返回 None。

    v3 用的是半幅（−6.02 dB），对实测滤波器偏宽：1900mea 上 −6 dB 带边
    已经吃进过渡段，按它算 |Ω| ≤ 1 里的回波损耗只有 2.8 dB（真实带内
    是 14–24 dB）。−3 dB 是带宽的通行定义，默认用它；需要别的口径传参。
    """
    f = np.asarray(f_hz, float)
    mag = np.abs(np.asarray(s21, complex))
    m = float(mag.max()) if mag.size else 0.0
    if not m > 0.0:
        return None
    above = mag >= m * 10.0 ** (-abs(float(edge_db)) / 20.0)
    best = (0, -1)
    i = 0
    n = above.size
    while i < n:
        if above[i]:
            j = i
            while j + 1 < n and above[j + 1]:
                j += 1
            if j - i > best[1] - best[0]:
                best = (i, j)
            i = j + 1
        else:
            i += 1
    if best[1] - best[0] + 1 < 8:
        return None
    return float(f[best[0]]), float(f[best[1]])


def estimate_band(f_hz, s21, edge_db=3.0):
    """(f0, bw)：几何中心 + 带宽。Ω=∓1 恰好落在两个带边上。

    取几何中心是为了和 poly.py 的 Ω 映射自洽：
    r = fl/f0 = sqrt(fl/fh) 时 Ω(fl) = (r − 1/r)/FBW = −BW/(f0·FBW) = −1。
    """
    edges = band_edges_3db(f_hz, s21, edge_db=edge_db)
    if edges is None:
        raise ValueError("无法从 |S21| 估计通带：数据点太少或没有明显通带，"
                         "请直接给出 f0 / 带宽")
    fl, fh = edges
    if fh <= fl:
        raise ValueError("估计到的通带宽度非正，请直接给出 f0 / 带宽")
    return math.sqrt(fl * fh), fh - fl


# ---------------------------------------------------------------------------
# 向量拟合内核
# ---------------------------------------------------------------------------

def _initial_poles_u(n: int) -> np.ndarray:
    """初始极点：虚部在拟合带内线性铺开，实部统一取小负值（稳定侧）。"""
    if n <= 0:
        return np.zeros(0, complex)
    t = np.linspace(-1.0, 1.0, n)
    return -0.01 + 1j * t


def _vf_fit(u, resp, degs, n_poles, weights, max_iter=VF_MAX_ITER,
            enforce_stable=True):
    """公共极点向量拟合。

    resp/degs/weights：各响应的数据、分子次数、**分子重解**用的行权重。
    返回 dict(poles, coeffs=[升幂系数], iters, rms=[各响应未加权 rms])。

    极点迭代一律**不加权**：实测表明，把 |S21|^-k 的行权重带进极点迭代
    会让 VF 收敛到错误的不动点（合成无损数据上 rms 从 1e-15 劣化到 8e-2，
    极点偏 0.17）。原因是被加权的深阻带行几乎只贡献「0 = 0」，通带行被
    相对压低 3 个量级，极点重定位随之失真。权重只用在最后「固定极点、
    逐响应重解分子」这一步——那是凸问题，加权只会让零点更准。
    """
    ns = u.size
    n_resp = len(resp)
    ncol = int(sum(d + 1 for d in degs))
    poles = _initial_poles_u(n_poles)
    iters = 0
    for iters in range(1, max_iter + 1):
        a2 = 1.0 / (u[:, None] - poles[None, :])
        rows = []
        for k in range(n_resp):
            deg = degs[k]
            a3 = (u[:, None] ** np.arange(deg + 1)[None, :]) \
                * np.prod(a2, axis=1)[:, None]
            row = np.zeros((ns, ncol + n_poles), complex)
            off = int(sum(d + 1 for d in degs[:k]))
            row[:, off:off + deg + 1] = a3
            row[:, ncol:] = -resp[k][:, None] * a2
            rows.append(row)
        left = np.vstack(rows)
        right = np.concatenate(resp)
        try:
            sol = np.linalg.lstsq(left, right, rcond=None)[0]
        except np.linalg.LinAlgError:
            break
        d = sol[ncol:]
        try:
            new_poles = np.linalg.eigvals(
                np.diag(poles) - np.ones((n_poles, 1)) @ d[None, :])
        except np.linalg.LinAlgError:
            break
        if enforce_stable:
            # 不稳定极点只会是拟合假象：翻到稳定侧，稍后用固定极点重解分子
            re = np.real(new_poles)
            new_poles = np.where(re > 0.0, -np.abs(re) + 1j * np.imag(new_poles),
                                 new_poles)
        move = float(np.max(np.abs(new_poles - poles))) if n_poles else 0.0
        poles = new_poles
        if move < POLE_MOVE_TOL:
            break

    # 固定收敛后的极点，逐响应独立重解分子（标准 VF 的最后一步）
    a2 = 1.0 / (u[:, None] - poles[None, :])
    aden = np.prod(a2, axis=1)
    coeffs, rms = [], []
    for k in range(n_resp):
        deg = degs[k]
        a3 = (u[:, None] ** np.arange(deg + 1)[None, :]) * aden[:, None]
        w = weights[k]
        try:
            c = np.linalg.lstsq(a3 * w[:, None], resp[k] * w, rcond=None)[0]
        except np.linalg.LinAlgError:
            c = np.zeros(deg + 1, complex)
        coeffs.append(c)
        model = np.polyval(c[::-1], u) * aden
        rms.append(float(np.sqrt(np.mean(np.abs(model - resp[k]) ** 2))))
    return {"poles": poles, "coeffs": coeffs, "iters": iters, "rms": rms}


def _eval_rational(u, coeffs_asc, poles):
    """N(u)/D(u)，D = Π(u − ã_i)。"""
    if poles.size == 0:
        return np.polyval(coeffs_asc[::-1], u)
    aden = np.prod(1.0 / (u[:, None] - poles[None, :]), axis=1)
    return np.polyval(coeffs_asc[::-1], u) * aden


def _u_to_omega(u, om_c, rho):
    """u -> Ω：Ω = Ω_c − jρ·u。"""
    return om_c - 1j * rho * np.asarray(u, complex)


def _compose_omega(coeffs_asc, om_c, rho, n_poles):
    """N_u(u) -> Ω 域多项式（降幂系数），已乘 (−jρ)^n 使 F/E 与拟合一致。

    E_Ω = Π(Ω − Ω_p) = (−jρ)^n · D_u(u)，所以要让 N_u/D_u = F_Ω/E_Ω 成立，
    必须取 F_Ω = (−jρ)^n · N_u(u(Ω))。
    """
    g = np.array([1j / rho, -1j * om_c / rho], complex)   # u(Ω) = j(Ω−Ω_c)/ρ
    m = len(coeffs_asc) - 1
    acc = np.array([coeffs_asc[m]], complex)
    for j in range(m - 1, -1, -1):
        acc = np.polyadd(np.polymul(acc, g), np.array([coeffs_asc[j]]))
    return acc * ((-1j * rho) ** n_poles)


# ---------------------------------------------------------------------------
# 单个 (n, nz) 候选
# ---------------------------------------------------------------------------

class PZFit:
    """一次 (n, nz) 拟合的结果：Ω 域的极点/零点/多项式 + 误差。"""

    def __init__(self, n, nz, poles_u, c11, c21, c22, om_c, rho, rms, iters,
                 span_max=None):
        self.n = int(n)
        self.nz = int(nz)
        self.poles_u = np.asarray(poles_u, complex)
        self.om_c = float(om_c)
        self.rho = float(rho)
        self.iters = int(iters)
        self.rms = float(rms)
        self.poles_omega = _u_to_omega(self.poles_u, om_c, rho)
        self.e_omega = np.poly(self.poles_omega) if self.n else np.array([1.0])
        self.f_omega = _compose_omega(c11, om_c, rho, self.n)
        self.p_omega = _compose_omega(c21, om_c, rho, self.n)
        self.f2_omega = (_compose_omega(c22, om_c, rho, self.n)
                         if c22 is not None else None)
        self.refl_omega = (np.roots(self.f_omega) if self.n else
                           np.zeros(0, complex))
        self.zeros_omega = (np.roots(self.p_omega) if self.nz else
                            np.zeros(0, complex))
        # 落在拟合域外的极点只可能是拟合假象（端口相位加载、远端结构）
        lim = float(span_max) if span_max else float("inf")
        self.n_out = int(np.count_nonzero(
            (np.abs(np.real(self.poles_omega)) > lim)
            | (np.abs(np.imag(self.poles_omega)) > lim)))

    # -- 响应 ------------------------------------------------------------
    def response(self, omega):
        """模型 (s11, s21, s22|None)，在给定 Ω（含损耗的复 Ω）处求值。"""
        e = np.polyval(self.e_omega, omega)
        s11 = np.polyval(self.f_omega, omega) / e
        s21 = np.polyval(self.p_omega, omega) / (self.eps * e)
        s22 = (np.polyval(self.f2_omega, omega) / e
               if self.f2_omega is not None else None)
        return s11, s21, s22

    def calibrate(self, omega, s21_meas):
        """解出 ε 与 S21 参考面相位，使 S21 = P'/(εE) 与实测同相。

        最小化 Σ|a·g − y|²（a = 1/ε_c，g = P/E）：a = Σ conj(g)y / Σ|g|²。
        取 ε = |ε_c|，相位 e^{-jφ} 并进 P，于是 `s21_phase_deg = φ`。
        """
        g = np.polyval(self.p_omega, omega) / np.polyval(self.e_omega, omega)
        den = complex(np.sum(np.conj(g) * s21_meas))
        num = float(np.sum(np.abs(g) ** 2))
        if abs(den) < 1e-300 or num <= 0.0:
            self.eps = 1.0
            self.s21_phase_deg = 0.0
            return
        eps_c = num / den
        self.eps = abs(eps_c)
        phi = math.atan2(eps_c.imag, eps_c.real)
        self.s21_phase_deg = math.degrees(phi)
        self.p_omega = self.p_omega * complex(math.cos(-phi), math.sin(-phi))
        self.zeros_omega = (np.roots(self.p_omega) if self.nz else
                            np.zeros(0, complex))


def _weights(s21, w21_exp):
    """S21 的行权重 |S21|^-k（抑制带不会被插损淹没），并限幅动态范围。"""
    if not w21_exp:
        return np.ones_like(s21, float)
    mag = np.maximum(np.abs(s21), 1e-12)
    w = mag ** (-float(w21_exp))
    med = float(np.median(w)) or 1.0
    return np.minimum(w, W21_CLIP * med)


def _fit_candidate(u, s11, s21, s22, om_c, rho, n, nz, w21_exp, max_iter):
    """跑一个 (n, nz) 候选并封装成 PZFit；失败返回 None。"""
    resp = [s11, s21]
    degs = [n, nz]
    weights = [np.ones_like(u, float), _weights(s21, w21_exp)]
    if s22 is not None:
        resp.append(s22)
        degs.append(n)
        weights.append(np.ones_like(u, float))
    try:
        out = _vf_fit(u, resp, degs, n, weights, max_iter=max_iter)
    except Exception:                                       # noqa: BLE001
        return None
    if not np.all(np.isfinite(out["poles"])) \
            or not all(np.all(np.isfinite(c)) for c in out["coeffs"]):
        return None
    # 未加权总误差（候选之间必须用同一把尺子比）
    ns = u.size
    err = 0.0
    for k, f in enumerate(resp):
        model = _eval_rational(u, out["coeffs"][k], out["poles"])
        err += float(np.sum(np.abs(model - f) ** 2))
    rms = math.sqrt(err / (ns * len(resp)))
    om = _u_to_omega(u, om_c, rho)
    fit = PZFit(n, nz, out["poles"], out["coeffs"][0], out["coeffs"][1],
                out["coeffs"][2] if s22 is not None else None,
                om_c, rho, rms, out["iters"],
                span_max=float(np.max(np.abs(om))))
    fit.calibrate(om, s21)
    return fit


def _passive_ok(fit, omega):
    """模型在拟合带上是否无源（|S11|²+|S21|² ≤ 1 + tol）。"""
    s11, s21, _ = fit.response(omega)
    return float(np.max(np.abs(s11) ** 2 + np.abs(s21) ** 2)) <= 1.0 + PASSIVE_TOL


def _estimate_delta(fit, omega, n_scan=160):
    """均匀损耗 δ：找 δ 使 (F,P,E) 在 Ω+jδ 处满足 Feldtkeller 恒等式。

    均匀损耗模型（poly.py 的 s_params(delta=…)）等价于把响应整体沿 Ω 平移
    −jδ，所以「剥掉损耗」就是把多项式在 Ω + jδ 处求值，此时必须有
    |F|² + |P|²/ε² = |E|²。δ 是一维未知量，扫描 + 黄金分割即可。

    返回 (delta, 残差)。残差大说明数据不服从均匀损耗（色散、端口损耗、
    耦合孔损耗不均匀），此时 δ 仅供参考。
    """
    if fit.n == 0:
        return None, None
    om = np.asarray(omega, float)
    if om.size > 400:
        om = om[np.linspace(0, om.size - 1, 400).astype(int)]
    e_om = np.asarray(fit.e_omega, complex)
    f_om = np.asarray(fit.f_omega, complex)
    p_om = np.asarray(fit.p_omega, complex)
    eps2 = float(fit.eps) ** 2

    def cost(d):
        z = om + 1j * float(d)
        e = np.polyval(e_om, z)
        num = (np.abs(np.polyval(f_om, z)) ** 2
               + np.abs(np.polyval(p_om, z)) ** 2 / eps2)
        den = np.maximum(np.abs(e) ** 2, 1e-300)
        return float(np.max(np.abs(num / den - 1.0)))

    hi = max(5.0 * float(np.min(np.imag(fit.poles_omega))), 1e-3)
    ds = np.linspace(0.0, hi, int(n_scan))
    cs = np.array([cost(d) for d in ds])
    k = int(np.argmin(cs))
    a = float(ds[max(k - 1, 0)])
    b = float(ds[min(k + 1, ds.size - 1)])
    if b <= a:
        return float(ds[k]), float(cs[k])
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    c = b - gr * (b - a)
    d = a + gr * (b - a)
    fc, fd = cost(c), cost(d)
    for _ in range(60):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = cost(c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = cost(d)
        if abs(b - a) < 1e-12:
            break
    best = 0.5 * (a + b)
    return float(best), float(cost(best))


def _pick(cands, slack, floor):
    """肘部准则：先取最优 rms，再取「最简且 rms ≤ slack×最优」的候选。

    cands: [(复杂度键, rms, 值)]；同复杂度取 rms 小的。复杂度键是
    **(伪极点数, n 或 nz)**：真实数据上肘部准则对拟合域很敏感（1900mea
    在 |Ω|≤3/4/6 下分别选出 n=8/10/7），但「有伪极点」是明确的坏信号——
    能不靠假极点就拟合好的候选优先。


    floor 是**绝对误差下限**：当最优 rms 已经落在数值噪声量级（合成数据、
    高信噪比实测），各候选的 rms 差异只是舍入噪声，用相对倍数去比会把
    真正最简的那个误判掉。lim = max(slack·best, floor)。
    """
    ok = [c for c in cands if c[2] is not None]
    if not ok:
        return None, None, []
    best = min(c[1] for c in ok)
    lim = max(slack * best, float(floor))
    viable = [c for c in ok if c[1] <= lim]
    viable.sort(key=lambda c: (c[0], c[1]))
    return viable[0][0], viable[0][2], ok


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

def extract_pz(f_hz, s11, s21, s22=None, *, n=None, nz=None,
               f0_hz=None, bw_hz=None, fit_span=DEFAULT_FIT_SPAN,
               edge_db=3.0,
               w21_exp=0.5, rms_slack=1.3, rms_floor=1e-6, n_max=12,
               max_iter=VF_MAX_ITER, max_points=MAX_FIT_POINTS):
    """从 S 参数提取零极点。

    参数
    ----
    f_hz, s11, s21, s22 : 采样数据（Hz / 复数）。s22 可选，给了会一起参与
        极点拟合（多一份数据，极点更准），并单独报告端口 2 的反射零点。
    n, nz : 阶数 / 传输零点数。None = 自动扫描 + 肘部准则；**建议在界面上
        保留手动覆盖**，模型阶数不该是黑盒。
    f0_hz, bw_hz : Ω 映射用的中心频率与带宽。None = 从 |S21| 的 −edge_db
        带边估计（几何中心）。注意：极点的 Ω 坐标依赖这组取值，报告里
        必须带上；闭环里建议直接传**设计值**，这样提取与目标的 Ω 才同尺。
    fit_span : 只在 |Ω| ≤ fit_span 内拟合（限带拟合域）。默认 3.0。
        **不要默认用整份文件**：实测表明全域拟合会把端口相位加载等
        远端结构逼成伪极点（1900mea 上 n 从 6 变 7、多出一个 2.26 GHz
        的假腔）。远端传输零点若重要，自行放宽这个值。None = 全部样本。
    w21_exp : S21 行权重指数（0 = 不加权）。
    rms_slack : 肘部准则的宽容倍数（相对最优 rms）。
    rms_floor : 肘部准则的绝对下限——rms 已经小到数值噪声量级时，
        各候选的差异没有意义，直接取最简的。

    返回
    ----
    dict：极点/零点（Ω 域与物理频率）、ε、S21 参考面相位、实测回波损耗、
    极点 Q、误差指标、全部候选，以及一个可直接给 matrix.py / 绘图用的
    `Synthesis`（注意：有耗模型的 `s_params` 要用 delta=0 求值）。
    """
    f = np.asarray(f_hz, float).ravel()
    s11 = np.asarray(s11, complex).ravel()
    s21 = np.asarray(s21, complex).ravel()
    s22 = None if s22 is None else np.asarray(s22, complex).ravel()
    if f.size != s11.size or f.size != s21.size:
        raise ValueError("频率与 S 参数长度不一致")
    if s22 is not None and s22.size != f.size:
        raise ValueError("S22 与频率长度不一致")
    good = np.isfinite(f) & np.isfinite(s11) & np.isfinite(s21)
    if s22 is not None:
        good &= np.isfinite(s22)
    f, s11, s21 = f[good], s11[good], s21[good]
    if s22 is not None:
        s22 = s22[good]
    if f.size < 8:
        raise ValueError("有效数据点不足 8 个")
    idx = np.argsort(f)
    f, s11, s21 = f[idx], s11[idx], s21[idx]
    if s22 is not None:
        s22 = s22[idx]
    if np.any(f <= 0.0):
        raise ValueError("频率必须为正")

    # ---- 1) 频带与 Ω 映射 ----
    if f0_hz is None or bw_hz is None:
        f0_est, bw_est = estimate_band(f, s21, edge_db=edge_db)
        f0_hz = f0_est if f0_hz is None else float(f0_hz)
        bw_hz = bw_est if bw_hz is None else float(bw_hz)
        f0_source = "3dB 估计" if (f0_hz == f0_est and bw_hz == bw_est) \
            else "部分给定"
    else:
        f0_hz, bw_hz = float(f0_hz), float(bw_hz)
        f0_source = "给定"
    if f0_hz <= 0.0 or bw_hz <= 0.0:
        raise ValueError("f0 与带宽必须为正")
    fbw = bw_hz / f0_hz

    omega_all = f_to_omega(f, f0_hz, fbw)
    mask = np.ones(f.size, bool) if fit_span is None \
        else np.abs(omega_all) <= float(fit_span)
    if int(np.count_nonzero(mask)) < 12:
        raise ValueError("拟合带内的采样点不足 12 个：请放宽 fit_span 或检查 f0/带宽")
    n_pass = int(np.count_nonzero(np.abs(omega_all[mask]) <= 1.0))
    if n_pass < MIN_PASSBAND_POINTS:
        raise ValueError(
            f"通带（|Ω| ≤ 1）内只有 {n_pass} 个采样点，不足以支撑 {n_pass} 阶"
            f"拟合：多半是 f0/带宽估错了（当前 f0={f0_hz / 1e9:.4f} GHz、"
            f"BW={bw_hz / 1e6:.2f} MHz），或扫频相对带宽太粗。"
            "请显式给出 f0/带宽，或先加密扫频。")
    f, s11, s21 = f[mask], s11[mask], s21[mask]
    if s22 is not None:
        s22 = s22[mask]
    omega = omega_all[mask]
    if f.size > max_points:                     # 采样过密：均匀抽稀
        sel = np.unique(np.linspace(0, f.size - 1, max_points).astype(int))
        f, s11, s21, omega = f[sel], s11[sel], s21[sel], omega[sel]
        if s22 is not None:
            s22 = s22[sel]

    om_c = 0.5 * float(omega.max() + omega.min())
    rho = 0.5 * float(omega.max() - omega.min())
    if rho <= 0.0:
        raise ValueError("拟合带宽度为零")
    u = 1j * (omega - om_c) / rho

    # ---- 2) 候选扫描 ----
    candidates = []
    if n is not None:
        n_list = [int(n)]
    else:
        n_list = list(range(2, int(n_max) + 1))
    fits = {}
    # 阶段 1：定 n（nz 先取 n，分子最灵活）
    if n is None:
        stage1 = []
        for nn in n_list:
            fit = _fit_candidate(u, s11, s21, s22, om_c, rho, nn, nn,
                                 w21_exp, max_iter)
            if fit is not None:
                ok = _passive_ok(fit, omega)
                stage1.append((nn, fit.rms, fit, ok))
                candidates.append({"n": nn, "nz": nn, "rms": fit.rms,
                                   "passive": ok, "stage": "n",
                                   "n_out": fit.n_out})
            else:
                candidates.append({"n": nn, "nz": nn, "rms": None,
                                   "passive": False, "stage": "n"})
        key, _fit, _all = _pick([((c[2].n_out, c[0]), c[1], c[2])
                                 for c in stage1], rms_slack, rms_floor)
        if key is None:
            raise ValueError("所有阶数的拟合都失败了：请检查数据是否为滤波器的 S 参数")
        n_sel = int(key[1])
    else:
        n_sel = int(n)
        if n_sel < 1:
            raise ValueError("阶数必须 ≥ 1")

    # 阶段 2：定 nz
    nz_list = [int(nz)] if nz is not None else list(range(0, n_sel + 1))
    stage2 = []
    for z in nz_list:
        if z > n_sel:
            continue
        fit = _fit_candidate(u, s11, s21, s22, om_c, rho, n_sel, z,
                             w21_exp, max_iter)
        if fit is not None:
            ok = _passive_ok(fit, omega)
            stage2.append((z, fit.rms, fit, ok))
            fits[z] = fit
            candidates.append({"n": n_sel, "nz": z, "rms": fit.rms,
                               "passive": ok, "stage": "nz",
                               "n_out": fit.n_out})
        else:
            candidates.append({"n": n_sel, "nz": z, "rms": None,
                               "passive": False, "stage": "nz"})
    key, fit, _all = _pick([((c[2].n_out, c[0]), c[1], c[2])
                            for c in stage2], rms_slack, rms_floor)
    if key is None:
        raise ValueError(f"阶数 n={n_sel} 下所有零点数的拟合都失败了")
    nz_sel = int(key[1])

    # ---- 3) 指标 ----
    s11_m, s21_m, s22_m = fit.response(omega)
    err11 = np.abs(s11_m - s11)
    err21 = np.abs(s21_m - s21)
    inband = np.abs(omega) <= 1.0
    if not np.any(inband):
        inband = np.ones(omega.size, bool)
    data_energy = np.abs(s11) ** 2 + np.abs(s21) ** 2
    model_energy = np.abs(s11_m) ** 2 + np.abs(s21_m) ** 2
    metrics = {
        "rms": fit.rms,
        "rms_s11": float(np.sqrt(np.mean(err11 ** 2))),
        "rms_s21": float(np.sqrt(np.mean(err21 ** 2))),
        "max_err_s11": float(np.max(err11)),
        "max_err_s21": float(np.max(err21)),
        "rms_inband": float(np.sqrt(np.mean(
            (err11[inband] ** 2 + err21[inband] ** 2) / 2.0))),
        "data_energy_max": float(np.max(data_energy)),
        "data_energy_deficit_db": float(
            -10.0 * np.log10(max(float(np.min(data_energy)), 1e-15))),
        "model_energy_max": float(np.max(model_energy)),
        "passive": bool(np.max(model_energy) <= 1.0 + PASSIVE_TOL),
        "stable": bool(np.all(np.imag(fit.poles_omega) > 0.0)),
        "iters": fit.iters,
        "n_points": int(f.size),
        "fit_span_omega": [float(omega.min()), float(omega.max())],
    }
    if s22 is not None and s22_m is not None:
        metrics["rms_s22"] = float(np.sqrt(np.mean(np.abs(s22_m - s22) ** 2)))
    rl_db = float(-20.0 * np.log10(max(float(np.max(np.abs(s11[inband]))),
                                        1e-15)))
    rl_model = float(-20.0 * np.log10(max(float(np.max(np.abs(s11_m[inband]))),
                                          1e-15)))
    # 等波纹带口径：取最外侧两个反射零点之间的区间。
    # 「|S21| 距峰值 X dB 以内」是坏口径——带边外一点点 |S11| 就冲上去，
    # 1.5 dB 门限会固定吃进 −5.35 dB 的 |S11|，测不出真实回波损耗。
    # 只认通带附近的反射零点：拟合出的 F 里可能有远端假根（端口相位加载），
    # 拿它们撑开区间会把整个扫频都算进「等波纹带」，回波损耗直接变成 0 dB。
    rr = (np.real(fit.refl_omega) if fit.refl_omega.size else np.zeros(0))
    rr = rr[np.abs(rr) <= 1.2]
    if rr.size >= 2:
        lo_r, hi_r = float(np.min(rr)), float(np.max(rr))
        rip_mask = (omega >= lo_r) & (omega <= hi_r)
        if not np.any(rip_mask):
            rip_mask = inband
    else:
        rip_mask = inband
    rl_pass = float(-20.0 * np.log10(max(float(np.max(np.abs(s11[rip_mask]))),
                                         1e-15)))
    rl_pass_model = float(-20.0 * np.log10(
        max(float(np.max(np.abs(s11_m[rip_mask]))), 1e-15)))
    s21_in = np.abs(s21_m[inband])
    ripple_db = float(20.0 * np.log10(max(float(s21_in.max()), 1e-15)
                                      / max(float(s21_in.min()), 1e-15)))

    # ---- 4) 极点表 / 零点表 ----
    span_max = float(np.max(np.abs(omega)))
    poles_rows = []
    for k, p in enumerate(sorted(fit.poles_omega,
                                 key=lambda v: -float(np.real(v)))):
        f_p, q_phys, q_proto = prototype_pole_f_q(complex(p), f0_hz, fbw)
        # 落在拟合域之外的极点只可能是拟合假象（端口相位加载、未建模的
        # 远端结构），必须如实标出来，不能混进「腔体」里
        in_band = bool(abs(float(np.real(p))) <= span_max
                       and abs(float(np.imag(p))) <= span_max)
        poles_rows.append({"k": k + 1,
                           "omega": [float(np.real(p)), float(np.imag(p))],
                           "f_ghz": f_p / 1e9,
                           "q": float(q_phys), "q_proto": float(q_proto),
                           "in_band": in_band})
    zeros_rows = []
    for k, z in enumerate(sorted(fit.zeros_omega,
                                 key=lambda v: float(np.real(v)))):
        row = {"k": k + 1,
               "omega": [float(np.real(z)), float(np.imag(z))],
               "in_band": bool(abs(complex(z)) <= 3.0 * span_max)}
        if abs(np.imag(z)) < 1e-9:
            row["f_ghz"] = omega_to_f_scalar(float(np.real(z)), f0_hz,
                                             fbw) / 1e9
            row["kind"] = "real"
        else:
            row["f_ghz"] = None
            row["kind"] = "complex"
        zeros_rows.append(row)

    # 均匀损耗 δ 有两个口径，报告里都给：
    #   delta_ub  = min Im(Ω_p)。无损极点本身 Im>0，所以 Im_p = δ + Im_无损
    #               ≥ δ —— 它是 δ 的**上界**，对应 Qu 的**下界**。
    #               （两次都差点写反：先是把它当 δ 本身，n=5 上差 0.13；
    #               接着又把 Qu 的方向写反。方向必须写清楚。）
    #   delta_fit = 找 δ 使 (F, P, E) 在 Ω + jδ 处满足 Feldtkeller 恒等式
    #               |F|² + |P|²/ε² = |E|²，即把损耗剥掉后能量守恒。
    #               只有数据真服从「均匀损耗」模型时它才准，故同时报残差。
    im_min = float(np.min(np.imag(fit.poles_omega))) if fit.n else 0.0
    delta_ub = im_min
    qu_lower = (1.0 / (delta_ub * fbw)) if delta_ub > 1e-12 else None
    delta_fit, feld_err = _estimate_delta(fit, omega)

    # ---- 5) 重建 Synthesis（可直接喂 matrix.py / 绘图）----
    syn = Synthesis(
        order=fit.n, rl_db=rl_db, eps=float(fit.eps), mode="extracted",
        zeros_omega=np.asarray(fit.zeros_omega, complex),
        refl_omega=np.asarray(fit.refl_omega, complex),
        f_omega=np.asarray(fit.f_omega, complex),
        p_omega=np.asarray(fit.p_omega, complex),
        e_omega=np.asarray(fit.e_omega, complex),
        poles_omega=np.asarray(fit.poles_omega, complex),
        e_s=e_s_from_omega(fit.e_omega),
        f0_hz=float(f0_hz), bw_hz=float(bw_hz),
        eps_rl=ripple_to_epsilon(rl_db) if rl_db > 0 else 0.0,
        notes=["实测提取：有耗模型，s_params 请用 delta=0 求值",
               f"S21 参考面相位 {fit.s21_phase_deg:+.2f}°（矩阵提取需另行校准）"],
    )

    warnings = []
    n_out = int(fit.n) - int(sum(1 for r in poles_rows if r["in_band"]))
    if n_out > 0:
        warnings.append(
            f"有 {n_out} 个极点落在拟合域之外，多半是端口相位加载或未建模的"
            f"远端结构，不是腔体：实际腔数可能是 {fit.n - n_out}。"
            "可传 n=该值重新提取，或放宽 fit_span。")
    if rl_pass < 6.0:
        warnings.append(
            f"等波纹带内回波损耗只有 {rl_pass:.2f} dB：数据可能不是滤波器"
            "响应，或 f0/带宽与数据不符。")
    if feld_err is not None and feld_err > 0.05:
        warnings.append(
            f"剥离均匀损耗后的能量残差 {feld_err:.3f}：数据不服从均匀损耗"
            "模型（色散/损耗不均匀），delta_fit 仅供参考。")
    if not metrics["passive"]:
        warnings.append("模型在拟合带上不满足无源性（|S11|²+|S21|² > 1），"
                        "请检查拟合域与阶数。")

    return {
        "ok": True,
        "n": int(fit.n),
        "nz": int(fit.nz),
        "warnings": warnings,
        "f0_hz": float(f0_hz), "bw_hz": float(bw_hz), "fbw": float(fbw),
        "f0_source": f0_source,
        "fit_span_omega": [float(omega.min()), float(omega.max())],
        "n_points": int(f.size),
        "poles": poles_rows,
        "n_inband": int(sum(1 for r in poles_rows if r["in_band"])),
        "zeros": zeros_rows,
        "poles_omega": [[float(np.real(p)), float(np.imag(p))]
                        for p in fit.poles_omega],
        "zeros_omega": [[float(np.real(z)), float(np.imag(z))]
                        for z in fit.zeros_omega],
        "refl_omega": [[float(np.real(z)), float(np.imag(z))]
                       for z in fit.refl_omega],
        "refl2_omega": ([[float(np.real(z)), float(np.imag(z))]
                         for z in np.roots(fit.f2_omega)]
                        if fit.f2_omega is not None else None),
        "eps": float(fit.eps),
        "s21_phase_deg": float(fit.s21_phase_deg),
        "rl_db": rl_db,
        "rl_model_db": rl_model,
        "rl_ripple_db": rl_pass,
        "rl_ripple_model_db": rl_pass_model,
        "ripple_db": ripple_db,
        "delta_ub": float(delta_ub),
        "qu_lower": qu_lower,
        "delta_fit": delta_fit,
        "feldtkeller_err": feld_err,
        "qu_fit": (1.0 / (delta_fit * fbw)
                   if delta_fit and delta_fit > 1e-12 else None),
        "metrics": metrics,
        "candidates": candidates,
        "syn": syn,
    }
