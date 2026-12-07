"""PZ Studio 核心：以「零极点」为一等公民的滤波器综合。

设计立场（与 filter_studio_v3 的区别）
--------------------------------------
v3 的入口是耦合矩阵：指标 -> 矩阵 -> 响应，零极点只是中间产物。
本模块反过来：

    指标 -> 零极点（传输零点 / 反射零点 / 原型极点） -> 响应 / 多项式

多项式 P/F/E 只作为「零极点的展开形式」提供，用于导出和与文献对照。

记号（Cameron 惯例，全部在归一化低通域）
----------------------------------------
Ω = (f/f0 - f0/f) / FBW，  f = f0·(0.5·FBW·Ω + sqrt((0.5·FBW·Ω)²+1))
    Ω 是实频率轴；复 Ω 是原型的复平面（相当于 s/j）。
响应：
    S21(Ω) = P(Ω) / (ε E(Ω)),    S11(Ω) = F(Ω) / E(Ω)
    E 取   F² + P²/ε²   的上半平面根（稳定谱因子），
    |S11|² + |S21|² = 1 自动成立。
    P 的根 = 传输零点；F 的根 = 反射零点；E 的根 = 原型极点（Im>0）。

ε 的说明：F 保持首一（谱分解依赖它的尺度），所以 ε 吸收 F 的归一化
常数；响应形状只取决于 ε·F 的乘积，与教科书 ε 等价。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


# ---------------------------------------------------------------------------
# 基本换算
# ---------------------------------------------------------------------------

def ripple_to_epsilon(rl_db: float) -> float:
    """回波损耗（dB）-> 教科书纹波因子 ε。RL=20dB -> ε=0.1005。"""
    if rl_db <= 0:
        raise ValueError("回波损耗必须 > 0 dB")
    return 1.0 / math.sqrt(10.0 ** (rl_db / 10.0) - 1.0)


def epsilon_to_ripple_db(eps: float) -> float:
    """ε -> 通带纹波（dB）。"""
    return 10.0 * math.log10(1.0 + eps * eps)


def omega_to_f(omega, f0_hz: float, fbw: float):
    """实 Ω -> 物理频率（Hz）。向量化。"""
    x = 0.5 * fbw * np.asarray(omega, dtype=float)
    return f0_hz * (x + np.sqrt(x * x + 1.0))


def f_to_omega(f_hz, f0_hz: float, fbw: float):
    """物理频率（Hz）-> 实 Ω。"""
    r = np.asarray(f_hz, dtype=float) / f0_hz
    return (r - 1.0 / r) / fbw


def omega_to_f_scalar(omega: float, f0_hz: float, fbw: float) -> float:
    x = 0.5 * fbw * omega
    return f0_hz * (x + math.sqrt(x * x + 1.0))


def prototype_pole_f_q(p: complex, f0_hz: float, fbw: float):
    """原型极点 Ω_p -> (腔频 Hz, 物理 Q, 原型 Q)。

    本工具用 Ω = s/j，因此
        Re(Ω) = 原型自然频率 ω_p，
        Im(Ω) = -σ_p ≥ 0（稳定极点，正值＝衰减）。
    s 平面极点 Q = ω_p / (2|σ_p|) = |Re Ω| / (2·Im Ω)。

    带通映射（窄带展开） s_phys ≈ jω0 + (ω0·FBW/2)(σ_p + jω_p)：
        f_nat  = f0 + (BW/2)·Re(Ω)          （精确值走 exact Ω->f 映射）
        Q_phys = (2·f0 + BW·Re Ω) / (2·BW·Im Ω)

    注意 Q 不是 Im/(2Re)——那是把 σ 和 ω 弄反了，会算出 0.1 量级的假 Q。
    """
    re_p = float(np.real(p))
    im_p = float(np.imag(p))
    f_p = omega_to_f_scalar(re_p, f0_hz, fbw)
    bw_hz = fbw * f0_hz
    q_proto = (abs(re_p) / (2.0 * im_p)) if im_p > 1e-15 else float("inf")
    q_phys = ((2.0 * f0_hz + bw_hz * re_p) / (2.0 * bw_hz * im_p)
              if im_p > 1e-15 else float("inf"))
    return f_p, q_phys, q_proto


def e_s_from_omega(e_omega):
    """E(Ω) -> E(s)，代换 Ω = s/j：a_k -> a_k·(-j)^(n-k)。

    Ω 平面里 E 带复系数（Ω=s/j 的旋转所致）；转到 s 平面后
    特征多项式为实系数——这就是教科书里的 E(s)，导出时需要它。
    """
    c = np.asarray(e_omega, dtype=complex)
    n = len(c) - 1
    rot = np.array([(-1j) ** (n - k) for k in range(n + 1)])
    return np.real(np.real_if_close(c * rot, tol=1000))


# ---------------------------------------------------------------------------
# Cameron 递归：由传输零点构造等波纹分子 F(Ω)
# ---------------------------------------------------------------------------

def _uv_recursion(order: int, zeros):
    """Cameron U/V 递归（Ω 域）。

    zeros: 有限传输零点（Ω 域），实数或共轭复对，|z| > 1；
           允许复数——这是复数 TZ（CQ / 三分区）综合的关键。
    返回 (U, V)，U 正比于 F(Ω)。
    """
    m = len(zeros)
    if m > order:
        raise ValueError(
            f"有限零点数 {m} 超过阶数 {order}（canonical 上限）")
    zk = [complex(z) for z in zeros] + [complex(np.inf, 0.0)] * (order - m)

    z0 = zk[0]
    if np.isinf(z0):
        u = np.array([1.0 + 0j, 0.0 + 0j])
        v = np.array([1.0 + 0j])
    else:
        u = np.array([1.0 + 0j, -1.0 / z0])
        v = np.array([np.sqrt(1.0 - 1.0 / (z0 * z0))])

    w2 = np.array([1.0 + 0j, 0.0 + 0j, -1.0 + 0j])
    for k in range(2, order + 1):
        z = zk[k - 1]
        if np.isinf(z):
            a = np.array([1.0 + 0j, 0.0 + 0j])
            b = 1.0 + 0j
        else:
            a = np.array([1.0 + 0j, -1.0 / z])
            b = np.sqrt(1.0 - 1.0 / (z * z))
        u2 = np.convolve(u, a) + b * np.convolve(w2, v)
        v2 = np.convolve(v, a) + b * u
        u, v = u2, v2
    return u, v


def _real_poly(coeffs, tol=1e-7):
    """把共轭对称零点算出的近实多项式清理成实系数。"""
    c = np.asarray(coeffs, dtype=complex)
    mx = np.max(np.abs(c)) if c.size else 0.0
    if mx == 0:
        raise ValueError("多项式全零")
    c = c / mx
    if np.max(np.abs(c.imag)) > tol:
        raise ValueError(
            "传输零点必须共轭成对（复零点要成对出现），"
            f"多项式虚部残留 {np.max(np.abs(c.imag)):.2e}")
    return np.real(c)


def reflection_poly_omega(order: int, zeros=()):
    """等波纹条件下 F(Ω)（反射零点多项式），首一化。"""
    if order < 2:
        raise ValueError("阶数必须 >= 2")
    zs = [complex(z) for z in zeros]
    for z in zs:
        if abs(z) <= 1.0:
            raise ValueError(f"传输零点 |Ω| 必须 > 1（收到 {z}）")
    for z in zs:
        if abs(z.imag) > 1e-12:
            partner = [w for w in zs
                       if abs(w - np.conj(z)) < 1e-9 and w is not z]
            if not partner:
                raise ValueError(f"复传输零点 {z} 缺少共轭伙伴")
    u, _v = _uv_recursion(order, zs)
    f = _real_poly(u)
    return f / f[0]


# ---------------------------------------------------------------------------
# 谱分解：E(Ω) 取 F² + P²/ε² 的上半平面根
# ---------------------------------------------------------------------------

def spectral_factor_e(f_omega, p_omega, eps: float):
    """稳定谱因子 E(Ω)：R = F² + P²/ε²，取 Im(Ω) > 0 的根。

    **E 不是首一的**：其首项必须等于 sqrt(R 的首项)。R 的首项是
    (1 + 1/ε²)——因为 F、P 都首一，P²/ε² 与 F² 同阶（只在
    零点数 = 阶数、即 fully canonical 时才出现）。若强行首一化，
    |E|² 会整体缩小 (1+1/ε²) 倍，|S11|²+|S21|² 就变成 1+1/ε²
    （ε 大的 canonical 配置会差 1% 量级）。

    非对称传输零点时 E 带复系数是正常的——原型响应本身可以不对称，
    物理带通由 Ω->f 映射保证可实现性（腔体级实现另由矩阵/调谐层负责）。
    """
    ff = np.polymul(f_omega, f_omega)
    pp = np.polymul(p_omega, p_omega) / (eps * eps)
    R = np.polyadd(ff, pp)
    roots = np.roots(R)
    up = roots[np.imag(roots) > 0]
    n = len(f_omega) - 1
    if len(up) != n:
        raise ValueError(
            f"谱分解失败：上半平面根 {len(up)} 个，期望 {n}")
    e = np.poly(up)
    # 首项放大到 sqrt(R[0])（R[0] = 1 + 1/ε² > 0）
    return e * math.sqrt(abs(R[0]))


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

@dataclass
class Synthesis:
    """一次零极点综合的完整结果。"""

    order: int
    rl_db: float
    eps: float                      # 求值用（含 F 尺度校准）
    mode: str                       # "equiripple" | "custom"
    zeros_omega: np.ndarray         # 传输零点（复）
    refl_omega: np.ndarray          # 反射零点（F 的根）
    f_omega: np.ndarray             # F(Ω)，首一，实系数
    p_omega: np.ndarray             # P(Ω)，首一，实系数
    e_omega: np.ndarray             # E(Ω)，首项 = sqrt(1+1/ε²)，可能复系数
    poles_omega: np.ndarray         # E 的根，Im>0（原型极点）
    e_s: np.ndarray = None          # E(s) = E(Ω=s/j)，实系数
    # 设计指标
    f0_hz: float = 1.9e9
    bw_hz: float = 50e6
    eps_rl: float = 0.0             # 教科书 ε = 1/sqrt(10^(RL/10)-1)
    notes: list = field(default_factory=list)

    # -- 求值 ----------------------------------------------------------
    def s_params(self, f_hz, delta: float = 0.0):
        """返回 (s11, s21)，按物理频率（Hz）。

        F/P/E 是 Ω 域实系数多项式，物理频率处代入实 Ω（E 的根取自
        R(Ω)=F²+P²/ε² 上半平面，实轴上 |E|²=R 成立）。
        delta > 0 时按 Cameron 均匀损耗口径求值：s → s+δ 等价于
        Ω → Ω − jδ（与 v3 lossy_s21 在 s=δ+jω 处求值同口径）。
        能量守恒只在 delta = 0 时成立。
        """
        f_hz = np.atleast_1d(np.asarray(f_hz, dtype=float))
        om = f_to_omega(f_hz, self.f0_hz, self.bw_hz / self.f0_hz)
        s = om - 1j * float(delta)
        e = np.polyval(self.e_omega, s)
        s21 = np.polyval(self.p_omega, s) / (self.eps * e)
        s11 = np.polyval(self.f_omega, s) / e
        return s11, s21

    def group_delay_s(self, f_hz):
        """群时延（秒），数值微分。"""
        f_hz = np.asarray(f_hz, dtype=float)
        _, s21 = self.s_params(f_hz)
        ph = np.unwrap(np.angle(s21))
        w = 2.0 * np.pi * f_hz
        return -np.gradient(ph, w)

    # -- 物理换算 ------------------------------------------------------
    def pole_table(self):
        """原型极点 -> 等效腔频/Q（诊断用，供后续调谐对照）。

        每个自然频率在 ±Re(Ω) 各出现一次（正/负频率镜像，物理上同一共振）；
        复极点成对出现，Real 相同的两行是对称镜像。
        """
        rows = []
        fbw = self.bw_hz / self.f0_hz
        pts = sorted(self.poles_omega, key=lambda p: -float(np.real(p)))
        for k, p in enumerate(pts):
            f_p, q_phys, q_proto = prototype_pole_f_q(
                complex(p), self.f0_hz, fbw)
            rows.append({"k": k + 1,
                         "omega": [float(np.real(p)), float(np.imag(p))],
                         "f_ghz": f_p / 1e9,
                         "q": float(q_phys),
                         "q_proto": float(q_proto)})
        return rows

    def tz_table(self):
        """传输零点表（Ω 与物理频率）。实零点给 f；复零点给复坐标。"""
        fbw = self.bw_hz / self.f0_hz
        rows = []
        for k, z in enumerate(self.zeros_omega):
            row = {"k": k + 1, "omega": [float(np.real(z)),
                                         float(np.imag(z))]}
            if abs(np.imag(z)) < 1e-9:
                row["f_ghz"] = omega_to_f_scalar(float(np.real(z)),
                                                 self.f0_hz, fbw) / 1e9
                row["kind"] = "real"
            else:
                row["f_ghz"] = None
                row["kind"] = "complex"
            rows.append(row)
        return rows


# ---------------------------------------------------------------------------
# 综合入口
# ---------------------------------------------------------------------------

def synthesize(order: int, rl_db: float, zeros=(),
               mode: str = "equiripple", refl_zeros=None,
               f0_hz: float = 1.9e9, bw_hz: float = 50e6) -> Synthesis:
    """零极点综合。

    mode="equiripple": 由 (order, RL, zeros) 生成等波纹 F（Cameron 递归）。
    mode="custom":     直接用用户给的反射零点（Ω 域）构造 F，E 用谱分解。
    """
    order = int(order)
    if order < 2:
        raise ValueError("阶数必须 >= 2")
    zeros = np.array([complex(z) for z in zeros], dtype=complex)

    if mode == "equiripple":
        f_omega = reflection_poly_omega(order, zeros)
    elif mode == "custom":
        if not refl_zeros:
            raise ValueError("custom 模式需要给出反射零点")
        rz = np.array([complex(z) for z in refl_zeros], dtype=complex)
        if len(rz) != order:
            raise ValueError(f"反射零点数量 {len(rz)} 必须等于阶数 {order}")
        f_omega = np.real(np.poly(rz))
        f_omega = f_omega / f_omega[0]
    else:
        raise ValueError(f"未知模式 {mode}")

    p_omega = np.real(np.poly(zeros)) if len(zeros) else np.array([1.0])

    # ε 校准：F 保持首一（谱分解依赖它的尺度），ε 吸收归一化常数。
    # 带边 Ω=1：|S21|² = 1/(1+ε²(F/P)²) = 10^(-RL/10)。
    f_at1 = float(np.real(np.polyval(f_omega, 1.0)))
    p_at1 = float(np.real(np.polyval(p_omega, 1.0)))
    if abs(f_at1) < 1e-12 or abs(p_at1) < 1e-12:
        raise ValueError("F(1) 或 P(1) 为零，无法在带边校准")
    eps = abs(p_at1 / f_at1) / math.sqrt(10.0 ** (rl_db / 10.0) - 1.0)

    e_omega = spectral_factor_e(f_omega, p_omega, eps)
    poles = np.roots(e_omega)
    refl_omega = np.roots(f_omega)

    return Synthesis(
        order=order, rl_db=float(rl_db), eps=eps, mode=mode,
        zeros_omega=zeros, refl_omega=refl_omega,
        f_omega=f_omega, p_omega=p_omega, e_omega=e_omega,
        poles_omega=poles,
        e_s=e_s_from_omega(e_omega),
        f0_hz=float(f0_hz), bw_hz=float(bw_hz),
        eps_rl=ripple_to_epsilon(float(rl_db)),
    )


# ---------------------------------------------------------------------------
# 响应 / 指标
# ---------------------------------------------------------------------------

def loss_delta(qu: float, fbw: float) -> float:
    """归一化谐振器损耗增量 δ = 1/(Qu·FBW)；Qu 未设时为 0（与 v3 相同）。"""
    if not qu or not fbw or qu <= 0.0 or fbw <= 0.0:
        return 0.0
    return 1.0 / (float(qu) * float(fbw))


def response_metrics(syn: Synthesis, qu: float = 0.0, span_bw: float = 4.0,
                     points: int = 1601):
    """曲线 + 指标。口径与 filter_studio_v3 的综合页一致：

    - 物理频轴：f0 ± span_bw·BW 内均匀 linspace（默认 4×BW、1601 点，
      等波纹在图上清晰可见）；
    - 无载 Qu：Cameron 均匀损耗 δ = 1/(Qu·FBW)，损耗加在曲线上
      （与 v3 的 lossy_s21 同口径）；qu<=0 时无损耗。
    """
    fbw = syn.bw_hz / syn.f0_hz
    delta = loss_delta(qu, fbw)
    f = np.linspace(syn.f0_hz - span_bw * syn.bw_hz,
                    syn.f0_hz + span_bw * syn.bw_hz, int(points))
    om_grid = f_to_omega(f, syn.f0_hz, fbw)
    s11, s21 = syn.s_params(f, delta=delta)
    gd = syn.group_delay_s(f)
    db = lambda x: 20.0 * np.log10(np.maximum(np.abs(x), 1e-15))

    inband = np.abs(om_grid) <= 1.0
    s21_db = db(s21)
    s11_db = db(s11)

    # 无损参考（纹波/回波验收指标）；能量守恒用无损口径
    s11_0, s21_0 = syn.s_params(f)
    s21_db_0 = db(s21_0)
    s11_db_0 = db(s11_0)

    metrics = {
        "ripple_db": float(s21_db_0[inband].max() - s21_db_0[inband].min()),
        "il_db": float(-s21_db_0[inband].max()),
        "rl_min_db": float(-s11_db_0[inband].max()),
        "energy_err": float(np.max(np.abs(np.abs(s11_0) ** 2
                                          + np.abs(s21_0) ** 2 - 1.0))),
        "f_lo_ghz": float(f[0] / 1e9), "f_hi_ghz": float(f[-1] / 1e9),
        "span_bw": float(span_bw), "points": int(points),
    }
    if delta > 0.0:
        il_c = float(-s21_db[np.argmin(np.abs(f - syn.f0_hz))])
        metrics["loss"] = {"qu": float(qu), "delta": float(delta),
                           "il_center_db": il_c}
    if len(syn.zeros_omega):
        real_z = syn.zeros_omega[np.abs(syn.zeros_omega.imag) < 1e-9].real
        if len(real_z):
            fz = omega_to_f(real_z, syn.f0_hz, fbw)
            _, s21z = syn.s_params(fz)
            metrics["tz_depth_db"] = float(np.max(db(s21z)))
        else:
            metrics["tz_depth_db"] = None
    else:
        metrics["tz_depth_db"] = None

    return {
        "freq_ghz": (f / 1e9).tolist(),
        "s21_db": s21_db.tolist(),
        "s11_db": s11_db.tolist(),
        "gd_ns": (gd * 1e9).tolist(),
        "metrics": metrics,
    }
