"""响应域目标拟合：把 ASM 的目标 x_c 从「拓扑实现」换成「冻结寄生后的响应拟合」。

为什么需要它（2026-12-06 真机复盘）
------------------------------------
上一轮闭环把 x_c rms 调到 0.034 就判「快达标了」，但实测响应只有 −0.9 dB。
根因是**目标矩阵长在一个与物理结构不符的拓扑上**：物理结构里存在 5~6 条
``(i,i+2)`` 寄生耦合（实测 +0.021~+0.054，三位有效数字稳定，不是提取噪声），
而目标矩阵在那些位置是 0。灵敏度极高 —— 从理想矩阵出发单独加任意一条实测
``(i,i+2)``，带内 S11 最差就从 −22 dB 掉到 −10.6~−16.9 dB。

拓扑实现（``realize_topology``）给出的目标**没法**考虑这些寄生：它假设拓扑
外的条目全为 0。正确做法是反过来 —— 把**当前实测**的非可调条目（寄生）当
已知常量冻结，只让可调条目去拟合理想响应：

    min_p  || S(build(p)) − S_ideal ||²     s.t.  p ∈ 各条目的可达范围

这样目标会随几何自适应：寄生变小，目标就自动更接近理想拓扑。

判决口径
--------
目标每轮都在变，**x_c 残差跨轮不可比**（上一轮的残差小不代表这一轮好），
所以开 ``fit_target`` 时必须同时把判决切到响应域（``ASMConfig.merit="resp"``）：

* 接受/拒绝 → ``m_resp_lin``（实测矩阵算出的全域线性幅度 rms，跨轮可比）
* 达标 → ``m_resp_db``（带内 dB rms）

符号锁
------
物理耦合的符号由几何决定（窗口在腔的哪一侧），软件改不了。实测 r1r3 在
[−1,+2] mm 全程 M(1,3) 都在 +0.024~+0.065，**翻不成负值**。默认
``sign_lock=True``：耦合条目只许在「实测同号、含 0」的区间里取，不许翻符号。
某条目确实能翻符号时，用绑定表行的 ``xc_lo`` / ``xc_hi`` 显式放开。
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

__all__ = [
    "measured_matrix", "xc_value", "default_xc_bounds",
    "matrix_response_error", "inband_s11_worst_db", "fit_target",
]

#: 各类条目的默认可达范围（Ω 域，x_c 口径）
RES_SPAN = 3.0        # 腔失谐：±0.5 mm × 5 Ω/mm ≈ ±2.5，留到 3
COUP_SPAN = 0.6       # 耦合：够覆盖「从 0 到两倍实测」
TAP_SPAN = 0.5        # 抽头：±50%


def measured_matrix(ex: dict) -> np.ndarray:
    """``extract_xc`` 的结果 -> 完整 (n+2)×(n+2) 实矩阵（与 x_c 同口径）。

    对角 = −Ω_k（x_c 里 Ω_k = −M_kk），抽头 = |M_S1|，其余 = M'_ik
    （已除掉内部端口耦合系数 κ）。**所有**实测条目都保留，包括没有变量
    绑定的寄生耦合 —— 它们正是要冻结的部分。
    """
    n = int(ex["n"])
    n2 = n + 2
    msf = np.asarray(ex["msf"], float)
    c = np.asarray(ex["c"], float)
    om = np.asarray(ex["omega_res"], float)
    loading = np.asarray(ex["loading"], float)
    m = np.zeros((n2, n2), float)
    m[1:n + 1, 1:n + 1] = msf
    for j in range(n):
        v = float(om[j])
        m[j + 1, j + 1] = -v if v == v else 0.0
    for j in range(n):
        g = float(loading[j]) / float(c[j, j]) if c[j, j] > 1e-9 else 0.0
        t = float(np.sqrt(g)) if g > 0 else 0.0
        if j == 0:
            m[0, 1] = m[1, 0] = t
        if j == n - 1:
            m[n + 1, n] = m[n, n + 1] = t
    return 0.5 * (m + m.T)


def _kind(entry, n2: int) -> str:
    i, k = int(entry[0]), int(entry[1])
    if i == k:
        return "res"
    if i == 0 or k == n2 - 1:
        return "tap"
    return "coup"


def xc_value(m: np.ndarray, entry, n2: Optional[int] = None) -> float:
    """矩阵条目 -> x_c 口径的标量（Ω_k / |M_S1| / M'_ik）。"""
    i, k = int(entry[0]), int(entry[1])
    n2 = int(n2 or m.shape[0])
    if i == k:
        return -float(m[i, i])
    if i == 0 or k == n2 - 1:
        return abs(float(m[i, k]))
    return float(m[i, k])


def default_xc_bounds(m: np.ndarray, entry, *, sign_lock: bool = True,
                      res_span: float = RES_SPAN, coup_span: float = COUP_SPAN,
                      tap_span: float = TAP_SPAN) -> tuple:
    """条目在物理上**可能**取到的 x_c 范围（实测值附近的可达域）。"""
    n2 = m.shape[0]
    kind = _kind(entry, n2)
    v = xc_value(m, entry, n2)
    if kind == "res":
        return (v - float(res_span), v + float(res_span))
    if kind == "tap":
        return (max(0.0, v * (1.0 - tap_span)), max(v * (1.0 + tap_span), 1e-6))
    if sign_lock:
        # 符号由几何定死：只许同号（含 0），不许翻
        if v >= 0:
            return (0.0, max(2.0 * abs(v), float(coup_span)))
        return (min(-2.0 * abs(v), -float(coup_span)), 0.0)
    return (v - float(coup_span), v + float(coup_span))


def _build(fixed: np.ndarray, entries: Sequence, p: np.ndarray) -> np.ndarray:
    m = fixed.copy()
    for v, e in zip(p, entries):
        i, k = int(e[0]), int(e[1])
        if i == k:
            m[i, i] = -float(v)          # x_c 是 Ω_k = −M_kk
        else:
            m[i, k] = m[k, i] = float(v)
    return m


def matrix_response_error(m: np.ndarray, target, *, delta: float = 0.0,
                          span: float = 2.0, band: float = 1.0,
                          n_om: int = 401) -> tuple:
    """耦合矩阵 -> 响应误差 (带内 dB rms, 全域线性幅度 rms)，与 ``asm.response_error`` 同口径。"""
    from .asm import response_error
    from .matrix import cm_response

    om = np.linspace(-float(span), float(span), int(n_om))
    s11, s21 = cm_response(np.asarray(m, float), om)
    return response_error(om, s11, s21, target, delta=delta,
                          span=float(span), band=float(band))


def inband_s11_worst_db(m: np.ndarray, band: float = 1.0,
                        n_om: int = 1001) -> float:
    """带内（|Ω| ≤ band）S11 最差值（dB）—— 物理意义最直接的达标指标。

    「带内回波损耗 ≥ X dB」是用户真正关心的量；dB rms 会被带边几个点拉高，
    不适合当达标线。
    """
    from .matrix import cm_response

    om = np.linspace(-float(band), float(band), int(n_om))
    s11, _ = cm_response(np.asarray(m, float), om)
    return float(np.max(20.0 * np.log10(np.maximum(np.abs(s11), 1e-12))))


def fit_target(m_meas: np.ndarray, free_entries: Sequence, target, *,
               delta: float = 0.0, bounds: Optional[dict] = None,
               sign_lock: bool = True, span: float = 4.0, band: float = 1.0,
               n_om: int = 401, in_weight: float = 3.0,
               s11_floor_db: Optional[float] = None,
               max_nfev: int = 800) -> dict:
    """冻结 ``m_meas`` 里除 ``free_entries`` 外的全部条目，拟合理想响应。

    Parameters
    ----------
    m_meas       : 实测完整矩阵（``measured_matrix`` 的输出）。
    free_entries : 可调条目（与 ASM 变量表同序）。
    target       : 综合目标（``Synthesis``，提供理想 S 参数）。
    bounds       : ``{entry: (lo, hi)}`` 显式覆盖默认可达域。
    sign_lock    : 耦合条目不许翻符号（默认 True）。
    s11_floor_db : **把理想 |S11| 的下限钳到这个值**（dB，负数）。给了就
        不去追比它更深的反射零点。实测（run 3c75da0a50）提取残差
        ``resid_max``≈0.035 相对 ``C_kk``=0.16~0.37 是 10%~20% 的误差，
        这个精度**撑不住 −49 dB 的深零点** —— 拟合把 x_c 推到那个区域，
        真实响应完全不跟随（矩阵口径 −15.89 dB vs 真实 −2.17 dB）。
        建议设成达标线再深一点（默认 −20 dB 对 −18 dB 达标线）。
        None = 不钳（追完整理想响应）。

    Returns
    -------
    dict：``x_star``（按 free_entries 顺序的 x_c 目标）、``m``（拟合矩阵）、
    ``cost`` / ``nfev`` / ``converged`` / ``bounds`` / ``s11_worst_db`` /
    ``warnings``。
    """
    m_meas = np.asarray(m_meas, float)
    n2 = m_meas.shape[0]
    entries = [(int(e[0]), int(e[1])) for e in free_entries]
    om = np.linspace(-float(span), float(span), int(n_om))
    from .matrix import cm_response
    from .poly import omega_to_f

    f = omega_to_f(om, float(target.f0_hz), float(target.bw_hz) / float(target.f0_hz))
    t11, t21 = target.s_params(f, delta=delta)
    # **只比幅度**：综合多项式的 S21 与 ``cm_response`` 的 S21 相位口径不同
    # （实测两者 |S11| 差 1.9e-12、|S21| 差到 1.41 —— 纯相位差）。按复数差拟合
    # 等于在追一个相位不可能对齐的目标（2026-12-06 实测：拟合 132 次求值
    # 「收敛」但带内 S11 只到 −5.1 dB）。判决（``asm.response_error``）本来就
    # 只看幅度，拟合与判决必须同口径。
    a11, a21 = np.abs(t11), np.abs(t21)
    if s11_floor_db is not None:
        # 不追比 floor 更深的零点 —— 提取精度撑不住，真实响应不会跟随
        a11 = np.maximum(a11, float(10.0 ** (float(s11_floor_db) / 20.0)))
    w = np.where(np.abs(om) <= float(band), float(in_weight), 1.0)

    fixed = m_meas.copy()
    for (i, k) in entries:
        fixed[i, k] = fixed[k, i] = 0.0

    p0, lo, hi, used = [], [], [], []
    for e in entries:
        v = xc_value(m_meas, e, n2)
        if not np.isfinite(v):
            v = 0.0
        b = (bounds or {}).get(e)
        if b is None:
            b = default_xc_bounds(m_meas, e, sign_lock=sign_lock)
        blo = -np.inf if b[0] is None else float(b[0])
        bhi = np.inf if b[1] is None else float(b[1])
        if blo > bhi:
            blo, bhi = bhi, blo
        # 起点必须落在界内（实测值可能正好在界外，例如符号锁的 0 界）
        v = min(max(v, blo + 1e-9), bhi - 1e-9) if bhi - blo > 2e-9 else 0.5 * (blo + bhi)
        p0.append(v)
        lo.append(blo)
        hi.append(bhi)
        used.append((blo, bhi))
    p0 = np.array(p0, float)
    lo = np.array(lo, float)
    hi = np.array(hi, float)

    def resid(p):
        s11, s21 = cm_response(_build(fixed, entries, p), om)
        return np.concatenate([w * (np.abs(s11) - a11),
                               w * (np.abs(s21) - a21)])

    warnings: list[str] = []
    try:
        from scipy.optimize import least_squares
    except Exception:                                    # noqa: BLE001
        warnings.append("scipy 缺失：响应域目标拟合被跳过，目标 = 实测值（闭环不会动）")
        return {"x_star": p0, "m": _build(fixed, entries, p0), "cost": float("nan"),
                "nfev": 0, "converged": False, "bounds": used,
                "s11_worst_db": float("nan"), "warnings": warnings}

    sol = least_squares(resid, p0, bounds=(lo, hi), method="trf", x_scale="jac",
                        ftol=1e-12, xtol=1e-12, gtol=1e-12,
                        max_nfev=int(max_nfev))
    p = np.asarray(sol.x, float)
    m_fit = _build(fixed, entries, p)
    s11, _ = cm_response(m_fit, om)
    inb = np.abs(om) <= float(band)
    worst = float(np.max(20.0 * np.log10(np.maximum(np.abs(s11[inb]), 1e-12))))
    if not sol.success:
        warnings.append(f"响应域目标拟合未完全收敛：{sol.message}")
    return {"x_star": p, "m": m_fit, "cost": float(sol.cost),
            "nfev": int(sol.nfev), "converged": bool(sol.success),
            "bounds": used, "s11_worst_db": worst, "warnings": warnings}
