"""耦合矩阵域空间映射（ASM）闭环 —— 粗模型量 x_c = 折叠耦合矩阵条目。

为什么 x_c 用矩阵条目而不是零极点
----------------------------------
零极点做 x_c 有个**信息缺口**：S11 = F/E，极点只定死 E 的根，F（反射零点）
完全自由。实测中零极点残差压到 6e-5、带内响应仍差 4.3 dB —— 反射零点只差
0.02 Ω，回波损耗就差 5.7 dB。补反射零点又不行：它的提取噪声与有限差分
信号同量级，雅可比是噪声（关掉 Broyden、每轮精确重建雅可比仍不收敛，
已实测）。

耦合矩阵没有这个缺口：**N+2 矩阵完全确定响应**。而且变量与条目天然
一一对应 —— 腔尺寸 r_k ↔ 对角元 M_kk，耦合窗口 r_k,k+1 ↔ M_k,k+1，
雅可比 B 接近对角，正是 Cameron §15.3.1.2 空间映射最理想的情形。

多端口 Y 参数路线（刘江凡等，《微波学报》2024；Liao 2007 MWCL；Hu & Wu
2014 TMTT）：HFSS 里给每个谐振腔加内部 lump port，导出 (N+2) 端口 Y 参数，
则 ``Z_n = Y_n⁻¹ = G + jΩC + jM``，耦合矩阵与各腔损耗**解析反解**，
不用 VF 拟合，也不用去嵌外部端口相位。详见 ``ymatrix.py``。

三层变量
--------
    x_f  几何量（mm，HFSS 变量 r1 / r1r2 …）
    x_c  矩阵条目 M[i,k]（每个变量一个条目）
    B    ∂x_c/∂x_f（有限差分起步，Broyden 秩-1 修正）

判决一律用响应域（两端口 S 参数），矩阵残差只用来解 Δx_f。
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np

from .poly import Synthesis, f_to_omega, omega_to_f, loss_delta
from .matrix import to_folded, transversal_matrix

__all__ = [
    "MAX_PROBE_MM", "Variable", "ASMConfig", "ASMState",
    "target_matrix", "matrix_features", "y_to_two_port",
    "response_error", "step_improved", "probe_groups", "run_asm",
    "SyntheticYFilter",
]

MAX_PROBE_MM = 0.05      # 单步几何改变量的默认信赖域半径
_DB_FLOOR = -90.0        # dB 域比较的下限，避免 log(0)


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
@dataclass
class Variable:
    """一个可调几何变量，绑定到耦合矩阵的一个条目。

    entry 用矩阵节点序 (S, 1..N, L) 的下标：腔 k 的自耦合是 (k, k)，
    相邻耦合是 (k, k+1)，交叉耦合是 (k, j)。
    """

    name: str
    entry: tuple
    x0: float
    lo: Optional[float] = None
    hi: Optional[float] = None
    step: Optional[float] = None      # 有限差分步长；None = 用 cfg.fd_step
    #: 雅可比探测步长（mm）；None = 沿用 ``step``。
    #: **必须按灵敏度分档**：真机实测腔半径 ≈5 Ω/mm、耦合窗口 ≈0.03~0.6 Ω/mm，
    #: 统一 0.02 mm 时窗口的 |Δx_c| 只有 0.0005~0.006，提取噪声 0.035，
    #: 信噪比 0.01~0.17 —— 整个雅可比列是纯噪声（2026-12-06，8 腔 18 变量）。
    probe_step: Optional[float] = None
    trust: Optional[float] = None     # 单步信赖域；None = 用 cfg.trust
    unit: str = "mm"

    def bounds(self) -> tuple:
        lo = -np.inf if self.lo is None else float(self.lo)
        hi = np.inf if self.hi is None else float(self.hi)
        return lo, hi

    def fd_step(self, cfg: "ASMConfig") -> float:
        return float(self.step if self.step is not None else cfg.fd_step)

    def jac_step(self, cfg: "ASMConfig") -> float:
        """探测雅可比用的步长，优先级 probe_step > step > cfg.fd_step。"""
        if self.probe_step is not None:
            return float(self.probe_step)
        return self.fd_step(cfg)

    def trust_radius(self, cfg: "ASMConfig") -> float:
        return float(self.trust if self.trust is not None else cfg.trust)


@dataclass
class ASMConfig:
    """闭环配置。"""

    f0_hz: float
    bw_hz: float
    max_iter: int = 12
    trust: float = MAX_PROBE_MM
    trust_max: float = 0.2
    #: 信赖域下限。**不要低于 1e-3** —— 实测（run 3c75da0a50）连续 10 轮被拒
    #: 后信赖域一路减半到 2.5e-4 mm（0.25 μm），而腔失谐残差 0.02~0.03 Ω
    #: 需要 ~0.005 mm 级调整，信赖域比它还小就**物理上改不动了**，后面 10 轮
    #: 加 3 次 fd 雅可比重建（57 次仿真）全部白费。
    trust_min: float = 1e-3
    #: 重建雅可比后把信赖域恢复到至少这么大。重建要花 nvar 次仿真，
    #: 信赖域却还停在被拒时缩小的值 —— 那这 nvar 次仿真换来的新方向
    #: 一步也走不出去，重建等于白做（实测就是白做了 3 次）。
    trust_rebuild: float = MAX_PROBE_MM
    fd_step: float = 0.02
    damp: float = 0.0             # Tikhonov 阻尼
    jac_mode: str = "fd"          # "fd" = 逐变量有限差分（nvar 次仿真，最准）；
                                  # "probe_groups" = 按影响条目着色分组探测
                                  # （4~5 次，组内互不串扰）；"probe_diag" = 全部
                                  # 变量一次探测得对角灵敏度（真机实测符号反）；
                                  # "identity" = 单位阵起步
    #: 雅可比重建策略。
    #:
    #: ``"auto"``（历史行为）= 连续 ``rebuild_after`` 轮不改善就重建；被拒时
    #: 还可能按 ``escalate_fd`` 升级到 fd。重建要花 nvar 次仿真。
    #:
    #: ``"never"`` = **只在第 0 轮建一次 B⁽⁰⁾，之后完全靠 Broyden 秩-1 修正**，
    #: 步被拒只缩信赖域、不重建。这是 Cameron §15.3.1.2 与刘江凡等 2024 的
    #: 标准做法（4 次迭代收敛），也是「每轮 1 次仿真」预算下唯一走得通的配置。
    #:
    #: 为什么真机不能靠 ``identity`` 省掉 B⁽⁰⁾（2026-12-07 实测，8 腔 19 变量，
    #: 43 个探测 snp）：代理 x_c 对几何高度线性（全矩阵回归残差 0.0012，
    #: 留一预测 0.0015），但**对角模型只解释 35% 的方差**（残差 0.0264 vs
    #: x_c 自身 rms 0.0327）—— 耦合窗口条目的变化主要来自别的变量
    #: （x_c[r2r3] 与几何 r1r3 相关 −0.99）。B⁽⁰⁾=I 等价于对角先验，方向会错。
    jac_rebuild: str = "auto"
    tol_xc: float = 1e-3          # max|M* − M| 达标门限（归一化 Ω 域）
    #: rms 残差达标门限；<=0 表示不作独立门限（仍要求 max ≤ tol_xc）。
    tol_xc_rms: float = 0.0
    #: **接受/拒绝一律用 rms 残差**，不用 max。
    #: 实测（8 腔 18 变量真机）：每一步都让 11~15 个条目变好、rms 单调下降，
    #: 但 max 残差被单个噪声条目顶上去，于是整步被否决 —— 6 轮里 5 轮拒绝，
    #: xc_err 从 0.821 只走到 0.817。max 只用来判「达标」，不判「这一步好不好」。
    accept_by_rms: bool = True
    #: 步被拒后是否**立刻升级到逐变量有限差分**（fd）。
    #: 实测 probe_diag（18 个变量同时推 h 的单次探测）被串扰污染：腔 8、r1r2、
    #: in1、r1r4 的灵敏度**符号是反的**，腔 1/腔 8 幅度差 3 倍；耦合窗口条目
    #: 根本不是对角的（对角模型只解释 4%~24% 的方差）。用它解出来的步长方向
    #: 是错的，只能靠升级到 fd 才能拿到真雅可比。
    escalate_fd: bool = False
    #: 单步允许的 |Δx_c| 上限（Ω）。给了就按灵敏度把信赖域缩成
    #: ``min(用户 cap, dxc_step/|B_jj|)`` —— 腔半径灵敏度 ≈5 Ω/mm、耦合窗口
    #: ≈0.15~0.6 Ω/mm，差 20~30 倍，统一几何步长会让窗口一步只动 0.01 Ω，
    #: 淹没在提取误差里。None = 只受用户 cap 约束。
    dxc_step: Optional[float] = None
    #: 提取噪声水平（Ω）。真机 8 腔实测 ``resid_max`` ≈ 0.035。给了就按
    #: 信噪比检查每个探测：|Δx_c| < probe_min_snr·noise 的列判为**不可信**，
    #: 该列清零并冻结这个变量本轮的信赖域 —— 宁可不动，也不能让噪声方向
    #: 推着几何乱走。0 = 不检查。
    xc_noise: float = 0.0
    #: 探测要达到的 |Δx_c| 目标（Ω）。信噪比不够时按 ``probe_dxc/|Δx_c|``
    #: 放大步长重探（最多 ``probe_retries`` 次，且不越界）。None = 不放大。
    probe_dxc: Optional[float] = None
    probe_retries: int = 2
    probe_min_snr: float = 3.0
    #: 单次重探最多把步长放大多少倍（防步长失控）
    probe_grow: float = 12.0
    tol_resp_db: float = 0.05     # 带内 dB rms 达标门限
    tol_resp_lin: float = 4e-3    # 全域线性幅度 rms 达标门限
    resp_span: float = 2.0        # 线性误差的 Ω 半宽
    resp_band: float = 1.2        # 带内 dB 误差的 Ω 半宽
    broyden: bool = True
    rebuild_after: int = 3        # 连续这么多次不改善后重建雅可比
    #: 用不用响应（带内 dB / 全域线性幅度）判达标与接受/拒绝。
    #: **False = 只按 x_c 残差**。外部链路不通时必须关掉：实测 HFSS 模型里
    #: S(2,1) 只有 −98.8 dB（外部端口之间断开，只用腔块 Y 提取），响应误差
    #: 恒为几十 dB，永远判不达标，而 x_c 其实在正常收敛。
    use_response: bool = True
    #: 判决口径。``"xc"`` = 按 x_c 残差（历史行为）；
    #: ``"resp"`` = 按**实测矩阵算出的响应**（``m_resp_lin`` 判接受/拒绝、
    #: ``m_s11_worst_db`` 判达标）。⚠ **实测这是失效的代理指标**（见下）。
    #: ``"true"`` = 按 **snp 腔端口开路折算的真实响应**（``resp_db`` 判接受/
    #: 拒绝、``t_s11_worst_db`` 判达标）。**真实链路请用这个**。
    #:
    #: 为什么不能用 ``"resp"``（2026-12-06 run 3c75da0a50 实测）：
    #: 起点时两个口径一致（都 −0.14 dB），越优化越不一致 —— 矩阵口径走到
    #: −15.89 dB 而真实响应只有 −2.17 dB，**排序完全相反**。原因是提取残差
    #: ``resid_max``≈0.035 相对 ``C_kk``=0.16~0.37 是 10%~20% 的误差，
    #: 这个精度算不出矩阵口径里那个 −48.9 dB 的深反射零点（真实只有 −5.6 dB）。
    #: 拿矩阵口径当判决 = 优化一个假目标，92 次仿真里 69 次是无效步。
    merit: str = "xc"
    #: ``merit="resp"`` 时的达标线（带内 dB rms，矩阵口径）。
    tol_m_resp_db: float = 1.0
    #: ``merit="resp"`` 时的**主**达标线：带内 S11 最差值（dB，负数）。
    tol_m_s11_db: float = -18.0
    #: ``merit="true"`` 时的达标线：**真实 snp 折算**的带内 S11 最差值（dB）。
    tol_t_s11_db: float = -18.0

    def validate(self) -> None:
        if self.f0_hz <= 0 or self.bw_hz <= 0:
            raise ValueError("f0 与带宽必须为正")
        if self.jac_mode not in ("fd", "probe_groups", "probe_diag", "identity"):
            raise ValueError(f"未知 jac_mode: {self.jac_mode}")
        if self.jac_rebuild not in ("auto", "never"):
            raise ValueError(f"未知 jac_rebuild: {self.jac_rebuild}")
        if self.merit not in ("xc", "resp", "true"):
            raise ValueError(f"未知 merit: {self.merit}")


@dataclass
class ASMState:
    """一轮迭代的状态（供 GUI / 日志展示）。"""

    it: int = 0
    phase: str = "init"           # "init" | "jacobian" | "step"
    accepted: bool = True
    n_sim: int = 0
    resp_db: float = float("nan")
    resp_lin: float = float("nan")
    xc_err: float = float("nan")  # max|x_c* − x_c|
    xc_rms: float = float("nan")  # rms(x_c* − x_c) —— 接受/拒绝用这个
    trust: float = float("nan")
    x_f: np.ndarray = None
    qu_min: float = float("nan")
    note: str = ""


# ---------------------------------------------------------------------------
# 目标矩阵 / 特征
# ---------------------------------------------------------------------------
def target_matrix(syn: Synthesis):
    """综合结果 -> 折叠拓扑的 (N+2) 目标矩阵 + 端口电容。

    折叠拓扑是 Cameron 的标准形，与「腔 k / 耦合窗口 k,k+1」的物理实现
    一一对应，所以 ASM 的变量直接绑定到它的条目上。
    """
    m_t, c_ports, _ = transversal_matrix(syn)
    m = np.asarray(to_folded(np.asarray(m_t, complex)), complex)
    return m, c_ports


def matrix_features(m: np.ndarray, entries) -> np.ndarray:
    """按变量绑定的条目顺序取出 x_c。"""
    mm = np.asarray(m)
    return np.array([float(np.real(mm[i, k])) for i, k in entries], dtype=float)


def y_to_two_port(y_n: np.ndarray):
    """归一化 (N+2) 端口导纳矩阵 -> 两端口 (S11, S21)。

    A = Z_n = Y_n⁻¹，而 S11 = −1 + 2[A⁻¹]_SS、2[A⁻¹]_LS = 2·Y_n 的端口子块。
    """
    y = np.asarray(y_n, dtype=complex)
    if y.ndim == 2:
        y = y[None, :, :]
    return -1.0 + 2.0 * y[:, 0, 0], 2.0 * y[:, -1, 0]


# ---------------------------------------------------------------------------
# 响应域误差
# ---------------------------------------------------------------------------
def response_error(omega, s11, s21, target: Synthesis, delta: float = 0.0,
                   span: float = 2.0, band: float = 1.2) -> tuple:
    """实测响应 vs 目标响应，返回 (带内 dB rms, 全域线性幅度 rms)。

    两个指标分工不同，不能混用：

    * **带内 dB rms** —— 判「达标」。|Ω| ≤ band，只看通带匹配。
    * **全域线性幅度 rms** —— 判「这一步好不好」。**不能用全域 dB**：
      传输零点附近 |S21| 在 −60 dB 量级，零点位置偏 0.03 Ω 就能造出
      15 dB 的「误差」，全域 dB rms 会被这一项完全支配，判决变成噪声。
      线性幅度天然压住带外。
    """
    om = np.asarray(omega, float).ravel()
    f = omega_to_f(om, target.f0_hz, target.bw_hz / target.f0_hz)
    all_mask = np.abs(om) <= float(span)
    if int(np.count_nonzero(all_mask)) < 8:
        all_mask = np.ones(om.size, bool)
    in_mask = np.abs(om) <= float(band)
    if int(np.count_nonzero(in_mask)) < 8:
        in_mask = all_mask

    t11, t21 = target.s_params(f, delta=delta)
    m11 = np.abs(np.asarray(s11, complex))
    m21 = np.abs(np.asarray(s21, complex))
    a11, a21 = np.abs(t11), np.abs(t21)

    lin = float(np.sqrt(np.mean(
        ((m11[all_mask] - a11[all_mask]) ** 2
         + (m21[all_mask] - a21[all_mask]) ** 2) / 2.0)))

    def db(x):
        return np.maximum(20.0 * np.log10(np.maximum(x, 1e-12)), _DB_FLOOR)

    e11 = db(m11[in_mask]) - db(a11[in_mask])
    e21 = db(m21[in_mask]) - db(a21[in_mask])
    return float(np.sqrt(np.mean((e11 ** 2 + e21 ** 2) / 2.0))), lin


def _affected_rows(entry, n2: int) -> set:
    """一个变量**主要**影响哪些矩阵条目 —— 用来给探测分组。

    * 腔 k（entry=(k,k)）：自己的谐振 + 两侧耦合窗口；腔 1/N 还带抽头。
    * 耦合窗口（entry=(i,k)）：只有自己那一条。
    * 抽头（i==0 或 k==n2-1）：自己 + 相邻腔的谐振（馈线把外部端接折算进来）。

    这是**一阶**结构。二阶效应（窗口对腔谐振的加载、交叉耦合对两端腔的
    影响）不在里面 —— 所以分组探测仍配 ``escalate_fd`` 兜底。
    """
    i, k = tuple(entry)
    rows = {(i, k)}
    if i == k:
        if i - 1 >= 0:
            rows.add((i - 1, i))
        if i + 1 <= n2 - 1:
            rows.add((i, i + 1))
    if i == 0 or k == n2 - 1:
        j = (k - 1) if i == 0 else (i - 1)
        if 1 <= j <= n2 - 2:
            rows.add((j, j))
    return rows


def probe_groups(variables, n2: int) -> list:
    """把变量按「影响条目互不相交」贪心着色，返回每组变量下标。

    同组变量可以**同时**推 h 而互不污染 —— 这正是 ``probe_diag`` 翻车的地方：
    它把 18 个变量塞进同一次探测，抽头/馈线的串扰经外部端接 Schur 补灌进
    腔 1、腔 N 和两端耦合，实测腔 8、r1r2、in1、r1r4 的灵敏度**符号是反的**。

    8 腔 18 变量只需 4~5 组（腔奇/偶各一组、窗口一组、抽头与相邻腔错开），
    比逐变量差分省 13~14 次仿真。
    """
    vs = list(variables)
    sets = [_affected_rows(v.entry, n2) for v in vs]
    groups: list = []
    for j in range(len(vs)):
        for g in groups:
            if all(not (sets[j] & sets[m]) for m in g):
                g.append(j)
                break
        else:
            groups.append([j])
    return groups


def step_improved(trial: dict, cur: dict, by_rms: bool = True) -> bool:
    """这一步比当前好吗 —— **默认按 rms 判**，不按 max。

    max 残差在多变量下极脆：18 个条目里只要一个被提取误差顶上去，整步就被
    否决，哪怕另外 17 个都变好了。真机 8 腔 18 变量实测：每一步都让 11~15 个
    条目变好、rms 单调下降，但 max 反而涨 —— 6 轮里 5 轮被拒，xc_err 从
    0.821 只走到 0.817。rms 才是「整体有没有靠近目标」。
    """
    key = "xc_rms" if by_rms else "xc_err"
    return bool(trial[key] < cur[key] - 1e-12)


# ---------------------------------------------------------------------------
# 带界最小二乘
# ---------------------------------------------------------------------------
def _solve_step(b: np.ndarray, r: np.ndarray, lo: np.ndarray,
                hi: np.ndarray, damp: float = 0.0) -> np.ndarray:
    """min ||B·Δ − r||² + damp·||Δ||²  s.t.  lo ≤ Δ ≤ hi。"""
    m = b.shape[1]
    if damp > 0.0:
        b = np.vstack([b, math.sqrt(damp) * np.eye(m)])
        r = np.concatenate([r, np.zeros(m)])
    if not np.any(np.isfinite(lo)) and not np.any(np.isfinite(hi)):
        dx, *_ = np.linalg.lstsq(b, r, rcond=None)
        return dx
    try:
        from scipy.optimize import lsq_linear
    except Exception:                                   # scipy 缺失：缩放兜底
        dx, *_ = np.linalg.lstsq(b, r, rcond=None)
        peak = float(np.max(np.abs(dx))) if dx.size else 0.0
        lim = float(np.max(np.minimum(
            np.where(np.isfinite(hi), hi, np.inf),
            np.where(np.isfinite(lo), -lo, np.inf))))
        if peak > lim > 0:
            dx = dx * (lim / peak)
        return np.clip(dx, np.where(np.isfinite(lo), lo, -np.inf),
                       np.where(np.isfinite(hi), hi, np.inf))
    res = lsq_linear(b, r, bounds=(np.where(np.isfinite(lo), lo, -np.inf),
                                  np.where(np.isfinite(hi), hi, np.inf)))
    return np.asarray(res.x, float)


# ---------------------------------------------------------------------------
# 主循环
# ---------------------------------------------------------------------------
def run_asm(variables: Sequence[Variable], simulate: Optional[Callable],
            target: Synthesis, cfg: ASMConfig,
            on_event: Optional[Callable[[ASMState], None]] = None,
            measure: Optional[Callable] = None,
            x_star: Optional[np.ndarray] = None,
            m_star: Optional[np.ndarray] = None,
            should_stop: Optional[Callable[[], bool]] = None) -> dict:
    """耦合矩阵域空间映射闭环。

    参数
    ----
    variables : 可调几何变量（x_f），每个绑定一个矩阵条目。
    simulate  : x_f -> (y_n, omega)。y_n 是 (nf, N+2, N+2) 归一化导纳矩阵
        （HFSS 内部端口 Y 参数 × Z0），omega 是对应归一化频率。
        给了 ``measure`` 时可以传 None。
    target    : 综合目标（synthesize 的结果）。
    cfg       : ASMConfig。
    on_event  : 每轮回调，GUI 用来推进度。
    measure   : **可选**，x_f -> dict，替代「simulate + 合成口径反解」。
        真实 HFSS 链路用它（见 ``asm_hfss.HFSSMeasurer``）：外部端口端接、
        内部端口耦合系数 κ、腔端口开路取响应 —— 这些都不是
        ``coupling_from_ynorm`` 能表达的口径。返回 dict 至少要有
        ``xc``（按 variables 顺序的粗模型量）、``xc_err``、``resp_db``、
        ``resp_lin``；可选 ``report`` / ``m`` / ``qu_min`` / ``note``。
    x_star    : **可选**，目标粗模型量（长度 = len(variables)）。
        None = 用 ``matrix_features(折叠目标矩阵)``（合成口径）。
    m_star    : **可选**，目标矩阵（(N+2)×(N+2)）。None = 折叠规范形
        ``target_matrix(target)``。真实链路必须传「旋到用户拓扑」的矩阵 ——
        折叠形的交叉耦合落在反对角族上，与物理窗口不对应。
    should_stop : **可选**，() -> bool。每轮迭代前与每次探测前检查；
        为真则立即收尾（``reason="用户停止"``），已完成的轮次照常返回。
        真实链路里一轮仿真要几分钟，必须能随时叫停。

    返回 dict：收敛标记、x_f、矩阵残差、响应误差、历史、仿真次数、警告。
    """
    from .ymatrix import coupling_from_ynorm, coupling_report

    cfg.validate()
    vars_ = list(variables)
    nvar = len(vars_)
    if nvar == 0:
        raise ValueError("至少需要一个可调变量")
    if measure is None and simulate is None:
        raise ValueError("simulate 与 measure 至少要有一个")
    measure_fn = measure          # 局部 def measure 会覆盖参数名，先存一份
    entries = [tuple(v.entry) for v in vars_]

    m_star, _ = target_matrix(target)
    if m_star is not None:
        m_star = np.asarray(m_star, complex)
    n2 = m_star.shape[0]
    for v, (i, k) in zip(vars_, entries):
        if not (0 <= i < n2 and 0 <= k < n2):
            raise ValueError(f"变量 {v.name} 的条目 ({i},{k}) 超出矩阵范围 "
                             f"0..{n2 - 1}")
    if x_star is None:
        x_star = matrix_features(m_star, entries)
    else:
        x_star = np.asarray(x_star, float).ravel()
        if x_star.size != nvar:
            raise ValueError(f"x_star 长度 {x_star.size} 与变量数 {nvar} 不一致")
    lo = np.array([v.bounds()[0] for v in vars_], float)
    hi = np.array([v.bounds()[1] for v in vars_], float)
    x = np.array([float(v.x0) for v in vars_], float)
    if np.any(x < lo) or np.any(x > hi):
        raise ValueError("变量初值越界：x0 不在 [lo, hi] 内")
    fbw = float(cfg.bw_hz / cfg.f0_hz)

    hist: list = []
    warnings: list = []
    n_sim = 0
    last_x: Optional[np.ndarray] = None
    t_start = time.time()

    def emit(st: ASMState) -> None:
        hist.append({
            "it": st.it, "phase": st.phase, "accepted": st.accepted,
            "n_sim": st.n_sim, "resp_db": st.resp_db, "resp_lin": st.resp_lin,
            "xc_err": st.xc_err, "xc_rms": st.xc_rms, "trust": st.trust,
            "qu_min": st.qu_min,
            "x_f": [float(v) for v in st.x_f] if st.x_f is not None else None,
            "note": st.note,
        })
        # 响应域指标（measurer 提供时）：目标自适应时它才是可比的口径
        if isinstance(cur, dict) and "m_resp_db" in cur:
            hist[-1]["m_resp_db"] = float(cur["m_resp_db"])
            hist[-1]["m_resp_lin"] = float(cur["m_resp_lin"])
            if cur.get("m_s11_worst_db") is not None:
                hist[-1]["m_s11_worst_db"] = float(cur["m_s11_worst_db"])
        # 真实 snp 折算口径 —— 判决用的就是它，历史里必须留痕
        if isinstance(cur, dict) and cur.get("t_s11_worst_db") is not None:
            hist[-1]["t_s11_worst_db"] = float(cur["t_s11_worst_db"])
        if on_event is not None:
            on_event(st)

    def measure(x_try: np.ndarray, it: int) -> dict:
        """仿真 + Y 参数反解矩阵 -> x_c / 响应误差。"""
        nonlocal n_sim, last_x
        n_sim += 1
        last_x = np.array(x_try, float)      # HFSS 里此刻就是这组几何
        if measure_fn is not None:
            res = dict(measure_fn(np.asarray(x_try, float)))
            res.setdefault("x", np.array(x_try, float))
            res.setdefault("r", x_star - np.asarray(res["xc"], float))
            res.setdefault("xc_err",
                           float(np.max(np.abs(x_star - np.asarray(res["xc"])))))
            res.setdefault("xc_rms",
                           float(np.sqrt(np.mean(
                               (x_star - np.asarray(res["xc"], float)) ** 2))))
            res.setdefault("qu_min", None)
            res.setdefault("report", {"warnings": []})
            res.setdefault("m", None)
            return res
        y_n, omega = simulate(x_try)
        res = coupling_from_ynorm(y_n, omega)
        rep = coupling_report(res, fbw)
        xc = matrix_features(res["m"], entries)
        s11, s21 = y_to_two_port(y_n)
        d_meas = float(np.mean(res["delta"])) if res["delta"].size else 0.0
        resp_db, resp_lin = response_error(omega, s11, s21, target, delta=d_meas,
                                           span=cfg.resp_span, band=cfg.resp_band)
        r_vec = x_star - xc
        return {"x": np.array(x_try, float), "xc": xc, "r": r_vec,
                "xc_err": float(np.max(np.abs(r_vec))),
                "xc_rms": float(np.sqrt(np.mean(r_vec ** 2))),
                "resp_db": resp_db, "resp_lin": resp_lin,
                "qu_min": rep["qu_min"], "report": rep, "m": res["m"]}

    cur = measure(x, 0)
    warnings.extend(cur["report"]["warnings"])
    emit(ASMState(it=0, phase="init", n_sim=n_sim, resp_db=cur["resp_db"],
                  resp_lin=cur["resp_lin"], xc_err=cur["xc_err"],
                  xc_rms=cur["xc_rms"], trust=cfg.trust,
                  x_f=cur["x"], qu_min=cur["qu_min"]))

    def done() -> bool:
        # 真实 snp 折算口径优先 —— 唯一和用户看到的东西一致的口径
        if cfg.merit == "true":
            if cur.get("t_s11_worst_db") is not None:
                return bool(cur["t_s11_worst_db"] <= cfg.tol_t_s11_db)
            return bool(cur["resp_db"] <= cfg.tol_resp_db
                        and cur["resp_lin"] <= cfg.tol_resp_lin)
        if cfg.merit == "resp" and "m_resp_db" in cur:
            if "m_s11_worst_db" in cur and cur["m_s11_worst_db"] is not None:
                return bool(cur["m_s11_worst_db"] <= cfg.tol_m_s11_db)
            return bool(cur["m_resp_db"] <= cfg.tol_m_resp_db)
        if cur["xc_err"] <= cfg.tol_xc:
            if cfg.tol_xc_rms <= 0 or cur["xc_rms"] <= cfg.tol_xc_rms:
                return True
        if not cfg.use_response:
            return False
        return (cur["resp_db"] <= cfg.tol_resp_db
                and cur["resp_lin"] <= cfg.tol_resp_lin)

    def better(trial: dict) -> bool:
        """这一步比当前好吗。

        口径优先级：``merit="true"``（真实 snp 折算）> ``merit="resp"``
        （矩阵口径，**实测是失效代理**）> ``use_response`` > x_c rms。

        ``"true"`` 用**带内 dB rms**（``resp_db``）判接受/拒绝：带内 S11 最差
        值是单点 max 统计量，噪声下容易把好步判死；带内 dB rms 更稳。实测
        两者在本轮 4 个几何上排序完全一致（-2.31 / -2.17 / -2.07 / -0.14
        对 14.97 / 15.11 / 15.20 / 16.18），所以用稳健的那个。
        """
        if cfg.merit == "true" and "resp_db" in trial and "resp_db" in cur:
            return bool(trial["resp_db"] < cur["resp_db"] - 1e-12)
        if cfg.merit == "resp" and "m_resp_lin" in trial and "m_resp_lin" in cur:
            return bool(trial["m_resp_lin"] < cur["m_resp_lin"] - 1e-12)
        if cfg.use_response:
            return bool(trial["resp_lin"] < cur["resp_lin"] - 1e-12)
        return step_improved(trial, cur, by_rms=cfg.accept_by_rms)

    b = np.zeros((nvar, nvar))
    jac_pairs: list = []
    #: 本轮雅可比里信号淹没在提取噪声中的变量 —— 信赖域冻结为 0。
    #: 冻结比硬解更安全：噪声方向的雅可比列会把几何推向随机位置。
    frozen: set = set()
    #: 当前实际用的雅可比方式。被拒后可从 probe_diag/identity **升级**到 fd。
    mode_now = {"v": cfg.jac_mode}
    #: 便宜的雅可比被拒后已经用同样方式重建过一次了吗（渐进升级的第一级）
    cheap_retry = {"done": False}

    def stopped() -> bool:
        return should_stop is not None and bool(should_stop())

    def build_jacobian(it: int) -> None:
        mode = mode_now["v"]
        if mode == "identity":
            # 变量与矩阵条目一一对应，单位阵起步即「每个变量只动自己的条目」。
            # 0 次额外仿真，全靠 Broyden 修正 —— 实测这正是本问题的强初值。
            b[:, :] = np.eye(nvar)
            emit(ASMState(it=it, phase="jacobian", n_sim=n_sim,
                          resp_db=cur["resp_db"], resp_lin=cur["resp_lin"],
                          xc_err=cur["xc_err"], xc_rms=cur["xc_rms"],
                          trust=cfg.trust, x_f=cur["x"],
                          qu_min=cur["qu_min"], note="jacobian=identity"))
            return
        if mode == "probe_groups":
            if stopped():
                return
            b[:, :] = 0.0
            probed = np.zeros(nvar, bool)
            noisy_g: list = []
            groups = probe_groups(vars_, n2)
            sets = [_affected_rows(v.entry, n2) for v in vars_]
            row_of = {tuple(e): idx for idx, e in enumerate(entries)}
            for g in groups:
                if stopped():
                    break
                h = np.array([vars_[j].jac_step(cfg) for j in g], float)
                xp = x.copy()
                for t, j in enumerate(g):
                    step = h[t]
                    if step <= 0.0:
                        continue
                    if xp[j] + step > hi[j]:
                        step = -step                  # 贴着上界就反向探
                    if xp[j] + step < lo[j]:
                        step = 0.0
                    xp[j] += step
                    h[t] = step
                if not np.any(h != 0.0):
                    continue
                probe = measure(xp, it)
                dxc = probe["xc"] - cur["xc"]
                for t, j in enumerate(g):
                    if abs(h[t]) <= 1e-12:
                        continue
                    # 信噪比检查：只看这个变量自己那一条的信号强度。
                    # 真机实测统一 0.02 mm 时耦合窗口 |Δx_c| 只有 0.0005~0.006，
                    # 而提取噪声 0.035 —— 这一列是纯噪声，写进去等于给几何
                    # 一个随机方向。冻结它，比硬解安全。
                    if cfg.xc_noise > 0 and abs(float(dxc[j])) < \
                            cfg.probe_min_snr * cfg.xc_noise:
                        noisy_g.append(vars_[j].name)
                        continue
                    # **只写这个变量自己影响的行**。整列赋值会把同组其他变量的
                    # 贡献算到这一列上，造出符号随机的假耦合 —— 那正是
                    # probe_diag 翻车的机制。其余行留 0（一阶先验：互不影响），
                    # 真有二阶串扰时由 Broyden / escalate_fd 补。
                    for r in sets[j]:
                        idx = row_of.get(r)
                        if idx is not None:
                            b[idx, j] = dxc[idx] / h[t]
                    probed[j] = True
                jac_pairs.append((probe["x"] - cur["x"], dxc))
            unprobed_g = [vars_[j].name for j in range(nvar)
                          if not probed[j] and vars_[j].name not in noisy_g]
            for j in range(nvar):
                if not probed[j] and vars_[j].name not in noisy_g:
                    b[j, j] = 1.0
            frozen.update(noisy_g)
            emit(ASMState(it=it, phase="jacobian", n_sim=n_sim,
                          resp_db=cur["resp_db"], resp_lin=cur["resp_lin"],
                          xc_err=cur["xc_err"], xc_rms=cur["xc_rms"],
                          trust=cfg.trust, x_f=cur["x"], qu_min=cur["qu_min"],
                          note=f"jacobian(probe_groups): {len(groups)} 组探测"
                               f"（{int(np.count_nonzero(probed))}/{nvar} 个变量可信）"
                               + (f"；{len(noisy_g)} 个信噪比不足已冻结: "
                                  + ",".join(noisy_g) if noisy_g else "")
                               + (f"；{len(unprobed_g)} 个探不了（贴界/步长为 0）: "
                                  + ",".join(unprobed_g) if unprobed_g else "")))
            return
        if mode == "probe_diag":
            if stopped():
                return
            # **一次**探测仿真得对角雅可比：所有变量各推 h_j，测 Δx_c。
            # 变量与矩阵条目一一对应（r_k↔Ω_k、r_kr_k+1↔M'_k,k+1），所以一阶
            # 近似下各变量互不串扰，g_j = Δx_c[j]/h_j 就是灵敏度。
            #
            # ⚠ **实测这个假设对端口侧条目不成立**（8 腔 18 变量真机，2026-12-06）：
            # 18 个变量同时推 0.02 mm 时，抽头/馈线通过外部端接 Schur 补把串扰
            # 灌进腔 1、腔 N 和两端耦合，结果腔 8、r1r2、in1、r1r4 的灵敏度
            # **符号是反的**，腔 1 / 腔 8 幅度差 3 倍（真值 −5.42 / −2.74，
            # 探测给 −1.85 / +0.78）。用它解出的步长方向是错的。
            # 耦合窗口条目更糟：对角模型只解释 4%~24% 的方差（残差与信号同量级）。
            # 所以真实链路请用 ``jac_mode="fd"``，或开 ``escalate_fd`` 让它在
            # 第一步被拒后自动升级 —— 见 ASMConfig.escalate_fd。
            h = np.array([v.jac_step(cfg) for v in vars_], float)
            xp = x.copy()
            for j in range(nvar):
                step = h[j] if h[j] > 0 else 0.0
                if step <= 0.0:
                    continue
                if xp[j] + step > hi[j]:
                    step = -step                       # 贴着上界就反向探
                if xp[j] + step < lo[j]:
                    step = 0.0
                xp[j] += step
                h[j] = step
            if not np.any(h != 0.0):
                b[:, :] = np.eye(nvar)
                emit(ASMState(it=it, phase="jacobian", n_sim=n_sim,
                              resp_db=cur["resp_db"], resp_lin=cur["resp_lin"],
                              xc_err=cur["xc_err"], xc_rms=cur["xc_rms"],
                              trust=cfg.trust, x_f=cur["x"],
                              qu_min=cur["qu_min"],
                              note="jacobian: 无可探测变量，退回 identity"))
                return
            probe = measure(xp, it)
            g = np.zeros(nvar)
            for j in range(nvar):
                if abs(h[j]) > 1e-12:
                    g[j] = (probe["xc"][j] - cur["xc"][j]) / h[j]
            g[~np.isfinite(g)] = 0.0
            g[np.abs(g) < 1e-9] = 0.0
            if not np.any(g != 0.0):
                b[:, :] = np.eye(nvar)
            else:
                b[:, :] = np.diag(g)
            jac_pairs.append((probe["x"] - cur["x"], probe["xc"] - cur["xc"]))
            emit(ASMState(it=it, phase="jacobian", n_sim=n_sim,
                          resp_db=cur["resp_db"], resp_lin=cur["resp_lin"],
                          xc_err=cur["xc_err"], xc_rms=cur["xc_rms"],
                          trust=cfg.trust, x_f=cur["x"],
                          qu_min=cur["qu_min"],
                          note="jacobian(probe_diag): 1 次探测得对角灵敏度 "
                               + np.array2string(g, precision=2)))
            return
        # ---- fd：逐变量有限差分，唯一能拿到**真实**雅可比（含串扰）的方式 ----
        # 必须先清零：升级到这里时 b 里可能还留着 probe_diag 的对角元 +
        # 若干轮 Broyden 修正，直接叠加会得到半真半假的 B。
        b[:, :] = 0.0
        probed = np.zeros(nvar, bool)
        base_x, base_xc = cur["x"], cur["xc"]
        noisy: list = []
        for j in range(nvar):
            if stopped():
                break
            h = vars_[j].jac_step(cfg)
            if h <= 0:
                continue
            step = h
            if x[j] + step > hi[j]:
                step = -h                       # 贴着上界就反向探
            if x[j] + step < lo[j]:
                continue
            xp = base_x.copy()
            xp[j] += step
            probe = measure(xp, it)
            dxc = probe["xc"] - base_xc
            # ---- 信噪比检查：这一步探测测到的是真信号还是提取噪声？ ----
            # 真机实测（8 腔 18 变量）：统一 0.02 mm 时腔的 |Δx_c|≈0.1（SNR 3），
            # 而耦合窗口只有 0.0005~0.006（SNR 0.01~0.17）—— 窗口列全是噪声。
            # 先按 probe_dxc 放大步长重探，仍不够才判不可信。
            for _ in range(int(cfg.probe_retries)):
                if cfg.xc_noise <= 0:
                    break
                sig = float(np.abs(dxc).max())
                if sig >= cfg.probe_min_snr * cfg.xc_noise:
                    break
                if cfg.probe_dxc is None or cfg.probe_dxc <= 0 or sig <= 0:
                    break
                grow = min(float(cfg.probe_grow),
                           float(cfg.probe_dxc) / sig)
                if grow <= 1.05:
                    break
                nstep = step * grow
                if x[j] + nstep > hi[j]:
                    nstep = -nstep
                if x[j] + nstep < lo[j]:
                    break                        # 两边都没余量了，放不了
                step = nstep
                xp = base_x.copy()
                xp[j] += step
                probe = measure(xp, it)
                dxc = probe["xc"] - base_xc
            if cfg.xc_noise > 0 and float(np.abs(dxc).max()) < \
                    cfg.probe_min_snr * cfg.xc_noise:
                noisy.append(vars_[j].name)
                continue                        # 不可信列留零 + 冻结该变量
            b[:, j] = dxc / step
            probed[j] = True
            jac_pairs.append((xp - base_x, dxc))
        # 没探到的列不能留全零 —— 零列在最小二乘里对残差无贡献，解会把它
        # 推到边界上。分两种：贴界/步长为 0 的给中性值（只动自己、灵敏度 1）；
        # 信噪比不足的**保持全零并冻结信赖域**（见主循环 frozen 集合）。
        unprobed = [vars_[j].name for j in range(nvar)
                    if not probed[j] and vars_[j].name not in noisy]
        for j in range(nvar):
            if not probed[j] and vars_[j].name not in noisy:
                b[j, j] = 1.0
        frozen.update(noisy)
        note = (f"jacobian(fd): {int(np.count_nonzero(probed))}/{nvar} 次探测可信")
        if noisy:
            note += f"；{len(noisy)} 个信噪比不足已冻结: " + ",".join(noisy)
        if unprobed:
            note += f"；{len(unprobed)} 个探不了（贴界/步长为 0）: " + ",".join(unprobed)
        emit(ASMState(it=it, phase="jacobian", n_sim=n_sim, resp_db=cur["resp_db"],
                      resp_lin=cur["resp_lin"], xc_err=cur["xc_err"],
                      xc_rms=cur["xc_rms"], trust=cfg.trust, x_f=cur["x"],
                      qu_min=cur["qu_min"], note=note))

    def broyden_update(dx: np.ndarray, dxc: np.ndarray) -> None:
        if not cfg.broyden:
            return
        den = float(dx @ dx)
        if den <= 1e-18:
            return
        b[:, :] = b + np.outer(dxc - b @ dx, dx) / den

    if not done():
        build_jacobian(0)
        for dx, dxc in jac_pairs:
            broyden_update(dx, dxc)

    trust = cfg.trust
    stall = 0
    converged = done()
    reason = "已达标" if converged else "达到最大迭代次数"
    for it in range(1, int(cfg.max_iter) + 1):
        if converged:
            break
        if stopped():
            reason = "用户停止"
            break
        tr = np.array([v.trust_radius(cfg) for v in vars_], float) * (
            trust / cfg.trust if cfg.trust > 0 else 1.0)
        if cfg.dxc_step is not None and cfg.dxc_step > 0:
            # 按灵敏度把几何信赖域换成 x_c 信赖域：腔半径 ≈5 Ω/mm、耦合窗口
            # ≈0.15~0.6 Ω/mm，统一几何步长下窗口一步只动 0.01 Ω，淹没在提取
            # 误差里。这里**只缩不放**，永远不超过用户给的 cap。
            dg = np.abs(np.diag(b))
            lim = np.where(dg > 1e-12,
                           float(cfg.dxc_step) / np.maximum(dg, 1e-12),
                           np.inf)
            tr = np.minimum(tr, lim)
        if frozen:
            for j, v in enumerate(vars_):
                if v.name in frozen:
                    tr[j] = 0.0
        lo_d = np.maximum(lo - x, -tr)
        hi_d = np.minimum(hi - x, tr)
        dx = _solve_step(b, cur["r"], lo_d, hi_d, damp=cfg.damp)
        if float(np.max(np.abs(dx))) < 1e-9:
            reason = "步长已为零（变量贴界或雅可比退化）"
            warnings.append(reason)
            break
        x_new = np.clip(x + dx, lo, hi)
        trial = measure(x_new, it)
        # 三种口径统一走 better()：merit="resp"（响应域目标拟合，必须用它，
        # 目标每轮自适应 → x_c 残差跨轮不可比）> use_response > x_c rms。
        improved = better(trial)
        broyden_update(trial["x"] - cur["x"], trial["xc"] - cur["xc"])
        emit(ASMState(it=it, phase="step", accepted=improved, n_sim=n_sim,
                      resp_db=trial["resp_db"], resp_lin=trial["resp_lin"],
                      xc_err=trial["xc_err"], xc_rms=trial["xc_rms"],
                      trust=trust, x_f=trial["x"],
                      qu_min=trial["qu_min"],
                      note=("接受" if improved else "拒绝")
                           + f" · rms {trial['xc_rms']:.4f}"
                             f"（原 {cur['xc_rms']:.4f}）"))
        if improved:
            cur, x = trial, trial["x"]
            stall = 0
            trust = min(trust * 1.5, cfg.trust_max)
        else:
            stall += 1
            trust = max(trust * 0.5, cfg.trust_min)
            # 便宜的雅可比（probe_diag / identity / probe_groups）方向错时，靠
            # 减半信赖域救不回来 —— 实测 6 轮里 5 轮被拒，xc_err 0.821 → 0.817。
            # 但**别一被拒就跳到 fd**：真机第 8 步那次被拒只是 Broyden 累积误差，
            # 用同样便宜的方式重建一次（3 次仿真）就够了，跳 fd 要 18 次。
            # 所以渐进升级：先用原方式重建一次，仍然被拒才升级到 fd。
            #
            # ``jac_rebuild="never"`` 时整段跳过：B⁽⁰⁾ 只在第 0 轮建一次，
            # 之后纯 Broyden，被拒只缩信赖域（论文做法，每轮 1 次仿真）。
            rebuilt = False
            if cfg.jac_rebuild == "never":
                pass
            elif cfg.escalate_fd and mode_now["v"] != "fd":
                if cheap_retry["done"]:
                    mode_now["v"] = "fd"
                    warnings.append(
                        f"第 {it} 轮重建后仍被拒：{cfg.jac_mode} 的雅可比方向"
                        f"不可靠，已升级到逐变量有限差分（fd）")
                else:
                    cheap_retry["done"] = True
                    warnings.append(
                        f"第 {it} 轮步被拒：用 {mode_now['v']} 重建雅可比"
                        f"（再被拒才升级 fd）")
                stall = 0
                jac_pairs.clear()
                build_jacobian(it)
                for ddx, ddxc in jac_pairs:
                    broyden_update(ddx, ddxc)
                jac_pairs.clear()
                rebuilt = True
            elif stall >= cfg.rebuild_after:
                build_jacobian(it)
                for ddx, ddxc in jac_pairs:
                    broyden_update(ddx, ddxc)
                jac_pairs.clear()
                stall = 0
                warnings.append(f"第 {it} 轮连续不改善，已重建雅可比")
                rebuilt = True
            if rebuilt:
                # 重建花了 nvar 次仿真换新方向，信赖域却还停在被拒时缩小的值
                # —— 那这一步根本走不出去，重建白做（实测白做了 3 次、57 次仿真）。
                # 恢复到 rebuild 档位（仍不超过用户给的 cap）。
                trust = max(trust, min(float(cfg.trust_rebuild), cfg.trust_max))
        converged = done()
        if converged:
            reason = "已达标"

    # 响应域目标拟合时目标每轮自适应，最后一轮的目标才是要报告的那个
    x_star_out = (np.asarray(cur["x_star"], float).ravel()
                  if isinstance(cur, dict) and cur.get("x_star") is not None
                  else np.asarray(x_star, float).ravel())
    return {
        "ok": True,
        "converged": bool(converged),
        "reason": reason,
        "stopped": bool(stopped()),
        "x_f": [float(v) for v in cur["x"]],
        "x_last": ([float(v) for v in last_x] if last_x is not None
                   else [float(v) for v in cur["x"]]),
        "variables": [{"name": v.name, "entry": list(v.entry), "x0": float(v.x0),
                       "value": float(cur["x"][i]), "lo": v.lo, "hi": v.hi,
                       "unit": v.unit, "target": float(x_star_out[i]),
                       "measured": float(cur["xc"][i])}
                      for i, v in enumerate(vars_)],
        "xc_err": float(cur["xc_err"]),
        "xc_rms": float(cur["xc_rms"]),
        "jac_mode_used": mode_now["v"],
        "jac_rebuild": cfg.jac_rebuild,
        "merit_used": cfg.merit,
        "resp_db": float(cur["resp_db"]),
        "resp_lin": float(cur["resp_lin"]),
        "m_resp_db": (float(cur["m_resp_db"]) if "m_resp_db" in cur else None),
        "m_resp_lin": (float(cur["m_resp_lin"]) if "m_resp_lin" in cur else None),
        "m_s11_worst_db": (float(cur["m_s11_worst_db"])
                           if cur.get("m_s11_worst_db") is not None else None),
        # 真实 snp 折算口径 —— 达标判定用的就是它
        "t_s11_worst_db": (float(cur["t_s11_worst_db"])
                           if cur.get("t_s11_worst_db") is not None else None),
        "tol_t_s11_db": float(cfg.tol_t_s11_db),
        "m_s11_worst_db": (float(cur["m_s11_worst_db"])
                           if cur.get("m_s11_worst_db") is not None else None),
        "qu_min": cur["qu_min"],
        "n_sim": int(n_sim),
        "elapsed_s": float(time.time() - t_start),
        "history": hist,
        "warnings": warnings,
        "report": cur["report"],
        "m_measured": cur["m"],
        "m_target": np.real(m_star),
    }


# ---------------------------------------------------------------------------
# 合成仿真器（离线验证用）
# ---------------------------------------------------------------------------
class SyntheticYFilter:
    """解析的「几何 -> 耦合矩阵 -> (N+2) 端口导纳」仿真器，离线验证 ASM 用。

    真实矩阵  M(x) = M* + Σ_j g_j·(x_j − x*_j)·E_j + 二阶非线性项
    其中 E_j 在变量的条目 (i_j, k_j) 及其对称位置为 1，g_j 是灵敏度
    （归一化矩阵单位 / 几何单位）。

    各腔损耗可逐腔不同（不均匀 Q），这是 Y 参数路线相对 S 参数路线的
    核心优势 —— 验证里要覆盖到。
    """

    def __init__(self, target: Synthesis, entries, gains,
                 x_star=None, delta=None, second_order: float = 0.0,
                 span: float = 1.5, points: int = 61,
                 cross_talk: float = 0.0, seed: int = 0):
        self.target = target
        self.f0_hz = float(target.f0_hz)
        self.fbw = float(target.bw_hz / target.f0_hz)
        self.m_star, self.c_ports = target_matrix(target)
        self.n2 = self.m_star.shape[0]
        self.n = self.n2 - 2
        self.entries = [tuple(e) for e in entries]
        self.gains = np.asarray(gains, float)
        self.x_star = (np.zeros(len(self.entries)) if x_star is None
                       else np.asarray(x_star, float))
        if len(self.entries) != self.gains.size or \
                self.x_star.size != len(self.entries):
            raise ValueError("entries / gains / x_star 长度必须一致")
        if delta is None:
            delta = np.zeros(self.n)
        self.delta = np.broadcast_to(np.asarray(delta, float), (self.n,)).copy()
        self.second_order = float(second_order)
        self.cross_talk = float(cross_talk)
        self.rng = np.random.default_rng(seed)
        # 串扰矩阵在构造时**固定**生成一次 —— 真实结构里改一个尺寸会确定地
        # 扰动别的耦合，是确定性效应。写成每次调用都重新随机会让仿真带噪声，
        # 雅可比变成纯随机，ASM 必然不收敛（踩过一次）。
        # 串扰项正比于位移 d_j，x = x* 时为 0，保证目标矩阵可达。
        if self.cross_talk:
            t = self.rng.standard_normal((len(self.entries), self.n2, self.n2))
            self.talk = self.cross_talk * 0.5 * (t + np.swapaxes(t, 1, 2))
        else:
            self.talk = None
        self.omega = np.linspace(-span, span, int(points))
        self.n_calls = 0

    def matrix(self, x_f) -> np.ndarray:
        x = np.asarray(x_f, float)
        d = x - self.x_star
        m = np.array(self.m_star, dtype=complex)
        for j, (i, k) in enumerate(self.entries):
            g = self.gains[j] * d[j]
            if self.second_order:
                g = g + self.second_order * self.gains[j] * d[j] * d[j]
            m[i, k] += g
            m[k, i] += g
            if self.talk is not None:
                m += self.gains[j] * d[j] * self.talk[j]
        return m

    def __call__(self, x_f):
        self.n_calls += 1
        m = self.matrix(x_f)
        n2 = self.n2
        g_mat = np.zeros((n2, n2))
        g_mat[0, 0] = g_mat[-1, -1] = 1.0
        c_mat = np.eye(n2)
        c_mat[0, 0] = self.c_ports[0]
        c_mat[-1, -1] = self.c_ports[1]
        d_mat = np.zeros((n2, n2))
        d_mat[1:-1, 1:-1] = np.diag(self.delta)
        y = np.zeros((self.omega.size, n2, n2), dtype=complex)
        for i, om in enumerate(self.omega):
            a = g_mat + 1j * om * c_mat + 1j * m + d_mat
            y[i] = np.linalg.inv(a)
        return y, self.omega
