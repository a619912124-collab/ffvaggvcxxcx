"""HFSS 真实链路的空间映射（ASM）闭环。

与 ``asm.py``（合成链路）的差别只在**怎么测一次**：这里每一轮都要真的改
HFSS 几何、求解、导出 .sNp、再从 snp 里反解出粗模型量 x_c。

x_c 的口径：与内部端口耦合系数 κ 无关的物理量
----------------------------------------------
内部 lump port 跨在腔模上时带耦合系数 κ_k（实测 C_kk = κ_k² ≈ 0.16~0.26，
而不是 1），所以**裸矩阵条目 M_ik 不能直接和综合目标比**。与 κ 无关的量是：

    腔 k 的谐振      Ω_k  = −M_kk / C_kk          目标 Ω*_k = −M*_kk
    腔间耦合 (i,k)   M'_ik = M_ik / √(C_ii·C_kk)   目标 M*_ik
    端口抽头 (0,1)   |M_S1| = √(Re(Y_11) / C_11)   目标 |M*_01|

（外部端口已按参考阻抗端接做 Schur 补消掉，见 ``hfss.reduce_external``；
短路口径会把馈线变换成频率相关的电抗并到腔 1/N 上，实测残差 4~159。）

响应域判决用**腔端口开路**后的两端口 S 参数：HFSS 的内部 lump port 是 50 Ω
端接的，直接读端口 1/2 的 S21 等于把谐振器阻尼掉（实测端到端 −99 dB），
必须按 Γ=+1 折算（``circuit.terminate``）。

三层变量
--------
    x_f  几何量（mm，绑定表里用户选的 HFSS 变量）
    x_c  上面的物理量（Ω 域归一化）
    B    ∂x_c/∂x_f（identity 起步 + Broyden 秩-1；可选有限差分）

为什么默认 B = I：变量与矩阵条目一一对应（r_k ↔ Ω_k、r_kr_k+1 ↔ M'_k,k+1），
单位阵就是「每个变量只动自己那一条」的强初值，实测 4~8 轮收敛，而有限差分
要多花 nvar 次仿真（19 个变量 × 几分钟）。
"""
from __future__ import annotations

import math
import os
import threading
import time
import uuid
from typing import Callable, Optional, Sequence

import numpy as np

from .asm import MAX_PROBE_MM, ASMConfig, ASMState, Variable, run_asm, target_matrix
from .asm_target import fit_target as fit_response_target
from .asm_target import inband_s11_worst_db, matrix_response_error, measured_matrix
from .surrogate import DEFAULT_SPAN as SUR_DEFAULT_SPAN
from .surrogate import build_surrogate
from .poly import Synthesis, f_to_omega

__all__ = [
    "SimFailed", "extract_xc", "xc_target", "xc_from_meas",
    "build_variables", "HFSSMeasurer", "ASMDefaults", "Run", "RUNS",
    "start_run", "payload",
]


class SimFailed(RuntimeError):
    """一次仿真/导出失败（子进程没成功）。"""


# ---------------------------------------------------------------------------
# x_c 口径
# ---------------------------------------------------------------------------
def _kind_of(entry, n2: int) -> str:
    i, k = entry
    if i == k:
        return "res"
    if i == 0 or k == n2 - 1:
        return "tap"
    return "coup"


def xc_target(m_star, entries) -> np.ndarray:
    """折叠目标矩阵 -> 目标 x_c（与 ``xc_from_meas`` 同口径）。"""
    m = np.real(np.asarray(m_star))
    n2 = m.shape[0]
    out = []
    for e in entries:
        i, k = tuple(e)
        kind = _kind_of((i, k), n2)
        if kind == "res":
            out.append(-float(m[i, i]))          # Ω*_k = −M*_kk
        elif kind == "tap":
            out.append(abs(float(m[i, k])))      # 抽头只有模长
        else:
            out.append(float(m[i, k]))
    return np.array(out, float)


def extract_xc(path: str, f0_hz: float, bw_hz: float,
               span: float = 1.2, mode: str = "term",
               resid_tol: float = 0.2, n_ports: int | None = None) -> dict:
    """读 .sNp → 腔块裸导纳回归 → 与 κ 无关的物理量。

    Returns
    -------
    dict：m / c / msf / loading / resid（腔块 n×n）、omega（回归用 Ω）、
    f_hz、omega_res（各腔 Ω_k）、resid_tol、warnings
    """
    from .hfss import reduce_external, snp_to_ynorm
    from .matrix import canonicalize_signs
    from .ymatrix import coupling_from_ybare, scale_free_matrix

    f, y_full, _ref = snp_to_ynorm(path, n_ports=n_ports)
    fbw = float(bw_hz) / float(f0_hz)
    om = f_to_omega(f, f0_hz, fbw)
    mask = np.abs(om) <= float(span)
    n_in_window = int(np.count_nonzero(mask))
    # **不许静默放宽**：回归窗口里没有频点说明目标频带落在 HFSS 扫频范围之外，
    # 此时拿全频带去回归会得到一堆与目标无关的垃圾 x_c，而残差看着还挺像样。
    # 实测：模型扫频 2.3–3.1 GHz、综合 3.6 GHz 时就是这种情况。
    window_ok = n_in_window >= 8
    if not window_ok:
        mask = np.ones_like(om, dtype=bool)
    y_cav = reduce_external(y_full, mode=mode)
    res = coupling_from_ybare(y_cav[mask], om[mask])

    m = np.asarray(res["m"], float)
    c = np.asarray(res["c"], float)
    re_c = np.asarray(res["re_const"], float)
    resid = np.asarray(res["resid"], float)
    # 符号规范：让主线耦合全正（目标矩阵已做同样处理，否则 x_c 残差差一个负号）
    msf = canonicalize_signs(scale_free_matrix(m, c))
    n = m.shape[0]
    c_diag = np.diag(c)
    omega_res = np.array(
        [(-m[j, j] / c[j, j]) if c[j, j] > 1e-9 else float("nan")
         for j in range(n)], float)

    warnings: list[str] = []
    f_lo, f_hi = float(np.min(f)), float(np.max(f))
    if not window_ok:
        warnings.append(
            f"目标频带超出 snp 扫频范围：|Ω|≤{span:g} 内只有 {n_in_window} 个频点"
            f"（扫频 {f_lo / 1e9:.3f}–{f_hi / 1e9:.3f} GHz，"
            f"目标 f0={f0_hz / 1e9:.4f} GHz / BW={bw_hz / 1e6:.1f} MHz）。"
            f"已临时改用全频带回归，但结果**不可用于闭环** —— "
            f"请把 HFSS 扫频范围扩到覆盖目标频带，或把综合指标改回模型频带。")
    if np.any(c_diag <= 0):
        warnings.append("腔对角电容 C_kk 出现非正值：端口参考面/馈线效应，"
                        "对应腔的条目不可信。")
    if mode != "term":
        warnings.append(f"外部端口口径为 {mode}：实测只有 term 能让 8 个腔"
                        "全部干净。")
    r_max = float(np.max(resid))
    if r_max > resid_tol:
        warnings.append(f"Im(Y) 线性回归残差最大 {r_max:.4f} > {resid_tol}："
                        "残差大的条目只作方向参考。")
    return {
        "path": path, "n": int(n), "fbw": fbw, "mode": mode,
        "f_hz": f, "omega": om, "mask": mask,
        "window_ok": bool(window_ok), "n_in_window": n_in_window,
        "f_range_hz": [f_lo, f_hi],
        "m": m, "c": c, "msf": msf, "loading": np.diag(re_c).copy(),
        "resid": resid, "resid_max": r_max, "resid_tol": float(resid_tol),
        "omega_res": omega_res, "c_diag": c_diag,
        "warnings": warnings,
    }


def xc_from_meas(ex: dict, entries) -> tuple:
    """``extract_xc`` 的结果 -> (x_c 向量, 每条目是否可信, 每条目说明)。"""
    n = int(ex["n"])
    msf, c, loading, resid = ex["msf"], ex["c"], ex["loading"], ex["resid"]
    omega_res = ex["omega_res"]
    tol = float(ex["resid_tol"])
    n2 = n + 2
    xc, ok, note = [], [], []
    for e in entries:
        i, k = tuple(e)
        kind = _kind_of((i, k), n2)
        if kind == "res":
            j = i - 1
            v = float(omega_res[j])
            good = bool(v == v and c[j, j] > 1e-9 and resid[j, j] <= tol)
            xc.append(v if v == v else 0.0)
            ok.append(good)
            note.append(f"Ω_k=−M_kk/C_kk，C_kk={c[j, j]:.3f}")
        elif kind == "tap":
            j = (k - 1) if i == 0 else (i - 1)
            j = min(max(j, 0), n - 1)
            g = float(loading[j]) / float(c[j, j]) if c[j, j] > 1e-9 else 0.0
            v = math.sqrt(g) if g > 0 else 0.0
            xc.append(v)
            ok.append(bool(g > 0 and resid[j, j] <= tol))
            note.append(f"|M|=√(Re(Y)/C)，只有模长")
        else:
            a, b = i - 1, k - 1
            v = float(msf[a, b])
            xc.append(v if v == v else 0.0)
            ok.append(bool(v == v and resid[a, b] <= tol))
            note.append("M'=M/√(C_ii·C_kk)")
    return np.array(xc, float), ok, note


# ---------------------------------------------------------------------------
# 变量表
# ---------------------------------------------------------------------------
def _f(v, default=None):
    if v in (None, ""):
        return default
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


#: 探测步长（mm）按条目类型分档。真机实测（8 腔 18 变量，2026-12-06）：
#: 腔半径灵敏度 ≈5 Ω/mm、抽头 ≈0.6 Ω/mm、耦合窗口 ≈0.03~0.6 Ω/mm。
#: 统一 0.02 mm 时窗口的 |Δx_c| 只有 0.0005~0.006，而提取噪声 resid_max≈0.035
#: → 信噪比 0.01~0.17，**整个雅可比列是纯噪声**。分档后窗口一步能测到
#: 0.03~0.2 Ω（SNR 1~6），够不上的由 fd 的重探/冻结兜底。
_PROBE_STEP_RES = 0.02      # 腔：5 Ω/mm × 0.02 = 0.1 Ω
_PROBE_STEP_TAP = 0.10      # 抽头：0.6 Ω/mm × 0.1 = 0.06 Ω
_PROBE_STEP_COUP = 0.30     # 耦合窗口：0.03~0.6 Ω/mm × 0.3 = 0.01~0.18 Ω


def _default_probe_step(i: int, k: int, n2: int) -> float:
    """按矩阵条目类型给默认探测步长（mm）。"""
    if i == k:
        return _PROBE_STEP_RES
    if i == 0 or k == n2 - 1:
        return _PROBE_STEP_TAP
    return _PROBE_STEP_COUP


def build_variables(rows: Sequence[dict], n2: int = 0) -> list:
    """前端绑定表（每行一个自由度）-> ``asm.Variable`` 列表。

    每行至少要有 ``var``（HFSS 变量名）、``i``/``j``（矩阵条目）、``x0``。
    可选 ``lo`` / ``hi`` / ``step`` / ``cap`` / ``label`` / ``probe_step``。
    行里写 ``"optimize": false`` = **该行不参与迭代**（不进变量表，但条目
    仍在拓扑里、会被目标拟合冻结在当轮实测值）。
    同一变量被两个自由度引用时会被拒绝 —— 一个几何不能同时被两个目标拉扯。
    """
    out, seen = [], {}
    for r in rows or []:
        name = str(r.get("var") or "").strip()
        if not name:
            continue
        i, k = int(r["i"]), int(r["j"])
        if name in seen:
            raise ValueError(f"变量 {name} 被绑到了两个自由度（{seen[name]} 与 "
                             f"({i},{k})）：一个几何不能同时被两个目标拉扯")
        seen[name] = (i, k)
        # ``optimize: false`` —— 剔除。实测 r1r3：灵敏度只有 0.002 Ω/mm（要拿到
        # 拟合要求的 ±0.3 得几十毫米），且非单调（[−1,+2] mm 全程 M13 在
        # +0.024~+0.065），同时强烈扰动主线耦合（+2 mm 时 M23 0.585→0.256、
        # M12 0.90→1.02）。留着它只会把 M12/M23 推向错误方向去换一个它给不了的
        # M13。剔除后 M(1,3) 冻结在实测值，由目标拟合当作固定寄生处理。
        if r.get("optimize") is False:
            continue
        x0 = _f(r.get("x0"))
        if x0 is None:
            raise ValueError(f"变量 {name} 没有首步值")
        lo, hi = _f(r.get("lo")), _f(r.get("hi"))
        if lo is not None and hi is not None and lo > hi:
            lo, hi = hi, lo
        if lo is not None and x0 < lo:
            raise ValueError(f"变量 {name} 首步值 {x0} 低于下限 {lo}")
        if hi is not None and x0 > hi:
            raise ValueError(f"变量 {name} 首步值 {x0} 高于上限 {hi}")
        out.append(Variable(
            name=name, entry=(i, k), x0=x0, lo=lo, hi=hi,
            step=_f(r.get("step")), trust=_f(r.get("cap")),
            probe_step=_f(r.get("probe_step")) or _default_probe_step(i, k, n2),
            unit=str(r.get("unit") or "mm")))
    if not out:
        raise ValueError("绑定表里没有可迭代的变量")
    return out


class ASMDefaults:
    """真实链路的默认配置（比合成链路宽松：HFSS 有网格噪声）。"""

    max_iter = 12
    tol_xc = 0.02          # Ω 域；1e-2 Ω ≈ BW/100
    tol_resp_db = 0.5      # 带内 dB rms
    tol_resp_lin = 0.02    # 全域线性幅度 rms
    trust = MAX_PROBE_MM
    trust_max = 0.2
    #: 信赖域下限。**不要低于 1e-3** —— 实测连续 10 轮被拒后减半到 2.5e-4 mm，
    #: 而腔失谐残差 0.02~0.03 Ω 需要 ~0.005 mm 级调整，比它还小就物理上改不动。
    trust_min = 1e-3
    #: 重建雅可比后恢复到这个档位 —— 否则 nvar 次仿真换来的新方向一步也走不出去。
    trust_rebuild = MAX_PROBE_MM
    fd_step = 0.02
    #: 真实链路默认 **probe_groups**：8 腔 18 变量实测 probe_diag（18 个变量同时
    #: 推 h 的单次探测）的对角灵敏度被抽头/馈线串扰污染（腔 8、r1r2、in1、r1r4
    #: 符号反，腔 1/腔 8 幅度差 3 倍），用它解出的步长 6 轮里 5 轮被拒。
    #: probe_groups 按「影响条目互不相交」着色分组，4~5 次仿真拿到无串扰的 B；
    #: 仍不够准时 escalate_fd 会升级到 fd。
    jac_mode = "probe_groups"
    #: 仍然保留「被拒就升级」：把 jac_mode 改回 probe_diag/identity 时，第一步
    #: 被拒会自动换成 fd，不用手工重跑。
    #: 雅可比重建策略。``"auto"`` = 被拒/连续不降就重建（默认）；``"never"`` =
    #: B⁽⁰⁾ 只在第 0 轮建一次，之后纯 Broyden 秩-1、被拒只缩信赖域 —— 论文
    #: （刘江凡等 2024）与 Cameron §15.3.1.2 的标准做法，每轮只 1 次仿真。
    jac_rebuild = "auto"
    escalate_fd = True
    #: 单步允许的 |Δx_c|（Ω）。腔半径灵敏度 ≈5 Ω/mm、耦合窗口 ≈0.15~0.6 Ω/mm，
    #: 差 20~30 倍 —— 不按灵敏度换算的话窗口一步只动 0.01 Ω，淹没在提取误差里。
    dxc_step = 0.25
    #: 提取噪声水平（Ω）：真机 8 腔 resid_max 实测 0.031~0.036（稳态），
    #: 偶发 0.23（某个腔 Im(Y) 回归变差）。信噪比 < probe_min_snr 的雅可比列
    #: 判为噪声、该变量本轮冻结 —— 宁可不动也不让噪声方向推几何。
    xc_noise = 0.035
    probe_min_snr = 3.0
    #: 探测要达到的 |Δx_c|（Ω）：信噪比不够时按 probe_dxc/|Δx_c| 放大步长重探。
    probe_dxc = 0.15
    probe_retries = 2
    #: 接受/拒绝按 rms 判（max 只判达标）。实测每步都让 11~15 个条目变好、
    #: rms 单调下降，但 max 被单个噪声条目顶上去，整步被否决。
    accept_by_rms = True
    span = 1.2             # 回归半宽（Ω）
    mode = "term"
    resid_tol = 0.2
    timeout = 3600.0
    resp_span = 2.0
    resp_band = 1.2
    rebuild_after = 3
    #: 默认**不**用响应判定 —— 本项目的 HFSS 模型外部端口之间是断开的
    #: （实测 S(2,1) = −98.8 dB，只用腔块 Y 提取），响应误差恒为几十 dB，
    #: 拿它判达标会永远判不通过。外部链路接好后可以在界面上打开。
    use_response = False
    #: **响应域目标拟合**（见 ``asm_target``）：把当前实测的非可调条目（寄生
    #: 耦合）冻结，只让可调条目去拟合理想响应，目标每轮自适应。
    #: 2026-12-06 实测：不这样做时 x_c rms 0.034「达标」而响应只有 −0.9 dB ——
    #: 物理结构里 5~6 条 (i,i+2) 寄生耦合（+0.021~+0.054）在拓扑实现里是 0。
    #: 开启后**必须**同时设 ``merit="true"``（x_c 残差跨轮不可比）。
    fit_target = False
    #: 耦合条目不许翻符号（物理符号由窗口几何决定；实测 r1r3 在 [−1,+2] mm
    #: 全程 M(1,3) 为正）。某条目能翻时用绑定表行的 xc_lo/xc_hi 显式放开。
    sign_lock = True
    #: 判决口径。**真实链路必须用 ``"true"``**（snp 腔开路折算的真实响应）。
    #: ``"resp"``（矩阵口径）实测是**失效的代理指标**：起点与真实口径一致
    #: （都 −0.14 dB），越优化越不一致（矩阵 −15.89 dB vs 真实 −2.17 dB），
    #: 排序完全相反 —— 提取残差相对 C_kk 是 10%~20% 的误差，算不出矩阵口径里
    #: 那个 −48.9 dB 的深反射零点（真实只有 −5.6 dB）。run 3c75da0a50 用
    #: ``"resp"`` 跑了 92 次仿真，其中 69 次是无效步。
    merit = "true"
    tol_m_resp_db = 1.0
    #: 带内回波损耗达标线（带内 S11 最差值，dB）—— 矩阵口径。
    tol_m_s11_db = -18.0
    #: 带内回波损耗达标线 —— **真实 snp 折算口径**（``merit="true"`` 用这个）。
    tol_t_s11_db = -18.0
    fit_span = 4.0
    fit_band = 1.0
    #: 目标拟合不追比这个值更深的反射零点（dB）。**默认关** —— 真机实测
    #: （run 3c75da0a50 的 4 个 snp）开了会让目标整体偏移 3~4 倍：
    #: M14 −0.089 → −0.363、M22 +0.062 → +0.203、M23 0.656 → 0.811，
    #: 而拟合 S11 只从 −19.1 浅到 −18.1 dB。原因是钳位只管 |S11| 的下限，
    #: 带外的 S21 仍按原权重追理想传输零点，省下的自由度全被它吃掉。
    #: 代理指标失效的风险已经由 ``merit="true"``（真实 snp 判决）兜住了，
    #: 目标偏得远反而更容易被真实判决拒绝。确实要用时先单独验证目标偏移。
    fit_s11_floor_db = None
    #: 拟合求值上限。800 实测不够（run 3c75da0a50 报 converged=False）。
    fit_max_nfev = 2000


def bypass_edges(rows, n2: int) -> list:
    """绑定表 -> 用户拓扑的**旁路**边（含不参与迭代的写死窗口）。

    主线 (k,k+1) 与对角不算旁路；端口抽头 S-k / k-L（k≥2）与内部交叉耦合算。
    目标矩阵必须旋到这个拓扑上，否则交叉耦合会落在物理结构没有窗口的
    位置（``to_folded`` 的反对角族），闭环调的是一个不存在的耦合。
    """
    out = []
    for r in rows or []:
        try:
            i, k = int(r["i"]), int(r["j"])
        except (KeyError, TypeError, ValueError):
            continue
        if i > k:
            i, k = k, i
        if i == k or k == i + 1:
            continue
        if not (0 <= i < n2 and 0 <= k < n2):
            continue
        if (i, k) not in out:
            out.append((i, k))
    return sorted(out)


def target_matrix_for(syn: Synthesis, rows, topo_rows=None,
                      time_budget: float = 5.0) -> dict:
    """综合目标 -> 与绑定表拓扑一致的实目标矩阵（主线全正）。

    ``topo_rows`` 是**全部**自由度行（含不参与迭代的写死窗口），因为目标矩阵
    必须长在物理拓扑上 —— 1-3 窗口即使不调，它的耦合也必须在矩阵里。
    """
    from .matrix import realize_topology
    edges = bypass_edges(topo_rows if topo_rows is not None else rows,
                         int(syn.order) + 2)
    return realize_topology(syn, edges, time_budget=time_budget)


# ---------------------------------------------------------------------------
# 一次测量
# ---------------------------------------------------------------------------
class HFSSMeasurer:
    """x_f → 写 HFSS → 求解 → 导出 snp → 提取 x_c + 响应误差。

    Parameters
    ----------
    target   : 综合目标（提供 s_params 与折叠目标矩阵）。
    entries  : 变量绑定的矩阵条目（顺序即 x_f 顺序）。
    var_names: 与 entries 等长的 HFSS 变量名。
    simulate : (values: dict) -> dict（``run_worker`` 的返回，须含 ``path``）。
        注入它是为了可测 —— 测试里换成假的「几何 → snp」映射。
    """

    def __init__(self, target: Synthesis, entries, var_names,
                 f0_hz: float, bw_hz: float, *,
                 simulate: Optional[Callable] = None,
                 span: float = 1.2, mode: str = "term",
                 resid_tol: float = 0.2, n_ports: int | None = None,
                 sur_span: float = SUR_DEFAULT_SPAN,
                 ext=(0, 1), cav=tuple(range(2, 10)), z0: float = 50.0,
                 gamma_t=None,
                 resp_span: float = 2.0, resp_band: float = 1.2,
                 on_measure: Optional[Callable[[dict], None]] = None,
                 x_star=None, fit_target: bool = False,
                 sign_lock: bool = True, xc_bounds: Optional[dict] = None,
                 fit_span: float = 4.0, fit_band: float = 1.0,
                 fit_s11_floor_db: Optional[float] = None,
                 fit_max_nfev: int = 2000):
        self.target = target
        self.entries = [tuple(e) for e in entries]
        self.var_names = list(var_names)
        if len(self.var_names) != len(self.entries):
            raise ValueError("var_names 与 entries 长度不一致")
        self.f0_hz = float(f0_hz)
        self.bw_hz = float(bw_hz)
        self.simulate = simulate
        self.span = float(span)
        self.sur_span = float(sur_span)
        self.mode = str(mode)
        self.resid_tol = float(resid_tol)
        self.n_ports = n_ports
        self.ext = tuple(int(p) for p in ext)
        self.cav = tuple(int(p) for p in cav)
        self.z0 = float(z0)
        self.gamma_t = gamma_t
        self.resp_span = float(resp_span)
        self.resp_band = float(resp_band)
        self.on_measure = on_measure
        self.n_calls = 0
        self.last_path: Optional[str] = None
        #: 目标 x_c。``fit_target=True`` 时每次测量后都会被「冻结寄生的响应
        #: 拟合」覆盖（自适应目标）。
        self.x_star = (None if x_star is None
                       else np.asarray(x_star, float).ravel())
        self.fit_target = bool(fit_target)
        self.sign_lock = bool(sign_lock)
        self.xc_bounds = {tuple(k): tuple(v) for k, v in (xc_bounds or {}).items()}
        self.fit_span = float(fit_span)
        self.fit_band = float(fit_band)
        self.fit_s11_floor_db = (None if fit_s11_floor_db is None
                                 else float(fit_s11_floor_db))
        self.fit_max_nfev = int(fit_max_nfev)

    # -- 仿真 -------------------------------------------------------------
    def _run(self, values: dict) -> str:
        if self.simulate is None:
            raise ValueError("没有提供 simulate（HFSS 子进程调度）")
        res = self.simulate(values)
        if not res.get("ok") or not res.get("path"):
            raise SimFailed(res.get("message") or "仿真/导出失败")
        return str(res["path"])

    def values_of(self, x_f) -> dict:
        return {self.var_names[j]: float(x_f[j])
                for j in range(len(self.var_names))}

    # -- 响应 -------------------------------------------------------------
    def response(self, path: str, delta: float) -> tuple:
        from .circuit import terminate
        from .snp import read_snp
        from .asm import response_error

        f, s, _ref = read_snp(path, n_ports=self.n_ports)
        term = terminate(f, s, gamma_t=self.gamma_t, ext=self.ext,
                         cav=self.cav, z0=self.z0)
        om = f_to_omega(f, self.f0_hz, self.bw_hz / self.f0_hz)
        return response_error(om, term.s11, term.s21, self.target, delta=delta,
                              span=self.resp_span, band=self.resp_band)

    def true_s11_worst(self, path: str) -> float:
        """**真实 snp 腔端口开路折算**的带内 S11 最差值（dB）—— 判决用这个。

        矩阵口径（``cm_response(提取矩阵)``）实测是失效的代理指标：起点与真实
        口径一致（都 −0.14 dB），越优化越不一致（矩阵 −15.89 dB vs 真实
        −2.17 dB），排序完全相反。提取残差相对 C_kk 是 10%~20% 的误差，算不出
        矩阵口径里那个 −48.9 dB 的深零点。所以达标与接受/拒绝都必须回到 snp。
        """
        from .circuit import terminate
        from .snp import read_snp

        f, s, _ref = read_snp(path, n_ports=self.n_ports)
        term = terminate(f, s, gamma_t=self.gamma_t, ext=self.ext,
                         cav=self.cav, z0=self.z0)
        om = f_to_omega(f, self.f0_hz, self.bw_hz / self.f0_hz)
        inb = np.abs(om) <= self.fit_band
        if not np.any(inb):
            return float("nan")
        return float(np.max(20.0 * np.log10(
            np.maximum(np.abs(term.s11[inb]), 1e-12))))

    # -- 一次测量 ---------------------------------------------------------
    def __call__(self, x_f) -> dict:
        x = np.asarray(x_f, float).ravel()
        values = self.values_of(x)
        path = self._run(values)
        self.n_calls += 1
        self.last_path = path

        ex = extract_xc(path, self.f0_hz, self.bw_hz, span=self.span,
                        mode=self.mode, resid_tol=self.resid_tol,
                        n_ports=self.n_ports)
        # 目标频带不在 snp 扫频范围内 → **立刻停**。继续跑只会拿全频带回归
        # 出来的垃圾 x_c 去改几何，越调越远。
        if not ex.get("window_ok", True):
            lo, hi = ex["f_range_hz"]
            raise SimFailed(
                f"目标频带超出 HFSS 扫频范围：f0={self.f0_hz / 1e9:.4f} GHz / "
                f"BW={self.bw_hz / 1e6:.1f} MHz（|Ω|≤{self.span:g} 内只有 "
                f"{ex['n_in_window']} 个频点），而 snp 扫频是 "
                f"{lo / 1e9:.3f}–{hi / 1e9:.3f} GHz。请把 HFSS 扫频范围扩到"
                f"覆盖目标频带，或把「综合」页指标改回模型频带。")
        xc, ok, note = xc_from_meas(ex, self.entries)

        # ---- 代理模型（ASM 的粗模型）----
        # 「提取矩阵 → cm_response」实测复现不了真实响应（带内 rms 0.20~0.41，
        # 零点结构都不对），x_c 目标因此不可达。代理用「实测外部块 + 参数化
        # 腔块」重建响应：实测 rms 0.05、跨几何预测 0.095（旧代理 0.34）。
        # 详见 pzsyn/surrogate.py 的模块文档。x_c 一律取代理的（符号规范一致）。
        try:
            sur = build_surrogate(path, self.f0_hz, self.bw_hz,
                                  span=self.sur_span, mode=self.mode,
                                  n_ports=self.n_ports)
        except ValueError as exc:
            raise SimFailed(str(exc)) from exc
        xc = sur.xc(self.entries)
        ok = sur.ok_flags(self.entries, self.resid_tol)
        note = sur.notes(self.entries)

        # 腔损耗：只有中间腔的 Re(Y_kk) 是真损耗（边缘腔是外部负载）
        mid = [float(sur.loading[j]) for j in range(sur.n)
               if j not in (0, sur.n - 1) and sur.c_diag[j] > 1e-9]
        delta = float(np.median(mid)) if mid else 0.0
        resp_db, resp_lin = self.response(path, delta)

        qu = (float(1.0 / (delta * ex["fbw"])) if delta > 1e-12 else None)
        bad = [self.var_names[j] for j, g in enumerate(ok) if not g]
        warnings = list(ex["warnings"]) + list(sur.warnings)
        if bad:
            warnings.append("以下变量的条目回归残差过大，本轮只作方向参考："
                            + "、".join(bad))

        # ---- 响应域：实测矩阵的响应误差（**仅供显示**，判决不用它）----
        # 矩阵口径（cm_response）实测是失效代理，只留在历史里当对照。
        mm = measured_matrix(ex)
        m_db, m_lin = matrix_response_error(mm, self.target, delta=delta,
                                            span=self.resp_span,
                                            band=self.resp_band)
        m_s11 = inband_s11_worst_db(mm, band=self.fit_band)
        t_s11 = self.true_s11_worst(path)
        fit = None
        x_star = self.x_star
        if self.fit_target:
            t11, t21 = self.target.s_params(sur.f_hz, delta=delta)
            fit = sur.fit(self.entries, t11, t21,
                          band=self.fit_band,
                          fit_span=min(self.fit_span, self.sur_span),
                          max_nfev=self.fit_max_nfev,
                          sign_lock=self.sign_lock,
                          xc_bounds=self.xc_bounds)
            x_star = np.asarray(fit["xc"], float).ravel()
            self.x_star = x_star
            warnings.extend(fit.get("warnings") or [])
        if x_star is not None:
            x_star = np.asarray(x_star, float).ravel()
        r_vec = (None if x_star is None
                 else x_star - np.asarray(xc, float))

        out = {
            "xc": xc, "resp_db": resp_db, "resp_lin": resp_lin,
            "qu_min": qu,
            "report": {"warnings": warnings, "ok_flags": ok,
                       "xc_note": note, "resid_max": ex["resid_max"],
                       "c_diag": [float(v) for v in ex["c_diag"]],
                       "delta": delta},
            "m": ex["msf"], "path": path, "values": values,
            "m_full": mm,
            "m_resp_db": float(m_db), "m_resp_lin": float(m_lin),
            "m_s11_worst_db": float(m_s11),
            # 真实 snp 折算口径 —— 判决用这个（矩阵口径实测是失效代理）
            "t_s11_worst_db": float(t_s11),
        }
        # 显式给出残差：run_asm 的 setdefault 就不会拿「启动时的固定目标」去算
        # —— 响应域目标拟合下目标每轮都在变。目标未知（合成链路的测试用法）时
        # 不给，让 run_asm 按它自己的 x_star 算。
        if r_vec is not None:
            out.update({
                "r": r_vec,
                "xc_err": float(np.max(np.abs(r_vec))),
                "xc_rms": float(np.sqrt(np.mean(r_vec ** 2))),
                "x_star": x_star,
            })
        if fit is not None:
            out["fit"] = {"nfev": fit["nfev"], "cost": fit["cost"],
                          "converged": fit["converged"],
                          "s11_worst_db": fit.get("tuned_s11_worst_db"),
                          "bounds": fit.get("bounds") or []}
            # 代理拟合的「调试后」曲线 —— GUI 三条曲线里那条绿线
            if fit.get("s11") is not None:
                out["sur_fit"] = {
                    "f_hz": sur.f_hz.tolist(),
                    "s11": np.abs(fit["s11"]).tolist(),
                    "s21": np.abs(fit["s21"]).tolist(),
                }
        if self.on_measure is not None:
            self.on_measure(dict(out, x=x.tolist()))
        return out


# ---------------------------------------------------------------------------
# 运行管理（后台线程 + 状态轮询 + 停止）
# ---------------------------------------------------------------------------
class Run:
    """一次 ASM 闭环的运行状态。"""

    def __init__(self, variables: list, cfg: ASMConfig, target: Synthesis,
                 x_star: np.ndarray, measurer: HFSSMeasurer,
                 project: str = "", design: str = ""):
        self.id = uuid.uuid4().hex[:10]
        self.variables = variables
        self.cfg = cfg
        self.target = target
        self.x_star = np.asarray(x_star, float)
        self.measurer = measurer
        self.project = project
        self.design = design
        self.status = "running"          # running | done | stopped | error
        self.reason = ""
        self.error = ""
        self.stop_flag = False
        self.t0 = time.time()
        self.t1: Optional[float] = None
        self.history: list = []
        self.result: Optional[dict] = None
        self.x_best: Optional[list] = None
        self.x_last: Optional[list] = None
        self.n_sim = 0
        self.phase = "init"
        self.note = ""
        self.lock = threading.Lock()
        self._last_measure: Optional[dict] = None

    # -- 线程安全快照 -----------------------------------------------------
    def snapshot(self, with_history: bool = True) -> dict:
        with self.lock:
            out = {
                "ok": True, "run_id": self.id, "status": self.status,
                "reason": self.reason, "error": self.error,
                "n_sim": self.n_sim, "phase": self.phase, "note": self.note,
                "elapsed_s": round((self.t1 or time.time()) - self.t0, 1),
                "variables": [{"name": v.name, "entry": list(v.entry),
                               "x0": float(v.x0), "lo": v.lo, "hi": v.hi,
                               "unit": v.unit, "target": float(self.x_star[i])}
                              for i, v in enumerate(self.variables)],
                "x_best": self.x_best, "x_last": self.x_last,
                "topology": getattr(self, "topology", None),
            }
            if with_history:
                out["history"] = list(self.history)
            return out

    def on_event(self, st: ASMState) -> None:
        with self.lock:
            self.n_sim = st.n_sim
            self.phase = st.phase
            self.note = st.note
            if st.x_f is not None:
                self.x_last = [float(v) for v in st.x_f]
                if st.accepted:
                    self.x_best = [float(v) for v in st.x_f]
            entry = {
                "it": st.it, "phase": st.phase, "accepted": st.accepted,
                "n_sim": st.n_sim, "resp_db": _num(st.resp_db),
                "resp_lin": _num(st.resp_lin), "xc_err": _num(st.xc_err),
                "xc_rms": _num(getattr(st, "xc_rms", float("nan"))),
                "trust": _num(st.trust), "x_f": self.x_last,
                "note": st.note, "t": round(time.time() - self.t0, 1),
            }
            lm = self._last_measure or {}
            if st.phase in ("init", "step") and lm.get("m_resp_db") is not None:
                entry["m_resp_db"] = lm["m_resp_db"]
                entry["m_resp_lin"] = lm.get("m_resp_lin")
                entry["m_s11_worst_db"] = lm.get("m_s11_worst_db")
            if st.phase in ("init", "step") and lm.get("t_s11_worst_db") is not None:
                # 真实 snp 折算口径 —— 判决用这个，界面上必须能直接看到
                entry["t_s11_worst_db"] = lm["t_s11_worst_db"]
            self.history.append(entry)

    def on_measure(self, rec: dict) -> None:
        with self.lock:
            t_s11 = rec.get("t_s11_worst_db")
            self.note = (f"第 {self.n_sim} 次仿真完成 · 真实带内 S11 "
                         f"{t_s11:.2f} dB" if t_s11 is not None
                         else f"第 {self.n_sim} 次仿真完成 · "
                              f"带内 {rec.get('resp_db', float('nan')):.3f} dB")
            if rec.get("x_star") is not None:
                # 响应域目标拟合：目标每轮自适应，界面上要显示当轮的目标
                self.x_star = [float(v) for v in np.asarray(rec["x_star"], float)]
            self._last_measure = {
                "path": rec.get("path"), "resp_db": _num(rec.get("resp_db")),
                "resp_lin": _num(rec.get("resp_lin")),
                "m_resp_db": _num(rec.get("m_resp_db")),
                "m_resp_lin": _num(rec.get("m_resp_lin")),
                "m_s11_worst_db": _num(rec.get("m_s11_worst_db")),
                "t_s11_worst_db": _num(t_s11),
                "xc": [_num(v) for v in np.asarray(rec["xc"], float)],
                "x_star": ([_num(v) for v in np.asarray(rec["x_star"], float)]
                           if rec.get("x_star") is not None else None),
                "fit": rec.get("fit"),
                "ok_flags": rec["report"]["ok_flags"],
                "xc_note": rec["report"]["xc_note"],
                "warnings": rec["report"]["warnings"],
                "values": rec.get("values"),
            }

    def should_stop(self) -> bool:
        return self.stop_flag


def _num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f else None


#: 当前进程里的运行（同一时刻只允许一个 —— HFSS 只能一个人用）
RUNS: dict = {}


def is_live(run: "Run") -> bool:
    """这个闭环的线程**真的还在跑**吗？

    不能只看 ``status == "running"``：线程是被 ``except Exception`` 之外的东西
    打死的（实测 2026-12-06：沙箱的批量删除守卫在第 50 次删 worker 临时文件时
    抛了个 ``except Exception`` 接不住的异常），``finally`` 照常设了 ``t1``，
    但 ``status`` 永远停在 ``running`` —— 变成一个把 HFSS 独占锁死的僵尸，
    ``asm_start`` 再也起不了新闭环。判据改成「status 在跑 **且** t1 未设」。
    """
    return run.status == "running" and run.t1 is None


def _run_thread(run: Run, kwargs: dict) -> None:
    try:
        out = run_asm(**kwargs)
        with run.lock:
            run.result = out
            run.x_best = list(out["x_f"])
            run.x_last = list(out.get("x_last") or out["x_f"])
            run.reason = out.get("reason") or ""
            run.status = "stopped" if run.stop_flag else "done"
            run.n_sim = out.get("n_sim", run.n_sim)
    except SimFailed as exc:
        with run.lock:
            run.status = "stopped" if run.stop_flag else "error"
            run.error = str(exc)
            run.reason = "仿真失败"
    except Exception as exc:                                        # noqa: BLE001
        with run.lock:
            run.status = "stopped" if run.stop_flag else "error"
            run.error = f"{type(exc).__name__}: {exc}"
            run.reason = "闭环异常"
    except BaseException as exc:                                    # noqa: BLE001
        # KeyboardInterrupt / SystemExit / 沙箱守卫抛的 BaseException 子类。
        # 不兜住的话 status 会永远停在 "running"，把 HFSS 独占锁死。
        with run.lock:
            run.status = "stopped" if run.stop_flag else "error"
            run.error = f"{type(exc).__name__}: {exc}"
            run.reason = "闭环被外部中断"
    finally:
        with run.lock:
            # 兜底：任何路径都不能留下「status=running 但线程已退出」的僵尸
            if run.status == "running":
                run.status = "stopped" if run.stop_flag else "error"
                run.reason = run.reason or "闭环线程异常退出"
                run.error = run.error or "线程退出时没有正常收尾"
        run.t1 = time.time()


def start_run(target: Synthesis, rows: Sequence[dict], *,
              f0_hz: float, bw_hz: float,
              simulate: Optional[Callable] = None,
              project: str = "", design: str = "",
              opts: Optional[dict] = None,
              topo_rows: Optional[Sequence[dict]] = None,
              measurer: Optional[HFSSMeasurer] = None) -> Run:
    """起一个后台 ASM 闭环。``rows`` 是前端绑定表（见 ``build_variables``）。"""
    opts = dict(opts or {})
    n2 = int(target.order) + 2
    variables = build_variables(rows, n2)
    entries = [tuple(v.entry) for v in variables]
    d = ASMDefaults
    cfg = ASMConfig(
        f0_hz=float(f0_hz), bw_hz=float(bw_hz),
        max_iter=int(_f(opts.get("max_iter"), d.max_iter)),
        trust=float(_f(opts.get("trust"), d.trust)),
        trust_max=float(_f(opts.get("trust_max"), d.trust_max)),
        trust_min=float(_f(opts.get("trust_min"), d.trust_min)),
        trust_rebuild=float(_f(opts.get("trust_rebuild"), d.trust_rebuild)),
        fd_step=float(_f(opts.get("fd_step"), d.fd_step)),
        jac_mode=str(opts.get("jac_mode") or d.jac_mode),
        jac_rebuild=str(opts.get("jac_rebuild") or d.jac_rebuild),
        tol_xc=float(_f(opts.get("tol_xc"), d.tol_xc)),
        tol_resp_db=float(_f(opts.get("tol_resp_db"), d.tol_resp_db)),
        tol_resp_lin=float(_f(opts.get("tol_resp_lin"), d.tol_resp_lin)),
        resp_span=float(_f(opts.get("resp_span"), d.resp_span)),
        resp_band=float(_f(opts.get("resp_band"), d.resp_band)),
        rebuild_after=int(_f(opts.get("rebuild_after"), d.rebuild_after)),
        use_response=bool(opts.get("use_response", d.use_response)),
        escalate_fd=bool(opts.get("escalate_fd", d.escalate_fd)),
        accept_by_rms=bool(opts.get("accept_by_rms", d.accept_by_rms)),
        dxc_step=_f(opts.get("dxc_step"), d.dxc_step),
        merit=str(opts.get("merit") or d.merit),
        tol_m_resp_db=float(_f(opts.get("tol_m_resp_db"), d.tol_m_resp_db)),
        tol_m_s11_db=float(_f(opts.get("tol_m_s11_db"), d.tol_m_s11_db)),
        tol_t_s11_db=float(_f(opts.get("tol_t_s11_db"), d.tol_t_s11_db)),
    )
    fit_target = bool(opts.get("fit_target", d.fit_target))
    if fit_target and cfg.merit == "xc":
        # 目标每轮自适应 → x_c 残差跨轮不可比，强制切到响应域判决。
        # **优先真实 snp 口径**；只有显式要求矩阵口径（merit="resp"）才保留。
        cfg.merit = "true"
    # 绑定表行里可选的 xc_lo / xc_hi：显式放开某条目的可达域（例如某个交叉
    # 耦合窗口确实能翻符号时）
    xc_bounds: dict = {}
    for r in rows or []:
        try:
            e = (int(r["i"]), int(r["j"]))
        except (KeyError, TypeError, ValueError):
            continue
        blo, bhi = _f(r.get("xc_lo")), _f(r.get("xc_hi"))
        if blo is None and bhi is None:
            continue
        xc_bounds[e] = (-np.inf if blo is None else blo,
                        np.inf if bhi is None else bhi)
    real = target_matrix_for(target, rows, topo_rows,
                             time_budget=float(_f(opts.get("align_budget"), 5.0)))
    # 拓扑实现不了综合的理想响应时**拒绝启动**（除非显式放行）：这种目标在
    # 拓扑外还留着 1e-3 量级的条目，闭环会花几十轮仿真去追一个几何上根本
    # 达不到的响应，而且 x_c 残差降得越低、离理想响应反而越远。
    if not real.get("achievable", True) and not opts.get("allow_unrealizable"):
        raise ValueError(
            f"当前拓扑实现不了综合的理想响应（拓扑外残差 {real['rmse']:.2e}，"
            f"交叉耦合 {real['edges']}）。先在「拓扑」卡片里点"
            f"「按综合零点找可行拓扑」，或在 HFSS 里补耦合窗；"
            f"确实要跑就在选项里放行。")
    m_star = real["m"]
    x_star = xc_target(m_star, entries)
    if measurer is None:
        measurer = HFSSMeasurer(
            target, entries, [v.name for v in variables],
            f0_hz=f0_hz, bw_hz=bw_hz, simulate=simulate,
            span=float(_f(opts.get("span"), d.span)),
            mode=str(opts.get("mode") or d.mode),
            resid_tol=float(_f(opts.get("resid_tol"), d.resid_tol)),
            resp_span=cfg.resp_span, resp_band=cfg.resp_band,
            x_star=x_star, fit_target=fit_target,
            sign_lock=bool(opts.get("sign_lock", d.sign_lock)),
            xc_bounds=xc_bounds,
            fit_span=float(_f(opts.get("fit_span"), d.fit_span)),
            fit_band=float(_f(opts.get("fit_band"), d.fit_band)),
            fit_s11_floor_db=opts.get("fit_s11_floor_db", d.fit_s11_floor_db),
            fit_max_nfev=int(_f(opts.get("fit_max_nfev"), d.fit_max_nfev)))
    else:
        measurer.x_star = np.asarray(x_star, float).ravel()
        measurer.fit_target = fit_target
        measurer.sign_lock = bool(opts.get("sign_lock", d.sign_lock))
        measurer.xc_bounds = {tuple(k): tuple(v) for k, v in xc_bounds.items()}
        measurer.fit_s11_floor_db = opts.get("fit_s11_floor_db",
                                             d.fit_s11_floor_db)
        measurer.fit_max_nfev = int(_f(opts.get("fit_max_nfev"), d.fit_max_nfev))
    run = Run(variables, cfg, target, x_star, measurer, project, design)
    run.topology = {"method": real["method"], "rmse": real["rmse"],
                    "achievable": real.get("achievable", True),
                    "verify": real["verify"], "edges": real["edges"]}
    measurer.on_measure = run.on_measure
    RUNS[run.id] = run
    kwargs = dict(variables=variables, simulate=None, target=target, cfg=cfg,
                  on_event=run.on_event, measure=measurer, x_star=x_star,
                  m_star=m_star, should_stop=run.should_stop)
    threading.Thread(target=_run_thread, args=(run, kwargs), daemon=True).start()
    return run


# ---------------------------------------------------------------------------
# HTTP 入口
# ---------------------------------------------------------------------------
def _default_simulate(project: str, design: str, out_dir: str,
                      timeout: float, n_ports: int | None,
                      should_abort: Optional[Callable[[], bool]] = None):
    """真链路：把「写变量 → 求解 → 导出」丢给 ``sim_worker`` 子进程。"""
    from .hfss_session import STATE, run_worker

    def _sim(values: dict) -> dict:
        tag = time.strftime("%H%M%S") + "_" + uuid.uuid4().hex[:4]
        ext = f".s{n_ports}p" if n_ports else ".sNp"
        out = os.path.join(out_dir, f"asm_{tag}{ext}")
        cfg = {**{k: STATE[k] for k in
                  ("project", "design", "setup", "sweep", "version")},
               "action": "solve", "out": out, "n_ports": n_ports,
               "values": {str(k): float(v) for k, v in values.items()}}
        if project:
            cfg["project"] = project
        if design:
            cfg["design"] = design
        return run_worker(cfg, timeout=timeout, should_abort=should_abort)
    return _sim


def _write_values(values: dict, project: str, design: str) -> dict:
    from .hfss_session import STATE, run_worker
    cfg = {**{k: STATE[k] for k in
              ("project", "design", "setup", "sweep", "version")},
           "action": "write",
           "values": {str(k): float(v) for k, v in values.items()}}
    if project:
        cfg["project"] = project
    if design:
        cfg["design"] = design
    return run_worker(cfg, timeout=300)


def _curves(body: dict) -> dict:
    """三条 S 参数曲线：**理想 / 目前（真实）/ 调试（可调条目拟合后）**。

    口径（必须与闭环同一把尺，否则图和判决各说各话）：

    * 理想  = 综合多项式 ``Synthesis.s_params``（Ω 域，设计带）。
    * 目前  = snp **腔端口全开路**折算（``terminate(gamma_t=None)`` → Γ=+1）。
      HFSS 的内部 lump port 是 50 Ω 端接的，直接读端口 S21 等于把谐振器阻尼掉
      （实测端到端 −99 dB），必须按开路折算。
    * 调试  = 冻结当前实测的**非可调条目**（(i,i+2) 寄生等），只让绑定表里
      勾了迭代的条目去拟合理想响应（``asm_target.fit_target``）后的矩阵响应。
      它回答的是「这些自由度够不够把响应拉回理想」，**不是**真实响应 ——
      实测矩阵口径与真实 snp 的带内幅度 rms 有 0.17~0.41 的差距。

    不碰 HFSS：只读 snp。
    """
    from .asm_target import fit_target as _fit
    from .asm_target import xc_value
    from .circuit import terminate
    from .hfss_session import STATE
    from .matrix import cm_response
    from .poly import omega_to_f
    from .snp import read_snp
    from .web import synth_from_body

    path = str(body.get("path") or STATE.get("last_snp") or "").strip().strip('"')
    if not path:
        return {"ok": False, "message": "没有 snp 路径（先求解导出，或填路径）"}
    if not os.path.isfile(path):
        return {"ok": False, "message": f"snp 不存在：{path}"}
    try:
        target = synth_from_body(body)
    except ValueError as exc:
        return {"ok": False, "message": f"综合目标不合法：{exc}"}

    opts = body.get("opts") or {}
    span = float(_f(opts.get("span"), ASMDefaults.span))
    mode = str(opts.get("mode") or ASMDefaults.mode)
    resid_tol = float(_f(opts.get("resid_tol"), ASMDefaults.resid_tol))
    fit_span = float(_f(opts.get("fit_span"), ASMDefaults.fit_span))
    fit_band = float(_f(opts.get("fit_band"), ASMDefaults.fit_band))
    max_nfev = int(_f(opts.get("fit_max_nfev"), ASMDefaults.fit_max_nfev))
    sign_lock = bool(opts.get("sign_lock", ASMDefaults.sign_lock))
    plot_span = float(_f(opts.get("plot_span"), 4.0))
    n_om = int(_f(opts.get("n_om"), 801))

    f0, bw = float(target.f0_hz), float(target.bw_hz)
    fbw = bw / f0

    # -- 目前：真实 snp 腔端口全开路 --
    f_s, s_full, _ref = read_snp(path, n_ports=STATE.get("n_ports"))
    ext = tuple(int(v) for v in (opts.get("ext") or (0, 1)))
    n_cav = int(target.order)
    cav = tuple(int(v) for v in (opts.get("cav")
                                 or range(len(ext), len(ext) + n_cav)))
    term = terminate(f_s, s_full, gamma_t=None, ext=ext, cav=cav,
                     z0=float(_f(opts.get("z0"), 50.0)))
    om_s = f_to_omega(f_s, f0, fbw)

    # -- 提取 + 拟合 --
    ex = extract_xc(path, f0, bw, span=span, mode=mode, resid_tol=resid_tol,
                    n_ports=STATE.get("n_ports"))
    warnings = list(ex.get("warnings") or [])
    if not ex.get("window_ok", True):
        return {"ok": False, "message": "；".join(warnings) or "目标频带超出扫频范围",
                "warnings": warnings}
    mm = measured_matrix(ex)

    rows = body.get("rows") or []
    try:
        variables = build_variables(rows, n_cav + 2)
    except ValueError as exc:
        return {"ok": False, "message": str(exc)}
    entries = [tuple(v.entry) for v in variables]

    # 腔损耗：只有中间腔的 Re(Y_kk) 是真损耗（边缘腔是外部负载）
    mid = [float(ex["loading"][j]) for j in range(ex["n"])
           if j not in (0, ex["n"] - 1) and ex["c"][j, j] > 1e-9]
    delta = float(np.median(mid)) if mid else 0.0

    # -- 代理模型：「调试」曲线用它 --
    # 矩阵口径（cm_response）复现不了真实响应，所以「调试」不能拿它画。
    sur_span = float(_f(opts.get("sur_span"), SUR_DEFAULT_SPAN))
    try:
        sur = build_surrogate(path, f0, bw, span=sur_span, mode=mode,
                              n_ports=STATE.get("n_ports"))
    except ValueError as exc:
        return {"ok": False, "message": str(exc), "warnings": warnings}
    warnings.extend(sur.warnings)
    t11_s, t21_s = target.s_params(sur.f_hz, delta=delta)
    fit = sur.fit(entries, t11_s, t21_s, band=fit_band,
                  fit_span=min(fit_span, sur_span), max_nfev=max_nfev,
                  sign_lock=sign_lock)
    warnings.extend(fit.get("warnings") or [])
    if fit.get("s11") is None:
        return {"ok": False, "message": "代理拟合失败：实测提取含 NaN",
                "warnings": warnings}

    # -- 统一 Ω 网格 --
    om = np.linspace(-plot_span, plot_span, n_om)
    f_m = omega_to_f(om, f0, fbw)
    t11, t21 = target.s_params(f_m, delta=delta)
    s11_ext, s21_ext = cm_response(mm, om)
    real11 = np.interp(om, om_s, np.abs(term.s11))
    real21 = np.interp(om, om_s, np.abs(term.s21))
    # 代理只在 |Ω| ≤ sur_span 内成立，窗口外给 None（前端断线）
    om_sur = f_to_omega(sur.f_hz, f0, fbw)
    in_sur = np.abs(om) <= float(sur_span)

    def _interp_sur(arr):
        v = np.interp(om, om_sur, np.asarray(arr, float))
        return [float(x) if ok else None for x, ok in zip(v, in_sur)]

    s11_fit = np.array([np.nan if not ok else v
                        for v, ok in zip(np.interp(om, om_sur,
                                                   np.abs(fit["s11"])), in_sur)])
    s21_fit = np.array([np.nan if not ok else v
                        for v, ok in zip(np.interp(om, om_sur,
                                                   np.abs(fit["s21"])), in_sur)])

    def _db(x):
        return 20.0 * np.log10(np.maximum(np.abs(x), 1e-12))

    def _rms(a, b):
        return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))

    inb = np.abs(om) <= fit_band
    # 全部转成 list —— 这个 dict 会直接 json.dumps 回前端，ndarray 会炸
    curves = {
        "omega": om.tolist(),
        "f_ghz": (f_m / 1e9).tolist(),
        "ideal": {"s11_db": _db(t11).tolist(), "s21_db": _db(t21).tolist()},
        "real": {"s11_db": _db(real11).tolist(), "s21_db": _db(real21).tolist()},
        "tuned": {"s11_db": [None if not ok else float(_db(v))
                             for v, ok in zip(s11_fit, in_sur)],
                  "s21_db": [None if not ok else float(_db(v))
                             for v, ok in zip(s21_fit, in_sur)]},
        "circuit": {"s11_db": _db(s11_ext).tolist(), "s21_db": _db(s21_ext).tolist()},
    }
    metrics = {
        "band": fit_band,
        "ideal_s11_worst_db": float(np.max(_db(t11)[inb])),
        "ideal_s21_min_db": float(np.min(_db(t21)[inb])),
        "real_s11_worst_db": float(np.max(_db(real11)[inb])),
        "real_s21_min_db": float(np.min(_db(real21)[inb])),
        "tuned_s11_worst_db": float(fit["tuned_s11_worst_db"]),
        "tuned_s21_min_db": float(fit["tuned_s21_min_db"]),
        "circuit_s11_worst_db": float(np.max(_db(s11_ext)[inb])),
        # 调试 vs 理想（代理域能到多接近）
        "tuned_vs_ideal_s11_rms": float(fit["tuned_vs_ideal_s11_rms"]),
        "tuned_vs_ideal_s21_rms": float(fit["tuned_vs_ideal_s21_rms"]),
        # 目前 vs 理想（真实差多远）
        "real_vs_ideal_s11_rms": _rms(real11[inb], np.abs(t11)[inb]),
        "real_vs_ideal_s21_rms": _rms(real21[inb], np.abs(t21)[inb]),
        # 电路(提取矩阵) vs 真实 —— 提取可信度（旧代理，应在 0.2 以上）
        "circuit_vs_real_s11_rms": _rms(np.abs(s11_ext)[inb], real11[inb]),
        "circuit_vs_real_s21_rms": _rms(np.abs(s21_ext)[inb], real21[inb]),
        # 代理 vs 真实 —— 新粗模型的可信度（应 ~0.05）
        "surrogate_vs_real_s11_rms": _rms(
            np.abs(sur.response(sur.p0(entries), entries)[0])[
                np.abs(om_sur) <= fit_band],
            np.interp(om_sur, om_s, np.abs(term.s11))[
                np.abs(om_sur) <= fit_band]),
        "resid_max": float(ex["resid_max"]),
        "sur_span": sur_span,
        "delta": delta,
        "fit_converged": bool(fit["converged"]),
        "fit_nfev": int(fit["nfev"]),
        "fit_cost": float(fit["cost"]),
        "n_free": len(entries),
    }
    xc_meas = sur.xc(entries)
    xc_fit = np.asarray(fit["xc"], float)
    table = [{"var": v.name, "entry": [int(v.entry[0]), int(v.entry[1])],
              "meas": float(xc_meas[j]), "target": float(xc_fit[j]),
              "lo": float(b[0]), "hi": float(b[1])}
             for j, (v, b) in enumerate(zip(variables, fit["bounds"]))]
    return {"ok": True, "path": path, "curves": curves, "metrics": metrics,
            "table": table, "warnings": warnings,
            "m_meas": mm.tolist(),
            "m_fit": np.asarray(fit["p"]).tolist()}


def payload(body: dict) -> dict:
    """``/api/hfss`` 的 ASM 动作：asm_preview / asm_start / asm_status /
    asm_stop / asm_apply / asm_reset / asm_curves。"""
    from .hfss_session import STATE
    from .web import synth_from_body

    action = str(body.get("action") or "").strip().lower()

    if action == "asm_curves":
        # 理想 / 目前（真实，腔端口全开路）/ 调试（可调条目拟合后）三条曲线
        try:
            return _curves(body)
        except Exception as exc:                                      # noqa: BLE001
            return {"ok": False, "message": f"曲线计算失败：{type(exc).__name__}: {exc}"}

    if action == "asm_preview":
        # 不碰 HFSS：只回目标 x_c 与将要使用的变量表，前端可先检查
        target = synth_from_body(body)
        rows = body.get("rows") or []
        variables = build_variables(rows, int(target.order) + 2)
        entries = [tuple(v.entry) for v in variables]
        real = target_matrix_for(target, rows, body.get("topo") or None)
        xt = xc_target(real["m"], entries)
        from .topology import finite_zeros, off_axis_zeros
        return {"ok": True,
                "variables": [{"name": v.name, "entry": list(v.entry),
                               "x0": float(v.x0), "lo": v.lo, "hi": v.hi,
                               "step": v.step, "cap": v.trust,
                               "target": float(xt[i])}
                              for i, v in enumerate(variables)],
                "topology": {"method": real["method"], "rmse": real["rmse"],
                             "achievable": real.get("achievable", True),
                             "verify": real["verify"], "edges": real["edges"],
                             "zeros": [float(z) for z in finite_zeros(target)],
                             "off_axis": [[float(z.real), float(z.imag)]
                                          for z in off_axis_zeros(target)],
                             "matrix": [[round(float(v), 6) for v in row]
                                        for row in real["m"]]},
                "defaults": {k: getattr(ASMDefaults, k)
                             for k in ("max_iter", "tol_xc", "tol_resp_db",
                                       "tol_resp_lin", "trust", "jac_mode",
                                       "escalate_fd", "accept_by_rms",
                                       "dxc_step", "xc_noise", "probe_dxc",
                                       "probe_min_snr", "span", "mode")}}

    if action == "topo_suggest":
        # 不碰 HFSS：拿**实际综合零点**实测一批候选拓扑，回答「要实现 N 个零点
        # 得用什么旁路结构」。``available`` 是用户 HFSS 里真实存在的窗口，用来
        # 把建议限制在几何做得到的地方。
        from .topology import suggest_topologies
        try:
            target = synth_from_body(body)
        except ValueError as exc:
            return {"ok": False, "message": f"综合目标不合法：{exc}"}
        topo = body.get("topo") or {}
        current = [(int(b["i"]), int(b["j"]))
                   for b in (topo.get("bypass") or [])
                   if isinstance(b, dict) and "i" in b and "j" in b]
        avail = body.get("available")
        available = None
        if avail:
            available = [(int(e[0]), int(e[1])) for e in avail]
        opts = body.get("opts") or {}
        try:
            res = suggest_topologies(
                target, current=current or None,
                n=int(topo.get("n") or target.order),
                time_budget=float(opts.get("budget") or 0.8),
                top_k=int(opts.get("top_k") or 6),
                available=available)
        except Exception as exc:                                     # noqa: BLE001
            return {"ok": False, "message": f"拓扑建议失败：{exc}"}
        return {"ok": True, **res}

    if action == "asm_start":
        if any(is_live(r) for r in RUNS.values()):
            return {"ok": False, "message": "已经有一个闭环在跑（HFSS 同时只"
                                            "能一个人用），先停掉它"}
        try:
            target = synth_from_body(body)
        except ValueError as exc:
            return {"ok": False, "message": f"综合目标不合法：{exc}"}
        # Ω 归一化必须用**设计带**（synth_from_body 已叠加 Δf 偏移），
        # 不能用请求里的基础带 —— 提取与目标要用同一把尺
        f0_hz, bw_hz = float(target.f0_hz), float(target.bw_hz)
        project = str(body.get("project") or STATE.get("project") or "")
        design = str(body.get("design") or STATE.get("design") or "")
        opts = body.get("opts") or {}

        def _abort() -> bool:
            # start_run 返回之前线程就可能已经在跑，所以直接看全局运行表
            return any(r.stop_flag for r in list(RUNS.values())
                       if is_live(r))

        try:
            sim = _default_simulate(project, design, STATE["out_dir"],
                                    float(_f(opts.get("timeout"),
                                             ASMDefaults.timeout)),
                                    STATE.get("n_ports"), _abort)
            run = start_run(target, body.get("rows") or [],
                            f0_hz=f0_hz, bw_hz=bw_hz, simulate=sim,
                            project=project, design=design, opts=opts,
                            topo_rows=body.get("topo") or None)
        except ValueError as exc:
            return {"ok": False, "message": str(exc)}
        return run.snapshot(with_history=False)

    if action == "asm_status":
        run = RUNS.get(str(body.get("run_id") or ""))
        if run is None:
            return {"ok": False, "message": "没有这个闭环（可能服务重启过）"}
        snap = run.snapshot(with_history=bool(body.get("history", True)))
        if run.result is not None:
            snap["result"] = {
                "converged": run.result.get("converged"),
                "xc_err": _num(run.result.get("xc_err")),
                "xc_rms": _num(run.result.get("xc_rms")),
                "jac_mode_used": run.result.get("jac_mode_used"),
                "merit_used": run.result.get("merit_used"),
                "resp_db": _num(run.result.get("resp_db")),
                "resp_lin": _num(run.result.get("resp_lin")),
                "m_resp_db": _num(run.result.get("m_resp_db")),
                "m_resp_lin": _num(run.result.get("m_resp_lin")),
                "m_s11_worst_db": _num(run.result.get("m_s11_worst_db")),
                "t_s11_worst_db": _num(run.result.get("t_s11_worst_db")),
                "tol_t_s11_db": run.result.get("tol_t_s11_db"),
                "n_sim": run.result.get("n_sim"),
                "warnings": run.result.get("warnings") or [],
                "variables": run.result.get("variables"),
            }
        if getattr(run, "_last_measure", None):
            snap["last_measure"] = run._last_measure
        return snap

    if action == "asm_stop":
        run = RUNS.get(str(body.get("run_id") or ""))
        if run is None:
            return {"ok": False, "message": "没有这个闭环"}
        run.stop_flag = True
        return {"ok": True, "run_id": run.id, "status": run.status,
                "message": "已请求停止：当前这轮仿真会被强制结束"}

    if action in ("asm_apply", "asm_reset"):
        run = RUNS.get(str(body.get("run_id") or ""))
        if run is None:
            return {"ok": False, "message": "没有这个闭环"}
        names = [v.name for v in run.variables]
        if action == "asm_reset":
            x = [float(v.x0) for v in run.variables]
        else:
            x = run.x_best or run.x_last
            if not x:
                return {"ok": False, "message": "还没有可用的结果"}
        return _write_values(dict(zip(names, x)), run.project, run.design)

    return {"ok": False, "message": f"未知 ASM 动作：{action}"}
