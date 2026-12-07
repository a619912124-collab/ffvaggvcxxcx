"""多端口（内部 lump port）Y 参数 -> N+2 耦合矩阵。

为什么走 Y 参数
---------------
文献共识（见下方参考）：用 S 参数做多项式模型诊断时，每个谐振器的损耗
必须**预先剥离**，且通常假设各腔 Q 相同（Macchiarella 2010 的预失真柯西法
就是干这个）。Y 参数模型直接把损耗写在极点的实部里，所以

    「基于 Y 参数的耦合矩阵提取方法的主要优点是，滤波器诊断之前
     不需要移除损耗效应。」—— Wang & Xu 等

而在 HFSS 里给每个谐振腔加内部 lump port、直接导出 (N+2) 端口 Y 参数，
比「两端口 S → Y → 矢量拟合」还少两步：**不用 VF 拟合，也不用去嵌外部
端口相位**（内部端口就落在腔体上，没有馈线相位加载）。

数学口径（已数值验证到 3e-16）
------------------------------
Cameron 的耦合矩阵模型：``A = G + jΩC + jM``，两端口响应
``S11 = −1 + 2[A⁻¹]_SS``。对照 ``S = (Z_n − I)(Z_n + I)⁻¹`` 可推出
``(z−1)/(z+1) = −1 + 2/z``，所以

    A = Z_n（归一化**阻抗**矩阵）  ⟹  Z_n = Y_n⁻¹

于是  ``M = (Z_n − G − jΩC) / j``，``δ_k = Re(Z_n,kk)``。

关键性质：**Im(Z_n) 对 Ω 是线性的**（Im = Ω·C + M），所以可以用多个频点
做线性回归 —— 斜率给 C、截距给 M，比单频点稳得多；回归残差就是「数据
有多服从耦合矩阵模型」的度量。

几何变量与矩阵条目一一对应
--------------------------
腔尺寸 r_k ↔ 对角元 M_kk（腔频），耦合窗口 r_k,k+1 ↔ M_k,k+1。
这正是空间映射最理想的情形：雅可比 B 接近对角。

参考
----
* Liao, Chang, Lin, IEEE MWCL 17(4):277-279, 2007 — VF + 短路导纳部分分式
* Hu & Wu, IEEE TMTT 62(2):244, 2014 — 复极点/复留数，不均匀 Q
* Wang, Li, Peng, Int. J. RF Microw. CAE 24(6):713 / 25(9):807
* 刘江凡等，《微波学报》2024 — 多端口内部端口 Y 参数 + 主动空间映射
"""
from __future__ import annotations

import math

import numpy as np

__all__ = [
    "normalize_admittance", "coupling_from_ynorm", "coupling_report",
    "coupling_from_ybare", "coupling_report_ybare", "scale_free_matrix",
    "coupling_from_ybare_fv", "rebuild_cavity_block",
]


def normalize_admittance(y_phys, z0: float = 50.0) -> np.ndarray:
    """物理导纳矩阵（S，HFSS 直接给的）-> 归一化导纳 ``Y_n = Z0·Y_phys``。

    口径依据：无损网络的归一化导纳矩阵实部就是 G，而 G 只在源/负载端口
    对角为 1，即端口参考导纳归一化后为 1 —— 物理上就是乘 Z0。
    """
    return np.asarray(y_phys, dtype=complex) * float(z0)


def _fit_linear(omega: np.ndarray, val: np.ndarray,
                w: np.ndarray) -> tuple[float, float, float]:
    """加权最小二乘 val ≈ a + b·Ω，返回 (a, b, 残差 rms)。"""
    om = np.asarray(omega, float)
    v = np.asarray(val, float)
    if w is None:
        w = np.ones_like(om)
    w = np.asarray(w, float)
    sw = float(np.sum(w))
    if sw <= 0.0:
        return float(np.mean(v)), 0.0, float("nan")
    mx = float(np.sum(w * om) / sw)
    my = float(np.sum(w * v) / sw)
    dx = om - mx
    den = float(np.sum(w * dx * dx))
    b = float(np.sum(w * dx * (v - my)) / den) if den > 1e-300 else 0.0
    a = my - b * mx
    res = v - (a + b * om)
    return a, b, float(math.sqrt(np.sum(w * res * res) / sw))


def coupling_from_ynorm(y_n, omega, weights=None, sym: bool = True) -> dict:
    """归一化 (N+2) 端口导纳矩阵 -> 耦合矩阵与各腔损耗。

    参数
    ----
    y_n : (nf, n2, n2) 复数，归一化导纳 ``Y_n = Z0·Y_phys``；节点序
        S, 1..N, L（每个谐振腔一个内部端口，外加源/负载端口）。
    omega : (nf,) 归一化频率 Ω = (f/f0 − f0/f)/FBW。
    weights : (nf,) 可选频点权重。
    sym : 假定互易（Y 对称），把 M 对称化。

    返回
    ----
    dict：
      m        实耦合矩阵（n2×n2）
      m_imag   M 的虚部（理想应为 0；大值说明数据不服从耦合矩阵模型）
      c        电容矩阵（理想：腔对角 = 1，端口对角 = 端口电容，其余 0）
      g        电导矩阵（理想：仅端口对角 = 1）
      delta    各腔归一化损耗 δ_k（长度 N），Q_u = 1/(δ_k·FBW)
      qu       各腔无载 Q
      resid    Im(Z) 线性回归的残差 rms（模型符合度）
      n, n2    腔数 / 矩阵维数
    """
    y = np.asarray(y_n, dtype=complex)
    om = np.asarray(omega, dtype=float).ravel()
    if y.ndim == 2:
        y = y[None, :, :]
    if y.shape[0] != om.size:
        raise ValueError(f"Y 的频点数 {y.shape[0]} 与 Ω 长度 {om.size} 不一致")
    n2 = y.shape[1]
    if n2 < 3:
        raise ValueError("端口数不足：需要源/负载端口 + 至少 1 个腔端口")
    if y.shape[2] != n2:
        raise ValueError("Y 矩阵必须是方阵")
    n = n2 - 2
    w = None if weights is None else np.asarray(weights, float).ravel()
    if w is not None and w.size != om.size:
        raise ValueError("权重长度与 Ω 不一致")

    z = np.linalg.inv(y)                          # Z_n = A = G + jΩC + jM
    # 逐条目拆解（Z 的实部与虚部对 Ω 都是线性的）：
    #   Im(Z) = Ω·C + Re(M)        -> 斜率 = C，截距 = Re(M)
    #   Re(Z) = G − Im(M)          -> 常数项 = G − Im(M)
    # 腔端口理想 G=0，所以 Re(Z) 常数 = −Im(M) = 腔损耗 δ_k；
    # 源/负载端口 G=1，于是 Re(Z) 常数 ≈ 1（可用来检验归一化）。
    # ⚠️ Im(M) 与 G 在 Re(Z) 里是同一个常数项，数学上分不开 —— 只能按
    # 「腔端口 G=0、端口 G=1」这个物理约定来分配。
    m = np.zeros((n2, n2))        # Re(M)
    c = np.zeros((n2, n2))        # C
    re_const = np.zeros((n2, n2))  # G − Im(M)
    resid = np.zeros((n2, n2))
    for i in range(n2):
        for k in range(i, n2):
            a_re, _, _ = _fit_linear(om, np.real(z[:, i, k]), w)
            a_im, b_im, res = _fit_linear(om, np.imag(z[:, i, k]), w)
            re_const[i, k] = re_const[k, i] = a_re
            m[i, k] = m[k, i] = a_im
            c[i, k] = c[k, i] = b_im
            resid[i, k] = resid[k, i] = res
    if sym:
        m = 0.5 * (m + m.T)
        c = 0.5 * (c + c.T)
        re_const = 0.5 * (re_const + re_const.T)

    # 按物理约定分配 G：端口对角 = 1，腔对角 = 0，其余 = 0
    g = np.zeros((n2, n2))
    g[0, 0] = g[-1, -1] = 1.0
    m_imag = g - re_const                 # Im(M) = G − Re(Z) 常数
    # 腔损耗 δ_k = Re(Z_kk) 常数（腔端口 G=0）
    delta = np.array([re_const[i, i] for i in range(1, n2 - 1)], dtype=float)
    return {
        "m": m, "m_imag": m_imag, "c": c, "g": g, "re_const": re_const,
        "delta": delta, "resid": resid,
        "n": int(n), "n2": int(n2),
    }


def coupling_report(res: dict, fbw: float, tol: float = 0.05) -> dict:
    """把 coupling_from_ynorm 的结果整理成带自检的报告。

    自检项（任一不过都要在报告里说清楚，别让脏数据静默通过）：
      * 端口电导 G_SS / G_LL 应为 1
      * 腔对角电容 C_kk 应为 1（斜率不一致说明腔体斜率参数不均匀）
      * 非对角电容应 ≈ 0
      * 腔端口非对角电导应 ≈ 0（有耗网络里它应只在腔对角出现）
    """
    m, c, g, resid = res["m"], res["c"], res["g"], res["resid"]
    re_const = res["re_const"]
    n, n2 = res["n"], res["n2"]
    delta = res["delta"]
    qu = [float(1.0 / (d * fbw)) if d > 1e-12 else None for d in delta]

    warnings = []
    g_ss, g_ll = float(re_const[0, 0]), float(re_const[-1, -1])
    if abs(g_ss - 1.0) > tol or abs(g_ll - 1.0) > tol:
        warnings.append(
            f"端口常数项 G_SS={g_ss:.4f}、G_LL={g_ll:.4f}，理想值为 1。"
            "偏差大说明 Y 参数没按 Z0 归一化，或端口参考面不在腔体上。")
    c_diag = np.array([c[i, i] for i in range(1, n2 - 1)])
    if np.any(np.abs(c_diag - 1.0) > tol):
        warnings.append(
            "腔对角电容 C_kk 偏离 1（%s）：腔体斜率参数不均匀，"
            "Ω 域归一化口径失效，需要逐腔标定。"
            % np.array2string(c_diag, precision=3))
    off = c.copy()
    np.fill_diagonal(off, 0.0)
    if float(np.max(np.abs(off))) > tol:
        warnings.append(
            f"非对角电容最大 {float(np.max(np.abs(off))):.4f}（理想 0）："
            "模型里有 Ω 相关的耦合，耦合矩阵模型不足以描述该数据。")
    rc_off = re_const.copy()
    np.fill_diagonal(rc_off, 0.0)
    if float(np.max(np.abs(rc_off))) > tol:
        warnings.append(
            f"非对角常数项最大 {float(np.max(np.abs(rc_off))):.4f}（理想 0）："
            "有耗网络的损耗应只出现在腔对角，非对角实部意味着端口间有"
            "直接的耗散路径，或内部端口参考面不对。")
    r_max = float(np.max(resid))
    if r_max > tol:
        warnings.append(
            f"Im(Z) 线性回归残差最大 {r_max:.4f}：数据不服从 "
            "Z = G + jΩC + jM 的线性模型（色散 / 高次模 / 端口参考面）。")
    return {
        "ok": True,
        "n": n, "n2": n2,
        "m": m, "c": c, "g": g, "re_const": re_const,
        "delta": [float(d) for d in delta],
        "qu": qu,
        "qu_min": min([q for q in qu if q is not None], default=None),
        "g_ss": g_ss, "g_ll": g_ll,
        "c_diag": [float(v) for v in c_diag],
        "resid_max": r_max,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# 裸网络口径（HFSS 多端口 snp 的真实口径）
# ---------------------------------------------------------------------------
def coupling_from_ybare(y_n, omega, weights=None, sym: bool = True) -> dict:
    """**裸网络**的归一化 (N+2) 端口导纳 -> 耦合矩阵（不做矩阵求逆）。

    为什么不能直接用 ``coupling_from_ynorm``
    -----------------------------------------
    ``coupling_from_ynorm`` 的口径是「``y_n`` = 模型矩阵 A 的逆」，A 里**含**
    源/负载端接电导（R = diag(1,0,…,0,1)）。这只对合成数据成立。

    HFSS 导出的 .sNp 是**裸网络**：S→Y 换算得到的是「其余端口全部短路」时的
    短路导纳，里面**没有**源/负载电阻。所以实测数据满足的是

        A = Y_bare + R          （R_SS = R_LL = 1）
        Y_bare = jΩC + jM       （无损；M_kk → M_kk − jδ_k 时 Re = δ）

    于是正确的提取是**直接对 Y 做线性回归**（不用求逆，数值也更稳）：

        Im(Y) = Ω·C + M     斜率 → C，截距 → M
        Re(Y) = δ           腔对角 = 损耗；端口对角应 ≈ 0（裸网络没有端口电导）

    2026-12-06 实测（Project1.aedt 的 .s10p）：``Re(Z)`` 全矩阵为 1e-17 量级
    （确实无损），而按 ``Z = Y⁻¹`` 口径回归出来的残差高达 398、端口常数项
    0.027（理想 1）—— 因为那条口径把端接电导算进了网络本身。

    Returns
    -------
    dict：m / c / delta / resid / re_const / n / n2
    """
    y = np.asarray(y_n, dtype=complex)
    om = np.asarray(omega, dtype=float).ravel()
    if y.ndim == 2:
        y = y[None, :, :]
    if y.shape[0] != om.size:
        raise ValueError(f"Y 的频点数 {y.shape[0]} 与 Ω 长度 {om.size} 不一致")
    n2 = y.shape[1]
    if n2 < 3:
        raise ValueError("端口数不足：需要源/负载端口 + 至少 1 个腔端口")
    if y.shape[2] != n2:
        raise ValueError("Y 矩阵必须是方阵")
    w = None if weights is None else np.asarray(weights, float).ravel()
    if w is not None and w.size != om.size:
        raise ValueError("权重长度与 Ω 不一致")

    m = np.zeros((n2, n2))          # Re(M)：Im(Y) 的截距
    c = np.zeros((n2, n2))          # C：Im(Y) 的斜率
    re_const = np.zeros((n2, n2))   # Re(Y) 的常数项（腔对角 = δ）
    resid = np.zeros((n2, n2))      # Im(Y) 线性回归残差
    for i in range(n2):
        for k in range(i, n2):
            a_im, b_im, res = _fit_linear(om, np.imag(y[:, i, k]), w)
            a_re, _b_re, _ = _fit_linear(om, np.real(y[:, i, k]), w)
            m[i, k] = m[k, i] = a_im
            c[i, k] = c[k, i] = b_im
            re_const[i, k] = re_const[k, i] = a_re
            resid[i, k] = resid[k, i] = res
    if sym:
        m = 0.5 * (m + m.T)
        c = 0.5 * (c + c.T)
        re_const = 0.5 * (re_const + re_const.T)

    delta = np.array([re_const[i, i] for i in range(1, n2 - 1)], dtype=float)
    return {
        "m": m, "c": c, "re_const": re_const, "resid": resid,
        "delta": delta, "n": int(n2 - 2), "n2": int(n2),
    }


def scale_free_matrix(m, c, eps: float = 1e-9):
    """按 ``sqrt(C_ii·C_kk)`` 归一化 —— 端口与腔的耦合系数未知时的标准做法。

    内部 lump port 不一定「正好跨在腔模上」：实测中间几个腔的 C_kk ≈ 0.16~0.26
    而不是 1，说明端口与腔模之间还有耦合系数 κ_k（C_kk = κ_k²）。此时

        M'_ik = M_ik / sqrt(C_ii·C_kk)

    才是**与端口耦合系数无关**的归一化耦合量；腔的谐振点 Ω_k = −M_kk/C_kk
    同样与 κ 无关。端口行/列（C_SS≈0）无法归一化，返回 NaN 提醒调用方。
    """
    m = np.asarray(m, float)
    c = np.asarray(c, float)
    d = np.sqrt(np.maximum(np.diag(c), 0.0))
    out = np.full_like(m, np.nan)
    n2 = m.shape[0]
    for i in range(n2):
        for k in range(n2):
            den = d[i] * d[k]
            if den > eps:
                out[i, k] = m[i, k] / den
    return out


def coupling_report_ybare(res: dict, fbw: float, tol: float = 0.05) -> dict:
    """``coupling_from_ybare`` 结果的自检报告（裸网络口径）。

    自检项与 ``coupling_report`` 不同 —— 这里的端口对角**应该 ≈ 0**：
    * 端口常数项 Re(Y_SS)/Re(Y_LL) ≈ 0（裸网络没有端接电导；非 0 说明
      端口参考面不在腔体上，或导入了端接阻抗）
    * 腔对角电容 C_kk ≈ 1（不等说明端口与腔模之间有耦合系数 κ，或 Ω 归一化
      用的 f0/带宽不对）
    * 非对角电容 ≈ 0（有 Ω 相关的耦合 = 色散，模型不足以描述）
    * 残差小（Im(Y) 对 Ω 不线性 = 高次模 / 端口参考面 / 馈线效应）
    """
    m, c, resid, re_const = res["m"], res["c"], res["resid"], res["re_const"]
    n, n2 = res["n"], res["n2"]
    delta = res["delta"]
    qu = [float(1.0 / (d * fbw)) if d > 1e-12 else None for d in delta]

    warnings = []
    r_ss, r_ll = float(re_const[0, 0]), float(re_const[-1, -1])
    if abs(r_ss) > tol or abs(r_ll) > tol:
        warnings.append(
            f"端口常数项 Re(Y_SS)={r_ss:.4f}、Re(Y_LL)={r_ll:.4f}，裸网络"
            "理想值为 0。非 0 说明端口参考面不在腔体上（馈线/相位未去嵌），"
            "或 snp 里混入了端接阻抗。")
    c_diag = np.array([c[i, i] for i in range(1, n2 - 1)])
    if np.any(np.abs(c_diag - 1.0) > tol):
        warnings.append(
            "腔对角电容 C_kk 偏离 1（%s）：端口与腔模之间有耦合系数 κ_k"
            "（C_kk=κ_k²），或 Ω 归一化用的 f0/带宽不准。"
            "此时应看 scale_free 归一化后的 M' 与 Ω_k = −M_kk/C_kk。"
            % np.array2string(c_diag, precision=3))
    off = c.copy()
    np.fill_diagonal(off, 0.0)
    if float(np.max(np.abs(off))) > tol:
        warnings.append(
            f"非对角电容最大 {float(np.max(np.abs(off))):.4f}（理想 0）："
            "存在 Ω 相关的耦合（色散/馈线），耦合矩阵模型不足以描述该数据。")
    r_max = float(np.max(resid))
    if r_max > tol:
        warnings.append(
            f"Im(Y) 线性回归残差最大 {r_max:.4f}：数据不服从 Y = jΩC + jM。"
            "逐腔残差见 resid_diag —— 残差大的腔/端口受馈线或端口位置影响，"
            "其条目不可信。")
    return {
        "ok": True,
        "n": n, "n2": n2,
        "m": m, "c": c, "re_const": re_const,
        "m_scale_free": scale_free_matrix(m, c),
        "delta": [float(d) for d in delta],
        "qu": qu,
        "qu_min": min([q for q in qu if q is not None], default=None),
        "re_ss": r_ss, "re_ll": r_ll,
        "c_diag": [float(v) for v in c_diag],
        "resid_max": r_max,
        "resid_diag": [float(resid[i, i]) for i in range(n2)],
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# 频率相关口径 —— 刘江凡等《微波学报》2024 式 (1)(2)(3)
# ---------------------------------------------------------------------------
#: 论文式 (3) 在 Ω 域的等价形式（已核对）：
#:   Ω(f) = (f0/Δf)·(f/f0 − f0/f)  ⟹  dΩ/df = (1 + f0²/f²)/Δf
#:   b_i(f) = (Δf/(1 + f0²/f²))·∂B_i/∂f = ∂B_i/∂Ω
#: 也就是说「论文的等效电容斜率」就是 **Im(Y_ii) 对 Ω 的局部斜率**。
#: 与 ``coupling_from_ybare`` 的区别只有一条：那边是全窗口**常数**斜率
#: （线性回归），这边是**逐频点**斜率。内部 lump port 与腔模之间的耦合系数
#: κ_i(f) 随频率变化时，常数斜率会把 κ 的变化摊进 M 里；逐频点斜率能逐点约掉。
def _local_slope(om: np.ndarray, val: np.ndarray, half_window: float,
                 min_pts: int = 5) -> np.ndarray:
    """逐频点的局部斜率 dval/dΩ（窗口内最小二乘，不做平滑假设）。"""
    om = np.asarray(om, float)
    val = np.asarray(val, float)
    nf = om.size
    out = np.full(nf, np.nan)
    for k in range(nf):
        m = np.abs(om - om[k]) <= float(half_window)
        if np.count_nonzero(m) < min_pts:
            order = np.argsort(np.abs(om - om[k]))[:max(int(min_pts), 3)]
            m = np.zeros(nf, bool)
            m[order] = True
        _a, b, _r = _fit_linear(om[m], val[m], None)
        out[k] = b
    return out


def coupling_from_ybare_fv(y, omega, *, half_window: float = 0.05,
                           min_pts: int = 5, sym: bool = True) -> dict:
    """**频率相关**的裸网络导纳 -> 归一化耦合矩阵（论文式 1/2/3）。

    参数
    ----
    y : (nf, n, n) 复数 —— **腔块**裸导纳（已按参考阻抗端接消掉外部端口，
        与 ``coupling_from_ybare`` 同口径）。归一化与否无所谓：b、M 都是比值。
    omega : (nf,) 归一化频率 Ω。
    half_window : 局部斜率的窗口半宽（Ω 单位）。
    sym : 互易假设，矩阵对称化。

    公式
    ----
    ``b_i(f) = ∂Im(Y_ii)/∂Ω``（局部斜率，式 3）
    ``M_ii(f) = Im(Y_ii)/b_i(f) − Ω``（式 1）
    ``M_ij(f) = Im(Y_ij)/sqrt(b_i(f)·b_j(f))``（式 2）

    返回
    ----
    dict：
      m        带内平均的归一化耦合矩阵（对角 = −Ω_k，即 x_c 口径）
      m_f      (nf, n, n) 逐频点 M
      b        (n,) 带内平均 b_i
      b_f      (nf, n) 逐频点 b_i
      m_std    (n, n) M 在带内的标准差 —— **模型是否够用的直接度量**
      re_const (n, n) 带内平均 Re(Y)（腔对角 = 外部负载电导 + 损耗）
      resid    (n, n) 「常数 M + 逐频点 b」模型与实测 Y 的 rms 残差
      resid_max
      n, n2, half_window, warnings
    """
    y = np.asarray(y, dtype=complex)
    om = np.asarray(omega, dtype=float).ravel()
    if y.ndim == 2:
        y = y[None, :, :]
    if y.shape[0] != om.size:
        raise ValueError(f"Y 的频点数 {y.shape[0]} 与 Ω 长度 {om.size} 不一致")
    n = int(y.shape[1])
    if y.shape[2] != n:
        raise ValueError("Y 矩阵必须是方阵")
    if n < 1:
        raise ValueError("腔块不能为空")
    nf = om.size

    b_f = np.empty((nf, n))
    for i in range(n):
        b_f[:, i] = _local_slope(om, np.imag(y[:, i, i]), half_window, min_pts)

    im = np.imag(y)
    m_f = np.full((nf, n, n), np.nan)
    with np.errstate(all="ignore"):
        for i in range(n):
            for k in range(n):
                den = np.sqrt(b_f[:, i] * b_f[:, k])
                v = im[:, i, k] / den
                if i == k:
                    v = v - om                       # 式 (1)
                m_f[:, i, k] = v
    if sym:
        m_f = 0.5 * (m_f + np.swapaxes(m_f, 1, 2))

    with np.errstate(all="ignore"):
        m = np.nanmean(m_f, axis=0)
        b = np.nanmean(b_f, axis=0)
        m_std = np.nanstd(m_f, axis=0)
    re_const = np.mean(np.real(y), axis=0)

    # 「常数 M + 逐频点 b」模型与实测的差 —— 论文图 2 的验收就是这个量
    model = np.empty_like(y)
    with np.errstate(all="ignore"):
        for i in range(n):
            for k in range(n):
                if i == k:
                    model[:, i, k] = 1j * b_f[:, i] * (om + m[i, i]) \
                        + re_const[i, i]
                else:
                    den = np.sqrt(b_f[:, i] * b_f[:, k])
                    model[:, i, k] = 1j * m[i, k] * den + re_const[i, k]
    resid = np.sqrt(np.mean(np.abs(y - model) ** 2, axis=0))
    resid_max = float(np.nanmax(resid))
    warnings: list[str] = []
    bad = np.where(~(b_f > 0).all(axis=0))[0]
    if bad.size:
        warnings.append(
            "腔 %s 的局部斜率 b_i(f) 出现非正值：端口参考面/馈线效应，"
            "这些腔的条目不可信。" % ", ".join(str(int(v) + 1) for v in bad))
    if not np.all(np.isfinite(m)):
        warnings.append("M 矩阵含 NaN：局部斜率过零点，无法归一化。")
    return {
        "m": m, "m_f": m_f, "b": b, "b_f": b_f, "m_std": m_std,
        "re_const": re_const, "resid": resid, "resid_max": resid_max,
        "model": model, "half_window": float(half_window),
        "n": n, "n2": n,
        "warnings": warnings,
    }


def rebuild_cavity_block(y_cav_model, y_full, ext=(0, -1),
                         mode: str = "term") -> np.ndarray:
    """把**模型**腔块接回实测外部端口块，得到完整 (nf, n2, n2) 归一化导纳。

    口径（与 ``hfss.reduce_external`` 互逆）
    ----------------------------------------
    ``reduce_external`` 做的是 ``Y_cav = Y_cc − Y_ce(Y_ee + I)⁻¹Y_ec``
    （外部端口按参考阻抗端接）。所以要把模型腔块换回去：

        ``Y_cc_model = Y_cav_model + Y_ce(Y_ee + I)⁻¹Y_ec``

    **修正项全部取实测**（馈线、色散都原样保留），只有腔块是模型 —— 于是
    「重建响应 vs 真实响应」的差就完全来自腔块模型本身，不受外部端口口径
    污染。这是判断「模型形式够不够」的判决性实验。
    """
    y = np.asarray(y_full, dtype=complex)
    m = np.asarray(y_cav_model, dtype=complex)
    n2 = y.shape[-1]
    ext = [e if e >= 0 else n2 + e for e in ext]
    cav = [i for i in range(n2) if i not in ext]
    if m.shape[-1] != len(cav):
        raise ValueError(f"模型腔块维数 {m.shape[-1]} 与腔数 {len(cav)} 不一致")
    yee = y[:, ext, :][:, :, ext]
    yce = y[:, cav, :][:, :, ext]
    yec = y[:, ext, :][:, :, cav]
    add = np.eye(len(ext), dtype=complex) if mode == "term" \
        else np.zeros((len(ext), len(ext)), dtype=complex)
    out = y.copy()
    for i in range(y.shape[0]):
        corr = yce[i] @ np.linalg.inv(yee[i] + add) @ yec[i]
        out[i][np.ix_(cav, cav)] = m[i] + corr
    return out


def response_from_ynorm(y_full, ext=(0, -1)) -> tuple:
    """完整 (N+2) 端口归一化导纳 -> 外部两端口 (S11, S21)。

    口径：``A = Y + R``（R 只在源/负载对角为 1），``S11 = −1 + 2[A⁻¹]_SS``、
    ``S21 = 2[A⁻¹]_LS``。等价于「腔端口全部开路、外部端口按参考阻抗端接」
    —— 与 ``circuit.terminate(gamma_t=None)`` 逐位一致（已数值核对）。
    """
    y = np.asarray(y_full, dtype=complex)
    n2 = y.shape[-1]
    ext = [e if e >= 0 else n2 + e for e in ext]
    nf = y.shape[0]
    a = y.copy()
    for e in ext:
        a[:, e, e] += 1.0
    ap = np.linalg.inv(a)
    s = ext[0]
    l = ext[-1]
    s11 = -1.0 + 2.0 * ap[:, s, s]
    s21 = 2.0 * ap[:, l, s]
    return s11, s21


