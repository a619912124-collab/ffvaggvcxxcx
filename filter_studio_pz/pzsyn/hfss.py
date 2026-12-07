"""HFSS 联动：把 8 腔模型的 10 端口 Y 参数接进 ASM 闭环。

口径（全部来自 Project1.aedt 实测，不是猜的）
--------------------------------------------
端口编号与角色
    1, 2      Wave Port（外部 in1 / in2），Zpi 特征阻抗
    3 .. 10   Lumped Port（8 个腔的内部端口），Impedance = 50 ohm

腔的空间排布（XY 平面，间距 8.5 mm）
        x=4        x=12.5
    y=29    r8         r7
    y=20.5  r5         r6
    y=12.5  r4         r3
    y=4     r1         r2

折叠主线（矩阵节点 0 = 源，1..8 = 腔，9 = 负载）
    in1 → r1 → r2 → r3 → r4 → r5 → r6 → r7 → r8 → in2

耦合窗口 ↔ 矩阵条目
    in1   ↔ M[0,1]      in2    ↔ M[8,9]
    r1r2  ↔ M[1,2]      r2r3h  ↔ M[2,3]   （r2r3 已弃用，见下）
    r3r4  ↔ M[3,4]      r4r5   ↔ M[4,5]
    r5r6  ↔ M[5,6]      r6r7   ↔ M[6,7]
    r7r8  ↔ M[7,8]
    r1r4  ↔ M[1,4]      ← 交叉耦合，**可优化**
    r1r3  ↔ M[1,3]      ← 交叉耦合，**可优化**（2026-12-06 用户已在 HFSS 里
                          把 1-3 窗口参数化成 r1r3；此前几何写死 0.8 mm，
                          实测 M[1,3]=+0.061 而目标要 −0.046，**符号反**，
                          是两个传输零点出不来的直接原因）

零点机制：1-3 与 1-4 两条旁路共享节点 1 ⟹ CQ（四重线），产生一高一低
两个传输零点。

变量单位
    r1..r8 / r1r2.. / r1r4 / in1 / in2 : mm（MoveFaces 的 OffsetDistance，
        可正可负 —— 正值表示把面沿法向外推）
    r2r3h  : mm（2-3 耦合窗口，**2026-12-06 起由它驱动**；旧的 r2r3 已弃用）
    r2r3   : mm（已弃用，模型不再读它 —— 留在 FIXED_VARS 里只是别让它被自动绑定）
    probe_z: ohm（1e6，未在任何几何操作里引用）

Y 参数归一化
    外部波端口按 Zpi、内部集总端口按 50 ohm —— 参考阻抗不一致，
    必须逐端口用各自的 Z0 做 Y_n = Z0 · Y_phys，否则 Z_n = Y_n⁻¹ 的端口
    对角不会是 1（ymodule 会报警）。
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import numpy as np

# --------------------------------------------------------------------------
# 端口 → 矩阵节点
# --------------------------------------------------------------------------
N_CAVITY = 8
N2 = N_CAVITY + 2                      # N+2 = 10
PORT_SRC = 1                           # HFSS 端口 1 = 源
PORT_LOAD = 2                          # HFSS 端口 2 = 负载
PORT_CAVITY0 = 3                       # HFSS 端口 3 = 腔 1

# HFSS 端口号 -> 矩阵节点（0=源, 1..8=腔, 9=负载）
PORT_TO_NODE = {1: 0, 2: N2 - 1}
for _k in range(N_CAVITY):
    PORT_TO_NODE[PORT_CAVITY0 + _k] = 1 + _k

# 端口类型（决定归一化用哪个 Z0）
PORT_KIND = {1: "wave", 2: "wave"}
for _k in range(N_CAVITY):
    PORT_KIND[PORT_CAVITY0 + _k] = "lumped"

DEFAULT_Z0_LUMPED = 50.0

# --------------------------------------------------------------------------
# 几何变量 ↔ 矩阵条目
# --------------------------------------------------------------------------
#: 可优化的几何变量 -> 矩阵条目 (i, k)
VAR_TO_ENTRY = {
    "in1": (0, 1),
    "r1r2": (1, 2),
    "r2r3h": (2, 3),        # 2026-12-06 起 2-3 窗口由 r2r3h 驱动（旧 r2r3 弃用）
    "r3r4": (3, 4),
    "r4r5": (4, 5),
    "r5r6": (5, 6),
    "r6r7": (6, 7),
    "r7r8": (7, 8),
    "in2": (8, 9),
    "r1r4": (1, 4),          # 交叉耦合（CQ 的第二条旁路）
    "r1r3": (1, 3),          # 交叉耦合（CQ 的第一条旁路，2026-12-06 起可调）
}
#: 腔调谐变量 -> 矩阵对角 (k, k)
CAVITY_VARS = [f"r{k}" for k in range(1, N_CAVITY + 1)]
CAVITY_ENTRY = {f"r{k}": (k, k) for k in range(1, N_CAVITY + 1)}

#: 按矩阵节点序排列的 HFSS 端口号：S(1), 腔1..腔8(3..10), L(2)
#: snp 的端口顺序是 1,2,3..10，而耦合矩阵要求 S,1..N,L —— 必须重排，
#: 否则源/负载会落到矩阵中间，提取出来的 M 全是错的。
NODE_ORDER = ([PORT_SRC] + [PORT_CAVITY0 + k for k in range(N_CAVITY)]
              + [PORT_LOAD])

#: 变量角色说明（GUI 绑定表用）
ROLE_CN = {
    "cavity": "腔频（谐振器调谐）",
    "coupling": "主线耦合窗口",
    "tap": "端口抽头（外部 Q）",
    "cross": "交叉耦合（CQ 第二条旁路）",
    "fixed": "固定，不参与优化",
    "raw": "未映射",
}


def resolve_var_map(variables=None) -> tuple[dict, tuple]:
    """按设计里**实际存在**的变量给出 ``(VAR_TO_ENTRY, FIXED_VARS)``。

    2-3 窗口在不同工程里驱动量不一样：``Project1`` 自 2026-12-06 起用
    ``r2r3h``；但 ``Project1_probe`` 这类老工程里**只有** ``r2r3``，而且它
    确实驱动窗口（2026-12-07 实测 ``r2r3 = +4.8645 mm``，设计里没有
    ``r2r3h``）。写死成 ``r2r3h`` 会让 m23 在这类工程里**无变量可绑** ——
    绑定表把 ``r2r3`` 标成「已弃用别绑」，ASM 只能跳过 m23，或者按
    ``r2r3h`` 写进去撞不存在变量名（现在会 KeyError 拒掉）。
    """
    names = {str(k) for k in (variables or {})}
    v2e = dict(VAR_TO_ENTRY)
    fixed = tuple(FIXED_VARS)
    if "r2r3h" not in names and "r2r3" in names:
        v2e.pop("r2r3h", None)
        v2e["r2r3"] = (2, 3)
        fixed = tuple(x for x in fixed if x != "r2r3")
    return v2e, fixed


def var_role(name: str, v2e: dict | None = None,
             fixed: tuple | None = None) -> tuple[str, tuple | None]:
    """变量名 -> (角色, 矩阵条目)。角色取自 ROLE_CN。

    ``v2e`` / ``fixed`` 缺省用静态表；传 ``resolve_var_map(variables)`` 的
    结果即可按设计里实际存在的变量判定。
    """
    v2e = VAR_TO_ENTRY if v2e is None else v2e
    fixed = FIXED_VARS if fixed is None else fixed
    if name in CAVITY_ENTRY:
        return "cavity", CAVITY_ENTRY[name]
    if name in v2e:
        i, k = v2e[name]
        if i == 0 or k == N2 - 1:
            return "tap", (i, k)
        if abs(i - k) > 1:
            return "cross", (i, k)
        return "coupling", (i, k)
    if name in fixed:
        return "fixed", None
    return "raw", None


def reorder_to_nodes(arr: np.ndarray, order=None) -> np.ndarray:
    """(nf, N, N) 按 NODE_ORDER 重排端口（1 起算的端口号）。"""
    order = list(order or NODE_ORDER)
    idx = [int(p) - 1 for p in order]
    return np.asarray(arr)[:, idx, :][:, :, idx]


def snp_to_ynorm(path: str, z0=None, n_ports: int | None = None,
                 order=None):
    """读 .sNp → 归一化导纳 Y_n（节点序 S,1..N,L）。

    Parameters
    ----------
    z0 : None / 标量 / (N,) —— 逐端口参考阻抗。None = 用文件选项行声明的 R。
        ⚠️ HFSS 导出的 .s10p 注释里写着 ``Data is not renormalized``，选项行
        是 ``R 49.974260``；外部波端口按 Zpi 定义、内部 lump port 是 50 Ω，
        真正精确的逐端口 Z0 要从 boundary props 读（见 ``port_z0``）。

    Returns
    -------
    (f_hz, y_n, ref_z0)
    """
    from .snp import read_snp, s_to_y as _s2y, normalize_admittance as _norm

    f, s, ref = read_snp(path, n_ports=n_ports)
    n = s.shape[-1]
    z = np.full(n, float(ref) if z0 is None else float(z0)) \
        if np.isscalar(z0) or z0 is None else np.asarray(z0, float).ravel()
    y_phys = _s2y(s, z)
    y_n = _norm(y_phys, z)
    return f, reorder_to_nodes(y_n, order), float(ref)


#: 固定不变的变量（不参与优化）。``r2r3`` 自 2026-12-06 起被 ``r2r3h`` 取代，
#: 模型不再读它 —— 放这里是为了别让自动绑定/映射把它当成 2-3 窗口的可调量。
FIXED_VARS = ("r2r3", "probe_z")

#: 不优化的交叉耦合条目。**2026-12-06 起为空** —— 1-3 窗口已参数化成 r1r3
#: 并进了 ``VAR_TO_ENTRY``。留这个常量是为了「以后还有写死的窗口」时不用改结构。
FROZEN_ENTRIES = ()

#: ASM 默认优化的条目顺序（腔对角 + 主线 + 交叉），与变量顺序一一对应
DEFAULT_ENTRIES = tuple(
    [(k, k) for k in range(1, N_CAVITY + 1)] + list(VAR_TO_ENTRY.values())
)


def entry_to_var(i: int, k: int, v2e: dict | None = None) -> str | None:
    """矩阵条目 -> 几何变量名（反查）。``v2e`` 见 :func:`resolve_var_map`。"""
    for name, e in (VAR_TO_ENTRY if v2e is None else v2e).items():
        if e == (i, k):
            return name
    if i == k and 1 <= i <= N_CAVITY:
        return CAVITY_VARS[i - 1]
    return None


# --------------------------------------------------------------------------
# S 参数 <-> Y 参数
# --------------------------------------------------------------------------
def s_to_y(s: np.ndarray, z0: np.ndarray) -> np.ndarray:
    """S -> Y（逐端口参考阻抗）。

    Y = diag(1/sqrt(z0)) · (I - S) · (I + S)^-1 · diag(1/sqrt(z0))

    Parameters
    ----------
    s : (nf, np, np) complex
    z0 : (np,) 实参考阻抗（每端口一个）

    Returns
    -------
    (nf, np, np) complex  物理导纳（Siemens）
    """
    s = np.asarray(s, complex)
    z0 = np.asarray(z0, float).ravel()
    np_ = s.shape[-1]
    if z0.size != np_:
        raise ValueError(f"z0 长度 {z0.size} 与端口数 {np_} 不符")
    d = 1.0 / np.sqrt(z0)
    eye = np.eye(np_, dtype=complex)
    out = np.empty_like(s)
    for n in range(s.shape[0]):
        a = eye + s[n]
        b = eye - s[n]
        out[n] = (d[:, None] * np.linalg.solve(a.T, b.T).T) * d[None, :]
    return out


def normalize_admittance(y_phys: np.ndarray, z0: np.ndarray) -> np.ndarray:
    """物理导纳 -> 归一化导纳 Y_n = Z0 · Y_phys（逐端口 Z0）。"""
    y = np.asarray(y_phys, complex)
    z0 = np.asarray(z0, float).ravel()
    d = np.sqrt(z0)
    return y * d[None, :, None] * d[None, None, :]


# --------------------------------------------------------------------------
# Y 参数读取
# --------------------------------------------------------------------------
def read_y_matrix(hfss, setup_sweep: str = "Setup1 : Sweep",
                  np_ports: int = N2, category: str = "Modal Solution Data"):
    """从 HFSS 读全部 np×np 的 Y 参数。

    Returns
    -------
    (f_hz, y_phys, missing)
        y_phys : (nf, np, np) complex，物理导纳（Siemens）
        missing: 读不到的条目列表（正常应为空）
    """
    freqs = None
    y = np.zeros((0, np_ports, np_ports), complex)
    missing = []
    for i in range(1, np_ports + 1):
        for k in range(1, np_ports + 1):
            expr = f"Y({i},{k})"
            try:
                sd = hfss.post.get_solution_data(
                    expressions=expr, setup_sweep_name=setup_sweep,
                    report_category=category)
                if sd is None or sd is False:
                    missing.append(expr)
                    continue
                f = np.array(sd.primary_sweep_values, float)
                v = np.array(sd.data_real(expr), float) + \
                    1j * np.array(sd.data_imag(expr), float)
                if freqs is None:
                    freqs = f
                    y = np.zeros((f.size, np_ports, np_ports), complex)
                elif f.size != freqs.size:
                    missing.append(f"{expr}(size {f.size}!={freqs.size})")
                    continue
                y[:, i - 1, k - 1] = v
            except Exception as exc:                              # noqa: BLE001
                missing.append(f"{expr}: {type(exc).__name__}")
    if freqs is None:
        raise RuntimeError("HFSS 没有可用的扫频结果（先跑一次 Setup1 : Sweep）")
    return freqs, y, missing


def port_z0(hfss, np_ports: int = N2) -> np.ndarray:
    """逐端口读参考阻抗；集总端口读 Impedance，波端口读不到时回退 50。

    波端口用 Zpi（功率-电压）定义，HFSS 不把数值写进 boundary props，
    只能回退到经验值 50 —— 若与实际不符，``coupling_report`` 会在端口
    电导上报警（理想值 1），不会静默出错。
    """
    z0 = np.full(np_ports, DEFAULT_Z0_LUMPED, float)
    try:
        bl = list(hfss.boundaries)
    except Exception:                                              # noqa: BLE001
        return z0
    for idx, b in enumerate(bl[:np_ports], 1):
        kind = PORT_KIND.get(idx)
        if kind != "lumped":
            continue
        try:
            props = getattr(b, "props", {}) or {}
            imp = props.get("Impedance")
            if imp:
                z0[idx - 1] = _parse_ohm(str(imp))
        except Exception:                                          # noqa: BLE001
            pass
    return z0


def _parse_ohm(text: str) -> float:
    t = text.strip().lower().replace(" ", "")
    for unit, k in (("kohm", 1e3), ("mohm", 1e-3), ("ohm", 1.0)):
        if t.endswith(unit):
            try:
                return float(t[: -len(unit)]) * k
            except ValueError:
                break
    try:
        return float(t)
    except ValueError:
        return DEFAULT_Z0_LUMPED


# --------------------------------------------------------------------------
# 仿真器（实现 asm.Simulator 协议）
# --------------------------------------------------------------------------
@dataclass
class HFSSYFilter:
    """HFSS 8 腔模型 -> ``(y_n, omega)``，给 ``asm.run_asm`` 用。

    Parameters
    ----------
    driver : 已 connect 的 HFSSDriver
    f0_hz, bw_hz : 目标的中心频率与带宽，用于把频率轴换算成 Ω
    var_names : 优化变量名（顺序即 x_f 的顺序）
    z0 : 逐端口参考阻抗；None 则运行时从 HFSS 读
    """

    driver: object
    f0_hz: float
    bw_hz: float
    var_names: list = field(default_factory=list)
    z0: np.ndarray | None = None
    setup: str = "Setup1"
    sweep: str = "Sweep"
    setup_sweep: str = "Setup1 : Sweep"
    work_dir: str | None = None        # snp 落地目录；None = 当前工作目录
    last_snp: str | None = None        # 最近一轮导出的 snp 路径
    n_sim: int = 0

    def __post_init__(self):
        if not self.var_names:
            self.var_names = default_var_names()
        self._base = None
        self._x_base = None

    # -- 变量读写 ------------------------------------------------------
    def read_base(self) -> dict:
        """读当前设计里的变量值（作为 x_f 的基准）。"""
        self._base = self.driver.get_variables()
        return self._base

    def x_from_base(self, var_names=None) -> np.ndarray:
        names = var_names or self.var_names
        if self._base is None:
            self.read_base()
        out = []
        for nm in names:
            v = self._base.get(nm)
            out.append(float(v["value"]) if isinstance(v, dict) else float(v))
        return np.array(out, float)

    # -- 仿真 ----------------------------------------------------------
    def __call__(self, x_f):
        """设变量 → 求解 → 导出 snp → 读回归一化导纳 → 返回 (y_n, omega)。

        为什么走 snp 而不是 ``post.get_solution_data("Y(i,k)")``：gRPC 会话下
        ``osolution`` 整体不可用（实测），而 ``export_touchstone`` 是 v3 已经
        跑通的路径。代价是每轮多一次磁盘往返（实测 0.5 s）。
        """
        from .poly import f_to_omega

        values = {nm: float(v) for nm, v in zip(self.var_names,
                                                np.asarray(x_f, float))}
        out = os.path.join(self.work_dir or os.getcwd(),
                           f"_pz_round{self.n_sim:03d}.s{N2}p")
        ok, msg, path = self.driver.simulate(values, out,
                                             setup=self.setup,
                                             sweep=self.sweep)
        if not ok:
            raise RuntimeError(f"HFSS 求解/导出失败：{msg}")
        f, y_n, _ref = snp_to_ynorm(path, z0=self.z0)
        self.last_snp = path
        self.n_sim += 1
        omega = f_to_omega(f, self.f0_hz, self.bw_hz / self.f0_hz)
        return y_n, omega

    def apply(self, x_f):
        """把最终几何写回 HFSS（不求解）。"""
        values = {nm: float(v) for nm, v in zip(self.var_names,
                                                np.asarray(x_f, float))}
        return self.driver.set_variables(values)


def default_var_names(entries=DEFAULT_ENTRIES) -> list:
    """按 DEFAULT_ENTRIES 的顺序给出对应的几何变量名。"""
    names = []
    for i, k in entries:
        nm = entry_to_var(i, k)
        if nm is None:
            raise ValueError(f"条目 ({i},{k}) 没有对应的几何变量")
        names.append(nm)
    return names


# --------------------------------------------------------------------------
# snp -> 耦合矩阵（多端口 Y 参数提取）
# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
# snp -> 耦合矩阵（多端口 Y 参数提取）
# --------------------------------------------------------------------------
def reduce_external(y_n: np.ndarray, ext=(0, -1), mode: str = "term") -> np.ndarray:
    """把外部端口从 (nf, n2, n2) 归一化导纳里消掉，返回腔块 (nf, n, n)。

    为什么要做这一步（实测结论，2026-12-06）
    ----------------------------------------
    Y 的定义是「其余端口全部**短路**」。理想模型里外部端口节点没有自导纳
    （Y_SS = 0），短路它对腔 1 没有影响；但**物理结构**里外部端口经过一段
    馈线才到耦合孔，短路被馈线变换成一个随频率剧烈变化的电抗并到腔 1 上，
    于是腔 1/腔 8 的对角元被污染：

        短路（原始 Y 的腔子块）：残差 4~159，C_11 = −6.3、C_88 = −9.9
        按参考阻抗端接（Schur）：残差 0.003~0.011，C_kk = 0.16~0.26（8 腔均匀）

    端接口径的推导：外部端口接参考阻抗 ⟹ 在模型里就是加回端接电导
    ``Y_ee + I``（I = 单位阵），腔块 = ``Y_cc − Y_ce (Y_ee + I)⁻¹ Y_ec``。
    * 数值上安全：无损网络 Y_ee 纯虚，``Y_ee + I`` 永不奇异（``Y_ee = −1``
      不可能）；开路口径（``Y_ee⁻¹``）在馈线约 λ/4 时会爆。
    * 物理上：腔 1 的对角元多出一个**实电导** ``M_S1²``（外部负载），
      正好就是端口抽头强度的量度 —— 外部 Q 从这里读。

    mode : "term"（默认，外部按参考阻抗端接）| "bare"（短路，原始腔子块）
           | "open"（开路，仅供对照）
    """
    y = np.asarray(y_n, dtype=complex)
    n2 = y.shape[-1]
    ext = [e if e >= 0 else n2 + e for e in ext]
    cav = [i for i in range(n2) if i not in ext]
    if mode == "bare":
        return y[:, cav, :][:, :, cav]
    ycc = y[:, cav, :][:, :, cav]
    yce = y[:, cav, :][:, :, ext]
    yec = y[:, ext, :][:, :, cav]
    yee = y[:, ext, :][:, :, ext]
    ne = len(ext)
    add = np.eye(ne, dtype=complex) if mode == "term" \
        else np.zeros((ne, ne), dtype=complex)
    out = np.empty_like(ycc)
    for i in range(y.shape[0]):
        out[i] = ycc[i] - yce[i] @ np.linalg.inv(yee[i] + add) @ yec[i]
    return out


def matrix_from_snp(path: str, f0_hz: float, bw_hz: float,
                    z0=None, n_ports: int | None = None,
                    span: float = 2.0, tol: float = 0.05,
                    resid_tol: float = 0.2, mode: str = "term") -> dict:
    """读 .sNp → 腔块归一化导纳 → 耦合矩阵 + 逐腔 Q + 物理量。

    口径
    ----
    1. snp → 逐端口归一化 ``Y_n = sqrt(Z0)·Y_phys·sqrt(Z0)``，端口重排成
       节点序 S, 1..N, L；
    2. 外部端口按参考阻抗端接消掉（``reduce_external``，实测这才是干净口径）；
    3. 对腔块做线性回归：``Im(Y) = Ω·C + M``（斜率 C、截距 M），
       ``Re(Y)`` 常数项给外部负载电导 ``M_S1²`` / ``M_LN²``；
    4. 内部 lump port 与腔模之间还有耦合系数 κ_k（实测 C_kk ≈ 0.16~0.26
       而不是 1），所以报告里给**与 κ 无关**的量：

       * 腔谐振：``Ω_k = −M_kk/C_kk`` → ``f_k``（短路自然频率）
       * 腔间耦合：``M'_ik = M_ik/sqrt(C_ii·C_kk)`` → ``BW_ik = M'_ik·BW``
       * 端口抽头：``|M_S1| = sqrt(Re(Y_11)/C_11)``（只有模长，符号不定），
         ``Qe = 1/(FBW·M_S1²)``

    Parameters
    ----------
    span : 只用 |Ω| ≤ span 的频点回归（宽带里色散会破坏线性性）。
    resid_tol : 单条目残差超过它就标 ``reliable=False``。

    Returns
    -------
    dict（全部 JSON 可序列化）
    """
    from .poly import f_to_omega, omega_to_f_scalar
    from .ymatrix import coupling_from_ybare, scale_free_matrix

    f, y_full, ref = snp_to_ynorm(path, z0=z0, n_ports=n_ports)
    fbw = float(bw_hz) / float(f0_hz)
    om = f_to_omega(f, f0_hz, fbw)
    mask = np.abs(om) <= float(span)
    if int(np.count_nonzero(mask)) < 8:        # 频点太少就放宽
        mask = np.ones_like(om, dtype=bool)
    y_cav = reduce_external(y_full, mode=mode)
    res = coupling_from_ybare(y_cav[mask], om[mask])

    m = np.asarray(res["m"], float)
    c = np.asarray(res["c"], float)
    re_c = np.asarray(res["re_const"], float)
    resid = np.asarray(res["resid"], float)
    msf = scale_free_matrix(m, c)
    n = m.shape[0]
    bw_mhz = float(bw_hz) / 1e6

    # -- 自检 ---------------------------------------------------------
    warnings = []
    c_diag = np.diag(c)
    if np.any(c_diag <= 0):
        warnings.append(
            "腔对角电容 C_kk 出现非正值（%s）：端口参考面/馈线效应，"
            "该腔条目不可信。" % np.array2string(c_diag, precision=3))
    elif float(np.max(c_diag) / max(float(np.min(c_diag)), 1e-12)) > 1.5:
        warnings.append(
            "腔对角电容 C_kk 不均匀（%s）：各腔的端口耦合系数 κ_k 差别大，"
            "或 Ω 归一化用的 f0/带宽不准。" % np.array2string(c_diag, precision=3))
    if float(np.max(np.abs(c - np.diag(np.diag(c))))) > tol:
        warnings.append(
            f"非对角电容最大 {float(np.max(np.abs(c - np.diag(np.diag(c))))):.4f}"
            "（理想 0）：存在 Ω 相关的耦合（色散/馈线）。")
    r_max = float(np.max(resid))
    if r_max > resid_tol:
        warnings.append(
            f"Im(Y) 线性回归残差最大 {r_max:.4f} > {resid_tol}："
            "逐腔残差见 resid_diag，残差大的条目只作方向参考。")
    if mode != "term":
        warnings.append(
            f"当前外部端口口径为 {mode}：实测只有 term（按参考阻抗端接）"
            "能让 8 个腔全部干净，short/open 会污染腔 1 与腔 N。")

    resonators = []
    for j in range(n):
        mkk, ckk = float(m[j, j]), float(c[j, j])
        ok = bool(ckk > 1e-9 and resid[j, j] <= resid_tol)
        om_res = -mkk / ckk if ckk > 1e-9 else float("nan")
        f_k = float(omega_to_f_scalar(om_res, f0_hz, fbw)) \
            if om_res == om_res else float("nan")
        # Re(Y_kk) 的常数项：腔 1 与腔 N 上它主要是**外部负载** M_S1²/M_LN²，
        # 不是损耗 —— 所以只有中间腔能读 Q_u（无损模型里它本来就是 None）。
        edge = j in (0, n - 1)
        loss = float(re_c[j, j])
        resonators.append({
            "k": j + 1,
            "var": entry_to_var(j + 1, j + 1),
            "m_kk": mkk,
            "c_kk": ckk,
            "omega_res": float(om_res) if om_res == om_res else None,
            "f_ghz": f_k / 1e9 if f_k == f_k else None,
            "f_offset_mhz": (f_k - f0_hz) / 1e6 if f_k == f_k else None,
            "loading": loss,
            "delta": None if edge else loss,
            "qu": (None if (edge or loss <= 1e-12)
                   else float(1.0 / (loss * fbw))),
            "resid": float(resid[j, j]),
            "reliable": ok,
        })

    couplings = []
    for name, (i, k) in VAR_TO_ENTRY.items():
        role = var_role(name)[0]
        if role == "tap":
            # 端口抽头：外部负载电导 → |M_S1|（符号不定，只给模长与 Qe）
            j = 0 if i == 0 else n - 1
            g = float(re_c[j, j]) / float(c[j, j]) if c[j, j] > 1e-9 else 0.0
            m_abs = float(np.sqrt(g)) if g > 0 else None
            ok = bool(m_abs is not None and resid[j, j] <= resid_tol)
            couplings.append({
                "var": name, "entry": [int(i), int(k)], "role": role,
                "m": m_abs, "m_sf": m_abs,
                "bw_mhz": (m_abs * bw_mhz) if ok else None,
                "k_phys": (m_abs * fbw) if ok else None,
                "qe": (1.0 / (fbw * g)) if (ok and g > 0) else None,
                "resid": float(resid[j, j]), "reliable": ok,
                "note": "由外部负载电导 M²=Re(Y_kk)/C_kk 得到，只有模长",
            })
            continue
        ci, ck = i - 1, k - 1
        if not (0 <= ci < n and 0 <= ck < n):
            continue
        v_sf = float(msf[ci, ck])
        ok = bool(v_sf == v_sf and resid[ci, ck] <= resid_tol)
        couplings.append({
            "var": name, "entry": [int(i), int(k)], "role": role,
            "m": float(m[ci, ck]),
            "m_sf": v_sf if v_sf == v_sf else None,
            "bw_mhz": (v_sf * bw_mhz) if ok else None,
            "k_phys": (v_sf * fbw) if ok else None,
            "qe": None,
            "resid": float(resid[ci, ck]), "reliable": ok,
            "note": "",
        })
    couplings.sort(key=lambda x: (x["entry"][0], x["entry"][1]))

    frozen = []
    for (i, k) in FROZEN_ENTRIES:
        ci, ck = i - 1, k - 1
        v_sf = float(msf[ci, ck]) if (0 <= ci < n and 0 <= ck < n) else float("nan")
        frozen.append({
            "entry": [int(i), int(k)],
            "m": float(m[ci, ck]) if (0 <= ci < n and 0 <= ck < n) else None,
            "m_sf": v_sf if v_sf == v_sf else None,
            "bw_mhz": (v_sf * bw_mhz) if v_sf == v_sf else None,
            "note": "几何写死 0.8 mm，不优化",
        })

    return {
        "ok": True,
        "path": path,
        "mode": mode,
        "n": int(n), "n2": int(n + 2),
        "f0_ghz": float(f0_hz) / 1e9,
        "bw_mhz": bw_mhz,
        "fbw": fbw,
        "ref_z0": ref,
        "span": float(span),
        "resid_tol": float(resid_tol),
        "nfreq_used": int(np.count_nonzero(mask)),
        "f_used_ghz": [float(f[mask][0]) / 1e9, float(f[mask][-1]) / 1e9],
        "matrix": [[round(float(v), 6) for v in row] for row in m],
        "matrix_sf": [[(round(float(v), 6) if v == v else None) for v in row]
                      for row in msf],
        "c_matrix": [[round(float(v), 4) for v in row] for row in c],
        "c_diag": [round(float(v), 4) for v in c_diag],
        "loading": [round(float(v), 4) for v in np.diag(re_c)],
        "resid_max": r_max,
        "resid_diag": [round(float(v), 4) for v in np.diag(resid)],
        "qu_min": min([r["qu"] for r in resonators if r["qu"] is not None],
                      default=None),
        "resonators": resonators,
        "couplings": couplings,
        "frozen": frozen,
        "warnings": warnings,
        "notes": [
            "节点序：S, 1..N, L；snp 端口已按 1,3..10,2 重排",
            "外部端口按参考阻抗端接做 Schur 补（实测唯一能让 8 腔全干净的口径）",
            "腔块满足 Im(Y)=Ω·C+M；C_kk=κ_k²（端口与腔模的耦合系数）",
            "腔谐振 Ω_k=−M_kk/C_kk；腔间耦合 M'_ik=M_ik/sqrt(C_ii·C_kk)",
            "端口抽头 |M_S1|=sqrt(Re(Y_11)/C_11)，Qe=1/(FBW·M_S1²)",
            "reliable=False 的条目受馈线/端口参考面影响，只作方向参考",
        ],
    }


def compare_with_target(meas: dict, target_matrix) -> dict:
    """实测 vs 目标，逐变量给出差值（GUI 的「变量 ↔ 频率/耦合」表用）。

    Parameters
    ----------
    meas : ``matrix_from_snp`` 的返回
    target_matrix : (n2, n2) 实矩阵，或 ``/api/matrix`` 的 ``matrix`` 字段
        （元素可能是 ``[re, im]``）。

    Returns
    -------
    dict：``rows`` 每行 {var, role, entry, kind, meas, target, diff, reliable}，
    ``kind`` = "freq"（腔频失谐，MHz）或 "coupling"（耦合带宽，MHz）。
    """
    tm = np.asarray([[(v[0] if isinstance(v, (list, tuple)) else v)
                      for v in row] for row in target_matrix], float)
    n = int(meas["n"])
    if tm.shape[0] != n + 2:
        raise ValueError(f"目标矩阵 {tm.shape} 与实测 {n}+2 维度不一致")
    bw_mhz = float(meas["bw_mhz"])
    rows = []
    for r in meas["resonators"]:
        k = r["k"]
        t = float(tm[k, k])
        tgt = -t * bw_mhz / 2.0
        meas_v = r["f_offset_mhz"]
        rows.append({
            "var": r["var"], "role": "cavity", "entry": [k, k], "kind": "freq",
            "meas": meas_v, "target": tgt,
            "diff": (float(meas_v) - tgt) if meas_v is not None else None,
            "reliable": bool(r["reliable"]),
            "unit": "MHz（失谐）",
        })
    for cc in meas["couplings"]:
        i, k = cc["entry"]
        t = float(tm[i, k])
        tgt = t * bw_mhz
        meas_v = cc["bw_mhz"]
        rows.append({
            "var": cc["var"], "role": cc["role"], "entry": [i, k],
            "kind": "coupling",
            "meas": meas_v, "target": tgt,
            "diff": (float(meas_v) - tgt) if meas_v is not None else None,
            "reliable": bool(cc["reliable"]),
            "unit": "MHz（耦合带宽）",
        })
    return {"rows": rows, "bw_mhz": bw_mhz,
            "note": "腔频按 Ω_k=−M_kk/C_kk 换算；耦合按 BW_ik=M'_ik·BW"}



