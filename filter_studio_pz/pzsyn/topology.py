"""拓扑 ↔ 传输零点 的可行性判定与候选建议。

为什么需要这个模块
------------------
耦合矩阵的**旁路拓扑**决定了它最多能实现几个有限传输零点、以及能实现在什么位置：

* 无旁路        → 0 个（纯切比雪夫）
* CT（单旁路跨 2，构成三角形）→ 1 个
* CQ（两旁路构成四元环）      → 2 个
* 多个单元按「单元零点容量」相加

但**容量不是拓扑的固定属性** —— 实测 ``(1,3)+(2,4)`` 在对称零点上只给 1 个、
在非对称零点上给 2 个；``(1,3)+(1,4)`` 给 2 个、换成 3 个零点就残差 2e-3。
所以判定必须拿**实际的综合零点**去跑旋转对齐（``matrix.align``），而不是查表。

本模块提供：
``evaluate``           —— 当前拓扑能不能实现综合的零点（拓扑外残差 rmse）
``candidate_topologies`` —— 给定零点数，生成标准旁路配置候选（CT / CQ / 星形）
``suggest_topologies`` —— 逐个候选实测，按可行性排序返回建议

ASM 闭环里，目标矩阵必须长在**物理拓扑**上；拓扑实现不了理想响应时，x_c 目标
只在拓扑内取值，闭环再怎么调几何也到不了理想响应 —— 必须提前报出来。
"""

from __future__ import annotations

import time

import numpy as np

from .poly import Synthesis

__all__ = [
    "finite_zeros", "off_axis_zeros", "zero_capacity_rule",
    "evaluate", "candidate_topologies", "suggest_topologies",
]

#: 拓扑外残差低于它才算「这个拓扑真的实现了理想响应」
ACHIEVABLE_TOL = 1e-6


# ---------------------------------------------------------------------------
# 零点
# ---------------------------------------------------------------------------

def finite_zeros(syn: Synthesis) -> np.ndarray:
    """实轴上的有限传输零点（实对称耦合矩阵能实现的那部分）。"""
    z = np.asarray(getattr(syn, "zeros_omega", []), dtype=complex)
    if z.size == 0:
        return np.zeros(0, float)
    return np.sort(z[np.abs(z.imag) < 1e-9].real)


def off_axis_zeros(syn: Synthesis) -> np.ndarray:
    """不在实轴上的传输零点 —— **实对称耦合矩阵实现不了**。

    复零点需要非对称（有向）耦合，本工具的矩阵口径只处理实对称，
    遇到时必须明说，否则 align 会给出一个「残差永远降不下去」的假象。
    """
    z = np.asarray(getattr(syn, "zeros_omega", []), dtype=complex)
    if z.size == 0:
        return np.zeros(0, complex)
    return z[np.abs(z.imag) >= 1e-9]


# ---------------------------------------------------------------------------
# 容量经验规则（只用于**解释**，不用于判定）
# ---------------------------------------------------------------------------

def zero_capacity_rule(edges, n2: int) -> dict:
    """按结构数一数这条拓扑「看起来」能装几个零点（CT=1、CQ=2）。

    只用来在界面上解释为什么不够 —— 真正的判定走 ``evaluate``（实测残差）。

    CQ（四元环）的判据：两条旁路四个节点各不相同，且它们的两端各自被主线
    接起来 —— ``(i,j)`` 与 ``(p,q)`` 满足 ``|i-p|=1`` 且 ``|j-q|=1``
    （或交叉配对）。例：``(1,3)+(2,4)`` 是标准 CQ；``(1,3)+(1,4)`` 共享端点，
    只有 3 个不同节点，是**两个 CT**（实测容量同样是 2，但结构不同）。
    """
    norm = []
    for e in edges or []:
        i, j = int(e[0]), int(e[1])
        if i > j:
            i, j = j, i
        if i == j or j == i + 1:
            continue
        if (i, j) not in norm:
            norm.append((i, j))
    norm.sort()
    cqs, used = [], set()
    for a_idx, (i, j) in enumerate(norm):
        if (i, j) in used:
            continue
        for (p, q) in norm[a_idx + 1:]:
            if (p, q) in used:
                continue
            if len({i, j, p, q}) != 4:
                continue
            linked = ((abs(i - p) == 1 and abs(j - q) == 1)
                      or (abs(i - q) == 1 and abs(j - p) == 1))
            if not linked:
                continue
            cqs.append(((i, j), (p, q)))
            used |= {(i, j), (p, q)}
            break
    cts = [e for e in norm if e not in used]
    return {"n_ct": len(cts), "n_cq": len(cqs),
            "capacity": len(cts) + 2 * len(cqs),
            "cq": [list(c) for c in cqs], "ct": [list(c) for c in cts],
            "n_edges": len(norm)}


# ---------------------------------------------------------------------------
# 实测判定
# ---------------------------------------------------------------------------

def evaluate(syn: Synthesis, edges, *, time_budget: float = 1.5) -> dict:
    """这个拓扑能不能实现 ``syn`` 的零点（严格保响应的 Givens 旋转轨道）。

    Returns
    -------
    dict：rmse（拓扑外残差 rms）、achievable（rmse ≤ 1e-6）、
    n_resid（拓扑外的旁路位置数）、rule（结构容量，仅供解释）。
    """
    from .matrix import transversal_matrix, to_folded, align, normalize_edges

    n2 = int(syn.order) + 2
    user = normalize_edges(edges, n2)
    rule = zero_capacity_rule(user, n2)
    if not user:
        return {"rmse": 0.0, "achievable": True, "n_resid": 0,
                "edges": [], "rule": rule, "method": "folded"}
    m_t, _c, _p = transversal_matrix(syn)
    m_f = to_folded(np.asarray(m_t, complex))
    _m, _th, rmse, n_resid = align(m_f, user, time_budget=time_budget)
    rmse = float(rmse)
    return {"rmse": rmse, "achievable": bool(rmse <= ACHIEVABLE_TOL),
            "n_resid": int(n_resid), "edges": [list(e) for e in user],
            "rule": rule, "method": "givens"}


# ---------------------------------------------------------------------------
# 候选拓扑
# ---------------------------------------------------------------------------

def _ct(k: int) -> tuple:
    return (k, k + 2)


def _cq_std(k: int) -> tuple:
    """标准 CQ：(k,k+2) + (k+1,k+3) —— 四元环 k,k+1,k+3,k+2。"""
    return ((k, k + 2), (k + 1, k + 3))


def _cq_wide(k: int) -> tuple:
    """宽 CQ：(k,k+3) + (k+1,k+4) —— 实测 4 零点 (1,4)+(2,5)+(3,6)+(4,7) 用的就是它。"""
    return ((k, k + 3), (k + 1, k + 4))


def _cq_left(k: int) -> tuple:
    """共享左节点的 CQ：(k,k+2) + (k,k+3) —— 实测 2 零点 (1,3)+(1,4)。"""
    return ((k, k + 2), (k, k + 3))


def candidate_topologies(n: int, n_zeros: int) -> list[dict]:
    """给定腔数与零点数，生成标准旁路配置候选。

    节点编号 ``0 = 源、1..n = 谐振器、n+1 = 负载``。每条候选都保证
    ``|i-j| >= 2``（主线与对角不算旁路）。
    """
    n = int(n)
    m = int(n_zeros)
    if n < 2 or m <= 0:
        return []
    out: list[dict] = []

    def add(tag: str, edges, note: str = "") -> None:
        flat = []
        for e in edges:
            e = tuple(e)
            if isinstance(e[0], (tuple, list)):
                for sub in e:
                    flat.append(tuple(sub))
            else:
                flat.append(e)
        norm = sorted({(min(a, b), max(a, b)) for (a, b) in flat
                       if abs(a - b) >= 2 and 0 <= a and b <= n + 1})
        if not norm:
            return
        key = tuple(norm)
        if any(tuple(tuple(e) for e in c["edges"]) == key for c in out):
            return
        out.append({"tag": tag, "edges": [list(e) for e in norm],
                    "note": note})

    # 1) 源端星形：m 个共享源节点的 CT
    if m + 1 <= n:
        add(f"源端星形 ×{m} CT",
            [(0, k) for k in range(2, 2 + m)],
            "所有旁路都从源节点出发，几何上集中在一处")
    # 2) 负载端星形
    if m + 1 <= n:
        add(f"负载端星形 ×{m} CT",
            [(n + 1 - k, n + 1) for k in range(2, 2 + m)],
            "所有旁路都汇到负载节点")
    # 3) 分散 CT（奇数位）
    if 2 * m - 1 <= n - 1:
        add(f"分散 CT ×{m}（奇数位）",
            [_ct(k) for k in range(1, 1 + 2 * m, 2)],
            "互不共享节点的 CT 链")
    # 4) 分散 CT（偶数位，含源端）
    if 2 * m <= n:
        add(f"分散 CT ×{m}（偶数位）",
            [_ct(k) for k in range(0, 2 * m, 2)],
            "含源端 CT 的分散链")
    # 5) 宽 CQ 紧邻打包（实测 4 零点最干净）
    q, r = divmod(m, 2)
    if q >= 1 and 2 * q + 2 <= n:
        edges = []
        for k in range(1, 1 + 2 * q, 2):
            edges += list(_cq_wide(k))
        if r:
            edges.append(_ct(1 + 2 * q + 1))
        add(f"宽 CQ ×{q}" + (f" + CT ×{r}" if r else ""), edges,
            "相邻 CQ 紧邻，实测残差最小")
    # 6) 标准 CQ 打包
    if q >= 1 and 3 * q <= n - 1:
        edges = []
        for idx in range(q):
            edges += list(_cq_std(1 + 3 * idx))
        if r:
            edges.append(_ct(1 + 3 * q + 1))
        add(f"标准 CQ ×{q}" + (f" + CT ×{r}" if r else ""), edges,
            "CQ 之间留一个腔，耦合互不干扰")
    # 7) 左节点共享 CQ
    if q >= 1 and 3 * q + 1 <= n:
        edges = []
        for idx in range(q):
            edges += list(_cq_left(1 + 3 * idx))
        if r:
            edges.append(_ct(1 + 3 * q + 1))
        add(f"左共享 CQ ×{q}" + (f" + CT ×{r}" if r else ""), edges,
            "每个 CQ 的两条旁路共用左端腔")
    # 8) 单 CT 备选（当 m == 1）
    if m == 1:
        for k in range(0, n - 1):
            add(f"单个 CT ({k},{k + 2})", [_ct(k)], "")
    # 9) 源端 CT + 内部 CQ 混合
    if m >= 2:
        edges = [_ct(0)]
        for k in range(3, 3 + 2 * (m - 1), 2):
            edges += list(_cq_wide(k))
        add(f"源端 CT + 宽 CQ ×{(m - 1) // 2}", edges, "")
    return out


# ---------------------------------------------------------------------------
# 建议
# ---------------------------------------------------------------------------

def suggest_topologies(syn: Synthesis, *, current=None, n: int | None = None,
                       time_budget: float = 0.8, top_k: int = 6,
                       available=None) -> dict:
    """拿**实际综合零点**去实测一批候选拓扑，返回可行建议。

    Parameters
    ----------
    syn       : 综合目标（提供阶数与零点）。
    current   : 当前拓扑的旁路边（``[(i,j), ...]``），用于给出「当前行不行」。
    available : 可选，HFSS 里**实际存在**的耦合窗口集合 ``{(i,j), ...}``。
        给了就只保留完全由这些窗口组成的候选 —— 建议不能凭空造几何。
    top_k     : 返回前 k 个可行候选。

    Returns
    -------
    dict：zeros（实轴零点）、n_zeros、off_axis（非实轴零点，实矩阵实现不了）、
    current（当前拓扑的判定）、candidates（可行候选，按 rmse 升序）、
    tried（试了几个）、elapsed_s、message。
    """
    t0 = time.perf_counter()
    n = int(syn.order) if n is None else int(n)
    zeros = finite_zeros(syn)
    off = off_axis_zeros(syn)
    m = int(zeros.size)

    cur = None
    if current:
        cur = evaluate(syn, current, time_budget=max(time_budget, 1.0))

    avail = None
    if available is not None:
        avail = {(min(int(a), int(b)), max(int(a), int(b)))
                 for (a, b) in available}

    cands = candidate_topologies(n, m)
    if avail is not None:
        cands = [c for c in cands
                 if all(tuple(e) in avail for e in c["edges"])]

    scored = []
    for c in cands:
        ev = evaluate(syn, c["edges"], time_budget=time_budget)
        scored.append({"tag": c["tag"], "note": c["note"],
                       "edges": c["edges"], "rmse": ev["rmse"],
                       "achievable": ev["achievable"],
                       "rule": ev["rule"]})
    scored.sort(key=lambda d: (not d["achievable"], d["rmse"]))
    ok = [d for d in scored if d["achievable"]][:max(1, int(top_k))]

    if off.size:
        msg = (f"综合里有 {off.size} 个不在实轴上的传输零点 —— 实对称耦合矩阵"
               f"实现不了，需要非对称（有向）耦合。")
    elif cur is not None and cur["achievable"]:
        msg = "当前拓扑可以实现综合的零点。"
    elif cur is not None:
        cap = cur["rule"]["capacity"]
        msg = (f"当前拓扑实现不了综合的 {m} 个零点（拓扑外残差 "
               f"{cur['rmse']:.2e}，结构容量约 {cap}）。")
        if ok:
            msg += f" 找到 {len(ok)} 个可行的替代拓扑。"
        elif avail is not None:
            msg += " 现有几何窗口里找不到能实现的组合，需要在 HFSS 里加耦合窗。"
    else:
        msg = f"综合有 {m} 个有限零点。" + (
            f" 找到 {len(ok)} 个可行的拓扑。" if ok else " 没找到可行拓扑。")

    return {"zeros": [float(z) for z in zeros], "n_zeros": m,
            "off_axis": [[float(z.real), float(z.imag)] for z in off],
            "current": cur, "candidates": ok,
            "tried": len(scored), "elapsed_s": float(time.perf_counter() - t0),
            "message": msg}
