"""带外抑制指标 -> 实传输零点位置自动寻优 + 通带展宽降损。

口径与 poly.py 一致：Ω 域综合 + Cameron 均匀损耗 δ = 1/(Qu·FBW)。
只移动实数传输零点（复零点结构上属于 CQ/三分区拓扑，位置保持不动）。
优化机制对标 filter_studio_v3 的 optimizer.py：
  - 零点在 log|Ω| 空间 + 固定符号搜索，硬箱约束 Z_MIN ≤ |Ω| ≤ Z_MAX
    （更远的零点对指标毫无贡献，只会把结果搅坏——不设上限必飘）；
  - 目标 = 需求带内插损 + 100×(缺口 dB)（线性，含 GUARD_DB 保守余量）；
  - 候选起点族（贴指标簇 / 每侧铺开 / 按侧分配+cheby 撒种 / 几何阶梯 /
    对称劈分）+ 短单纯形探测筛选 + 多阶段步长退火 Nelder-Mead；
  - 结果按 (违反条数, 总缺口, 插损) 字典序排序，可行永不与插损交换。

通带展宽（v3 同款）：插损 δ = 1/(Qu·FBW)，IL ~ 1/FBW，把设计带向外
展宽是降损最便宜的杠杆。但阻带指标钉在固定频率上，展宽会把它们在
归一化域推向带边（|Ω_spec| 随 FBW 增大而缩小），抑制随之下降——
所以展宽量必须是自由变量（下/上各一个），由指标自己卡住。
插损始终在「需求带」（原始 fl/fh）内统计，不同展宽量的方案才可比。
"""
from __future__ import annotations

import math
import os
import time

import numpy as np

from .poly import (Synthesis, f_to_omega, loss_delta, omega_to_f_scalar,
                   synthesize)

OM_MIN = 1.04          # 综合侧零点 |Ω| 下限（带边留一点余量）
GUARD_DB = 0.1         # 寻优目标里的保守余量（v3 同款）：可行解至少留 0.1 dB
Z_MIN = 1.02           # 零点搜索空间 |Ω| 下限（log 空间）
Z_MAX = 8.0            # 零点搜索空间 |Ω| 硬上限（v3 同款）
_PEN = 100.0           # 每 dB 缺口的惩罚权重（v3 同款，线性）
_PROBE_POOL = 8        # 短单纯形探测的候选数
_PROBE_ITER = 45       # 探测短单纯形迭代数
_KEEP = 4              # 筛选后保留的起点数
_NM_FULL = ((0.30, 300), (0.12, 400), (0.04, 400), (0.012, 400))
_NM_QUICK = ((0.30, 120), (0.15, 150))
_NM_POLISH = ((0.12, 120), (0.04, 120), (0.012, 120))   # 就地精修（单起点）


def required_band_edges(f0_hz: float, bw_hz: float) -> tuple[float, float]:
    """几何中心带宽 (f0, FBW) -> 需求带边 (f_lo, f_hi)。

    f0 = sqrt(fl·fh)、FBW = (fh−fl)/f0 的反解：
    fl = f0·(√(FBW²+4) − FBW)/2，fh = f0·(√(FBW²+4) + FBW)/2。
    """
    k = bw_hz / f0_hz
    r = float(np.hypot(k, 2.0))
    return 0.5 * f0_hz * (r - k), 0.5 * f0_hz * (r + k)


def spec_freqs_mhz(f1: float, f2: float, n: int = 11) -> np.ndarray:
    """指标频段采样点（MHz）。起止相同 = 单点指标。"""
    if f2 <= f1 * (1.0 + 1e-9):
        return np.array([f1])
    return np.linspace(f1, f2, n)


def compute_spec_margins(syn: Synthesis, qu: float,
                         specs) -> list[dict]:
    """每条指标的实际抑制/余量。specs: [(f1_mhz, f2_mhz, req_db)]。

    抑制口径 = 带内取最差点（频段均匀采样），损耗按 Qu 的 δ 加入，
    与响应曲线一致。
    """
    fbw = syn.bw_hz / syn.f0_hz
    delta = loss_delta(qu, fbw)
    rows = []
    for f1_mhz, f2_mhz, req_db in specs:
        fs_hz = spec_freqs_mhz(f1_mhz, f2_mhz) * 1e6
        _, s21 = syn.s_params(fs_hz, delta=delta)
        supp = -20.0 * np.log10(np.maximum(np.abs(s21), 1e-15))
        achieved = float(np.min(supp))
        rows.append({
            "f1_mhz": float(f1_mhz), "f2_mhz": float(f2_mhz),
            "req_db": float(req_db), "achieved_db": achieved,
            "margin_db": achieved - float(req_db),
            "ok": bool(achieved >= float(req_db) - 1e-9),
        })
    return rows


def _band_il(syn: Synthesis, f_lo: float, f_hi: float, delta: float,
             npts: int = 25) -> float:
    """需求带 [f_lo, f_hi] 内的最差插损（dB，含损耗口径）。"""
    fs = np.linspace(f_lo, f_hi, npts)
    _, s21 = syn.s_params(fs, delta=delta)
    il = -20.0 * np.log10(np.maximum(np.abs(s21), 1e-15))
    return float(np.max(il))


def _band_rl(syn: Synthesis, f_lo: float, f_hi: float, delta: float,
             npts: int = 25) -> float:
    """需求带 [f_lo, f_hi] 内的最差回波损耗（dB，越大越好，含损耗口径）。

    2026-12-07 新增：规格优化必须**同时**卡住通带与阻带。Chebyshev 综合在
    *设计带* 内 RL 恒等于 rl_db（等波纹），但两件事会把它破坏掉：
      ① 损耗 δ=1/(Qu·FBW) —— 带边处最伤，Qu 低时带内 RL 明显低于 rl_db；
      ② 通带展宽后需求带是设计带的子集，RL 反而更好 —— 所以「展宽」正是
         改善需求带回波的合法杠杆，必须让寻优看得见这个收益。
    只查抑制不查回波时，寻优会拿「展宽」去换抑制缺口，把通带回波卖掉。
    """
    fs = np.linspace(f_lo, f_hi, npts)
    s11, _ = syn.s_params(fs, delta=delta)
    return float(np.min(-20.0 * np.log10(np.maximum(np.abs(s11), 1e-15))))


def _nelder_mead(fun, x0, step=0.12, iters=300, tol=1e-11, bounds=None):
    """标准 Nelder-Mead（反射/扩张/收缩/整体压缩），无 scipy 依赖。

    bounds 给定时，单纯形的**每一个**顶点（初始/反射/扩张/收缩/压缩）都投影
    回盒内。早期版本只在目标函数里 clip：盒外是平台区、函数值相同，单纯形
    会毫无阻力地漂到盒外，返回的"最优点"根本没被真正评估过——最终设计因此
    与搜索时评分的设计不一致（零点跑到 |Ω|<1 直接把综合打挂，或飞到
    |Ω|≫Z_MAX）。投影回盒内后，边界是真边界，迭代也不再浪费在平台区。
    """
    x0 = np.asarray(x0, dtype=float)
    n = x0.size
    lo = hi = None
    if bounds is not None:
        lo = np.asarray(bounds[0], dtype=float)
        hi = np.asarray(bounds[1], dtype=float)
        x0 = np.clip(x0, lo, hi)

    def proj(p):
        return np.clip(p, lo, hi) if lo is not None else p

    pts = [x0.copy()]
    for i in range(n):
        p = x0.copy()
        p[i] += step * (abs(p[i]) if abs(p[i]) > 1e-3 else 1.0)
        pts.append(proj(p))
    vals = [fun(p) for p in pts]
    for _ in range(iters):
        order = np.argsort(vals)
        pts = [pts[i] for i in order]
        vals = [vals[i] for i in order]
        if vals[-1] - vals[0] < tol:
            break
        cen = np.mean(pts[:-1], axis=0)
        # 反射
        xr = proj(cen + (cen - pts[-1]))
        fr = fun(xr)
        if fr < vals[0]:
            xe = proj(cen + 2.0 * (cen - pts[-1]))       # 扩张
            fe = fun(xe)
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = proj(cen + 0.5 * (pts[-1] - cen))       # 收缩
            fc = fun(xc)
            if fc < vals[-1]:
                pts[-1], vals[-1] = xc, fc
            else:                                   # 整体向最优点压缩
                for i in range(1, n + 1):
                    pts[i] = proj(pts[0] + 0.5 * (pts[i] - pts[0]))
                    vals[i] = fun(pts[i])
    k = int(np.argmin(vals))
    return pts[k], vals[k]


def _run_plan(fun, x0, plan, bounds):
    """多阶段步长退火 NM（v3 同款）：上一阶段的终点是下一阶段的起点。"""
    lo, hi = np.asarray(bounds[0], dtype=float), np.asarray(bounds[1],
                                                            dtype=float)
    x = np.clip(np.asarray(x0, dtype=float), lo, hi)
    for step, iters in plan:
        x, _fv = _nelder_mead(
            lambda p: fun(np.clip(p, lo, hi)), x, step=step, iters=iters,
            bounds=(lo, hi))
    return np.clip(x, lo, hi)


def heuristic_zero_layout(specs, f0_hz: float, fbw: float,
                          n: int) -> list[float]:
    """零点依次贴到各指标带靠通带的边（正负号跟随指标侧），循环铺满 n 个。

    指标带跨通带的病态条目跳过；没有任何可用边时退化为 ±2 交替。
    """
    edges = []
    for f1_mhz, f2_mhz, _req in specs:
        f1 = max(f1_mhz * 1e6, 1.0)
        f2 = max(f2_mhz * 1e6, 1.0)
        if f1 > f0_hz:                            # 上阻带：靠带边是 f1
            edges.append(float(f_to_omega(np.array([f1]), f0_hz, fbw)[0]))
        elif f2 < f0_hz:                          # 下阻带：靠带边是 f2
            edges.append(float(f_to_omega(np.array([f2]), f0_hz, fbw)[0]))
    if not edges:
        return [2.0 * (1.0 + 0.3 * (k // 2)) * (1 if k % 2 == 0 else -1)
                for k in range(n)]
    return [edges[k % len(edges)] * (1.0 + 0.08 * (k // len(edges)))
            for k in range(n)]


# ---------------------------------------------------------------------------
# 起点族（v3 _starting_points / _spec_sides / _side_allocations /
# _spread_seed 的忠实移植，全部在 Ω 域、log|Ω| 参数化）
# ---------------------------------------------------------------------------

def _spec_sides(specs_mhz, f0_hz: float, fbw: float):
    """指标按侧合并 -> [(sign, om_inner, om_outer)]，最难的一侧在前。"""
    merged: dict[float, tuple[float, float]] = {}
    for f1_mhz, f2_mhz, _db in specs_mhz:
        om_a = float(f_to_omega(np.array([max(f1_mhz * 1e6, 1.0)]),
                                f0_hz, fbw)[0])
        om_b = float(f_to_omega(np.array([max(f2_mhz * 1e6, 1.0)]),
                                f0_hz, fbw)[0])
        s = -1.0 if 0.5 * (om_a + om_b) < 0.0 else 1.0
        a, b = abs(om_a), abs(om_b)
        a, b = min(a, b), max(a, b)
        if s in merged:
            merged[s] = (min(merged[s][0], a), max(merged[s][1], b))
        else:
            merged[s] = (a, b)
    return sorted(((s, a, b) for s, (a, b) in merged.items()),
                  key=lambda v: v[1])


def _side_allocations(nz: int, sides):
    """把 nz 个零点按难度反比分配到各侧，生成邻近两种劈分。"""
    if nz <= 0 or not sides:
        return []
    w = [1.0 / max(a, Z_MIN) for _s, a, _b in sides]
    tot = sum(w)
    exact = [nz * wi / tot for wi in w]
    base = [int(math.floor(v)) for v in exact]
    left = sorted(range(len(sides)), key=lambda i: exact[i] - base[i],
                  reverse=True)
    for _ in range(nz - sum(base)):
        base[left[0]] += 1
        left = sorted(range(len(sides)), key=lambda i: exact[i] - base[i],
                      reverse=True)
    out, seen = [], set()

    def push(counts):
        if min(counts) < 0 or sum(counts) != nz:
            return
        sg = []
        for (s, _a, _b), k in zip(sides, counts):
            sg += [s] * int(k)
        key = tuple(sg)
        if len(sg) == nz and key not in seen:
            seen.add(key)
            out.append(sg)

    push(base)
    if len(sides) > 1:
        for src, dst in ((len(sides) - 1, 0), (0, len(sides) - 1)):
            c = list(base)
            if c[src] <= 0:
                continue
            c[src] -= 1
            c[dst] += 1
            push(c)
    return out


def _spread_seed(sg, sdict, mode="linear"):
    """每侧的零点撒在该侧指标区间上（linear 均匀 / cheby 向两端聚簇）。"""
    per: dict[float, int] = {}
    for s in sg:
        per[s] = per.get(s, 0) + 1
    done: dict[float, int] = {s: 0 for s in per}
    pos = []
    for s in sg:
        k, i = per[s], done[s]
        done[s] += 1
        a, b = sdict.get(s, (1.3, 3.0))
        u = (i + 0.5) / k
        if mode == "cheby":                  # 聚到两端
            u = 0.5 * (1.0 - math.cos(math.pi * u))
        pos.append(s * (a + u * (b - a)))
    return pos


def _clamp_log(v: float) -> float:
    return min(max(math.log(max(abs(v), Z_MIN)), math.log(Z_MIN)),
               math.log(Z_MAX))


def _starting_points(cur_real, sides):
    """候选起点族 (signs, log|Ω| 列表)，去重。"""
    cands = []
    nz = len(cur_real)
    if nz:
        sg = tuple(1.0 if z >= 0 else -1.0 for z in cur_real)
        cands.append((sg, [_clamp_log(z) for z in cur_real]))
    if nz == 0:
        return cands

    # 每条指标一侧：零点簇在指标频率附近 / 线性铺开在带边外
    for s, _a, _b in sides:
        mag = max(_b, 1.2)
        spread = [mag * f for f in (0.75, 0.95, 1.2, 1.6, 2.2)]
        cands.append((tuple([s] * nz),
                      [_clamp_log(spread[k % len(spread)] *
                                  (1.3 ** (k // len(spread))))
                       for k in range(nz)]))
        grid = np.linspace(1.4, max(3.0, mag), nz)
        cands.append((tuple([s] * nz),
                      [_clamp_log(float(g)) for g in grid]))
    # 按侧分配 + 撒种（不对称指标的最优解就在这个族里）
    sdict = {s: (a, b) for s, a, b in sides}
    for sg in _side_allocations(nz, sides):
        sg = tuple(sg)
        for mode in ("linear", "cheby"):
            cands.append((sg, [_clamp_log(v)
                               for v in _spread_seed(sg, sdict, mode)]))
        for base in (1.25, 1.75):            # 几何阶梯
            c: dict[float, int] = {}
            pos = []
            for s in sg:
                c[s] = c.get(s, 0)
                pos.append(s * base * (1.45 ** c[s]))
                c[s] += 1
            cands.append((sg, [_clamp_log(v) for v in pos]))
    # 对称劈分（偶数个零点时）
    if nz % 2 == 0:
        half = nz // 2
        grid = np.linspace(1.5, 3.0, half)
        sg = tuple([1.0] * half + [-1.0] * half)
        t = [_clamp_log(float(g)) for g in grid] * 2
        cands.append((sg, t))

    seen, uniq = set(), []
    for sg, t in cands:
        key = (sg, tuple(round(v, 6) for v in t))
        if key not in seen:
            seen.add(key)
            uniq.append((sg, t))
    return uniq


def optimize_real_zeros(order: int, rl_db: float, f0_hz: float,
                        bw_hz: float, qu: float, zeros, specs,
                        widen_max_hz: float = 0.0,
                        widen_init_hz: tuple[float, float] = (0.0, 0.0),
                        quick: bool = False, polish: bool = False,
                        rl_req_db: float | None = None) -> dict:
    """寻找满足全部抑制指标的实零点位置（可选同时展宽带宽降损）。

    widen_max_hz > 0 时，设计带 [f_lo−w_lo, f_hi+w_hi] 的 w_lo/w_hi
    也是自由变量（各限 widen_max_hz），插损在需求带内统计。
    widen_init_hz 是寻优起点的展宽量（界面上的手动 Δf 偏移，下/上），
    会被夹取到 [0, widen_max_hz]；守门比较也在该偏移处进行。
    可行解之间按需求带内插损最低取舍（余量只留 GUARD_DB——需要更多
    余量时用户直接把指标 dB 写高即可）。
    最终零点按 0.1 MHz 网格量化后重综合输出。

    polish=True：**只**在给定起点上做精细退火（不重撒起点族、不做探测），
    用于扫描表里「先粗寻优、再就地精修」的第二遍；守门保证结果不劣于起点。

    rl_req_db：需求带内**回波损耗**门限（dB，正数）。给值时通带回波与阻带
    抑制同为硬约束（缺口惩罚权重都是 _PEN），缺一项都不算可行 —— 这就是
    「规格优化」：通带（带宽够 + 回波等波纹）与阻带（抑制）必须同时成立，
    零点位置和色散偏差只是手段，不进目标。None / ≤0 = 不检查回波（旧行为）。
    """
    specs = [(float(a), float(b), float(d)) for a, b, d in specs]
    if not specs:
        raise ValueError("请先添加至少一条带外抑制指标")
    rl_req = None if rl_req_db is None else float(rl_req_db)
    if rl_req is not None and rl_req <= 0.0:
        rl_req = None
    zeros = [complex(z) for z in zeros]
    movable = [i for i, z in enumerate(zeros) if abs(z.imag) < 1e-9]
    if not movable:
        raise ValueError("当前没有可移动的实数传输零点：请先添加实零点")
    fbw0 = bw_hz / f0_hz
    n_mv = len(movable)
    f_lo, f_hi = required_band_edges(f0_hz, bw_hz)
    # 展宽上限夹取：下边展宽不能把带边推到非正频率
    wmax = min(max(0.0, float(widen_max_hz)), 0.9 * f_lo)
    n_u = 2 if wmax > 1e-6 else 0          # 自由变量里的展维数（下/上）
    w_init = (min(max(float(widen_init_hz[0]), 0.0), wmax),
              min(max(float(widen_init_hz[1]), 0.0), wmax))
    u_init = np.array([w_init[0] / wmax, w_init[1] / wmax]) if n_u else None
    delta0 = loss_delta(qu, fbw0)
    plan = _NM_POLISH if polish else (_NM_QUICK if quick else _NM_FULL)

    def eval_design(zvals, w):
        """按展宽 (w_lo, w_hi) 的设计带综合。(syn, delta, f0n, fbwn, a, b)。"""
        a = f_lo - w[0]
        b = f_hi + w[1]
        if a <= 0.0 or b <= a + 1.0:
            return None
        f0n = float(np.sqrt(a * b))
        fbwn = (b - a) / f0n
        try:
            syn = synthesize(order, rl_db, zvals, f0_hz=f0n, bw_hz=fbwn * f0n)
        except Exception:
            return None
        return syn, loss_delta(qu, fbwn), f0n, fbwn, a, b

    def clamp_t(t):
        """log|Ω| 夹回搜索盒 [Z_MIN, Z_MAX]。"""
        return np.clip(np.asarray(t, dtype=float),
                       math.log(Z_MIN), math.log(Z_MAX))

    def zvals_of(signs, t):
        """(signs, log|Ω|) -> 完整零点表（可移动的实零点按参数替换）。"""
        zv = list(zeros)
        tk = clamp_t(t)
        for k, i in enumerate(movable):
            zv[i] = complex(signs[k] * math.exp(float(tk[k])), 0.0)
        return zv

    def design_of(signs, t, w=(0.0, 0.0)):
        """(syn, delta, objective, a, b) | None；目标=插损+100×缺口（线性）。"""
        zvals = zvals_of(signs, t)
        got = eval_design(zvals, w)
        if got is None:
            return None
        syn, delta, _f0n, _fbwn, a, b = got
        total = 0.0
        for f1_mhz, f2_mhz, req_db in specs:
            fs_hz = spec_freqs_mhz(f1_mhz, f2_mhz) * 1e6
            _, s21 = syn.s_params(fs_hz, delta=delta)
            supp = float(np.min(
                -20.0 * np.log10(np.maximum(np.abs(s21), 1e-15))))
            # GUARD_DB：解不落在约束的刀刃上（v3 同款）
            total += _PEN * max(0.0, req_db + GUARD_DB - supp)
        if rl_req is not None:
            total += _PEN * max(
                0.0, rl_req + GUARD_DB - _band_rl(syn, f_lo, f_hi, delta))
        total += _band_il(syn, f_lo, f_hi, delta)
        return syn, delta, total, a, b

    def scored(signs, t, w=(0.0, 0.0)):
        """(rank, zvals, syn, delta, f0n, fbwn, a, b) | None。

        评分与输出同源：zvals 就是被 rank_of 评估的那一组零点，
        杜绝「搜索时评一个设计、最后输出另一个设计」。
        """
        zv = zvals_of(signs, t)
        got = eval_design(zv, w)
        if got is None:
            return None
        syn, delta, f0n, fbwn, a, b = got
        return rank_of(syn, delta), zv, syn, delta, f0n, fbwn, a, b

    def rank_of(syn, delta):
        """(违反条数, 保守缺口, 需求带内最差插损) 字典序——可行永不换插损。"""
        rows = compute_spec_margins(syn, qu, specs)
        nv = sum(1 for r in rows if not r["ok"])
        vv = round(sum(max(0.0, r["req_db"] + GUARD_DB - r["achieved_db"])
                       for r in rows), 6)
        if rl_req is not None:
            # 通带回波与阻带抑制同权：缺任一条都算违反，可行解之间才比插损
            rl = _band_rl(syn, f_lo, f_hi, delta)
            if rl < rl_req - 1e-9:
                nv += 1
            vv = round(vv + max(0.0, rl_req + GUARD_DB - rl), 6)
        return (nv, vv, _band_il(syn, f_lo, f_hi, delta))

    def obj_factory(signs):
        def obj(p):
            p = np.asarray(p, dtype=float)
            if not np.all(np.isfinite(p)):
                return 1e6
            if n_u:
                w = tuple(float(v) * wmax
                          for v in np.clip(p[n_mv:], 0.0, 1.0))
            else:
                w = (0.0, 0.0)
            got = design_of(signs, p[:n_mv], w)
            return 1e6 if got is None else got[2]
        return obj

    # ---- 1) 候选起点（启发式贴边 + 当前 + v3 起点族） ----
    cur_real = [zeros[i].real for i in movable]
    sg0 = tuple(1.0 if v >= 0 else -1.0 for v in cur_real)
    t0 = [_clamp_log(v) for v in cur_real]
    starts = []
    if polish:
        starts.append((sg0, t0))             # 就地精修：只从给定起点出发
    else:
        sides = _spec_sides(specs, f0_hz, fbw0)
        lay = heuristic_zero_layout(specs, f0_hz, fbw0, n_mv)
        sg_lay = tuple(1.0 if v >= 0 else -1.0 for v in lay)
        cands = [(sg_lay, [_clamp_log(v) for v in lay])]
        cands += _starting_points(cur_real, sides)

        # ---- 2) 筛选：先静态排序，再对头部候选跑探测短单纯形 ----
        zb = (np.array([math.log(Z_MIN)] * n_mv),
              np.array([math.log(Z_MAX)] * n_mv))
        scored_cands = []
        for k, (sg, t) in enumerate(cands):
            got = scored(sg, t)
            if got is not None:
                scored_cands.append((got[0], k))
        scored_cands.sort(key=lambda v: v[0])
        pool = [cands[k] for _r, k in scored_cands]
        if pool:
            starts.append(pool[0])
            probed = []
            for k in range(min(_PROBE_POOL, len(pool))):
                sg, t = pool[k]
                try:
                    x, _f = _nelder_mead(
                        lambda p, _sg=sg: obj_factory(_sg)(p),
                        np.asarray(t, dtype=float), step=0.3,
                        iters=_PROBE_ITER, bounds=zb)
                except Exception:
                    continue
                got = scored(sg, x)
                if got is None:
                    continue
                probed.append((got[0], (sg, clamp_t(x).tolist())))
            probed.sort(key=lambda v: v[0])
            seen = {(pool[0][0], tuple(round(v, 6) for v in pool[0][1]))}
            for _r, cand in probed:          # 探测后的位置接着跑，不浪费
                key = (cand[0], tuple(round(v, 6) for v in cand[1]))
                if key in seen:
                    continue
                seen.add(key)
                starts.append(cand)
                if len(starts) >= _KEEP:
                    break

    # ---- 3) 每个入选起点跑多阶段 NM（展宽维从当前偏移起，指标自己卡上限） ----
    lo_b, hi_b = math.log(Z_MIN), math.log(Z_MAX)
    bounds = (np.array([lo_b] * n_mv + ([0.0, 0.0] if n_u else [])),
              np.array([hi_b] * n_mv + ([1.0, 1.0] if n_u else [])))
    best = None                      # (rank, zvals, syn, delta, f0n, fbwn, a, b)
    best_w = (0.0, 0.0)
    for sg, t in starts:
        p0 = np.concatenate([np.asarray(t, dtype=float),
                             u_init if n_u else np.zeros(0)])
        try:
            x = _run_plan(lambda p, _sg=sg: obj_factory(_sg)(p), p0,
                          plan, bounds)
        except Exception:
            continue
        if n_u:
            w = tuple(float(v) * wmax for v in np.clip(x[n_mv:], 0.0, 1.0))
        else:
            w = (0.0, 0.0)
        got = scored(sg, x[:n_mv], w)
        if got is None:
            continue
        if best is None or got[0] < best[0]:
            best, best_w = got, w
    if best is None:
        raise ValueError("寻优失败：请检查指标频率是否落在通带内")

    # ---- 4) 与当前设计比较：没有改善就不动（v3 同款守门；含当前展宽偏移） ----
    cur = scored(sg0, t0, w_init)
    if cur is not None and cur[0] <= best[0]:
        improved = False
        pick, w = cur, w_init
    else:
        improved = True
        pick, w = best, best_w

    _rk, zvals, syn, delta, f0n, fbwn, a, b = pick

    # ---- 5) 零点按 0.1 MHz 网格量化（可制造的调谐分辨率），重综合确认 ----
    def snap_to_grid(zv):
        """可移动零点量化到 0.1 MHz 网格（保住所在侧）。返回 (零点表, MHz)。"""
        out = list(zv)
        mhz = []
        for k, i in enumerate(movable):
            f_hz = omega_to_f_scalar(out[i].real, f0n, fbwn)
            f_snap = round(f_hz * 1e-5) * 1e5
            om = float(f_to_omega(np.array([max(f_snap, 1.0)]), f0n, fbwn)[0])
            sgn = 1.0 if out[i].real >= 0 else -1.0
            out[i] = complex(sgn * abs(om), 0.0)
            mhz.append(round(f_snap / 1e6, 1))
        return out, mhz

    snapped, zeros_mhz = snap_to_grid(zvals)
    try:
        got_s = eval_design(snapped, w)
        if got_s is not None:
            # 量化误差（±0.05 MHz）可能把刚好达标的解推下刀刃。只有在
            # 「量化后不可行」时才逐零点试 ±1 格去救（保持 0.1 MHz 网格）；
            # 已经可行的解不做任何额外挪动——用户要的是最小插损，不是余量。
            rk_s = rank_of(got_s[0], got_s[1])
            for _round in range(3 if rk_s[0] > 0 else 0):
                moved = False
                for i in movable:
                    f_base = round(omega_to_f_scalar(
                        snapped[i].real, f0n, fbwn) * 1e-5) * 1e5
                    sgn = 1.0 if snapped[i].real >= 0 else -1.0
                    for d in (-1e5, 1e5):
                        f_try = f_base + d
                        if f_try <= 0.0:
                            continue
                        om = float(f_to_omega(np.array([f_try]), f0n,
                                              fbwn)[0])
                        trial = list(snapped)
                        trial[i] = complex(sgn * abs(om), 0.0)
                        g = eval_design(trial, w)
                        if g is None:
                            continue
                        rk_t = rank_of(g[0], g[1])
                        if rk_t < rk_s:
                            rk_s, snapped, got_s, moved = rk_t, trial, g, True
                            break
                    if rk_s[0] == 0:
                        break
                if not moved or rk_s[0] == 0:
                    break
            syn, delta = got_s[0], got_s[1]
            zvals = snapped
            zeros_mhz = [round(omega_to_f_scalar(zvals[i].real, f0n, fbwn)
                               / 1e6, 1) for i in movable]
        else:                                   # 量化后综合不了：保留未量化解
            zeros_mhz = [omega_to_f_scalar(zvals[i].real, f0n, fbwn) / 1e6
                         for i in movable]
    except Exception:
        pass                                       # 极罕见：保留未量化解

    margins = compute_spec_margins(syn, qu, specs)
    rl_ach = (_band_rl(syn, f_lo, f_hi, delta)
              if rl_req is not None else None)
    rl_ok = (True if rl_req is None
             else bool(rl_ach >= rl_req - 1e-9))
    feasible = all(r["ok"] for r in margins) and rl_ok
    worst = min(r["margin_db"] for r in margins)

    # 需求带内插损：寻优前 vs 寻优后（口径一致、可直接比）
    syn_before = synthesize(order, rl_db, zeros, f0_hz=f0_hz, bw_hz=bw_hz)
    il0 = _band_il(syn_before, f_lo, f_hi, delta0)
    il1 = _band_il(syn, f_lo, f_hi, delta)

    widened = n_u > 0 and (w[0] > 1e-6 or w[1] > 1e-6)
    w_txt = ""
    if n_u:
        w_txt = (f"通带展宽 下 {w[0] / bw_hz * 100:.1f}% / "
                 f"上 {w[1] / bw_hz * 100:.1f}% BW"
                 f"（FBW {fbw0 * 100:.2f}% → {fbwn * 100:.2f}%），"
                 f"需求带内最差插损 {il0:.2f} → {il1:.2f} dB；")
    if feasible:
        message = (f"{w_txt}已满足全部指标，最差余量 {worst:+.1f} dB"
                   if widened else
                   f"已找到满足全部指标的零点位置，最差余量 {worst:+.1f} dB")
    elif rl_req is not None and not rl_ok:
        # 失败原因是**通带**时别把抑制余量说成缺口 —— 两类指标分开报
        supp_ok = all(r["ok"] for r in margins)
        message = (f"通带回波未达标：需求带内最差 {rl_ach:.1f} dB < 要求 "
                   f"{rl_req:.1f} dB（差 {rl_req - rl_ach:.1f} dB）"
                   f"—— 提高 Qu、展宽带宽或增加阶数。")
        message += (f"阻带抑制已达标（最差余量 {worst:+.1f} dB）。" if supp_ok
                    else f"阻带最差缺口 {-worst:.1f} dB。")
    else:
        message = (f"当前阶数/零点数下未能完全满足指标：最差缺口 "
                   f"{-worst:.1f} dB（可提高阶数、增加零点或放宽指标）")
    if not improved:
        message = ("当前设计已接近最优（零点与展宽均无进一步改善）；"
                   + message)

    # 回写 state 用的代表元：实零点更新位置（0.1 MHz 量化后），复零点原样保留
    out_zeros = []
    for k, z in enumerate(zvals):
        if abs(z.imag) < 1e-9:
            # 保留 6 位小数：界面上按这些 Ω 重新综合的曲线要和报告的余量对得上
            out_zeros.append([round(float(np.real(z)), 6), 0.0])
        else:
            out_zeros.append([float(np.real(z)), float(np.imag(z))])

    ret = {
        "zeros": out_zeros,
        "zeros_mhz": zeros_mhz,
        "margins": margins,
        "feasible": feasible,
        "worst_margin_db": float(worst),
        "message": message,
        "il_req_before_db": float(il0),
        "il_req_db": float(il1),
    }
    if rl_req is not None:
        rl0 = _band_rl(syn_before, f_lo, f_hi, delta0)
        ret.update({
            "rl_req_db": float(rl_req),
            "rl_req_achieved_db": float(rl_ach),
            "rl_req_margin_db": float(rl_ach - rl_req),
            "rl_req_ok": rl_ok,
            "rl_req_before_db": float(rl0),
        })
    if n_u:
        ret.update({
            "widen_hz": [float(w[0]), float(w[1])],
            "widen_max_hz": float(wmax),
            "f0_hz": float(f0n), "fbw": float(fbwn),
            "fl_ghz": float(a / 1e9), "fh_ghz": float(b / 1e9),
        })
    return ret


def _center_il(syn: Synthesis, delta: float) -> float:
    """中心频率插损（dB，含 Qu 损耗口径）。"""
    _, s21 = syn.s_params(np.array([syn.f0_hz]), delta=delta)
    return float(-20.0 * np.log10(max(abs(complex(s21[0])), 1e-15)))


def _explore_row(task: dict) -> dict:
    """扫描单个 (阶数, 零点数) 组合：粗寻优 + 就地精修，返回一行结果。

    抽成模块级函数是为了能丢进 multiprocessing：spawn 模式子进程按限定名
    重新导入，闭包/局部函数无法 pickle。逻辑与原串行实现逐字一致。
    """
    o = int(task["o"])
    nz = int(task["nz"])
    order = int(task["order"])
    rl_db = float(task["rl_db"])
    f0_hz = float(task["f0_hz"])
    bw_hz = float(task["bw_hz"])
    qu = float(task["qu"])
    specs = [(float(a), float(b), float(d)) for a, b, d in task["specs"]]
    wmax = float(task["wmax"])
    f_lo = float(task["f_lo"])
    f_hi = float(task["f_hi"])
    is_current = (o == order and nz == int(task["nz_current"]))
    fbw0 = bw_hz / f0_hz
    delta0 = loss_delta(qu, fbw0)

    w_hz = [0.0, 0.0]
    f0_d, fbw_d = f0_hz, fbw0
    if nz == 0:
        syn = synthesize(o, rl_db, [], f0_hz=f0_hz, bw_hz=bw_hz)
        margins = compute_spec_margins(syn, qu, specs)
        zeros_out = []
    else:
        init = [complex(v) for v in
                heuristic_zero_layout(specs, f0_hz, fbw0, nz)]
        out = None
        for attempt in (0, 1):         # 第二遍关掉展宽再试
            try:
                out = optimize_real_zeros(
                    o, rl_db, f0_hz, bw_hz, qu, init, specs,
                    widen_max_hz=(wmax if attempt == 0 else 0.0),
                    quick=True)
                break
            except Exception:
                out = None
        if out is not None:
            # 第二遍起：就地精修（守门保证不劣于上一遍），最多 2 遍，
            # 插损/余量都不再明显变化就停（实测 2 遍即收敛）。
            cur = out
            for _ in range(2):
                try:
                    nxt = optimize_real_zeros(
                        o, rl_db, f0_hz, bw_hz, qu,
                        [complex(re, im) for re, im in cur["zeros"]],
                        specs, widen_max_hz=wmax,
                        widen_init_hz=tuple(cur.get("widen_hz",
                                                     (0.0, 0.0))),
                        polish=True)
                except Exception:
                    break
                prev = cur
                cur = nxt
                if (abs(nxt["il_req_db"] - prev["il_req_db"]) < 2e-3
                        and abs(nxt["worst_margin_db"]
                                - prev["worst_margin_db"]) < 0.05):
                    break
            out = cur
        if out is None:
            # 起点全灭：按初始布点综合，如实判定可行/不可行，别炸整个扫描
            init_c = list(init)
            try:
                syn = synthesize(o, rl_db, init_c, f0_hz=f0_hz, bw_hz=bw_hz)
            except Exception:
                syn = None
            if syn is None:
                return {
                    "order": o, "n_zeros": nz, "feasible": False,
                    "worst_margin_db": -999.0,
                    "il_center_db": 1e9,
                    "widen_mhz": [0.0, 0.0],
                    "fl_ghz": f_lo / 1e9, "fh_ghz": f_hi / 1e9,
                    "zeros": [[v.real, v.imag] for v in init_c],
                    "zeros_mhz": [omega_to_f_scalar(v.real, f0_hz,
                                                    fbw0) / 1e6
                                  for v in init_c],
                    "is_current": is_current,
                    "note": "寻优失败：已退回初始布点",
                }
            margins = compute_spec_margins(syn, qu, specs)
            delta_d = loss_delta(qu, fbw0)
            il = (_band_il(syn, f_lo, f_hi, delta_d)
                  if wmax > 1e-6 else _center_il(syn, delta0))
            return {
                "order": o, "n_zeros": nz,
                "feasible": all(r["ok"] for r in margins),
                "worst_margin_db": float(min(r["margin_db"]
                                             for r in margins)),
                "il_center_db": il,
                "widen_mhz": [0.0, 0.0],
                "fl_ghz": f_lo / 1e9, "fh_ghz": f_hi / 1e9,
                "zeros": [[v.real, v.imag] for v in init_c],
                "zeros_mhz": [omega_to_f_scalar(v.real, f0_hz, fbw0) / 1e6
                              for v in init_c],
                "is_current": is_current,
                "note": "寻优失败：已退回初始布点",
            }
        margins = out["margins"]
        zeros_out = out["zeros"]
        if "f0_hz" in out:
            f0_d, fbw_d = out["f0_hz"], out["fbw"]
            w_hz = out["widen_hz"]
    feasible = all(r["ok"] for r in margins)
    syn = synthesize(o, rl_db,
                     [complex(re, im) for re, im in zeros_out],
                     f0_hz=f0_d, bw_hz=fbw_d * f0_d)
    delta_d = loss_delta(qu, fbw_d)
    if wmax > 1e-6:
        il = _band_il(syn, f_lo, f_hi, delta_d)
    else:
        il = _center_il(syn, delta0)
    return {
        "order": o,
        "n_zeros": nz,
        "feasible": feasible,
        "worst_margin_db": float(min(r["margin_db"] for r in margins)),
        "il_center_db": il,
        "widen_mhz": [w_hz[0] / 1e6, w_hz[1] / 1e6],
        "fl_ghz": float((f_lo - w_hz[0]) / 1e9),
        "fh_ghz": float((f_hi + w_hz[1]) / 1e9),
        "zeros": zeros_out,
        "zeros_mhz": [omega_to_f_scalar(z[0], f0_d, fbw_d) / 1e6
                      for z in zeros_out if abs(z[1]) < 1e-9],
        "is_current": is_current,
    }


_BLAS_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def _run_rows(tasks: list[dict], workers: int) -> tuple[list[dict], int]:
    """跑完所有组合行。返回 (行列表, 实际并行进程数)。任何异常都回落串行。"""
    if workers <= 1 or len(tasks) <= 1:
        return [_explore_row(t) for t in tasks], 1
    try:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        # 子进程继承环境：强制 BLAS 单线程，否则 N 个进程各自开满线程会互相踩
        saved = {k: os.environ.get(k) for k in _BLAS_ENV}
        try:
            for k in _BLAS_ENV:
                os.environ[k] = "1"
            with ctx.Pool(min(workers, len(tasks))) as pool:
                rows = pool.map(_explore_row, tasks, chunksize=1)
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        return rows, min(workers, len(tasks))
    except Exception:                                       # noqa: BLE001
        # 进程池起不来（受限环境 / pickle 失败 / 子进程崩溃）：串行兜底，
        # 结果完全一样，只是慢。绝不让扫描因此失败。
        return [_explore_row(t) for t in tasks], 1


def explore_designs(order: int, rl_db: float, f0_hz: float, bw_hz: float,
                    qu: float, specs, nz_current: int = -1,
                    iters: int = 0, widen_max_hz: float = 0.0,
                    workers: int | None = None) -> dict:
    """设计空间扫描：阶数 n−1/n/n+1 × 实零点数 0..n 逐个寻优对比。

    每个组合两遍：先用候选起点族+探测筛选+快速 NM 粗寻优（widen_max_hz>0
    时同时允许展宽带宽降损），再从粗解就地精修（polish，守门保证不劣于
    粗解）；nz=0 直接综合全极点。返回按「可行优先、可行中插损最低在前、
    不可行按最差余量降序」排序的设计列表。展宽开启时插损统一按需求带内
    最差统计。iters 参数已废弃（保留兼容）。

    workers：并行进程数。None=自动（min(8, 逻辑核数, 组合数)），<=1 表示
    串行。各组合互相独立、无随机性，所以并行与串行结果逐位一致。
    """
    t_start = time.perf_counter()
    specs = [(float(a), float(b), float(d)) for a, b, d in specs]
    if not specs:
        raise ValueError("请先添加至少一条带外抑制指标")
    fbw0 = bw_hz / f0_hz
    f_lo, f_hi = required_band_edges(f0_hz, bw_hz)
    wmax = min(max(0.0, float(widen_max_hz)), 0.9 * f_lo)

    orders = []
    tasks = []
    for o in dict.fromkeys([order - 1, order, order + 1]):
        if o < 2 or o > 12:
            continue
        orders.append(o)
        for nz in range(0, o + 1):
            tasks.append({
                "o": o, "nz": nz, "order": order, "nz_current": nz_current,
                "rl_db": rl_db, "f0_hz": f0_hz, "bw_hz": bw_hz, "qu": qu,
                "specs": specs, "wmax": wmax, "f_lo": f_lo, "f_hi": f_hi,
            })

    if workers is None:
        workers = max(1, min(8, os.cpu_count() or 1, len(tasks)))
    designs, used = _run_rows(tasks, int(workers))

    feasible_rows = [d for d in designs if d["feasible"]]
    infeasible_rows = [d for d in designs if not d["feasible"]]
    # 次级键 (阶数, 零点数)：并列时顺序稳定，并行/串行输出完全一致
    feasible_rows.sort(key=lambda d: (d["il_center_db"], d["order"],
                                      d["n_zeros"]))
    infeasible_rows.sort(key=lambda d: (-d["worst_margin_db"], d["order"],
                                        d["n_zeros"]))
    sorted_rows = feasible_rows + infeasible_rows
    if feasible_rows:
        feasible_rows[0]["best"] = True
    return {
        "designs": sorted_rows,
        "orders": orders,
        "n_designs": len(designs),
        "widen_max_hz": float(wmax),
        "workers": used,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
    }
