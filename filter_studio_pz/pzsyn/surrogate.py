"""ASM 的粗模型：**腔块代理**（surrogate）。

为什么不用「提取矩阵 + ``cm_response``」
---------------------------------------
2026-12-06 实测（8 腔 Project1，154 个 snp 全量复盘）：

* 「提取矩阵 → N+2 矩阵 → ``cm_response``」这条链**复现不了真实响应** ——
  带内幅度 rms|S11| 0.20~0.41，零点结构都不对（提取电路总有 2 个传输零点，
  真实只有 1 个）。矩阵代理排序完全失效，闭环因此永远不收敛。
* 判决实验（``out/_rebuild_diag.py``）把病灶定位到两处，**都不是提取噪声**：

  1. **Re(Y) 被当成常数**。腔 1 / 腔 N 的 ``Re(Y_ii)`` 在带内 0.198~1.014
     变化（外部负载经馈线+耦合孔的频率相关加载），而抽头一直按
     ``|M_S1| = sqrt(Re(Y_11)/C_11)`` 取常数。
     实测：「Im 模型 + 实测 Re」重建 rms|S11| **0.057**（贴住真实），
     「Re 取常数」重建 **0.222** 且响应非无源（|S11|>1）。
  2. **非对角斜率（Ω 相关耦合）不能丢**。只保留对角斜率（标准耦合矩阵形式）
     重建 rms 从 0.057 恶化到 **0.21**。

于是粗模型改成「实测外部块 + 参数化腔块」的**重建**：

    Y_full_model = T · [ Y_ee 实测 | Y_ec 实测 ] · T
                   [ Y_ce 实测 | Y_cc 模型  ]
    A = Y_full_model + R,   S11 = −1 + 2[A⁻¹]_SS,  S21 = 2[A⁻¹]_LS

* ``Y_cc 模型 = (Im 线性 + Re 二次 拟合的腔块) + corr``，``corr`` 是实测的
  抽头修正 ``Y_cc − Y_cav``（外部块实测，所以馈线/色散原样保留）。
* **抽头 = 端口理想变压器**（匝数比 n）：``Y' = T·Y·T``，``T = diag(n_S,1..,1,n_L)``。
  无源性由变压器保证；直接缩放端口-腔互导纳会破坏无源性（实测 t=1.2 就全反射）。
* 可调参数只有设计相关的那些：腔频 Ω_k、腔间耦合 M'_ik、抽头 n_S/n_L。
  其余全部冻结在实测值。

参数向量 ``p`` 的布局（由 ``entries`` 决定，**单位尽量用 x_c**）::

    p = [ 每个 res 条目的 Ω_k | 每个 coup 条目的 M'_ik | n_S, n_L ]

x_c 口径与 ``asm_hfss.xc_from_meas`` 保持一致（Ω_k = −M_kk/C_kk、
M'_ik = M_ik/sqrt(C_ii·C_kk)、|M_S1| = sqrt(G_11/C_11)），所以 ASM 的
B 矩阵、信赖域、判决都不用改 —— 只换「粗模型响应」这一环。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

__all__ = ["Surrogate", "build_surrogate", "DEFAULT_SPAN", "DEFAULT_FIT_SPAN"]

#: 代理建模窗口（Ω）。线性模型只在带内成立，窗口外外推不可信。
DEFAULT_SPAN = 1.5
#: 拟合残差窗口（Ω）
DEFAULT_FIT_SPAN = 1.2


def _db(x):
    return 20.0 * np.log10(np.maximum(np.abs(x), 1e-12))


def _rms(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


@dataclass
class Surrogate:
    """一次 snp 仿真提取出的代理模型（frozen 部分 + 可调参数）。"""

    omega: np.ndarray            # (nf,) 窗口内 Ω
    f_hz: np.ndarray             # (nf,)
    y_full: np.ndarray           # (nf, n2, n2) 实测归一化导纳（节点序 S,1..N,L）
    cav: list                    # 腔节点下标
    ext: list                    # 外部端口节点下标
    m: np.ndarray                # (n, n) Im(Y) 的截距
    c: np.ndarray                # (n, n) Im(Y) 的斜率
    re_poly: np.ndarray          # (n, n, deg+1) Re(Y) 的多项式系数
    base: np.ndarray             # (nf, n, n) 腔块模型（p = 实测值时）
    corr: np.ndarray             # (nf, n, n) 实测抽头修正 Y_cc − Y_cav
    yee: np.ndarray              # (nf, 2, 2)
    yce: np.ndarray              # (nf, n, 2)
    yec: np.ndarray              # (nf, 2, n)
    om_res: np.ndarray           # (n,) 腔谐振 Ω_k = −M_kk/C_kk
    c_diag: np.ndarray           # (n,) 腔对角斜率
    msf: np.ndarray              # (n, n) M'_ik = M_ik/sqrt(C_ii·C_kk)
    loading: np.ndarray          # (n,) 带内平均 Re(Y_ii)
    resid: np.ndarray = None     # (n, n) Im(Y) 线性回归残差
    resid_max: float = 0.0
    warnings: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------------
    @property
    def n(self) -> int:
        return len(self.cav)

    @property
    def n2(self) -> int:
        return int(self.y_full.shape[-1])

    # ------------------------------------------------------------------
    def _layout(self, entries):
        """entries（N+2 下标）-> (类型, 腔块下标) 列表 + 各类型的位置。"""
        n = self.n
        kinds, res, coup, tap = [], [], [], []
        for j, e in enumerate(entries):
            i, k = int(e[0]), int(e[1])
            if i == k and 1 <= i <= n:
                kinds.append(("res", i - 1))
                res.append((j, i - 1))
            elif (i == 0 and 1 <= k <= n) or (k == n + 1 and 1 <= i <= n):
                idx = (k - 1) if i == 0 else (i - 1)
                kinds.append(("tap", idx))
                tap.append((j, idx))
            elif 1 <= i <= n and 1 <= k <= n:
                kinds.append(("coup", (i - 1, k - 1)))
                coup.append((j, (i - 1, k - 1)))
            else:
                kinds.append(("skip", None))
        return kinds, res, coup, tap

    # ------------------------------------------------------------------
    def xc(self, entries) -> np.ndarray:
        """实测 x_c（与 ``asm_hfss.xc_from_meas`` 同口径）。"""
        out = np.zeros(len(entries), float)
        for j, (kind, idx) in enumerate(self._layout(entries)[0]):
            if kind == "res":
                out[j] = float(self.om_res[idx])
            elif kind == "tap":
                out[j] = self._tap_xc(idx, float(self.loading[idx]))
            elif kind == "coup":
                out[j] = float(self.msf[idx[0], idx[1]])
        return out

    def _tap_xc(self, cav_idx: int, loading: float) -> float:
        cjj = float(self.c_diag[cav_idx])
        return math.sqrt(loading / cjj) if (cjj > 1e-9 and loading > 0) else 0.0

    # ------------------------------------------------------------------
    def p0(self, entries) -> np.ndarray:
        """代理参数初值（= 实测值）。"""
        _k, res, coup, _t = self._layout(entries)
        return np.concatenate([
            [self.om_res[idx] for _j, idx in res],
            [self.msf[i, k] for _j, (i, k) in coup],
            [1.0, 1.0],
        ]).astype(float)

    def bounds(self, entries, *, sign_lock: bool = True,
               res_span: float = 3.0, coup_span: float = 3.0,
               tap_span: float = 3.0) -> tuple:
        """可调参数的上下界（res/coup 用 x_c 单位，符号锁只允许同号）。"""
        _k, res, coup, _t = self._layout(entries)
        lo, hi = [], []
        for _j, idx in res:
            v = float(self.om_res[idx])
            lo.append(v - float(res_span))
            hi.append(v + float(res_span))
        for _j, (i, k) in coup:
            v = float(self.msf[i, k])
            if sign_lock and v > 1e-12:
                lo.append(0.0)
                hi.append(max(2.0 * abs(v), float(coup_span)))
            elif sign_lock and v < -1e-12:
                lo.append(min(-2.0 * abs(v), -float(coup_span)))
                hi.append(0.0)
            else:
                lo.append(v - float(coup_span))
                hi.append(v + float(coup_span))
        lo += [1.0 / float(tap_span)] * 2
        hi += [float(tap_span)] * 2
        return np.asarray(lo, float), np.asarray(hi, float)

    # ------------------------------------------------------------------
    def response(self, p, entries) -> tuple:
        """代理参数 -> (S11, S21)，腔端口开路口径（与真实 snp 逐位可比）。"""
        _k, res, coup, _t = self._layout(entries)
        om = self.omega
        yc = self.base.copy()
        for slot, (_j, idx) in enumerate(res):
            yc[:, idx, idx] += 1j * self.c_diag[idx] * (self.om_res[idx]
                                                        - p[slot])
        base_slot = len(res)
        for slot, (_j, (i, k)) in enumerate(coup):
            target = float(p[base_slot + slot])
            cur = float(self.msf[i, k])
            if abs(cur) < 1e-12:
                continue
            s = target / cur
            d = 1j * (s - 1.0) * (self.m[i, k] + om * self.c[i, k])
            yc[:, i, k] += d
            yc[:, k, i] += d
        ns, nl = float(p[-2]), float(p[-1])
        y = self.y_full.copy()
        idx_c = np.array(self.cav)
        y[:, idx_c[:, None], idx_c[None, :]] = yc + self.corr
        e0, e1 = self.ext[0], self.ext[-1]
        y[:, self.cav, e0] = self.yce[:, :, 0] * ns
        y[:, e0, self.cav] = self.yec[:, 0, :] * ns
        y[:, e0, e0] = self.yee[:, 0, 0] * ns * ns
        y[:, self.cav, e1] = self.yce[:, :, 1] * nl
        y[:, e1, self.cav] = self.yec[:, 1, :] * nl
        y[:, e1, e1] = self.yee[:, 1, 1] * nl * nl
        y[:, e0, e1] = self.yee[:, 0, 1] * ns * nl
        y[:, e1, e0] = self.yee[:, 1, 0] * ns * nl
        a = y
        for e in (e0, e1):
            a[:, e, e] += 1.0
        ap = np.linalg.inv(a)
        return -1.0 + 2.0 * ap[:, e0, e0], 2.0 * ap[:, e1, e0]

    # ------------------------------------------------------------------
    def implied_loading(self, ns: float, nl: float) -> np.ndarray:
        """给定抽头匝数比，代理隐含的腔块带内平均 Re(Y_ii)（= 加载电导）。"""
        ycc = self.base + self.corr
        scale = np.array([ns, nl])
        yee = self.yee * (scale[None, :, None] * scale[None, None, :])
        yce = self.yce * scale[None, None, :]
        yec = self.yec * scale[None, :, None]
        out = np.zeros(self.n)
        for i in range(self.omega.size):
            g = np.linalg.inv(yee[i] + np.eye(2))
            corr = yce[i] @ g @ yec[i]
            out += np.real(np.diag(ycc[i] - corr))
        return out / self.omega.size

    def xc_from_p(self, p, entries) -> np.ndarray:
        """代理参数 -> x_c（把 n 换算回加载电导口径）。"""
        _k, res, coup, tap = self._layout(entries)
        out = np.zeros(len(entries), float)
        for slot, (j, idx) in enumerate(res):
            out[j] = float(p[slot])
        base_slot = len(res)
        for slot, (j, (i, k)) in enumerate(coup):
            out[j] = float(p[base_slot + slot])
        if tap:
            loads = self.implied_loading(float(p[-2]), float(p[-1]))
            for j, idx in tap:
                out[j] = self._tap_xc(idx, float(loads[idx]))
        return out

    def p_from_xc(self, xc, entries) -> np.ndarray:
        """x_c -> 代理参数。抽头按 ``G ∝ 1/n²``（实测 |Y_SS| 很大时成立）换算。"""
        _k, res, coup, tap = self._layout(entries)
        p = self.p0(entries)
        for slot, (j, _idx) in enumerate(res):
            p[slot] = float(xc[j])
        base_slot = len(res)
        for slot, (j, _pair) in enumerate(coup):
            p[base_slot + slot] = float(xc[j])
        for slot, (j, idx) in enumerate(tap[:2]):
            g_new = float(xc[j]) ** 2 * float(self.c_diag[idx])
            g_base = float(self.loading[idx])
            p[len(p) - 2 + slot] = (math.sqrt(g_base / g_new)
                                    if g_new > 1e-12 else 1.0)
        return p

    # ------------------------------------------------------------------
    def ok_flags(self, entries, tol: float = 0.2) -> list:
        """逐条目「本轮是否可信」—— 与 ``xc_from_meas`` 同口径（残差判据）。"""
        flags = []
        for kind, idx in self._layout(entries)[0]:
            if kind == "res" or kind == "tap":
                r = float(self.resid[idx, idx]) if self.resid is not None else 0.0
                cjj = float(self.c_diag[idx])
                flags.append(bool(r <= tol and cjj > 1e-9))
            elif kind == "coup":
                r = (float(self.resid[idx[0], idx[1]])
                     if self.resid is not None else 0.0)
                flags.append(bool(r <= tol and np.isfinite(self.msf[idx])))
            else:
                flags.append(False)
        return flags

    def notes(self, entries) -> list:
        """逐条目的口径说明（给 GUI 用）。"""
        out = []
        for kind, idx in self._layout(entries)[0]:
            if kind == "res":
                out.append(f"Ω_k=−M_kk/C_kk，C_kk={self.c_diag[idx]:.3f}")
            elif kind == "tap":
                out.append("|M|=√(Re(Y)/C)，只有模长")
            elif kind == "coup":
                out.append("M'=M/√(C_ii·C_kk)")
            else:
                out.append("未绑定")
        return out

    # ------------------------------------------------------------------
    def fit(self, entries, s11_ideal, s21_ideal, *, band: float = 1.0,
            fit_span: float = DEFAULT_FIT_SPAN, max_nfev: int = 3000,
            sign_lock: bool = True, res_span: float = 3.0,
            coup_span: float = 3.0, tap_span: float = 3.0,
            xc_bounds: dict | None = None) -> dict:
        """调可调参数让代理响应逼近理想幅度响应。

        ``xc_bounds`` : {条目: (lo, hi)}，**x_c 单位**的显式可达域（GUI 绑定表
        的 xc_lo/xc_hi）。res / coup 直接覆盖；抽头按 ``G = x_c²·C`` 换算成
        匝数比 n 的界（n 随 x_c 单调递减，所以上下界要交换）。

        返回 dict：p / xc / s11 / s21 / nfev / converged / cost /
        tuned_s11_worst_db / tuned_s21_min_db / bounds / warnings
        """
        from scipy.optimize import least_squares

        p0 = self.p0(entries)
        lo, hi = self.bounds(entries, sign_lock=sign_lock, res_span=res_span,
                             coup_span=coup_span, tap_span=tap_span)
        if xc_bounds:
            self._apply_xc_bounds(entries, xc_bounds, lo, hi)
        if not np.all(np.isfinite(p0)):
            return {"ok": False, "p": p0, "xc": self.xc(entries),
                    "s11": None, "s21": None, "nfev": 0, "cost": float("nan"),
                    "converged": False, "bounds": list(zip(lo, hi)),
                    "warnings": ["代理初值含 NaN：实测提取失败，无法拟合。"]}
        p0 = np.clip(p0, lo + 1e-9, hi - 1e-9)

        fitm = np.abs(self.omega) <= float(fit_span)
        inb = np.abs(self.omega) <= float(band)
        t11 = np.abs(np.asarray(s11_ideal, complex))
        t21 = np.abs(np.asarray(s21_ideal, complex))

        def resid(p):
            s11, s21 = self.response(p, entries)
            return np.concatenate([np.abs(s11[fitm]) - t11[fitm],
                                   np.abs(s21[fitm]) - t21[fitm]])

        warnings = list(self.warnings)
        try:
            sol = least_squares(resid, p0, bounds=(lo, hi), x_scale="jac",
                                max_nfev=int(max_nfev))
            pf, nfev, cost = sol.x, int(sol.nfev), float(sol.cost)
            converged = bool(sol.status > 0)
            if not converged:
                warnings.append(f"代理拟合未收敛（nfev={nfev}）。")
        except Exception as exc:                                   # noqa: BLE001
            warnings.append(f"代理拟合失败：{type(exc).__name__}: {exc}")
            pf, nfev, cost, converged = p0, 0, float("nan"), False
        s11, s21 = self.response(pf, entries)
        return {
            "ok": True, "p": pf, "xc": self.xc_from_p(pf, entries),
            "s11": s11, "s21": s21, "nfev": nfev, "cost": cost,
            "converged": converged,
            "bounds": [[float(a), float(b)] for a, b in zip(lo, hi)],
            "tuned_s11_worst_db": float(np.max(_db(s11[inb]))),
            "tuned_s21_min_db": float(np.min(_db(s21[inb]))),
            "tuned_vs_ideal_s11_rms": _rms(np.abs(s11[inb]), t11[inb]),
            "tuned_vs_ideal_s21_rms": _rms(np.abs(s21[inb]), t21[inb]),
            "warnings": warnings,
        }

    def _apply_xc_bounds(self, entries, xc_bounds, lo, hi) -> None:
        """把 x_c 单位的显式界写进 (lo, hi)（就地修改）。

        scipy 的 least_squares 不接受无穷界，所以 ±inf 一律夹到 ±_BIG。
        """
        _k, res, coup, tap = self._layout(entries)
        keys = {tuple(int(v) for v in e): tuple(b) for e, b in xc_bounds.items()}
        big = 1.0e3

        def _fin(v, default):
            if v is None or not np.isfinite(float(v)):
                return default
            return float(v)

        for slot, (j, _idx) in enumerate(res):
            b = keys.get(tuple(int(v) for v in entries[j]))
            if b:
                lo[slot] = _fin(b[0], -big)
                hi[slot] = _fin(b[1], big)
        base_slot = len(res)
        for slot, (j, _pair) in enumerate(coup):
            b = keys.get(tuple(int(v) for v in entries[j]))
            if b:
                lo[base_slot + slot] = _fin(b[0], -big)
                hi[base_slot + slot] = _fin(b[1], big)
        for slot, (j, idx) in enumerate(tap[:2]):
            b = keys.get(tuple(int(v) for v in entries[j]))
            if not b:
                continue
            cjj = float(self.c_diag[idx])
            g_base = float(self.loading[idx])
            pos = len(lo) - 2 + slot
            x_lo, x_hi = _fin(b[0], 0.0), _fin(b[1], big)
            # G = x_c²·C，n = sqrt(G_base/G) —— n 随 x_c 递减，上下界交换
            g_hi, g_lo = x_hi ** 2 * cjj, x_lo ** 2 * cjj
            n_lo = math.sqrt(g_base / g_hi) if g_hi > 1e-12 else 0.0
            n_hi = math.sqrt(g_base / g_lo) if g_lo > 1e-12 else big
            lo[pos] = max(1e-6, n_lo)
            hi[pos] = min(big, n_hi)
            if lo[pos] > hi[pos]:
                lo[pos], hi[pos] = hi[pos], lo[pos]


def build_surrogate(path: str, f0_hz: float, bw_hz: float, *,
                    span: float = DEFAULT_SPAN, mode: str = "term",
                    n_ports: int | None = None,
                    re_deg: int = 2) -> Surrogate:
    """读 .sNp → 腔块代理模型。

    窗口内频点太少时抛 ``ValueError`` —— 宁可报错也不要拿全频带去拟合
    （见 ``extract_xc`` 的教训：目标频带落在扫频范围外时会得到一堆垃圾）。
    """
    from .hfss import reduce_external, snp_to_ynorm
    from .poly import f_to_omega
    from .ymatrix import coupling_from_ybare

    f, y_full, _ref = snp_to_ynorm(path, n_ports=n_ports)
    fbw = float(bw_hz) / float(f0_hz)
    om = f_to_omega(f, f0_hz, fbw)
    mask = np.abs(om) <= float(span)
    n_in = int(np.count_nonzero(mask))
    if n_in < 8:
        raise ValueError(
            f"目标频带超出 snp 扫频范围：|Ω|≤{span:g} 内只有 {n_in} 个频点"
            f"（扫频 {f.min() / 1e9:.3f}–{f.max() / 1e9:.3f} GHz，"
            f"目标 f0={f0_hz / 1e9:.4f} GHz / BW={bw_hz / 1e6:.1f} MHz）")
    omm = om[mask]
    yf = y_full[mask]
    n2 = int(yf.shape[-1])
    cav = list(range(1, n2 - 1))
    ext = [0, n2 - 1]
    n = len(cav)

    y_cav = reduce_external(yf, mode=mode)
    res = coupling_from_ybare(y_cav, omm)
    m = np.asarray(res["m"], float)
    c = np.asarray(res["c"], float)
    re_const = np.asarray(res["re_const"], float)
    resid = np.asarray(res["resid"], float)

    re_poly = np.zeros((n, n, int(re_deg) + 1))
    re_fit = np.empty((omm.size, n, n))
    for i in range(n):
        for k in range(n):
            cf = np.polyfit(omm, np.real(y_cav[:, i, k]), int(re_deg))
            re_poly[i, k, :] = cf
            re_fit[:, i, k] = np.polyval(cf, omm)
    im_fit = m[None, :, :] + omm[:, None, None] * c[None, :, :]
    base = re_fit + 1j * im_fit

    idx_c = np.array(cav)
    y_cc = yf[:, idx_c[:, None], idx_c[None, :]]
    corr = y_cc - y_cav
    yee = yf[:, ext, :][:, :, ext]
    yce = yf[:, cav, :][:, :, ext]
    yec = yf[:, ext, :][:, :, cav]

    c_diag = np.diag(c).copy()
    om_res = np.array([(-m[j, j] / c[j, j]) if c[j, j] > 1e-9 else 0.0
                       for j in range(n)], float)
    d = np.sqrt(np.maximum(np.diag(c), 0.0))
    msf = np.full((n, n), np.nan)
    for i in range(n):
        for k in range(n):
            den = d[i] * d[k]
            if den > 1e-9:
                msf[i, k] = m[i, k] / den

    # 符号规范：主线耦合全正（与 ``matrix.canonicalize_signs`` 同规则，但这里
    # 作用在腔块上）。腔节点符号翻转 = 对腔块做 D·Y·D、对端口-腔块做 D·Y，
    # **外部端口响应不变**（腔是内部节点，I_c=0），所以可以放心翻。
    # 不做这一步的话，实测 x_c 与综合目标 x_c* 会差一个负号，闭环往反方向调。
    s = np.ones(n)
    for k in range(n - 1):
        s[k + 1] = -s[k] if msf[k, k + 1] < 0.0 else s[k]
    if np.any(s < 0):
        base = base * s[None, :, None] * s[None, None, :]
        corr = corr * s[None, :, None] * s[None, None, :]
        m = m * s[:, None] * s[None, :]
        c = c * s[:, None] * s[None, :]
        msf = msf * s[:, None] * s[None, :]
        yce = yce * s[None, :, None]
        yec = yec * s[None, None, :]

    warnings: list[str] = []
    if np.any(c_diag <= 0):
        warnings.append("腔对角斜率出现非正值：端口参考面/馈线效应，"
                        "对应腔的条目不可信。")
    if mode != "term":
        warnings.append(f"外部端口口径为 {mode}：实测只有 term 干净。")
    return Surrogate(
        omega=omm, f_hz=f[mask], y_full=yf, cav=cav, ext=ext,
        m=m, c=c, re_poly=re_poly, base=base, corr=corr,
        yee=yee, yce=yce, yec=yec,
        om_res=om_res, c_diag=c_diag, msf=msf,
        loading=np.diag(re_const).copy(), resid=resid,
        resid_max=float(np.max(resid)), warnings=warnings,
        meta={"path": path, "span": float(span), "mode": mode,
              "n_in_window": n_in, "fbw": fbw, "signs": s.tolist()},
    )
