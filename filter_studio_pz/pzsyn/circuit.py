"""snp 多端口 → 端接变换 → 电路调谐判断。

为什么需要这一层
----------------
HFSS 里给每个谐振腔加内部 lump port（50 Ω）导出 .s10p 后，**腔端口是被
50 Ω 端接的** —— 这等于把谐振器阻尼掉。所以直接把端口 1/2 的 S21 读出来会
得到 **-99 dB 的假象**（实测：全频段 |S21| ≤ 1.15e-5，能量逐级衰减
腔1 收到 86% → 腔2 收到 11% → 腔3 收到 0.15% → 腔4 及以后为 0）。

正确做法是把腔端口**开路**（Γ = +1）再折算回 2 端口响应：

    S_RR' = S_RR + S_RT · (Γ_T⁻¹ − S_TT)⁻¹ · S_TR

实测 8 腔全开路后得到干净的带通响应（通带 2.589~2.779 GHz、|S21| 峰值
0.9996、互易 3.2e-14、无源），验证了这条链路。

口径说明
--------
* R = 外部端口（下标 0/1，即 HFSS 的 in1/in2）
* T = 腔端口（下标 2..9，即 HFSS 的端口 3..10，对应 r1..r8）
* 端接阻抗 Z_T 的反射系数 Γ_T = (Z_T − Z0)/(Z_T + Z0)；开路 Z_T=∞ → Γ=+1
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np

from .snp import read_snp, s_to_y, normalize_admittance

__all__ = [
    "Terminated", "terminate", "cavity_resonances", "response_metrics",
    "CavityTuning", "tuning_from_snp", "DEFAULT_EXTERNAL", "DEFAULT_CAVITY",
]

# 8 腔模型：端口 1/2 是外部 Wave Port，端口 3..10 是腔内 Lumped Port
DEFAULT_EXTERNAL: tuple[int, ...] = (0, 1)
DEFAULT_CAVITY: tuple[int, ...] = tuple(range(2, 10))


# --------------------------------------------------------------------------
# 端接变换
# --------------------------------------------------------------------------
class Terminated:
    """端接变换后的 2 端口网络。"""

    def __init__(self, freq_hz: np.ndarray, s: np.ndarray,
                 gamma_t: np.ndarray | None = None,
                 ext: Sequence[int] = DEFAULT_EXTERNAL,
                 cav: Sequence[int] = DEFAULT_CAVITY,
                 z0: float = 50.0):
        self.freq_hz = np.asarray(freq_hz, float).ravel()
        self.s = np.asarray(s, complex)                    # (nf, 2, 2)
        self.gamma_t = gamma_t
        self.ext = tuple(ext)
        self.cav = tuple(cav)
        self.z0 = float(z0)

    # -- 便捷视图 ---------------------------------------------------------
    @property
    def f_ghz(self) -> np.ndarray:
        return self.freq_hz / 1.0e9

    @property
    def s11(self) -> np.ndarray:
        return self.s[:, 0, 0]

    @property
    def s21(self) -> np.ndarray:
        return self.s[:, 1, 0]

    @property
    def s22(self) -> np.ndarray:
        return self.s[:, 1, 1]

    def db(self, x: np.ndarray, floor: float = -140.0) -> np.ndarray:
        return np.maximum(20.0 * np.log10(np.abs(x) + 1.0e-30), floor)

    def check(self) -> dict:
        """互易性 / 无源性 / 端口数检查。"""
        nf = self.s.shape[0]
        asym = float(np.max(np.abs(self.s - np.swapaxes(self.s, 1, 2))))
        sv = np.linalg.svd(self.s, compute_uv=False)
        return {
            "nfreq": int(nf),
            "f_start_ghz": float(self.freq_hz[0] / 1e9),
            "f_stop_ghz": float(self.freq_hz[-1] / 1e9),
            "reciprocity": asym,
            "passivity_max_sv": float(np.max(sv)),
            "n_ports_src": len(self.ext) + len(self.cav),
        }


def terminate(freq_hz: np.ndarray, s_full: np.ndarray,
              gamma_t: np.ndarray | complex | None = None,
              ext: Sequence[int] = DEFAULT_EXTERNAL,
              cav: Sequence[int] = DEFAULT_CAVITY,
              z0: float = 50.0) -> Terminated:
    """把腔端口按给定反射系数端接，折算成外部端口的 S 矩阵。

    Parameters
    ----------
    s_full : (nf, N, N) complex —— 原始多端口 S（腔端口被 z0 端接）
    gamma_t : 腔端口的端接反射系数。None = **开路**（Γ=+1）。
        标量或 (len(cav),)。
    ext : 外部端口下标（默认 (0,1)）
    cav : 腔端口下标（默认 2..9）
    """
    s_full = np.asarray(s_full, complex)
    nf = s_full.shape[0]
    ext = tuple(ext)
    cav = tuple(cav)
    nt = len(cav)
    if gamma_t is None:
        g = np.ones(nt, complex)                       # 开路
    else:
        g = np.broadcast_to(np.asarray(gamma_t, complex), (nt,)).astype(complex)
    eye = np.eye(nt, dtype=complex)

    out = np.zeros((nf, len(ext), len(ext)), complex)
    for i in range(nf):
        m = s_full[i]
        srr = m[np.ix_(ext, ext)]
        srt = m[np.ix_(ext, cav)]
        str_ = m[np.ix_(cav, ext)]
        stt = m[np.ix_(cav, cav)]
        # (Γ⁻¹ − S_TT)⁻¹ ；Γ=0（短路）时退化为 −S_TT⁻¹
        with np.errstate(all="ignore"):
            a = np.diag(1.0 / g) - stt if np.all(np.abs(g) > 1e-12) else -stt
        out[i] = srr + srt @ np.linalg.solve(a, str_)
    return Terminated(freq_hz, out, gamma_t=g, ext=ext, cav=cav, z0=z0)


def _open_circuit_y(s_full: np.ndarray, ext: Sequence[int],
                    cav: Sequence[int]) -> np.ndarray:
    """腔端口开路、外部端口短路自然频率用的 Y 矩阵（腔端口的输入导纳）。

    这里给的是「腔 k 单独激励、其余腔端口全部开路」时的 Y_kk，
    其 Im 过零点 = 该腔的短路自然频率（对应耦合矩阵对角 M_kk）。
    """
    s_full = np.asarray(s_full, complex)
    nf = s_full.shape[0]
    out = np.zeros((nf, len(cav)), complex)
    for i in range(nf):
        m = s_full[i]
        stt = m[np.ix_(cav, cav)]
        # 腔端口全部开路时看到的导纳：Y = (I - S)(I + S)^-1 / z0 逐腔取对角
        a = np.eye(len(cav), dtype=complex) + stt
        b = np.eye(len(cav), dtype=complex) - stt
        t = np.linalg.solve(a.T, b.T).T
        out[i] = np.diag(t)
    return out


# --------------------------------------------------------------------------
# 各腔谐振频率
# --------------------------------------------------------------------------
def cavity_resonances(freq_hz: np.ndarray, s_full: np.ndarray,
                      cav: Sequence[int] = DEFAULT_CAVITY,
                      z0: float = 50.0) -> dict:
    """各腔谐振频率与 Q 线索。

    指标
    ----
    * ``y_zero``   : Im(Y_kk) 过零点 = 短路自然频率（腔频）
    * ``gd_peak``  : 群时延峰（谐振的可靠标志；<1 ns 说明端口没接在腔上）
    * ``s_min``    : |S_kk| 极小点
    """
    f = np.asarray(freq_hz, float).ravel()
    fg = f / 1.0e9
    cav = tuple(cav)
    yy = _open_circuit_y(np.asarray(s_full, complex), (), cav)

    rows = []
    for j, port in enumerate(cav):
        im = np.imag(yy[:, j])
        zc = []
        sg = np.sign(im)
        for i in range(len(im) - 1):
            if sg[i] != sg[i + 1] and sg[i] != 0 and abs(im[i]) < 50:
                t = im[i] / (im[i] - im[i + 1])
                zc.append(float(fg[i] + t * (fg[i + 1] - fg[i])))
        # 群时延
        ph = np.unwrap(np.angle(s_full[:, port, port]))
        gd = -np.diff(ph) / np.diff(2.0 * np.pi * f)
        ig = int(np.argmax(gd))
        a = np.abs(s_full[:, port, port])
        im_min = int(np.argmin(a))
        rows.append({
            "port": int(port + 1),
            "cavity": int(port - cav[0] + 1),
            "y_zero_ghz": zc,
            "gd_peak_ns": float(gd[ig] * 1.0e9),
            "gd_peak_ghz": float(fg[ig]),
            "s_abs_min": float(a[im_min]),
            "s_abs_min_ghz": float(fg[im_min]),
            "y_im_range": [float(im.min()), float(im.max())],
        })
    return {"rows": rows, "f_ghz": fg}


# --------------------------------------------------------------------------
# 响应指标
# --------------------------------------------------------------------------
def response_metrics(term: Terminated, band_db: float = -3.0) -> dict:
    """通带 / 阻带 / 纹波 / 零点。"""
    fg = term.f_ghz
    a = term.db(term.s21)
    r = term.db(term.s11)

    m = a > band_db
    if int(np.count_nonzero(m)) >= 2:
        f_lo, f_hi = float(fg[m][0]), float(fg[m][-1])
    else:
        f_lo = f_hi = float("nan")
    bw = (f_hi - f_lo) * 1.0e3 if f_lo == f_lo else float("nan")
    fc = 0.5 * (f_lo + f_hi) if f_lo == f_lo else float("nan")
    fbw = (f_hi - f_lo) / fc if f_lo == f_lo and fc > 0 else float("nan")

    ripple = float(a[m].max() - a[m].min()) if int(np.count_nonzero(m)) >= 2 else float("nan")
    rl_max = float(r[m].max()) if int(np.count_nonzero(m)) >= 2 else float("nan")
    rl_min = float(r[m].min()) if int(np.count_nonzero(m)) >= 2 else float("nan")

    # 回波损耗极小点（等波纹带内的匹配点）
    pk = [i for i in range(1, len(r) - 1)
          if r[i] < r[i - 1] and r[i] < r[i + 1] and r[i] < -6.0]
    # 传输零点：带外 |S21| 极小
    zr = [i for i in range(1, len(a) - 1)
          if a[i] < a[i - 1] and a[i] < a[i + 1] and a[i] < -20.0
          and (not np.isfinite(f_lo) or fg[i] < f_lo - 1e-9 or fg[i] > f_hi + 1e-9)]

    return {
        "band_db": float(band_db),
        "f_lo_ghz": f_lo, "f_hi_ghz": f_hi,
        "bw_mhz": bw, "fc_ghz": fc, "fbw": fbw,
        "ripple_db": ripple,
        "rl_max_db": rl_max, "rl_min_db": rl_min,
        "s21_peak_db": float(a.max()),
        "s21_peak_ghz": float(fg[int(np.argmax(a))]),
        "rl_peaks": [{"f_ghz": float(fg[i]), "db": float(r[i])} for i in pk],
        "tx_zeros": [{"f_ghz": float(fg[i]), "db": float(a[i])} for i in zr],
    }


# --------------------------------------------------------------------------
# 调谐判断
# --------------------------------------------------------------------------
class CavityTuning:
    """目标 vs 实测的逐腔调谐建议。"""

    def __init__(self, items: list[dict], target: dict, measured: dict):
        self.items = items
        self.target = target
        self.measured = measured

    def as_dict(self) -> dict:
        return {"items": self.items, "target": self.target,
                "measured": self.measured}


def tuning_from_snp(freq_hz: np.ndarray, s_full: np.ndarray,
                    n: int = 8, fc_hz: float = 2.70e9, bw_hz: float = 190e6,
                    ext: Sequence[int] = DEFAULT_EXTERNAL,
                    cav: Sequence[int] = DEFAULT_CAVITY,
                    z0: float = 50.0) -> dict:
    """从 snp 提取逐腔调谐建议。

    做法：腔端口开路 → 得到 2 端口响应 → 读通带中心/带宽 → 与目标比。
    再用各腔的 Im(Y_kk) 过零点定位腔频，与「通带内应均匀分布」的目标比。

    注意：这是**判断**，不是精确提取。腔间耦合会移动各腔的短路自然频率，
    逐腔绝对值只能当方向参考。
    """
    term = terminate(freq_hz, s_full, gamma_t=None, ext=ext, cav=cav, z0=z0)
    met = response_metrics(term)
    res = cavity_resonances(freq_hz, s_full, cav=cav, z0=z0)

    f_lo = fc_hz - 0.5 * bw_hz
    f_hi = fc_hz + 0.5 * bw_hz
    fbw_t = bw_hz / fc_hz
    items = []
    for row in res["rows"]:
        zs = row["y_zero_ghz"]
        in_band = [z for z in zs if f_lo * 1e-9 <= z <= f_hi * 1e-9]
        f_meas = in_band[0] if in_band else (zs[0] if zs else float("nan"))
        # 目标：n 个腔在通带内按切比雪夫分布近似均匀铺开
        k = row["cavity"]
        f_tgt = (f_lo + (k - 0.5) / n * bw_hz) * 1e-9
        df_mhz = (f_meas - f_tgt) * 1.0e3 if f_meas == f_meas else float("nan")
        # 归一化到 Ω 域的失谐量
        om = (f_meas * 1e9 - fc_hz) / (0.5 * bw_hz) if f_meas == f_meas else float("nan")
        items.append({
            "cavity": k,
            "port": row["port"],
            "f_meas_ghz": float(f_meas) if f_meas == f_meas else None,
            "f_target_ghz": float(f_tgt),
            "df_mhz": float(df_mhz) if df_mhz == df_mhz else None,
            "omega": float(om) if om == om else None,
            "gd_peak_ns": row["gd_peak_ns"],
            "on_cavity": bool(row["gd_peak_ns"] > 3.0),
            "y_zero_ghz": zs,
            "note": ("谐振正常" if row["gd_peak_ns"] > 3.0
                     else "群时延 <3 ns，端口可能没接在谐振腔上"),
        })

    target = {"n": n, "fc_ghz": fc_hz / 1e9, "bw_mhz": bw_hz / 1e6,
              "fbw": fbw_t, "f_lo_ghz": f_lo / 1e9, "f_hi_ghz": f_hi / 1e9}
    measured = dict(met)
    measured["check"] = term.check()
    return CavityTuning(items, target, measured).as_dict()


# --------------------------------------------------------------------------
# 一站式入口
# --------------------------------------------------------------------------
def analyze_snp(path: str, n_ports: int | None = None,
                gamma_t=None, ext: Sequence[int] = DEFAULT_EXTERNAL,
                cav: Sequence[int] = DEFAULT_CAVITY, z0: float = 50.0,
                n: int = 8, fc_hz: float = 2.70e9,
                bw_hz: float = 190e6) -> dict:
    """读 .sNp → 端接 → 指标 + 调谐 + 曲线。"""
    f, s, ref = read_snp(path, n_ports=n_ports)
    z0 = float(ref) if z0 is None else float(z0)
    term = terminate(f, s, gamma_t=gamma_t, ext=ext, cav=cav, z0=z0)
    met = response_metrics(term)
    tun = tuning_from_snp(f, s, n=n, fc_hz=fc_hz, bw_hz=bw_hz,
                          ext=ext, cav=cav, z0=z0)
    step = max(1, f.size // 400)
    idx = np.arange(0, f.size, step)
    return {
        "path": path,
        "n_ports": int(s.shape[-1]),
        "z0": z0,
        "external_ports": [int(p + 1) for p in ext],
        "cavity_ports": [int(p + 1) for p in cav],
        "termination": ("open" if gamma_t is None else "custom"),
        "metrics": met,
        "tuning": tun,
        "check": term.check(),
        "curve": {
            "f_ghz": [float(v) for v in term.f_ghz[idx]],
            "s11_db": [float(v) for v in term.db(term.s11)[idx]],
            "s21_db": [float(v) for v in term.db(term.s21)[idx]],
            "s22_db": [float(v) for v in term.db(term.s22)[idx]],
        },
    }
