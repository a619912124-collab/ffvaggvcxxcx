"""Touchstone (.s2p) 读取器 —— 移植自 filter_studio_v3/filtersyn/hfss/s2p.py。

保留 v3 里用真金白银换来的两条经验：
  * `#` 选项行的参考阻抗可以缺失（HFSS 同一设计两次导出会不一致），
    绝不能用「必须以 R <数字> 结尾」的正则去解析；
  * 频率单位读错是**静默**失败（GHz 当 Hz 读，文件照样能解析、照样能拟合），
    所以必须用已知工作频带做锚点做单位救援，并对不可能的网格直接拒绝。

纯 numpy，不依赖 pyaedt，实测 VNA 数据同样可用。
"""
from __future__ import annotations

import re

import numpy as np

_FREQ_UNITS = {"hz": 1.0, "khz": 1.0e3, "mhz": 1.0e6, "ghz": 1.0e9}
_PARAMS = ("s", "y", "z", "g", "h")
_FORMATS = ("db", "ma", "ri")

# 合理的射频扫频范围；落在这个范围之外的网格一定不是扫频（多半是单位读错）
FREQ_MIN_HZ = 1.0e3
FREQ_MAX_HZ = 1.0e14

# 文件没声明单位、或声明的单位与数字明显矛盾时，依次尝试的十倍频因子
UNIT_RESCUE = (1.0e9, 1.0e-9, 1.0e6, 1.0e-6, 1.0e3, 1.0e-3)


def _parse_option_line(line):
    """Touchstone 选项行 -> (频率倍率, 参数类型, 格式, 参考阻抗)，解析不出返回 None。

    各字段都是可选的，所以按位置读，参考阻抗在剩余部分里**搜索**而不是
    强制要求出现在末尾。
    """
    toks = line.lstrip("#").split()
    if not toks:
        return None
    mult, param, fmt, ref = 1.0e9, "s", "ma", 50.0
    i = 0
    if toks[i].lower() in _FREQ_UNITS:
        mult = _FREQ_UNITS[toks[i].lower()]
        i += 1
    if i < len(toks) and toks[i].lower() in _PARAMS:
        param = toks[i].lower()
        i += 1
    if i < len(toks) and toks[i].lower() in _FORMATS:
        fmt = toks[i].lower()
        i += 1
    m = re.search(r"(?:^|\s)r\s*([0-9]*\.?[0-9]+)", " ".join(toks[i:]), re.I)
    if m:
        try:
            ref = float(m.group(1))
        except ValueError:
            pass
    return mult, param, fmt, ref


def _covers_band(freq, band_hz):
    """这个网格是否可能属于 band_hz（两侧各留 2 倍余量）。"""
    lo, hi = float(band_hz[0]), float(band_hz[1])
    f = np.asarray(freq, float)
    return bool(f.size and f.max() >= lo * 0.5 and f.min() <= hi * 2.0)


def _resolve_frequency_grid(freq, path, opt_line, band_hz, note):
    """以工作频带为锚点做单位救援 -> 最终 Hz 网格。"""
    f = np.asarray(freq, float)
    if band_hz is None:
        return f
    if (_covers_band(f, band_hz) and f.min() > 0.0
            and f.min() >= FREQ_MIN_HZ and f.max() <= FREQ_MAX_HZ):
        return f
    for sc in UNIT_RESCUE:
        cand = f * sc
        if (cand.size and cand.min() > 0.0
                and cand.min() >= FREQ_MIN_HZ and cand.max() <= FREQ_MAX_HZ
                and _covers_band(cand, band_hz)):
            if note is not None:
                note["scale"] = sc
            return cand
    where = f"（选项行 {opt_line!r}）" if opt_line else "（文件没有 # 选项行）"
    raise ValueError(
        f"{path}: 频率网格 {float(f.min()):.6g} … {float(f.max()):.6g} Hz "
        f"无法对应已知工作频带 {float(band_hz[0]):.6g} … {float(band_hz[1]):.6g} Hz"
        f"{where}，所有可能的单位换算都试过了仍不匹配")


def _check_frequency_grid(freq, path, opt_line=None):
    """拒绝不可能是射频扫频的频率网格（单位读错的唯一可靠探针）。"""
    f = np.asarray(freq, float)
    if f.size == 0 or not np.all(np.isfinite(f)):
        raise ValueError(f"{path}: 频率列含非有限值")
    lo, hi = float(f.min()), float(f.max())
    if lo <= 0.0 or hi < FREQ_MIN_HZ or hi > FREQ_MAX_HZ:
        where = f"（选项行 {opt_line!r}）" if opt_line else "（文件没有 # 选项行）"
        raise ValueError(
            f"{path}: 频率范围 {lo:.6g} … {hi:.6g} Hz 不可能是射频扫频{where}，"
            "多半是 Touchstone 的频率单位没有被读到")


def _detect_stride(nums):
    """判断每个频点是 9 个数（完整 2x2）还是 5 个数（紧凑形式）。"""
    n = len(nums)
    for per in (9, 5):
        if n % per == 0 and n // per >= 2:
            return per
    return None


def read_touchstone_full(path, band_hz=None, note=None):
    """读 2 端口 Touchstone -> (freq_hz, s11, s21, s12, s22)。

    HFSS 默认导出完整 2x2 矩阵（每频点 9 个数：f, S11, S21, S12, S22），
    有些工具写紧凑的 5 数形式。

    band_hz=(f_lo, f_hi) 是解析单位歧义的锚点：网格落不到这个频带上时，
    依次尝试 UNIT_RESCUE 里的十倍频因子；都不行就拒绝读取，而不是硬读成
    垃圾。传入 dict 作为 note 可以知道实际发生了什么（opt_line / scale /
    f_hz），便于如实报告「这次导出又不规范」。
    """
    with open(path, "r", errors="ignore") as fh:
        lines = [ln.split("!", 1)[0] for ln in fh]        # 去掉注释
    freq_mult = 1.0
    param = "s"
    fmt = "ma"
    opt_line = None
    nums = []
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if s.startswith("#"):
            parsed = _parse_option_line(s)
            if parsed is not None:
                freq_mult, param, fmt, _ref = parsed
                opt_line = s
            continue
        nums.extend(float(x) for x in s.split())
    per = _detect_stride(nums)
    if per is None:
        raise ValueError(f"{path}: 无法解析数据行（既非 5 列也非 9 列）")
    nfreq = len(nums) // per
    if nfreq < 2:
        raise ValueError(f"{path}: 至少需要 2 个频点")
    a = np.array(nums[:nfreq * per]).reshape(nfreq, per)
    freq = a[:, 0] * freq_mult

    if note is not None:
        note["opt_line"] = opt_line
        note["scale"] = None
    freq = _resolve_frequency_grid(freq, path, opt_line, band_hz, note)
    _check_frequency_grid(freq, path, opt_line)
    if note is not None:
        note["f_hz"] = freq

    def conv(re_v, im_v):
        if fmt == "ri":
            return re_v + 1j * im_v
        mag = 10 ** (re_v / 20.0) if fmt == "db" else re_v
        return mag * np.exp(1j * np.deg2rad(im_v))      # MA 的相位是「度」

    if param == "y":
        y11 = conv(a[:, 1], a[:, 2])
        y21 = conv(a[:, 3], a[:, 4])
        y12 = y21.copy()
        y22 = conv(a[:, 5], a[:, 6]) if per >= 9 else y11.copy()
        return freq, y11, y21, y12, y22
    s11 = conv(a[:, 1], a[:, 2])
    s21 = conv(a[:, 3], a[:, 4])
    if per >= 9:
        s12 = conv(a[:, 5], a[:, 6])
        s22 = conv(a[:, 7], a[:, 8])
    else:
        s12, s22 = s21.copy(), s11.copy()     # 紧凑格式：假设互易且对称
    return freq, s11, s21, s12, s22


def read_touchstone(path, band_hz=None, note=None):
    """读 2 端口 Touchstone -> (freq_hz, s11, s21)。"""
    freq, s11, s21, _s12, _s22 = read_touchstone_full(path, band_hz=band_hz,
                                                      note=note)
    return freq, s11, s21
