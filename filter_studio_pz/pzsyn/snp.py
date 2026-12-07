"""Touchstone N 端口读取器（.sNp，N >= 2）+ S->Y 换算。

为什么单独写：``pzsyn/touchstone.py`` 是 2 端口专用（只返回 s11/s21/s12/s22），
而 8 腔模型导出的是 **.s10p** —— 10x10 全矩阵，100 个元素。

Touchstone 1.1 的 N 端口排布（这是最容易搞错的地方）
------------------------------------------------------
每个频点先给 ``freq``，然后按**行优先给出完整 N×N 矩阵**，每行最多 4 个
元素，超过就折行。10 端口就是::

    f  S11 S12 S13 S14
       S15 S16 S17 S18
       S19 S110
       S21 S22 S23 S24
       ...

元素顺序是 (1,1) (1,2) ... (1,N) (2,1) (2,2) ... (N,N)，**共 N² 个**，
S_ij 与 S_ji 独立给出（互易性要自己验证，不能假设）。

⚠️ 我第一版按「上三角 55 元素」写的，实测 HFSS 2024.2 导出的 .s10p 是
**完整 100 元素**（161001 = 801 × 201，201 = 1 + 2·10²）。上三角假设会
让频点数算成假值、端口数也判错。

带参考阻抗的 Touchstone 2.0（每端口一个 R）这里不处理：HFSS 导出的是 1.1，
端口参考阻抗由 ``pzsyn/hfss.py`` 从 boundary props 单独读。
"""
from __future__ import annotations

import re

import numpy as np

_FREQ_UNITS = {"hz": 1.0, "khz": 1.0e3, "mhz": 1.0e6, "ghz": 1.0e9}
_FORMATS = ("db", "ma", "ri")


def _parse_option_line(line: str):
    """``# GHz S RI R 50`` -> (频率倍率, 格式, 参考阻抗)。"""
    toks = line.lstrip("#").split()
    mult, fmt, ref = 1.0e9, "ma", 50.0
    i = 0
    if i < len(toks) and toks[i].lower() in _FREQ_UNITS:
        mult = _FREQ_UNITS[toks[i].lower()]
        i += 1
    if i < len(toks) and toks[i].lower() in ("s", "y", "z", "g", "h"):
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
    return mult, fmt, ref


def read_snp(path: str, n_ports: int | None = None):
    """读 Touchstone N 端口文件。

    Parameters
    ----------
    path : str
    n_ports : 端口数。给了就只做校验；不给则**从扩展名推断**（``.s10p`` -> 10）。
        纯靠数据量整除是**推不出来的**：161001 既能被 1+2·10² = 201 整除
        （801 频点），也能被 1+2·20² = 801 整除（201 频点），N=2 也整除
        （17889 频点）。所以扩展名才是权威，整除只用来报错。

    Returns
    -------
    (freq_hz, s, ref_z0)
        freq_hz : (nf,) float
        s       : (nf, N, N) complex  —— 完整矩阵，S_ij 与 S_ji 独立
        ref_z0  : float，选项行声明的参考阻抗

    Raises
    ------
    ValueError  文件不是合法 Touchstone / 端口数与数据量对不上
    """
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        raw_lines = fh.readlines()

    opt = None
    nums: list[float] = []
    for ln in raw_lines:
        s = ln.strip()
        if not s or s.startswith("!"):
            continue
        if s.startswith("#"):
            opt = _parse_option_line(s)
            continue
        # 去掉行内注释
        if "!" in s:
            s = s.split("!", 1)[0].strip()
            if not s:
                continue
        for tok in s.split():
            try:
                nums.append(float(tok))
            except ValueError:
                # 非数字（多行注释没被 ! 捕获等）直接忽略
                continue

    if opt is None:
        raise ValueError(f"{path}: 缺少 Touchstone 选项行（# ...）")
    mult, fmt, ref = opt
    if not nums:
        raise ValueError(f"{path}: 没有数据")

    # 端口数：扩展名优先（.s10p -> 10），纯整除推不出来（见 docstring）
    per = len(nums)
    if n_ports is None:
        m = re.search(r"\.s(\d+)p$", path, re.I)
        if not m:
            raise ValueError(
                f"{path}: 扩展名不是 .sNp，无法确定端口数，请显式传 n_ports")
        n_ports = int(m.group(1))
    block = 1 + 2 * n_ports * n_ports
    if per % block != 0:
        raise ValueError(
            f"{path}: 数据量 {per} 不是 {n_ports} 端口排布（每频点 {block} 个数）的整数倍")

    block = 1 + 2 * n_ports * n_ports
    nfreq = per // block
    arr = np.array(nums[: nfreq * block], float).reshape(nfreq, block)
    freq = arr[:, 0] * mult

    # 完整矩阵，行优先：(1,1) (1,2) ... (1,N) (2,1) ... (N,N)
    raw = arr[:, 1:].reshape(nfreq, n_ports, n_ports, 2)
    a, b = raw[..., 0], raw[..., 1]
    if fmt == "ri":
        s = a + 1j * b
    elif fmt == "ma":
        s = a * np.exp(1j * np.deg2rad(b))
    else:                                           # db
        s = (10.0 ** (a / 20.0)) * np.exp(1j * np.deg2rad(b))
    return freq, s, ref


def s_to_y(s: np.ndarray, z0) -> np.ndarray:
    """S -> 物理导纳 Y（Siemens），逐端口参考阻抗。

    Y = D (I - S) (I + S)^-1 D,   D = diag(1/sqrt(z0))

    Parameters
    ----------
    s  : (nf, N, N) complex
    z0 : 标量或 (N,) —— 每端口参考阻抗（ohm）
    """
    s = np.asarray(s, complex)
    n = s.shape[-1]
    z0 = np.broadcast_to(np.asarray(z0, float), (n,)).copy()
    d = 1.0 / np.sqrt(z0)
    eye = np.eye(n, dtype=complex)
    out = np.empty_like(s)
    for m in range(s.shape[0]):
        a = eye + s[m]
        b = eye - s[m]
        # (I-S)(I+S)^-1 = ((I+S)^-T (I-S)^T)^T
        t = np.linalg.solve(a.T, b.T).T
        out[m] = (d[:, None] * t) * d[None, :]
    return out


def write_snp(path: str, freq_hz, s, z0: float = 50.0,
              comment: str = "") -> None:
    """写 Touchstone 1.1 的 N 端口文件（RI 格式，完整 N×N 矩阵）。

    排布与 ``read_snp`` 对应：每频点先频率，再按**行优先**给完整矩阵
    ``(1,1) (1,2) … (1,N) (2,1) …``，每行最多 4 个元素（Touchstone 约定）。

    用途：把解析模型（``cm_response`` / 测试里的合成网络）落成 snp，让
    「读 snp → 提取 → 闭环」这条真实链路可以离线跑通。
    """
    s = np.asarray(s, complex)
    f = np.asarray(freq_hz, float).ravel()
    n = s.shape[-1]
    if s.shape[0] != f.size:
        raise ValueError("频点数与 S 的第一维不一致")
    with open(path, "w", encoding="utf-8") as fh:
        if comment:
            for ln in str(comment).splitlines():
                fh.write(f"! {ln}\n")
        fh.write(f"# Hz S RI R {float(z0):.6g}\n")
        for k in range(f.size):
            vals = [f"{f[k]:.10g}"]
            for i in range(n):
                for j in range(n):
                    v = s[k, i, j]
                    vals.append(f"{v.real:.10e}")
                    vals.append(f"{v.imag:.10e}")
            # 每行最多 4 个元素 = 8 个数（频率行单独起头）
            fh.write(vals[0] + " " + " ".join(vals[1:9]) + "\n")
            rest = vals[9:]
            for a in range(0, len(rest), 8):
                fh.write(" ".join(rest[a:a + 8]) + "\n")


def y_to_s(y_n: np.ndarray) -> np.ndarray:
    """归一化导纳 Y_n -> S：``S = (I − Y_n)(I + Y_n)⁻¹``（``s_to_y`` 的逆）。"""
    y = np.asarray(y_n, complex)
    eye = np.eye(y.shape[-1], dtype=complex)
    out = np.empty_like(y)
    for k in range(y.shape[0]):
        out[k] = np.linalg.solve((eye + y[k]).T, (eye - y[k]).T).T
    return out


def normalize_admittance(y_phys: np.ndarray, z0) -> np.ndarray:
    """物理导纳 -> 归一化导纳 Y_n = sqrt(Z0) · Y_phys · sqrt(Z0)（逐端口）。

    这样 Z_n = Y_n^-1 的端口对角才是 1（耦合矩阵模型的 G=1 口径）。
    """
    y = np.asarray(y_phys, complex)
    n = y.shape[-1]
    z0 = np.broadcast_to(np.asarray(z0, float), (n,))
    d = np.sqrt(z0)
    return y * d[None, :, None] * d[None, None, :]
