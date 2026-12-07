"""腔块代理模型（``pzsyn.surrogate``）测试。

代理是 ASM 的粗模型，替代「提取矩阵 + ``cm_response``」——后者实测复现不了
真实响应（带内 rms 0.20~0.41），x_c 目标因此不可达。这里用 ``test_asm_hfss``
的解析合成网络（几何 → 裸导纳 → S → snp）验证代理的三条硬要求：

1. **p = 实测值时必须复现真实响应**（合成数据模型形式精确，应到机器精度）；
2. **符号规范**与 ``extract_xc`` 一致（主线耦合全正），且不改变响应；
3. **抽头用理想变压器** —— 无源性不能破（|S11| ≤ 1）。
"""
from __future__ import annotations

import os

import numpy as np
import pytest

from pzsyn.asm_hfss import extract_xc, xc_from_meas
from pzsyn.poly import synthesize
from pzsyn.surrogate import build_surrogate
from pzsyn.ymatrix import response_from_ynorm

F0 = 2.684e9
BW = 190e6
N = 8
N2 = N + 2


@pytest.fixture(scope="module")
def syn():
    return synthesize(N, 22.0, [complex(-2.2, 0.0), complex(2.6, 0.0)],
                      f0_hz=F0, bw_hz=BW)


def _entries_full():
    ent = [(k, k) for k in range(1, N + 1)]
    ent += [(k, k + 1) for k in range(1, N)]
    ent += [(0, 1), (N, N + 1)]
    ent += [(1, 3), (1, 4)]
    return ent


def _var_names(entries):
    names = []
    for (i, k) in entries:
        if i == k:
            names.append(f"r{i}")
        elif i == 0:
            names.append("in1")
        elif k == N2 - 1:
            names.append("in2")
        else:
            names.append(f"r{i}r{k}")
    return names


def _write(tmp_path, m_star, entries, x_f=None, tag="a", **kw):
    from test_asm_hfss import FakeHFSS
    sim = FakeHFSS(m_star, entries, np.full(len(entries), 25.0), **kw)
    sim.var_names = _var_names(entries)
    path = os.path.join(str(tmp_path), f"sur_{tag}.s10p")
    res = sim({n: 0.0 for n in sim.var_names}, path)
    return res["path"]


def _rms(a, b):
    return float(np.sqrt(np.mean((np.abs(a) - np.abs(b)) ** 2)))


def test_surrogate_reproduces_real_response(tmp_path, syn):
    """p = 实测值时，代理响应必须贴住真实（腔端口开路）响应。"""
    from pzsyn.asm_hfss import target_matrix_for
    m_star = target_matrix_for(syn, [{"i": 1, "j": 3}, {"i": 1, "j": 4}])["m"]
    entries = _entries_full()
    path = _write(tmp_path, m_star, entries,
                  delta=np.full(N, 2e-4))
    sur = build_surrogate(path, F0, BW, span=1.5)
    s11, s21 = sur.response(sur.p0(entries), entries)
    r11, r21 = response_from_ynorm(sur.y_full)
    # 合成网络的模型形式与代理完全一致（Im 对 Ω 线性、Re 常数）→ 应到机器精度
    assert _rms(s11, r11) < 1e-6
    assert _rms(s21, r21) < 1e-6


def test_surrogate_xc_matches_extract_xc_convention(tmp_path, syn):
    """x_c 口径必须与 ``extract_xc`` + ``xc_from_meas`` 一致（ASM 的 B 靠它）。"""
    from pzsyn.asm_hfss import target_matrix_for
    m_star = target_matrix_for(syn, [{"i": 1, "j": 3}, {"i": 1, "j": 4}])["m"]
    entries = _entries_full()
    path = _write(tmp_path, m_star, entries, delta=np.full(N, 2e-4))
    sur = build_surrogate(path, F0, BW, span=1.2)
    ex = extract_xc(path, F0, BW, span=1.2, mode="term", n_ports=10)
    xc_old, _ok, _note = xc_from_meas(ex, entries)
    xc_new = sur.xc(entries)
    assert float(np.max(np.abs(xc_old - xc_new))) < 0.05


def test_surrogate_canonicalizes_signs_without_changing_response(tmp_path, syn):
    """主线耦合为负时，代理要把它规范成全正，且**响应不变**（腔节点符号翻转）。"""
    from pzsyn.asm_hfss import target_matrix_for
    m_star = np.array(target_matrix_for(
        syn, [{"i": 1, "j": 3}, {"i": 1, "j": 4}])["m"], float)
    entries = _entries_full()
    path0 = _write(tmp_path, m_star, entries, tag="pos")
    # 翻腔 2 的节点符号 → 碰到它的主线耦合全变负，响应不变
    d = np.ones(N2)
    d[2] = -1.0
    m_flip = d[:, None] * m_star * d[None, :]
    path1 = _write(tmp_path, m_flip, entries, tag="neg")

    s0 = build_surrogate(path0, F0, BW, span=1.5)
    s1 = build_surrogate(path1, F0, BW, span=1.5)
    x0, x1 = s0.xc(entries), s1.xc(entries)
    # 主线耦合条目（(k,k+1)）两边都应为正
    for j, (i, k) in enumerate(entries):
        if k == i + 1 and 1 <= i <= N - 1:
            assert x0[j] > 0 and x1[j] > 0
    assert float(np.max(np.abs(x0 - x1))) < 0.05
    a11, a21 = s0.response(s0.p0(entries), entries)
    b11, b21 = s1.response(s1.p0(entries), entries)
    assert _rms(a11, b11) < 1e-6
    assert _rms(a21, b21) < 1e-6


def test_surrogate_tap_transformer_stays_passive(tmp_path, syn):
    """抽头 = 理想变压器：n 变 1.2/0.8 时响应必须仍无源（|S11| ≤ 1）。

    直接缩放端口-腔互导纳会破无源性（2026-12-06 实测 t=1.2 就全反射）。
    """
    from pzsyn.asm_hfss import target_matrix_for
    m_star = target_matrix_for(syn, [{"i": 1, "j": 3}, {"i": 1, "j": 4}])["m"]
    entries = _entries_full()
    path = _write(tmp_path, m_star, entries, delta=np.full(N, 2e-4))
    sur = build_surrogate(path, F0, BW, span=1.5)
    p = sur.p0(entries)
    for ns in (0.7, 0.85, 1.15, 1.3):
        q = p.copy()
        q[-2] = ns
        s11, s21 = sur.response(q, entries)
        assert float(np.max(np.abs(s11))) <= 1.0 + 1e-6, ns
        assert float(np.max(np.abs(s21))) <= 1.0 + 1e-6, ns


def test_surrogate_fit_reaches_ideal_response(tmp_path, syn):
    """只调 19 个设计参数，代理应能把响应拉到理想附近。"""
    from pzsyn.asm_hfss import target_matrix_for
    m_star = target_matrix_for(syn, [{"i": 1, "j": 3}, {"i": 1, "j": 4}])["m"]
    entries = _entries_full()
    path = _write(tmp_path, m_star, entries, delta=np.full(N, 2e-4))
    sur = build_surrogate(path, F0, BW, span=1.5)
    t11, t21 = syn.s_params(sur.f_hz, delta=0.0)
    fit = sur.fit(entries, t11, t21, band=1.0, fit_span=1.2, max_nfev=1500)
    assert fit["ok"] and fit["s11"] is not None
    assert fit["tuned_s11_worst_db"] < -18.0, fit["tuned_s11_worst_db"]
    assert fit["xc"].shape == (len(entries),)


def test_surrogate_fit_respects_explicit_xc_bounds(tmp_path, syn):
    """GUI 绑定表的 xc_lo/xc_hi 必须真的夹住拟合结果。"""
    from pzsyn.asm_hfss import target_matrix_for
    m_star = target_matrix_for(syn, [{"i": 1, "j": 3}, {"i": 1, "j": 4}])["m"]
    entries = _entries_full()
    path = _write(tmp_path, m_star, entries, delta=np.full(N, 2e-4))
    sur = build_surrogate(path, F0, BW, span=1.5)
    t11, t21 = syn.s_params(sur.f_hz, delta=0.0)
    base = sur.xc(entries)
    j = entries.index((1, 2))
    bounds = {(1, 2): (base[j] - 0.01, base[j] + 0.01)}
    fit = sur.fit(entries, t11, t21, band=1.0, fit_span=1.2, max_nfev=800,
                  xc_bounds=bounds)
    assert abs(fit["xc"][j] - base[j]) <= 0.01 + 1e-6


def test_surrogate_rejects_band_outside_sweep(tmp_path, syn):
    """目标频带落在扫频范围外必须报错，不许拿全频带硬拟合。"""
    from pzsyn.asm_hfss import target_matrix_for
    m_star = target_matrix_for(syn, [{"i": 1, "j": 3}, {"i": 1, "j": 4}])["m"]
    entries = _entries_full()
    path = _write(tmp_path, m_star, entries)
    with pytest.raises(ValueError, match="超出"):
        build_surrogate(path, 3.6e9, 190e6, span=1.5)
