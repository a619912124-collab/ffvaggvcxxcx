# -*- coding: utf-8 -*-
"""PZ Studio 核心数值测试。"""
import math

import numpy as np
import pytest

from pzsyn.poly import (synthesize, response_metrics, ripple_to_epsilon,
                        omega_to_f, f_to_omega)
from pzsyn.web import synth_payload


def cheb_tn(x, n):
    return np.cos(n * np.arccos(np.clip(x, -1, 1)))


def test_allpole_matches_analytic_chebyshev():
    syn = synthesize(5, 20.0, [], f0_hz=1.91e9, bw_hz=56e6)
    om = np.linspace(-1, 1, 201)
    f = omega_to_f(om, syn.f0_hz, syn.bw_hz / syn.f0_hz)
    _, s21 = syn.s_params(f)
    eps = ripple_to_epsilon(20.0)
    ref = 1.0 / np.sqrt(1.0 + eps ** 2 * cheb_tn(om, 5) ** 2)
    assert np.max(np.abs(np.abs(s21) - ref)) < 1e-9


def test_ripple_and_rl():
    for rl in (15.0, 20.0, 25.0):
        syn = synthesize(5, rl, [], f0_hz=1.91e9, bw_hz=56e6)
        m = response_metrics(syn)["metrics"]
        assert abs(m["ripple_db"] - 10 * math.log10(1 + ripple_to_epsilon(rl) ** 2)) < 1e-6
        assert abs(m["rl_min_db"] - rl) < 0.05
        assert m["energy_err"] < 1e-10


def test_real_transmission_zeros_hit():
    syn = synthesize(5, 20.0, [2.5, 4.2])
    m = response_metrics(syn)["metrics"]
    assert m["tz_depth_db"] < -120.0
    assert abs(m["ripple_db"] - 0.0436) < 0.002
    assert abs(m["rl_min_db"] - 20.0) < 0.05


def test_complex_tz_pair():
    syn = synthesize(5, 20.0, [1.8 + 0.6j, 1.8 - 0.6j])
    m = response_metrics(syn)["metrics"]
    assert m["energy_err"] < 1e-9
    assert abs(m["rl_min_db"] - 20.0) < 0.05
    assert np.all(np.imag(syn.poles_omega) > 0)


def test_custom_mode_energy():
    syn = synthesize(3, 20.0, [], mode="custom", refl_zeros=[-0.8, 0.0, 0.8])
    m = response_metrics(syn)["metrics"]
    assert m["energy_err"] < 1e-9
    assert m["rl_min_db"] > 15.0


def test_frequency_mapping_roundtrip():
    f = omega_to_f(np.array([-2.0, 0.0, 0.5, 3.0]), 1.91e9, 56e6 / 1.91e9)
    om = f_to_omega(f, 1.91e9, 56e6 / 1.91e9)
    assert np.allclose(om, [-2.0, 0.0, 0.5, 3.0], atol=1e-9)


def test_tz_below_passband_rejected():
    with pytest.raises(ValueError):
        synthesize(5, 20.0, [0.5])


def test_order_limit_for_zeros():
    """零点数上限是阶数本身（canonical）；超过才报错。"""
    with pytest.raises(ValueError):
        synthesize(3, 20.0, [2.0, 3.0, 4.0, 5.0])
    # nz == n（fully canonical）是合法的
    syn = synthesize(3, 20.0, [2.0, 3.0, 4.0])
    m = response_metrics(syn)["metrics"]
    assert m["energy_err"] < 1e-8
    assert abs(m["rl_min_db"] - 20.0) < 0.05


def test_energy_all_order_zero_combinations():
    """回归：阶数 2..6 × 零点数 0..n 全部能量守恒、带边 RL 精确。

    这里锁住的是谱分解的尺度问题——E 若强行首一，
    fully canonical（nz=n）时 |S11|²+|S21|² 会变成 1+1/ε²。
    """
    worst = 0.0
    for n in range(2, 7):
        for nz in range(0, n + 1):
            zs = []
            k = 0
            while len(zs) + 2 <= nz:
                zs += [2.0 + 0.35 * k, -(2.0 + 0.35 * k)]
                k += 1
            if len(zs) < nz:
                zs += [2.0 + 0.35 * k]
            syn = synthesize(n, 20.0, zs, f0_hz=1.91e9, bw_hz=56e6)
            om = np.linspace(-1, 1, 1201)
            f = omega_to_f(om, syn.f0_hz, syn.bw_hz / syn.f0_hz)
            s11, s21 = syn.s_params(f)
            err = float(np.max(np.abs(np.abs(s11) ** 2 + np.abs(s21) ** 2 - 1)))
            worst = max(worst, err)
            assert -20 * math.log10(abs(s11[0])) == pytest.approx(20.0, abs=1e-3)
    assert worst < 1e-9


def test_pole_q_and_e_s():
    """极点 Q 是物理极点 Q（不是 1/(2Q) 的倒数量级），E(s) 为实系数。"""
    syn = synthesize(5, 20.0, [], f0_hz=1.91e9, bw_hz=56e6)
    rows = syn.pole_table()
    assert len(rows) == 5
    qs = [r["q"] for r in rows]
    # 5 阶 56 MHz 滤波器的极点 Q 应在 40~300 之间（错把 sigma/omega 弄反会得 ~0.1）
    assert all(40.0 < q < 300.0 for q in qs)
    # 每个极点都在带内附近
    assert all(1.87 < r["f_ghz"] < 1.95 for r in rows)
    assert np.max(np.abs(np.imag(syn.e_s))) < 1e-9
    assert len(syn.e_s) == 6


def test_web_payload_shape():
    out = synth_payload({"order": 5, "rl_db": 20, "f0_ghz": 1.91,
                         "bw_mhz": 56, "zeros": [[2.5, 0], [4.2, 0]]})
    assert out["ok"] is True
    assert len(out["curves"]["freq_ghz"]) == 1601   # v3 同款 4×BW/1601 点网格
    assert out["metrics"]["span_bw"] == 4.0
    assert out["metrics"]["f_lo_ghz"] == pytest.approx(1.91 - 4 * 0.056, abs=1e-9)
    assert out["metrics"]["energy_err"] < 1e-9
    assert out["metrics"]["tz_depth_db"] < -120
    assert len(out["poles"]) == 5
    assert out["e_is_real"] in (True, False)


def test_web_payload_complex_zero():
    out = synth_payload({"order": 5, "rl_db": 20, "f0_ghz": 1.91,
                         "bw_mhz": 56,
                         "zeros": [[1.8, 0.6], [1.8, -0.6]]})
    assert out["ok"] is True
    assert out["metrics"]["energy_err"] < 1e-9


# ---------------------------------------------------------------------------
# 抑制指标余量 + 零点自动寻优
# ---------------------------------------------------------------------------

def test_spec_margins_band_and_single_point():
    from pzsyn.optimize import compute_spec_margins
    syn = synthesize(5, 22.0, [3.0, -3.0], f0_hz=1.91e9, bw_hz=56e6)
    rows = compute_spec_margins(syn, 1000.0,
                                [(2100.0, 2100.0, 30.0),     # 单点远带：轻松达标
                                 (1900.0, 1930.0, 60.0)])    # 压通带：不可能达标
    assert rows[0]["ok"] and rows[0]["margin_db"] > 0
    assert not rows[1]["ok"] and rows[1]["margin_db"] < 0
    # 损耗口径与无损耗的差别只在零点/极点邻域显著，远带平坦区两者接近
    lossless = compute_spec_margins(syn, 0.0, [(2100.0, 2100.0, 30.0)])
    assert abs(lossless[0]["achieved_db"] - rows[0]["achieved_db"]) < 3.0


def test_web_payload_with_specs():
    out = synth_payload({"order": 5, "rl_db": 22, "f0_ghz": 1.91,
                         "bw_mhz": 56, "qu": 1000, "span_bw": 4,
                         "points": 401, "zeros": [[3.0, 0], [-3.0, 0]],
                         "specs": [{"f1_mhz": 2100, "f2_mhz": "", "db": 30}]})
    assert out["ok"] is True
    assert len(out["spec_margins"]) == 1
    assert out["spec_margins"][0]["ok"] is True


def test_optimize_zeros_meets_specs():
    from pzsyn.optimize import optimize_real_zeros
    f0, bw = 1.91e9, 56e6
    specs = [(1950.0, 2000.0, 40.0), (1830.0, 1850.0, 40.0)]
    # n=5 在 2000 MHz 远边物理上就不够（~28 dB 封顶）；n=7 可行
    out = optimize_real_zeros(7, 22.0, f0, bw, 1000.0, [3.0, -3.0], specs)
    assert out["feasible"], out["message"]
    zs = [complex(re, im) for re, im in out["zeros"]]
    assert all(abs(z) > 1.0 for z in zs)
    assert len(zs) == 2
    # 返回的零点独立重综合：全部指标达标 + 能量守恒不破坏
    syn = synthesize(7, 22.0, zs, f0_hz=f0, bw_hz=bw)
    from pzsyn.optimize import compute_spec_margins
    rows = compute_spec_margins(syn, 1000.0, specs)
    assert all(r["ok"] for r in rows)
    m = response_metrics(syn, qu=1000.0)["metrics"]
    assert m["energy_err"] < 1e-9


def test_optimize_requires_specs_and_real_zeros():
    from pzsyn.optimize import optimize_real_zeros
    with pytest.raises(ValueError):
        optimize_real_zeros(5, 22.0, 1.91e9, 56e6, 0.0, [3.0], [])
    with pytest.raises(ValueError):
        # 只有复零点：没有可移动的实零点
        optimize_real_zeros(5, 22.0, 1.91e9, 56e6, 0.0,
                            [complex(1.8, 0.6), complex(1.8, -0.6)],
                            [(2100.0, 2100.0, 30.0)])


def test_explore_designs():
    from pzsyn.optimize import explore_designs
    f0, bw = 1.91e9, 56e6
    specs = [(1950.0, 2000.0, 40.0), (1830.0, 1850.0, 40.0)]
    out = explore_designs(6, 22.0, f0, bw, 1000.0, specs,
                          nz_current=2, iters=120)
    assert out["orders"] == [5, 6, 7]
    assert out["n_designs"] == 6 + 7 + 8
    rows = out["designs"]
    n_feasible = sum(1 for d in rows if d["feasible"])
    assert n_feasible >= 1
    # 可行段在前，且按插损升序；不可行段按余量降序
    assert all(d["feasible"] for d in rows[:n_feasible])
    ils = [d["il_center_db"] for d in rows[:n_feasible]]
    assert ils == sorted(ils)
    assert any(d["is_current"] for d in rows)
    if n_feasible < len(rows):
        mg = [d["worst_margin_db"] for d in rows[n_feasible:]]
        assert mg == sorted(mg, reverse=True)
    # 零点全部合法
    for d in rows:
        assert len(d["zeros"]) == d["n_zeros"]
        for re, im in d["zeros"]:
            assert abs(complex(re, im)) > 1.0


def test_widening_reduces_il_and_stays_feasible():
    """展宽降损：FBW 变大、需求带内最差插损下降、指标仍全部满足。"""
    from pzsyn.optimize import (_band_il, compute_spec_margins,
                                optimize_real_zeros,
                                required_band_edges)
    from pzsyn.poly import loss_delta, synthesize
    f0, bw = 1.91e9, 56e6
    specs = [(1950.0, 2000.0, 40.0), (1830.0, 1850.0, 40.0)]
    rlo, rhi = required_band_edges(f0, bw)
    base = optimize_real_zeros(7, 22.0, f0, bw, 1000.0, [3.0, -3.0], specs)
    assert base["feasible"]
    synb = synthesize(7, 22.0, [complex(re, im) for re, im in base["zeros"]],
                      f0_hz=f0, bw_hz=bw)
    il_base = _band_il(synb, rlo, rhi, loss_delta(1000.0, bw / f0))
    out = optimize_real_zeros(7, 22.0, f0, bw, 1000.0, [3.0, -3.0], specs,
                              widen_max_hz=0.10 * bw)
    assert out["feasible"], out["message"]
    assert out["fbw"] > bw / f0                       # 设计带确实展宽了
    assert out["widen_max_hz"] <= 0.10 * bw + 1e-6    # 夹在上限内
    fl, fh = out["fl_ghz"] * 1e9, out["fh_ghz"] * 1e9
    assert abs((rlo - fl) - out["widen_hz"][0]) < 1.0
    assert abs((fh - rhi) - out["widen_hz"][1]) < 1.0
    assert out["il_req_db"] < il_base                 # 需求带内插损下降
    # 独立重综合：固定频率上的阻带指标不被展宽破坏
    zs = [complex(re, im) for re, im in out["zeros"]]
    syn = synthesize(7, 22.0, zs, f0_hz=out["f0_hz"],
                     bw_hz=out["fbw"] * out["f0_hz"])
    rows = compute_spec_margins(syn, 1000.0, specs)
    assert all(r["ok"] for r in rows)


def test_explore_with_widening():
    from pzsyn.optimize import explore_designs
    f0, bw = 1.91e9, 56e6
    specs = [(1950.0, 2000.0, 40.0), (1830.0, 1850.0, 40.0)]
    out = explore_designs(6, 22.0, f0, bw, 1000.0, specs, nz_current=2,
                          iters=120, widen_max_hz=0.1 * bw)
    assert out["widen_max_hz"] == 0.1 * bw
    for d in out["designs"]:
        assert len(d["widen_mhz"]) == 2
        assert all(v >= 0.0 for v in d["widen_mhz"])
        assert d["fl_ghz"] > 0 and d["fh_ghz"] > d["fl_ghz"]
    assert any(d["widen_mhz"][0] > 0 or d["widen_mhz"][1] > 0
               for d in out["designs"])


def test_optimize_zeros_quantized_to_01mhz():
    """寻优输出零点落在 0.1 MHz 网格上，且量化后指标仍满足。"""
    from pzsyn.optimize import optimize_real_zeros
    from pzsyn.poly import omega_to_f_scalar
    f0, bw = 1.91e9, 56e6
    specs = [(1950.0, 2000.0, 40.0), (1830.0, 1850.0, 40.0)]
    out = optimize_real_zeros(7, 22.0, f0, bw, 1000.0, [3.0, -3.0], specs)
    assert out["feasible"], out["message"]
    assert len(out["zeros_mhz"]) == 2
    for zm in out["zeros_mhz"]:
        assert abs(zm * 10 - round(zm * 10)) < 1e-6   # 0.1 MHz 网格
    # 返回的 Ω 与 MHz 互逆一致
    f0n, fbwn = (out["f0_hz"], out["fbw"]) if "f0_hz" in out \
        else (f0, bw / f0)
    for [re, _im], zm in zip(out["zeros"], out["zeros_mhz"]):
        f = omega_to_f_scalar(re, f0n, fbwn) / 1e6
        assert abs(f - zm) < 1e-3


def test_widen_init_as_starting_point():
    """手动 Δf 偏移作为寻优起点：结果带边 = 基础带 −Δf_L / +Δf_H。"""
    from pzsyn.optimize import optimize_real_zeros
    f0, bw = 1.91e9, 56e6
    specs = [(1950.0, 2000.0, 40.0), (1830.0, 1850.0, 40.0)]
    cap = 0.10 * bw
    out = optimize_real_zeros(7, 22.0, f0, bw, 1000.0, [3.0, -3.0], specs,
                              widen_max_hz=cap, widen_init_hz=(4e6, 5e6))
    assert out["feasible"], out["message"]
    assert "f0_hz" in out
    fl, fh = out["fl_ghz"] * 1e9, out["fh_ghz"] * 1e9
    from pzsyn.optimize import required_band_edges
    rlo, rhi = required_band_edges(f0, bw)
    assert abs((rlo - fl) - out["widen_hz"][0]) < 1.0
    assert abs((fh - rhi) - out["widen_hz"][1]) < 1.0
    assert out["widen_hz"][0] <= cap + 1e-6
    assert out["widen_hz"][1] <= cap + 1e-6


# ---------------------------------------------------------------------------
# N+2 耦合矩阵提取
# ---------------------------------------------------------------------------

def _chebyshev_g(order: int, rl_db: float):
    """教科书 Chebyshev 原型 g 值（用于校验 Qe / 主耦合）。"""
    eps = 1.0 / np.sqrt(10.0 ** (rl_db / 10.0) - 1.0)
    ripple_db = 10.0 * np.log10(1.0 + eps * eps)
    beta = np.log(1.0 / np.tanh(ripple_db / 17.37))
    gamma = np.sinh(beta / (2.0 * order))
    g = [1.0, 2.0 * np.sin(np.pi / (2 * order)) / gamma]
    for k in range(2, order + 1):
        num = 4.0 * np.sin((2 * k - 1) * np.pi / (2 * order)) \
            * np.sin((2 * k - 3) * np.pi / (2 * order))
        den = g[k - 1] * (gamma ** 2 + np.sin((k - 1) * np.pi / order) ** 2)
        g.append(num / den)
    g.append(1.0 if order % 2 else 1.0 / np.tanh(beta / 4.0) ** 2)
    return g


@pytest.mark.parametrize("order,zeros", [
    (2, []), (3, []), (4, []), (5, []), (6, []),
    (5, [3.0, -3.0]), (6, [2.5, -2.5]), (4, [1.8, 2.2]),
    (5, [1.5, 2.0, -2.2]), (7, [3.0, -3.0]),
    (4, [1.8, 2.2, -1.9, -2.4]),            # 全 canonical
    (4, [complex(1.8, 0.6), complex(1.8, -0.6)]),   # 复零点（CQ）
])
@pytest.mark.parametrize("form", ["transversal", "folded", "arrow"])
def test_matrix_reproduces_polynomial_response(order, zeros, form):
    from pzsyn.matrix import matrix_report
    syn = synthesize(order, 22.0, zeros, f0_hz=1.91e9, bw_hz=56e6)
    rep = matrix_report(syn, form=form)
    v = rep["verify"]
    assert v["s11_err"] < 1e-8, v
    assert v["s21_mag_err"] < 1e-8, v
    assert rep["n"] == order and rep["n2"] == order + 2
    # 实对称矩阵（复零点经复旋转后仍应为实矩阵）
    assert rep["is_real"]
    m = np.array(rep["matrix"])
    assert m.shape == (order + 2, order + 2)
    assert np.allclose(m, m.T, atol=1e-9)
    # 相位差是常数（90° 约定），幅度不受影响
    assert abs(abs(v["s21_phase_deg"]) - 90.0) < 1e-6


def test_folded_support_is_canonical():
    """折叠形只允许 主线 + 对角 + 两条折叠反对角 非零。"""
    from pzsyn.matrix import (fold_support, matrix_report, to_folded,
                              transversal_matrix)
    syn = synthesize(6, 22.0, [2.5, -2.5, 3.0], f0_hz=1.91e9, bw_hz=56e6)
    m_t, _cp, _p = transversal_matrix(syn)
    m_f = to_folded(m_t)
    sup = fold_support(m_f.shape[0])
    for i in range(m_f.shape[0]):
        for j in range(i + 1, m_f.shape[0]):
            if abs(m_f[i, j]) > 1e-7:
                assert (i, j) in sup, (i, j, m_f[i, j])
    rep = matrix_report(syn, form="folded")
    assert rep["verify"]["s11_err"] < 1e-8


def test_matrix_qe_and_mainline_match_analytic_g():
    """全极点：Qe = g0·g1/FBW，主耦合 M_k,k+1 = 1/√(g_k·g_{k+1})（1% 内）。"""
    from pzsyn.matrix import matrix_report
    for order in (3, 5, 7):
        syn = synthesize(order, 22.0, [], f0_hz=1.91e9, bw_hz=56e6)
        rep = matrix_report(syn, form="folded")
        fbw = rep["fbw"]
        g = _chebyshev_g(order, 22.0)
        assert abs(rep["qe1"] - g[0] * g[1] / fbw) / (g[0] * g[1] / fbw) < 0.01
        assert abs(rep["qe2"] - g[order] * g[order + 1] / fbw) \
            / (g[order] * g[order + 1] / fbw) < 0.01
        m = np.array(rep["matrix"])
        for k in range(1, order):
            want = 1.0 / np.sqrt(g[k] * g[k + 1])
            assert abs(abs(m[k, k + 1]) - want) / want < 0.01
        # 全极点：折叠形无交叉耦合
        assert rep["cross"] == []


def test_matrix_resonator_frequencies_are_detuned():
    """M_kk 反解出的腔频落在通带附近，且 Ω=−M_kk 与矩阵极点一致。"""
    from pzsyn.matrix import matrix_report, transversal_matrix
    syn = synthesize(5, 22.0, [3.0, -3.0], f0_hz=1.91e9, bw_hz=56e6)
    rep = matrix_report(syn, form="folded")
    f0 = syn.f0_hz / 1e9
    bw = syn.bw_hz / 1e9
    for r in rep["resonators"]:
        assert abs(r["f_ghz"] - f0) < 1.5 * bw
    _m, _cp, poles = transversal_matrix(syn)
    # 横向矩阵 M_kk = −Ω_k
    m_t, _cp2, _p2 = transversal_matrix(syn)
    for k in range(len(poles)):
        assert abs(np.real(m_t[k + 1, k + 1]) + poles[k]) < 1e-9


def test_matrix_web_endpoint():
    from pzsyn.web import Handler
    out = Handler._matrix({"order": 5, "rl_db": 22, "f0_ghz": 1.91,
                           "bw_mhz": 56, "zeros": [[3.0, 0], [-3.0, 0]],
                           "form": "folded"})
    assert out["ok"] is True
    assert out["n"] == 5 and out["n2"] == 7
    assert out["verify"]["s11_err"] < 1e-8
    assert out["qe1"] > 0 and out["qe2"] > 0
    assert len(out["resonators"]) == 5
    with pytest.raises(ValueError):
        Handler._matrix({"order": 5, "form": "bogus"})


def test_matrix_matches_v3_folded_when_available():
    """与 filter_studio_v3 的矩阵综合交叉验证（v3 不在则跳过）。"""
    import importlib
    import os
    import sys
    v3 = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "..", "filter_studio_v3")
    if not os.path.isdir(os.path.join(v3, "filtersyn")):
        pytest.skip("filter_studio_v3 不在")
    sys.path.insert(0, os.path.abspath(v3))
    try:
        gen = importlib.import_module("filtersyn.generalized")
    except Exception:                                        # noqa: BLE001
        pytest.skip("v3 模块导入失败")
    from pzsyn.matrix import matrix_report
    for order, zeros in ((3, []), (5, [3.0, -3.0]), (6, [2.5, -2.5])):
        syn = synthesize(order, 22.0, zeros, f0_hz=1.91e9, bw_hz=56e6)
        rep = matrix_report(syn, form="folded")
        g3 = gen.synthesize_general(order, 22.0, zeros, topology="folded")
        m3 = np.real(np.array(g3.matrix))
        m = np.array(rep["matrix"])
        assert m3.shape == m.shape
        assert np.max(np.abs(np.abs(m) - np.abs(m3))) < 1e-5


def test_optimize_output_is_the_scored_design():
    """回归：输出的零点必须就是被评分的那一组（越界漂移曾让二者不一致）。"""
    from pzsyn.optimize import (Z_MAX, Z_MIN, compute_spec_margins,
                                optimize_real_zeros)
    f0, bw = 1.91e9, 56e6
    specs = [(1800.0, 1840.0, 43.0), (1970.0, 2050.0, 40.0)]
    for order, nz in ((5, 4), (6, 6)):
        init = [complex(2.0 + 0.2 * k) * (1 if k % 2 else -1)
                for k in range(nz)]
        out = optimize_real_zeros(order, 22.0, f0, bw, 1000.0, init, specs,
                                  widen_max_hz=0.10 * bw)
        zeros = [complex(re, im) for re, im in out["zeros"]]
        # 零点必须留在搜索盒里（|Ω|<1 会让综合直接报错）
        for z in zeros:
            assert Z_MIN * 0.98 <= abs(z) <= Z_MAX * 1.02, abs(z)
        # 用返回的零点重新综合，余量必须与报告一致
        # （out["zeros"] 的 Ω 保留 6 位小数，容差 1e-3 dB）
        syn = synthesize(order, 22.0, zeros, f0_hz=out["f0_hz"],
                         bw_hz=out["fbw"] * out["f0_hz"])
        again = compute_spec_margins(syn, 1000.0, specs)
        for a, b in zip(out["margins"], again):
            assert abs(a["achieved_db"] - b["achieved_db"]) < 1e-3


def test_explore_rows_are_optimized_and_consistent():
    """回归：扫描表每一行都要真的寻优过，且报告余量与零点自洽。"""
    from pzsyn.optimize import (Z_MAX, Z_MIN, compute_spec_margins,
                                explore_designs)
    f0, bw = 1.91e9, 56e6
    specs = [(1800.0, 1840.0, 43.0), (1970.0, 2050.0, 40.0)]
    out = explore_designs(5, 22.0, f0, bw, 1000.0, specs, nz_current=2,
                          widen_max_hz=0.10 * bw)
    rows = out["designs"]
    assert len(rows) == 5 + 6 + 7
    for d in rows:
        assert "note" not in d, d                      # 没有退回初始布点的行
        for re, im in d["zeros"]:
            assert Z_MIN * 0.98 <= abs(complex(re, im)) <= Z_MAX * 1.02
        if d["n_zeros"] == 0:
            continue
        zeros = [complex(re, im) for re, im in d["zeros"]]
        f0d = math.sqrt(d["fl_ghz"] * 1e9 * d["fh_ghz"] * 1e9)
        bwd = d["fh_ghz"] * 1e9 - d["fl_ghz"] * 1e9
        syn = synthesize(d["order"], 22.0, zeros, f0_hz=f0d, bw_hz=bwd)
        again = compute_spec_margins(syn, 1000.0, specs)
        assert all(r["ok"] for r in again) == d["feasible"]
        # zeros 的 Ω 保留 6 位小数，容差 1e-3 dB
        assert abs(min(r["margin_db"] for r in again)
                   - d["worst_margin_db"]) < 1e-3


def test_explore_parallel_matches_serial():
    """回归：多进程扫描必须与串行逐位一致（各组合独立、无随机性）。"""
    from pzsyn.optimize import explore_designs
    f0, bw = 1.91e9, 56e6
    specs = [(1800.0, 1840.0, 43.0), (1970.0, 2050.0, 40.0)]
    kw = dict(nz_current=2, widen_max_hz=0.10 * bw)
    a = explore_designs(4, 22.0, f0, bw, 1000.0, specs, workers=1, **kw)
    b = explore_designs(4, 22.0, f0, bw, 1000.0, specs, workers=4, **kw)
    assert a["workers"] == 1
    assert len(a["designs"]) == len(b["designs"]) == 4 + 5 + 6
    assert a["designs"] == b["designs"]          # 含排序、best 标记、note
    assert "elapsed_s" in b and b["elapsed_s"] >= 0.0


# --------------------------------------------------------------------------
# pe.py：从 S 参数提取零极点
# --------------------------------------------------------------------------

def _synth_data(order, rl_db, zeros, f0=1.91e9, bw=56e6, delta=0.0,
                span=4.0, npts=1201):
    from pzsyn.poly import omega_to_f
    syn = synthesize(order, rl_db, zeros, f0_hz=f0, bw_hz=bw)
    om = np.linspace(-span, span, npts)
    f = omega_to_f(om, f0, bw / f0)
    s11, s21 = syn.s_params(f, delta=delta)
    return syn, f, s11, s21


def _c(rows):
    """[[re, im], ...] / 复数数组 -> 复数一维数组。"""
    a = np.asarray(rows)
    if a.ndim == 2 and a.shape[1] == 2:
        return a[:, 0] + 1j * a[:, 1]
    return a.astype(complex).ravel()


def _match(a, b):
    """两组复数的最大配对误差（按最优配对，不依赖排序）。"""
    a = _c(a)
    b = _c(b)
    if a.size != b.size:
        return float("inf")
    if a.size == 0:
        return 0.0
    used = np.zeros(b.size, bool)
    worst = 0.0
    for z in a:
        k = int(np.argmin(np.where(used, np.inf, np.abs(b - z))))
        worst = max(worst, float(abs(b[k] - z)))
        used[k] = True
    return worst


def test_pe_recovers_lossless_pz_exactly():
    """无损合成数据：极点/零点/阶数必须精确恢复（这是 ASM 的粗模型基础）。"""
    from pzsyn.pe import extract_pz
    f0, bw = 1.91e9, 56e6
    syn, f, s11, s21 = _synth_data(4, 22.0, [1.5, -1.5], f0, bw)
    out = extract_pz(f, s11, s21, f0_hz=f0, bw_hz=bw)
    assert out["n"] == 4 and out["nz"] == 2, (out["n"], out["nz"])
    assert out["metrics"]["rms"] < 1e-10
    assert out["metrics"]["passive"] and out["metrics"]["stable"]
    assert _match(syn.poles_omega, out["poles_omega"]) < 1e-9
    assert _match(syn.zeros_omega, out["zeros_omega"]) < 1e-9
    assert out["n_inband"] == 4 and not out["warnings"], out["warnings"]
    # 等波纹带（最外侧反射零点之间）的回波损耗就是设计值
    assert abs(out["rl_ripple_db"] - 22.0) < 0.05
    assert out["delta_fit"] is not None and abs(out["delta_fit"]) < 1e-9
    # 重建响应与实测逐点一致
    s11m, s21m = out["syn"].s_params(f)
    assert np.max(np.abs(s11m - s11)) < 1e-9
    assert np.max(np.abs(s21m - s21)) < 1e-9


def test_pe_lossy_poles_shift_by_j_delta():
    """有耗数据：极点/零点整体平移 jδ（Ω → Ω − jδ 求值的代数后果）。"""
    from pzsyn.pe import extract_pz
    f0, bw = 1.91e9, 56e6
    delta = 0.02
    syn, f, s11, s21 = _synth_data(5, 22.0, [2.5, -2.5, 1.8], f0, bw,
                                   delta=delta)
    out = extract_pz(f, s11, s21, f0_hz=f0, bw_hz=bw, n=5, nz=3)
    assert _match(np.asarray(syn.poles_omega) + 1j * delta,
                  out["poles_omega"]) < 1e-9
    assert _match(np.asarray(syn.zeros_omega) + 1j * delta,
                  out["zeros_omega"]) < 1e-9
    assert out["metrics"]["rms"] < 1e-10
    # δ 两个口径：min Im(Ω_p) 是 δ 的上界（→ Qu 下界），Feldtkeller 拟合给真值
    assert out["delta_ub"] > delta                 # 含无损极点自身的 Im
    assert abs(out["delta_fit"] - delta) < 1e-6
    assert out["feldtkeller_err"] < 1e-8
    assert 0.0 < out["qu_lower"] < out["qu_fit"]


def test_pe_auto_order_and_zeros():
    """自动选阶：必须选到最简的可行组合，而不是多给极点。"""
    from pzsyn.pe import extract_pz
    f0, bw = 1.91e9, 56e6
    for order, zeros in ((5, []), (4, [1.5, -1.5]),
                         (6, [2.5, -2.5, 1.8, -1.8])):
        _syn, f, s11, s21 = _synth_data(order, 22.0, zeros, f0, bw)
        out = extract_pz(f, s11, s21, f0_hz=f0, bw_hz=bw)
        assert out["n"] == order, (order, out["n"])
        assert out["nz"] == len(zeros), (len(zeros), out["nz"])


def test_pe_complex_zeros_and_asymmetric():
    """复零点对（CQ/三分区）与非对称零点都要能恢复。"""
    from pzsyn.pe import extract_pz
    f0, bw = 1.91e9, 56e6
    z = [complex(1.2, 0.9), complex(1.2, -0.9)]
    syn, f, s11, s21 = _synth_data(4, 22.0, z, f0, bw)
    out = extract_pz(f, s11, s21, f0_hz=f0, bw_hz=bw)
    assert out["nz"] == 2
    assert _match(syn.zeros_omega, out["zeros_omega"]) < 1e-8
    assert all(r["kind"] == "complex" for r in out["zeros"])
    # 非对称
    syn2, f2, s11b, s21b = _synth_data(5, 22.0, [2.5, -2.5, 1.8], f0, bw)
    out2 = extract_pz(f2, s11b, s21b, f0_hz=f0, bw_hz=bw)
    assert _match(syn2.poles_omega, out2["poles_omega"]) < 1e-8
    assert _match(syn2.zeros_omega, out2["zeros_omega"]) < 1e-8


def test_pe_flags_spurious_poles_under_port_phase():
    """端口相位加载会逼出伪极点：必须标出来，不能混进腔体数里。"""
    from pzsyn.pe import extract_pz
    f0, bw = 1.91e9, 56e6
    syn, f, s11, s21 = _synth_data(4, 22.0, [1.5, -1.5], f0, bw)
    om = np.linspace(-4.0, 4.0, f.size)
    a1 = np.exp(-1j * 0.35 * om)
    a2 = np.exp(-1j * 0.20 * om)
    out = extract_pz(f, s11 * a1, s21 * np.sqrt(a1 * a2), f0_hz=f0, bw_hz=bw)
    # 至少要如实报告「有极点落在拟合域外」
    if out["n"] > out["n_inband"]:
        assert out["warnings"], out["n_inband"]
    # 带内极点仍然必须是真极点（相位加载不改变极点）
    inband = [complex(*r["omega"]) for r in out["poles"] if r["in_band"]]
    assert _match(syn.poles_omega, inband) < 1e-4


def test_pe_rejects_undersampled_passband():
    """通带采样不足时必须报错，而不是给出无意义的 Ω 映射。"""
    from pzsyn.pe import extract_pz
    f0, bw = 1.91e9, 56e6
    syn, f, s11, s21 = _synth_data(4, 22.0, [1.5, -1.5], f0, bw, npts=1201)
    # 故意给一个错得离谱的带宽：通带里只剩一两个点
    try:
        extract_pz(f, s11, s21, f0_hz=f0, bw_hz=bw * 0.02)
    except ValueError as exc:
        assert "采样点" in str(exc)
    else:
        raise AssertionError("通带采样不足却没有报错")


def test_pe_band_estimate_is_consistent():
    """带边估计：几何中心 + 带宽必须让 Ω=∓1 落在两个带边上。"""
    from pzsyn.pe import estimate_band
    from pzsyn.poly import f_to_omega
    f0, bw = 1.91e9, 56e6
    _syn, f, _s11, s21 = _synth_data(4, 22.0, [1.5, -1.5], f0, bw, span=6.0)
    f0e, bwe = estimate_band(f, s21)
    fbw = bwe / f0e
    fl = f0e * (0.5 * fbw * -1.0 + np.sqrt(1.0 + 0.25 * fbw * fbw))
    fh = f0e * (0.5 * fbw * 1.0 + np.sqrt(1.0 + 0.25 * fbw * fbw))
    assert abs(f_to_omega(fl, f0e, fbw) + 1.0) < 1e-12
    assert abs(f_to_omega(fh, f0e, fbw) - 1.0) < 1e-12


def test_touchstone_reader_roundtrip():
    """Touchstone 读取：写出再读回，含无参考阻抗的选项行。"""
    import os
    import tempfile
    from pzsyn.touchstone import read_touchstone_full
    f0, bw = 1.91e9, 56e6
    _syn, f, s11, s21 = _synth_data(4, 22.0, [1.5, -1.5], f0, bw, npts=201)
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "t.s2p")
        with open(path, "w") as fh:
            fh.write("! test\n# GHz S MA\n")     # 参考阻抗缺失，HFSS 会这么写
            for fq, a, b in zip(f, s11, s21):
                fh.write("%.9f %.9e %.6f %.9e %.6f %.9e %.6f %.9e %.6f\n" % (
                    fq / 1e9, abs(a), np.degrees(np.angle(a)),
                    abs(b), np.degrees(np.angle(b)),
                    abs(b), np.degrees(np.angle(b)),
                    abs(a), np.degrees(np.angle(a))))
        note = {}
        fq, r11, r21, _r12, r22 = read_touchstone_full(
            path, band_hz=(f0 - 3 * bw, f0 + 3 * bw), note=note)
        assert note["scale"] is None              # 单位声明正确，不需要救援
        assert np.max(np.abs(fq - f)) < 1.0     # %.9f 写 GHz = 1 Hz 分辨率
        assert np.max(np.abs(r11 - s11)) < 1e-6
        assert np.max(np.abs(r21 - s21)) < 1e-6
        assert np.max(np.abs(r22 - s11)) < 1e-6
