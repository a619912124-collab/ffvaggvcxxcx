"""指定拓扑的耦合矩阵实现（Cameron §11.5 Givens 对齐 + 条目 LM 兜底）。

ASM 的目标矩阵必须长在**物理拓扑**上：8 腔模型的零点由 1-3 与 1-4 两个窗口
产生，而 ``to_folded`` 给的是折叠规范形（交叉耦合落在反对角族 i+j∈{N+1,N+2}），
两者不是同一个矩阵 —— 直接拿折叠形做目标，闭环调的是一个不存在的耦合。
"""
from __future__ import annotations

import numpy as np
import pytest

from pzsyn.matrix import (_lm, align, canonicalize_signs, cm_response,
                          fit_entries, normalize_edges, realize_topology,
                          to_folded, transversal_matrix)
from pzsyn.poly import synthesize

F0 = 2.684e9
BW = 190e6


def _syn(order=8, zeros=(-2.2, 2.6), rl=22.0):
    return synthesize(order, rl, [complex(z, 0.0) for z in zeros],
                      f0_hz=F0, bw_hz=BW)


# ---------------------------------------------------------------------------
# normalize_edges
# ---------------------------------------------------------------------------
def test_normalize_edges_drops_mainline_and_diagonal():
    assert normalize_edges([(1, 1), (1, 2), (3, 1), (1, 3), (1, 3)], 10) == \
        [(1, 3)]


# ---------------------------------------------------------------------------
# canonicalize_signs
# ---------------------------------------------------------------------------
def test_canonicalize_signs_makes_mainline_positive():
    rng = np.random.default_rng(3)
    m = rng.standard_normal((10, 10))
    m = 0.5 * (m + m.T)
    for k in range(9):                       # 随机翻主线符号
        if rng.random() < 0.5:
            m[k, k + 1] = m[k + 1, k] = -m[k, k + 1]
    out = canonicalize_signs(m)
    for k in range(9):
        assert out[k, k + 1] >= 0
    np.testing.assert_allclose(np.diag(out), np.diag(m), atol=1e-12)


def test_canonicalize_signs_preserves_response():
    syn = _syn()
    m_t, c_ports, _ = transversal_matrix(syn)
    m_f = np.real(to_folded(np.asarray(m_t, complex)))
    om = np.linspace(-3, 3, 41)
    a = cm_response(m_f, om, c_ports)
    b = cm_response(canonicalize_signs(m_f), om, c_ports)
    np.testing.assert_allclose(a[0], b[0], atol=1e-12)
    np.testing.assert_allclose(np.abs(a[1]), np.abs(b[1]), atol=1e-12)


def test_canonicalize_signs_is_idempotent():
    syn = _syn()
    m_t, _, _ = transversal_matrix(syn)
    m = canonicalize_signs(to_folded(np.asarray(m_t, complex)))
    np.testing.assert_allclose(canonicalize_signs(m), m, atol=1e-12)


# ---------------------------------------------------------------------------
# align（Givens 旋转）
# ---------------------------------------------------------------------------
def test_align_moves_zeros_onto_user_edges():
    syn = _syn()
    m_t, c_ports, _ = transversal_matrix(syn)
    m_f = to_folded(np.asarray(m_t, complex))
    m_a, _th, rmse, n_resid = align(m_f, [(1, 3), (1, 4)], time_budget=5.0)
    assert n_resid > 0
    assert rmse < 1e-6
    m = np.real(m_a)
    assert abs(m[1, 3]) > 1e-3 and abs(m[1, 4]) > 1e-3
    # 拓扑外位置必须归零
    for i in range(10):
        for k in range(i + 2, 10):
            if (i, k) in ((1, 3), (1, 4)):
                continue
            assert abs(m[i, k]) < 1e-6


def test_align_preserves_response_exactly():
    syn = _syn()
    m_t, c_ports, _ = transversal_matrix(syn)
    m_f = to_folded(np.asarray(m_t, complex))
    m_a, _th, _rmse, _n = align(m_f, [(1, 3), (1, 4)], time_budget=5.0)
    om = np.linspace(-3, 3, 41)
    a = cm_response(m_f, om, c_ports)
    b = cm_response(np.real(m_a), om, c_ports)
    np.testing.assert_allclose(a[0], b[0], atol=1e-8)
    np.testing.assert_allclose(np.abs(a[1]), np.abs(b[1]), atol=1e-8)


def test_align_noop_when_no_bypass():
    """无零点时折叠形本来就只有主线 + 对角，``align(m, [])`` 应无残差。"""
    syn = _syn(zeros=())
    m_t, _, _ = transversal_matrix(syn)
    m_f = to_folded(np.asarray(m_t, complex))
    m_a, th, rmse, n_resid = align(m_f, [])
    assert n_resid == 36            # 10×10 里 i<j 且 j>=i+2 的位置数
    assert rmse < 1e-9
    np.testing.assert_allclose(np.real(m_a), np.real(m_f), atol=1e-6)


# ---------------------------------------------------------------------------
# realize_topology
# ---------------------------------------------------------------------------
def test_realize_topology_folded_when_no_edges():
    syn = _syn(zeros=())
    r = realize_topology(syn, [])
    assert r["method"] == "folded"
    assert r["edges"] == []
    assert r["verify"]["s11_err"] < 1e-8


def test_realize_topology_matches_target_response():
    syn = _syn()
    r = realize_topology(syn, [(1, 3), (1, 4)], time_budget=5.0)
    om = np.linspace(-3, 3, 41)
    e = np.polyval(syn.e_omega, om)
    s11_t = np.polyval(syn.f_omega, om) / e
    s21_t = np.abs(np.polyval(syn.p_omega, om) / (syn.eps * e))
    s11, s21 = cm_response(r["m"], om, r["c_ports"])
    assert float(np.max(np.abs(s11 - s11_t))) < 1e-6
    assert float(np.max(np.abs(np.abs(s21) - s21_t))) < 1e-6


def test_realize_topology_mainline_positive():
    r = realize_topology(_syn(), [(1, 3), (1, 4)], time_budget=5.0)
    for k in range(9):
        assert r["m"][k, k + 1] > 0


def test_realize_topology_single_ct():
    """单旁路跨 2 = CT（1-3）。"""
    syn = _syn(zeros=(2.4,))
    r = realize_topology(syn, [(1, 3)], time_budget=5.0)
    assert r["rmse"] < 1e-6
    assert abs(r["m"][1, 3]) > 1e-3


def test_realize_topology_handles_order_5():
    syn = synthesize(5, 20.0, [complex(-2.0, 0.0)], f0_hz=1.91e9, bw_hz=56e6)
    r = realize_topology(syn, [(1, 3)], time_budget=5.0)
    assert r["m"].shape == (7, 7)
    assert r["rmse"] < 1e-6
    assert r["verify"]["s11_err"] < 1e-6


# ---------------------------------------------------------------------------
# fit_entries（条目 LM 兜底）
# ---------------------------------------------------------------------------
def test_fit_entries_recovers_target_on_its_own_support():
    """无零点时支撑集（主线 + 对角）足够，拟合应把响应误差压到 0。"""
    syn = _syn(zeros=())
    m_t, c_ports, _ = transversal_matrix(syn)
    m_f = np.real(to_folded(np.asarray(m_t, complex)))
    n2 = m_f.shape[0]
    support = {(k, k) for k in range(n2)} | {(k, k + 1) for k in range(n2 - 1)}
    m_e, err = fit_entries(m_f, support, syn, c_ports)
    assert err < 1e-6


def test_fit_entries_cannot_invent_missing_zeros():
    """支撑集里没有旁路时，条目 LM 变不出传输零点 —— 残差必须诚实地留着。"""
    syn = _syn()
    m_t, c_ports, _ = transversal_matrix(syn)
    m_f = np.real(to_folded(np.asarray(m_t, complex)))
    n2 = m_f.shape[0]
    support = {(k, k) for k in range(n2)} | {(k, k + 1) for k in range(n2 - 1)}
    _m_e, err = fit_entries(m_f, support, syn, c_ports)
    assert err > 1e-3


def test_fit_entries_keeps_matrix_symmetric():
    syn = _syn()
    m_t, c_ports, _ = transversal_matrix(syn)
    m_f = np.real(to_folded(np.asarray(m_t, complex)))
    n2 = m_f.shape[0]
    support = {(k, k) for k in range(n2)} | {(k, k + 1) for k in range(n2 - 1)} \
        | {(1, 3), (1, 4)}
    m_e, _err = fit_entries(m_f, support, syn, c_ports)
    np.testing.assert_allclose(m_e, m_e.T, atol=1e-12)


# ---------------------------------------------------------------------------
# _lm
# ---------------------------------------------------------------------------
def test_lm_solves_linear_least_squares():
    a = np.array([[1.0, 2.0], [3.0, -1.0], [0.5, 0.5]])
    b = np.array([1.0, 2.0, 0.5])
    ref = np.linalg.lstsq(a, b, rcond=None)[0]
    p, cost, _used = _lm(lambda p: a @ p - b, np.zeros(2), iters=50)
    np.testing.assert_allclose(p, ref, atol=1e-6)
    assert cost == pytest.approx(float(np.sum((a @ ref - b) ** 2)), abs=1e-12)


def test_lm_respects_deadline():
    import time
    calls = {"n": 0}

    def resid(p):
        calls["n"] += 1
        return p - np.array([1.0, 1.0])

    _lm(resid, np.zeros(2), iters=10_000,
        deadline=time.perf_counter() + 0.01)
    assert calls["n"] < 10_000          # 被时间封顶，没有把迭代烧光
