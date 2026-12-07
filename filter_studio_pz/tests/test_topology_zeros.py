"""拓扑 ↔ 传输零点 的绑定：判定、候选、建议。

这些测试锁住的是**实测事实**，不是查表规则：
拓扑能实现几个零点取决于零点位置（(1,3)+(2,4) 对称零点只给 1 个、
非对称给 2 个），所以判定必须拿真实综合零点去跑旋转对齐。
"""

import numpy as np
import pytest

from pzsyn.poly import synthesize
from pzsyn.topology import (ACHIEVABLE_TOL, candidate_topologies, evaluate,
                            finite_zeros, off_axis_zeros, suggest_topologies,
                            zero_capacity_rule)

F0 = 3.6e9
BW = 240e6


def _syn(zeros, order=8, rl=22.0):
    return synthesize(order, rl, [complex(z, 0) for z in zeros],
                      f0_hz=F0, bw_hz=BW)


# ---------------------------------------------------------------------------
# 零点读取
# ---------------------------------------------------------------------------

def test_finite_zeros_sorted_real():
    syn = _syn([-2.2, 1.2, 2.6])
    z = finite_zeros(syn)
    assert z.size == 3
    np.testing.assert_allclose(z, [-2.2, 1.2, 2.6], atol=1e-12)
    assert off_axis_zeros(syn).size == 0


def test_no_zeros_is_empty():
    syn = _syn([])
    assert finite_zeros(syn).size == 0
    assert off_axis_zeros(syn).size == 0


# ---------------------------------------------------------------------------
# 结构容量（仅解释用）
# ---------------------------------------------------------------------------

def test_capacity_rule_counts_ct_and_cq():
    r = zero_capacity_rule([(1, 3), (1, 4)], 10)
    # (1,3) 与 (1,4) 共享节点 1 但只有 3 个不同节点 → 结构上是两个 CT，
    # 不是四元环 CQ；容量估计恰好也是 2，与实测一致。
    assert r["n_ct"] == 2 and r["n_cq"] == 0 and r["capacity"] == 2


def test_capacity_rule_four_node_ring_is_cq():
    r = zero_capacity_rule([(1, 3), (2, 4)], 10)
    # 四个节点 1,2,3,4 各不同且共享端点 → 一个 CQ
    assert r["n_cq"] == 1 and r["n_ct"] == 0 and r["capacity"] == 2


def test_capacity_rule_two_separate_ct():
    r = zero_capacity_rule([(1, 3), (5, 7)], 10)
    assert r["n_cq"] == 0 and r["n_ct"] == 2 and r["capacity"] == 2


def test_capacity_rule_ignores_mainline_and_diagonal():
    r = zero_capacity_rule([(1, 2), (3, 3), (1, 3)], 10)
    assert r["n_edges"] == 1 and r["n_ct"] == 1


# ---------------------------------------------------------------------------
# 实测判定
# ---------------------------------------------------------------------------

def test_two_zeros_on_two_bypass_is_achievable():
    syn = _syn([-2.2, 2.6])
    ev = evaluate(syn, [(1, 3), (1, 4)])
    assert ev["achievable"] is True
    assert ev["rmse"] <= ACHIEVABLE_TOL


def test_three_zeros_on_two_bypass_is_not_achievable():
    """用户的坑：拓扑不变、零点加到 3 个 → 目标矩阵落不到拓扑上。"""
    syn = _syn([-2.2, 1.2, 2.6])
    ev = evaluate(syn, [(1, 3), (1, 4)])
    assert ev["achievable"] is False
    assert ev["rmse"] > 1e-4          # 实测 2.0e-3，远高于 1e-6 门限


def test_no_bypass_is_folded_and_achievable():
    syn = _syn([])
    ev = evaluate(syn, [])
    assert ev["achievable"] is True and ev["method"] == "folded"


def test_capacity_depends_on_zero_positions():
    """同一个拓扑，零点换了就装不下 —— 这就是不能查表、必须实测的原因。"""
    same = [(1, 3), (1, 4)]
    two = evaluate(_syn([-2.2, 2.6]), same, time_budget=1.0)
    three = evaluate(_syn([-2.2, 1.2, 2.6]), same, time_budget=1.0)
    assert two["achievable"] is True
    assert three["achievable"] is False


# ---------------------------------------------------------------------------
# 候选生成
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("m", [1, 2, 3, 4])
def test_candidates_are_well_formed(m):
    cands = candidate_topologies(8, m)
    assert cands, f"{m} 个零点应当有候选"
    seen = set()
    for c in cands:
        key = tuple(tuple(e) for e in c["edges"])
        assert key not in seen, "候选不该重复"
        seen.add(key)
        for (i, j) in c["edges"]:
            assert abs(i - j) >= 2, "主线 / 对角不是旁路"
            assert 0 <= i < j <= 9, "节点越界（n=8 → 0..9）"


def test_candidates_empty_for_zero_zeros():
    assert candidate_topologies(8, 0) == []


def test_candidates_do_not_exceed_node_range():
    for c in candidate_topologies(8, 4):
        for (i, j) in c["edges"]:
            assert j <= 9


# ---------------------------------------------------------------------------
# 建议
# ---------------------------------------------------------------------------

def test_suggest_finds_working_topology_for_three_zeros():
    syn = _syn([-2.2, 1.2, 2.6])
    r = suggest_topologies(syn, current=[(1, 3), (1, 4)], time_budget=0.8)
    assert r["n_zeros"] == 3
    assert r["current"]["achievable"] is False
    assert r["candidates"], "3 个零点必须给出可行替代拓扑"
    for c in r["candidates"]:
        assert c["achievable"] is True
        assert c["rmse"] <= ACHIEVABLE_TOL
    assert "实现不了" in r["message"]


def test_suggest_finds_working_topology_for_four_zeros():
    syn = _syn([-2.6, -1.2, 1.2, 2.6])
    r = suggest_topologies(syn, current=[(1, 3), (1, 4)], time_budget=0.8)
    assert r["n_zeros"] == 4
    assert r["candidates"]
    # 宽 CQ ×2 是实测最干净的那个
    tags = [c["tag"] for c in r["candidates"]]
    assert any("CQ" in t for t in tags)


def test_suggest_confirms_current_when_it_works():
    syn = _syn([-2.2, 2.6])
    r = suggest_topologies(syn, current=[(1, 3), (1, 4)], time_budget=0.8)
    assert r["current"]["achievable"] is True
    assert "可以实现" in r["message"]


def test_suggest_respects_available_windows():
    """只允许用 HFSS 里真实存在的窗口 —— 建议不能凭空造几何。"""
    syn = _syn([-2.2, 1.2, 2.6])
    r = suggest_topologies(syn, current=[(1, 3), (1, 4)], time_budget=0.8,
                           available=[(1, 3), (1, 4)])
    assert r["candidates"] == []
    assert "找不到" in r["message"]


def test_suggest_reports_off_axis_zeros():
    """非实轴零点：实对称矩阵实现不了，必须明说而不是给个永远降不下去的残差。"""
    syn = synthesize(8, 22.0, [complex(-2.0, 0.6), complex(-2.0, -0.6)],
                     f0_hz=F0, bw_hz=BW)
    r = suggest_topologies(syn, current=[(1, 3)], time_budget=0.6)
    assert len(r["off_axis"]) == 2
    assert r["n_zeros"] == 0                     # 实轴上一个都没有
    assert "实轴" in r["message"]


def test_suggest_top_k_limits():
    syn = _syn([-2.2, 1.2, 2.6])
    r = suggest_topologies(syn, time_budget=0.6, top_k=2)
    assert len(r["candidates"]) <= 2


def test_suggest_without_current_still_works():
    syn = _syn([-2.2, 2.6])
    r = suggest_topologies(syn, time_budget=0.6)
    assert r["current"] is None
    assert r["candidates"]
