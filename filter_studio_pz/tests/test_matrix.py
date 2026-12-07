"""耦合矩阵报告：规范形（folded/transversal/arrow）与**指定拓扑**（1-3 / 1-4）两种口径。

锁住的事实：
  * 两种口径字段完全一致（前端同一套渲染）；
  * 1-3 + 1-4（CQ）能实现 → achievable=True、拓扑外残差 ~1e-9；
  * 只给 1-3（要两个零点）**做不出来** → 必须照实报 unrealizable，
    不能拿一个「拓扑内对、响应不对」的矩阵去闭环；
  * ``/api/matrix`` 的 ``zero_nodes`` 校验：主线 / 自环 / 越界 / 重复都要拒绝。
"""

import numpy as np
import pytest

from pzsyn.matrix import matrix_report, topology_report
from pzsyn.poly import synthesize

F0 = 2.684e9
BW = 190e6


def _syn(zeros=(-2.2, 2.6), order=8, rl=22.0):
    return synthesize(order, rl, [complex(z, 0) for z in zeros],
                      f0_hz=F0, bw_hz=BW)


def test_folded_and_topology_reports_share_the_same_fields():
    syn = _syn()
    folded = matrix_report(syn, form="folded")
    topo = topology_report(syn, [(1, 3), (1, 4)])
    extra = {"method", "rmse", "achievable", "edges"}
    assert set(topo) - set(folded) == extra
    assert not set(folded) - set(topo)
    for key in ("n", "n2", "fbw", "f0_ghz", "bw_mhz"):
        assert topo[key] == folded[key]


def test_cq_pair_is_realizable_and_puts_couplings_on_1_3_and_1_4():
    """1-3 与 1-4 组成 CQ，出一高一低两个零点 —— 矩阵必须落在这两个窗口上。"""
    topo = topology_report(_syn(), [(1, 3), (1, 4)])
    assert topo["achievable"] is True
    assert topo["method"] != "unrealizable"
    assert topo["rmse"] < 1e-6
    assert sorted(tuple(e) for e in topo["edges"]) == [(1, 3), (1, 4)]
    cross = {(c["i"], c["j"]) for c in topo["cross"]}
    assert cross == {(1, 3), (1, 4)}
    # 拓扑外不许残留耦合（否则闭环会去推一个不存在的窗口）
    m = np.asarray(topo["matrix"], float)
    n2 = m.shape[0]
    for i in range(n2):
        for k in range(i + 1, n2):
            if k == i + 1 or (i, k) in {(1, 3), (1, 4)}:
                continue
            assert abs(m[i, k]) < 1e-6, (i, k, m[i, k])
    # 响应自检：真的等价于综合目标
    assert topo["verify"]["s11_err"] < 1e-6
    assert topo["verify"]["s21_mag_err"] < 1e-6


def test_single_bypass_for_two_zeros_is_reported_unrealizable():
    """两个零点只给一条旁路（1-3）做不到 —— 必须照实报，不能糊过去。"""
    topo = topology_report(_syn(), [(1, 3)])
    assert topo["achievable"] is False
    assert topo["method"] == "unrealizable"
    assert topo["rmse"] > 1e-6


def test_empty_edges_falls_back_to_folded():
    topo = topology_report(_syn(), [])
    assert topo["achievable"] is True
    assert topo["method"] == "folded"
    assert topo["edges"] == []


# --------------------------------------------------------------------------
# /api/matrix 的 zero_nodes 校验
# --------------------------------------------------------------------------
def test_zero_nodes_accepts_cross_couplings():
    from pzsyn.web import _zero_nodes
    body = {"order": 8, "zero_nodes": [[1, 3], None, [4, 1]]}
    assert _zero_nodes(body) == [(1, 3), (1, 4)]


def test_zero_nodes_empty_means_no_topology():
    from pzsyn.web import _zero_nodes
    assert _zero_nodes({"order": 8}) == []
    assert _zero_nodes({"order": 8, "zero_nodes": [None, None]}) == []


@pytest.mark.parametrize("nodes, msg", [
    ([[1, 2]], "主线"),
    ([[2, 2]], "同一个腔"),
    ([[1, 9]], "超出"),
    ([[1, 3], [3, 1]], "重复"),
    ([[1]], "两个整数"),
])
def test_zero_nodes_rejects_bad_input(nodes, msg):
    from pzsyn.web import _zero_nodes
    with pytest.raises(ValueError) as ei:
        _zero_nodes({"order": 8, "zero_nodes": nodes})
    assert msg in str(ei.value)
