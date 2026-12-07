"""拓扑定义 -> 自由度角色表（HFSS 模型的耦合结构是唯一权威）。

背景：自由度以前是照「综合页耦合矩阵的非零条目」推的，而综合页默认是折叠形
（8 腔 + 2 零点 -> 交叉耦合落在 M(3,6)/M(4,6)），和用户 HFSS 模型里的
(1,3)/(1,4) 窗口对不上，绑定表里根本没有那两行。现在拓扑由用户显式定义，
自由度 = 对角 + 主线（含两端抽头）+ 拓扑里的交叉耦合。
"""
from __future__ import annotations

import numpy as np
import pytest

from pzsyn import hfss_session as hs

TOPO = {"n": 8, "bypass": [{"i": 1, "j": 3, "frozen": True},
                           {"i": 1, "j": 4, "frozen": False}]}


# --------------------------------------------------------------------------
# parse_topology
# --------------------------------------------------------------------------
def test_parse_keeps_only_cross_couplings():
    t = hs.parse_topology({"n": 8, "bypass": [
        {"i": 1, "j": 2},          # 主线 -> 丢
        {"i": 3, "j": 3},          # 对角 -> 丢
        {"i": 1, "j": 4},          # 交叉耦合 -> 留
        {"i": 4, "j": 1},          # 反向 -> 归一化后留
        {"i": 0, "j": 2},          # 源端 CT -> 留
    ]})
    assert [(d["i"], d["j"]) for d in t["bypass"]] == [(0, 2), (1, 4)]
    # 主线、对角、以及与 (1,4) 重复的反向条目
    assert len(t["dropped"]) == 3


def test_parse_reports_why_entries_were_dropped():
    t = hs.parse_topology({"n": 8, "bypass": [
        {"i": 1, "j": 2}, {"i": 2, "j": 2}, {"i": 1, "j": 4}, {"i": 1, "j": 4},
        {"i": 0, "j": 99}, {"i": 5},
    ]})
    why = [d["why"] for d in t["dropped"]]
    assert any("主线" in w for w in why)
    assert any("对角" in w for w in why)
    assert any("重复" in w for w in why)
    assert any("超出" in w for w in why)
    assert any("缺 i/j" in w for w in why)


def test_parse_accepts_bare_entry_list():
    t = hs.parse_topology([{"i": 1, "j": 4}], n_default=8)
    assert t["n"] == 8 and t["n2"] == 10
    assert t["bypass"] == [{"i": 1, "j": 4, "frozen": False}]


def test_parse_clamps_cavity_count():
    assert hs.parse_topology({"n": 1})["n"] == 2
    assert hs.parse_topology({"n": 999})["n"] == 24
    assert hs.parse_topology({"n": "abc"})["n"] == hs.N_CAVITY


# --------------------------------------------------------------------------
# roles_from_matrix(topo=...)
# --------------------------------------------------------------------------
def test_roles_follow_topology_not_synthesis_matrix():
    j = hs.roles_from_matrix(None, None, topo=TOPO)
    assert j["source"] == "topology"
    assert j["order"] == 8 and j["n2"] == 10
    keys = {(r["i"], r["j"]) for r in j["roles"]}
    # 腔频 + 主线（含两端抽头）+ 两条交叉耦合
    assert keys == ({(k, k) for k in range(1, 9)}
                    | {(k, k + 1) for k in range(0, 9)}
                    | {(1, 3), (1, 4)})
    assert len(j["roles"]) == 8 + 9 + 2


def test_topology_roles_have_user_frozen_flag():
    j = hs.roles_from_matrix(None, None, topo=TOPO)
    by_entry = {(r["i"], r["j"]): r for r in j["roles"]}
    assert by_entry[(1, 3)]["frozen"] is True
    assert by_entry[(1, 4)]["frozen"] is False
    assert "写死" in by_entry[(1, 3)]["hint"]
    # 主线与腔频永远不冻结
    assert by_entry[(1, 2)]["frozen"] is False
    assert by_entry[(1, 1)]["frozen"] is False


def test_topology_roles_keep_taps():
    j = hs.roles_from_matrix(None, None, topo=TOPO)
    by_key = {r["key"]: r for r in j["roles"]}
    assert by_key["in1"]["kind"] == "tap" and by_key["in1"]["i"] == 0
    assert by_key["in2"]["kind"] == "tap" and by_key["in2"]["j"] == 9


def test_topology_roles_without_matrix_have_no_targets():
    """没有目标矩阵就别编目标值 —— 前端显示「—」，由 ASM 预览给真值。"""
    j = hs.roles_from_matrix(None, None, topo=TOPO)
    assert all(r["target"] is None for r in j["roles"])


def test_topology_roles_fill_targets_when_matrix_matches():
    m = np.zeros((10, 10))
    m[1, 4] = m[4, 1] = 0.18
    m[0, 1] = m[1, 0] = 0.9
    j = hs.roles_from_matrix(m.tolist(), fbw=0.0708, topo=TOPO)
    by_entry = {(r["i"], r["j"]): r for r in j["roles"]}
    assert abs(by_entry[(1, 4)]["target"] - 0.18) < 1e-12
    assert abs(by_entry[(0, 1)]["target_m"] - 0.9) < 1e-12
    # 抽头给 Qe
    assert by_entry[(0, 1)]["target"] > 0


def test_topology_ignores_matrix_of_wrong_size():
    m = np.zeros((7, 7))            # 5 腔的矩阵，配 8 腔拓扑
    j = hs.roles_from_matrix(m.tolist(), fbw=0.07, topo=TOPO)
    assert j["order"] == 8
    assert all(r["target"] is None for r in j["roles"])


def test_source_ct_gets_its_own_label():
    j = hs.roles_from_matrix(None, None,
                             topo={"n": 8, "bypass": [{"i": 0, "j": 2}]})
    r = next(x for x in j["roles"] if (x["i"], x["j"]) == (0, 2))
    assert r["kind"] == "coup" and "CT" in r["label"]


def test_topology_echo_and_dropped_reported():
    j = hs.roles_from_matrix(None, None,
                             topo={"n": 8, "bypass": [{"i": 1, "j": 2},
                                                       {"i": 1, "j": 4}]})
    assert j["topology"]["bypass"] == [{"i": 1, "j": 4, "frozen": False}]
    assert len(j["topology"]["dropped"]) == 1


# --------------------------------------------------------------------------
# 向后兼容：不传 topo 时行为不变
# --------------------------------------------------------------------------
def test_legacy_default_roles_unchanged():
    j = hs.roles_from_matrix(None)
    assert j["source"] == "default"
    assert len(j["roles"]) > 0


def test_legacy_matrix_roles_unchanged():
    m = np.zeros((10, 10))
    for k in range(9):
        m[k, k + 1] = m[k + 1, k] = 0.9
    m[3, 6] = m[6, 3] = 0.1
    j = hs.roles_from_matrix(m.tolist(), fbw=0.07)
    assert j["source"] == "target"
    assert any((r["i"], r["j"]) == (3, 6) for r in j["roles"])


def test_payload_roles_accepts_topo():
    j = hs.payload({"action": "roles", "topo": TOPO})
    assert j["ok"] and j["source"] == "topology"
    assert len(j["roles"]) == 19


# --------------------------------------------------------------------------
# 绑定持久化带上拓扑
# --------------------------------------------------------------------------
def test_bindings_round_trip_topology(tmp_path, monkeypatch):
    monkeypatch.setattr(hs, "BIND_FILE", str(tmp_path / "b.json"))
    hs.save_bindings({"project": "P", "design": "D", "binding": {"f1": "r1"},
                      "topo": TOPO})
    j = hs.get_bindings({"project": "P", "design": "D"})
    assert j["found"] is True
    assert j["topo"] == TOPO
    assert j["binding"] == {"f1": "r1"}


def test_bindings_without_topology_stay_none(tmp_path, monkeypatch):
    monkeypatch.setattr(hs, "BIND_FILE", str(tmp_path / "b.json"))
    hs.save_bindings({"project": "P2", "design": "D2", "binding": {}})
    j = hs.get_bindings({"project": "P2", "design": "D2"})
    assert j["topo"] is None
