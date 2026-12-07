"""HFSS 联动链路的测试（不依赖 AEDT）。

覆盖
----
* 变量 ↔ 矩阵条目的静态映射、绑定表排序与 optimize 标记
* 变量表达式解析（mm / ohm 两种单位）
* ``reduce_external`` + ``coupling_from_ybare`` 的**解析验证**：用已知耦合
  矩阵造出裸网络 Y，确认端接口径能精确还原腔间耦合、腔频与外部负载电导
  （含端口耦合系数 κ 不均匀、有耗的情形）
* 真实 .s10p（存在才跑）：8 腔全部可信
* 导出自检 ``_verify_export``：陈旧文件 / 不可解析都要拒绝
* 会话层的静态动作（status / mapping / 未知动作 / 坏路径）
"""
from __future__ import annotations

import os
import time

import numpy as np
import pytest

from pzsyn import hfss, hfss_session
from pzsyn.hfss import (CAVITY_ENTRY, FIXED_VARS, FROZEN_ENTRIES, N2,
                        NODE_ORDER, VAR_TO_ENTRY, compare_with_target,
                        matrix_from_snp, reduce_external, snp_to_ynorm,
                        var_role)
from pzsyn.hfss_driver import (HFSSDriver, _parse_expr, classify_variable,
                               parse_variable_list, round4)
from pzsyn.sim_worker import _verify_export
from pzsyn.ymatrix import coupling_from_ybare, scale_free_matrix

# 桌面上用户导出的 10 端口文件（有就用真实数据，没有就跳过）
REAL_SNP = "C:/Users/arisp/Desktop/Project1_HFSSDesign1.s10p"


# --------------------------------------------------------------------------
# 变量映射
# --------------------------------------------------------------------------
def test_var_role_covers_all_model_variables():
    assert var_role("r3") == ("cavity", (3, 3))
    assert var_role("r1r2") == ("coupling", (1, 2))
    assert var_role("r7r8") == ("coupling", (7, 8))
    assert var_role("in1") == ("tap", (0, 1))
    assert var_role("in2") == ("tap", (8, 9))
    assert var_role("r1r4") == ("cross", (1, 4))
    # 2026-12-06 起 2-3 窗口由 r2r3h 驱动，旧的 r2r3 弃用
    assert var_role("r2r3h") == ("coupling", (2, 3))
    assert var_role("r2r3") == ("fixed", None)
    assert var_role("probe_z") == ("fixed", None)
    assert var_role("foo") == ("raw", None)


def test_every_default_entry_has_a_variable():
    """ASM 默认条目必须都能反查到几何变量，否则闭环起不来。"""
    for i, k in hfss.DEFAULT_ENTRIES:
        assert hfss.entry_to_var(i, k), f"条目 ({i},{k}) 没有变量"


def test_node_order_is_source_cavities_load():
    assert NODE_ORDER[0] == 1 and NODE_ORDER[-1] == 2
    assert NODE_ORDER[1:-1] == list(range(3, 11))


def test_binding_table_order_and_flags():
    variables = {
        "probe_z": {"value": 1.0e6, "unit": "ohm", "expr": "1000000ohm"},
        "r1r2": {"value": -1.7428, "unit": "mm", "expr": "-1.7428mm"},
        "r2": {"value": 0.1549, "unit": "mm", "expr": "0.1549mm"},
        "r2r3h": {"value": 4.8645, "unit": "mm", "expr": "4.8645mm"},
        "r2r3": {"value": -4.6772, "unit": "mm", "expr": "-4.6772mm"},
        "in1": {"value": 0.5777, "unit": "mm", "expr": "0.5777mm"},
        "mystery": {"value": 1.0, "unit": "mm", "expr": "1mm"},
    }
    rows = hfss_session.binding_table(variables)
    names = [r["name"] for r in rows]
    # 腔频 → 耦合（r1r2 排在 r2r3h 前）→ 抽头 → 固定（probe_z, r2r3）→ 未映射
    assert names == ["r2", "r1r2", "r2r3h", "in1", "probe_z", "r2r3", "mystery"]
    by = {r["name"]: r for r in rows}
    assert by["r2"]["optimize"] and by["r1r2"]["optimize"] and by["in1"]["optimize"]
    assert by["r2r3h"]["optimize"] and by["r2r3h"]["entry"] == [2, 3]
    assert not by["r2r3"]["optimize"] and by["r2r3"]["entry"] is None
    assert not by["probe_z"]["optimize"]
    assert not by["mystery"]["optimize"]
    assert by["probe_z"]["unit"] == "ohm"
    assert by["r2r3"]["note"] and "弃用" in by["r2r3"]["note"]


def test_static_mapping_payload():
    mp = hfss_session.mapping()
    assert mp["ok"] and mp["n_cavity"] == 8 and mp["n2"] == N2
    assert len(mp["rows"]) == len(CAVITY_ENTRY) + len(VAR_TO_ENTRY) + len(FIXED_VARS)
    # 2026-12-06 起 1-3 窗口已参数化成 r1r3 → 不再是写死条目
    assert FROZEN_ENTRIES == ()
    assert mp["frozen"] == []
    assert any(r["var"] == "r1r3" and r["entry"] == [1, 3] for r in mp["rows"])


# --------------------------------------------------------------------------
# 变量表达式解析
# --------------------------------------------------------------------------
@pytest.mark.parametrize("text,want", [
    ("4.6mm", (4.6, "mm")),
    ("-3mm", (-3.0, "mm")),
    ("0.5 cm", (5.0, "mm")),
    ("1000000ohm", (1.0e6, "ohm")),
    ("1.2kohm", (1200.0, "ohm")),
    ("50", (50.0, "mm")),
])
def test_parse_expr(text, want):
    assert _parse_expr(text) == want


def test_classify_and_parse_variable_list():
    assert classify_variable("r1r4") == ("c", 14)
    assert classify_variable("r7") == ("f", 7)
    assert classify_variable("in2") == ("in", 2)
    txt = "r1 = 0.2178mm\nin1\t0.5777mm\n$Global = 1\n! 注释\nprobe_z: 1000000ohm"
    got = parse_variable_list(txt)
    assert got["r1"] == 0.2178 and got["in1"] == 0.5777
    assert got["probe_z"] == 1.0e6
    assert "$Global" not in got
    assert round4(1.23456789) == 1.2346


# --------------------------------------------------------------------------
# 解析验证：已知矩阵 → 裸网络 Y → 端接 Schur → 回归还原
# --------------------------------------------------------------------------
def _model_y(omega, m, c_ports=(0.0, 0.0), kappa=None, delta=None):
    """按 ``Y_bare = jΩC + jM``（+ 损耗 δ）造裸网络导纳。

    kappa = 各端口与腔模的耦合系数：``Y_meas = K·Y·K``（K=diag(kappa)）。
    """
    n2 = m.shape[0]
    c = np.eye(n2)
    c[0, 0], c[-1, -1] = c_ports
    y = np.zeros((omega.size, n2, n2), complex)
    for i, om in enumerate(omega):
        a = 1j * om * c + 1j * m
        if delta is not None:
            d = np.zeros((n2, n2))
            d[1:-1, 1:-1] = np.diag(delta)
            a = a + d
        y[i] = a
    if kappa is not None:
        k = np.diag(np.asarray(kappa, float))
        y = np.einsum("ij,fjk,kl->fil", k, y, k)
    return y


def _folded_like(n=8):
    """折叠主线 + 一条交叉耦合的测试矩阵。"""
    n2 = n + 2
    m = np.zeros((n2, n2))
    m[0, 1] = m[1, 0] = 1.03
    for k in range(1, n):
        v = 0.85 - 0.05 * k
        m[k, k + 1] = m[k + 1, k] = v
    m[n, n + 1] = m[n + 1, n] = 1.03
    m[1, 4] = m[4, 1] = 0.17
    for k in range(1, n + 1):
        m[k, k] = 0.05 * (k - n / 2)          # 各腔失谐
    return m


def test_reduce_term_recovers_couplings_and_loading():
    """端接口径：腔间耦合、腔频精确还原，腔 1/N 对角多出 M_S1²/M_LN²。"""
    n = 8
    m = _folded_like(n)
    om = np.linspace(-1.2, 1.2, 121)
    y = _model_y(om, m)
    yc = reduce_external(y, mode="term")
    assert yc.shape == (om.size, n, n)
    res = coupling_from_ybare(yc, om)
    mm, c, re_c = res["m"], res["c"], res["re_const"]

    # 腔对角电容 = 1（理想端口，κ=1）
    np.testing.assert_allclose(np.diag(c), np.ones(n), atol=1e-9)
    # 腔间耦合（未归一化即等于真值）
    for i in range(n):
        for k in range(i + 1, n):
            np.testing.assert_allclose(mm[i, k], m[i + 1, k + 1], atol=1e-9)
    # 腔频：Ω_k = −M_kk/C_kk
    for j in range(n):
        np.testing.assert_allclose(-mm[j, j] / c[j, j], -m[j + 1, j + 1],
                                   atol=1e-9)
    # 外部负载：Re(Y_11) = M_S1²，Re(Y_NN) = M_LN²
    np.testing.assert_allclose(re_c[0, 0], m[0, 1] ** 2, atol=1e-9)
    np.testing.assert_allclose(re_c[-1, -1], m[n, n + 1] ** 2, atol=1e-9)
    # 中间腔没有外部负载
    np.testing.assert_allclose(np.diag(re_c)[1:-1], 0.0, atol=1e-9)


def test_reduce_bare_is_ideal_cavity_block():
    """短路口径在**理想模型**里也干净（污染只来自物理馈线）。"""
    m = _folded_like(8)
    om = np.linspace(-1.2, 1.2, 61)
    yc = reduce_external(_model_y(om, m), mode="bare")
    res = coupling_from_ybare(yc, om)
    for i in range(8):
        for k in range(i + 1, 8):
            np.testing.assert_allclose(res["m"][i, k], m[i + 1, k + 1], atol=1e-9)
    np.testing.assert_allclose(np.diag(res["re_const"]), 0.0, atol=1e-9)


def test_scale_free_removes_port_coupling_coefficient():
    """端口耦合系数 κ 不均匀时，scale-free 的 M' 与腔频仍与真值一致。"""
    n = 8
    m = _folded_like(n)
    om = np.linspace(-1.2, 1.2, 121)
    kappa = np.array([1.0] + list(0.35 + 0.04 * np.arange(n)) + [1.0])
    y = reduce_external(_model_y(om, m, kappa=kappa), mode="term")
    res = coupling_from_ybare(y, om)
    msf = scale_free_matrix(res["m"], res["c"])
    for i in range(n):
        for k in range(i + 1, n):
            np.testing.assert_allclose(msf[i, k], m[i + 1, k + 1], atol=1e-9)
        # 腔频与 κ 无关
        np.testing.assert_allclose(-res["m"][i, i] / res["c"][i, i],
                                   -m[i + 1, i + 1], atol=1e-9)
    # 外部负载 M_S1² = Re(Y_11)/C_11
    np.testing.assert_allclose(res["re_const"][0, 0] / res["c"][0, 0],
                               m[0, 1] ** 2, atol=1e-9)


def test_loss_shows_up_as_real_part():
    n = 8
    m = _folded_like(n)
    om = np.linspace(-1.2, 1.2, 81)
    delta = np.full(n, 0.02)
    y = reduce_external(_model_y(om, m, delta=delta), mode="term")
    res = coupling_from_ybare(y, om)
    # 中间腔：Re 常数 = δ；边缘腔 = δ + 外部负载
    np.testing.assert_allclose(np.diag(res["re_const"])[1:-1], 0.02, atol=1e-9)
    assert res["re_const"][0, 0] > 0.02


def test_reduce_external_modes_shape():
    om = np.linspace(-1, 1, 5)
    y = _model_y(om, _folded_like(8))
    for mode in ("term", "bare"):
        assert reduce_external(y, mode=mode).shape == (5, 8, 8)
    # open 口径要 Y_ee 可逆：理想模型里端口没有自导纳（Y_SS=0）会奇异，
    # 所以必须给端口一点电容/自耦合才有意义（物理上就是馈线）。而且 Ω=0 时
    # jΩ·c_ports 仍为 0 —— 避开 0 频点。
    om2 = np.linspace(0.4, 1.6, 5)
    y2 = _model_y(om2, _folded_like(8), c_ports=(0.4, 0.4))
    assert reduce_external(y2, mode="open").shape == (5, 8, 8)


# --------------------------------------------------------------------------
# 真实数据
# --------------------------------------------------------------------------
@pytest.mark.skipif(not os.path.isfile(REAL_SNP), reason="桌面 .s10p 不在")
def test_matrix_from_real_snp():
    r = matrix_from_snp(REAL_SNP, 2.684e9, 190e6, span=1.2)
    assert r["ok"] and r["n"] == 8 and r["mode"] == "term"
    # 端接口径下 8 个腔全部干净
    assert r["resid_max"] < 0.05
    assert all(x["reliable"] for x in r["resonators"])
    assert all(x["f_offset_mhz"] is not None for x in r["resonators"])
    # 主线耦合都是可信的有限值
    mainline = [c for c in r["couplings"] if c["role"] == "coupling"]
    assert len(mainline) == 7
    for c in mainline:
        assert c["reliable"] and c["bw_mhz"] is not None
    # 抽头给出 Qe
    taps = [c for c in r["couplings"] if c["role"] == "tap"]
    assert len(taps) == 2 and all(t["qe"] for t in taps)
    # 腔对角电容为正（κ²）
    assert all(v > 0 for v in r["c_diag"])


@pytest.mark.skipif(not os.path.isfile(REAL_SNP), reason="桌面 .s10p 不在")
def test_snp_to_ynorm_reorders_ports():
    f, y_n, ref = snp_to_ynorm(REAL_SNP)
    assert y_n.shape[1:] == (N2, N2)
    assert f.size > 100 and ref > 0
    # 互易性：Y 必须对称（snp 已验证互易 1e-14）
    asym = float(np.max(np.abs(y_n - np.swapaxes(y_n, 1, 2))))
    assert asym < 1e-6 * float(np.max(np.abs(y_n)))


@pytest.mark.skipif(not os.path.isfile(REAL_SNP), reason="桌面 .s10p 不在")
def test_compare_with_target_on_real_snp():
    meas = matrix_from_snp(REAL_SNP, 2.684e9, 190e6, span=1.2)
    tm = _folded_like(8)
    cmp_ = compare_with_target(meas, tm)
    kinds = {r["kind"] for r in cmp_["rows"]}
    assert kinds == {"freq", "coupling"}
    assert len(cmp_["rows"]) == 8 + len(VAR_TO_ENTRY)
    # 目标矩阵的 M_kk>0 ⟹ 目标失谐为负
    r1 = next(r for r in cmp_["rows"] if r["var"] == "r1")
    assert r1["kind"] == "freq" and r1["target"] == -tm[1, 1] * 190.0 / 2.0


def test_compare_rejects_wrong_dimension():
    meas = {"n": 8, "n2": 10, "bw_mhz": 190.0,
            "resonators": [], "couplings": []}
    with pytest.raises(ValueError):
        compare_with_target(meas, np.zeros((7, 7)))


# --------------------------------------------------------------------------
# 导出自检
# --------------------------------------------------------------------------
def test_verify_export_rejects_missing(tmp_path):
    ok, msg = _verify_export(str(tmp_path / "nope.s10p"), time.time())
    assert not ok and "没有生成" in msg


def test_verify_export_rejects_stale(tmp_path):
    p = tmp_path / "old.s10p"
    p.write_text("! x\n# GHz S MA R 50\n", encoding="utf-8")
    old = time.time() - 3600
    os.utime(p, (old, old))
    ok, msg = _verify_export(str(p), time.time())
    assert not ok and "不是本轮" in msg


def test_verify_export_rejects_unparsable(tmp_path):
    p = tmp_path / "bad.s10p"
    p.write_text("! 没有选项行也没有数据\n", encoding="utf-8")
    ok, msg = _verify_export(str(p), time.time())
    assert not ok and "无法解析" in msg


@pytest.mark.skipif(not os.path.isfile(REAL_SNP), reason="桌面 .s10p 不在")
def test_verify_export_accepts_fresh_copy(tmp_path):
    """复制一份并刷新时间戳 = 模拟「本轮刚导出」。"""
    import shutil
    p = tmp_path / "fresh.s10p"
    shutil.copyfile(REAL_SNP, p)
    ok, detail = _verify_export(str(p), time.time())
    assert ok and "10 端口" in detail
    # 而**原文件**是旧的，必须被判为陈旧（这正是闭环要防的坑）
    ok_old, msg_old = _verify_export(REAL_SNP, time.time())
    assert not ok_old and "不是本轮" in msg_old


def test_locate_touchstone_finds_other_port_suffix(tmp_path):
    """AEDT 自己改了后缀（端口数不同）时，按前缀回扫要能找到真实文件。"""
    base = tmp_path / "pz_1.s10p"
    other = tmp_path / "pz_1.s2p"
    other.write_text("x", encoding="utf-8")
    assert HFSSDriver._locate_touchstone(str(base)) == str(other)


# --------------------------------------------------------------------------
# 会话层静态动作
# --------------------------------------------------------------------------
def test_payload_status_and_mapping_without_aedt():
    st = hfss_session.payload({"action": "status"})
    assert st["ok"] and "state" in st and st["mapping"]["n_cavity"] == 8
    mp = hfss_session.payload({"action": "mapping"})
    assert mp["ok"] and mp["rows"]


def test_payload_unknown_action():
    r = hfss_session.payload({"action": "nope"})
    assert not r["ok"] and "未知动作" in r["message"]


def test_payload_matrix_without_path(monkeypatch):
    monkeypatch.setitem(hfss_session.STATE, "last_snp", None)
    r = hfss_session.payload({"action": "matrix"})
    assert not r["ok"] and "snp" in r["message"]


def test_payload_write_requires_values():
    r = hfss_session.payload({"action": "write", "values": {}})
    assert not r["ok"] and "没有要写入" in r["message"]


def test_payload_configure_updates_state():
    r = hfss_session.payload({"action": "configure", "design": "HFSSDesign9"})
    assert r["ok"] and r["state"]["design"] == "HFSSDesign9"
    hfss_session.payload({"action": "configure", "design": "HFSSDesign1"})


# --------------------------------------------------------------------------
# 写变量：不存在名字必须报错（PyAEDT 会静默新建不驱动几何的变量）
# --------------------------------------------------------------------------
class _FakeVar:
    def __init__(self, units):
        self.units = units
        self.expression = "0mm"


class _FakeVM:
    def __init__(self, variables):
        self.variables = variables


class _FakeHFSS:
    def __init__(self, variables):
        self.variable_manager = _FakeVM(variables)
        self.written = {}

    def __setitem__(self, k, v):
        self.written[k] = v


def _driver_with(fake):
    d = HFSSDriver.__new__(HFSSDriver)
    d._require = lambda: fake
    return d


def test_set_variables_rejects_unknown_name():
    """写设计里没有的变量名必须报错。

    2026-12-07 实测：绑定表里 m23 早就指向 ``r2r3h``，ASM 仍在写 ``r2r3``；
    PyAEDT 对未知名字**静默新建一个不驱动任何几何的变量**，于是 44 轮仿真
    里窗口 m23 一动没动（x_c[2,3] 对 r2r3 的对角 R² 只有 0.6%，其他窗口
    90%~100%）。闭环拿信赖域推了一个空变量。
    """
    fake = _FakeHFSS({"r1": _FakeVar("mm"), "r2r3h": _FakeVar("mm")})
    with pytest.raises(KeyError) as ei:
        _driver_with(fake).set_variables({"r2r3": -5.0})
    assert "r2r3" in str(ei.value)
    assert "r2r3h" in str(ei.value)          # 报错要列出实际存在的名字
    assert fake.written == {}                # 一个字都不许写进去


def test_set_variables_writes_known_names_with_their_units():
    fake = _FakeHFSS({"r1": _FakeVar("mm"), "probe_z": _FakeVar("ohm")})
    n = _driver_with(fake).set_variables({"r1": 0.123456, "probe_z": 1e6})
    assert n == 2
    assert fake.written["r1"] == "0.1235mm"          # 4 位小数 + 原有单位
    assert fake.written["probe_z"] == "1000000.0ohm"  # 不能被当成 mm


def test_set_variables_refuses_when_variable_table_unreadable():
    """读不到变量表时不能放行 —— 那正是静默新建最容易发生的情况。"""
    fake = _FakeHFSS({})
    with pytest.raises(RuntimeError):
        _driver_with(fake).set_variables({"r1": 0.1})


# --------------------------------------------------------------------------
# 2-3 窗口驱动量按设计里实际存在的变量解析（Project1 用 r2r3h，老工程只有 r2r3）
# --------------------------------------------------------------------------
def test_resolve_var_map_prefers_r2r3h_when_present():
    from pzsyn.hfss import resolve_var_map
    v2e, fixed = resolve_var_map({"r2r3h": {}, "r2r3": {}})
    assert v2e["r2r3h"] == (2, 3)
    assert "r2r3" not in v2e
    assert "r2r3" in fixed                     # 老变量仍然标成「别绑」


def test_resolve_var_map_falls_back_to_r2r3_on_legacy_design():
    """Project1_probe 里没有 r2r3h，r2r3=+4.8645 才是 2-3 窗口的真驱动量。"""
    from pzsyn.hfss import resolve_var_map, var_role
    v2e, fixed = resolve_var_map({"r1": {}, "r2r3": {}, "r1r2": {}})
    assert v2e["r2r3"] == (2, 3)
    assert "r2r3h" not in v2e
    assert "r2r3" not in fixed
    assert var_role("r2r3", v2e, fixed) == ("coupling", (2, 3))
    # 静态表不受影响
    assert var_role("r2r3") == ("fixed", None)


def test_binding_table_binds_r2r3_on_legacy_design():
    from pzsyn.hfss_session import binding_table
    rows = binding_table({"r1": {"value": 0.2, "unit": "mm"},
                          "r2r3": {"value": 4.8645, "unit": "mm"},
                          "probe_z": {"value": 1e6, "unit": "ohm"}})
    by = {r["name"]: r for r in rows}
    assert by["r2r3"]["entry"] == [2, 3]
    assert by["r2r3"]["optimize"] is True
    assert "r2r3h" in by["r2r3"]["note"]
    assert by["probe_z"]["optimize"] is False
