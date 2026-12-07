"""项目存档 + 自由度角色 / 绑定持久化的测试（全部不依赖 AEDT）。"""
from __future__ import annotations

import json

import numpy as np
import pytest

from pzsyn import hfss_session as hs
from pzsyn import projects as P


# --------------------------------------------------------------------------
# 项目存档
# --------------------------------------------------------------------------
@pytest.fixture()
def proj_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "PROJECT_DIR", tmp_path / "projects")
    return P.PROJECT_DIR


def test_clean_name_rejects_traversal_and_reserved():
    for bad in ("../x", "a/b", "a\\b", "a:b", "a*b", "a?b", 'a"b',
                "a<b", "a>b", "a|b", "..", ".", "", "   ", "x" * 81):
        with pytest.raises(ValueError):
            P.clean_name(bad)
    assert P.clean_name("  8腔 190MHz  ") == "8腔 190MHz"


def test_clean_name_rejects_non_string():
    with pytest.raises(ValueError):
        P.clean_name(123)


def test_save_load_roundtrip(proj_dir):
    proj = {"order": 8, "zeros": [[2.5, 0], [-2.5, 0.3]],
            "specs": [{"f1": "1800", "f2": "1840", "db": "43"}],
            "hfss": {"binding": {"f1": "r1"}, "limits": {"f1": {"lo": 0.1}}}}
    r = P.save_project("测试项目", proj)
    assert r["ok"] and r["name"] == "测试项目"
    got = P.load_project("测试项目")
    assert got["ok"] and got["project"] == proj
    assert got["saved"]


def test_save_rejects_non_dict(proj_dir):
    with pytest.raises(ValueError):
        P.save_project("x", ["not", "a", "dict"])


def test_save_overwrites_same_name(proj_dir):
    P.save_project("dup", {"v": 1})
    P.save_project("dup", {"v": 2})
    assert P.load_project("dup")["project"] == {"v": 2}
    assert len(P.list_projects()["projects"]) == 1


def test_list_sorted_and_has_meta(proj_dir):
    P.save_project("a", {"x": 1})
    P.save_project("b", {"x": 2})
    items = P.list_projects()["projects"]
    assert {i["name"] for i in items} == {"a", "b"}
    for i in items:
        assert i["size"] > 0 and len(i["mtime"]) == 16


def test_load_missing_and_corrupt(proj_dir):
    with pytest.raises(ValueError):
        P.load_project("不存在")
    proj_dir.mkdir(parents=True, exist_ok=True)
    (proj_dir / "坏.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        P.load_project("坏")
    (proj_dir / "裸.json").write_text('{"order": 5}', encoding="utf-8")
    # 容忍裸 payload（没有 project 外壳）
    assert P.load_project("裸")["project"] == {"order": 5}


def test_delete(proj_dir):
    P.save_project("del", {"x": 1})
    assert P.delete_project("del")["ok"]
    with pytest.raises(ValueError):
        P.delete_project("del")


def test_save_size_limit(proj_dir, monkeypatch):
    monkeypatch.setattr(P, "MAX_PROJECT_BYTES", 200)
    with pytest.raises(ValueError):
        P.save_project("big", {"blob": "x" * 5000})


def test_no_tmp_left_behind(proj_dir):
    P.save_project("clean", {"x": 1})
    assert not list(proj_dir.glob("*.tmp"))


# --------------------------------------------------------------------------
# 自由度角色
# --------------------------------------------------------------------------
def _folded_like(n=8):
    n2 = n + 2
    m = np.zeros((n2, n2))
    for k in range(1, n + 1):
        m[k, k] = 0.01 * k
    for k in range(1, n):
        m[k, k + 1] = m[k + 1, k] = 0.9
    m[0, 1] = m[1, 0] = 1.05
    m[n, n + 1] = m[n + 1, n] = 1.05
    m[1, 4] = m[4, 1] = 0.18          # 交叉耦合
    m[1, 3] = m[3, 1] = -0.12         # 1-3：几何写死
    return m


def test_roles_default_has_8_resonators_and_taps():
    r = hs.roles_from_matrix(None)
    assert r["ok"] and r["source"] == "default" and r["order"] == 8
    keys = [x["key"] for x in r["roles"]]
    assert [k for k in keys if k.startswith("f")] == [f"f{i}" for i in range(1, 9)]
    assert "in1" in keys and "in2" in keys
    assert "m12" in keys and "m14" in keys


def test_roles_from_target_matrix():
    m = _folded_like()
    r = hs.roles_from_matrix(m.tolist(), fbw=0.0708)
    assert r["source"] == "target"
    by = {x["key"]: x for x in r["roles"]}
    assert by["f3"]["target"] == pytest.approx(0.03)
    assert by["m12"]["target"] == pytest.approx(0.9)
    assert by["m14"]["kind"] == "coup" and by["m14"]["frozen"] is False
    # 1-3 自 2026-12-06 起已参数化成 r1r3 → 不再标 frozen
    assert by["m13"]["frozen"] is False
    assert by["m13"]["expect"] == "r1r3"
    # 抽头给 Qe 目标
    assert by["in1"]["kind"] == "tap"
    assert by["in1"]["target"] == pytest.approx(1.0 / (0.0708 * 1.05 ** 2))
    # 不存在的耦合不进表
    assert "m25" not in by


def test_roles_skips_zero_entries():
    m = _folded_like()
    m[2, 5] = m[5, 2] = 0.0
    r = hs.roles_from_matrix(m.tolist(), fbw=0.07)
    assert "m25" not in {x["key"] for x in r["roles"]}


def test_roles_accepts_complex_pairs():
    m = _folded_like()
    rows = [[(v if abs(v) < 1e-12 else [float(v), 0.0]) for v in row]
            for row in m.tolist()]
    r = hs.roles_from_matrix(rows, fbw=0.07)
    by = {x["key"]: x for x in r["roles"]}
    assert by["m12"]["target"] == pytest.approx(0.9)


def test_roles_expect_names_match_hfss_model():
    r = hs.roles_from_matrix(None)
    by = {x["key"]: x["expect"] for x in r["roles"]}
    assert by["f1"] == "r1" and by["f8"] == "r8"
    assert by["m12"] == "r1r2" and by["m14"] == "r1r4"
    assert by["in1"] == "in1" and by["in2"] == "in2"


def test_roles_order_is_res_then_couplings():
    r = hs.roles_from_matrix(_folded_like().tolist(), fbw=0.07)
    kinds = [x["kind"] for x in r["roles"]]
    assert kinds[:8] == ["res"] * 8
    assert set(kinds[8:]) <= {"tap", "coup"}


# --------------------------------------------------------------------------
# recommend_step（前后端同款规则）
# --------------------------------------------------------------------------
def test_recommend_step_quarter_of_room():
    assert hs.recommend_step(0.5, 0.2, 0.8) == pytest.approx(0.075)


def test_recommend_step_never_below_hfss_resolution():
    assert hs.recommend_step(0.5, 0.4999, 0.5001) >= 0.002


def test_recommend_step_bounds_not_absed():
    """耦合缝可以合法地从 −0.4 到 0.6：取绝对值会把范围看错。"""
    s = hs.recommend_step(0.0, -0.4, 0.6)
    assert s == pytest.approx(0.1)          # min(0-(-0.4), 0.6-0) = 0.4 → /4


def test_recommend_step_swapped_bounds():
    assert hs.recommend_step(0.5, 0.8, 0.2) == pytest.approx(0.075)


def test_recommend_step_one_sided_and_default():
    assert hs.recommend_step(0.5, 0.2, None) == pytest.approx(0.075)
    assert hs.recommend_step(0.0, None, None, 0.5) == pytest.approx(0.5)
    assert hs.recommend_step(2.0, None, None) == pytest.approx(0.1)


def test_recommend_step_value_outside_range():
    # 上下限都在值的一侧：room = min(0.8, -0.6) < 0 → 退回半宽 (0.4-0.2)/2 = 0.1，
    # 步长 = 0.1/4 = 0.025，绝不给负数
    assert hs.recommend_step(1.0, 0.2, 0.4) == pytest.approx(0.025)


# --------------------------------------------------------------------------
# 绑定持久化
# --------------------------------------------------------------------------
@pytest.fixture()
def bind_file(tmp_path, monkeypatch):
    monkeypatch.setattr(hs, "BIND_FILE", str(tmp_path / "hfss_bindings.json"))
    return hs.BIND_FILE


def test_bind_roundtrip(bind_file):
    body = {"project": "P1", "design": "D1",
            "binding": {"f1": "r1", "m12": "r1r2"},
            "limits": {"f1": {"lo": 0.1, "hi": 0.3}},
            "steps": {"f1": 0.02}, "step_caps": {"f1": 0.1},
            "enabled": {"f1": True, "m13": False},
            "first_step": {"r1": 0.2178}}
    r = hs.save_bindings(body)
    assert r["ok"] and r["n_bound"] == 2 and r["key"] == "P1|D1"
    got = hs.get_bindings({"project": "P1", "design": "D1"})
    assert got["found"] and got["binding"] == body["binding"]
    assert got["limits"]["f1"] == {"lo": 0.1, "hi": 0.3}
    assert got["steps"]["f1"] == 0.02 and got["step_caps"]["f1"] == 0.1
    assert got["enabled"]["m13"] is False
    assert got["first_step"]["r1"] == 0.2178


def test_bind_is_keyed_per_project_design(bind_file):
    hs.save_bindings({"project": "A", "design": "D", "binding": {"f1": "r1"}})
    hs.save_bindings({"project": "B", "design": "D", "binding": {"f1": "x1"}})
    assert hs.get_bindings({"project": "A", "design": "D"})["binding"] == {"f1": "r1"}
    assert hs.get_bindings({"project": "B", "design": "D"})["binding"] == {"f1": "x1"}
    assert hs.get_bindings({"project": "C", "design": "D"})["found"] is False


def test_bind_overwrite_same_key(bind_file):
    hs.save_bindings({"project": "A", "design": "D", "binding": {"f1": "r1"}})
    hs.save_bindings({"project": "A", "design": "D", "binding": {"f1": "r9"}})
    assert hs.get_bindings({"project": "A", "design": "D"})["binding"] == {"f1": "r9"}


def test_bind_missing_file_is_empty(bind_file):
    assert hs.load_bindings() == {}
    got = hs.get_bindings({"project": "X", "design": "Y"})
    assert got["ok"] and got["found"] is False and got["binding"] == {}


def test_bind_corrupt_file_is_tolerated(bind_file):
    with open(bind_file, "w", encoding="utf-8") as fh:
        fh.write("{broken")
    assert hs.load_bindings() == {}
    # 坏文件不该让保存失败
    assert hs.save_bindings({"project": "A", "design": "D",
                             "binding": {"f1": "r1"}})["ok"]


def test_payload_actions_exist():
    assert hs.payload({"action": "roles"})["ok"]
    assert hs.payload({"action": "recommend_step", "value": 0.5,
                       "lo": 0.2, "hi": 0.8})["step"] == pytest.approx(0.075)
    r = hs.payload({"action": "bind", "project": "ZZ", "design": "YY",
                    "binding": {"f1": "r1"}})
    assert r["ok"]
    assert hs.payload({"action": "binding_get", "project": "ZZ",
                       "design": "YY"})["found"]
    # 清掉测试键，别污染真实工程的绑定
    data = hs.load_bindings()
    data.pop("ZZ|YY", None)
    with open(hs.BIND_FILE, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False)
