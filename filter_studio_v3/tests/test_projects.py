"""Project save / load / delete on the server side.

The store is plain JSON files, so the tests work against a temp dir and
also assert that the names cannot escape the projects directory.
"""
import json

import pytest

from filtersyn import gui_server as G

SAMPLE = {
    "order": 6, "rl_db": 22, "f1": "2000", "f2": "2300",
    "df1": "0", "df2": "1", "span": "4", "qu": "500",
    "il_mode": "max", "show_loss": True, "sym": False,
    "zerosF": [2700.0, 1891.7],
    "pairs": [{"i": "1", "j": "3"}, {"i": "", "j": ""}],
    "specs": [{"f1": "2400", "f2": "2600", "db": "45"}],
}


@pytest.fixture()
def projdir(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "PROJECT_DIR", tmp_path / "projects")
    return tmp_path / "projects"


def test_save_then_load_round_trips(projdir):
    G.save_project("demo", SAMPLE)
    got = G.load_project("demo")
    assert got["ok"] is True
    assert got["project"] == SAMPLE
    assert got["name"] == "demo"
    assert got["saved"]                      # timestamp recorded


def test_save_creates_the_directory(projdir):
    assert not projdir.exists()
    G.save_project("first", SAMPLE)
    assert projdir.is_dir()
    assert (projdir / "first.json").exists()


def test_saved_file_is_readable_json(projdir):
    G.save_project("demo", SAMPLE)
    data = json.loads((projdir / "demo.json").read_text(encoding="utf-8"))
    assert data["version"] == 1
    assert data["project"]["zerosF"] == [2700.0, 1891.7]


def test_list_reports_saved_projects(projdir):
    assert G.list_projects()["projects"] == []
    G.save_project("b", SAMPLE)
    G.save_project("a", SAMPLE)
    names = [p["name"] for p in G.list_projects()["projects"]]
    assert sorted(names) == ["a", "b"]
    for p in G.list_projects()["projects"]:
        assert p["mtime"] and p["size"] > 0


def test_list_sorted_newest_first(projdir):
    G.save_project("old", SAMPLE)
    G.save_project("new", SAMPLE)
    names = [p["name"] for p in G.list_projects()["projects"]]
    assert names[0] == "new"          # same second -> stable, new written last


def test_delete_removes_the_file(projdir):
    G.save_project("gone", SAMPLE)
    assert G.delete_project("gone")["ok"] is True
    assert not (projdir / "gone.json").exists()
    assert G.list_projects()["projects"] == []


def test_delete_missing_is_reported(projdir):
    with pytest.raises(ValueError, match="项目不存在"):
        G.delete_project("nope")


def test_load_missing_is_reported(projdir):
    with pytest.raises(ValueError, match="项目不存在"):
        G.load_project("nope")


def test_overwrite_replaces_content(projdir):
    G.save_project("demo", SAMPLE)
    changed = dict(SAMPLE, order=8)
    G.save_project("demo", changed)
    assert G.load_project("demo")["project"]["order"] == 8
    assert len(G.list_projects()["projects"]) == 1


@pytest.mark.parametrize("bad", [
    "", "   ", ".", "..", "a/b", "..\\evil", "sub/dir", "/etc/passwd",
    "a:b", "a*b", "a?b", 'a"b', "a<b", "a>b", "a|b", None, 5,
])
def test_illegal_names_rejected(projdir, bad):
    with pytest.raises(ValueError):
        G.save_project(bad, SAMPLE)
    assert not list(projdir.glob("*.json")) if projdir.exists() else True


def test_long_name_rejected(projdir):
    with pytest.raises(ValueError, match="过长"):
        G.save_project("x" * 200, SAMPLE)


def test_name_is_trimmed(projdir):
    G.save_project("  spaced  ", SAMPLE)
    assert (projdir / "spaced.json").exists()
    assert G.load_project("spaced")["ok"] is True


def test_project_must_be_an_object(projdir):
    with pytest.raises(ValueError, match="必须是对象"):
        G.save_project("demo", [1, 2, 3])


def test_corrupt_file_is_reported_not_crashing(projdir):
    projdir.mkdir(parents=True, exist_ok=True)
    (projdir / "broken.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="损坏"):
        G.load_project("broken")


def test_bare_payload_is_tolerated(projdir):
    """A hand-written file that is just the project body still loads."""
    projdir.mkdir(parents=True, exist_ok=True)
    (projdir / "bare.json").write_text(json.dumps(SAMPLE), encoding="utf-8")
    assert G.load_project("bare")["project"] == SAMPLE


def test_unicode_name(projdir):
    G.save_project("腔体滤波器 v2", SAMPLE)
    assert G.load_project("腔体滤波器 v2")["project"] == SAMPLE
    assert any(p["name"] == "腔体滤波器 v2"
               for p in G.list_projects()["projects"])
