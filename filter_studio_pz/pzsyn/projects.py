"""项目存档：把「设置好的项目」存成 ``projects/*.json``。

一个项目 = 综合页的全部输入 + snp 调谐页配置 + Ansys 联动配置与变量绑定表。
存的是**输入**（阶数/频带/零点/指标/绑定），不是响应曲线 —— 载入后重新综合
一次即可，文件小、也不会因为算法升级而失效。

落盘约定
--------
* 目录 ``filter_studio_pz/projects/``，一个项目一个 ``<name>.json``。
* 名称不允许路径分隔符与 Windows 保留字符，杜绝目录穿越。
* 写入走 ``tmp + replace``，中途被 kill 也不会留下半个文件。
* 单文件上限 2 MB（正常项目只有几 KB）。
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

__all__ = [
    "PROJECT_DIR", "PROJECT_SUFFIX", "MAX_PROJECT_BYTES",
    "clean_name", "list_projects", "save_project", "load_project",
    "delete_project",
]

PROJECT_DIR = Path(__file__).resolve().parent.parent / "projects"
PROJECT_SUFFIX = ".json"
MAX_PROJECT_BYTES = 2 * 1024 * 1024

#: Windows 文件名非法字符 + 路径分隔符；控制字符也一并挡掉
_NAME_RE = re.compile(r'^[^/\\:*?"<>|\x00-\x1f]+$')


def clean_name(name) -> str:
    """校验项目名（不允许路径分隔符 / 穿越 / 保留字符）。"""
    if not isinstance(name, str):
        raise ValueError("项目名称必须是字符串")
    n = name.strip()
    if not n:
        raise ValueError("请填写项目名称")
    if len(n) > 80:
        raise ValueError("项目名称过长（最多 80 字符）")
    if n in (".", "..") or not _NAME_RE.match(n):
        raise ValueError(f"项目名称 {name!r} 含非法字符"
                         "（不能包含 / \\ : * ? \" < > |）")
    return n


def _path(name) -> Path:
    return PROJECT_DIR / (clean_name(name) + PROJECT_SUFFIX)


def list_projects() -> dict:
    PROJECT_DIR.mkdir(parents=True, exist_ok=True)
    out = []
    for fp in PROJECT_DIR.glob("*" + PROJECT_SUFFIX):
        try:
            st = fp.stat()
        except OSError:
            continue
        out.append({
            "name": fp.name[: -len(PROJECT_SUFFIX)],
            "mtime": time.strftime("%Y-%m-%d %H:%M",
                                   time.localtime(st.st_mtime)),
            "size": st.st_size,
        })
    out.sort(key=lambda d: d["mtime"], reverse=True)
    return {"ok": True, "projects": out}


def save_project(name, project) -> dict:
    if not isinstance(project, dict):
        raise ValueError("项目内容必须是对象")
    fp = _path(name)
    payload = {
        "version": 1,
        "saved": time.strftime("%Y-%m-%d %H:%M:%S"),
        "project": project,
    }
    blob = json.dumps(payload, ensure_ascii=False, indent=2)
    if len(blob.encode("utf-8")) > MAX_PROJECT_BYTES:
        raise ValueError("项目内容过大（超过 2 MB）")
    PROJECT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = fp.with_suffix(PROJECT_SUFFIX + ".tmp")
    tmp.write_text(blob, encoding="utf-8")        # 原子替换：不留半个文件
    tmp.replace(fp)
    return {"ok": True, "name": fp.name[: -len(PROJECT_SUFFIX)],
            "saved": payload["saved"]}


def load_project(name) -> dict:
    fp = _path(name)
    if not fp.exists():
        raise ValueError(f"项目不存在：{name}")
    try:
        data = json.loads(fp.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"项目文件已损坏：{exc}")
    project = data.get("project", data)            # 容忍裸 payload
    if not isinstance(project, dict):
        raise ValueError("项目文件内容格式错误")
    return {"ok": True, "name": fp.name[: -len(PROJECT_SUFFIX)],
            "saved": data.get("saved"), "project": project}


def delete_project(name) -> dict:
    fp = _path(name)
    if not fp.exists():
        raise ValueError(f"项目不存在：{name}")
    fp.unlink()
    return {"ok": True, "name": fp.name[: -len(PROJECT_SUFFIX)]}
