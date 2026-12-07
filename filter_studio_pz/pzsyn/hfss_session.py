"""PZ Studio ↔ AEDT 会话层：配置、子进程调度、变量↔矩阵条目绑定表。

设计原则（全部来自 v3 的实测教训）
----------------------------------
* **父进程不持有 AEDT grip**。所有 AEDT 交互都丢给 ``pzsyn.sim_worker``
  子进程：父进程的 COM grip 会变陈旧（``GetVariables`` 开始报 "AEDT API
  Error"、绑定表莫名清空，而新开的子进程连接仍然正常）。
* **连探测也放子进程**（``probe`` / ``projects`` 动作）：父进程不 import
  PyAEDT、不碰 AEDT，就不会出现「父进程持有半个会话」的状态。
* **超时必杀**。子进程挂住（模态错误框 / 求解器不返回）时从外面
  ``taskkill /F /T`` 掉，绝不让 Web 服务跟着冻住。
* **绝不替用户启动/关闭 AEDT**。这里只附加到已经在跑的会话；断开时只放下
  COM 引用（``close_desktop=False``）。
* 变量角色不靠猜：8 腔模型的「变量 ↔ 矩阵条目」写死在 ``pzsyn/hfss.py``。

关于「子进程没有返回 JSON（退出码 5）」
--------------------------------------
退出码 5 + 完全没有输出 = ``CreateProcess`` 被拒绝，进程根本没起来。
2026-12-06 实测：在**沙箱化的工具调用**里启动服务进程后，同一次调用内派生
子进程正常；**跨工具调用**再派生就全部失败（连 ``python -c`` 都一样）——
这是运行环境的进程创建限制，与本模块无关，**重启服务进程即可**。排查时
先看 ``spawn_check`` 动作（不碰 AEDT 的最小子进程）。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from typing import Callable, Optional

from .hfss import (CAVITY_ENTRY, DEFAULT_ENTRIES, FIXED_VARS, FROZEN_ENTRIES,
                   N_CAVITY, N2, ROLE_CN, VAR_TO_ENTRY, entry_to_var,
                   resolve_var_map, var_role)
from .hfss_driver import AEDT_VERSION, classify_variable, scan_aedt_files

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
#: 最近一次 ``read`` 拿到的设计变量表（``{name: {...}}``）。``roles`` 用它判断
#: 2-3 窗口到底由 ``r2r3h`` 还是 ``r2r3`` 驱动（见 ``hfss.resolve_var_map``）。
_LAST_VARS: dict = {}
OUT_DIR = os.path.join(PROJECT_ROOT, "out")

DEFAULT_PROJECT = "C:/Users/arisp/Downloads/Project1.aedt"
DEFAULT_DESIGN = "HFSSDesign1"

#: 会话配置（configure 动作改它；每次交互都传给子进程）
STATE: dict = {
    "project": DEFAULT_PROJECT,
    "design": DEFAULT_DESIGN,
    "setup": "Setup1",
    "sweep": "Sweep",
    "version": AEDT_VERSION,
    "out_dir": OUT_DIR,
    "n_ports": N2,
    "last_snp": None,
}

#: 绑定表的排序：腔频 → 主线耦合 → 抽头 → 交叉耦合 → 固定 → 未映射
_ROLE_ORDER = {"cavity": 0, "coupling": 1, "tap": 2, "cross": 3,
               "fixed": 4, "raw": 5}


def _worker_env() -> dict:
    env = dict(os.environ)
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env.setdefault(k, "1")
    # 父进程按 utf-8 读子进程 stdout；Windows 下 Python 默认走 cp936，
    # 不指定的话 worker 里的中文 message 会变成乱码（实测 "PyAEDT ����"）。
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def run_worker(cfg: dict, timeout: float = 1800.0,
               should_abort: Optional[Callable[[], bool]] = None,
               poll: float = 2.0) -> dict:
    """把一个 job 交给 ``pzsyn.sim_worker``，等它的 JSON 行。

    Returns
    -------
    dict：子进程打出的 JSON（``ok`` / ``message`` / ...）；超时或无法解析时
    ``ok=False`` 并带上 stderr 尾部，方便在界面上看到真实原因。

    ``should_abort`` 给定时每 ``poll`` 秒查一次：为真就 ``taskkill`` 掉子进程
    并返回 ``aborted=True``。ASM 闭环里一轮求解要几分钟，没有它「停止」按钮
    得等这轮跑完才生效。
    """
    os.makedirs(OUT_DIR, exist_ok=True)
    cfg_path = os.path.join(
        OUT_DIR, f"_worker_{os.getpid()}_{int(time.time() * 1000)}.json")
    with open(cfg_path, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, ensure_ascii=False)

    cmd = [sys.executable, "-X", "frozen_modules=off",
           "-m", "pzsyn.sim_worker", cfg_path]
    t0 = time.time()
    try:
        proc = subprocess.Popen(cmd, cwd=PROJECT_ROOT, env=_worker_env(),
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, encoding="utf-8", errors="replace")
    except Exception as exc:                                       # noqa: BLE001
        _rm(cfg_path)
        return {"ok": False, "message": f"无法启动仿真子进程：{exc}"}

    out = err = ""
    try:
        while True:
            try:
                out, err = proc.communicate(timeout=poll)
                break
            except subprocess.TimeoutExpired:
                if should_abort is not None and should_abort():
                    _kill_tree(proc.pid)
                    try:
                        out, err = proc.communicate(timeout=15)
                    except Exception:                              # noqa: BLE001
                        out, err = "", ""
                    return {"ok": False, "aborted": True,
                            "message": "已按请求强制结束仿真子进程",
                            "elapsed_s": round(time.time() - t0, 1)}
                if time.time() - t0 > timeout:
                    raise subprocess.TimeoutExpired(cmd, timeout)
    except subprocess.TimeoutExpired:
        _kill_tree(proc.pid)
        try:
            proc.communicate(timeout=10)
        except Exception:                                          # noqa: BLE001
            pass
        _rm(cfg_path)
        return {"ok": False,
                "message": f"子进程超时（{timeout:.0f}s）已强制结束。"
                           "HFSS 里可能有弹窗或求解未返回。",
                "elapsed_s": round(time.time() - t0, 1)}
    finally:
        _rm(cfg_path)

    payload = _last_json(out or "")
    if payload is None:
        tail = (err or "").strip().splitlines()[-6:]
        msg = ("子进程没有返回 JSON（退出码 %s）%s"
               % (proc.returncode, ("：" + " | ".join(tail)) if tail else ""))
        if proc.returncode == 5 and not (out or "").strip():
            # 退出码 5 = 拒绝访问，且完全没有输出 = 进程根本没起来。
            # 实测是运行环境（沙箱作业对象）跨调用限制进程创建，不是本模块
            # 的问题；重启服务进程即可。排查入口：spawn_check 动作。
            msg += ("。进程创建被拒绝（CreateProcess 失败）：常见于服务进程"
                    "被运行环境的作业对象限制，重启 PZ Studio 即可；"
                    "可用 spawn_check 动作确认。")
        return {"ok": False, "message": msg,
                "returncode": proc.returncode,
                "stdout_tail": (out or "")[-400:],
                "stderr_tail": (err or "")[-400:],
                "elapsed_s": round(time.time() - t0, 1)}
    payload.setdefault("elapsed_s", round(time.time() - t0, 1))
    if err and not payload.get("ok"):
        tail = err.strip().splitlines()[-4:]
        if tail:
            payload["stderr_tail"] = " | ".join(tail)
    return payload


def _last_json(text: str):
    for line in reversed((text or "").strip().splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            return json.loads(line)
        except ValueError:
            continue
    return None


def _kill_tree(pid: int) -> None:
    for cmd in (["taskkill", "/F", "/T", "/PID", str(pid)],
                ["taskkill", "/F", "/PID", str(pid)]):
        try:
            subprocess.run(cmd, capture_output=True, timeout=20)
            return
        except Exception:                                          # noqa: BLE001
            continue


def _rm(path: str) -> None:
    """删临时文件，**绝不许把异常抛出去**。

    实测 2026-12-06：一轮闭环要删 40+ 个 worker 请求文件，沙箱的批量删除守卫
    在第 50 次时拦下并抛了个 ``except OSError`` 接不住的异常，直接把 ASM 线程
    打死（``status`` 永远停在 ``running``，HFSS 被独占锁死）。清理失败只是留个
    几百字节的文件，绝不能影响闭环本身。
    """
    try:
        os.remove(path)
    except BaseException:                                           # noqa: BLE001
        pass


# --------------------------------------------------------------------------
# 变量 ↔ 矩阵条目绑定表
# --------------------------------------------------------------------------
def entry_label(i, k) -> str:
    """矩阵条目 -> 可读标签（节点序 S, 1..N, L）。"""
    n2 = N2
    def node(x):
        if x == 0:
            return "S"
        if x == n2 - 1:
            return "L"
        return str(x)
    if i == k:
        return f"M[{node(i)},{node(k)}] 腔频"
    return f"M[{node(i)},{node(k)}]"


def binding_table(variables: dict) -> list:
    """HFSS 设计变量表 -> GUI 绑定表（每行一个变量）。

    ``optimize`` = 是否参与优化：``FIXED_VARS``（r2r3 / probe_z）与未映射
    的变量为 False。1-3 窗口自 2026-12-06 起已参数化成 ``r1r3``，不再是
    写死条目（``mapping()`` 的 ``frozen`` 现在为空）。2-3 窗口自 2026-12-06 起
    由 ``r2r3h`` 驱动，旧的 ``r2r3`` 弃用 —— **但只在设计里真有 ``r2r3h``
    时**；老工程（如 ``Project1_probe``）只有 ``r2r3`` 且它确实驱动窗口，
    这时按 :func:`resolve_var_map` 把 ``r2r3`` 当回 m23 的驱动量。
    """
    v2e, fixed = resolve_var_map(variables)
    legacy_23 = "r2r3" in v2e          # 本设计用 r2r3 驱动 2-3 窗口
    rows = []
    for name, v in (variables or {}).items():
        value = v.get("value") if isinstance(v, dict) else v
        unit = v.get("unit", "mm") if isinstance(v, dict) else "mm"
        expr = v.get("expr", "") if isinstance(v, dict) else ""
        role, entry = var_role(name, v2e, fixed)
        note = ""
        if name == "r2r3" and not legacy_23:
            note = "已弃用：2-3 窗口现由 r2r3h 驱动，别绑这个"
        elif name == "r2r3" and legacy_23:
            note = "本设计没有 r2r3h —— 2-3 窗口由 r2r3 驱动（可调）"
        elif name == "probe_z":
            note = "探针阻抗，未在任何几何操作里引用"
        elif role == "cross":
            note = "交叉耦合：1-3 与 1-4 共享节点 1 ⟹ CQ，出一高一低两个零点"
        elif role == "tap":
            note = "端口抽头，决定外部 Q"
        elif role == "raw":
            g_role, _ = classify_variable(name)
            note = f"未映射（名字推断角色：{g_role}）"
        rows.append({
            "name": name,
            "value": float(value) if value is not None else None,
            "unit": str(unit),
            "expr": str(expr),
            "role": role,
            "role_cn": ROLE_CN.get(role, role),
            "entry": list(entry) if entry else None,
            "entry_label": entry_label(*entry) if entry else "",
            "optimize": bool(entry is not None and name not in fixed),
            "note": note,
        })
    rows.sort(key=lambda r: (_ROLE_ORDER.get(r["role"], 9),
                             r["entry"][0] if r["entry"] else 99,
                             r["entry"][1] if r["entry"] else 99,
                             r["name"]))
    return rows


def mapping() -> dict:
    """静态映射说明（不连 AEDT 也能看）。"""
    rows = []
    for name, (i, k) in CAVITY_ENTRY.items():
        rows.append({"var": name, "entry": [i, k], "role": "cavity",
                     "role_cn": ROLE_CN["cavity"], "optimize": True,
                     "meaning": f"腔 {i} 的调谐量（矩阵对角 M[{i},{i}]）"})
    for name, (i, k) in VAR_TO_ENTRY.items():
        role = var_role(name)[0]
        rows.append({"var": name, "entry": [i, k], "role": role,
                     "role_cn": ROLE_CN[role], "optimize": True,
                     "meaning": "外部 Q" if role == "tap" else
                                ("交叉耦合" if role == "cross" else "主线耦合")})
    for name in FIXED_VARS:
        rows.append({"var": name, "entry": None, "role": "fixed",
                     "role_cn": ROLE_CN["fixed"], "optimize": False,
                     "meaning": "固定，不参与优化"})
    return {
        "ok": True,
        "n_cavity": N_CAVITY,
        "n2": N2,
        "rows": rows,
        "frozen": [{"entry": [i, k], "label": entry_label(i, k),
                    "note": "几何写死 0.8 mm，不优化（1-3 窗口）"}
                   for (i, k) in FROZEN_ENTRIES],
        "default_entries": [list(e) for e in DEFAULT_ENTRIES],
        "default_vars": [entry_to_var(*e) for e in DEFAULT_ENTRIES],
        "notes": [
            "节点序：S=0, 腔 1..8, L=9",
            "HFSS 端口 1/2 = 外部 Wave Port（in1/in2），端口 3..10 = 腔 Lumped Port",
            "端口重排：snp 的 1,2,3..10 → 矩阵的 S,1..8,L",
        ],
    }


def parse_topology(topo, n_default: int = N_CAVITY) -> dict:
    """前端拓扑定义 -> ``{"n": 腔数, "bypass": [{"i","j","frozen"}]}``。

    ``topo`` 可以是
      * ``{"n": 8, "bypass": [{"i": 1, "j": 3, "frozen": true}, ...]}``，或
      * 直接是条目列表（``n`` 取 ``n_default``）。

    只收**交叉耦合**（``|i-j| >= 2``）；主线与对角由腔数自动补全。
    非法条目（越界 / 对角 / 主线 / 重复 / 自环）会被丢掉并记在 ``dropped`` 里，
    前端据此提示 —— 静默丢弃会让人以为拓扑生效了。
    """
    n = int(n_default)
    bypass_in = []
    if isinstance(topo, dict):
        try:
            n = int(topo.get("n") or n_default)
        except (TypeError, ValueError):
            n = int(n_default)
        bypass_in = topo.get("bypass") or topo.get("edges") or []
    elif isinstance(topo, (list, tuple)):
        bypass_in = list(topo)
    n = max(2, min(int(n), 24))
    n2 = n + 2
    out: list[dict] = []
    dropped: list[dict] = []
    seen: set = set()
    for e in bypass_in:
        try:
            i, k = int(e["i"]), int(e["j"])
        except (KeyError, TypeError, ValueError):
            dropped.append({"entry": e, "why": "缺 i/j"})
            continue
        if i > k:
            i, k = k, i
        if not (0 <= i < n2 and 0 <= k < n2):
            dropped.append({"entry": [i, k], "why": f"超出 0..{n2 - 1}"})
            continue
        if i == k:
            dropped.append({"entry": [i, k], "why": "对角（腔频）不用手写"})
            continue
        if k - i == 1:
            dropped.append({"entry": [i, k], "why": "主线耦合不用手写"})
            continue
        if (i, k) in seen:
            dropped.append({"entry": [i, k], "why": "重复"})
            continue
        seen.add((i, k))
        out.append({"i": i, "j": k, "frozen": bool(e.get("frozen"))})
    out.sort(key=lambda d: (d["i"], d["j"]))
    return {"n": n, "n2": n2, "bypass": out, "dropped": dropped}


def roles_from_matrix(target_matrix=None, fbw=None, topo=None,
                      n=None, variables=None) -> dict:
    """从**目标耦合矩阵 / 用户拓扑**推导「自由度 → 该绑定哪个 HFSS 变量」的角色表。

    一行一个物理自由度（照 v3 ``_hfss_roles`` 的做法）：
      * 谐振器 i      → 矩阵对角 M[i,i]（自耦合/失谐）
      * 耦合 M(i,j)   → 腔 i ↔ 腔 j 的耦合窗（含交叉耦合）
      * 抽头 in1/in2  → 源/负载外部 Q

    变量名只是**建议**（``expect``），前端下拉框里由用户自己选；所以这里
    不写死任何映射，只给出「这个自由度物理上是什么、目标值多少」。

    **给了 ``topo`` 就以拓扑为准**（这是 HFSS 模型的真实耦合结构）：自由度 =
    对角 + 主线（含两端抽头）+ 拓扑里的交叉耦合；``target_matrix`` 只用来
    填「目标值」参考列，维度对不上就不填。不给 ``topo`` 时沿用旧行为
    （按目标矩阵的非零条目，或 8 腔默认条目）。

    Parameters
    ----------
    target_matrix : (n2, n2) 实矩阵 / ``/api/matrix`` 的 ``matrix`` 字段
        （元素可能是 ``[re, im]``）；None = 不填目标值。
    fbw : 相对带宽（只用于给抽头算 Qe 目标，可为 None）。
    topo : 见 ``parse_topology``；None = 按矩阵 / 默认条目。
    n : 腔数（只在没有 ``topo`` 且没有 ``target_matrix`` 时用）。
    variables : 设计变量表（``{name: {...}}``）。给了就按
        :func:`resolve_var_map` 解析 2-3 窗口的真实驱动量（``r2r3h`` 还是
        ``r2r3``），否则 ``expect`` 一律按静态表给 ``r2r3h``。
    """
    v2e, _fixed = resolve_var_map(variables)
    rows: list[dict] = []

    def _real(v):
        if isinstance(v, (list, tuple)):
            return float(v[0]) if v else 0.0
        try:
            return float(v)
        except (TypeError, ValueError):
            return 0.0

    m = None
    if target_matrix is not None:
        import numpy as np
        m = np.asarray([[_real(v) for v in row] for row in target_matrix],
                       float)

    topo_info = parse_topology(topo, n if n else N_CAVITY) if topo else None

    if topo_info is not None:
        # ---- 用户拓扑：自由度完全由结构决定 ----
        n = topo_info["n"]
        n2 = topo_info["n2"]
        src = "topology"
        frozen = {(d["i"], d["j"]) for d in topo_info["bypass"] if d["frozen"]}
        entries: list[tuple[int, int]] = []
        entries += [(k, k) for k in range(1, n + 1)]          # 腔频
        entries += [(k, k + 1) for k in range(0, n + 1)]      # 主线 + 两端抽头
        entries += [(d["i"], d["j"]) for d in topo_info["bypass"]]
        if m is not None and m.shape[0] != n2:
            m = None                                          # 维度对不上，别硬填
    elif m is not None:
        n2 = int(m.shape[0])
        n = n2 - 2
        src = "target"
        frozen = {(int(i), int(k)) for (i, k) in FROZEN_ENTRIES}
        entries = None
    else:
        import numpy as np
        n = int(n) if n else N_CAVITY
        n2 = n + 2
        m = np.zeros((n2, n2))
        for name, (i, k) in CAVITY_ENTRY.items():
            m[i, k] = 0.0
        for name, (i, k) in VAR_TO_ENTRY.items():
            if i < n2 and k < n2:
                m[i, k] = m[k, i] = 1.0        # 占位：默认表只需要「有条目」
        for (i, k) in FROZEN_ENTRIES:
            if i < n2 and k < n2:
                m[i, k] = m[k, i] = 1.0
        src = "default"
        entries = None

    frozen = ({(d["i"], d["j"]) for d in topo_info["bypass"] if d["frozen"]}
              if topo_info is not None
              else {(int(i), int(k)) for (i, k) in FROZEN_ENTRIES})

    def _tgt(i: int, k: int):
        """目标值：没有目标矩阵（拓扑模式）就留空，别编一个数出来。"""
        if m is None or i >= m.shape[0] or k >= m.shape[1]:
            return None
        return float(m[i, k])

    for i in range(1, n + 1):
        rows.append({
            "key": f"f{i}", "kind": "res", "index": i, "i": i, "j": i,
            "label": f"谐振器 {i}",
            "expect": entry_to_var(i, i, v2e) or f"r{i}",
            "target": _tgt(i, i),
            "unit": "M_ii",
            "hint": "自耦合（异步调谐量），同步调谐时为 0",
            "frozen": False,
        })

    if entries is not None:
        pairs = [(i, k) for (i, k) in entries if i != k]
    else:
        pairs = [(i, j) for i in range(n2) for j in range(i + 1, n2)
                 if abs(float(m[i, j])) > 1e-9]

    for (i, j) in pairs:
        v = _tgt(i, j)
        is_frozen = (i, j) in frozen
        if i == 0 and j == 1:
            rows.append({
                "key": "in1", "kind": "tap", "index": 1, "i": i, "j": j,
                "label": "抽头 in1（输入）",
                "expect": entry_to_var(i, j, v2e) or "in1",
                "target": (1.0 / (fbw * v * v)
                           if (v is not None and fbw and abs(v) > 1e-12)
                           else None),
                "target_m": v,
                "unit": "Qe",
                "hint": "外部 Q（源端）",
                "frozen": False,
            })
        elif j == n2 - 1 and i == n:
            rows.append({
                "key": "in2", "kind": "tap", "index": 2, "i": i, "j": j,
                "label": "抽头 in2（输出）",
                "expect": entry_to_var(i, j, v2e) or "in2",
                "target": (1.0 / (fbw * v * v)
                           if (v is not None and fbw and abs(v) > 1e-12)
                           else None),
                "target_m": v,
                "unit": "Qe",
                "hint": "外部 Q（负载端）",
                "frozen": False,
            })
        else:
            if i == 0:
                label = f"源端 CT M(0,{j})"
                hint = f"源 ↔ 腔 {j} 的交叉耦合（单旁路 = CT）"
            elif j == n2 - 1:
                label = f"负载端 CT M({i},L)"
                hint = f"腔 {i} ↔ 负载的交叉耦合（单旁路 = CT）"
            else:
                label = f"耦合 M({i},{j})"
                hint = f"腔 {i} ↔ 腔 {j} 的耦合窗"
            rows.append({
                "key": f"m{i}{j}", "kind": "coup",
                "index": int(f"{i}{j}"), "i": i, "j": j,
                "label": label,
                "expect": entry_to_var(i, j, v2e) or f"r{i}r{j}",
                "target": v,
                "unit": "M_ij",
                "hint": hint + ("（几何写死，不优化）" if is_frozen else ""),
                "frozen": is_frozen,
            })

    out = {"ok": True, "source": src, "order": int(n), "n2": int(n2),
           "roles": rows, "fbw": fbw}
    if topo_info is not None:
        out["topology"] = {"n": topo_info["n"],
                           "bypass": topo_info["bypass"],
                           "dropped": topo_info["dropped"]}
    return out


def recommend_step(value, lo=None, hi=None, default: float = 0.5) -> float:
    """给一个变量推荐**探测步长**（mm）——v3 ``recommend_step`` 的同款规则。

    有限差分只有在响应仍局部线性时才有意义，所以步长要相对几何足够小；
    同时又必须远大于 HFSS 能分辨的量（变量按 4 位小数写入，0.002 mm 是
    HFSS 仍能精确保持的最小步长）。

    有范围时取「可用余量」的 1/4；没有范围时取值的 5%，兜底 ``default``。
    ⚠️ 上下限**不能取绝对值**：耦合缝可以合法地从 −0.4 到 0.6，取绝对值会
    把范围看成 0.4..0.6，测到的余量就错了。
    """
    v = float(value)
    lo_f = None if lo is None else float(lo)
    hi_f = None if hi is None else float(hi)
    if lo_f is not None and hi_f is not None and lo_f > hi_f:
        lo_f, hi_f = hi_f, lo_f
    room = None
    if lo_f is not None and hi_f is not None:
        room = min(v - lo_f, hi_f - v)
        if not room > 0:
            room = (hi_f - lo_f) / 2.0
    elif lo_f is not None:
        room = abs(v - lo_f)
    elif hi_f is not None:
        room = abs(hi_f - v)
    if room is not None and room > 0:
        step = 0.25 * room
    elif abs(v) > 1e-9:
        step = 0.05 * abs(v)
    else:
        step = float(default)
    return round(max(step, 0.002), 4)


# --------------------------------------------------------------------------
# 绑定持久化（按 project|design 存 out/hfss_bindings.json）
# --------------------------------------------------------------------------
BIND_FILE = os.path.join(OUT_DIR, "hfss_bindings.json")


def _bind_key(project=None, design=None) -> str:
    return "|".join([str(project if project is not None
                         else STATE.get("project") or "").strip(),
                     str(design if design is not None
                         else STATE.get("design") or "").strip()])


def load_bindings() -> dict:
    try:
        if os.path.isfile(BIND_FILE):
            with open(BIND_FILE, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            return data if isinstance(data, dict) else {}
    except Exception:                                              # noqa: BLE001
        pass
    return {}


def save_bindings(body: dict) -> dict:
    """把「角色 → HFSS 变量」映射连同上下限/步长/启用状态存下来。

    这些旋钮属于**模型**而不属于某次会话：重新打开工程不该把每个绑定
    重敲一遍，所以和映射存在一起。
    """
    key = _bind_key(body.get("project"), body.get("design"))
    data = load_bindings()
    data[key] = {
        "project": body.get("project") or STATE.get("project"),
        "design": body.get("design") or STATE.get("design"),
        "binding": body.get("binding") or {},
        "limits": body.get("limits") or {},
        "steps": body.get("steps") or {},
        "step_caps": body.get("step_caps") or {},
        "enabled": body.get("enabled") or {},
        "first_step": body.get("first_step") or {},
        "topo": body.get("topo") or None,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    try:
        os.makedirs(os.path.dirname(BIND_FILE), exist_ok=True)
        tmp = BIND_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=1)
        os.replace(tmp, BIND_FILE)
    except Exception as exc:                                       # noqa: BLE001
        return {"ok": False, "message": f"保存绑定失败：{exc}"}
    n = sum(1 for v in (data[key]["binding"] or {}).values() if v)
    return {"ok": True, "key": key, "n_bound": n,
            "saved_at": data[key]["saved_at"]}


def get_bindings(body: dict) -> dict:
    key = _bind_key(body.get("project"), body.get("design"))
    data = load_bindings().get(key) or {}
    return {"ok": True, "key": key, "found": bool(data),
            "binding": data.get("binding") or {},
            "limits": data.get("limits") or {},
            "steps": data.get("steps") or {},
            "step_caps": data.get("step_caps") or {},
            "enabled": data.get("enabled") or {},
            "first_step": data.get("first_step") or {},
            "topo": data.get("topo") or None,
            "saved_at": data.get("saved_at")}


# --------------------------------------------------------------------------
# 动作分发（/api/hfss）
# --------------------------------------------------------------------------
def _float(body, key, default=None):
    v = body.get(key)
    if v in (None, ""):
        return default
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _snp_path(body) -> str:
    p = str(body.get("path") or STATE.get("last_snp") or "").strip().strip('"')
    return p


def payload(body: dict) -> dict:
    """``/api/hfss`` 的入口。``body["action"]`` 决定做什么。"""
    action = str(body.get("action") or "status").strip().lower()

    if action == "status":
        # 探测也走子进程：父进程不 import PyAEDT、不碰 AEDT，
        # 也就不会出现「父进程持有半个会话」的状态。
        probe = run_worker({"action": "probe",
                            "version": STATE["version"]}, timeout=120)
        return {
            "ok": True,
            "pyaedt": probe.get("pyaedt"),
            "aedt_running": probe.get("aedt_running"),
            "probe_message": probe.get("message"),
            "state": dict(STATE),
            "mapping": mapping(),
        }

    if action == "spawn_check":
        """诊断：服务进程能不能派生子进程（不碰 AEDT）。

        ``body["mode"]``：plain（默认）/ frozen_off / module（跑 sim_worker 的
        导入但不连 AEDT）。
        """
        mode = str(body.get("mode") or "plain")
        code = ("import json,sys; "
                "sys.stdout.write(json.dumps({'ok':True,'py':sys.version.split()[0]}))")
        if mode == "module":
            code = ("import json,sys; import pzsyn.sim_worker as w; "
                    "sys.stdout.write(json.dumps({'ok':True,'mod':w.__name__}))")
        cmd = [sys.executable]
        if mode in ("frozen_off", "module"):
            cmd += ["-X", "frozen_modules=off"]
        cmd += ["-c", code]
        try:
            proc = subprocess.run(cmd, cwd=PROJECT_ROOT, env=_worker_env(),
                                  capture_output=True, text=True, timeout=60)
            return {"ok": proc.returncode == 0, "mode": mode,
                    "returncode": proc.returncode,
                    "stdout": (proc.stdout or "")[-300:],
                    "stderr": (proc.stderr or "")[-300:],
                    "executable": sys.executable}
        except Exception as exc:                                   # noqa: BLE001
            return {"ok": False, "mode": mode,
                    "message": f"{type(exc).__name__}: {exc}",
                    "executable": sys.executable}

    if action == "mapping":
        return mapping()

    if action == "roles":
        return roles_from_matrix(body.get("target_matrix"),
                                 _float(body, "fbw"),
                                 topo=body.get("topo"),
                                 n=_int(body, "n"),
                                 variables=body.get("variables") or dict(_LAST_VARS))

    if action == "bind":
        return save_bindings(body)

    if action == "binding_get":
        return get_bindings(body)

    if action == "recommend_step":
        return {"ok": True,
                "step": recommend_step(_float(body, "value", 0.0) or 0.0,
                                       _float(body, "lo"),
                                       _float(body, "hi"),
                                       _float(body, "default", 0.5) or 0.5)}

    if action == "projects":
        # 同样必须在子进程里做（list_open_projects 会导入 PyAEDT）
        res = run_worker({"action": "projects",
                          "version": STATE["version"]}, timeout=300)
        res.setdefault("ok", False)
        return res

    if action == "scan":
        roots = body.get("roots")
        return {"ok": True, "files": scan_aedt_files(roots)}

    if action == "configure":
        for key in ("project", "design", "setup", "sweep", "version"):
            v = body.get(key)
            if v not in (None, ""):
                STATE[key] = str(v).strip()
        od = body.get("out_dir")
        if od:
            STATE["out_dir"] = str(od)
        return {"ok": True, "state": dict(STATE)}

    if action == "read":
        res = run_worker({**{k: STATE[k] for k in
                             ("project", "design", "setup", "sweep", "version")},
                          "action": "read"}, timeout=300)
        if res.get("ok"):
            _LAST_VARS.clear()
            _LAST_VARS.update(res.get("values") or {})
            res["bindings"] = binding_table(res.get("values") or {})
            res["state"] = dict(STATE)
        return res

    if action == "write":
        values = body.get("values") or {}
        if not values:
            return {"ok": False, "message": "没有要写入的变量"}
        return run_worker({**{k: STATE[k] for k in
                              ("project", "design", "setup", "sweep", "version")},
                           "action": "write",
                           "values": {str(k): float(v)
                                      for k, v in values.items()}},
                          timeout=300)

    if action in ("solve", "export"):
        out = str(body.get("out") or "").strip()
        if not out:
            tag = time.strftime("%H%M%S")
            ext = f".s{STATE['n_ports']}p"
            out = os.path.join(STATE["out_dir"], f"pz_{tag}{ext}")
        cfg = {**{k: STATE[k] for k in
                  ("project", "design", "setup", "sweep", "version")},
               "action": action, "out": out, "n_ports": STATE["n_ports"]}
        if action == "solve":
            cfg["values"] = {str(k): float(v)
                             for k, v in (body.get("values") or {}).items()}
        res = run_worker(cfg, timeout=float(_float(body, "timeout", 3600)))
        if res.get("ok") and res.get("path"):
            STATE["last_snp"] = res["path"]
            res["state"] = dict(STATE)
            if body.get("analyze"):
                res.update(_analyze(res["path"], body))
        return res

    if action == "matrix":
        path = _snp_path(body)
        if not path:
            return {"ok": False, "message": "没有 snp 路径（先导出或填路径）"}
        from .hfss import compare_with_target, matrix_from_snp
        meas = matrix_from_snp(
            path,
            f0_hz=(_float(body, "f0_ghz") or 2.684) * 1e9,
            bw_hz=(_float(body, "bw_mhz") or 190.0) * 1e6,
            span=_float(body, "span", 1.2) or 1.2,
            mode=str(body.get("mode") or "term"),
        )
        out = {"ok": True, "meas": meas}
        tm = body.get("target_matrix")
        if tm:
            out["compare"] = compare_with_target(meas, tm)
        return out

    if action.startswith("asm_") or action == "topo_suggest":
        # ASM 自动闭环：预览 / 启动 / 轮询 / 停止 / 写回几何；
        # topo_suggest = 按综合零点实测候选拓扑（不碰 HFSS）
        from .asm_hfss import payload as asm_payload
        return asm_payload(body)

    return {"ok": False, "message": f"未知动作：{action}"}


def _analyze(path: str, body: dict) -> dict:
    """导出后顺手做电路调谐分析 + 矩阵提取（失败不影响导出结果）。"""
    out = {}
    try:
        from .circuit import analyze_snp
        out["circuit"] = analyze_snp(
            path,
            n=_int(body, "order", N_CAVITY),
            fc_hz=(_float(body, "f0_ghz") or 2.684) * 1e9,
            bw_hz=(_float(body, "bw_mhz") or 190.0) * 1e6,
        )
    except Exception as exc:                                       # noqa: BLE001
        out["circuit_error"] = f"{type(exc).__name__}: {exc}"
    try:
        from .hfss import matrix_from_snp
        out["meas"] = matrix_from_snp(
            path,
            f0_hz=(_float(body, "f0_ghz") or 2.684) * 1e9,
            bw_hz=(_float(body, "bw_mhz") or 190.0) * 1e6,
            span=_float(body, "span", 1.2) or 1.2,
        )
    except Exception as exc:                                       # noqa: BLE001
        out["meas_error"] = f"{type(exc).__name__}: {exc}"
    return out


def _int(body, key, default=None):
    v = body.get(key)
    if v in (None, ""):
        return default
    try:
        return int(v)
    except (TypeError, ValueError):
        return default
