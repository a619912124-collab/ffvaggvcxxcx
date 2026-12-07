"""PyAEDT 驱动：附加 AEDT → 读写设计变量 → 求解 → 导出多端口 Touchstone。

来源
----
本模块是 ``filter_studio_v3/filtersyn/hfss/automation.py`` 的移植版 —— 那条
链路已经在本机跑通（v3 的 s2p 闭环）。这里只做两处改动：

1. **导出从 .s2p 变成 .sNp**（8 腔模型是 .s10p，10×10 全矩阵）。
   PyAEDT 的 ``export_touchstone`` 在给了 ``output_file`` 时会**原样**把路径
   交给 AEDT（``analysis.py``: ``filename = file_name.replace(...)``），
   AEDT 自己决定最终后缀。所以导出后必须**按前缀回扫目录**确认真实落盘
   文件，不能只看返回值（返回值只是「我们请求的路径」）。
2. 去掉 v3 里与 s2p 闭环绑定的部分（理想 s2p 写出、target 导出等）。

实测（2026-12-06，本机 Project1.aedt / HFSSDesign1）
    附加 3.0 s；读 20 个设计变量；导出 .s10p 0.5 s；801 频点 × 10 端口，
    2.3–3.1 GHz，选项行 ``# GHz S MA R 49.974260``，注释 ``Data is not
    renormalized``。

会话所有权（v3 踩过的坑，这里照抄）
------------------------------------
* **绝不为「回答一个问题」而启动 AEDT**：后台起的会话会占住工程，用户
  随后在 UI 里手动打开同一个文件就会卡住。``list_open_projects`` 在没有
  运行中的 AEDT 时直接返回说明，不启动。
* **绝不用无参 ``release_desktop()``**：两个参数默认都是 True，会关掉
  用户自己的 HFSS。``_release_session`` 逐个尝试带参签名，都不行就什么都不做
  —— 留着 COM 引用被回收，远比关掉别人的桌面安全。
* 父进程的 COM grip 会变陈旧（v3 实测：``GetVariables`` 开始报
  "AEDT API Error" 而新开的子进程连接仍然正常）。所以 PZ Studio **所有**
  AEDT 交互都走 ``pzsyn/sim_worker.py`` 子进程，父进程不持有 grip。
"""
from __future__ import annotations

import glob
import inspect
import os
import re
import subprocess
from dataclasses import dataclass, field

AEDT_VERSION = "2024.2"
VAR_DECIMALS = 4          # 变量写入 4 位小数（0.1 µm，远低于关心量级）


# --------------------------------------------------------------------------
# 变量名 → 角色（v3 的命名约定）
# --------------------------------------------------------------------------
def classify_variable(name: str):
    """变量名 -> ('f'|'c'|'in'|'raw', index)。

    识别形状（用户的命名）::

        r1..r8        谐振器频率旋钮            -> ('f', 1..8)
        r1r2,r2r3,..  两腔之间的耦合窗口        -> ('c', 12..78)
        f23/k45/c12   耦合窗口（另一种命名）    -> ('c', 23..78)
        in1/in2/qe..  输入/输出端口抽头         -> ('in', 1/2)

    ⚠️ PZ Studio 不靠这个猜角色 —— 8 腔模型的变量↔矩阵条目映射是写死在
    ``pzsyn/hfss.py`` 里的（``VAR_TO_ENTRY`` / ``CAVITY_ENTRY``）。这里保留
    只是给「未映射变量」一个兜底标签。
    """
    low = str(name).lower()
    if low.startswith("in"):
        return "in", _trailing_int(name)
    if low.startswith("qe"):
        return "in", _trailing_int(name)
    groups = re.findall(r"\d+", name)
    if len(groups) >= 2 and low and low[0] in "rfkcg":
        return "c", int(groups[0] + groups[1])
    if low and low[0] in "fkcg":
        return "c", int(groups[0]) if groups else 0
    if low and low[0] in "rk":
        return "f", _trailing_int(name)
    return "raw", 0


def _trailing_int(name: str) -> int:
    digits = ""
    for ch in reversed(str(name)):
        if ch.isdigit():
            digits = ch + digits
        else:
            break
    return int(digits) if digits else 0


def round4(val) -> float:
    """HFSS 实际会持有的值（写入时保留 4 位小数）。"""
    try:
        return float(f"{float(val):.{VAR_DECIMALS}f}")
    except (TypeError, ValueError):
        return 0.0


def _to_mm(text) -> float:
    """HFSS 长度表达式（"4.6mm" / "-3mm" / "1"）-> mm 浮点。"""
    s = str(text).strip().replace(" ", "")
    for unit, f in (("mm", 1.0), ("cm", 10.0), ("mil", 0.0254),
                    ("in", 25.4), ("um", 1e-3), ("meter", 1000.0),
                    ("m", 1000.0)):
        if s.lower().endswith(unit):
            s = s[: -len(unit)]
            try:
                return float(s) * f
            except ValueError:
                break
    try:
        return float(s)
    except (TypeError, ValueError):
        return 0.0


def _parse_expr(text) -> tuple:
    """HFSS 变量表达式 -> (数值, 单位)。

    长度按 mm 返回；阻抗（``1000000ohm`` / ``1.2kohm``）按 Ω 返回并标
    ``"ohm"`` —— 否则 ``probe_z`` 这类变量会被当成 0 mm。
    """
    s = str(text).strip().replace(" ", "")
    low = s.lower()
    for unit, k in (("kohm", 1.0e3), ("mohm", 1.0e-3), ("ohm", 1.0)):
        if low.endswith(unit):
            try:
                return float(low[: -len(unit)]) * k, "ohm"
            except ValueError:
                break
    return _to_mm(text), "mm"


def parse_variable_list(text: str) -> dict:
    """粘贴的变量表（每行 "name = value"）-> {name: float}。

    HFSS 没在跑时的兜底：用户从 AEDT 里把变量表复制出来贴进来。容忍真实
    复制出来的各种形状（制表符、单位后缀），非数字行直接丢掉。``$`` 开头
    的是 HFSS 全局变量，不属于设计变量表。
    """
    out = {}
    for raw in str(text or "").splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", "!", "%")):
            continue
        if "=" in line:
            name, val = line.split("=", 1)
        elif ":" in line:
            name, val = line.split(":", 1)
        else:
            parts = line.split()
            if len(parts) < 2:
                continue
            name, val = parts[0], parts[-1]
        name = name.strip().strip('"').strip("'")
        if not name or name.startswith("$"):
            continue
        m = re.match(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", val.strip())
        if not m:
            continue
        out[name] = float(m.group(0))
    return out


# --------------------------------------------------------------------------
# PyAEDT 导入 / 会话释放
# --------------------------------------------------------------------------
def _import_hfss():
    """跨 PyAEDT 版本导入 Hfss（<=0.9 是 pyaedt，>=1.0 是 ansys.aedt.core）。"""
    try:
        from pyaedt import Hfss                                    # noqa: PLC0415
        return Hfss, "pyaedt"
    except Exception:                                              # noqa: BLE001
        pass
    try:
        from ansys.aedt.core import Hfss                           # noqa: PLC0415
        return Hfss, "ansys.aedt.core"
    except Exception as exc:                                       # noqa: BLE001
        raise ImportError("未安装 PyAEDT。请运行：pip install pyaedt") from exc


def _import_desktop():
    try:
        from pyaedt import Desktop                                # noqa: PLC0415
        return Desktop
    except Exception:                                              # noqa: BLE001
        pass
    from ansys.aedt.core import Desktop                           # noqa: PLC0415
    return Desktop


def pyaedt_available() -> bool:
    try:
        _import_hfss()
        return True
    except Exception:                                              # noqa: BLE001
        return False


def _aedt_running() -> bool:
    """本机是否已有 AEDT 进程（Windows tasklist，尽力而为）。"""
    for img in ("ansysedt.exe", "HFSS.exe"):
        try:
            out = subprocess.run(
                ["tasklist", "/FI", f"IMAGENAME eq {img}", "/NH", "/FO", "CSV"],
                capture_output=True, text=True, timeout=8).stdout or ""
            if img.lower() in out.lower():
                return True
        except Exception:                                          # noqa: BLE001
            continue
    return False


def _release_session(obj, close: bool = False) -> bool:
    """放开 AEDT 连接，**不碰**它附着的会话（除非 ``close``）。

    绝不能退化成无参 ``release_desktop()``：两个参数默认 True，会关掉用户
    自己的 HFSS。

    两个类的签名不一样，实测（PyAEDT 1.x）：
    * ``Desktop.release_desktop(close_projects, close_on_exit)``
    * ``Hfss.release_desktop(close_projects, close_desktop)``
    所以按签名挑参数名，而不是逐个试 —— 试错会让 PyAEDT 往 stderr 打一堆
    "unexpected keyword argument" 的 ERROR 日志（实测很吵）。
    """
    rel = getattr(obj, "release_desktop", None)
    if callable(rel):
        try:
            params = set(inspect.signature(rel).parameters)
        except (TypeError, ValueError):
            params = set()
        kw = {}
        for name in ("close_projects", "close_on_exit", "close_desktop"):
            if not params or name in params:
                kw[name] = bool(close)
        try:
            rel(**kw)
            return True
        except TypeError:
            pass
        for args, kw2 in (((), {"close_projects": bool(close),
                                "close_on_exit": bool(close)}),
                          ((bool(close), bool(close)), {})):
            try:
                rel(*args, **kw2)
                return True
            except TypeError:
                continue
    if close:
        alt = getattr(obj, "aedt_close_desktop", None)
        if callable(alt):
            try:
                alt()
                return True
            except TypeError:
                pass
        od = getattr(obj, "odesktop", None)
        if od is not None:
            try:
                od.QuitApplication()
                return True
            except Exception:                                      # noqa: BLE001
                pass
    return False


# --------------------------------------------------------------------------
# 工程发现
# --------------------------------------------------------------------------
def list_open_projects(version: str = AEDT_VERSION,
                       allow_launch: bool = False) -> dict:
    """附加到**已经在跑**的 AEDT，列出工程/设计。不会启动 AEDT。"""
    out = {"ok": False, "message": "", "projects": [],
           "active_project": None, "active_design": None}
    try:
        Desktop = _import_desktop()
    except Exception as exc:                                       # noqa: BLE001
        out["message"] = f"未安装 PyAEDT（{type(exc).__name__}）"
        return out
    if not _aedt_running() and not allow_launch:
        out["message"] = ("没有检测到正在运行的 AEDT。这里不会替你启动一个 —— "
                          "后台起的会话会占住工程，你在 HFSS 里再打开就会卡住。"
                          "请先手动打开 HFSS 并载入工程，然后再点「选取」。")
        return out

    params = set(inspect.signature(Desktop.__init__).parameters)
    kw = {"non_graphical": False}
    if "version" in params:
        kw["version"] = version
    elif "specified_version" in params:
        kw["specified_version"] = version
    if "new_desktop" in params:
        kw["new_desktop"] = False
    elif "new_desktop_session" in params:
        kw["new_desktop_session"] = False
    try:
        d = Desktop(**kw)
    except Exception as exc:                                       # noqa: BLE001
        out["message"] = f"无法附加到正在运行的 AEDT：{exc}"
        return out

    def _call(obj, attr, *args):
        v = getattr(obj, attr, None)
        if v is None:
            return None
        if callable(v):
            try:
                return v(*args)
            except TypeError:
                try:
                    return v()
                except Exception:                                  # noqa: BLE001
                    return None
        return v

    try:
        # ⚠️ Desktop 对象上**没有** project_name / design_name 属性（PyAEDT 1.x
        # 只有 Hfss 才有），所以走 odesktop 的原生 API 拿当前激活的工程/设计。
        # 之前读不到 → active_project 恒为 None、列表里 active 恒为 false。
        od = getattr(d, "odesktop", None) or getattr(d, "_odesktop", None)
        if od is not None:
            try:
                ap = od.GetActiveProject()
            except Exception:                                      # noqa: BLE001
                ap = None
            if ap is not None:
                try:
                    out["active_project"] = str(ap.GetName())
                except Exception:                                  # noqa: BLE001
                    pass
                try:
                    ad = ap.GetActiveDesign()
                except Exception:                                  # noqa: BLE001
                    ad = None
                if ad is not None:
                    try:
                        out["active_design"] = str(ad.GetName())
                    except Exception:                              # noqa: BLE001
                        pass
        if not out["active_project"]:
            for attr in ("project_name", "design_name"):
                v = _call(d, attr)
                if v:
                    out["active_" + attr.split("_")[0]] = str(v)
        names = _call(d, "project_list")
        if names is None:
            out["message"] = "读取工程列表失败：Desktop 没有 project_list"
            return out
        for name in names:
            name = str(name)
            designs = []
            try:
                dl = _call(d, "design_list", name)
                for x in (dl or []):
                    designs.append(x[0] if isinstance(x, (list, tuple))
                                   else str(x))
            except Exception:                                      # noqa: BLE001
                pass
            path = ""
            for meth in ("project_path", "get_project_directory"):
                p = _call(d, meth, name)
                if isinstance(p, str) and p:
                    if p.lower().endswith(".aedt"):
                        path = p
                        if os.path.exists(p):
                            break
                    elif os.path.isdir(p):
                        cand = os.path.join(p, name + ".aedt")
                        if os.path.exists(cand):
                            path = cand
                            break
            if not path:
                try:
                    wd = d.working_directory
                    cand = os.path.join(wd, name + ".aedt")
                    if os.path.exists(cand):
                        path = cand
                except Exception:                                  # noqa: BLE001
                    pass
            out["projects"].append({"name": name, "path": path,
                                    "designs": designs,
                                    "active": name == out["active_project"]})
        out["ok"] = True
    finally:
        # 必须放开这个客户端，否则多出来的连接会让用户的 AEDT UI 失去响应
        _release_session(d, close=False)
    return out


def scan_aedt_files(roots=None, max_depth: int = 4, limit: int = 80) -> list:
    """在常见位置找 .aedt 工程文件。"""
    if roots is None:
        home = os.path.expanduser("~")
        roots = [os.path.join(home, "Documents", "Ansoft"),
                 os.path.join(home, "Documents", "Ansys"),
                 os.path.join(home, "Documents"),
                 os.path.join(home, "Downloads"),
                 os.path.join(home, "Desktop")]
    elif isinstance(roots, str):
        roots = [roots]
    skip = {"appdata", "ansysem", "node_modules", "$recycle.bin",
            "windows", "program files", "sysdata", "personal"}
    found = []
    for root in roots:
        root = str(root)
        if not os.path.isdir(root):
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            if dirpath[len(root):].count(os.sep) >= max_depth:
                dirnames[:] = []
            dirnames[:] = [d for d in dirnames
                           if d.lower() not in skip and not d.startswith(".")]
            for fn in filenames:
                if fn.lower().endswith(".aedt"):
                    found.append(os.path.join(dirpath, fn))
                    if len(found) >= limit:
                        return sorted(set(found))
    return sorted(set(found))


def find_aedt_processes() -> dict:
    out = {"install_dirs": [], "project_files": []}
    for base in (r"C:\Program Files\AnsysEM", r"C:\Program Files\ANSYS Inc"):
        for p in glob.glob(os.path.join(base, "v*")):
            if os.path.isdir(p):
                out["install_dirs"].append(p)
    return out


# --------------------------------------------------------------------------
# 驱动
# --------------------------------------------------------------------------
@dataclass
class HFSSDriver:
    """PyAEDT 薄封装：附加/连接、读写变量、求解、导出多端口 Touchstone。"""

    project: str | None = None
    design: str | None = None
    solution: str | None = None
    version: str = AEDT_VERSION
    _hfss: object = field(default=None, repr=False)
    _err: str = ""
    _spawned: bool = field(default=False, repr=False)
    _attach_fatal: bool = field(default=True, repr=False)

    # -- 生命周期 ---------------------------------------------------------
    def connect(self, new_session: bool = False):
        """附加 AEDT / 打开工程。返回 (ok, message)。

        先试「只附加会话」：目标工程已经在 AEDT 里开着时，**不能再按路径
        open** —— 会撞 ``Project is locked``（实测：Project1 开着时带
        ``project=路径`` 连接直接失败）。所以流程是

        1. 附加到运行中的会话（不给 project/design）；
        2. 目标工程已开着 → ``SetActiveProject`` + ``set_active_design`` 切过去；
        3. 目标工程没开 → 退回常规构造（按路径打开）。
        """
        try:
            Hfss, _src = _import_hfss()
        except Exception as exc:                                   # noqa: BLE001
            self._err = (f"未安装 PyAEDT（{type(exc).__name__}）："
                         "pip install pyaedt 后可自动驱动 HFSS")
            return False, self._err
        params = set(inspect.signature(Hfss.__init__).parameters)
        pre_existing = _aedt_running()

        if pre_existing and not new_session:
            ok, msg = self._attach_existing(Hfss, params)
            if ok:
                return True, msg
            if not self._attach_fatal:
                # 附加成功但工程没开 —— 走下面的常规路径把它打开
                pass
            else:
                return False, msg

        kw = {"non_graphical": False}
        if "version" in params:
            kw["version"] = self.version
        elif "specified_version" in params:
            kw["specified_version"] = self.version
        if "new_desktop" in params:
            kw["new_desktop"] = bool(new_session)
        elif "new_desktop_session" in params:
            kw["new_desktop_session"] = bool(new_session)
        if self.project:
            kw["project"] = self.project
        if self.design:
            kw["design"] = self.design
        try:
            self._hfss = Hfss(**kw)
            self._spawned = bool(new_session) or (not pre_existing)
            msg = f"已连接 AEDT {self.version}：design={self._hfss.design_name}"
            if self._spawned and not pre_existing:
                msg += ("（本机原本没有运行中的 AEDT，这个会话是本工具启动的）")
            return True, msg
        except Exception as exc:                                   # noqa: BLE001
            self._err = self._explain(exc)
            return False, self._err

    def _attach_existing(self, Hfss, params):
        """只附加运行中的会话，按名字切到目标工程/设计。

        ``_attach_fatal`` 区分两种失败：True = 连会话都附加不上（直接报错）；
        False = 会话附加上了但目标工程没开（交给常规路径去打开）。
        """
        self._attach_fatal = True
        kw = {"non_graphical": False}
        if "version" in params:
            kw["version"] = self.version
        elif "specified_version" in params:
            kw["specified_version"] = self.version
        if "new_desktop" in params:
            kw["new_desktop"] = False
        elif "new_desktop_session" in params:
            kw["new_desktop_session"] = False
        try:
            hfss = Hfss(**kw)
        except Exception as exc:                                   # noqa: BLE001
            return False, f"无法附加到运行中的 AEDT：{exc}"

        want_proj = (os.path.splitext(os.path.basename(self.project))[0]
                     if self.project else "")
        try:
            cur = str(getattr(hfss, "project_name", "") or "")
            if want_proj and cur.lower() != want_proj.lower():
                od = getattr(hfss, "odesktop", None)
                names = []
                if od is not None:
                    try:
                        names = [str(x) for x in od.GetProjectList()]
                    except Exception:                              # noqa: BLE001
                        names = []
                if want_proj not in names:
                    # 目标工程没在 AEDT 里开着：释放这次附加，交给常规路径
                    _release_session(hfss, close=False)
                    self._attach_fatal = False
                    return False, f"工程 {want_proj} 未在 AEDT 中打开"
                if od is not None:
                    od.SetActiveProject(want_proj)
            if self.design:
                cur_d = str(getattr(hfss, "design_name", "") or "")
                if cur_d.lower() != str(self.design).lower():
                    try:
                        hfss.set_active_design(str(self.design))
                    except Exception as exc:                       # noqa: BLE001
                        _release_session(hfss, close=False)
                        return False, (f"工程里没有设计 {self.design}："
                                       f"{type(exc).__name__}: {exc}")
            self._hfss = hfss
            self._spawned = False
            return True, (f"已附加到运行中的 AEDT：project="
                          f"{getattr(hfss, 'project_name', '?')}，design="
                          f"{getattr(hfss, 'design_name', '?')}")
        except Exception as exc:                                   # noqa: BLE001
            try:
                _release_session(hfss, close=False)
            except Exception:                                      # noqa: BLE001
                pass
            return False, f"切换工程/设计失败：{type(exc).__name__}: {exc}"

    @staticmethod
    def _explain(exc) -> str:
        msg = f"{type(exc).__name__}: {exc}"
        low = str(exc).lower()
        if "license" in low:
            return ("AEDT 授权不可用（license）。请确认 HFSS 已能正常打开工程，"
                    "或设置 ANSYSEM_ROOT242 环境变量。原始信息：" + msg)
        if "com" in low or "ole" in low or "automation" in low:
            return ("无法通过 COM 连接 AEDT。请先手动打开 HFSS 并加载工程，"
                    "再点连接；或确认 AEDT 版本号（当前 " + AEDT_VERSION +
                    "）。原始信息：" + msg)
        return msg

    def disconnect(self, close_desktop=None):
        """放开 AEDT 连接。

        ``close_desktop``：None = 仅当我们自己启动的会话才关；True = 总是退出
        桌面（释放工程锁）；False = 只放下 COM grip，保留用户的 HFSS。
        """
        if self._hfss is None:
            return
        close = bool(close_desktop) if close_desktop is not None \
            else bool(self._spawned)
        hfss = self._hfss
        self._hfss = None
        try:
            _release_session(hfss, close)
        except Exception:                                          # noqa: BLE001
            pass

    @property
    def ok(self) -> bool:
        return self._hfss is not None

    def _require(self):
        if self._hfss is None:
            raise RuntimeError("尚未连接 HFSS，请先调用 connect()")
        return self._hfss

    # -- 变量 -------------------------------------------------------------
    def get_variables(self) -> dict:
        """设计变量表 -> {name: {value, unit, role, index, expr}}。"""
        hfss = self._require()
        raw = None
        try:
            raw = hfss.variable_manager.variables
        except Exception:                                          # noqa: BLE001
            raw = None
        if raw is None:
            raw = (getattr(hfss, "design_variables", None)
                   or getattr(hfss, "variables", {}))
        out = {}
        items = raw.items() if hasattr(raw, "items") else list(enumerate(raw))
        for name, var in items:
            name = str(name)
            if name.startswith("$"):          # 全局/工程变量，不属于设计表
                continue
            val, unit = self._plain(var)
            role, idx = classify_variable(name)
            out[name] = {"value": val, "role": role, "index": idx,
                         "unit": unit,
                         "expr": str(getattr(var, "expression", val))}
        return out

    @staticmethod
    def _plain(var) -> tuple:
        """从 PyAEDT 变量对象 / 字符串里取 (float, 单位)。"""
        v = var
        expr = getattr(var, "expression", None)
        if expr is not None:
            return _parse_expr(str(expr))
        if hasattr(var, "value"):
            v = var.value
            if not isinstance(v, str):
                try:
                    return float(v), str(getattr(var, "units", "mm") or "mm")
                except (TypeError, ValueError):
                    pass
        if isinstance(v, str):
            return _parse_expr(v)
        try:
            return float(v), "mm"
        except (TypeError, ValueError):
            return 0.0, "mm"

    def set_variables(self, values: dict) -> int:
        """把 {name: value} 写进设计（**保持变量原有单位**，4 位小数）。

        写全精度 float 会变成 ``12.345678901234567mm`` —— 既是变量表里的
        噪声，更糟的是**不是调用方以为写进去的那个数**，有限差分雅可比就会
        建立在 HFSS 从没用过的 x 上。4 位小数 = 0.1 µm。

        单位从设计里现读（``probe_z`` 是 ohm，不能写成 mm）。

        ⚠ **不存在的变量名直接报错**（2026-12-07 实测的血泪）：
        PyAEDT 的 ``hfss[name] = ...`` 对未知名字会**静默新建一个不驱动任何
        几何的变量**。绑定表里 m23 早就改指向 ``r2r3h``，而 ASM 仍在写
        ``r2r3`` —— 于是 44 轮仿真里窗口 m23 的几何**一动没动**，x_c[2,3]
        对 r2r3 的对角 R² 只有 0.6%（其他窗口 90%~100%）。闭环一直拿
        信赖域去推一个空变量，把 max 残差 100% 记在它头上，白跑几十次仿真。
        所以这里宁可失败，也不能让「写了等于没写」悄悄过去。
        """
        hfss = self._require()
        units = {}
        known: set = set()
        try:
            for name, var in (hfss.variable_manager.variables or {}).items():
                known.add(str(name))
                u = str(getattr(var, "units", "") or "").strip().lower()
                if u:
                    units[str(name)] = u
        except Exception:                                          # noqa: BLE001
            units = {}
        if not known:
            # 读不到变量表时**不要放行**：那正是「静默新建变量」最容易发生的
            # 情况。报错让上层看到，而不是把不确定当成 OK。
            raise RuntimeError(
                "读不到设计的变量表（variable_manager.variables 为空），"
                "无法校验要写的变量名是否存在。")
        missing = [str(k) for k in values if str(k) not in known]
        if missing:
            raise KeyError(
                "设计里没有这些变量：" + "、".join(sorted(missing))
                + "。写不存在的名字会在 HFSS 里新建一个**不驱动任何几何**的"
                "变量（PyAEDT 的行为），仿真照跑、结果照出，但几何根本没动 —— "
                "闭环会拿信赖域去推一个空变量。请在绑定表里改成设计里实际存在"
                "的变量名。现有设计变量：" + "、".join(sorted(known))[:400])
        for name, val in values.items():
            u = units.get(str(name), "mm")
            try:
                hfss[name] = f"{round4(val)}{u}"
            except Exception:                                      # noqa: BLE001
                hfss[name] = round4(val)
        return len(values)

    # -- 检视 -------------------------------------------------------------
    def list_setups(self) -> list:
        hfss = self._require()
        out = []
        try:
            for s in hfss.setups:
                sweeps = []
                try:
                    sweeps = [str(sw.name) for sw in s.sweeps]
                except Exception:                                  # noqa: BLE001
                    pass
                out.append({"name": str(getattr(s, "name", "?")),
                            "sweeps": sweeps})
        except Exception as exc:                                   # noqa: BLE001
            self._err = str(exc)
        return out

    def list_solutions(self) -> list:
        """已有的分析结果（``"Setup1 : Sweep"`` 这样的字符串）。"""
        hfss = self._require()
        try:
            return [str(x) for x in hfss.existing_analysis_sweeps]
        except Exception:                                          # noqa: BLE001
            return []

    def port_names(self) -> list:
        """激励名（波端口会带 ``"1:1"`` 模式后缀）。"""
        hfss = self._require()
        for attr in ("excitation_names", "port_list"):
            try:
                v = getattr(hfss, attr, None)
                if v:
                    return [str(x) for x in v]
            except Exception:                                      # noqa: BLE001
                continue
        return []

    @property
    def design_name(self):
        return getattr(self._hfss, "design_name", None) if self._hfss else None

    @property
    def project_name(self):
        return getattr(self._hfss, "project_name", None) if self._hfss else None

    @property
    def project_path(self):
        if not self._hfss:
            return None
        for attr in ("project_path", "project_file", "project_name"):
            v = getattr(self._hfss, attr, None)
            if isinstance(v, str) and v.lower().endswith(".aedt"):
                return v
        return None

    # -- 仿真 -------------------------------------------------------------
    def run(self, setup: str | None = None, retries: int = 2,
            settle: float = 1.5):
        """求解 setup（含其 sweep）。返回 (ok, message)。"""
        import time as _t                                           # noqa: PLC0415
        hfss = self._require()
        setup = setup or "Setup1"
        last = ""
        for attempt in range(retries + 1):
            try:
                ok = hfss.analyze_setup(setup, blocking=True)
                if ok:
                    return True, "仿真完成"
                last = "分析返回 False"
            except TypeError:
                try:
                    hfss.analyze_setup(setup)
                    return True, "仿真完成"
                except Exception as exc:                          # noqa: BLE001
                    last = f"{type(exc).__name__}: {exc}"
            except Exception as exc:                               # noqa: BLE001
                last = f"{type(exc).__name__}: {exc}"
            if attempt < retries:
                _t.sleep(settle)
        return False, f"仿真失败：{last}"

    def _default_sweep(self, setup: str) -> str:
        try:
            hfss = self._require()
            for s in hfss.setups:
                if str(s.name) == setup:
                    return s.sweeps[0].name if s.sweeps else "Sweep"
        except Exception:                                          # noqa: BLE001
            pass
        return "Sweep"

    def export_touchstone(self, out_path: str, setup: str | None = None,
                         sweep: str | None = None):
        """导出 S 参数到 ``.sNp``。返回 (ok, message, 实际落盘路径)。

        先清掉同名前缀的旧 ``.sNp``：导出失败时目录里留着上一轮的文件，
        「文件存在」就为真而数据是陈旧的 —— 闭环会拿旧几何去拟合。
        """
        hfss = self._require()
        out_path = os.path.abspath(out_path)
        d = os.path.dirname(out_path)
        os.makedirs(d, exist_ok=True)
        setup = setup or "Setup1"
        sweep = sweep or self._default_sweep(setup)
        base = os.path.splitext(os.path.basename(out_path))[0]
        for fn in list(os.listdir(d)):
            if fn.lower().startswith(base.lower()) and re.search(r"\.s\d+p$", fn, re.I):
                try:
                    os.remove(os.path.join(d, fn))
                except BaseException:                               # noqa: BLE001
                    # 清旧 snp 失败不能影响导出（沙箱的批量删除守卫会抛
                    # 非 OSError 异常，实测 2026-12-06 打死过 ASM 线程）
                    pass
        try:
            hfss.export_touchstone(setup=setup, sweep=sweep,
                                   output_file=out_path)
        except Exception as exc:                                   # noqa: BLE001
            return False, (f"导出 snp 失败：{type(exc).__name__}: {exc}\n"
                           "可在 HFSS 里 Results→Export→Touchstone 手动导出，"
                           "再用 snp 卡片把文件读进来。"), None
        real = self._locate_touchstone(out_path)
        if real is None:
            return False, ("导出 snp 未生成文件（请确认该 setup/sweep 已有"
                           "仿真结果）"), None
        if os.path.abspath(real) != out_path:
            # AEDT 自己改了后缀：统一挪到调用方期望的路径，下游才稳定
            try:
                os.replace(real, out_path)
                real = out_path
            except OSError:
                pass
        return True, real, real

    @staticmethod
    def _locate_touchstone(out_path: str):
        """按前缀回扫目录，找到真正落盘的 .sNp。"""
        if os.path.exists(out_path):
            return out_path
        d = os.path.dirname(out_path)
        base = os.path.splitext(os.path.basename(out_path))[0].lower()
        best, best_m = None, -1.0
        try:
            names = os.listdir(d)
        except OSError:
            return None
        for fn in names:
            low = fn.lower()
            if not low.startswith(base) or not re.search(r"\.s\d+p$", low):
                continue
            p = os.path.join(d, fn)
            try:
                m = os.path.getmtime(p)
            except OSError:
                continue
            if m > best_m:
                best, best_m = p, m
        return best

    # -- 一整轮 -----------------------------------------------------------
    def simulate(self, values: dict | None, out_path: str,
                 setup: str = "Setup1", sweep: str | None = None):
        """设变量 → 求解 → 导出。返回 (ok, message, 路径)。"""
        if values:
            self.set_variables(values)
        ok, msg = self.run(setup=setup)
        if not ok:
            return False, msg, None
        return self.export_touchstone(out_path, setup=setup, sweep=sweep)
