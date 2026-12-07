"""HFSS driver via PyAEDT (Phase 3).

This is the automatic closed loop the user runs:

    synthesis  ->  ideal coupling matrix / ideal .s2p           (target)
    user models the part in HFSS with named design variables
        (r1..r8 = resonator frequency knobs,
         r1r2/r2r3/... or f23/f78 = inter-cavity coupling windows,
         in1/in2 = port taps)
        -> HFSSDriver reads those variables, the user maps each one,
        -> HFSSDriver.set_variables(...) + run() -> exports .s2p,
        -> the Jacobian fitter forms J = dS/dx and steps ALL dimensions
           at once so the simulated response converges to the ideal matrix.

Everything degrades gracefully: when PyAEDT is absent the module still
answers with a clear message so the GUI can fall back to "manual .s2p" mode
(the user runs HFSS themselves and just hands over the exported file).
"""
from __future__ import annotations

import os
import re
import glob
import subprocess
from dataclasses import dataclass, field

AEDT_VERSION = "2024.2"


def classify_variable(name):
    """Guess a variable's role from its name -> ('f'|'c'|'in'|'raw', index).

    Recognised shapes (the user's naming):
      r1..r8          resonator frequency knob      -> ('f', 1..8)
      r1r2,r2r3,...   coupling window between the   -> ('c', 12..78)
                      two resonators in the name
      f23..f78,k23..  coupling window (alt naming)  -> ('c', 23..78)
      in1/in2,qe...   input/output port             -> ('in', 1/2)
    """
    low = name.lower()
    if low.startswith("in"):
        return "in", _trailing_int(name)
    if low.startswith("qe"):
        return "in", _trailing_int(name)
    groups = re.findall(r"\d+", name)
    # a "double number" like r1r2 / r12 / r34 means a coupling window
    if len(groups) >= 2 and low and low[0] in "rfkcg":
        pair = groups[0] + groups[1]
        return "c", int(pair)
    # f23 / k45 / c12 style: a coupling window with a single 2-digit index
    if low and low[0] in "fkcg":
        return "c", int(groups[0]) if groups else 0
    if low and low[0] in "rk":
        return "f", _trailing_int(name)     # resonator
    return "raw", 0


def parse_variable_list(text):
    """Parse a pasted variable table ("name = value" per line) -> {name: float}.

    The fallback for when HFSS is not running: the user copies the variable
    table out of AEDT and pastes it in.  Tolerates the shapes that actually
    come out of a copy-paste - tabs, unit suffixes, commas as decimals are all
    in the wild - and drops anything that is not numeric.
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
        # $foo is an HFSS GLOBAL, not a design variable - it does not belong
        # in the design table the loop perturbs.  (Names starting with ! or #
        # were already dropped as comments above.)
        if not name or name.startswith("$"):
            continue
        # take the leading number and ignore whatever unit follows it:
        # "4.6mm", "0.5 mm", "1.2e-3", "4.6deg" all give the number
        m = re.match(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?",
                     val.strip())
        if not m:
            continue
        out[name] = float(m.group(0))
    return out


def _trailing_int(name):
    digits = ""
    for ch in reversed(name):
        if ch.isdigit():
            digits = ch + digits
        else:
            break
    return int(digits) if digits else 0


def _import_hfss():
    """Import the HFSS class across PyAEDT versions.

    PyAEDT <= 0.9  :  ``from pyaedt import Hfss``
    PyAEDT >= 1.0  :  ``from ansys.aedt.core import Hfss``  (renamed)
    """
    try:
        from pyaedt import Hfss                    # legacy name
        return Hfss, "pyaedt"
    except Exception:                                          # noqa: BLE001
        pass
    try:
        from ansys.aedt.core import Hfss           # PyAEDT >= 1.0
        return Hfss, "ansys.aedt.core"
    except Exception as exc:                                   # noqa: BLE001
        raise ImportError(
            "未安装 PyAEDT。请运行：pip install pyaedt") from exc


VAR_DECIMALS = 4          # HFSS variables are written with 4 decimals


def round4(val):
    """The value HFSS will actually hold after we write it."""
    try:
        return float(f"{float(val):.{VAR_DECIMALS}f}")
    except (TypeError, ValueError):
        return 0.0


def _to_mm(text):
    """Parse an HFSS length expression ("4.6mm", "-3mm", "1") -> mm float."""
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
    except ValueError:
        return 0.0


def pyaedt_available():
    try:
        _import_hfss()
        return True
    except Exception:                                          # noqa: BLE001
        return False


def find_aedt_processes():
    """Best-effort: list of AEDT install dirs / running project files."""
    out = {"install_dirs": [], "project_files": []}
    for base in (r"C:\Program Files\AnsysEM", r"C:\Program Files\ANSYS Inc"):
        for p in glob.glob(os.path.join(base, "v*")):
            if os.path.isdir(p):
                out["install_dirs"].append(p)
    for pat in (r"C:\Users\*\Documents\Ansoft\*.aedt",
                r"C:\Users\*\Documents\Ansys\*.aedt",
                r"C:\Users\*\*.aedt"):
        out["project_files"].extend(glob.glob(pat))
    return out


def _aedt_running():
    """True if an Ansys Electronics Desktop process is already running.

    Windows best-effort (tasklist).  Used to decide session ownership: if
    AEDT was already up when we connected it is the user's session and we
    must never quit it on disconnect; if we had to launch it ourselves we
    own it and should clean it up so the project is not left locked.
    Returns False on any failure (non-Windows, tasklist missing, timeout) -
    which safely biases towards "we own it -> clean it up".
    """
    for img in ("ansysedt.exe", "HFSS.exe"):
        try:
            out = subprocess.run(
                ["tasklist", "/FI", f"IMAGENAME eq {img}", "/NH", "/FO", "CSV"],
                capture_output=True, text=True, timeout=5).stdout or ""
            if img.lower() in out.lower():
                return True
        except Exception:                                       # noqa: BLE001
            continue
    return False


def _import_desktop():
    """Import the Desktop class across PyAEDT versions."""
    try:
        from pyaedt import Desktop                            # legacy
        return Desktop
    except Exception:                                          # noqa: BLE001
        pass
    from ansys.aedt.core import Desktop                       # PyAEDT >= 1.0
    return Desktop


def _release_desktop(d):
    """Let go of a Desktop client WITHOUT touching the session it is attached to.

    A `Desktop` object is a live client sitting on top of the AEDT the user is
    working in.  Creating one and just dropping the Python reference leaves
    that client connected, and the extra client is what makes the AEDT UI
    unresponsive afterwards.  `close_on_exit=False` / `close_projects=False`
    is the whole point: disconnect, do not quit, do not close anything.
    """
    if d is None:
        return
    try:
        _release_session(d, close=False)
    except Exception:                                          # noqa: BLE001
        pass




def _release_session(hfss, close=False):
    """Let go of the AEDT desktop, trying the signatures PyAEDT has shipped.

    1.8.0's signature is `release_desktop(close_projects=True,
    close_desktop=True)` - older code passing `close_on_exit` gets a TypeError,
    which the caller swallowed, so the release silently never happened.  We try
    the keyword form, then the positional form.

    NEVER fall back to a bare `release_desktop()`: both parameters default to
    True, so the no-argument call CLOSES every project and quits AEDT - i.e. it
    would shut down the user's own HFSS every time we let go of a handle.  If
    nothing typed works, do nothing: leaving our COM reference to be collected
    is far less destructive than closing a desktop we do not own.
    """
    rel = getattr(hfss, "release_desktop", None)
    if callable(rel):
        # The two classes PyAEDT hands back spell the second flag differently:
        #   Design.release_desktop(close_projects, close_desktop)
        #   Desktop.release_desktop(close_projects, close_on_exit)
        # Try both keyword spellings, then the positional form.
        for args, kw in (((), {"close_projects": bool(close),
                               "close_desktop": bool(close)}),
                         ((), {"close_projects": bool(close),
                               "close_on_exit": bool(close)}),
                         ((bool(close), bool(close)), {})):
            try:
                rel(*args, **kw)
                return True
            except TypeError:
                continue
    if close:
        alt = getattr(hfss, "aedt_close_desktop", None)
        if callable(alt):
            try:
                alt()
                return True
            except TypeError:
                pass
        od = getattr(hfss, "odesktop", None)
        if od is not None:
            try:
                od.QuitApplication()
                return True
            except Exception:                                  # noqa: BLE001
                pass
    return False
def list_open_projects(version=AEDT_VERSION, allow_launch=False):
    """Attach to the AEDT that is already running and list its projects.

    Returns {"ok": bool, "message": str,
             "projects": [{"name", "path", "designs", "active"}...],
             "active_project", "active_design"}

    This is how the GUI offers "pick the HFSS project you are actually
    working on" instead of guessing a path.

    Two rules here, both learned the hard way (the symptom was "从运行的 AEDT
    选取之后，HFSS 就卡死"):
      * never LAUNCH an AEDT just to answer a question.  With
        `new_desktop=False` PyAEDT starts one anyway when none is running, and
        that background session holds the project - so the project the user
        then opens by hand in the UI is already in use.  Doing it by hand
        never creates that second session, which is exactly why manual works.
      * always RELEASE the client.  A `Desktop` is a live connection to the
        AEDT the user is working in; leaving it attached is what wedges the UI.
    """
    out = {"ok": False, "message": "", "projects": [],
           "active_project": None, "active_design": None}
    try:
        Desktop = _import_desktop()
    except Exception as exc:                                   # noqa: BLE001
        out["message"] = f"未安装 PyAEDT（{type(exc).__name__}）"
        return out
    if not _aedt_running() and not allow_launch:
        out["message"] = ("没有检测到正在运行的 AEDT。这里不会替你启动一个——"
                          "后台起的会话会占住工程，你在 HFSS 里再打开就会卡住。"
                          "请先手动打开 HFSS 并载入工程，然后再点这里选取。")
        return out
    import inspect as _inspect
    params = set(_inspect.signature(Desktop.__init__).parameters)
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
    except Exception as exc:                                   # noqa: BLE001
        out["message"] = f"无法附加到正在运行的 AEDT：{exc}"
        return out
    def _call(obj, attr, *args):
        """PyAEDT is inconsistent: some accessors are properties, some methods."""
        v = getattr(obj, attr, None)
        if v is None:
            return None
        if callable(v):
            try:
                return v(*args)
            except TypeError:
                try:
                    return v()
                except Exception:                              # noqa: BLE001
                    return None
        return v

    try:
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
            except Exception:                                  # noqa: BLE001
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
                except Exception:                              # noqa: BLE001
                    pass
            out["projects"].append({"name": name, "path": path,
                                    "designs": designs,
                                    "active": name == out["active_project"]})
        out["ok"] = True
    finally:
        # disconnect the client - without this the extra connection stays on
        # the user's AEDT and wedges its UI
        _release_desktop(d)
    return out


def scan_aedt_files(roots=None, max_depth=4, limit=80):
    """Find .aedt project files under `roots` (default: the usual places)."""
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
            depth = dirpath[len(root):].count(os.sep)
            if depth >= max_depth:
                dirnames[:] = []
            dirnames[:] = [d for d in dirnames
                           if d.lower() not in skip and not d.startswith(".")]
            for fn in filenames:
                if fn.lower().endswith(".aedt"):
                    found.append(os.path.join(dirpath, fn))
                    if len(found) >= limit:
                        return sorted(set(found))
    return sorted(set(found))


@dataclass
class HFSSDriver:
    """Thin PyAEDT wrapper: attach/launch, read/write variables, run, export.

    Parameters
    ----------
    project : str | None
        Path to a .aedt project.  None -> attach to whatever AEDT is running.
    design : str | None
        Design name (e.g. "HFSSDesign1"); None -> the active design.
    """

    project: str | None = None
    design: str | None = None
    solution: str | None = None       # e.g. "Setup1 : Sweep"
    version: str = AEDT_VERSION
    _hfss: object = field(default=None, repr=False)
    _err: str = ""
    _spawned: bool = field(default=False, repr=False)
    # True when *we* launched this AEDT session (vs attaching to one the user
    # already had open).  On disconnect we quit a session we own, but never
    # quit the user's own HFSS - that would throw away their unsaved work.

    # -- lifecycle ---------------------------------------------------------
    def connect(self, new_session=False):
        """Attach to AEDT / open the project.  Returns (ok, message)."""
        try:
            Hfss, _src = _import_hfss()
        except Exception as exc:                              # noqa: BLE001
            self._err = (f"未安装 PyAEDT（{type(exc).__name__}）："
                         "pip install pyaedt 后可自动驱动 HFSS")
            return False, self._err
        # the constructor keyword was renamed across PyAEDT versions:
        #   <=0.9: new_desktop_session / specified_version
        #   >=1.0: new_desktop        / version
        import inspect
        params = set(inspect.signature(Hfss.__init__).parameters)
        # Was AEDT already up before we touched anything?  If not, the
        # constructor below will launch one and we own it.
        pre_existing = _aedt_running()
        kw = {}
        kw["non_graphical"] = False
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
            # We own the session if the user asked for a fresh one OR if no
            # AEDT was running and we had to start one to satisfy the attach.
            self._spawned = bool(new_session) or (not pre_existing)
            msg = f"已连接 AEDT {self.version}：design={self._hfss.design_name}"
            if self._spawned and not pre_existing:
                # Say so: a session the tool started is easy to forget about,
                # and it is what makes a project look "in use" when the user
                # then opens the same file by hand in the HFSS UI.
                msg += ("（本机原本没有运行中的 AEDT，这个会话是本工具启动的；"
                        "断开连接 / 关闭页面 / 闲置超时后会被关闭）")
            return True, msg
        except Exception as exc:                              # noqa: BLE001
            self._err = self._explain(exc)
            return False, self._err

    @staticmethod
    def _explain(exc):
        msg = f"{type(exc).__name__}: {exc}"
        low = str(exc).lower()
        if "license" in low:
            return ("AEDT 授权不可用（license）。请确认 HFSS 已能正常打开"
                    "工程，或设置 ANSYSEM_ROOT242 环境变量。原始信息：" + msg)
        if "com" in low or "ole" in low or "automation" in low:
            return ("无法通过 COM 连接 AEDT。请先手动打开 HFSS 并加载工程，"
                    "再点连接；或确认 AEDT 版本号（当前 " + AEDT_VERSION +
                    "）。原始信息：" + msg)
        return msg

    def disconnect(self, close_desktop=None):
        """Release the AEDT connection.

        We do NOT just drop the Python reference - that leaves the AEDT
        desktop process (and the project it has open) running, which is
        exactly the "HFSS is still occupied after I closed the GUI" bug.
        PyAEDT must be told to release (and, for sessions we own, to quit
        the desktop) so the project lock is freed.

        `close_desktop`:
          None  -> close iff we spawned this session ourselves
          True  -> always quit the desktop (frees the project lock)
          False -> only drop our COM grip; leave the user's HFSS running
        """
        if self._hfss is None:
            return
        close = bool(close_desktop) if close_desktop is not None \
            else bool(self._spawned)
        hfss = self._hfss
        self._hfss = None
        try:
            _release_session(hfss, close)
        except Exception:                                      # noqa: BLE001
            # best-effort: even if the release call hiccups, the reference is
            # already dropped above so the session won't be held by *us*.
            pass


    @property
    def ok(self):
        return self._hfss is not None

    def _require(self):
        if self._hfss is None:
            raise RuntimeError("尚未连接 HFSS，请先调用 connect()")
        return self._hfss

    # -- variables ---------------------------------------------------------
    def get_variables(self):
        """Read the design's variable table -> {name: {value, unit, role}}."""
        hfss = self._require()
        raw = None
        try:
            raw = hfss.variable_manager.variables
        except Exception:                                     # noqa: BLE001
            raw = None
        if raw is None:
            raw = getattr(hfss, "design_variables", None) or \
                getattr(hfss, "variables", {})
        out = {}
        items = raw.items() if hasattr(raw, "items") else list(enumerate(raw))
        for name, var in items:
            name = str(name)
            if name.startswith("$"):      # global / project variables
                continue
            val = self._plain(var)
            role, idx = classify_variable(name)
            out[name] = {"value": val, "role": role, "index": idx,
                         "unit": getattr(var, "units", "mm"),
                         "expr": str(getattr(var, "expression", val))}
        return out

    @staticmethod
    def _plain(var):
        """Pull a float (mm) out of a PyAEDT variable object / string."""
        v = var
        # PyAEDT's Variable object exposes .expression (e.g. "4.6mm") and
        # not always .value; prefer the evaluated numeric part.
        expr = getattr(var, "expression", None)
        if expr is not None:
            return _to_mm(str(expr))
        if hasattr(var, "value"):
            v = var.value
            if not isinstance(v, str):
                try:
                    return float(v)
                except (TypeError, ValueError):
                    pass
        if isinstance(v, str):
            return _to_mm(v)
        try:
            return float(v)
        except (TypeError, ValueError):
            return 0.0

    def set_variables(self, values):
        """Write {name: value} into the design (unit kept as-is).

        Values go in with 4 decimals.  A full float repr writes
        `12.345678901234567mm`, which is both noise in the HFSS variable list
        and - worse - not the number the caller believes it wrote, so the
        finite-difference Jacobian would be built on an x that HFSS never
        used.  4 decimals is 0.1 um, far below anything that matters here.
        """
        hfss = self._require()
        for name, val in values.items():
            try:
                hfss[name] = f"{round4(val)}mm"
            except Exception:                                 # noqa: BLE001
                hfss[name] = round4(val)
        return len(values)

    # -- inspection --------------------------------------------------------
    def list_setups(self):
        """Solution setups and their sweeps -> [{"name", "sweeps"}, ...]."""
        hfss = self._require()
        out = []
        try:
            for s in hfss.setups:
                sweeps = []
                try:
                    sweeps = [str(sw.name) for sw in s.sweeps]
                except Exception:                              # noqa: BLE001
                    pass
                out.append({"name": str(getattr(s, "name", "?")),
                            "sweeps": sweeps})
        except Exception as exc:                               # noqa: BLE001
            self._err = str(exc)
        return out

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

    # -- simulation --------------------------------------------------------
    def run(self, setup=None, sweep=None, retries=2, settle=1.5):
        """Analyze the setup + sweep.  Returns (ok, message).

        AEDT occasionally returns False for a solve right after another one
        (gRPC/COM hiccup).  Retry a couple of times before giving up.
        """
        import time as _t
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
                except Exception as exc:                      # noqa: BLE001
                    last = f"{type(exc).__name__}: {exc}"
            except Exception as exc:                          # noqa: BLE001
                last = f"{type(exc).__name__}: {exc}"
            if attempt < retries:
                _t.sleep(settle)
        return False, f"仿真失败：{last}"

    def export_touchstone(self, out_path, setup=None, sweep=None):
        """Export S-parameters to a .s2p file.  Returns (ok, message)."""
        hfss = self._require()
        out_path = os.path.abspath(out_path)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        setup = setup or "Setup1"
        sweep = sweep or self._default_sweep(setup)
        try:
            res = hfss.export_touchstone(setup=setup, sweep=sweep,
                                         output_file=out_path)
            if res and (os.path.exists(out_path)):
                return True, out_path
            if os.path.exists(out_path):
                return True, out_path
        except Exception as exc:                              # noqa: BLE001
            last = f"{type(exc).__name__}: {exc}"
            return False, (f"导出 s2p 失败：{last}\n"
                           "可在 HFSS 里 Results→Export→Touchstone 手动导出，"
                           "再用 s2p 卡片把文件读进来。")
        return False, "导出 s2p 未生成文件（请确认已有仿真结果）"

    def _default_sweep(self, setup):
        """First sweep name of `setup` (the model's sweep is just 'Sweep')."""
        try:
            hfss = self._require()
            for s in hfss.setups:
                if s.name == setup:
                    return s.sweeps[0].name if s.sweeps else "Sweep"
        except Exception:                                     # noqa: BLE001
            pass
        return "Sweep"

    # -- one full round ----------------------------------------------------
    def simulate(self, values, out_path, setup="Setup1", sweep="Sweep1"):
        """Set variables -> run -> export.  (ok, message)."""
        if values:
            self.set_variables(values)
        ok, msg = self.run(setup=setup, sweep=sweep)
        if not ok:
            return False, msg
        return self.export_touchstone(out_path, setup=setup, sweep=sweep)


# ------------------------------------------------------------------ helpers
def write_touchstone(path, freq_hz, s11, s21, comment="Filter Studio ideal"):
    """Write a 2-port Touchstone (.s2p) in MA/RI form (reference 50 ohm)."""
    import numpy as np
    f = np.asarray(freq_hz, float)
    s11 = np.asarray(s11, complex)
    s21 = np.asarray(s21, complex)
    with open(path, "w") as fh:
        fh.write(f"! {comment}\n")
        fh.write("# HZ S RI R 50\n")
        for k in range(f.size):
            fh.write(f"{f[k]:.6e} {s11[k].real:+.8e} {s11[k].imag:+.8e} "
                     f"{s21[k].real:+.8e} {s21[k].imag:+.8e}\n")
    return path
