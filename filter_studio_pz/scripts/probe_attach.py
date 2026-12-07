"""探测：只附加运行中的 AEDT 会话（不给 project 路径），看能否按名字切工程/设计。"""
import json
import sys
import time
import traceback

out = {}
hfss = None
t0 = time.time()


def say(k, v):
    out[k] = v
    sys.stdout.write(f"{k}: {v}\n")
    sys.stdout.flush()


try:
    from ansys.aedt.core import Hfss
    hfss = Hfss(non_graphical=False, new_desktop=False, version="2024.2")
    say("attached_project", str(getattr(hfss, "project_name", "")))
    say("attached_design", str(getattr(hfss, "design_name", "")))
    say("t_attach_s", round(time.time() - t0, 1))

    od = getattr(hfss, "odesktop", None)
    say("has_odesktop", od is not None)
    if od is not None:
        try:
            names = [str(x) for x in od.GetProjectList()]
            say("project_list", names)
        except Exception as e:
            say("project_list_err", f"{type(e).__name__}: {e}")
        for meth in ("SetActiveProject", "SetActiveDesign"):
            say(f"has_{meth}", hasattr(od, meth))
        try:
            r = od.SetActiveProject("Project1")
            say("SetActiveProject_ret", str(r))
            say("after_project", str(getattr(hfss, "project_name", "")))
        except Exception as e:
            say("SetActiveProject_err", f"{type(e).__name__}: {e}")
    for meth in ("set_active_design", "set_active_project"):
        say(f"has_{meth}", hasattr(hfss, meth))
    try:
        hfss.set_active_design("HFSSDesign1")
        say("after_design", str(getattr(hfss, "design_name", "")))
    except Exception as e:
        say("set_active_design_err", f"{type(e).__name__}: {e}")
    try:
        vs = hfss.variable_manager.variables
        say("n_vars", len(vs))
    except Exception as e:
        say("vars_err", f"{type(e).__name__}: {e}")
except Exception as exc:
    say("fatal", f"{type(exc).__name__}: {exc}")
    say("fatal_tb", traceback.format_exc()[-800:])
finally:
    if hfss is not None:
        try:
            hfss.release_desktop(close_projects=False, close_desktop=False)
        except Exception as e:
            say("release_err", f"{type(e).__name__}: {e}")
    say("t_total_s", round(time.time() - t0, 1))

sys.stdout.write("===JSON===\n")
sys.stdout.write(json.dumps(out, ensure_ascii=False, indent=1))
sys.stdout.flush()
