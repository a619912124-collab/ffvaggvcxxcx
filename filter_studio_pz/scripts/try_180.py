"""用 PyAEDT 1.8.0 验证 osolution 取数（之前 1.11.0 全挂）。"""
import json
import sys
import traceback

from ansys.aedt.core import Hfss

PROJECT = "C:/Users/arisp/Downloads/Project1.aedt"
DESIGN = "HFSSDesign1"

out = {}
h = None
try:
    h = Hfss(project=PROJECT, design=DESIGN, version="2024.2",
             new_desktop=False, non_graphical=False)
    out["version"] = getattr(sys.modules["ansys.aedt.core"], "__version__", "?")
    out["design"] = h.odesign.GetName()

    # 1) 无参基础调用：定位会话健康边界
    for tag, fn in (
        ("osolution.HasMesh", lambda: h.osolution.HasMesh()),
        ("osolution.GetAdaptiveFreq", lambda: h.osolution.GetAdaptiveFreq()),
        ("odesign.GetName", lambda: h.odesign.GetName()),
        ("oanalysis.GetSetups", lambda: h.oanalysis.GetSetups()),
    ):
        try:
            out[tag] = "OK " + str(fn())[:150]
        except Exception as e:
            out[tag] = "ERR %s: %s" % (type(e).__name__, str(e)[:150])

    # 2) 扫频/求解名
    try:
        out["existing_analysis_sweeps"] = list(h.existing_analysis_sweeps)
    except Exception as e:
        out["sweeps_err"] = "%s: %s" % (type(e).__name__, str(e)[:150])
    try:
        out["excitation_names"] = list(h.excitation_names)
    except Exception as e:
        out["excitations_err"] = "%s: %s" % (type(e).__name__, str(e)[:150])

    # 3) 关键：直接导出 Y 参数 Touchstone
    for dtype in ("Y", "S"):
        try:
            res = h.osolution.ExportNetworkData(
                "Setup1:Sweep", r"C:\tmp\y180_%s.s10p" % dtype, [], [], dtype)
            out["ExportNetworkData_%s" % dtype] = "OK ret=%r" % (res,)
        except Exception as e:
            out["ExportNetworkData_%s" % dtype] = "ERR %s: %s" % (
                type(e).__name__, str(e)[:200])

    # 4) 退路：get_solution_data 读单个 Y
    for ctx in (None, "Modal Solution Data"):
        try:
            kw = dict(setup_sweep_name="Setup1:Sweep",
                      report_category="Modal Solution Data",
                      expressions=["Y(3,3)"])
            if ctx:
                kw["context"] = ctx
            sd = h.post.get_solution_data(**kw)
            if sd is None:
                out["get_solution_data_ctx=%s" % ctx] = "None"
            else:
                out["get_solution_data_ctx=%s" % ctx] = "OK primary=%r" % (
                    list(sd.primary_sweep_values)[:3],)
        except Exception as e:
            out["get_solution_data_ctx=%s" % ctx] = "ERR %s: %s" % (
                type(e).__name__, str(e)[:200])

except Exception:
    out["fatal"] = traceback.format_exc()[-1200:]
finally:
    if h is not None:
        try:
            h.release_desktop(close_desktop=False)
        except Exception:
            pass

sys.stdout.write("===JSON===\n" + json.dumps(out, ensure_ascii=False, indent=1))
