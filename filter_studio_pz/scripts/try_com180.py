"""COM 模式（pythonnet）导出 10 端口 Y 参数 Touchstone。

背景：gRPC 会话下 osolution 整个对象不可用（连无参 HasMesh 都失败），
而 ExportNetworkData / get_solution_data 全部依赖 osolution。
COM 模式（settings.use_grpc_api=False）走 pythonnet，通道不同。
"""
import json
import os
import sys
import traceback

from ansys.aedt.core import Hfss
from ansys.aedt.core.generic.settings import settings

PROJECT = "C:/Users/arisp/Downloads/Project1.aedt"
DESIGN = "HFSSDesign1"

out = {}
h = None
try:
    settings.use_grpc_api = False          # COM 模式
    h = Hfss(project=PROJECT, design=DESIGN, version="2024.2",
             new_desktop=True, non_graphical=True)
    out["starting_mode"] = getattr(h, "_starting_mode", "?")
    out["design"] = h.odesign.GetName()
    out["excitations"] = list(h.excitation_names)

    # 会话健康边界
    for tag, fn in (
        ("osolution.HasMesh", lambda: h.osolution.HasMesh()),
        ("odesign.GetName", lambda: h.odesign.GetName()),
        ("oanalysis.GetSetups", lambda: h.oanalysis.GetSetups()),
    ):
        try:
            out[tag] = "OK " + str(fn())[:120]
        except Exception as e:
            out[tag] = "ERR %s: %s" % (type(e).__name__, str(e)[:150])

    # 关键：导出 Y 参数 Touchstone
    for dtype in ("Y", "S"):
        fpath = r"C:\tmp\com_%s.s10p" % dtype
        try:
            res = h.osolution.ExportNetworkData(
                "Setup1:Sweep", fpath, [], [], dtype)
            ok = os.path.isfile(fpath)
            out["ExportNetworkData_%s" % dtype] = (
                "ret=%r exists=%s size=%s" % (
                    res, ok, os.path.getsize(fpath) if ok else 0))
        except Exception as e:
            out["ExportNetworkData_%s" % dtype] = "ERR %s: %s" % (
                type(e).__name__, str(e)[:200])

except Exception:
    out["fatal"] = traceback.format_exc()[-1500:]
finally:
    if h is not None:
        try:
            h.release_desktop(close_desktop=True, close_projects=False)
        except Exception:
            pass

sys.stdout.write("===JSON===\n" + json.dumps(out, ensure_ascii=False, indent=1))
