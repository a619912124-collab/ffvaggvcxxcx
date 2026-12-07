"""用 create_report 建报告后，读报告里的曲线数据。"""
import json
import sys
import traceback

import numpy as np
from ansys.aedt.core import Hfss

out = {}
hfss = None
try:
    hfss = Hfss(project="C:/Users/arisp/Downloads/Project1.aedt",
                design="HFSSDesign1", version="2024.2",
                new_desktop=False, non_graphical=False)

    exprs = [f"S({i},{k})" for i in range(1, 11) for k in range(i, 11)]
    rep = hfss.post.create_report(
        expressions=exprs, setup_sweep_name="Setup1 : Sweep",
        report_category="Modal Solution Data", plot_type="Rectangular Plot")
    out["report"] = str(rep)
    out["report_attrs"] = [a for a in dir(rep)
                           if not a.startswith("_")][:60]

    # 报告对象的曲线
    try:
        plots = rep.get_all_report_quantities() if hasattr(
            rep, "get_all_report_quantities") else None
        out["plot_quantities"] = str(plots)[:400]
    except Exception as e:
        out["plot_quantities_err"] = f"{type(e).__name__}: {e}"

    # SolutionData 入口
    try:
        out["available_report_names"] = [str(x) for x in
                                         hfss.post.all_report_names]
    except Exception as e:
        out["report_names_err"] = f"{type(e).__name__}: {e}"

    # get_solution_data_per_variation
    try:
        sd = hfss.post.get_solution_data_per_variation(
            "Modal Solution Data", "Setup1 : Sweep", expressions="S(3,3)")
        out["per_var"] = str(type(sd))
        if isinstance(sd, dict):
            out["per_var_keys"] = [str(k) for k in sd.keys()][:5]
    except Exception as e:
        out["per_var_err"] = f"{type(e).__name__}: {str(e)[:200]}"

    # plot 的 trace 数据
    try:
        traces = getattr(rep, "trace_list", None) or []
        out["n_traces"] = len(traces)
        if traces:
            t0 = traces[0]
            out["trace0"] = str(t0)
            out["trace0_attrs"] = [a for a in dir(t0)
                                   if not a.startswith("_")][:50]
    except Exception as e:
        out["trace_err"] = f"{type(e).__name__}: {e}"
except Exception as exc:
    out["fatal"] = f"{type(exc).__name__}: {exc}"
    out["fatal_tb"] = traceback.format_exc()[-1500:]
finally:
    if hfss is not None:
        try:
            hfss.release_desktop(close_desktop=False)
        except Exception:
            pass

sys.stdout.write("===JSON===\n")
sys.stdout.write(json.dumps(out, ensure_ascii=False, indent=1))
sys.stdout.flush()
