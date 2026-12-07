"""验证能否从 HFSS 读出 10 端口 Y 参数（用现有结果，不重算）。"""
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

    try:
        out["solutions"] = [str(s) for s in
                            hfss.post.available_report_solutions("Modal Solution Data")]
    except Exception as e:
        out["solutions_err"] = f"{type(e).__name__}: {e}"

    try:
        out["quantities"] = [str(q) for q in
                             hfss.post.available_report_quantities(
                                 "Modal Solution Data", "Setup1 : Sweep")]
    except Exception as e:
        out["quantities_err"] = f"{type(e).__name__}: {e}"

    for expr in ("Y(1,1)", "Y(3,3)", "Y(3,4)", "Y(1,3)", "S(1,1)", "S(1,2)"):
        try:
            sd = hfss.post.get_solution_data(
                expressions=expr, setup_sweep_name="Setup1 : Sweep",
                report_category="Modal Solution Data")
            if sd is None or sd is False:
                out[expr] = "None/False"
                continue
            f = np.array(sd.primary_sweep_values, float)
            v = np.array(sd.data_real(expr), float) + \
                1j * np.array(sd.data_imag(expr), float)
            out[expr] = {"n": int(f.size),
                         "f_ghz": [round(float(f[0]) / 1e9, 4),
                                   round(float(f[-1]) / 1e9, 4)],
                         "v0": [float(np.real(v[0])), float(np.imag(v[0]))],
                         "abs_max": float(np.max(np.abs(v)))}
        except Exception as e:
            out[expr] = f"ERR {type(e).__name__}: {e}"
            out[expr + "_tb"] = traceback.format_exc()[-600:]
except Exception as exc:
    out["fatal"] = f"{type(exc).__name__}: {exc}"
    out["fatal_tb"] = traceback.format_exc()[-1200:]
finally:
    if hfss is not None:
        try:
            hfss.release_desktop(close_desktop=False)
        except Exception:
            pass

sys.stdout.write(json.dumps(out, ensure_ascii=False, indent=1))
sys.stdout.flush()
