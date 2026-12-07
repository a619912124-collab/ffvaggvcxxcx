"""枚举 setup_sweep_name / report_category 的可行组合，找出能读出数据的那个。"""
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
        out["report_types"] = [str(t) for t in
                               hfss.post.available_report_types]
    except Exception as e:
        out["report_types_err"] = f"{type(e).__name__}: {e}"
    try:
        out["solutions_modal"] = [str(s) for s in
                                  hfss.post.available_report_solutions(
                                      "Modal Solution Data")]
    except Exception as e:
        out["solutions_modal_err"] = f"{type(e).__name__}: {e}"

    # 关键：context 参数 —— 端口激励上下文
    combos = []
    for ssn in ("Setup1 : Sweep", "Setup1:Sweep", "Setup1 : LastAdaptive"):
        for ctx in (None, "1:1", "3:1", {"Context": "1:1"}):
            combos.append((ssn, ctx))

    for ssn, ctx in combos:
        tag = f"{ssn}|{ctx}"
        try:
            kw = dict(expressions="S(3,3)", setup_sweep_name=ssn,
                      report_category="Modal Solution Data")
            if ctx is not None:
                kw["context"] = ctx
            sd = hfss.post.get_solution_data(**kw)
            if sd is None or sd is False:
                out[tag] = "None"
                continue
            f = np.array(sd.primary_sweep_values, float)
            v = np.array(sd.data_real("S(3,3)"), float) + \
                1j * np.array(sd.data_imag("S(3,3)"), float)
            out[tag] = {"n": int(f.size),
                        "f_ghz": [round(float(f[0]) / 1e9, 4),
                                  round(float(f[-1]) / 1e9, 4)],
                        "abs_max": float(np.max(np.abs(v)))}
        except Exception as e:
            out[tag] = f"ERR {type(e).__name__}: {str(e)[:150]}"
finally:
    if hfss is not None:
        try:
            hfss.release_desktop(close_desktop=False)
        except Exception:
            pass

sys.stdout.write("===JSON===\n")
sys.stdout.write(json.dumps(out, ensure_ascii=False, indent=1))
sys.stdout.flush()
