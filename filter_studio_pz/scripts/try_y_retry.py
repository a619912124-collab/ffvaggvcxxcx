"""带重试地读 Y 参数，定位 AttributeError 的真因。"""
import json
import sys
import time
import traceback

import numpy as np
from ansys.aedt.core import Hfss

out = {}
hfss = None
try:
    hfss = Hfss(project="C:/Users/arisp/Downloads/Project1.aedt",
                design="HFSSDesign1", version="2024.2",
                new_desktop=False, non_graphical=False)

    # 单个表达式，先看完整 traceback
    for expr in ("Y(3,3)", "S(3,3)", "S(1,1)"):
        for attempt in range(3):
            try:
                sd = hfss.post.get_solution_data(
                    expressions=expr, setup_sweep_name="Setup1 : Sweep",
                    report_category="Modal Solution Data")
                if sd is None or sd is False:
                    out[expr] = f"None/False (try {attempt})"
                else:
                    f = np.array(sd.primary_sweep_values, float)
                    v = np.array(sd.data_real(expr), float) + \
                        1j * np.array(sd.data_imag(expr), float)
                    out[expr] = {"try": attempt, "n": int(f.size),
                                 "f_ghz": [round(float(f[0]) / 1e9, 4),
                                           round(float(f[-1]) / 1e9, 4)],
                                 "v0": [float(np.real(v[0])),
                                        float(np.imag(v[0]))],
                                 "abs_max": float(np.max(np.abs(v)))}
                break
            except Exception as e:
                out[f"{expr}_try{attempt}"] = (
                    f"{type(e).__name__}: {str(e)[:200]}")
                out[f"{expr}_try{attempt}_tb"] = traceback.format_exc()[-900:]
                time.sleep(2.0)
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
