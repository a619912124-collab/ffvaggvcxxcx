"""跑一次 Setup1 : Sweep，然后读全部 10x10 Y 参数并存成 npz。

用法: python run_once.py [输出 npz 路径]
"""
import json
import sys
import time
import traceback

import numpy as np
from ansys.aedt.core import Hfss

OUT = sys.argv[1] if len(sys.argv) > 1 else "C:/tmp/y_base.npz"
NP = 10

out = {}
hfss = None
t0 = time.time()
try:
    hfss = Hfss(project="C:/Users/arisp/Downloads/Project1.aedt",
                design="HFSSDesign1", version="2024.2",
                new_desktop=False, non_graphical=False)
    out["connected"] = True

    # ---- 求解 ---------------------------------------------------------
    try:
        ok = hfss.analyze_setup("Setup1")
        out["analyze"] = str(ok)
    except Exception as e:
        out["analyze_err"] = f"{type(e).__name__}: {e}"
    out["t_analyze_s"] = round(time.time() - t0, 1)

    # ---- 读 Y ---------------------------------------------------------
    freqs = None
    Y = np.zeros((0, NP, NP), complex)
    missing = []
    for i in range(1, NP + 1):
        for k in range(1, NP + 1):
            expr = f"Y({i},{k})"
            try:
                sd = hfss.post.get_solution_data(
                    expressions=expr, setup_sweep_name="Setup1 : Sweep",
                    report_category="Modal Solution Data")
                if sd is None or sd is False:
                    missing.append(expr)
                    continue
                f = np.array(sd.primary_sweep_values, float)
                v = np.array(sd.data_real(expr), float) + \
                    1j * np.array(sd.data_imag(expr), float)
                if freqs is None:
                    freqs = f
                    Y = np.zeros((f.size, NP, NP), complex)
                elif f.size != freqs.size:
                    missing.append(expr + "(size)")
                    continue
                Y[:, i - 1, k - 1] = v
            except Exception as e:
                missing.append(f"{expr}: {type(e).__name__}")
    out["missing"] = missing
    if freqs is not None:
        out["n_freq"] = int(freqs.size)
        out["f_ghz"] = [round(float(freqs[0]) / 1e9, 4),
                        round(float(freqs[-1]) / 1e9, 4)]
        np.savez(OUT, f_hz=freqs, y=Y)
        out["saved"] = OUT
        out["y_abs_max"] = float(np.max(np.abs(Y)))
        out["y_diag_0"] = [float(np.real(Y[0, 0, 0])),
                           float(np.imag(Y[0, 0, 0]))]
        out["y_diag_2"] = [float(np.real(Y[0, 2, 2])),
                           float(np.imag(Y[0, 2, 2]))]
except Exception as exc:
    out["fatal"] = f"{type(exc).__name__}: {exc}"
    out["fatal_tb"] = traceback.format_exc()[-1500:]
finally:
    if hfss is not None:
        try:
            hfss.release_desktop(close_desktop=False)
        except Exception:
            pass
    out["t_total_s"] = round(time.time() - t0, 1)

sys.stdout.write("===JSON===\n")
sys.stdout.write(json.dumps(out, ensure_ascii=False, indent=1))
sys.stdout.flush()
