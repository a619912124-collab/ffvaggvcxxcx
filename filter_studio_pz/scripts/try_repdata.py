"""报告对象自带的 get_solution_data / export_table_to_file 读 S 全矩阵。"""
import json
import os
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
    out["report"] = str(rep.plot_name)

    # 1) 报告对象自己的 get_solution_data
    try:
        sd = rep.get_solution_data()
        out["rep_sd"] = str(type(sd))
        if sd is not None and sd is not False:
            f = np.array(sd.primary_sweep_values, float)
            out["rep_sd_n"] = int(f.size)
            out["rep_sd_f_ghz"] = [round(float(f[0]) / 1e9, 4),
                                   round(float(f[-1]) / 1e9, 4)]
            out["rep_sd_exprs"] = [str(x) for x in sd.expressions][:8]
            out["rep_sd_n_exprs"] = len(sd.expressions)
            for e in ("S(1,1)", "S(3,3)", "S(1,2)"):
                if e in sd.expressions:
                    v = np.array(sd.data_real(e), float) + \
                        1j * np.array(sd.data_imag(e), float)
                    out["rep_sd_" + e] = [float(np.real(v[0])),
                                          float(np.imag(v[0])),
                                          float(np.max(np.abs(v)))]
    except Exception as e:
        out["rep_sd_err"] = f"{type(e).__name__}: {str(e)[:200]}"
        out["rep_sd_tb"] = traceback.format_exc()[-700:]

    # 2) export_table_to_file
    os.makedirs("C:/tmp/exp", exist_ok=True)
    try:
        p = "C:/tmp/exp/table.csv"
        if os.path.exists(p):
            os.remove(p)
        r = rep.export_table_to_file(p)
        out["export_table"] = f"ret={r} exists={os.path.exists(p)}"
        if os.path.exists(p):
            out["table_size"] = os.path.getsize(p)
            with open(p, "r", errors="replace") as fh:
                head = [next(fh, "") for _ in range(4)]
            out["table_head"] = [h[:400] for h in head]
    except Exception as e:
        out["export_table_err"] = f"{type(e).__name__}: {str(e)[:200]}"

    # 3) 报告对象 get_expression_data_all_curves
    try:
        d = rep.get_expression_data_all_curves()
        out["all_curves"] = str(type(d))
        out["all_curves_repr"] = str(d)[:400]
    except Exception as e:
        out["all_curves_err"] = f"{type(e).__name__}: {str(e)[:200]}"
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
