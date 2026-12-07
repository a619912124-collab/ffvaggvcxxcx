"""用 report -> CSV 导出 10x10 S 参数全矩阵。"""
import json
import os
import sys
import traceback

from ansys.aedt.core import Hfss

out = {}
hfss = None
try:
    hfss = Hfss(project="C:/Users/arisp/Downloads/Project1.aedt",
                design="HFSSDesign1", version="2024.2",
                new_desktop=False, non_graphical=False)
    os.makedirs("C:/tmp/exp", exist_ok=True)

    exprs = [f"S({i},{k})" for i in range(1, 11) for k in range(i, 11)]
    out["n_expr"] = len(exprs)

    # 建一个报告：一次给全部表达式
    try:
        rep = hfss.post.create_report(
            expressions=exprs, setup_sweep_name="Setup1 : Sweep",
            report_category="Modal Solution Data", plot_type="Rectangular Plot")
        out["create_report"] = str(rep)
    except Exception as e:
        out["create_report_err"] = f"{type(e).__name__}: {str(e)[:300]}"
        out["create_report_tb"] = traceback.format_exc()[-800:]

    # 导出 CSV
    csv = "C:/tmp/exp/s_all.csv"
    try:
        if os.path.exists(csv):
            os.remove(csv)
        r = hfss.post.export_report_to_csv("C:/tmp/exp", "s_all")
        out["export_csv"] = str(r)
    except Exception as e:
        out["export_csv_err"] = f"{type(e).__name__}: {str(e)[:300]}"

    # 试 get_solution_data 一次给全部表达式
    try:
        sd = hfss.post.get_solution_data(
            expressions=exprs, setup_sweep_name="Setup1 : Sweep",
            report_category="Modal Solution Data")
        out["sd"] = str(type(sd))
        if sd and sd is not False:
            out["sd_exprs"] = [str(x) for x in sd.expressions][:5]
            out["sd_n"] = int(len(sd.primary_sweep_values))
            out["sd_f"] = [float(sd.primary_sweep_values[0]),
                           float(sd.primary_sweep_values[-1])]
            # 试着取复数
            for meth in ("data_real", "data_imag", "get_expression_data"):
                out["sd_has_" + meth] = hasattr(sd, meth)
    except Exception as e:
        out["sd_err"] = f"{type(e).__name__}: {str(e)[:300]}"
        out["sd_tb"] = traceback.format_exc()[-800:]

    files = []
    for root in ("C:/tmp/exp", str(hfss.working_directory)):
        try:
            for f in os.listdir(root):
                if f.lower().endswith((".csv", ".s10p", ".snp")):
                    p = os.path.join(root, f)
                    files.append((p, os.path.getsize(p)))
        except Exception:
            pass
    out["files"] = files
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
