"""export_table_to_file 正确签名 + export_config 兜底。"""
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
    pn = str(rep.plot_name)
    out["report"] = pn

    os.makedirs("C:/tmp/exp", exist_ok=True)
    # 1) export_table_to_file(plot_name, output_file, table_type)
    for tt in ("Marker", "Legend"):
        p = f"C:/tmp/exp/tbl_{tt}.csv"
        try:
            if os.path.exists(p):
                os.remove(p)
            r = rep.export_table_to_file(pn, p, tt)
            out[f"tbl_{tt}"] = (f"ret={r} exists={os.path.exists(p)}"
                                + (f" size={os.path.getsize(p)}"
                                   if os.path.exists(p) else ""))
            if os.path.exists(p) and os.path.getsize(p) > 0:
                with open(p, "r", errors="replace") as fh:
                    head = [next(fh, "") for _ in range(3)]
                out[f"tbl_{tt}_head"] = [h[:600] for h in head]
        except Exception as e:
            out[f"tbl_{tt}_err"] = f"{type(e).__name__}: {str(e)[:200]}"

    # 2) export_config（JSON 配置，可能含全部曲线数据）
    p = "C:/tmp/exp/rep.json"
    try:
        if os.path.exists(p):
            os.remove(p)
        r = rep.export_config(p)
        out["export_config"] = (f"ret={r} exists={os.path.exists(p)}"
                                + (f" size={os.path.getsize(p)}"
                                   if os.path.exists(p) else ""))
    except Exception as e:
        out["export_config_err"] = f"{type(e).__name__}: {str(e)[:200]}"

    # 3) jsonalize_tree
    try:
        t = rep.jsonalize_tree()
        out["tree_keys"] = [str(k) for k in t.keys()]
    except Exception as e:
        out["tree_err"] = f"{type(e).__name__}: {str(e)[:200]}"

    files = []
    for f in os.listdir("C:/tmp/exp"):
        p = os.path.join("C:/tmp/exp", f)
        files.append((f, os.path.getsize(p)))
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
