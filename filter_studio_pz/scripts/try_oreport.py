"""用 oreportsetup.ExportToFile / GetSolutionDataPerVariation 拿 10x10 S 参数。"""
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
    os.makedirs("C:/tmp/exp4", exist_ok=True)

    exprs = [f"S({i},{k})" for i in range(1, 11) for k in range(i, 11)]

    # 1) GetSolutionDataPerVariation
    for tag, args in (
        ("g1", ("Modal Solution Data", "Setup1:Sweep", exprs)),
        ("g2", ("Modal Solution Data", "Setup1 : Sweep", exprs)),
        ("g3", ("Modal Solution Data", "Setup1:Sweep", ["S(1,1)"])),
    ):
        try:
            r = hfss.oreportsetup.GetSolutionDataPerVariation(*args)
            out[tag] = f"OK type={type(r).__name__} repr={str(r)[:400]}"
        except Exception as e:
            out[tag] = f"ERR {type(e).__name__}: {str(e)[:200]}"

    # 2) 建报告后 ExportToFile（oreportsetup 原生）
    rep = hfss.post.create_report(
        expressions=exprs, setup_sweep_name="Setup1 : Sweep",
        report_category="Modal Solution Data", plot_type="Rectangular Plot")
    pn = str(rep.plot_name)
    out["report"] = pn

    for tag, fn in (
        ("etf_csv", lambda p: hfss.oreportsetup.ExportToFile(pn, p, 0)),
        ("etf_tab", lambda p: hfss.oreportsetup.ExportToFile(pn, p, 1)),
        ("tbl", lambda p: hfss.oreportsetup.ExportTableToFile(pn, p, 0)),
        ("rptdata", lambda p: hfss.oreportsetup.ExportReportDataToFile(pn, p)),
    ):
        p = f"C:/tmp/exp4/{tag}.txt"
        try:
            if os.path.exists(p):
                os.remove(p)
            r = fn(p)
            sz = os.path.getsize(p) if os.path.exists(p) else -1
            out[tag] = f"ret={r} exists={os.path.exists(p)} size={sz}"
            if sz > 0:
                with open(p, "r", errors="replace") as fh:
                    out[tag + "_head"] = [next(fh, "")[:500] for _ in range(3)]
        except Exception as e:
            out[tag] = f"ERR {type(e).__name__}: {str(e)[:200]}"

    # 3) GetReportData（报告数据模型）
    try:
        r = hfss.oreportsetup.GetReportData(pn)
        out["GetReportData"] = f"OK {str(r)[:400]}"
    except Exception as e:
        out["GetReportData"] = f"ERR {type(e).__name__}: {str(e)[:200]}"

    out["files"] = [(f, os.path.getsize(os.path.join("C:/tmp/exp4", f)))
                    for f in os.listdir("C:/tmp/exp4")]
except Exception as exc:
    out["fatal"] = f"{type(exc).__name__}: {exc}"
    out["fatal_tb"] = traceback.format_exc()[-1200:]
finally:
    if hfss is not None:
        try:
            hfss.release_desktop(close_desktop=False)
        except Exception:
            pass

sys.stdout.write("===JSON===\n")
sys.stdout.write(json.dumps(out, ensure_ascii=False, indent=1))
sys.stdout.flush()
