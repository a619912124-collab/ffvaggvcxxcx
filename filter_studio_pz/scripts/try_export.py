"""试各种导出 s10p 的方式，找出能用的那条。"""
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

    try:
        out["existing_sweeps"] = [str(x) for x in hfss.existing_analysis_sweeps]
    except Exception as e:
        out["existing_sweeps_err"] = f"{type(e).__name__}: {e}"
    try:
        out["nominal_sweep"] = str(hfss.nominal_sweep)
    except Exception as e:
        out["nominal_sweep_err"] = f"{type(e).__name__}: {e}"
    try:
        out["excitation_names"] = [str(x) for x in hfss.excitation_names]
    except Exception as e:
        out["excitation_names_err"] = f"{type(e).__name__}: {e}"
    try:
        out["port_list"] = [str(x) for x in hfss.port_list]
    except Exception as e:
        out["port_list_err"] = f"{type(e).__name__}: {e}"

    os.makedirs("C:/tmp/exp", exist_ok=True)
    trials = [
        ("A_setup_only", dict(setup="Setup1")),
        ("B_no_args", dict()),
        ("C_sweep_Sweep", dict(setup="Setup1", sweep="Sweep")),
        ("D_outfile", dict(setup="Setup1", sweep="Sweep",
                           output_file="C:/tmp/exp/t1.s10p")),
    ]
    for tag, kw in trials:
        try:
            r = hfss.export_touchstone(**kw)
            out[tag] = str(r)
        except Exception as e:
            out[tag] = f"ERR {type(e).__name__}: {str(e)[:120]}"

    # 列出落盘文件
    files = []
    for root in ("C:/tmp/exp", str(hfss.working_directory)):
        try:
            for f in os.listdir(root):
                if f.lower().endswith((".s10p", ".snp", ".s2p")):
                    p = os.path.join(root, f)
                    files.append((p, os.path.getsize(p),
                                  int(os.path.getmtime(p))))
        except Exception:
            pass
    out["files"] = files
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
