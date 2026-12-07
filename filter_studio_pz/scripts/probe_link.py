"""实测：附加到正在运行的 AEDT -> 读变量/端口/求解设置 -> 导出 .s10p（不求解）。

用法: python probe_link.py [输出 snp 路径]
"""
import json
import os
import sys
import time
import traceback

OUT = sys.argv[1] if len(sys.argv) > 1 else "C:/tmp/pz_probe.s10p"
PROJECT = "C:/Users/arisp/Downloads/Project1.aedt"
DESIGN = "HFSSDesign1"

out = {}
hfss = None
t0 = time.time()
try:
    from ansys.aedt.core import Hfss
    hfss = Hfss(project=PROJECT, design=DESIGN, version="2024.2",
                new_desktop=False, non_graphical=False)
    out["design"] = str(hfss.design_name)
    out["project"] = str(hfss.project_name)
    try:
        out["excitations"] = [str(x) for x in hfss.excitation_names]
    except Exception as e:
        out["excitations_err"] = f"{type(e).__name__}: {e}"
    try:
        out["setups"] = [{"name": str(s.name),
                          "sweeps": [str(sw.name) for sw in s.sweeps]}
                         for s in hfss.setups]
    except Exception as e:
        out["setups_err"] = f"{type(e).__name__}: {e}"
    try:
        out["solutions"] = [str(x) for x in hfss.existing_analysis_sweeps]
    except Exception as e:
        out["solutions_err"] = f"{type(e).__name__}: {e}"
    try:
        vs = hfss.variable_manager.variables
        out["variables"] = {str(k): str(getattr(v, "expression", v))
                            for k, v in vs.items()}
    except Exception as e:
        out["variables_err"] = f"{type(e).__name__}: {e}"
    out["t_attach_s"] = round(time.time() - t0, 1)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    if os.path.exists(OUT):
        os.remove(OUT)
    t1 = time.time()
    try:
        r = hfss.export_touchstone(setup="Setup1", sweep="Sweep",
                                   output_file=OUT)
        out["export_ret"] = str(r)
    except Exception as e:
        out["export_err"] = f"{type(e).__name__}: {e}"
        out["export_tb"] = traceback.format_exc()[-1200:]
    out["t_export_s"] = round(time.time() - t1, 1)

    d = os.path.dirname(OUT)
    base = os.path.splitext(os.path.basename(OUT))[0]
    cands = [os.path.join(d, f) for f in os.listdir(d)
             if f.lower().startswith(base.lower())
             and f.lower().endswith(".s10p")]
    out["candidates"] = [(c, os.path.getsize(c)) for c in cands]
    if cands:
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        from pzsyn.snp import read_snp
        f, s, ref = read_snp(cands[0])
        out["snp"] = {"nf": int(f.size), "n": int(s.shape[-1]),
                      "f_ghz": [round(float(f[0]) / 1e9, 4),
                                round(float(f[-1]) / 1e9, 4)],
                      "ref": ref}
except Exception as exc:
    out["fatal"] = f"{type(exc).__name__}: {exc}"
    out["fatal_tb"] = traceback.format_exc()[-1500:]
finally:
    if hfss is not None:
        try:
            hfss.release_desktop(close_projects=False, close_desktop=False)
        except Exception as e:
            out["release_err"] = f"{type(e).__name__}: {e}"
    out["t_total_s"] = round(time.time() - t0, 1)

sys.stdout.write("===JSON===\n")
sys.stdout.write(json.dumps(out, ensure_ascii=False, indent=1))
sys.stdout.flush()
