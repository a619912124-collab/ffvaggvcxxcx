"""导出 .s10p 并验证 snp 读取器。

用法: python export_snp.py [输出路径]
"""
import json
import os
import sys
import time
import traceback

import numpy as np
from ansys.aedt.core import Hfss

OUT = sys.argv[1] if len(sys.argv) > 1 else "C:/tmp/y_base.s10p"
out = {}
hfss = None
t0 = time.time()
try:
    hfss = Hfss(project="C:/Users/arisp/Downloads/Project1.aedt",
                design="HFSSDesign1", version="2024.2",
                new_desktop=False, non_graphical=False)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    if os.path.exists(OUT):
        os.remove(OUT)

    # export_touchstone 对 N 端口会自己补 .sNp 后缀
    try:
        r = hfss.export_touchstone(setup="Setup1", sweep="Sweep",
                                   output_file=OUT)
        out["export_ret"] = str(r)
    except Exception as e:
        out["export_err"] = f"{type(e).__name__}: {e}"
        out["export_tb"] = traceback.format_exc()[-800:]

    # 找到实际落盘的文件（可能自己改了后缀）
    d = os.path.dirname(OUT)
    base = os.path.splitext(os.path.basename(OUT))[0]
    cands = [os.path.join(d, f) for f in os.listdir(d)
             if f.startswith(base) and f.lower().endswith((".s10p", ".snp"))]
    out["candidates"] = [(c, os.path.getsize(c)) for c in cands]
    out["t_export_s"] = round(time.time() - t0, 1)

    if cands:
        f, s, ref = None, None, None
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        from pzsyn.snp import read_snp, s_to_y, normalize_admittance
        f, s, ref = read_snp(cands[0])
        out["snp"] = {"nf": int(f.size), "n": int(s.shape[-1]),
                      "f_ghz": [round(float(f[0]) / 1e9, 4),
                                round(float(f[-1]) / 1e9, 4)],
                      "ref_z0": ref,
                      "s_shape": list(s.shape)}
        # 对称性 & 无源性
        out["snp"]["asym_max"] = float(np.max(np.abs(s - np.swapaxes(s, 1, 2))))
        sv = np.linalg.svd(s, compute_uv=False)
        out["snp"]["sigma_max"] = float(np.max(sv))
        out["snp"]["sigma_min"] = float(np.min(sv))
        # 端口 1<->2 的传输（外部响应）
        k = int(np.argmax(np.abs(s[:, 0, 1])))
        out["snp"]["s21_peak"] = [round(float(f[k]) / 1e9, 4),
                                  round(float(np.abs(s[k, 0, 1])), 4)]
        np.savez(OUT.replace(".s10p", ".npz"), f_hz=f, s=s)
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
