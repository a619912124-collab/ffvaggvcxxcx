"""用 COM 模式（settings.use_grpc_api=False）连接，验证 ExportNetworkData 可用。"""
import json
import os
import sys
import traceback

from ansys.aedt.core import Hfss
from ansys.aedt.core.generic.settings import settings

out = {}
settings.use_grpc_api = False
out["use_grpc_api"] = settings.use_grpc_api

hfss = None
try:
    # COM 模式起新会话（不能 attach 到已有的 gRPC 会话）
    hfss = Hfss(project="C:/Users/arisp/Downloads/Project1.aedt",
                design="HFSSDesign1", version="2024.2",
                new_desktop=True, non_graphical=False)
    out["connected"] = True
    out["design"] = str(hfss.design_name)

    try:
        out["has_matrix"] = str(hfss.osolution.HasMatrixData())
    except Exception as e:
        out["has_matrix_err"] = f"{type(e).__name__}: {str(e)[:150]}"

    os.makedirs("C:/tmp/exp5", exist_ok=True)
    var = hfss.available_variations.nominal_variation()
    dv = " ".join(f"{k}='{v}'" for k, v in var.items())

    for dtype in ("Y", "S"):
        tgt = f"C:/tmp/exp5/{dtype}.S10P"
        try:
            if os.path.exists(tgt):
                os.remove(tgt)
            hfss.osolution.ExportNetworkData(
                dv, ["Setup1:Sweep"], 3, tgt, ["all"],
                False, 50, dtype, -1, 0, 15, False, False, False)
            out[f"export_{dtype}"] = (
                f"ok exists={os.path.exists(tgt)}"
                + (f" size={os.path.getsize(tgt)}"
                   if os.path.exists(tgt) else ""))
        except Exception as e:
            out[f"export_{dtype}"] = (f"ERR {type(e).__name__}: "
                                      f"{str(e)[:200]}")

    # 同时验证 get_solution_data
    try:
        import numpy as np
        sd = hfss.post.get_solution_data(
            expressions="Y(3,3)", setup_sweep_name="Setup1 : Sweep",
            report_category="Modal Solution Data")
        if sd is None or sd is False:
            out["y33"] = "None"
        else:
            f = np.array(sd.primary_sweep_values, float)
            v = np.array(sd.data_real("Y(3,3)"), float) + \
                1j * np.array(sd.data_imag("Y(3,3)"), float)
            out["y33"] = {"n": int(f.size),
                          "f_ghz": [round(float(f[0]) / 1e9, 4),
                                    round(float(f[-1]) / 1e9, 4)],
                          "v0": [float(np.real(v[0])), float(np.imag(v[0]))],
                          "abs_max": float(np.max(np.abs(v)))}
    except Exception as e:
        out["y33"] = f"ERR {type(e).__name__}: {str(e)[:200]}"

    out["files"] = [(f, os.path.getsize(os.path.join("C:/tmp/exp5", f)))
                    for f in os.listdir("C:/tmp/exp5")]
except Exception as exc:
    out["fatal"] = f"{type(exc).__name__}: {exc}"
    out["fatal_tb"] = traceback.format_exc()[-1500:]
finally:
    if hfss is not None:
        try:
            hfss.release_desktop(close_desktop=True)
        except Exception:
            pass

sys.stdout.write("===JSON===\n")
sys.stdout.write(json.dumps(out, ensure_ascii=False, indent=1))
sys.stdout.flush()
