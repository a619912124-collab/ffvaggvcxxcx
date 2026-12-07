"""直接调 osolution.ExportNetworkData 导出 Y 参数 Touchstone。"""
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

    var = hfss.available_variations.nominal_variation()
    dv = " ".join(f"{k}='{v}'" for k, v in var.items())
    out["design_variations"] = dv[:200]
    out["osolution_type"] = str(type(hfss.osolution))

    os.makedirs("C:/tmp/exp2", exist_ok=True)
    trials = [
        ("Y", "C:/tmp/exp2/y.S10P", 3),
        ("Y", "C:/tmp/exp2/y2.s10p", 3),
        ("S", "C:/tmp/exp2/s.S10P", 3),
    ]
    for dtype, tgt, fmt in trials:
        tag = f"{dtype}_{os.path.basename(tgt)}"
        try:
            if os.path.exists(tgt):
                os.remove(tgt)
            hfss.osolution.ExportNetworkData(
                dv, ["Setup1:Sweep"], fmt, tgt, ["all"],
                False, 50, dtype, -1, 0, 15, False, False, False)
            out[tag] = (f"ok exists={os.path.exists(tgt)}"
                        + (f" size={os.path.getsize(tgt)}"
                           if os.path.exists(tgt) else ""))
        except Exception as e:
            out[tag] = f"ERR {type(e).__name__}: {str(e)[:220]}"

    files = []
    for f in os.listdir("C:/tmp/exp2"):
        p = os.path.join("C:/tmp/exp2", f)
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
