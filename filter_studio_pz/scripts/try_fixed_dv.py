"""用原始 DesignVariations 字符串（probe_z 用 HFSS 内部原样）导出。"""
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
    os.makedirs("C:/tmp/exp3", exist_ok=True)

    var = hfss.available_variations.nominal_variation()
    # 关键：probe_z 用 1000000ohm（HFSS 内部写法），不是 1000000.0ohm
    dv = " ".join(f"{k}='{v}'" for k, v in var.items())
    dv_fixed = dv.replace("1000000.0ohm", "1000000ohm")
    out["dv_fixed"] = dv_fixed

    for tag, d in (("fixed", dv_fixed), ("empty", "")):
        for dtype in ("Y", "S"):
            tgt = f"C:/tmp/exp3/{dtype}_{tag}.S10P"
            try:
                if os.path.exists(tgt):
                    os.remove(tgt)
                hfss.osolution.ExportNetworkData(
                    d, ["Setup1:Sweep"], 3, tgt, ["all"],
                    False, 50, dtype, -1, 0, 15, False, False, False)
                out[f"{dtype}_{tag}"] = (
                    f"ok exists={os.path.exists(tgt)}"
                    + (f" size={os.path.getsize(tgt)}"
                       if os.path.exists(tgt) else ""))
            except Exception as e:
                out[f"{dtype}_{tag}"] = (f"ERR {type(e).__name__}: "
                                         f"{str(e)[:160]}")

    files = [(f, os.path.getsize(os.path.join("C:/tmp/exp3", f)))
             for f in os.listdir("C:/tmp/exp3")]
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
