"""试 GetNetworkDataSolution 系列，直接从求解器拿网络数据。"""
import json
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
    out["dv"] = dv[:120]

    # GetNetworkDataSolution 的几种签名尝试
    tries = [
        ("A", (dv, ["Setup1:Sweep"]), {}),
        ("B", (dv, "Setup1:Sweep"), {}),
        ("C", (dv, ["Setup1:Sweep"], "Y"), {}),
        ("D", (dv, ["Setup1:Sweep"], "S", ["all"]), {}),
        ("E", (["Setup1:Sweep"],), {}),
        ("F", (dv, "Setup1:Sweep", "Y"), {}),
    ]
    for tag, args, kw in tries:
        try:
            r = hfss.osolution.GetNetworkDataSolution(*args, **kw)
            out[tag] = f"OK type={type(r).__name__} repr={str(r)[:300]}"
        except Exception as e:
            out[tag] = f"ERR {type(e).__name__}: {str(e)[:180]}"

    # GetNetworkDataSolutionV2 / Definition
    for api in ("GetNetworkDataSolutionV2", "GetNetworkDataSolutionDefinition",
                "HasMatrixData"):
        try:
            r = getattr(hfss.osolution, api)(dv, ["Setup1:Sweep"]) \
                if api != "HasMatrixData" else getattr(hfss.osolution, api)()
            out[api] = f"OK {str(r)[:300]}"
        except Exception as e:
            out[api] = f"ERR {type(e).__name__}: {str(e)[:180]}"

    # 试 report 的 GetSolutionData 变体（oreportsetup）
    try:
        r = hfss.oreportsetup.GetSolutionData(
            "Setup1:Sweep", "Modal Solution Data", ["S(1,1)"], ["Freq"])
        out["oreport"] = f"OK {str(r)[:400]}"
    except Exception as e:
        out["oreport"] = f"ERR {type(e).__name__}: {str(e)[:180]}"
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
