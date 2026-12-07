"""排查 ExportNetworkData：检查 DesignVariations 字符串、excitation、solutions。"""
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
    out["nominal_keys"] = [str(k) for k in var.keys()]
    out["nominal_raw"] = {str(k): str(v) for k, v in var.items()}
    # PyAEDT 拼的字符串里带引号，检查格式
    dv = " ".join(f"{k}='{v}'" for k, v in var.items())
    out["dv_len"] = len(dv)
    out["dv_full"] = dv

    # 空 DesignVariations（名义变体不需要声明）
    for tag, dv_try in (("empty", ""), ("quoted", dv)):
        try:
            r = hfss.osolution.ExportNetworkData(
                dv_try, ["Setup1:Sweep"], 3, f"C:/tmp/exp2/z_{tag}.S10P",
                ["all"], False, 50, "S", -1, 0, 15, False, False, False)
            out[f"try_{tag}"] = f"ok ret={r}"
        except Exception as e:
            out[f"try_{tag}"] = f"ERR {type(e).__name__}: {str(e)[:200]}"

    # 逐参数定位：先试最少参数的重载
    try:
        r = hfss.osolution.ExportNetworkData(["Setup1:Sweep"],
                                             "C:/tmp/exp2/m.S10P")
        out["minimal"] = f"ok ret={r}"
    except Exception as e:
        out["minimal"] = f"ERR {type(e).__name__}: {str(e)[:200]}"

    # GetSetups / GetSolutionNames 探测会话健康
    for api in ("GetSetups", "GetSolutionNames"):
        try:
            r = getattr(hfss.osolution, api)()
            out["api_" + api] = str(r)[:200]
        except Exception as e:
            out["api_" + api] = f"ERR {type(e).__name__}: {str(e)[:150]}"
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
