"""用底层 oDesign.ExportNetworkData 直接导出 s10p（绕开 PyAEDT 封装）。"""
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
    out["working_dir"] = str(hfss.working_directory)
    out["design_name"] = str(hfss.design_name)

    targets = ["C:/tmp/exp/a.s10p", "C:/tmp/exp/a.S10P",
               os.path.join(str(hfss.working_directory), "a.s10p")]
    os.makedirs("C:/tmp/exp", exist_ok=True)

    # 直接调 oDesign.ExportNetworkData
    for tgt in targets:
        tag = os.path.basename(tgt)
        try:
            if os.path.exists(tgt):
                os.remove(tgt)
            r = hfss.odesign.ExportNetworkData(
                "Setup1:Sweep", [], tgt, False, 50, False)
            out[tag] = f"ret={r} exists={os.path.exists(tgt)}"
        except Exception as e:
            out[tag] = f"ERR {type(e).__name__}: {str(e)[:200]}"

    # 备选：oDesign.ExportNetworkData 的不同重载（少参数）
    for tgt in ["C:/tmp/exp/b.s10p"]:
        try:
            if os.path.exists(tgt):
                os.remove(tgt)
            r = hfss.odesign.ExportNetworkData("Setup1:Sweep", tgt)
            out["b_minimal"] = f"ret={r} exists={os.path.exists(tgt)}"
        except Exception as e:
            out["b_minimal"] = f"ERR {type(e).__name__}: {str(e)[:200]}"

    # 备选：export_results / oimport_export
    try:
        r = hfss.oimport_export.ExportNetworkData(
            "Setup1:Sweep", [], "C:/tmp/exp/c.s10p", False, 50, False)
        out["c_oimport"] = f"ret={r}"
    except Exception as e:
        out["c_oimport"] = f"ERR {type(e).__name__}: {str(e)[:200]}"

    files = []
    for root in ("C:/tmp/exp", str(hfss.working_directory)):
        try:
            for f in os.listdir(root):
                if f.lower().endswith((".s10p", ".snp", ".s2p")):
                    p = os.path.join(root, f)
                    files.append((p, os.path.getsize(p)))
        except Exception:
            pass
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
