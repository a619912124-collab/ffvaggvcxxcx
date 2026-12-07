"""查 PyAEDT 1.11 的端口枚举 API 与 Y 参数报告表达式。"""
import json
import sys

from ansys.aedt.core import Hfss

out = {}
hfss = Hfss(project="C:/Users/arisp/Downloads/Project1.aedt",
            design="HFSSDesign1", version="2024.2",
            new_desktop=False, non_graphical=False)
try:
    # 1) 找端口枚举相关属性
    cands = [a for a in dir(hfss) if "port" in a.lower()
             or "excitation" in a.lower() or "boundar" in a.lower()]
    out["hfss_port_attrs"] = cands

    # 2) boundaries 字典
    try:
        b = hfss.boundaries
        out["boundaries_type"] = str(type(b))
        out["boundaries_keys"] = [str(k) for k in b.keys()] if hasattr(
            b, "keys") else str(b)[:500]
        info = []
        for k in (b.keys() if hasattr(b, "keys") else []):
            try:
                o = b[k]
                info.append({"key": str(k), "type": str(getattr(o, "type", "?")),
                             "cls": type(o).__name__})
            except Exception as e:
                info.append({"key": str(k), "err": f"{type(e).__name__}: {e}"})
        out["boundaries_info"] = info
    except Exception as e:
        out["boundaries_err"] = f"{type(e).__name__}: {e}"

    # 3) excitation / port 其它入口
    for attr in ("excitations", "port_names", "get_excitation_names"):
        try:
            v = getattr(hfss, attr)
            out["attr_" + attr] = str(v() if callable(v) else v)[:400]
        except Exception as e:
            out["attr_" + attr + "_err"] = f"{type(e).__name__}: {e}"

    # 4) solution data / Y 参数表达式
    out["has_get_solution_data"] = hasattr(hfss, "get_solution_data")
    out["post_attrs"] = [a for a in dir(hfss.post)
                         if "solution" in a.lower() or "report" in a.lower()]

finally:
    try:
        hfss.release_desktop(close_desktop=False)
    except Exception:
        pass

sys.stdout.write(json.dumps(out, ensure_ascii=False, indent=1))
