"""探测当前 AEDT 会话：工程 / design / 变量 / 端口 / setup。"""
import json
import sys

from ansys.aedt.core import Hfss

out = {}
try:
    hfss = Hfss(project="C:/Users/arisp/Downloads/Project1.aedt",
                design="HFSSDesign1", version="2024.2",
                new_desktop=False, non_graphical=False)
    out["connected"] = True
    out["design"] = hfss.design_name
    out["project"] = hfss.project_name
    out["project_path"] = str(getattr(hfss, "project_path", ""))

    # 变量
    try:
        v = hfss.variable_manager.variables
        out["variables"] = {k: str(getattr(x, "expression", x))
                            for k, x in v.items()}
    except Exception as e:
        out["variables_err"] = f"{type(e).__name__}: {e}"

    # 端口
    try:
        out["lumped"] = [str(n) for n in hfss.lumped_port_names]
    except Exception as e:
        out["lumped_err"] = f"{type(e).__name__}: {e}"
    try:
        out["wave"] = [str(n) for n in hfss.wave_port_names]
    except Exception as e:
        out["wave_err"] = f"{type(e).__name__}: {e}"

    # setups / sweeps
    try:
        out["setups"] = []
        for s in hfss.setups:
            sw = []
            try:
                sw = [str(x.name) for x in s.sweeps]
            except Exception:
                pass
            out["setups"].append({"name": str(s.name), "sweeps": sw,
                                  "solution_freq": str(
                                      getattr(s, "props", {}).get(
                                          "SolutionFrequency", "?"))})
    except Exception as e:
        out["setups_err"] = f"{type(e).__name__}: {e}"

    # 端口阻抗 / 特征阻抗
    try:
        out["boundaries"] = []
        for name in list(hfss.lumped_port_names) + list(
                hfss.wave_port_names):
            try:
                b = hfss.boundaries[name]
                out["boundaries"].append({
                    "name": str(name),
                    "type": str(getattr(b, "type", "?")),
                    "props": {k: str(v) for k, v in
                              (getattr(b, "props", {}) or {}).items()
                              if k in ("Impedance", "CharImp", "DoDeembed",
                                       "PortType")},
                })
            except Exception as e:
                out["boundaries"].append({"name": str(name),
                                          "err": f"{type(e).__name__}: {e}"})
    except Exception as e:
        out["boundaries_err"] = f"{type(e).__name__}: {e}"

except Exception as exc:
    out["connected"] = False
    out["error"] = f"{type(exc).__name__}: {exc}"

sys.stdout.write(json.dumps(out, ensure_ascii=False, indent=1))
