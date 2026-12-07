# -*- coding: utf-8 -*-
"""侦察 Project1 的边界（端口）属性：确认 lumped 端口的 R/X 键名与当前值。

用法（独立进程跑，PyAEDT 会握住 GIL）：
    python scripts/probe_setup.py inspect
"""
import os
import sys

PROJECT = "C:/Users/arisp/Downloads/Project1.aedt"
PROBE_PROJECT = "C:/Users/arisp/Downloads/Project1_probe.aedt"
DESIGN = "HFSSDesign1"
VERSION = "2024.2"

PROBE_VAR = "probe_z"
PROBE_Z = "1e6ohm"          # 探针端接：≈开路，端口只剩 sheet 电容弱耦合
PROBE_PORTS = ["3", "4", "5", "6", "7", "8", "9", "10"]


def _native_change(od, prop_server, prop_name, value):
    """oDesign.ChangeProperty：改 boundary 属性 / 建局部变量的原生通道。"""
    od.ChangeProperty(
        [
            "NAME:AllTabs",
            [
                "NAME:BaseElementTab",
                ["NAME:PropServers", prop_server],
                ["NAME:ChangedProps",
                 ["NAME:" + prop_name, "Value:=", value]],
            ],
        ])


def probeize():
    """把 LP3-10 的端接换成设计变量 probe_z（≈开路、无电阻负载）。

    按用户要求：直接改原工程 Project1，不另存副本。
    """
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from filtersyn.hfss.automation import HFSSDriver

    driver = HFSSDriver(project=PROJECT, design=DESIGN, version=VERSION)
    ok, msg = driver.connect(new_session=False)
    print("connect:", ok, msg)
    if not ok:
        return 1
    try:
        hfss = driver._hfss
        od = hfss.odesign
        print("target:", hfss.project_name, "/", hfss.design_name)
        # 1) 新建（或改）局部变量 probe_z —— PyAEDT 对象 API
        try:
            hfss[PROBE_VAR] = PROBE_Z
            print("variable:", PROBE_VAR, "=", PROBE_Z)
        except Exception as exc:                                  # noqa: BLE001
            print("variable FAILED:", type(exc).__name__, exc)
            return 1
        # 3) 8 个 lumped 端口 Impedance -> probe_z
        #    注意：不能用 PyAEDT 的 b.update()——它会按重构参数调
        #    EditLumpedPort，积分线被写成零长度而被 AEDT 拒绝。
        #    只用原生 ChangeProperty 改 Impedance 单属性。
        changed = []
        for b in (hfss.boundaries or []):
            btype = str(getattr(b, "type", ""))
            bname = (b.props or {}).get("Name") or getattr(b, "name", "")
            if btype != "Lumped Port" or str(bname) not in PROBE_PORTS:
                continue
            try:
                # oDesign.ChangeProperty + PropServer "BoundarySetup:<名>"
                # —— gRPC 包装的 boundary 模块对象没有该方法，但 oDesign 有
                od.ChangeProperty(
                    [
                        "NAME:AllTabs",
                        [
                            "NAME:BaseElementTab",
                            ["NAME:PropServers", "BoundarySetup:" + str(bname)],
                            ["NAME:ChangedProps",
                             ["NAME:Impedance", "Value:=", PROBE_VAR]],
                        ],
                    ])
                changed.append(str(bname))
            except Exception as exc:                              # noqa: BLE001
                print("port", bname, "FAILED:", type(exc).__name__, str(exc)[:200])
        print("ports probeized:", changed)
        hfss.save_project()
        # 回读确认（避免触碰可能已失效的 boundary 对象，走 props 快照）
        for b in (hfss.boundaries or []):
            try:
                p = b.props or {}
            except Exception:                                     # noqa: BLE001
                continue
            if str(getattr(b, "type", "")) == "Lumped Port":
                print("verify", p.get("Name"), "Impedance =", p.get("Impedance"))
    finally:
        driver.disconnect(close_desktop=False)
    return 0


def main():
    action = sys.argv[1] if len(sys.argv) > 1 else "inspect"
    if action == "inspect":
        return inspect()
    if action == "probeize":
        return probeize()
    print("unknown action:", action)
    return 2


def inspect():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from filtersyn.hfss.automation import HFSSDriver

    driver = HFSSDriver(project=PROJECT, design=DESIGN, version=VERSION)
    ok, msg = driver.connect(new_session=False)
    print("connect:", ok, msg)
    if not ok:
        return 1
    try:
        hfss = driver._hfss
        print("project:", hfss.project_name, "design:", hfss.design_name)
        print("---- boundaries ----")
        for b in (hfss.boundaries or []):
            print("NAME:", b.name, "| TYPE:", b.type)
            for k, v in (b.props or {}).items():
                print("    ", k, "=", v)
            print()
        print("---- variables ----")
        for name, val in (driver.get_variables() or {}).items():
            print("   ", name, "=", val)
    finally:
        driver.disconnect(close_desktop=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
