"""子进程：跑**一次** AEDT 交互（read / write / solve / export）。

为什么必须开子进程
------------------
AEDT 的 COM/gRPC 调用会挂：求解期间弹出的模态错误框、永远不返回的求解器。
放在 Web 服务进程里，整个 PZ Studio 就跟着冻住（v3 踩过）。子进程持有这个
危险调用，父进程可以从外面 ``taskkill /F /T`` 掉它。

另外 v3 实测：**父进程的 COM grip 会变陈旧** —— ``GetVariables`` 开始抛
"AEDT API Error"、绑定表莫名其妙清空，而同一设计上一个**新开的**子进程
连接仍然读得好好的。所以 PZ Studio 规定：**所有** AEDG 交互都走这里，
父进程（``pzsyn/hfss_session.py``）从不持有 grip。

协议
----
``python -m pzsyn.sim_worker <cfg.json>``，stdout 打**一行** JSON 后退出：
    0 = 成功，1 = 连接/求解失败，2 = 用法错误。
PyAEDT 自己的日志走 stderr，stdout 保持干净好解析。

动作
----
* ``read``   读变量表 + setup/sweep + 已有解 + 端口名（不求解）
* ``write``  只写变量（恢复探测前的几何 / 落地最终几何）
* ``solve``  写变量 → 求解 → 导出 snp → 校验是本轮产物
* ``export`` 只导出（复用已有仿真结果，不求解）

本模块只 import ``pzsyn.hfss_driver``，绝不 import ``pzsyn.web`` —— 不把
Web 服务的 atexit/关闭钩子带进来。
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback


def _emit(ok, message, code=0, **extra):
    payload = {"ok": bool(ok), "message": str(message)}
    payload.update(extra)
    # 父进程按 utf-8 读 stdout；Windows 默认 cp936 会把中文写成乱码。
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:                                                  # noqa: BLE001
        pass
    sys.stdout.write(json.dumps(payload, ensure_ascii=False))
    sys.stdout.write("\n")
    sys.stdout.flush()
    return code


def _verify_export(out: str, t0: float, n_ports: int | None = None):
    """确认磁盘上的 snp 真是**本轮**的，而且能被解析。

    闭环复用固定文件名，导出失败或被跳过时上一轮的文件还在原处 —— 「文件
    存在」为真而数据是陈旧的，于是会去拟合一个并不存在的滤波器。所以要求：
    文件时间不早于本轮开始，且能解析成端口数正确、频点足够的网格。
    """
    if not os.path.exists(out):
        return False, ("仿真返回成功但没有生成 snp（%s）；可能上一轮的同名文件"
                       "还在，已拒绝继续以免读到旧数据" % os.path.basename(out))
    try:
        mtime = os.path.getmtime(out)
    except OSError as exc:
        return False, f"无法读取导出的 snp：{exc}"
    if mtime < t0 - 1.0:
        return False, ("导出的 snp 不是本轮产生的（文件时间 %s 早于本轮开始 %s）；"
                       "HFSS 很可能复用了旧结果或导出未真正执行。已停止本轮。"
                       % (time.strftime("%H:%M:%S", time.localtime(mtime)),
                          time.strftime("%H:%M:%S", time.localtime(t0))))
    try:
        from pzsyn.snp import read_snp
        freq, s, ref = read_snp(out, n_ports=n_ports)
    except Exception as exc:                                          # noqa: BLE001
        return False, (f"导出的 snp 无法解析（{type(exc).__name__}: {exc}）；"
                       "本轮停止，不拿它做参数提取")
    nf = int(getattr(freq, "size", 0) or 0)
    if nf < 3:
        return False, (f"导出的 snp 只有 {nf} 个频点（正常应上百上千）；"
                       "本轮停止，不拿它做参数提取")
    n = int(s.shape[-1])
    return True, ("%d 端口 × %d 频点，%.4f–%.4f GHz，参考阻抗 %.5g Ω"
                  % (n, nf, float(freq[0]) / 1e9, float(freq[-1]) / 1e9,
                     float(ref)))


def main(argv) -> int:
    if len(argv) < 2:
        return _emit(False, "sim_worker: 缺少配置文件路径", 2)
    try:
        with open(argv[1], "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
    except Exception as exc:                                          # noqa: BLE001
        return _emit(False, f"sim_worker: 配置读取失败 {exc}", 2)

    action = str(cfg.get("action") or "solve").lower()
    out = cfg.get("out")
    if action in ("solve", "export") and not out:
        return _emit(False, f"sim_worker: {action} 缺少输出 snp 路径", 2)

    try:
        from pzsyn.hfss_driver import HFSSDriver

        # ---- probe / projects：只探测，不连接设计 ------------------------
        if action == "probe":
            from pzsyn.hfss_driver import _aedt_running, pyaedt_available
            ok = pyaedt_available()
            return _emit(True, "PyAEDT 可用" if ok else "未安装 PyAEDT", 0,
                         pyaedt=bool(ok), aedt_running=bool(_aedt_running()))

        if action == "projects":
            from pzsyn.hfss_driver import list_open_projects
            res = list_open_projects(version=cfg.get("version") or None)
            # res 里自带 ok / message，不能再当关键字传给 _emit（会重复参数）
            extra = {k: v for k, v in res.items() if k not in ("ok", "message")}
            return _emit(bool(res.get("ok")), res.get("message") or "",
                         0 if res.get("ok") else 1, **extra)

        driver = HFSSDriver(
            project=cfg.get("project") or None,
            design=cfg.get("design") or None,
            version=cfg.get("version") or None,
        )
        ok, msg = driver.connect(new_session=False)
        if not ok:
            return _emit(False, f"连接 AEDT 失败：{msg}", 1)

        values = {k: float(v) for k, v in (cfg.get("values") or {}).items()}
        setup = cfg.get("setup") or "Setup1"
        sweep = cfg.get("sweep") or None
        n_ports = cfg.get("n_ports")
        n_ports = int(n_ports) if n_ports else None

        # ---- read ------------------------------------------------------
        if action == "read":
            try:
                vs = driver.get_variables() or {}
                setups = driver.list_setups()
                sols = driver.list_solutions()
                ports = driver.port_names()
                # 名字必须在 disconnect 之前取：disconnect 会把 grip 置空
                design = driver.design_name
                project = driver.project_name
            except Exception as exc:                              # noqa: BLE001
                sys.stderr.write(traceback.format_exc())
                return _emit(False, f"读取 HFSS 失败：{type(exc).__name__}: {exc}", 1)
            _release(driver)
            return _emit(True, f"读到 {len(vs)} 个变量", 0,
                         values=vs, setups=setups, solutions=sols,
                         ports=ports, design=design, project=project)

        # ---- write -----------------------------------------------------
        if action == "write":
            try:
                n = driver.set_variables(values)
            except Exception as exc:                              # noqa: BLE001
                sys.stderr.write(traceback.format_exc())
                return _emit(False, f"写入 HFSS 变量失败："
                                    f"{type(exc).__name__}: {exc}", 1)
            _release(driver)
            return _emit(True, f"已写入 {n} 个变量", 0, n_written=n)

        # ---- solve / export --------------------------------------------
        t0 = time.time()
        stale = None
        if os.path.exists(out):
            stale = out + ".stale"
            try:
                os.replace(out, stale)
            except OSError:
                stale = None

        if action == "solve":
            ok, msg, path = driver.simulate(values, out, setup=setup,
                                            sweep=sweep)
        else:                                        # export：复用已有结果
            ok, msg, path = driver.export_touchstone(out, setup=setup,
                                                     sweep=sweep)
        detail = ""
        if ok:
            good, detail = _verify_export(path or out, t0, n_ports)
            if not good:
                ok, msg = False, detail
            else:
                msg = f"{msg}（已校验 snp：{detail}）"
        if stale and os.path.exists(stale) and not os.path.exists(out):
            # 导出失败且没有新文件：把旧文件放回去，用户还能看上一轮的数据
            try:
                os.replace(stale, out)
            except OSError:
                pass
        _release(driver)
        return _emit(ok, msg, 0 if ok else 1, path=(path or out) if ok else None,
                     detail=detail, elapsed_s=round(time.time() - t0, 1))
    except Exception as exc:                                         # noqa: BLE001
        sys.stderr.write(traceback.format_exc())
        return _emit(False, f"{type(exc).__name__}: {exc}", 1)


def _release(driver):
    """放开 COM grip，但**不关**桌面：会话生命周期归父进程/用户。"""
    try:
        driver.disconnect(close_desktop=False)
    except Exception:                                                 # noqa: BLE001
        pass


if __name__ == "__main__":
    sys.exit(main(sys.argv))
