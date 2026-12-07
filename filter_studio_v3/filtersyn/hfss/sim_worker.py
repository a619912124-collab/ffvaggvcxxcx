"""Child process that runs ONE HFSS solve off the main GUI thread.

The GUI server launches this for every fine-model solve so that a hung AEDT
COM call - a modal error dialog AEDT pops during the solve, or a solver that
never returns - can NEVER freeze the web server.  This process owns the risky
call and the parent can kill it from the outside (``taskkill /F /T``).

Protocol: it prints a single JSON object to stdout and exits 0 on success, 1 on
a solve/connection failure, 2 on a usage error.  PyAEDT's own logs go to stderr,
so stdout stays clean for the parent to parse.

Two actions, both equally capable of hanging or raising:

* ``solve`` - set the variables, run the analysis, export the s2p, then verify
  the file on disk is really this round's (see ``_verify_export``).
* ``write`` - only set the variables.  Used to restore the design after the
  Jacobian probe and to land the optimised geometry.  It goes through the child
  for the same reason the solve does: the parent's COM grip goes stale and a
  direct write then takes the whole round down with it.

This module deliberately imports ONLY ``filtersyn.hfss.HFSSDriver`` - never
``filtersyn.gui_server`` - so it does not pull in the server's atexit/shutdown
hooks and never touches the parent's AEDT lifecycle decisions.
"""

import json
import os
import sys
import time
import traceback


def _emit(ok, message, code=0, **extra):
    payload = {"ok": bool(ok), "message": str(message)}
    payload.update(extra)
    sys.stdout.write(json.dumps(payload))
    sys.stdout.write("\n")
    sys.stdout.flush()
    return code


def _verify_export(out, t0):
    """Confirm the s2p on disk really is THIS round's, and is readable.

    The loop reuses fixed names (_sm_base.s2p, _sm_probe_N.s2p), so a failed
    or skipped export leaves the PREVIOUS round's file in place.  "File
    exists" is then true while the data is stale, and the loop would go on to
    fit a matrix from an old geometry - silently chasing a filter that is not
    there.  So we require the file to be freshly written after t0 and to parse
    as a real two-port grid before the caller is allowed to continue.
    """
    if not os.path.exists(out):
        return False, ("仿真返回成功但没有生成 s2p（%s）；可能上一轮的同名文件还在，"
                       "已拒绝继续以免读到旧数据" % os.path.basename(out))
    try:
        mtime = os.path.getmtime(out)
    except OSError as exc:
        return False, "无法读取导出的 s2p：%s" % exc
    if mtime < t0 - 1.0:
        return False, (
            "导出的 s2p 不是本轮产生的（文件时间 %s 早于本轮开始 %s）；"
            "HFSS 很可能复用了旧结果或导出未真正执行。已停止本轮。"
            % (time.strftime("%H:%M:%S", time.localtime(mtime)),
               time.strftime("%H:%M:%S", time.localtime(t0))))
    # and it must actually be a parseable two-port grid
    try:
        from filtersyn.hfss.s2p import read_touchstone_full
        freq, s11, s21, s12, s22 = read_touchstone_full(out)
    except Exception as exc:                                          # noqa: BLE001
        return False, ("导出的 s2p 无法解析（%s: %s）；本轮停止，不拿它做参数提取"
                       % (type(exc).__name__, exc))
    n = int(getattr(freq, "size", 0) or 0)
    if n < 3:
        return False, ("导出的 s2p 只有 %d 个频点（正常应上百上千）；"
                       "本轮停止，不拿它做参数提取" % n)
    if not (s21 is not None and len(s21) == n):
        return False, "导出的 s2p 缺少 S21 数据；本轮停止"
    return True, "%d 个频点，%.4f–%.4f GHz" % (
        n, float(freq[0]) / 1e9, float(freq[-1]) / 1e9)



def main(argv):
    if len(argv) < 2:
        return _emit(False, "sim_worker: 缺少配置文件路径", 2)
    try:
        with open(argv[1], "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
    except Exception as exc:                                          # noqa: BLE001
        return _emit(False, f"sim_worker: 配置读取失败 {exc}", 2)

    action = str(cfg.get("action") or "solve").lower()
    out = cfg.get("out")
    if action == "solve" and not out:
        return _emit(False, "sim_worker: 缺少输出 s2p 路径", 2)

    try:
        from filtersyn.hfss import HFSSDriver

        driver = HFSSDriver(
            project=cfg.get("project") or None,
            design=cfg.get("design") or None,
            version=cfg.get("version") or None,
        )
        ok, msg = driver.connect(new_session=False)
        if not ok:
            return _emit(False, f"连接 AEDT 失败：{msg}", 1)

        values = {k: float(v) for k, v in (cfg.get("values") or {}).items()}

        # ---- write-only -------------------------------------------------
        # Every AEDT touch goes through this process, not just the solve.  The
        # parent's COM grip goes stale (measured: `GetVariables` starts raising
        # "AEDT API Error" while a fresh child connection still works), and a
        # write left in the parent then kills the whole round - which is how the
        # loop died after two rounds.
        if action == "write":
            try:
                n = driver.set_variables(values)
            except Exception as exc:                              # noqa: BLE001
                sys.stderr.write(traceback.format_exc())
                return _emit(False, f"写入 HFSS 变量失败："
                                    f"{type(exc).__name__}: {exc}", 1)
            try:
                driver.disconnect(close_desktop=False)
            except Exception:                                     # noqa: BLE001
                pass
            return _emit(True, f"已写入 {n} 个变量", 0)

        # ---- read ------------------------------------------------------
        # The parent's COM grip goes stale after a while: it starts returning
        # an empty variable list (or raising on GetVariables) while a FRESH
        # connection to the same design still reads it fine.  Reading through
        # the child is what turns "the binding table silently emptied itself"
        # into a recovered list.
        if action == "read":
            try:
                vs = driver.get_variables() or {}
            except Exception as exc:                              # noqa: BLE001
                sys.stderr.write(traceback.format_exc())
                return _emit(False, f"读取 HFSS 变量失败："
                                    f"{type(exc).__name__}: {exc}", 1)
            try:
                driver.disconnect(close_desktop=False)
            except Exception:                                     # noqa: BLE001
                pass
            return _emit(True, f"读到 {len(vs)} 个变量", 0, values=vs)

        # Anything already sitting at `out` is from an earlier round: move it
        # aside so the freshness check below cannot be fooled by it.
        t0 = time.time()
        stale = None
        if os.path.exists(out):
            stale = out + ".stale"
            try:
                os.replace(out, stale)
            except OSError:
                stale = None

        ok, msg = driver.simulate(
            values, out,
            setup=cfg.get("setup", "Setup1"),
            sweep=cfg.get("sweep", "Sweep1"),
        )
        if ok:
            good, detail = _verify_export(out, t0)
            if not good:
                ok, msg = False, detail
            else:
                msg = f"{msg}（已校验 s2p：{detail}）"
        if stale and os.path.exists(stale) and not os.path.exists(out):
            # export failed and nothing new appeared - put the old file back so
            # the user still has the previous geometry's data to look at
            try:
                os.replace(stale, out)
            except OSError:
                pass
        # Release our COM grip but leave the desktop running: the parent owns
        # the session lifecycle (it may be the user's own HFSS, or a session
        # the parent spawned and must quit on its own shutdown).
        try:
            driver.disconnect(close_desktop=False)
        except Exception:                                            # noqa: BLE001
            pass
        return _emit(ok, msg, 0 if ok else 1)
    except Exception as exc:                                         # noqa: BLE001
        sys.stderr.write(traceback.format_exc())
        return _emit(False, f"{type(exc).__name__}: {exc}", 1)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
