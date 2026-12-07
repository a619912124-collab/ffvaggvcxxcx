"""ASM 闭环卡片的前端逻辑测试（node + DOM 桩，真实执行 index.html 的脚本）。

为什么要它：闭环卡片是「人填绑定表 → 程序自动改几何 → 求解 → 提取 → 判达标」的
最后一环，前端一旦把字段名写错（``x0``/``lo``/``hi``/``step``/``cap``、
``topo`` 与 ``rows`` 的区别），后端只会回一句「绑定表里没有可迭代的变量」，
在真机上一轮 HFSS 仿真要几分钟才发现。这里把它拦在提交之前。

node 不可用时跳过。
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.test_ui_binding import HTML, NODE, PRELUDE as _PRELUDE

#: 桩里的 fetch 在这里要按 action 换返回值，所以得是 let（共享桩里是 const）；
#: 拓扑卡片有「删」按钮，桩的 parseHTML 也要能解析 <button>（共享桩只认 input/select）
PRELUDE = _PRELUDE.replace("const fetch = (url, opt) => {",
                           "let fetch = (url, opt) => {", 1)
PRELUDE = PRELUDE.replace(r"/<(input|select)\b([^>]*)>/g",
                          r"/<(input|select|button)\b([^>]*)>/g", 1)
assert "let fetch" in PRELUDE and "input|select|button" in PRELUDE

TAIL = r"""
/* ---------------- 测试 ---------------- */
const out = {};
function J(x) { return JSON.parse(JSON.stringify(x)); }

/* 8 腔模型的变量表 + 角色表（含写死的 1-3 窗口） */
hfState.variables = {
  r1: { value: 0.2178, role: "f", index: 1, unit: "mm" },
  r2: { value: 0.1549, role: "f", index: 2, unit: "mm" },
  r1r2: { value: -1.7428, role: "c", index: 12, unit: "mm" },
  r1r4: { value: -3.0, role: "c", index: 14, unit: "mm" },
  in1: { value: 0.5777, role: "in", index: 1, unit: "mm" },
};
hfState.roles = [
  { key: "f1", kind: "res", index: 1, i: 1, j: 1, label: "谐振器 1",
    expect: "r1", frozen: false },
  { key: "f2", kind: "res", index: 2, i: 2, j: 2, label: "谐振器 2",
    expect: "r2", frozen: false },
  { key: "in1", kind: "tap", index: 1, i: 0, j: 1, label: "抽头 in1",
    expect: "in1", frozen: false },
  { key: "m12", kind: "coup", index: 12, i: 1, j: 2, label: "耦合 M(1,2)",
    expect: "r1r2", frozen: false },
  { key: "m13", kind: "coup", index: 13, i: 1, j: 3, label: "耦合 M(1,3)",
    expect: "r1r3", hint: "几何写死", frozen: true },
  { key: "m14", kind: "coup", index: 14, i: 1, j: 4, label: "耦合 M(1,4)",
    expect: "r1r4", frozen: false },
];
hfState.binding = { f1: "r1", f2: "r2", in1: "in1", m12: "r1r2", m14: "r1r4" };
hfState.enabled = { f1: true, f2: true, in1: true, m12: true,
                    m13: false, m14: true };
hfState.limits = {
  f1: { lo: 0.1, hi: 0.3, step: 0.02, cap: 0.05 },
  f2: { lo: 0.0, hi: 0.3 },
  m12: { step: 0.03 },
};
hfState.firstStep = {}; hfState.fsEdited = {};

/* 1) 参与迭代的行：已绑定 + 勾了迭代；字段名必须与后端 build_variables 对齐 */
out.rows = J(asmRows());
out.topo = J(asmTopoRows());

/* 2) 请求体：action + rows + topo + opts + 工程配置 + 综合指标 */
$("asm-iter").value = "9";
$("asm-jac").value = "probe_diag";
$("asm-toldb").value = "0.4";
$("asm-tolxc").value = "0.015";
$("asm-timeout").value = "1800";
$("hf-project").value = "Project1";
$("hf-design").value = "HFSSDesign1";
out.request = J(asmRequest("asm_start"));

/* 3) 预览：渲染目标表 + 拓扑说明 */
const previewJson = {
  ok: true,
  variables: [
    { name: "r1", entry: [1, 1], x0: 0.2178, lo: 0.1, hi: 0.3,
      step: 0.02, cap: 0.05, target: 0.0008 },
    { name: "r1r2", entry: [1, 2], x0: -1.7428, lo: null, hi: null,
      step: 0.03, cap: null, target: 0.9123 },
  ],
  topology: { method: "givens", rmse: 1.6e-9, edges: [[1, 3], [1, 4]],
              verify: {}, matrix: [] },
  defaults: { jac_mode: "probe_diag" },
};
/* 桩里的 fetch 一律回 ok；预览要单独回上面这份，才测得到渲染 */
const realFetch = fetch;
fetch = (url, opt) => {
  fetchCalls.push({ url, body: opt && opt.body ? JSON.parse(opt.body) : null });
  return Promise.resolve({ ok: true, status: 200,
                           json: async () => previewJson });
};
(async () => {
  await asmPreview();
  out.previewTbl = $("asm-tbl").innerHTML;
  out.previewChips = $("asm-chips").innerHTML;
  out.previewNote = $("asm-note").innerHTML;
  out.previewMsg = $("asm-msg").innerHTML;
  out.previewCall = fetchCalls.filter(c => c.body && c.body.action === "asm_preview").pop();

  /* 4) 启动 + 轮询：running → done，渲染变量表/历史/警告 */
  fetch = (url, opt) => {
    const b = opt && opt.body ? JSON.parse(opt.body) : {};
    fetchCalls.push({ url, body: b });
    if (b.action === "asm_start") {
      return Promise.resolve({ ok: true, status: 200,
        json: async () => ({ ok: true, run_id: "run-1", status: "running" }) });
    }
    if (b.action === "asm_status") {
      return Promise.resolve({ ok: true, status: 200, json: async () => ({
        ok: true, run_id: "run-1", status: "done", reason: "带内达标",
        n_sim: 4, phase: "done", elapsed_s: 12.5,
        x_last: [0.2210, -1.7000],
        variables: previewJson.variables,
        last_measure: { xc: [0.0012, 0.9001], ok_flags: [true, false],
                        warnings: ["腔 2 提取残差偏大"] },
        result: { converged: true, xc_err: 0.004, resp_db: 0.31,
                  resp_lin: 0.011, n_sim: 4, warnings: [] },
        history: [
          { it: 1, phase: "measure", n_sim: 1, resp_db: 2.9, resp_lin: 0.08,
            xc_err: 0.31, note: "首轮" },
          { it: 1, phase: "jacobian", n_sim: 2, resp_db: 2.9, resp_lin: 0.08,
            xc_err: 0.31, note: "probe_diag" },
          { it: 1, phase: "step", n_sim: 3, resp_db: 0.9, resp_lin: 0.03,
            xc_err: 0.05, accepted: true, note: "" },
          { it: 2, phase: "step", n_sim: 4, resp_db: 0.31, resp_lin: 0.011,
            xc_err: 0.004, accepted: true, note: "达标" },
        ],
        topology: { method: "givens", rmse: 1.6e-9, edges: [[1, 3], [1, 4]] },
      }) });
    }
    if (b.action === "asm_stop") {
      return Promise.resolve({ ok: true, status: 200,
        json: async () => ({ ok: true, message: "已请求停止" }) });
    }
    if (b.action === "asm_apply" || b.action === "asm_reset") {
      return Promise.resolve({ ok: true, status: 200,
        json: async () => ({ ok: true, message: "已写入 5 个变量" }) });
    }
    return Promise.resolve({ ok: true, status: 200,
                             json: async () => ({ ok: true }) });
  };

  await asmStart();
  out.started = J(asmRun);
  out.startTimer = asmTimer !== null;
  await asmPoll();
  out.pollChips = $("asm-chips").innerHTML;
  out.pollTbl = $("asm-tbl").innerHTML;
  out.pollHist = $("asm-hist").innerHTML;
  out.pollWarn = $("asm-warn").innerHTML;
  out.pollNote = $("asm-note").innerHTML;
  out.pollMsg = $("asm-msg").innerHTML;
  out.timerCleared = asmTimer === null;

  await asmStop();
  out.stopCall = fetchCalls.filter(c => c.body && c.body.action === "asm_stop").pop();
  await asmWrite("asm_apply");
  out.applyCall = fetchCalls.filter(c => c.body && c.body.action === "asm_apply").pop();

  /* ---- 拓扑卡片 ---- */
  renderHfTopo();
  out.topoHtml = $("hf-topo-wrap").innerHTML;
  out.topoPayload = J(hfTopoPayload());
  hfTopoAdd();
  out.topoAfterAdd = J(hfState.topo.bypass);
  /* 删掉刚加的那条（最后一行） */
  const delBtn = document.querySelectorAll("#hf-topo-wrap button[data-tdel]").slice(-1)[0];
  delBtn._ls.click();
  out.topoAfterDel = J(hfState.topo.bypass);

  /* ---- f0 / BW 跟随综合页 ---- */
  state.fl = 2.589; state.fh = 2.779; state.df1 = -4; state.df2 = 4;
  $("hf-follow").checked = true;
  hfSyncTarget();
  out.followOn = { f0: $("hf-f0").value, bw: $("hf-bw").value,
                   ro: $("hf-f0").readOnly, target: J(hfTarget()) };
  $("hf-follow").checked = false;
  hfSyncTarget();
  $("hf-f0").value = "2.700"; $("hf-bw").value = "200";
  out.followOff = { ro: $("hf-f0").readOnly, target: J(hfTarget()) };
  $("hf-follow").checked = true;
  hfSyncTarget();

  /* ---- 拓扑实现不了理想响应时必须报警 ---- */
  /* 前面的 asmWrite -> hfRead 用桩响应把 variables 清空了，先补回来 */
  hfState.variables = {
    r1: { value: 0.2178, role: "f", index: 1, unit: "mm" },
    r2: { value: 0.1549, role: "f", index: 2, unit: "mm" },
    r1r2: { value: -1.7428, role: "c", index: 12, unit: "mm" },
    r1r4: { value: -3.0, role: "c", index: 14, unit: "mm" },
    in1: { value: 0.5777, role: "in", index: 1, unit: "mm" },
  };
  hfState.firstStep = {};
  fetch = (url, opt) => {
    const b = opt && opt.body ? JSON.parse(opt.body) : {};
    fetchCalls.push({ url, body: b });
    if (b.action === "asm_preview") {
      return Promise.resolve({ ok: true, status: 200, json: async () => ({
        ok: true,
        variables: [{ name: "r1", entry: [1, 1], x0: 0.2, lo: null, hi: null,
                      step: null, cap: null, target: 0.001 }],
        topology: { method: "entries", rmse: 0.0412, edges: [[1, 4]],
                    verify: { s11_err: 0.083, s21_mag_err: 0.012 } },
        defaults: {},
      }) });
    }
    return Promise.resolve({ ok: true, status: 200,
                             json: async () => ({ ok: true }) });
  };
  await asmPreview();
  out.badNote = $("asm-note").innerHTML;
  out.badMsg = $("asm-msg").innerHTML;

  console.log(JSON.stringify(out));
})();
"""


def _run() -> dict:
    import re
    html = HTML.read_text(encoding="utf-8")
    script = re.search(r"<script>([\s\S]*)</script>", html).group(1)
    src = PRELUDE + "\n" + script + "\n" + TAIL
    tmp = HTML.parent.parent.parent / "out" / "_ui_asm_check.js"
    tmp.parent.mkdir(exist_ok=True)
    tmp.write_text(src, encoding="utf-8")
    try:
        r = subprocess.run([NODE, str(tmp)], capture_output=True, text=True,
                           timeout=120)
    finally:
        tmp.unlink(missing_ok=True)
    if r.returncode != 0:
        raise AssertionError("node 执行失败：\n" + r.stderr[-3000:])
    line = [x for x in r.stdout.strip().splitlines() if x.startswith("{")][-1]
    return json.loads(line)


@pytest.fixture(scope="module")
def res() -> dict:
    if not NODE:
        pytest.skip("node 不可用")
    return _run()


# --------------------------------------------------------------------------
# 请求组装
# --------------------------------------------------------------------------
def test_rows_only_include_bound_and_enabled(res):
    rows = res["rows"]
    assert [r["var"] for r in rows] == ["r1", "r2", "in1", "r1r2", "r1r4"]
    # 冻结的 1-3 窗口不参与迭代
    assert all(r["var"] != "r1r3" for r in rows)


def test_row_fields_match_backend_contract(res):
    r = next(x for x in res["rows"] if x["var"] == "r1")
    for key in ("var", "i", "j", "x0", "lo", "hi", "step", "cap"):
        assert key in r, f"后端 build_variables 需要 {key}"
    assert r["i"] == 1 and r["j"] == 1
    assert r["x0"] == 0.2178                 # 首步值 = 工程当前值
    assert r["lo"] == 0.1 and r["hi"] == 0.3
    assert r["step"] == 0.02 and r["cap"] == 0.05


def test_unset_limits_are_null_not_undefined(res):
    r = next(x for x in res["rows"] if x["var"] == "r1r2")
    assert r["lo"] is None and r["hi"] is None and r["cap"] is None


def test_topo_rows_include_frozen_window(res):
    """拓扑必须带写死的 1-3，否则目标矩阵里没有这个耦合。"""
    topo = res["topo"]
    assert {"i": 1, "j": 3} in topo and {"i": 1, "j": 4} in topo
    n = 8
    for k in range(1, n + 1):
        assert {"i": k, "j": k} in topo          # cavity self-coupling
    for k in range(0, n + 1):
        assert {"i": k, "j": k + 1} in topo      # main line + both taps
    assert len(topo) == n + (n + 1) + 2


def test_request_carries_everything_backend_needs(res):
    b = res["request"]
    assert b["action"] == "asm_start"
    assert b["rows"] and b["topo"]
    assert b["opts"]["max_iter"] == 9
    assert b["opts"]["jac_mode"] == "probe_diag"
    assert b["opts"]["tol_resp_db"] == 0.4
    assert b["opts"]["tol_xc"] == 0.015
    assert b["opts"]["timeout"] == 1800
    assert b["project"] == "Project1" and b["design"] == "HFSSDesign1"
    # 综合指标（后端要靠它算目标矩阵）
    for key in ("order", "f0_ghz", "bw_mhz", "rl_db", "zeros"):
        assert key in b


# --------------------------------------------------------------------------
# 预览
# --------------------------------------------------------------------------
def test_preview_renders_targets_and_topology(res):
    assert res["previewCall"] is not None
    assert "r1" in res["previewTbl"] and "0.0008" in res["previewTbl"]
    assert "M[1,3]" in res["previewNote"] and "M[1,4]" in res["previewNote"]
    assert "符号已规范为正" in res["previewNote"]
    assert "目标就绪" in res["previewMsg"]


# --------------------------------------------------------------------------
# 启动 / 轮询 / 停止 / 写回
# --------------------------------------------------------------------------
def test_start_records_run_and_starts_polling(res):
    assert res["started"]["run_id"] == "run-1"
    assert res["startTimer"] is True


def test_poll_renders_chips_history_and_warnings(res):
    assert "已结束" in res["pollChips"]
    assert "0.31" in res["pollChips"]          # 带内 dB
    assert "4" in res["pollChips"]             # 仿真次数
    assert "腔 2 提取残差偏大" in res["pollWarn"]
    # 历史四行都在
    for phase in ("measure", "jacobian", "step"):
        assert phase in res["pollHist"]
    assert "接受" in res["pollHist"]
    assert "达标" in res["pollHist"]
    # 变量表：目标 / 实测 / 位移
    assert "0.2210" in res["pollTbl"] or "0.221" in res["pollTbl"]
    assert "0.9001" in res["pollTbl"]
    assert "结束" in res["pollMsg"]


def test_poll_marks_untrusted_entry(res):
    """ok_flags[1] = false → 该行标红并显示「否」。"""
    assert "否" in res["pollTbl"]
    assert "#b91c1c" in res["pollTbl"]


def test_poll_stops_timer_when_finished(res):
    assert res["timerCleared"] is True


def test_stop_and_apply_use_right_actions(res):
    assert res["stopCall"]["body"] == {"action": "asm_stop", "run_id": "run-1"}
    assert res["applyCall"]["body"] == {"action": "asm_apply", "run_id": "run-1"}


# --------------------------------------------------------------------------
# 拓扑卡片
# --------------------------------------------------------------------------
def test_topo_card_lists_default_bypass_windows(res):
    assert "data-ti=\"0\"" in res["topoHtml"]
    assert "data-tf=\"0\"" in res["topoHtml"]
    p = res["topoPayload"]
    assert p["n"] == 8
    assert p["bypass"] == [{"i": 1, "j": 3, "frozen": True},
                           {"i": 1, "j": 4, "frozen": False}]


def test_topo_add_and_delete_round_trip(res):
    assert len(res["topoAfterAdd"]) == 3
    assert len(res["topoAfterDel"]) == 2
    assert res["topoAfterDel"] == [{"i": 1, "j": 3, "frozen": True},
                                   {"i": 1, "j": 4, "frozen": False}]


# --------------------------------------------------------------------------
# f0 / BW 跟随综合页
# --------------------------------------------------------------------------
def test_follow_syncs_f0_bw_from_synthesis(res):
    on = res["followOn"]
    # 综合页 fl/fh = 2.589/2.779 GHz，展宽 -4/+4 MHz
    # -> 设计带 2.585~2.783 GHz，几何中心 √(fl·fh) = 2.682174 GHz
    assert abs(float(on["f0"]) - 2.682174) < 1e-5
    assert abs(float(on["bw"]) - 198.0) < 1e-3
    assert on["ro"] is True
    assert abs(on["target"]["f0_ghz"] - 2.682174) < 1e-5
    assert abs(on["target"]["bw_mhz"] - 198.0) < 1e-3


def test_unfollow_lets_user_type_own_band(res):
    off = res["followOff"]
    assert off["ro"] is False
    assert off["target"]["f0_ghz"] == 2.7
    assert off["target"]["bw_mhz"] == 200.0


# --------------------------------------------------------------------------
# 拓扑实现不了理想响应
# --------------------------------------------------------------------------
def test_unrealizable_topology_is_flagged(res):
    assert "实现不了" in res["badNote"]
    assert "0.0412" in res["badNote"]
    assert "目标不可实现" in res["badMsg"]
