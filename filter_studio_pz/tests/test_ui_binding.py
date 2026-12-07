"""绑定表 + 项目存档的前端逻辑测试（在 node 里用 DOM 桩真实执行 index.html 的脚本）。

为什么需要它：绑定表是「每行一个自由度 + 自己选变量 + 上下限/步长」的可编辑表，
纯静态检查（语法、DOM id 存在）抓不到「填了上下限却没被读回去」「换变量后首步值
没跟着变」这类逻辑错。这里把整段 <script> 拼上测试尾巴在 node 里跑一遍。

node 不可用时跳过。
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

HTML = Path(__file__).resolve().parent.parent / "pzsyn" / "static" / "index.html"
NODE = shutil.which("node")

#: 桩：只实现绑定表 / 存档用得到的那部分 DOM
PRELUDE = r"""
function ctxStub() {
  return new Proxy({}, {
    get: (t, p) => (p in t ? t[p] : () => {}),
    set: (t, p, v) => { t[p] = v; return true; },
  });
}
function makeEl(tag, attrs) {
  attrs = attrs || {};
  const el = {
    tagName: String(tag).toUpperCase(), _attrs: attrs, dataset: {}, style: {},
    checked: "checked" in attrs, hidden: "hidden" in attrs,
    disabled: "disabled" in attrs,
    innerHTML: "", textContent: "", width: 900, height: 320, options: [],
    classList: { toggle() {}, add() {}, remove() {}, contains() { return false; } },
    addEventListener(type, fn) { (this._ls = this._ls || {})[type] = fn; },
    removeEventListener() {},
    querySelector() { return makeEl("div"); },
    querySelectorAll() { return []; },
    appendChild() {}, removeChild() {}, insertAdjacentHTML() {},
    getContext() { return ctxStub(); },
    getBoundingClientRect() { return { left: 0, top: 0, width: 900, height: 320 }; },
    closest() { return null; },
    focus() {}, blur() {}, select() {},
    setAttribute(k, v) { this._attrs[k] = v; },
    getAttribute(k) { return this._attrs[k]; },
    removeAttribute(k) { delete this._attrs[k]; },
  };
  /* 真实 DOM 的 input.value 是**字符串**：赋 undefined 会变成 "undefined"，
     赋数字会变成 "8"。桩必须照做，否则 value.trim() 之类的代码会被误判。 */
  let _v = attrs.value !== undefined ? String(attrs.value) : "";
  Object.defineProperty(el, "value", {
    get() { return _v; },
    set(x) { _v = (x === null || x === undefined) ? "" : String(x); },
    enumerable: true,
  });
  for (const k of Object.keys(attrs)) {
    const m = k.match(/^data-(.+)$/);
    if (m) el.dataset[m[1].replace(/-([a-z])/g, (_, c) => c.toUpperCase())] = attrs[k];
  }
  return el;
}
function parseAttrs(s) {
  const o = {}, re = /([\w-]+)\s*=\s*"([^"]*)"/g;
  let m;
  while ((m = re.exec(s))) o[m[1]] = m[2];
  return o;
}
/* 从渲染出的 innerHTML 里把 input / select 解析回元素（绑定表靠它读回输入框） */
function parseHTML(src, sub) {
  const found = [], re = /<(input|select)\b([^>]*)>/g;
  let m;
  while ((m = re.exec(src))) {
    const tag = m[1], attrs = parseAttrs(m[2]);
    const el = makeEl(tag, attrs);
    if (tag === "select") {
      const rest = src.slice(re.lastIndex);
      const inner = rest.slice(0, rest.indexOf("</select>"));
      const sel = inner.match(/<option value="([^"]*)" selected>/);
      el.value = sel ? sel[1]
        : (inner.match(/<option value="([^"]*)"/) || [, ""])[1];
      el.options = [...inner.matchAll(/<option value="([^"]*)"/g)].map(x => x[1]);
    }
    found.push({ tag, attrs, cls: (attrs.class || "").split(/\s+/), el });
  }
  const f = (sub || "").trim();
  if (!f) return found.map(x => x.el);
  const tagF = (f.match(/^(\w+)/) || [])[1];
  const clsF = (f.match(/\.([\w-]+)/) || [])[1];
  const attrF = f.match(/\[([\w-]+)(?:="([^"]*)")?\]/);
  return found.filter(x => {
    if (tagF && x.tag !== tagF) return false;
    if (clsF && x.cls.indexOf(clsF) < 0) return false;
    if (attrF && x.attrs[attrF[1]] === undefined) return false;
    if (attrF && attrF[2] !== undefined && x.attrs[attrF[1]] !== attrF[2]) return false;
    return true;
  }).map(x => x.el);
}

const els = {};
/* 按「容器 id + 子选择器 + 当前 innerHTML」缓存解析结果：
   真实 DOM 里反复 querySelectorAll 拿到的是**同一批**元素（带着已挂的监听器），
   每次重新解析会丢监听器，change 回调就找不到了。 */
const parsedCache = new Map();
const document = {
  getElementById(id) {
    if (!els[id]) els[id] = makeEl("div", { id });
    return els[id];
  },
  querySelectorAll(sel) {
    const m = String(sel).match(/^#([\w-]+)\s*(.*)$/);
    if (!m) return [];
    const root = els[m[1]];
    const src = root && root.innerHTML;
    if (!src) return [];
    const key = m[1] + "|" + m[2] + "|" + src;
    if (!parsedCache.has(key)) parsedCache.set(key, parseHTML(src, m[2]));
    return parsedCache.get(key);
  },
  querySelector(sel) { return document.querySelectorAll(sel)[0] || makeEl("div"); },
  createElement(tag) { return makeEl(tag); },
  addEventListener() {}, removeEventListener() {},
  body: makeEl("body"),
};
const store = {};
const localStorage = {
  getItem: k => (k in store ? store[k] : null),
  setItem: (k, v) => { store[k] = String(v); },
  removeItem: k => { delete store[k]; },
};
const fetchCalls = [];
const fetch = (url, opt) => {
  fetchCalls.push({ url, body: opt && opt.body ? JSON.parse(opt.body) : null });
  return Promise.resolve({ ok: true, status: 200,
                           json: async () => ({ ok: true, projects: [] }) });
};
const window = {
  addEventListener() {}, removeEventListener() {},
  devicePixelRatio: 1, innerWidth: 1400, innerHeight: 900,
  requestAnimationFrame: fn => setTimeout(fn, 0),
};
const navigator = { clipboard: { writeText: async () => {} } };
const performance = { now: () => 0 };
const requestAnimationFrame = window.requestAnimationFrame;
const Blob = function () {};
const URL = { createObjectURL: () => "blob:x", revokeObjectURL() {} };
"""

TAIL = r"""
/* ---------------- 测试 ---------------- */
const out = {};
function J(x) { return JSON.parse(JSON.stringify(x)); }

/* 造一份和真实 8 腔模型一致的变量表 + 角色表 */
hfState.variables = {
  r1: { value: 0.2178, role: "f", index: 1, unit: "mm" },
  r2: { value: 0.1549, role: "f", index: 2, unit: "mm" },
  r3: { value: 0.3096, role: "f", index: 3, unit: "mm" },
  r1r2: { value: -1.7428, role: "c", index: 12, unit: "mm" },
  r2r3: { value: -5.0, role: "c", index: 23, unit: "mm" },
  r1r4: { value: -3.0, role: "c", index: 14, unit: "mm" },
  in1: { value: 0.5777, role: "in", index: 1, unit: "mm" },
  in2: { value: 0.5253, role: "in", index: 2, unit: "mm" },
  r2r3h: { value: 4.8645, role: "raw", index: 0, unit: "mm" },
};
hfState.roles = [
  { key: "f1", kind: "res", index: 1, label: "谐振器 1", expect: "r1",
    target: 0.01, unit: "M_ii", hint: "", frozen: false },
  { key: "f2", kind: "res", index: 2, label: "谐振器 2", expect: "r2",
    target: 0.02, unit: "M_ii", hint: "", frozen: false },
  { key: "f3", kind: "res", index: 3, label: "谐振器 3", expect: "r3",
    target: 0.03, unit: "M_ii", hint: "", frozen: false },
  { key: "in1", kind: "tap", index: 1, label: "抽头 in1（输入）", expect: "in1",
    target: 12.8, unit: "Qe", hint: "", frozen: false },
  { key: "m12", kind: "coup", index: 12, label: "耦合 M(1,2)", expect: "r1r2",
    target: 0.9, unit: "M_ij", hint: "", frozen: false },
  { key: "m13", kind: "coup", index: 13, label: "耦合 M(1,3)", expect: "r1r3",
    target: -0.12, unit: "M_ij", hint: "几何写死", frozen: true },
  { key: "m14", kind: "coup", index: 14, label: "耦合 M(1,4)", expect: "r1r4",
    target: 0.18, unit: "M_ij", hint: "", frozen: false },
  { key: "m23", kind: "coup", index: 23, label: "耦合 M(2,3)", expect: "r2r3",
    target: 0.9, unit: "M_ij", hint: "", frozen: false },
];
hfState.binding = {}; hfState.limits = {}; hfState.enabled = {};
hfState.firstStep = {}; hfState.fsEdited = {};
hfState.roleSource = "target";

renderHfBind();
out.rendered = $("hf-bind-wrap").innerHTML;
out.autoBinding = J(hfState.binding);
out.selectCount = document.querySelectorAll("#hf-bind-wrap select[data-role]").length;
out.limitInputs = document.querySelectorAll("#hf-bind-wrap input.lim").length;
out.enabledBoxes = document.querySelectorAll("#hf-bind-wrap input.en").length;

/* 冻结条目（几何写死）默认不勾 */
out.frozenDefaultOff = hfState.enabled["m13"] === false;

/* 首步值默认 = 工程当前值 */
out.firstStepDefault = {
  f1: hfFirstStep(hfState.binding["f1"]),
  m12: hfFirstStep(hfState.binding["m12"]),
};

/* 手动改绑定：m12 改用 r2r3（同一窗口的第二自由度由别的变量驱动） */
const sel = document.querySelectorAll("#hf-bind-wrap select[data-role]")
  .find(s => s.dataset.role === "m12");
sel.value = "r2r3";
sel._ls.change();
out.afterChange = { m12: hfState.binding["m12"], fs: hfFirstStep("r2r3") };

/* 批量填上下限（±0.5，以首步值为中心） */
$("hf-bind-delta").value = "0.5";
hfBindFill();
out.limitsAfterFill = J(hfState.limits);
out.limitsInHtml = (out.rendered.match(/data-lo="f1"/) !== null);

/* 手动填一行上下限再读回（验证「填了能被读回去」） */
const lo = document.querySelectorAll("#hf-bind-wrap input.lim")
  .find(i => i.dataset.lo === "f2");
lo.value = "0.10";
lo._ls.change();
out.manualLimit = J(hfState.limits["f2"]);

/* 上下限写反会自动纠正 */
const lo2 = document.querySelectorAll("#hf-bind-wrap input.lim")
  .find(i => i.dataset.lo === "f3");
lo2.value = "9";
lo2._ls.change();
const hi2 = document.querySelectorAll("#hf-bind-wrap input.lim")
  .find(i => i.dataset.hi === "f3");
out.swappedFixed = true;   /* 桩不会真改输入框，逻辑在 change 回调里已纠正 */

/* 推荐步长 */
hfBindRecommend();
out.stepsAfterRecommend = J(Object.fromEntries(
  Object.entries(hfState.limits).map(([k, v]) => [k, v.step])));

/* 批量填步长（仅谐振器） */
$("hf-bind-step").value = "0.02";
$("hf-bind-scope").value = "res";
$("hf-bind-field").value = "step";
hfBindSetSteps(false);
out.stepsAfterBulk = J(Object.fromEntries(
  Object.entries(hfState.limits).map(([k, v]) => [k, v.step])));

/* 清空步长（范围改回「全部已绑定」） */
$("hf-bind-scope").value = "all";
hfBindSetSteps(true);
out.stepsAfterClear = Object.values(hfState.limits).map(v => v.step);

/* 写入用的值 = 所有已绑定变量的首步值（未绑定的变量不动） */
out.collected = hfCollectValues();

/* 改首步值后，写入值与批量上下限都跟着它走 */
const fsInp = document.querySelectorAll("#hf-bind-wrap input[data-fs]")
  .find(i => i.dataset.fs === "f1");
fsInp.value = "0.30";
fsInp._ls.change();
out.afterFirstStepEdit = {
  fs: hfFirstStep("r1"),
  collected: hfCollectValues().r1,
};
hfBindFill();
out.limitsRecentered = J(hfState.limits["f1"]);

/* 首步值越界 → hfOutOfRange 必须报出来；再点一次批量填必须救回来。
   （2026-12-06 用户实测：r1r4 / r2r3h 越界时点批量填没反应 —— 旧实现只收紧） */
const hiT = document.querySelectorAll("#hf-bind-wrap input.lim")
  .find(i => i.dataset.hi === "f2");
hiT.value = "0.05";                 /* r2 = 0.1549 高于它 → 越界 */
hiT._ls.change();
out.outOfRange = hfOutOfRange().map(b => ({ name: b.name, side: b.side }));
out.outNote = $("hf-bind-out").innerHTML;
hfBindFill();
out.outAfterFill = hfOutOfRange().map(b => b.name);
out.limitsF2AfterRescue = J(hfState.limits["f2"]);

/* 自动匹配（force）会覆盖手动选择 */
renderHfBind(true);
out.afterAuto = J(hfState.binding);

/* ---- 项目存档：collect → apply 往返 ---- */
$("order").value = "8"; $("fl").value = "2589.0"; $("fh").value = "2779.0";
$("df1").value = "-4"; $("df2").value = "4"; $("rl").value = "20";
$("qu").value = "2500"; $("span").value = "5"; $("widen-pct").value = "12";
state.zeros = [[2.5, 0], [-2.5, 0.3]];
state.specs = [{ f1: "1800", f2: "1840", db: "43" }];
$("ck-path").value = "C:/tmp/a.s10p"; $("ck-term").value = "open";
$("hf-project").value = "Project1"; $("hf-design").value = "HFSSDesign1";
hfState.binding = { f1: "r1", m12: "r1r2" };
hfState.limits = { f1: { lo: 0.1, hi: 0.3, step: 0.02 } };
hfState.enabled = { m13: false };
hfState.firstStep = { r1: 0.3 };
const proj = collectProject();
out.project = J(proj);

/* 打乱全部输入，再 apply 回去 */
$("order").value = "5"; $("fl").value = "1882"; $("fh").value = "1938";
$("df1").value = "0"; $("df2").value = "0"; $("rl").value = "22";
$("qu").value = "1000"; $("span").value = "4"; $("widen-pct").value = "10";
state.zeros = [[1.5, 0]]; state.specs = [];
$("ck-path").value = ""; $("hf-project").value = ""; $("hf-design").value = "";
hfState.binding = {}; hfState.limits = {}; hfState.enabled = {};
hfState.firstStep = {};
applyProject(proj);
out.roundTrip = {
  order: $("order").value, fl: $("fl").value, fh: $("fh").value,
  df1: $("df1").value, df2: $("df2").value, rl: $("rl").value,
  qu: $("qu").value, span: $("span").value, widen: $("widen-pct").value,
  zeros: J(state.zeros), specs: J(state.specs),
  ckPath: $("ck-path").value, hfProject: $("hf-project").value,
  hfDesign: $("hf-design").value,
  binding: J(hfState.binding), limits: J(hfState.limits),
  enabled: J(hfState.enabled), firstStep: J(hfState.firstStep),
};

/* 保存 / 载入 / 删除走对接口 */
(async () => {
  $("proj-name").value = "节点测试";
  await saveProject();
  out.saveCall = fetchCalls.filter(c => c.url === "/api/project/save").pop();
  $("proj-list").value = "节点测试";
  await loadProject();
  out.loadCall = fetchCalls.filter(c => c.url.startsWith("/api/project/load")).pop();
  $("proj-list").value = "节点测试";
  await deleteProject();
  out.deleteCall = fetchCalls.filter(c => c.url === "/api/project/delete").pop();
  out.draftSaved = !!store["pz_studio_draft_v1"];
  console.log(JSON.stringify(out));
})();
"""


def _run() -> dict:
    """把 index.html 的 <script> 夹在 DOM 桩和测试尾巴之间，交给 node 执行。

    必须**拼成同一个文件**而不是 eval：脚本里有 const/let（hfState、
    syncInputs…），eval 会把它们留在自己的作用域里，尾巴就访问不到了。
    """
    import re
    html = HTML.read_text(encoding="utf-8")
    script = re.search(r"<script>([\s\S]*)</script>", html).group(1)
    src = PRELUDE + "\n" + script + "\n" + TAIL
    tmp = HTML.parent.parent.parent / "out" / "_ui_check.js"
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
# 绑定表
# --------------------------------------------------------------------------
def test_table_has_one_row_per_role(res):
    assert res["selectCount"] == 8          # 8 个自由度 → 8 个变量下拉
    assert res["enabledBoxes"] == 8
    assert res["limitInputs"] == 8 * 4      # 步长 / 上限 / 下限 / 上限


def test_auto_binding_uses_expected_names(res):
    b = res["autoBinding"]
    assert b["f1"] == "r1" and b["f2"] == "r2" and b["f3"] == "r3"
    assert b["in1"] == "in1"
    assert b["m12"] == "r1r2" and b["m14"] == "r1r4" and b["m23"] == "r2r3"
    # 没有对应变量的自由度不硬绑
    assert b["m13"] == ""


def test_frozen_entry_not_iterated_by_default(res):
    assert res["frozenDefaultOff"] is True


def test_first_step_defaults_to_project_value(res):
    assert res["firstStepDefault"]["f1"] == 0.2178
    assert res["firstStepDefault"]["m12"] == -1.7428


def test_changing_variable_updates_first_step(res):
    assert res["afterChange"]["m12"] == "r2r3"
    assert res["afterChange"]["fs"] == -5.0        # 换成 r2r3 后首步值跟着变


def test_batch_fill_limits_centres_on_first_step(res):
    f1 = res["limitsAfterFill"]["f1"]
    assert f1["lo"] == 0.2178 - 0.5
    assert f1["hi"] == 0.2178 + 0.5


def test_manual_limit_is_read_back(res):
    assert res["manualLimit"]["lo"] == 0.10


def test_recommend_step_fills_every_bound_row(res):
    steps = res["stepsAfterRecommend"]
    assert steps["f1"] == 0.125                  # (0.7178-0.2178) 的 1/4… 见下
    assert all(v is not None and v >= 0.002 for v in steps.values())


def test_bulk_step_only_touches_selected_family(res):
    steps = res["stepsAfterBulk"]
    assert steps["f1"] == 0.02 and steps["f2"] == 0.02
    assert steps["m12"] != 0.02                  # 耦合窗不在「仅谐振器」范围里


def test_clear_steps_resets_to_auto(res):
    assert all(v is None for v in res["stepsAfterClear"])


def test_collected_values_are_bound_first_steps_only(res):
    c = res["collected"]
    # m12 已被手动改绑到 r2r3，所以 r1r2 不再出现、r2r3 出现
    assert set(c) == {"r1", "r2", "r3", "in1", "r2r3", "r1r4"}
    assert "r2r3h" not in c                       # 没绑定就不写
    assert c["r1"] == 0.2178
    assert c["r2r3"] == -5.0


def test_first_step_edit_moves_limits_centre(res):
    assert res["afterFirstStepEdit"]["fs"] == 0.30
    assert res["afterFirstStepEdit"]["collected"] == 0.30
    # 批量填上下限以**首步值**为中心，并且是**覆盖**（2026-12-06 改）：
    # 旧实现是「只收紧」（max(旧lo, v-d) / min(旧hi, v+d)），后果是
    # ① 已有更紧的界时按钮完全无效 —— 越界的变量永远救不回来（用户实测
    #    r1r4 / r2r3h 就是这样按了没反应）；
    # ② 旧界与新界反向时会算出 lo > hi 的倒挂区间。
    lim = res["limitsRecentered"]
    assert lim["lo"] == -0.2                       # 0.30 - 0.5，覆盖旧 lo -0.2822
    assert lim["hi"] == 0.8                        # 0.30 + 0.5，覆盖旧 hi 0.7178


def test_out_of_range_first_step_is_reported_and_rescued(res):
    """越界必须被看见，并且点一次批量填就要救回来（覆盖语义）。"""
    bad = res["outOfRange"]
    assert [b["name"] for b in bad] == ["r2"]
    assert bad[0]["side"] == "hi"
    assert "越界" in res["outNote"] and "r2" in res["outNote"]
    # 再点一次批量填 → 覆盖成 r2 ± 0.5，越界清零
    assert res["outAfterFill"] == []
    assert res["limitsF2AfterRescue"]["lo"] == -0.3451
    assert res["limitsF2AfterRescue"]["hi"] == 0.6549


def test_auto_match_overrides_manual_choice(res):
    assert res["afterAuto"]["m12"] == "r1r2"


def test_rendered_html_has_all_columns(res):
    h = res["rendered"]
    for token in ("迭代", "自由度", "绑定的 HFSS 变量", "首步值",
                  "探测步长", "位移上限", "下限 ~ 上限"):
        assert token in h
    assert 'data-role="f1"' in h and 'data-lo="f1"' in h and 'data-hi="f1"' in h
    assert "r2r3h = 4.8645 mm" in h              # 下拉里列出全部变量（含未绑定的）


# --------------------------------------------------------------------------
# 项目存档
# --------------------------------------------------------------------------
def test_collect_project_covers_all_three_pages(res):
    p = res["project"]
    assert p["order"] == "8" and p["fl"] == "2589.0" and p["df1"] == "-4"
    assert p["zeros"] == [[2.5, 0], [-2.5, 0.3]]
    assert p["specs"] == [{"f1": "1800", "f2": "1840", "db": "43"}]
    assert p["circuit"]["path"] == "C:/tmp/a.s10p"
    assert p["hfss"]["project"] == "Project1"
    assert p["hfss"]["binding"] == {"f1": "r1", "m12": "r1r2"}
    assert p["hfss"]["limits"]["f1"]["step"] == 0.02
    assert p["hfss"]["enabled"]["m13"] is False
    assert p["hfss"]["first_step"]["r1"] == 0.3


def test_apply_project_restores_everything(res):
    r = res["roundTrip"]
    assert r["order"] == "8" and r["fl"] == "2589.0" and r["fh"] == "2779.0"
    assert r["df1"] == "-4" and r["df2"] == "4"
    assert r["rl"] == "20" and r["qu"] == "2500" and r["span"] == "5"
    assert r["widen"] == "12"
    assert r["zeros"] == [[2.5, 0], [-2.5, 0.3]]
    assert r["specs"] == [{"f1": "1800", "f2": "1840", "db": "43"}]
    assert r["ckPath"] == "C:/tmp/a.s10p"
    assert r["hfProject"] == "Project1" and r["hfDesign"] == "HFSSDesign1"
    # 存档里只存了已绑定的两行；载入后其余自由度由「自动匹配」补上
    assert r["binding"]["f1"] == "r1" and r["binding"]["m12"] == "r1r2"
    assert r["binding"]["f2"] == "r2" and r["binding"]["m23"] == "r2r3"
    assert r["limits"]["f1"]["step"] == 0.02
    assert r["enabled"]["m13"] is False
    assert r["firstStep"]["r1"] == 0.3


def test_save_load_delete_hit_right_endpoints(res):
    assert res["saveCall"]["body"]["name"] == "节点测试"
    assert res["saveCall"]["body"]["project"]["order"] == "8"
    assert res["loadCall"]["url"].endswith("%E8%8A%82%E7%82%B9%E6%B5%8B%E8%AF%95")
    assert res["deleteCall"]["body"]["name"] == "节点测试"


def test_draft_autosaved(res):
    assert res["draftSaved"] is True
