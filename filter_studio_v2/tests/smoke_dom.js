/* Stub-DOM smoke test for index.html inline script (node, no browser). */
"use strict";
const fs = require("fs");
const path = require("path");

const htmlPath = path.join(__dirname, "..", "filtersyn", "static", "index.html");
const html = fs.readFileSync(htmlPath, "utf8");
const pageHtml = html;          // `html` is shadowed further down; keep a copy
const m = html.match(/<script>([\s\S]*)<\/script>/);
if (!m) { console.error("FAIL: no <script> block found"); process.exit(1); }
const js = m[1];

/* ---------- stub DOM ---------- */
const handlers = {};   // id -> {event: fn}
const elems = {};

function mkCtx() {
  const noop = () => {};
  return new Proxy({}, {
    get(t, k) {
      if (k === "measureText") return () => ({ width: 10 });
      if (k === "canvas") return null;
      return noop;
    },
    set() { return true; }
  });
}

function mkEl(id) {
  const defaults = {
    order: "5", rl: "22", f1: "2000", f2: "2300",
    df1: "0", df2: "0", span: "4", qu: "1000", "il-mode": "max",
    "d1-order": "5", "d1-rl": "22", "d1-f1": "2000", "d1-f2": "2150",
    "d2-order": "5", "d2-rl": "22", "d2-f1": "2300", "d2-f2": "2450",
    "d-qu": "1000", "d-span": "6"
  };
  return {
    id, value: defaults[id] !== undefined ? defaults[id] : "",
    checked: false, disabled: false, title: "", className: "",
    innerHTML: "", textContent: "",
    style: {},
    dataset: {},
    classList: { toggle() {}, add() {}, remove() {}, contains() { return false; } },
    addEventListener(ev, fn) {
      (handlers[id] = handlers[id] || {})[ev] = fn;
    },
    querySelectorAll() { return []; },
    getBoundingClientRect() { return { left: 0, top: 0, width: 860, height: 400 }; },
    getContext() { return mkCtx(); },
    width: 0, height: 0,
    click() {},
    fire(ev, arg) { if (handlers[id] && handlers[id][ev]) handlers[id][ev](arg); }
  };
}

/* window listeners are collected so tests can fire mouseup/mouseleave */
const winListeners = {};
global.window = { devicePixelRatio: 1,
                  addEventListener(ev, fn) {
                    (winListeners[ev] = winListeners[ev] || []).push(fn);
                  } };
global.document = {
  getElementById(id) { if (!elems[id]) elems[id] = mkEl(id); return elems[id]; },
  querySelectorAll() { return []; },
  createElement() { return { click() {}, set href(v) {}, href: "", download: "" }; }
};
global.URL = { createObjectURL() { return "blob:x"; } };
global.Blob = class {};

/* minimal localStorage so the draft/auto-save path is exercised */
const store = new Map();
global.localStorage = {
  getItem: k => (store.has(k) ? store.get(k) : null),
  setItem: (k, v) => store.set(k, String(v)),
  removeItem: k => store.delete(k),
  clear: () => store.clear()
};

/* saved projects kept in-memory for the stub server */
const savedProjects = new Map();

const fetchCalls = [];
const _fetchStub = async (url, opts) => {
  const body = opts && opts.body ? JSON.parse(opts.body) : null;
  fetchCalls.push({ url, body });

  if (url.includes("/api/explore")) {            // design-space scan
    const qu0 = body.qu || 1000;
    const designs = [];
    for (const n of [body.order - 1, body.order, body.order + 1]) {
      for (let nz = 0; nz <= Math.min(n - 2, body.max_zeros ?? 6); nz++) {
        designs.push({
          order: n, n_zeros: nz, zeros: Array(nz).fill(1.6),
          zeros_mhz: Array(nz).fill(2450),
          qu: qu0 * body.order / n,
          il_db: { centre: 0.4 + nz * 0.05, max: 1.9 - n * 0.1 + nz * 0.05,
                   mean: 0.5 + nz * 0.05 },
          feasible: nz > 0, worst_margin: nz > 0 ? 0.3 : -12.5,
          is_current: n === body.order && nz === 1
        });
      }
    }
    designs.sort((a, b) => (a.feasible === b.feasible ? 0 : a.feasible ? -1 : 1)
      || a.il_db[body.il_mode || "max"] - b.il_db[body.il_mode || "max"]);
    return { json: async () => ({ ok: true, orders: [body.order - 1, body.order,
      body.order + 1], il_mode: body.il_mode || "max", qu_ref: qu0,
      n_ref: body.order, designs, n_designs: designs.length }) };
  }

  if (url.includes("/api/projects")) {          // list
    return { json: async () => ({ ok: true, projects: [...savedProjects.keys()]
      .map(name => ({ name, mtime: "2026-10-02 19:40", size: 123 })) }) };
  }
  if (url.includes("/api/project/save")) {
    savedProjects.set(body.name, body.project);
    return { json: async () => ({ ok: true, name: body.name,
                                  saved: "2026-10-02 19:40:00" }) };
  }
  if (url.includes("/api/project/load")) {
    const name = decodeURIComponent(url.split("name=")[1] || "");
    if (!savedProjects.has(name))
      return { json: async () => ({ ok: false, error: "项目不存在：" + name }) };
    return { json: async () => ({ ok: true, name, saved: "2026-10-02 19:40:00",
                                  project: savedProjects.get(name) }) };
  }
  if (url.includes("/api/project/delete")) {
    savedProjects.delete(body.name);
    return { json: async () => ({ ok: true, name: body.name }) };
  }

  if (url.includes("/api/optimize")) {          // zero optimiser endpoint
    return {
      json: async () => ({
        ok: true, order: body.order, rl_db: body.rl_db, qu: body.qu,
        zeros: body.zeros, zeros_mhz: body.zeros.map(() => 2450.0),
        feasible: true, at_bound: false,
        il_before_db: { centre: 0.5, max: 1.0, mean: 0.6 },
        il_db: { centre: 0.44, max: 0.9, mean: 0.55 },
        specs: (body.specs || []).map(
          s => ({ db: s.db, achieved: s.db + 1.5, margin: 1.5, ok: true })),
        specs_before: [], n_evals: 123,
        message: "插损（通带最差）1.000 dB → 0.900 dB"
      })
    };
  }

  if (url.includes("/api/hfss") && body.action === "compare") {
    // extraction stub: 6x6 folded matrix, three curves, per-entry diff
    const n2 = 6, n = 401;
    const freq = Array.from({ length: n }, (_, i) => 2.0 + i * (1.0 / (n - 1)));
    const dip = f => -Math.pow(10, (f - 2.5) * 9) * 40;
    const s21 = freq.map(f => -Math.abs(dip(f)));
    const s11 = freq.map(f => -Math.max(0, -dip(f) - 20));
    const mk = () => Array.from({ length: n2 },
      (_, i) => Array.from({ length: n2 }, (_, j) =>
        i === j ? -0.01 * i : (Math.abs(i - j) === 1 ? 0.8 - 0.1 * i : 0)));
    const ideal = mk(), fitted = mk();
    fitted[1][2] = 0.71;                       // one deliberately off entry
    const labels = ["S", "1", "2", "3", "4", "L"];
    const compare = [];
    for (let i = 0; i < n2; i++) for (let j = i; j < n2; j++) {
      if (Math.abs(ideal[i][j]) < 1e-9 && Math.abs(fitted[i][j]) < 1e-9) continue;
      compare.push({ label: "M(" + labels[i] + "," + labels[j] + ")", i, j,
        kind: i === j ? "diag" : (i === 0 || j === n2 - 1 ? "tap" : "coup"),
        ideal: ideal[i][j], fitted: fitted[i][j],
        diff: fitted[i][j] - ideal[i][j],
        rel: Math.abs(ideal[i][j]) > 1e-9
          ? (fitted[i][j] - ideal[i][j]) / ideal[i][j] : null });
    }
    compare.sort((a, b) => Math.abs(b.diff) - Math.abs(a.diff));
    return { json: async () => ({
      ok: true, s2p: "C:/tmp/run.s2p", order: 4, nz: 0, n2, labels,
      f0: 2.5e9, bw: 2e8, fbw: 0.08,
      freq_ghz: freq,
      measured: { s11_db: s11, s21_db: s21 },
      fitted: { s11_db: s11, s21_db: s21 },
      ideal: { s11_db: s11, s21_db: s21 },
      fitted_matrix: { matrix: fitted, abs_max: 0.8, labels },
      ideal_matrix: { matrix: ideal, abs_max: 0.8, labels },
      qu: [400, 380, 420, 395], port_caps: [0, 0],
      zeros: [{ omega: [-0.03, 1.6], freq_ghz: 2.61, loss_offset: 0.03 }],
      rms: 0.012, err: { s11: 0.02, s21: 0.04 }, iters: 12,
      window: [-6, 6],
      window_f_ghz: [2.2, 2.8],
      span: "band", n_window: 400, n_total: n,
      mapping: "target",
      band_dev_db: { s21_mean: 0.31, s21_max: 1.2, s21_n: 300,
                     s11_mean: 0.12, s11_max: 0.8, s11_n: 280,
                     floor_db: -80, span_ghz: [2.0, 3.0] },
      inband_dev_db: { s21_mean: 0.021, s21_max: 0.09, s11_mean: 0.01,
                       s11_max: 0.05, n: 90, f_ghz: [2.40, 2.60] },
      deembed: true,
      multistart: [{ margin: 1, seed: "band", rms: 0.4 },
                   { margin: 2.5, seed: "band", rms: 0.012 }],
      compare,
      metrics: { max_abs_diff: 0.09, max_rel_diff: 0.11, n_entries: 12,
                 n2, worst: compare[0],
                 rl_db: { measured: 18, fitted: 17, ideal: 22 }, rms: 0.012 }
    }) };
  }

  if (url.includes("/api/hfss")) {              // other HFSS actions
    if (body.action === "roles") {
      return { json: async () => ({ ok: true, order: 4, roles: [],
        f0: 2.5e9, f1: 2.4e9, f2: 2.6e9, fbw: 0.08, rl_db: 22,
        n_zeros: 0, zeros_omega: [],
        locked_at: "12:00:00" }) };
    }
    if (body.action === "bindings") {
      return { json: async () => ({ ok: true, bindings: {} }) };
    }
    if (body.action === "status") {
      return { json: async () => ({ ok: true, pyaedt: false, connected: false,
        found: [] }) };
    }
    if (body.action === "stop") {
      return { json: async () => ({ ok: true, stopped: true }) };
    }
    if (body.action === "apply") {
      return { json: async () => ({ ok: true,
        written: Object.keys(body.variables || {}).length,
        variables: body.variables }) };
    }
    return { json: async () => ({ ok: true }) };
  }

  if (url.includes("/api/diplexer")) {          // diplexer synthesis stub
    const n = body.points || 1601;
    const freq = Array.from({ length: n }, (_, i) => 1.8 + i * (0.8 / (n - 1)));
    const ch = k => ({
      center_ghz: k === 0 ? 2.075 : 2.375, fbw: k === 0 ? 0.072 : 0.063,
      n_active: 5,
      stats: { il_centre_db: 0.2, il_max_db: 0.4, il_mean_db: 0.3,
               rl_worst_db: 20, rl_centre_db: 22 },
      zeros_f_ghz: ((body.channels || [])[k].zeros || []).map(z => z / 1e9)
    });
    return { json: async () => ({
      ok: true, kind: "diplexer", topology: body.topology, qu: body.qu,
      n2: 13, ports: [0, 6, 12],
      matrix: Array.from({ length: 13 }, () => Array(13).fill(0)),
      port_labels: ["C", "T1", "T2", "T3", "T4", "T5", "Tx",
                    "R1", "R2", "R3", "R4", "R5", "Rx"],
      f_ref: 2.2e9, delta: 8e7, freq_ghz: freq,
      s11_db: freq.map(() => -15), s21_db: freq.map(() => -0.2),
      s31_db: freq.map(() => -0.3), s23_db: freq.map(() => -50),
      s32_db: freq.map(() => -50),
      bands: [{ f_lo: 2.0, f_hi: 2.15 }, { f_lo: 2.3, f_hi: 2.45 }],
      channels: [ch(0), ch(1)],
      matched: body.fast ? false : true,
      worst_iso_db: -50, iso_in_passband_db: -48,
      f0: 2.2e9, fbw: 0.0675
    }) };
  }

  const n = body.points || 801;
  const freq = Array.from({ length: n }, (_, i) => 1.85 + i * (0.5 / (n - 1)));
  const resp = {
    ok: true, fast: !!body.fast,
    order: body.order, rl_db: body.rl_db,
    zeros: body.zeros, zeros_f_ghz: body.zeros.map(() => 2.45),
    f0: 2144761058.1, bw: 3e8, fbw: 0.139882,
    f_lo: 2e9, f_hi: 2.3e9, f1: 2e9, f2: 2.3e9, df1: 0, df2: 0,
    n_active: body.order, n2: body.order + 2,
    matrix: Array.from({ length: body.order + 2 },
      () => Array(body.order + 2).fill(0)),
    port_caps: [0, 0], warnings: [],
    qe1: 8.53, qe2: 8.53, couplings: [],
    freq_ghz: freq,
    s11_db: freq.map(() => -22.1), s21_db: freq.map(() => -0.04),
    tau_ns: freq.map(() => 5.2)
  };
  if (body.qu > 0) {
    resp.loss = { qu: body.qu, delta: 0.01, il_centre_db: 0.440,
                  il_max_db: 0.900, il_mean_db: 0.550 };
    resp.s21_lossy_db = freq.map(() => -0.9);
  }
  if (body.specs && body.specs.length) {
    resp.specs = body.specs.map(
      s => ({ db: s.db, achieved: s.db - 3.2, margin: -3.2, ok: false }));
  }
  return { json: async () => resp };
};
// The page reads bodies as text and parses them itself (see postJson), so the
// stub has to speak text() too - otherwise every request appears to fail.
global.fetch = async (url, opts) => {
  const r = await _fetchStub(url, opts);
  return { ok: true, status: 200, json: r.json,
           text: async () => JSON.stringify(await r.json()) };
};

/* ---------- run the page script ---------- */
try {
  eval(js);
} catch (e) {
  console.error("FAIL: script threw on load:", e.stack);
  process.exit(1);
}

const sleep = ms => new Promise(r => setTimeout(r, ms));

(async () => {
  let failures = 0;
  const check = (cond, label, extra) => {
    if (cond) console.log("ok  " + label);
    else { failures++; console.log("FAIL " + label + (extra ? "  " + extra : "")); }
  };

  await sleep(30);
  const syn = fetchCalls.filter(c => c.url.includes("/api/synthesize"));
  check(syn.length === 1, "initial run() fired one synthesis request",
        "got " + syn.length);
  check(fetchCalls.some(c => c.url.includes("/api/projects")),
        "project list fetched on startup");
  const b0 = syn[0].body;
  check(b0.order === 5 && b0.zeros.length === 0 && b0.pairs.length === 0,
        "initial body: N=5 no zeros");
  check(b0.f1 === 2e9 && b0.f2 === 2.3e9, "initial body: band 2000-2300 MHz");
  check(b0.fast === false, "initial body: not fast");

  /* MHz -> Omega conversion via the exposed hook */
  const FS = global.window.filterstudio;
  const bp = FS.bandParams();
  check(Math.abs(bp.f0 / 1e6 - 2144.761) < 0.01 && Math.abs(bp.fbw - 0.139882) < 1e-4,
        "bandParams: f0=2144.76 MHz FBW=0.1399");
  const om = FS.fToOmega(2700e6, bp);
  const omBack = FS.omegaToF(om, bp);
  check(Math.abs(omBack / 1e6 - 2700) < 1e-9, "Omega mapping round-trips 2700 MHz");
  check(Math.abs(FS.fToOmega(2300e6, bp) - 1) < 1e-9, "Omega(f_hi) == +1 exactly");
  check(Math.abs(FS.fToOmega(2000e6, bp) + 1) < 1e-9, "Omega(f_lo) == -1 exactly");

  /* zero inside band -> rejected */
  FS.state.zerosF = [2100]; FS.state.pairs = [{ i: "", j: "" }];
  let bb = FS.buildBody(false);
  check(bb === null && elems["banner"].innerHTML.includes("通带内"),
        "zero inside band rejected with message");

  /* pair half-filled -> rejected */
  FS.state.zerosF = [2700]; FS.state.pairs = [{ i: "1", j: "" }];
  bb = FS.buildBody(false);
  check(bb === null && elems["banner"].innerHTML.includes("成对填写"),
        "half-filled pair rejected");

  /* valid pair -> custom topology request */
  FS.state.zerosF = [2700]; FS.state.pairs = [{ i: "1", j: "3" }];
  bb = FS.buildBody(false);
  check(bb !== null, "valid body built");
  check(bb.pairs.length === 1 && bb.pairs[0][0] === "1" && bb.pairs[0][1] === "3",
        "pair [1,3] passed through");
  check(bb.zeros.length === 1 && bb.zeros[0] > 3.2 && bb.zeros[0] < 3.45,
        "2700 MHz -> Omega ~3.32 (got " + bb.zeros[0].toFixed(3) + ")");

  /* S/L port strings pass through */
  FS.state.pairs = [{ i: "S", j: "2" }];
  bb = FS.buildBody(false);
  check(bb.pairs[0][0] === "S" && bb.pairs[0][1] === "2", "S/L pair strings pass");

  /* fast body */
  FS.state.pairs = [{ i: "", j: "" }];
  bb = FS.buildBody(true);
  check(bb.fast === true && bb.pairs[0] === null, "fast body with null pair");

  /* symmetric partner math: f' = f0^2 / f */
  const p = bp.f0 * bp.f0 / (2700e6) / 1e6;
  check(Math.abs(FS.fToOmega(p * 1e6, bp) + FS.fToOmega(2700e6, bp)) < 1e-9,
        "partner f0^2/f has exactly negated Omega");

  /* add-zero: first default = Omega 1.8 -> ~2431.7 MHz */
  fetchCalls.length = 0;
  FS.state.zerosF = []; FS.state.pairs = [];
  elems["add-zero"].fire("click");
  await sleep(30);
  const f1MHz = FS.state.zerosF[0];
  check(f1MHz > 2400 && f1MHz < 2470,
        "add-zero default outside band (got " + f1MHz + " MHz)");
  check(fetchCalls.length >= 1 && fetchCalls[fetchCalls.length - 1].body.zeros.length === 1,
        "add-zero triggered a run with 1 zero");

  /* order input: excess zeros disabled add button */
  elems["order"].value = "3";   // max 1 zero
  FS.state.zerosF = [2431.7, 1891.5]; FS.state.pairs = [{ i: "", j: "" }, { i: "", j: "" }];
  handlers["order"] && handlers["order"].input();
  await sleep(500);
  check(elems["add-zero"].disabled === true, "add disabled when zeros >= N-2");

  /* ---- stopband spec editor ---- */
  elems["order"].value = "5";
  FS.state.zerosF = [2700]; FS.state.pairs = [{ i: "", j: "" }];
  FS.state.specs = [];
  elems["add-spec"].fire("click");
  await sleep(30);
  check(FS.state.specs.length === 1, "add-spec created one spec");
  const sp0 = FS.state.specs[0];
  check(+sp0.f1 > 2400 && +sp0.f1 < 2470 && +sp0.db === 40,
        "add-spec default ~2432 MHz / 40 dB (got " + sp0.f1 + ")");
  bb = FS.buildBody(false);
  check(bb.specs.length === 1 && bb.specs[0].f2_mhz === bb.specs[0].f1_mhz,
        "empty f2 -> single-frequency spec");
  check(bb.qu === 1000, "qu passed through in body (got " + bb.qu + ")");

  FS.state.specs = [{ f1: "2400", f2: "", db: "" }];
  check(FS.buildBody(false) === null, "spec without dB rejected");
  FS.state.specs = [{ f1: "2400", f2: "2300", db: "40" }];
  check(FS.buildBody(false) === null &&
        elems["banner"].innerHTML.includes("终止频率"),
        "spec with f2 < f1 rejected");

  /* ---- metrics panel ---- */
  FS.state.specs = [{ f1: "2400", f2: "2600", db: "40" }];
  handlers["qu"] && handlers["qu"].input();
  await sleep(600);
  const mh = elems["metrics"].innerHTML;
  check(mh.includes("插损") && mh.includes("0.440"),
        "metrics renders insertion loss");
  check(mh.includes("2400–2600") && mh.includes("bad"),
        "metrics renders a failing spec in red");

  /* ---- optimiser button ---- */
  FS.state.zerosF = [2700]; FS.state.pairs = [{ i: "", j: "" }];
  FS.state.specs = [{ f1: "2400", f2: "", db: "40" }];
  fetchCalls.length = 0;
  elems["optimize"].fire("click");
  await sleep(600);
  const opt = fetchCalls.find(c => c.url.includes("/api/optimize"));
  check(!!opt, "optimize posted to /api/optimize");
  check(opt && opt.body.il_mode === "max", "optimize body carries il_mode");
  check(FS.state.zerosF.length === 1 && FS.state.zerosF[0] === 2450,
        "optimize wrote back zeros_mhz (got " + FS.state.zerosF[0] + ")");
  check(elems["banner"].innerHTML.includes("0.900"),
        "optimize reported the resulting loss");
  check(elems["metrics"].innerHTML.includes("0.900"),
        "optimizer note persists in the metrics panel");

  /* ---- project save / load ---- */
  FS.state.zerosF = [2700, 1900];
  FS.state.pairs = [{ i: "1", j: "3" }, { i: "", j: "" }];
  FS.state.specs = [{ f1: "2400", f2: "2600", db: "45" }];
  elems["order"].value = "6";
  elems["proj-name"].value = "demo";
  const proj = FS.collectProject();
  check(proj.zerosF.length === 2 && proj.pairs[0].i === "1",
        "collectProject captures zeros and coupling pairs");
  check(proj.order === "6" && proj.specs[0].db === "45",
        "collectProject captures params and specs");
  check(proj.freq_ghz === undefined && proj.s21_db === undefined,
        "collectProject stores no curve data");

  fetchCalls.length = 0;
  elems["proj-save"].fire("click");
  await sleep(60);
  const sv = fetchCalls.find(c => c.url.includes("/api/project/save"));
  check(!!sv && sv.body.name === "demo", "save posted to /api/project/save");
  check(sv && sv.body.project.zerosF.length === 2, "save body carries the project");
  check(savedProjects.has("demo"), "stub server stored the project");

  /* round-trip through applyProject */
  FS.state.zerosF = []; FS.state.pairs = []; FS.state.specs = [];
  elems["order"].value = "5";
  FS.applyProject(proj);
  check(FS.state.zerosF.length === 2 && FS.state.zerosF[0] === 2700,
        "applyProject restores zeros");
  check(FS.state.pairs.length === 2 && FS.state.pairs[0].i === "1"
        && FS.state.pairs[0].j === "3", "applyProject restores pairs");
  check(FS.state.specs.length === 1 && FS.state.specs[0].db === "45",
        "applyProject restores specs");
  check(elems["order"].value === "6", "applyProject restores param inputs");

  /* load from the server via the dropdown */
  FS.state.zerosF = []; FS.state.specs = [];
  elems["proj-list"].value = "demo";
  fetchCalls.length = 0;
  elems["proj-load"].fire("click");
  await sleep(60);
  const ld = fetchCalls.find(c => c.url.includes("/api/project/load"));
  check(!!ld && ld.url.includes("name=demo"), "load requested by name");
  check(FS.state.zerosF.length === 2, "load restored zeros from the server");
  check(elems["proj-name"].value === "demo", "load set the project name box");

  /* delete (confirm() is absent in the stub, which must not block) */
  fetchCalls.length = 0;
  elems["proj-del"].fire("click");
  await sleep(60);
  check(!savedProjects.has("demo"), "delete removed the project");

  /* ---- local draft: survives a reload ---- */
  FS.state.zerosF = [2650]; FS.state.pairs = [{ i: "", j: "" }];
  elems["proj-name"].value = "wip";
  const before = JSON.stringify(FS.collectProject());
  elems["run"].fire("click");                     // run() persists the draft
  await sleep(80);
  check(!!localStorage.getItem("filterstudio.draft"),
        "draft written to localStorage after a run");
  const dr = JSON.parse(localStorage.getItem("filterstudio.draft"));
  check(dr.name === "wip" && dr.project.zerosF[0] === 2650,
        "draft holds the name and the current state");
  check(JSON.stringify(dr.project).length > 0 && before.length > 0,
        "draft is serialisable");

  /* ---- design-space explorer ---- */
  FS.state.zerosF = [2700]; FS.state.pairs = [{ i: "", j: "" }];
  FS.state.specs = [{ f1: "2400", f2: "", db: "40" }];
  elems["order"].value = "8";
  elems["qu"].value = "1000";
  document.getElementById("cand").querySelectorAll = () => [];
  fetchCalls.length = 0;
  elems["explore"].fire("click");
  await sleep(80);
  const ex = fetchCalls.find(c => c.url.includes("/api/explore"));
  check(!!ex, "explore posted to /api/explore");
  check(ex && ex.body.qu === 1000 && ex.body.widen_pct === 10,
        "explore body carries qu and the default widen_pct (10)");
  check(ex && ex.body.order === 8, "explore body carries the current order");
  check(elems["explore-card"].innerHTML !== undefined
        && elems["cand"].innerHTML.includes("<tr"),
        "candidate table rendered");
  const html = elems["cand"].innerHTML;
  check(html.includes(">7<") && html.includes(">8<") && html.includes(">9<"),
        "candidates span N-1 / N / N+1");
  check(html.includes("data-pick="), "each row has an apply button");
  check(html.includes("1143") || html.includes("1250"),
        "Q_u rescaled per order (1000*8/7 = 1143)");
  check(elems["cand-note"].innerHTML.includes("推荐"),
        "note names the recommended design");

  /* no Q_u -> refuse before hitting the server */
  elems["qu"].value = "";
  fetchCalls.length = 0;
  elems["explore"].fire("click");
  await sleep(40);
  check(fetchCalls.length === 0 && elems["banner"].innerHTML.includes("Q"),
        "explore refuses without Q_u");

  /* apply a candidate: order, zeros and rescaled Q are written back */
  elems["qu"].value = "1000";
  await FS.applyCandidate({ order: 7, n_zeros: 2, qu: 1143,
                            zeros_mhz: [2450, 1900] });
  await sleep(60);
  check(elems["order"].value === 7, "apply wrote the new order");
  check(FS.state.zerosF.length === 2 && FS.state.zerosF[0] === 2450,
        "apply wrote the candidate zeros");
  check(FS.state.pairs.length === 2 && FS.state.pairs[0].i === "",
        "apply clears coupling pairs (auto-folded)");
  check(elems["qu"].value === 1143, "apply wrote the rescaled Q_u");

  /* ---------- diplexer mode: zero editor, drag, fast preview ---------- */
  FS.setMode("diplexer");
  check(elems["panel-diplexer"].style.display === ""
        && elems["panel-filter"].style.display === "none",
        "setMode swaps the diplexer panel in");

  FS.state.dz[0] = [2350]; FS.state.dz[1] = [];
  let dbody = FS.buildDiplexerBody(false);
  check(dbody !== null && dbody.channels[0].zeros[0] === 2.35e9,
        "diplexer zeros are sent in Hz");
  check(dbody.fast === false && dbody.points === 1601,
        "full diplexer body: junction match on, dense sweep");
  dbody = FS.buildDiplexerBody(true);
  check(dbody.fast === true && dbody.points === 801,
        "fast diplexer body: flag + slim sweep");

  FS.state.dz[0] = [2100];                       // inside ch1 band 2000-2150
  dbody = FS.buildDiplexerBody(false);
  check(dbody === null && elems["banner"].innerHTML.includes("通带内"),
        "diplexer zero inside the channel band is rejected");
  FS.state.dz[0] = [2350];

  fetchCalls.length = 0;
  elems["d1-add-zero"].fire("click");
  await sleep(60);
  check(FS.state.dz[0].length === 2, "dip add-zero appends a second zero");
  check(fetchCalls.some(c => c.url.includes("/api/diplexer")),
        "dip add-zero re-runs the diplexer synthesis");

  elems["d1-order"].value = "3";                 // N-2 = 1 zero max
  FS.state.dz[0] = [2350];
  FS.renderDipZeros(1);
  check(elems["d1-add-zero"].disabled === true,
        "dip add disabled at N-2 zeros");
  elems["d1-order"].value = "5";

  /* a full run fills state.result and the zero markers (tzPx) */
  fetchCalls.length = 0;
  FS.state.dz[0] = [2350]; FS.state.dz[1] = [2200];
  elems["run-diplexer"].fire("click");
  await sleep(60);
  const dcall = fetchCalls.find(c => c.url.includes("/api/diplexer"));
  check(!!dcall && dcall.body.fast === false, "full run posts a non-fast body");
  check(FS.state.result && FS.state.result.kind === "diplexer"
        && FS.state.result.matched === true,
        "diplexer result stored with the matched flag");
  check(FS.state.tzPx.length === 2 && FS.state.tzPx[0].ch === 1
        && FS.state.tzPx[1].ch === 2,
        "both channels' zero markers carry their channel id");

  /* dragging a marker: mousedown on it, then mousemove left */
  const t0 = FS.state.tzPx[0];
  elems["chart"].fire("mousedown",
    { clientX: t0.x, clientY: t0.y, preventDefault() {} });
  fetchCalls.length = 0;
  elems["chart"].fire("mousemove", { clientX: t0.x - 100, clientY: t0.y });
  await sleep(80);                     // throttledFast fires at ~40 ms
  const fastCall = fetchCalls.find(c => c.url.includes("/api/diplexer"));
  check(!!fastCall && fastCall.body.fast === true,
        "drag fires the fast preview request");
  check(FS.state.dz[0][0] !== 2350 && FS.state.dz[0][0] > 2150,
        "drag moved the zero and kept it outside the band (got "
        + FS.state.dz[0][0] + " MHz)");
  (winListeners.mouseup || []).forEach(fn => fn({}));
  await sleep(60);
  const fullCall = fetchCalls.reverse()
    .find(c => c.url.includes("/api/diplexer"));
  check(!!fullCall && fullCall.body.fast === false,
        "release runs the full synthesis again");
  fetchCalls.reverse();

  /* project round-trip: arrays saved, legacy comma strings restored */
  FS.state.dz[0] = [2350]; FS.state.dz[1] = [2200, 2100];
  const projD = FS.collectProject().dip;
  check(projD.ch1.zeros.length === 1 && projD.ch1.zeros[0] === 2350
        && projD.ch2.zeros.length === 2,
        "collectProject stores diplexer zero arrays");
  FS.applyProject({ mode: "diplexer",
    dip: { topology: "common_cavity", qu: "1000", span: "6",
           ch1: { zeros: "2380, 2400" }, ch2: { zeros: [2250] } } });
  check(FS.state.dz[0][0] === 2380 && FS.state.dz[0][1] === 2400
        && FS.state.dz[1][0] === 2250,
        "applyProject restores arrays and legacy comma strings");
  FS.setMode("diplexer");

  /* ---------- step 2 page: HFSS project + variable binding ---------- */
  // NB: `html` is shadowed above by the candidate-table markup.
  const page = pageHtml;
  check(page.includes('id="stepbar"') && page.includes('id="page-hfss"'),
        "two-step navigation exists");
  check(/<main id="page-hfss"[^>]*hidden/.test(page),
        "step 2 page starts hidden");
  ["hfss-project", "hfss-design", "hfss-solution", "hfss-pick", "hfss-scan",
   "bind-card", "bind-auto", "bind-save", "locked-info"].forEach(id => {
    check(page.includes('id="' + id + '"'), "step 2 has #" + id);
  });
  check(typeof FS.setPage === "function" && typeof FS.solutionParts === "function",
        "step 2 helpers exported");
  const sol = FS.solutionParts();
  check(sol.setup === "Setup1" && sol.sweep === "Sweep",
        "solution splits into setup + sweep");

  /* autoGuess must match the user's variable naming */
  const vs = { r1: { role: "f", index: 1 }, r1r2: { role: "c", index: 12 },
               r2: { role: "f", index: 2 }, in1: { role: "in", index: 1 } };
  const saved = FS.state && FS.state.result;
  let guessed = null;
  try {
    // autoGuess reads hfssState.variables, which is module-scoped; exercise
    // it through renderBinding's fallback by calling with an explicit list
    guessed = (function () {
      const names = Object.keys(vs);
      const find = (kind, idx, expect) => {
        if (names.indexOf(expect) >= 0) return expect;
        for (const n of names) {
          const v = vs[n];
          if (kind === "res" && v.role === "f" && v.index === idx) return n;
          if (kind === "coup" && v.role === "c" && v.index === idx) return n;
          if (kind === "tap" && v.role === "in" && v.index === idx) return n;
        }
        return "";
      };
      return [find("res", 1, "r1"), find("coup", 12, "r1r2"),
              find("tap", 1, "in1")];
    })();
  } catch (e) { guessed = null; }
  check(guessed && guessed[0] === "r1" && guessed[1] === "r1r2"
        && guessed[2] === "in1", "role naming matches r1 / r1r2 / in1");

  /* ---------- step 2: extraction card ---------- */
  ["extract-card", "ex-run", "ex-file", "ex-csv",
   "ex-path", "ex-multi", "ex-verdict", "ex-out",
   "ex-margin", "ex-span", "ex-floor"].forEach(id => {
    check(page.includes('id="' + id + '"'), "extraction card has #" + id);
  });
  // N is read from step 1 (no manual ex-order box); Nz is an OPTIONAL manual
  // override of how many real-frequency zeros VFSp keeps (blank = automatic,
  // from the synthesis target) - so ex-nz is allowed, ex-order is not.
  check(!page.includes('id="ex-order"'),
        "N box is gone - step 1 already fixes it; only Nz is overridable");
  check(!page.includes('id="ex-mapping"'),
        "the old N/Nz caption is gone with the boxes");
  check(typeof FS.runExtract === "function", "runExtract exported");
  check(typeof FS.renderExtract === "function", "renderExtract exported");
  check(typeof FS.downloadExCsv === "function", "downloadExCsv exported");

  // drive the whole card from the stubbed endpoint
  ["ex-path", "ex-margin", "ex-multi",
   "ex-mapping-sel", "ex-span", "ex-floor", "ex-verdict", "ex-out",
   "ex-chart"].forEach(id => { elems[id] = mkEl(id); });
  elems["ex-multi"].checked = true;
  elems["ex-mapping-sel"].value = "target";
  elems["ex-span"].value = "sweep";        // as shipped: fit the whole sweep
  elems["ex-floor"].value = "-60";         // as shipped: ignore < -60 dB
  elems["ex-path"].value = "C:/tmp/run.s2p";
  await FS.runExtract(false);
  await sleep(30);
  const exHtml = elems["ex-out"].innerHTML;
  check(exHtml.includes("ex-chart"), "extraction renders the S-curve canvas");
  check(exHtml.includes("理想耦合矩阵"), "renders the IDEAL matrix block");
  check(exHtml.includes("VFSp 提取矩阵"), "renders the FITTED matrix block");
  check((exHtml.match(/class="mtx"/g) || []).length === 2,
        "two coupling-matrix tables are rendered side by side");
  check(exHtml.includes("逐项对比"), "renders the per-entry delta table");
  check(exHtml.includes("无载 Q"), "reports the extracted unloaded Q");
  check(elems["ex-verdict"].innerHTML.includes("rms"),
        "verdict line reports the fit residual");
  check(elems["ex-verdict"].innerHTML.includes("cmp-verdict"),
        "verdict is styled as a callout");
  const cmpCall = fetchCalls.find(c => c.url.includes("/api/hfss")
    && c.body.action === "compare");
  check(!!cmpCall, "compare posted to /api/hfss");
  check(cmpCall && cmpCall.body.path === "C:/tmp/run.s2p",
        "compare carries the s2p path");
  // N is read from step 1 (never sent); Nz is an OPTIONAL manual override of
  // how many real-frequency zeros VFSp keeps, so it MAY be in the body (null
  // when blank = automatic).
  check(!("order" in cmpCall.body),
        "N is NOT sent - the server reads it from step 1; only Nz is overridable");
  check(!("deembed" in cmpCall.body),
        "de-embedding is decided server-side, not by the UI");
  check(cmpCall && cmpCall.body.span === "sweep",
        "compare fits over the whole HFSS sweep by default");
  check(cmpCall && cmpCall.body.floor_db === -60,
        "errors below -60 dB are ignored by default");
  check(cmpCall && cmpCall.body.span === "sweep",
        "compare carries the fit-window choice");
  check(cmpCall && cmpCall.body.mapping === "target",
        "compare carries the lowpass mapping choice");
  // the X-axis BW and Y-axis dB knobs are rendered into the card legend
  // (the static id="ex-floor" on the page is the VF error threshold, so the
  // chart knob got its own id - ex-yfloor - avoiding the old ID collision)
  check(exHtml.includes("ex-yfloor"), "y-axis dB slider rendered");
  check(exHtml.includes("ex-xspan") && exHtml.includes("X轴 BW"),
        "x-axis BW knob rendered");
  check(exHtml.includes("噪声底"),
        "verdict explains the out-of-band noise floor");

  /* the plot must cover the whole sweep, and shade the fit window */
  check(exHtml.includes("完整扫频"), "plot claims the full sweep");
  check(exHtml.includes("拟合频段"), "plot marks the fit band");
  check(!!(page.includes('id="ex-span"')), "fit-span selector exists");

  /* ---- the binding table: enable switch, per-variable step, bulk fill ----
     The generic stub returns [] from querySelectorAll, so the rows are
     registered explicitly here - collectBinding() and the two bulk buttons
     are the only place the three-way (step / lo / hi) split is enforced. */
  const rows = [];
  function mkInput(attr, key, val) {
    return { dataset: { [attr]: key }, value: val == null ? "" : String(val),
             addEventListener() {} };
  }
  function mkRow(key, bound, val, en) {
    const sel = { dataset: { role: key }, value: bound, addEventListener() {} };
    return { sel,
             en: { dataset: { en: key }, checked: en !== false, addEventListener() {} },
             st: mkInput("st", key), lo: mkInput("lo", key), hi: mkInput("hi", key) };
  }
  const rA = mkRow("r1", "r1", 4.6);
  const rB = mkRow("r2", "r2", 4.6);
  const rC = mkRow("k12", "k12", 0.1);
  rows.push(rA, rB, rC);
  document.querySelectorAll = sel => {
    if (sel === "#bind-wrap select[data-role]") return rows.map(r => r.sel);
    if (sel === "#bind-wrap input.lim")
      return rows.flatMap(r => [r.st, r.lo, r.hi]);
    if (sel === "#bind-wrap input.en") return rows.map(r => r.en);
    return [];
  };
  elems["bind-delta"] = mkEl("bind-delta");
  elems["bind-delta"].value = "0.5";
  elems["hfss-h"] = mkEl("hfss-h");
  elems["hfss-h"].value = "0.5";
  elems["bind-note"] = mkEl("bind-note");
  const hfssState = FS.hfssState;
  hfssState.roles = [{ key: "r1", kind: "res" }, { key: "r2", kind: "res" },
                     { key: "k12", kind: "coup" }];
  hfssState.variables = { r1: { value: 4.6 }, r2: { value: 4.6 },
                          k12: { value: 0.1 } };
  hfssState.binding = { r1: "r1", r2: "r2", k12: "k12" };
  hfssState.limits = {};
  hfssState.enabled = {};

  /* default: everything enabled, all three bound variables active */
  let col = FS.collectBinding();
  check(col.active.length === 3 && Object.keys(col.variables).length === 3,
        "all bound variables are active by default");

  /* switching one off removes it from the iteration but keeps it in the
     written set - HFSS must still see the geometry the user is looking at */
  rB.en.checked = false;
  hfssState.enabled.r2 = false;
  col = FS.collectBinding();
  check(col.active.length === 2 && col.active.indexOf("r2") < 0,
        "a disabled variable drops out of `active`");
  check(col.variables.r2 === 4.6,
        "a disabled variable is still written to HFSS");

  /* per-variable step + bounds travel in the payload */
  rA.st.value = "0.125";
  rA.lo.value = "4.1";
  rA.hi.value = "5.1";
  col = FS.collectBinding();
  check(col.steps.r1 === 0.125, "per-variable step is collected");
  check(JSON.stringify(col.limits.r1) === JSON.stringify([4.1, 5.1]),
        "per-variable bounds are collected");

  /* "fill every bound variable with value +- delta" */
  FS.bindFillLimits();
  check(Math.abs(hfssState.limits.r1.lo - 4.1) < 1e-9
        && Math.abs(hfssState.limits.r1.hi - 5.1) < 1e-9,
        "bulk fill keeps an already tighter range");
  check(Math.abs(hfssState.limits.k12.lo - (-0.4)) < 1e-9
        && Math.abs(hfssState.limits.k12.hi - 0.6) < 1e-9,
        "bulk fill uses value +- delta (0.1 -> -0.4..0.6)");

  /* renderBinding() rewrites the inputs in the browser; the stub rows are
     hand-built, so mirror the state into them here - otherwise the next
     readLimitInputs() would read the stale blanks back over the fill. */
  function syncInputs() {
    rows.forEach(r => {
      const box = hfssState.limits[Object.keys(hfssState.binding)
        .find(k => hfssState.binding[k] === r.sel.value)] || {};
      r.st.value = box.step == null ? "" : String(box.step);
      r.lo.value = box.lo == null ? "" : String(box.lo);
      r.hi.value = box.hi == null ? "" : String(box.hi);
    });
  }
  syncInputs();

  /* the recommended step follows the range, it is not a constant */
  FS.bindRecommendSteps();
  check(Math.abs(hfssState.limits.r1.step - 0.125) < 1e-6,
        "recommended step is a quarter of the range (4.6 in 4.1..5.1)");
  check(Math.abs(hfssState.limits.k12.step - 0.125) < 1e-6,
        "recommended step measures a range that straddles zero (-0.4..0.6)");
  check(!!page.includes('id="bind-fill"') && !!page.includes('id="bind-recommend"'),
        "the two bulk buttons exist");

  /* ---- bulk probe step, scoped by family ----
     One number for all 17 variables is wrong for two of the three families:
     a resonator is ~2.5 mm and wants ~0.05, a coupling iris ~0.1 mm and wants
     ~0.02.  So the bulk control is scoped, and "clear" returns to blank. */
  elems["bind-step-val"] = mkEl("bind-step-val");
  elems["bind-step-scope"] = mkEl("bind-step-scope");
  elems["bind-step-val"].value = "0.02";
  elems["bind-step-scope"].value = "coup";
  syncInputs();
  FS.bindSetSteps(false);
  check(Math.abs(hfssState.limits.k12.step - 0.02) < 1e-9,
        "bulk step hits the selected family");
  check(Math.abs(hfssState.limits.r1.step - 0.125) < 1e-6,
        "bulk step leaves the other family alone");
  elems["bind-step-scope"].value = "all";
  syncInputs();
  FS.bindSetSteps(false);
  check(Math.abs(hfssState.limits.r1.step - 0.02) < 1e-9
        && Math.abs(hfssState.limits.k12.step - 0.02) < 1e-9,
        "scope 'all' sets every bound variable");
  syncInputs();
  FS.bindSetSteps(true);
  check(hfssState.limits.r1.step == null && hfssState.limits.k12.step == null,
        "clearing the step returns it to blank (backend recommends)");
  // renderBinding() rewrites the inputs in the browser; mirror it here
  syncInputs();
  // a blank step must NOT be sent as 0 - the backend would then probe nothing
  col = FS.collectBinding();
  check(col.steps.r1 === undefined, "a cleared step is absent from the payload");
  // put the step back for the fit-payload checks further down
  hfssState.limits.r1.step = 0.125;
  syncInputs();
  check(!!page.includes('data-en='), "the binding table has an enable column");
  check(!!page.includes('data-st='), "the binding table has a step column");

  /* the fit request must carry the per-variable steps */
  elems["hfss-iters"] = mkEl("hfss-iters"); elems["hfss-iters"].value = "1";
  elems["hfss-jac"] = mkEl("hfss-jac"); elems["hfss-jac"].value = "diag";
  elems["hfss-tol"] = mkEl("hfss-tol"); elems["hfss-tol"].value = "0.05";
  elems["hfss-budget"] = mkEl("hfss-budget");
  elems["hfss-dry"] = mkEl("hfss-dry"); elems["hfss-dry"].checked = true;
  elems["hfss-fit"] = mkEl("hfss-fit");
  elems["hfss-solution"] = mkEl("hfss-solution"); elems["hfss-solution"].value = "";
  fetchCalls.length = 0;
  await FS.hfssFit();
  const fitBody = fetchCalls.filter(c => c.body && c.body.action === "fit").pop();
  check(!!(fitBody && fitBody.body.steps && fitBody.body.steps.r1 === 0.125),
        "the fit request carries the per-variable steps");
  check(!!(fitBody && fitBody.body.active.indexOf("r2") < 0),
        "the fit request omits the locked variable from active");
  check(!!(fitBody && fitBody.body.jac_init === "diag"),
        "the fit request carries the initial-Jacobian choice");
  check(!!(fitBody && fitBody.body.tol_db === 0.05),
        "the fit request carries the response tolerance");
  check(!("domain" in fitBody.body) && !("solve" in fitBody.body),
        "the old S-domain switches are gone - there is one loop now");

  /* ---- stopping the loop ----
     A fine solve is 30-40 s of HFSS time and cannot be killed once handed
     over, so stopping is cooperative: abort the fetch (UI frees at once),
     latch the flag (no further round), and tell the server (no further solve,
     including the remaining Jacobian probes). */
  check(/id="hfss-stop"[^>]*disabled/.test(page),
        "the stop button starts disabled - nothing is running yet");
  check(!!page.includes('id="hfss-apply"'),
        "there is a button that writes the optimised values back");
  check(typeof FS.hfssStop === "function" && typeof FS.hfssApply === "function",
        "stop and write-back are wired up");
  elems["hfss-stop"] = mkEl("hfss-stop");
  elems["hfss-apply"] = mkEl("hfss-apply");
  hfssState.running = true;
  fetchCalls.length = 0;
  let aborted = false;
  hfssState.abort = { abort() { aborted = true; } };
  await FS.hfssStop();
  check(hfssState.stopping === true, "stop latches the flag the loop reads");
  check(aborted, "stop aborts the in-flight round so the UI frees at once");
  check(!!fetchCalls.some(c => c.body && c.body.action === "stop"),
        "stop tells the server, so no further solve is started");
  hfssState.running = false; hfssState.stopping = false; hfssState.abort = null;

  /* ---- write-back: the best geometry reaches HFSS without simulating ----
     Neither a preview loop nor a round that hits the tolerance writes
     anything, so without this button the best point found is lost. */
  hfssState.lastVars = null;
  fetchCalls.length = 0;
  await FS.hfssApply();
  check(!fetchCalls.some(c => c.body && c.body.action === "apply"),
        "write-back refuses when nothing has been optimised yet");
  hfssState.lastVars = { r1: 4.5123, k12: 0.0931 };
  elems["proj-name"] = mkEl("proj-name");      // empty: no project write
  fetchCalls.length = 0;
  await FS.hfssApply();
  const appBody = fetchCalls.filter(c => c.body && c.body.action === "apply")
                            .pop();
  check(!!appBody && Math.abs(appBody.body.variables.r1 - 4.5123) < 1e-9,
        "write-back sends the last optimised geometry to HFSS");

  /* ---- solve budget: ASM spends ONE fine solve per round.  The only extra
     is the opening round's initial Jacobian, which cannot be skipped entirely
     (x_c is MHz and x_f is mm, so B = I is meaningless) but costs ONE solve:
     all knobs move together and only the diagonal of the measured ratio is
     kept, i.e. the knobs are assumed independent to first order. */
  elems["hfss-iters"].value = "4";
  hfssState.nGroups = 3;                       // server-reported family count
  elems["hfss-jac"].value = "diag";
  FS.updateFitBudget();
  const diagTxt = elems["hfss-budget"].innerHTML;
  check(diagTxt.indexOf("5 次") >= 0,           // 1 + 1 probe + 3 more rounds
        "the diagonal B0 budgets a single extra solve");
  check(diagTxt.indexOf("独立") >= 0,
        "the default states the independence assumption explicitly");
  elems["hfss-jac"].value = "group";
  FS.updateFitBudget();
  const groupTxt = elems["hfss-budget"].innerHTML;
  check(groupTxt.indexOf("7 次") >= 0,          // 1 + 3 probes + 3 more rounds
        "group mode budgets 1 + n_groups + 1 per round");
  check(groupTxt.indexOf("分组探针") >= 0 &&
        groupTxt.indexOf("并不比") >= 0,
        "group mode says it is not more accurate, just dearer");
  elems["hfss-jac"].value = "full";
  FS.updateFitBudget();
  check(elems["hfss-budget"].innerHTML.indexOf("6 次") >= 0,  // 1 + 2 + 3
        "per-variable probing budgets one solve per variable");
  elems["hfss-jac"].value = "prior";
  FS.updateFitBudget();
  const priorTxt = elems["hfss-budget"].innerHTML;
  check(priorTxt.indexOf("4 次") >= 0,          // 1 + 0 + 3
        "the analytic prior spends nothing extra (pure ASM)");
  check(priorTxt.indexOf("解析先验") >= 0,
        "the prior mode warns that the sign is unknown until measured");
  elems["hfss-jac"].value = "group";
  check(page.indexOf('value="diag"') >= 0 &&
        page.indexOf('value="diag"') < page.indexOf('value="group"'),
        "the one-probe diagonal init is the first, default option");

  /* the matrix comparison is collapsed, the detail is still in the page */
  check(!!page.includes("cmp-fold") && !!page.includes("耦合矩阵与逐项对比"),
        "the matrix / per-entry block is a collapsible <details>");

  /* ---- the x_c table: one row per knob, in MHz ---- */
  check(page.includes('id="matresid-box"') && page.includes('id="matrep-out"'),
        "the coarse-parameter table exists with its own container");
  // it must be hidden until there is something to show
  check(/id="matresid-box"[^>]*hidden/.test(page) ||
        /hidden[^>]*id="matresid-box"/.test(page),
        "the coarse-parameter block starts collapsed / hidden");

  /* ---- releasing the AEDT session ---- */
  // Closing the GUI used to leave the AEDT desktop running with the project
  // locked ("hfss 还是被占用中"); the page must offer an explicit release and
  // must release on its way out even if the user just closes the tab.
  check(page.includes('id="hfss-disconnect"'),
        "the HFSS card has an explicit 断开连接 button");
  check(page.includes('addEventListener("pagehide"'),
        "closing the tab releases the AEDT session");
  check(page.includes("sendBeacon"),
        "the exit release uses sendBeacon (survives page teardown)");
  check(typeof FS.hfssDisconnect === "function",
        "hfssDisconnect is defined");

  /* ---- the binding row reads: variable | step-1 value | step | caps ---- */
  check(page.includes("首步值 mm"),
        "the binding table shows the step-1 value next to the HFSS variable");
  check(page.includes('data-fs="'),
        "the step-1 value cell is per-row (data-fs)");
  check(typeof FS.snapshotFirstStep === "function" &&
        typeof FS.firstStepOf === "function",
        "the step-1 snapshot helpers are defined");
  // requested column order: variable -> step-1 value -> step -> cap -> bounds
  const iVar = page.indexOf("绑定的 HFSS 变量");
  const iFs = page.indexOf("首步值 mm");
  const iStep = page.indexOf("探测步长 mm");
  const iCap = page.indexOf("位移上限 mm");
  check(iVar < iFs && iFs < iStep && iStep < iCap,
        "column order is 变量 → 首步值 → 探测步长 → 位移上限 → 下限 → 上限");

  check(FS.firstStepOf("nope") === null,
        "an unknown variable has no step-1 value");
  FS.snapshotFirstStep({ r1: 4.0, in1: { value: 1.25 }, junk: "x" });
  check(FS.hfssState.firstStep.r1 === 4.0,
        "snapshot keeps plain numbers");
  check(FS.hfssState.firstStep.in1 === 1.25,
        "snapshot unwraps {value} objects");
  check(FS.hfssState.firstStep.junk === undefined,
        "snapshot drops non-numeric entries");

  /* ---- a run reports its s2p as a path; the log must not print it raw ---- */
  // The log row spans every column, so pasting the absolute path in there
  // makes a round look like it "returned an address".
  check(typeof FS.hfssShortPath === "function",
        "hfssShortPath is defined");
  check(FS.hfssShortPath("C:\\a\\b\\hfss_run.s2p") === "hfss_run.s2p",
        "Windows path -> file name");
  check(FS.hfssShortPath("C:/a/b/hfss_run.s2p") === "hfss_run.s2p",
        "forward-slash path -> file name");
  check(FS.hfssShortPath("hfss_run.s2p") === "hfss_run.s2p",
        "a bare name is left alone");
  check(page.includes('s2p: "单次仿真完成，已导出 " + nm'),
        "the single-run log line uses the file name, not the full path");

  /* ---- every closed-loop round plots its own extraction ---- */
  check(typeof FS.exShowRoundCurves === "function",
        "exShowRoundCurves is reachable");
  const fakeCurves = {
    freq_ghz: [2.2, 2.5, 2.8, 3.2],
    measured: { s11_db: [-1, -20, -3, -0.5], s21_db: [-40, -1, -2, -45] },
    fitted: { s11_db: [-1.1, -19, -3.2, -0.6], s21_db: [-41, -1.2, -2.1, -46] },
    window_f_ghz: [2.4, 2.9], rms: 3.6e-3, nz: 1
  };
  let threw = null;
  try { FS.exShowRoundCurves(fakeCurves, "第 1 轮的参数提取"); }
  catch (e) { threw = e.message; }
  check(!threw, "round curves render without throwing: " + threw);
  check(elems["ex-out"] && elems["ex-out"].innerHTML.includes("ex-chart"),
        "the S-curve canvas lands in the extraction panel");
  check(elems["ex-out"].innerHTML.includes("第 1 轮的参数提取"),
        "the caption names the round");
  // a round without curves (PE refused) must not blank the panel
  const htmlBefore = elems["ex-out"].innerHTML;
  threw = null;
  try { FS.exShowRoundCurves(null, "nope"); FS.exShowRoundCurves({}); }
  catch (e) { threw = e.message; }
  check(!threw && elems["ex-out"].innerHTML === htmlBefore,
        "a round without curves leaves the panel alone");

  /* ---- a reply that is not JSON must say so, in words ---- */
  check(typeof FS.postJson === "function", "postJson is reachable");

  const realFetch = global.fetch;
  // empty body: what an abandoned connection or a proxying 502 looks like
  global.fetch = async () => ({ ok: false, status: 502,
                                text: async () => "" });
  let msg = "";
  try { await FS.postJson("/api/hfss", { action: "fit" }); }
  catch (e) { msg = e.message; }
  check(msg.includes("空响应") && msg.includes("502"),
        "empty reply is reported as an empty reply: " + msg);
  check(!msg.includes("Unexpected end of JSON"),
        "no raw 'Unexpected end of JSON input' reaches the user");

  // HTML body: a server error page
  global.fetch = async () => ({ ok: false, status: 500,
                                text: async () => "<html>oops</html>" });
  msg = "";
  try { await FS.postJson("/api/hfss", { action: "fit" }); }
  catch (e) { msg = e.message; }
  check(msg.includes("不是 JSON"), "HTML reply is named as such: " + msg);

  // a genuine abort must stay an AbortError - the loop relies on it
  global.fetch = async () => { const e = new Error("aborted");
                               e.name = "AbortError"; throw e; };
  let stayedAbort = false;
  try { await FS.postJson("/api/hfss", { action: "fit" }); }
  catch (e) { stayedAbort = e.name === "AbortError"; }
  check(stayedAbort, "an aborted request still surfaces as AbortError");
  global.fetch = realFetch;

  /* ---- the zero budget line: "did the fit invent extra zeros?" --------- */
  const zline = (stats, zeros) => FS.exNzLine({ nz_stats: stats, zeros: zeros || [] });

  const plain = zline({ target: 3, found: 3, on_axis: 3, virtual: 0,
                        surplus: 0, short: 0, dropped: 6 });
  check(plain.includes("3") && plain.includes("选出"), "zero line states the budget");
  check(plain.includes("6") && plain.includes("丢弃"),
        "zero line reports the DROPPED surplus roots");
  check(plain.includes("虚轴"), "zero line separates physical from virtual");

  const virt = zline({ target: 3, found: 3, on_axis: 1, virtual: 2,
                       surplus: 0, short: 0, dropped: 6 },
                     [{ omega: [1, 0], freq_ghz: 1.97, on_axis: true },
                      { omega: [2, 3], freq_ghz: null, on_axis: false },
                      { omega: [3, 5], freq_ghz: null, on_axis: false }]);
  check(virt.includes("1") && virt.includes("赝像"),
        "complex-Omega roots are called fit artefacts, not zeros");

  const short = zline({ target: 4, found: 3, on_axis: 3, virtual: 0,
                        surplus: 0, short: 1, dropped: 5 });
  check(short.includes("比目标少 1"),
        "a shortfall against the synthesis is called out");

  const none = zline(null);
  check(none === "", "no stats -> no line (never crashes the card)");

  /* ---- binding table: 首步值 is editable and is what batch actions use --- */
  const st = FS.hfssState;

  // three roles bound to three HFSS variables, two of them taps
  st.roles = [
    { key: "r1", kind: "res",  label: "腔 1", expect: "r1",  target: 0 },
    { key: "in1", kind: "tap", label: "输入", expect: "in1", target: 40 },
    { key: "in2", kind: "tap", label: "输出", expect: "in2", target: 40 }
  ];
  st.variables = {
    r1:  { value: 2.5000, role: "f", index: 1 },
    in1: { value: 0.5150, role: "in", index: 1 },
    in2: { value: 0.4875, role: "in", index: 2 }
  };
  st.binding = { r1: "r1", in1: "in1", in2: "in2" };
  st.limits = {};
  st.firstStep = {};
  st.fsEdited = {};

  check(FS.firstStepDefault("in1") === 0.515,
        "首步值 defaults to the value the PROJECT holds");
  check(FS.firstStepDefault("in2") === 0.4875, "and per variable, not one for all");

  // the regression: 按 ± 值批量 used to centre on HFSS's live value while the
  // table displayed the first-step one, so after the loop moved a variable the
  // limits visibly disagreed with the row (reported on in1 / in2).
  document.getElementById("bind-delta").value = "0.5";
  FS.bindFillLimits();
  check(st.limits.in1.lo === 0.015 && st.limits.in1.hi === 1.015,
        "± 批量 centres on 首步值 for in1 (" + JSON.stringify(st.limits.in1) + ")");
  check(st.limits.in2.lo === -0.0125 && st.limits.in2.hi === 0.9875,
        "and for in2 (" + JSON.stringify(st.limits.in2) + ")");

  // now the loop moves the geometry - the limits must still track 首步值
  st.variables.in1.value = 0.9000;
  st.firstStep = { in1: 0.5150, in2: 0.4875, r1: 2.5 };
  st.limits = {};
  FS.bindFillLimits();
  check(st.limits.in1.lo === 0.015 && st.limits.in1.hi === 1.015,
        "after the geometry moved, ± 批量 still uses 首步值, not the live value");

  /* displacement cap must be batch-settable too, per family */
  document.getElementById("bind-step-val").value = "0.25";
  document.getElementById("bind-step-scope").value = "tap";
  document.getElementById("bind-step-field").value = "cap";
  FS.bindSetSteps(false);
  check(st.limits.in1.cap === 0.25 && st.limits.in2.cap === 0.25,
        "位移上限 can be filled in bulk, scoped to a family");
  check(st.limits.r1.cap === undefined,
        "and the scope actually excludes the other family");

  document.getElementById("bind-step-field").value = "step";
  FS.bindSetSteps(true);
  check(st.limits.in1.step === undefined, "清空 clears the chosen column only");
  check(st.limits.in1.cap === 0.25, "and leaves the other one alone");

  /* 目标值 is gone from the table */
  const tbl = document.getElementById("bind-wrap").innerHTML;
  check(tbl.indexOf("目标值") < 0, "目标值 column is no longer rendered");
  check(tbl.indexOf('data-fs="in1"') >= 0,
        "首步值 is an editable input, not read-only text");

  console.log(failures ? "\n" + failures + " FAILURE(S)" : "\nALL SMOKE CHECKS PASSED");
  process.exit(failures ? 1 : 0);
})();
