"""Synthesis GUI server (stdlib HTTP only - no external dependencies).

Serves a single-page synthesis UI plus a JSON API on top of
filtersyn.generalized.  Designed for intranet deployment:

    python -m filtersyn.gui_server                        # 127.0.0.1:8765
    python -m filtersyn.gui_server --host 0.0.0.0 --port 8080

API:
    POST /api/synthesize
        {"order": 5, "rl_db": 22,
         "zeros": [1.5, -1.8],        # normalized Omega, |Omega| > 1
         "pairs": [[1, 3], null],     # per-zero coupling nodes [i, j]
                                       # (1-based resonators, "S"/"L" ports);
                                       # any non-null entry switches the
                                       # synthesis to the prescribed topology
         "f1": 2e9, "f2": 2.3e9,     # band edges (Hz), preferred over f0/bw
         "df1": -1e6, "df2": 1e6,    # band widening offsets (Hz)
         "span_bw": 4, "points": 801,
         "fast": true}                # polynomial response only (drag preview,
                                       # skips matrix synthesis, < 10 ms)

    Stopband specs and loss (accepted by both endpoints):
        "specs": [{"f1_mhz": 2400, "f2_mhz": 2600, "db": 45}, ...]
                                     # required attenuation over a band
                                     # (f2_mhz omitted -> single frequency)
        "qu": 500                    # unloaded Q; insertion loss is the
                                     # lossless polynomial evaluated at
                                     # s = 1/(Qu*FBW) + j*Omega

    POST /api/optimize
        Same fields plus "il_mode": "max"|"centre"|"mean".  Keeps the order
        and the NUMBER of zeros fixed and moves them to minimize insertion
        loss while satisfying every stopband spec.  Returns the optimized
        zeros (Omega and MHz), the loss before/after and the spec margins.

    Projects (plain JSON files under projects/):
        GET  /api/projects                 -> {"projects": [{name, mtime, ...}]}
        POST /api/project/save   {"name", "project"}
        GET  /api/project/load?name=NAME
        POST /api/project/delete {"name"}
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile

# Single-threaded BLAS.  The heavy paths here (diplexer S-parameter sweeps,
# LM Jacobians) are thousands of SMALL np.linalg.inv calls; multi-threaded
# BLAS gives no speed-up for them and has been observed to segfault on this
# machine.  Must be set before numpy is first imported.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import atexit
import json
import math
import re
import signal
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from .generalized import generalized_polynomials, synthesize_general
from .optimizer import (CWG_Q_MODELS, GUARD_DB, Band, evaluate_specs,
                        explore_designs, loss_delta, lossy_s21,
                        optimize_zeros, optimize_zeros_band, passband_loss)
from .topology import synthesize_custom
from .diplexer import diplexer_response, synthesize_diplexer

STATIC_DIR = Path(__file__).resolve().parent / "static"

# Projects live next to the package (filter_studio/projects/) so the files
# are easy to back up or copy to a colleague.
PROJECT_DIR = Path(__file__).resolve().parent.parent / "projects"
PROJECT_SUFFIX = ".json"
# The most recent single-filter synthesis, so the s2p calibration endpoint can
# default its targets (f0 / Q) to whatever the user last designed.
last_synthesis = {}
# letters, digits, CJK, space, _ - . ( ) - no separators, no traversal
_NAME_RE = re.compile(r"^[^/\\:*?\"<>|]+$")
_MAX_PROJECT_BYTES = 2 * 1024 * 1024


def _omega_to_f(omega: float, f0: float, fbw: float) -> float:
    """Normalized lowpass frequency -> physical frequency (positive root).

    Inverts omega = (f/f0 - f0/f) / FBW  =>  f = f0 * (w/2 + sqrt(w^2/4+1)),
    with w = omega * FBW.
    """
    x = omega * fbw / 2.0
    return f0 * (x + math.sqrt(x * x + 1.0))


def _f_to_omega(f_hz: float, f0: float, fbw: float) -> float:
    """Physical frequency -> normalized lowpass frequency."""
    return (f_hz / f0 - f0 / f_hz) / fbw


def _band(req: dict):
    """Resolve the band from f1/f2 (+ widening) or the f0/bw fallback."""
    if "f1" in req and "f2" in req:
        f1 = float(req["f1"])
        f2 = float(req["f2"])
        df1 = float(req.get("df1", 0.0))
        df2 = float(req.get("df2", 0.0))
        if f1 <= 0 or f2 <= 0:
            raise ValueError("边频必须为正数")
        if f2 <= f1:
            raise ValueError("f2 必须大于 f1（上边频在下）")
        f_lo = f1 + df1
        f_hi = f2 + df2
        if f_lo <= 0:
            raise ValueError("外扩后下边频为负：请减小 f1 的外扩量")
        if f_hi <= f_lo:
            raise ValueError("外扩后 f_hi ≤ f_lo：请调整外扩量")
        f0 = math.sqrt(f_lo * f_hi)
        bw = f_hi - f_lo
    else:
        f0 = float(req.get("f0", 1e9))
        bw = float(req.get("bw", 1e8))
        f_lo, f_hi = f0 - bw / 2.0, f0 + bw / 2.0
        df1 = df2 = 0.0
        f1, f2 = f_lo, f_hi
    return f0, bw, bw / f0, f_lo, f_hi, f1, f2, df1, df2


def _opt_mhz(v):
    """MHz field -> float, or None when left blank.

    0 counts as blank: an empty <input type=number> and a stray 0 typed into
    the "stop" box both mean "not specified", never a real 0 MHz spec.
    """
    if v is None or v == "" or v is False:
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"无法解析为数值：{v!r}")
    return None if x == 0.0 else x


def _parse_specs_hz(req: dict):
    """Stopband specs in MHz -> [(f_lo_hz, f_hi_hz, db), ...] (validated)."""
    raw = req.get("specs") or []
    out = []
    for k, s in enumerate(raw, 1):
        if not isinstance(s, dict):
            raise ValueError(f"第 {k} 条带外抑制指标格式错误 {s!r}："
                             "需要 {f1_mhz, f2_mhz, db}")
        try:
            a = _opt_mhz(s.get("f1_mhz"))
            b = _opt_mhz(s.get("f2_mhz"))
            db = _opt_mhz(s.get("db"))
        except ValueError as exc:
            raise ValueError(f"第 {k} 条带外抑制指标：{exc}")
        if a is None:
            raise ValueError(f"第 {k} 条带外抑制指标缺少起始频率（起 MHz）")
        if b is None:
            b = a                      # single-point spec
        if db is None:
            raise ValueError(f"第 {k} 条带外抑制指标缺少抑制要求（dB）")
        if a <= 0 or b <= 0:
            raise ValueError(
                f"第 {k} 条带外抑制指标频率必须为正数"
                f"（收到 起 {a:g} MHz，止 {b:g} MHz；"
                "“止”留空即表示单点频率）")
        if b < a:
            raise ValueError(f"第 {k} 条抑制指标频段 {a:g}–{b:g} MHz 上限小于下限")
        if not 0.0 < db < 200.0:
            raise ValueError(f"第 {k} 条抑制指标 {db:g} dB 无效（应在 0–200 dB 之间）")
        out.append((a * 1e6, b * 1e6, db))
    return out


def _parse_specs(req: dict, f0: float, fbw: float):
    """Stopband specs in MHz -> [(omega_lo, omega_hi, db), ...]."""
    out = []
    for k, (a, b, db) in enumerate(_parse_specs_hz(req), 1):
        oa, ob = _f_to_omega(a, f0, fbw), _f_to_omega(b, f0, fbw)
        if min(abs(oa), abs(ob)) < 1.0:
            raise ValueError(
                f"第 {k} 条抑制指标 {a / 1e6:g}–{b / 1e6:g} MHz 落在通带内："
                "指标必须位于通带之外"
                f"（当前边频 {f0 - fbw * f0 / 2:.0f}–{f0 + fbw * f0 / 2:.0f} "
                f"Hz 之外）")
        out.append((min(oa, ob), max(oa, ob), db))
    return out


def _req_omega(req: dict, f0: float, fbw: float):
    """Omega of the REQUIRED band f1..f2 inside the (possibly widened)
    design band, or None when the design band is not widened."""
    df1 = float(req.get("df1", 0.0) or 0.0)
    df2 = float(req.get("df2", 0.0) or 0.0)
    if df1 == 0.0 and df2 == 0.0:
        return None
    if "f1" not in req or "f2" not in req:
        return None
    a, b = _f_to_omega(float(req["f1"]), f0, fbw), _f_to_omega(float(req["f2"]), f0, fbw)
    return (min(a, b), max(a, b))


def _metrics(polys, specs_om, qu, fbw, omega=None, req_omega=None):
    """Insertion loss at the given Q_u + stopband spec evaluation.

    `req_omega` = (Omega of f1, Omega of f2) when the design band has been
    widened beyond the required band: the loss is then reported over both,
    because only the required band is comparable between designs.
    """
    out = {}
    delta = loss_delta(qu, fbw)
    if delta > 0:
        c, mx, mean = passband_loss(polys, delta)
        out["loss"] = {"qu": float(qu), "delta": float(delta),
                       "il_centre_db": c, "il_max_db": mx,
                       "il_mean_db": mean}
        if req_omega is not None:
            rc, rx, rn = passband_loss(polys, delta, *req_omega)
            out["loss_req"] = {"il_centre_db": rc, "il_max_db": rx,
                               "il_mean_db": rn}
        if omega is not None:
            out["s21_lossy_db"] = _db(lossy_s21(polys, omega, delta)).tolist()
    if specs_om:
        out["specs"] = evaluate_specs(polys, specs_om, delta)
    return out


def _db(x):
    return 20.0 * np.log10(np.maximum(np.abs(x), 1e-300))


def _parse_edge(e):
    """Edge spec: number or 'S'/'s' -> 0, 'L'/'l' -> 'L' (resolved later)."""
    if isinstance(e, str):
        t = e.strip().lower()
        if t == "s":
            return 0
        if t == "l":
            return "L"
        return int(t)
    if isinstance(e, bool):
        raise ValueError(f"非法节点编号 {e!r}")
    if isinstance(e, float):
        if not e.is_integer():
            raise ValueError(f"节点编号必须为整数：{e}")
        e = int(e)
    return int(e)


def synthesize_request(req: dict) -> dict:
    """Validate request, run the synthesis, build the JSON payload."""
    order = int(req.get("order", 5))
    rl = float(req.get("rl_db", 22.0))
    topology = str(req.get("topology", "folded"))
    zeros = [float(z) for z in req.get("zeros", [])]
    span = float(req.get("span_bw", 4.0))
    pts = int(req.get("points", 1601))
    custom_edges = list(req.get("custom_edges", []))
    pairs = list(req.get("pairs", []))
    fast = bool(req.get("fast"))
    qu = float(req.get("qu", 0.0) or 0.0)

    # ---- band edges: f1/f2 (+ offsets) preferred, f0/bw fallback --------
    f0, bw, fbw, f_lo, f_hi, f1, f2, df1, df2 = _band(req)

    # ---- validation (user-facing messages) ----------------------------
    if not 2 <= order <= 12:
        raise ValueError("阶数 N 必须在 2–12 之间")
    if not 5.0 <= rl <= 45.0:
        raise ValueError("回波损耗 RL 必须在 5–45 dB 之间")
    if topology not in ("folded", "arrow", "direct", "custom"):
        raise ValueError("拓扑必须为 folded / arrow / direct / custom")
    if f0 <= 0 or bw <= 0:
        raise ValueError("f0 和 BW 必须为正数")
    if bw >= f0:
        raise ValueError("带宽必须小于 f0（相对带宽 FBW < 1）")
    if not 0.5 <= span <= 40.0:
        raise ValueError("显示范围必须在 0.5–40 倍带宽之间")
    if len(zeros) > order - 2:
        raise ValueError(f"有限传输零点最多 {order - 2} 个（N−2），当前 {len(zeros)} 个")
    for z in zeros:
        if abs(z) <= 1.0:
            raise ValueError(f"传输零点 |Ω| = {abs(z):.4g} 无效：必须 |Ω| > 1（1 = 通带边沿）")
    if topology == "direct" and (zeros or pairs):
        raise ValueError("direct 拓扑不支持有限零点；请清空零点或改用 folded / 自定义耦合")
    if qu < 0:
        raise ValueError("无载 Q 必须为正数")
    pts = max(101, min(pts, 4001))
    specs_om = _parse_specs(req, f0, fbw)

    # ---- zero coupling-node pairs -> prescribed-topology edges ----------
    if pairs and len(pairs) != len(zeros):
        raise ValueError("pairs 数量必须与零点数一致")
    pair_edges = []
    for p in pairs:
        if not p:
            continue
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            raise ValueError(f"零点耦合节点格式错误 {p!r}：应为 [i, j]，如 [1, 3]")
        if p[0] is None or p[1] is None:
            raise ValueError("零点的耦合节点 i、j 需成对填写（或都留空）")
        try:
            i, j = _parse_edge(p[0]), _parse_edge(p[1])
        except (TypeError, ValueError):
            raise ValueError(f"无法解析零点耦合节点 {p!r}：节点为 1..N 的谐振器编号，"
                            "或 S / L 表示源 / 负载端口")
        pair_edges.append((i, j))
    if pair_edges and topology == "direct":
        topology = "custom"

    # ---- fast mode: polynomial response only (drag preview) -------------
    span = min(span, 0.95 * f0 / bw)             # keep f > 0
    if fast:
        polys = generalized_polynomials(order, rl, zeros)
        f = np.linspace(f0 - span * bw, f0 + span * bw, pts)
        omega = (f / f0 - f0 / f) / fbw
        s = 1j * omega
        s11 = polys.s11(s)
        s21 = polys.s21(s)
        phi = np.unwrap(np.angle(s21))
        tau = -np.gradient(phi, 2.0 * np.pi * f)
        zeros_f = [_omega_to_f(z, f0, fbw) / 1e9 for z in zeros]
        return {
            "ok": True, "fast": True,
            "order": order, "rl_db": rl,
            "zeros": zeros, "zeros_f_ghz": zeros_f,
            "f0": f0, "bw": bw, "fbw": fbw,
            "f_lo": f_lo, "f_hi": f_hi, "f1": f1, "f2": f2,
            "df1": df1, "df2": df2,
            "freq_ghz": (f / 1e9).tolist(),
            "s11_db": _db(s11).tolist(),
            "s21_db": _db(s21).tolist(),
            "tau_ns": (tau * 1e9).tolist(),
            "warnings": [],
            **_metrics(polys, specs_om, qu, fbw, omega, _req_omega(req, f0, fbw)),
        }

    # ---- synthesis ------------------------------------------------------
    edges_resolved = []
    topo_pattern = None                   # classified TopoPattern (unified module)
    if pair_edges:
        syn = synthesize_custom(order, rl, zeros, pair_edges)
        topology = "custom"
        edges_resolved = list(syn.edges)
    elif topology == "custom":
        edges = []
        for e in custom_edges:
            try:
                i, j = _parse_edge(e[0]), _parse_edge(e[1])
            except (TypeError, ValueError, IndexError):
                raise ValueError(f"无法解析耦合边 {e!r}：格式应为 [\"1-3\"] 两元素数组")
            edges.append((i, j))
        if not edges:
            raise ValueError("自定义拓扑需要至少一条旁路耦合，如 1-3")
        syn = synthesize_custom(order, rl, zeros, edges)
        edges_resolved = list(syn.edges)
    else:
        syn = synthesize_general(order, rl, zeros, topology=topology)
    topo_pattern = getattr(syn, "pattern", None)
    m = syn.matrix
    warn = list(syn.warnings)
    n2 = m.shape[0]

    # ---- response sweep (physical frequency grid) ------------------------
    f = np.linspace(f0 - span * bw, f0 + span * bw, pts)
    omega = (f / f0 - f0 / f) / fbw
    s11, s21 = syn.response(omega)

    # group delay of S21 w.r.t. physical angular frequency
    phi = np.unwrap(np.angle(s21))
    tau = -np.gradient(phi, 2.0 * np.pi * f)     # seconds

    # ---- external Q and coupling coefficients ---------------------------
    qe1 = 1.0 / (fbw * m[0, 1] ** 2)
    qe2 = 1.0 / (fbw * m[n2 - 1, n2 - 2] ** 2)

    couplings = []
    for i in range(n2):
        for j in range(i + 1, n2):
            if abs(m[i, j]) > 1e-6:
                couplings.append({"i": i, "j": j,
                                  "m": float(m[i, j]),
                                  "k": float(m[i, j] * fbw)})

    zeros_f = [_omega_to_f(z, f0, fbw) / 1e9 for z in zeros]

    # remember this design so the s2p calibration can default its targets
    last_synthesis.clear()
    last_synthesis.update({"f0": f0, "qu": qu, "order": order, "fbw": fbw,
                           "f1": f1, "f2": f2, "rl_db": rl,
                           "zeros": [float(z) for z in zeros],
                           "matrix": [[float(v) for v in row] for row in m],
                           "port_caps": [float(syn.port_caps[0]),
                                         float(syn.port_caps[1])],
                           # the user-prescribed bypass coupling edges so
                           # VFSp can later align its extracted folded
                           # canonical matrix to the same topology via
                           # similarity rotations (Cameron §11.5)
                           "pair_edges": [[int(e[0]), int(e[1])]
                                           for e in edges_resolved],
                           # classified topology (coupling_matrix module):
                           # the unified label the extraction side re-uses
                           "topo_kind": (topo_pattern.kind
                                         if topo_pattern is not None else None),
                           "topo_name": (topo_pattern.name_cn
                                         if topo_pattern is not None else None),
                           "locked_at": datetime.now().strftime("%H:%M:%S")})
    _save_last_synthesis()

    # ---- CWG physical mapping (derived, no dimension inputs) -------------
    physical = None
    if qu > 0:
        try:
            from .physical import cwg_geometry
            g = cwg_geometry(order=order, f0_hz=f0, q_loaded=qu,
                             couplings=m, qe=0.5 * (qe1 + qe2))
            physical = g.to_dict()
        except Exception:                      # never block the synthesis
            physical = None

    return {
        "ok": True,
        "order": order,
        "rl_db": rl,
        "topology": topology,
        "topology_kind": (topo_pattern.kind
                          if topo_pattern is not None else topology),
        "topology_name": (topo_pattern.name_cn
                          if topo_pattern is not None else None),
        "zeros": zeros,
        "custom_edges": edges_resolved,
        "f0": f0,
        "bw": bw,
        "fbw": fbw,
        "f_lo": f_lo,
        "f_hi": f_hi,
        "f1": f1,
        "f2": f2,
        "df1": df1,
        "df2": df2,
        "n_active": syn.n_active,
        "n2": n2,
        "matrix": [[float(v) for v in row] for row in m],
        "port_caps": [float(syn.port_caps[0]), float(syn.port_caps[1])],
        "warnings": warn,
        "qe1": float(qe1),
        "qe2": float(qe2),
        "couplings": couplings,
        "zeros_f_ghz": zeros_f,
        "freq_ghz": (f / 1e9).tolist(),
        "s11_db": _db(s11).tolist(),
        "s21_db": _db(s21).tolist(),
        "tau_ns": (tau * 1e9).tolist(),
        "physical": physical,
        **_metrics(generalized_polynomials(order, rl, zeros),
                   specs_om, qu, fbw, omega, _req_omega(req, f0, fbw)),
    }


def optimize_request(req: dict) -> dict:
    """Move the transmission zeros to minimize insertion loss at the given Q.

    Order and zero count stay fixed (they come from the current design);
    only the zero positions move, subject to every stopband spec.
    """
    order = int(req.get("order", 5))
    rl = float(req.get("rl_db", 22.0))
    zeros = [float(z) for z in req.get("zeros", [])]
    qu = float(req.get("qu", 0.0) or 0.0)
    il_mode = str(req.get("il_mode", "max"))
    if il_mode not in ("max", "centre", "mean"):
        raise ValueError("优化目标必须为 max / centre / mean")
    if not 2 <= order <= 12:
        raise ValueError("阶数 N 必须在 2–12 之间")
    if not 5.0 <= rl <= 45.0:
        raise ValueError("回波损耗 RL 必须在 5–45 dB 之间")
    if qu <= 0:
        raise ValueError("请先填写无载 Q（Q_u）再优化插损")

    f0, bw, fbw, f_lo, f_hi, f1, f2, df1, df2 = _band(req)
    if f0 <= 0 or bw <= 0 or bw >= f0:
        raise ValueError("带宽设置无效：FBW 必须小于 1")
    if len(zeros) > order - 2:
        raise ValueError(f"有限传输零点最多 {order - 2} 个（N−2），当前 {len(zeros)} 个")
    for z in zeros:
        if abs(z) <= 1.0:
            raise ValueError(f"传输零点 |Ω| = {abs(z):.4g} 无效：必须 |Ω| > 1")
    specs_om = _parse_specs(req, f0, fbw)

    # ---- optional: widen the design band as well ------------------------
    # IL ~ 1/FBW, so a wider design band loses less - but the stopband specs
    # are pinned to fixed frequencies and get harder, so the widening is a
    # variable the optimizer solves for, not a fixed margin.
    widen_pct = float(req.get("widen_pct", 0.0) or 0.0)
    if widen_pct < 0 or widen_pct > 100:
        raise ValueError("通带展宽上限必须在 0–100% BW 之间")
    w_max = widen_pct / 100.0 * (f2 - f1)
    band = None
    if w_max > 0:
        band = Band(f1, f2, _parse_specs_hz(req), qu)
        res = optimize_zeros_band(order, rl, zeros, band, il_mode=il_mode,
                                  widen_max=w_max,
                                  widen_start=(max(0.0, -df1), max(0.0, df2)))
    else:
        delta = loss_delta(qu, fbw)
        res = optimize_zeros(order, rl, zeros, specs_om, delta, il_mode=il_mode)

    # the zeros live in the normalized domain of the (possibly widened) band
    f0_out = float(res.get("f0", f0))
    fbw_out = float(res.get("fbw", fbw))
    z_mhz = [_omega_to_f(z, f0_out, fbw_out) / 1e6 for z in res["zeros"]]
    return {
        "ok": True,
        "order": order,
        "rl_db": rl,
        "qu": qu,
        "zeros": res["zeros"],
        "zeros_mhz": z_mhz,
        "widen_mhz": [v / 1e6 for v in res.get("widen", (0.0, 0.0))],
        "widen_pct": widen_pct,
        "df1": -res.get("widen", (0.0, 0.0))[0] / 1e6,
        "df2": res.get("widen", (0.0, 0.0))[1] / 1e6,
        "il_design_db": res.get("il_design_db", res["il_db"]),
        "il_design_before_db": res.get("il_design_before_db",
                                       res["il_before_db"]),
        "feasible": res["feasible"],
        "feasible_before": res["feasible_before"],
        "at_bound": res["at_bound"],
        "il_mode": res["il_mode"],
        "il_before_db": res["il_before_db"],
        "il_db": res["il_db"],
        "specs": res["specs"],
        "specs_before": res["specs_before"],
        "n_evals": res["n_evals"],
        "message": res["message"],
        "guard_db": res.get("guard_db", GUARD_DB),
        "f_lo": float(res.get("f_lo", f_lo)),
        "f_hi": float(res.get("f_hi", f_hi)),
        "f0": f0_out, "fbw": fbw_out,
        "fbw_before": float(res.get("fbw_before", fbw)),
    }


# ---------------------------------------------------------------- diplexer
def _synth_channel(ch: dict):
    """Synthesise one diplexer channel from its request dict.

    Returns (syn, f0, fbw, f_lo, f_hi) using a geometric centre, so the two
    channels can be re-referenced onto a common frequency axis.
    """
    order = int(ch.get("order", 5))
    rl = float(ch.get("rl_db", 22.0))
    if not 2 <= order <= 12:
        raise ValueError("双工器通道阶数 N 必须在 2–12 之间")
    if not 5.0 <= rl <= 45.0:
        raise ValueError("双工器通道回波损耗 RL 必须在 5–45 dB 之间")
    f1 = float(ch.get("f1", 0.0)); f2 = float(ch.get("f2", 0.0))
    if f1 <= 0 or f2 <= 0 or f2 <= f1:
        raise ValueError("双工器通道边频无效：需 f₂ > f₁ > 0（单位 Hz）")
    zeros_hz = [float(z) for z in ch.get("zeros", []) or []]
    f0 = math.sqrt(f1 * f2)
    bw = f2 - f1
    fbw = bw / f0
    zeros = [_f_to_omega(z, f0, fbw) for z in zeros_hz]
    for z_hz, z_om in zip(zeros_hz, zeros):
        if abs(z_om) <= 1.0:
            raise ValueError(
                f"通道零点 {z_hz / 1e6:g} MHz 落在通带内：必须低于 f₁ 或高于 f₂")
    if len(zeros) > order - 2:
        raise ValueError(f"通道有限传输零点最多 {order - 2} 个（N−2），当前 {len(zeros)} 个")

    # ---- optional coupling-node pairs per zero (same convention as the
    # single-filter page: [i, j] with 1..N = resonators, S/L = source/load;
    # e.g. [1, 3] = 1-3 CT, [1, 3] + [1, 4] together = CQ) -----------------
    pairs = ch.get("pairs") or []
    if pairs and len(pairs) != len(zeros):
        raise ValueError("通道 pairs 数量必须与零点数一致")
    pair_edges = []
    for p in pairs:
        if not p:
            continue
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            raise ValueError(f"零点耦合节点格式错误 {p!r}：应为 [i, j]，如 [1, 3]")
        if p[0] in (None, "") or p[1] in (None, ""):
            raise ValueError("零点的耦合节点 i、j 需成对填写（或都留空）")
        try:
            i, j = _parse_edge(p[0]), _parse_edge(p[1])
        except (TypeError, ValueError):
            raise ValueError(f"无法解析零点耦合节点 {p!r}：节点为 1..N 的谐振器编号，"
                            "或 S / L 表示源 / 负载端口")
        pair_edges.append((i, j))
    if pair_edges:
        syn = synthesize_custom(order, rl, zeros, pair_edges)
    else:
        syn = synthesize_general(order, rl, zeros, topology="folded")
    return syn, f0, fbw, f1, f2


def _diplexer_fast_response(channels, pts, topology="parallel",
                            cavity_fast=None):
    """CST-style real-time preview, evaluated AT THE JUNCTION NETWORK LEVEL.

    Each channel contributes its port input impedance
        z_k(f) = (1 + S11_k) / (1 - S11_k)
    from its Chebyshev polynomials evaluated on the channel's OWN exact
    geometric axis (no axis warping -> every notch lands exactly on its
    dragged frequency).  The junction is then solved as a small nodal
    network (couplings are admittance inverters):

      parallel       the channels hang directly on the common node:
                     z_in = z1 || z2, S11 = (z_in-1)/(z_in+1)
      common_cavity  port --Rc-- [cavity tank on the global axis]
                             --tau1-> z1, --tau2-> z2
                     (tau_k = t_k/Rs_k, from the last full fit via the
                      request's cavity_fast, else the centre-transparent
                      allocation)

    This reproduces the physical CROSS-CHANNEL LOADING: a zero of one
    channel that presents a short at the junction also notches the OTHER
    channel, and power conservation |S11|^2+|S21|^2+|S31|^2 = 1 holds
    exactly (lossless junction).  A few numpy ops per point (sub-10 ms),
    and the polynomial response does not depend on the i/j node assignment,
    so the preview is exact w.r.t. prescribed CT/CQ pairs too.  Isolation
    S23/S32 stays the t21*t31 back-through-product estimate.
    """
    chs = []
    for ch in channels:
        order = int(ch.get("order", 5))
        rl = float(ch.get("rl_db", 22.0))
        if not 2 <= order <= 12:
            raise ValueError("双工器通道阶数 N 必须在 2–12 之间")
        if not 5.0 <= rl <= 45.0:
            raise ValueError("双工器通道回波损耗 RL 必须在 5–45 dB 之间")
        f1 = float(ch.get("f1", 0.0)); f2 = float(ch.get("f2", 0.0))
        if f1 <= 0 or f2 <= 0 or f2 <= f1:
            raise ValueError("双工器通道边频无效：需 f₂ > f₁ > 0（单位 Hz）")
        f0 = math.sqrt(f1 * f2)
        bw = f2 - f1
        fbw = bw / f0
        zeros_hz = [float(z) for z in ch.get("zeros", []) or []]
        zeros = [_f_to_omega(z, f0, fbw) for z in zeros_hz]
        if len(zeros) > order - 2:
            raise ValueError(
                f"通道有限传输零点最多 {order - 2} 个（N−2），当前 {len(zeros)} 个")
        chs.append((order, rl, f0, fbw, f1, f2, zeros, zeros_hz))

    (n1, rl1, c1, fbw1, lo1, hi1, z1o, z1hz) = chs[0]
    (n2, rl2, c2, fbw2, lo2, hi2, z2o, z2hz) = chs[1]
    lo = min(c1, c2)
    hi = max(c1, c2)
    span = 1.6 * max(abs(c1 - c2), c1 * fbw1, c2 * fbw2)
    freq = np.linspace(lo - span, hi + span, pts)

    # each channel on its own exact geometric axis
    s1 = 1j * (freq / c1 - c1 / freq) / fbw1
    s2 = 1j * (freq / c2 - c2 / freq) / fbw2
    p1 = generalized_polynomials(n1, rl1, z1o)
    p2 = generalized_polynomials(n2, rl2, z2o)
    g1 = p1.s11(s1)
    g2 = p2.s11(s2)
    t1c = np.abs(p1.s21(s1))
    t2c = np.abs(p2.s21(s2))
    z1 = (1.0 + g1) / (1.0 - g1 + 1e-30)   # port-plane input impedances
    z2 = (1.0 + g2) / (1.0 - g2 + 1e-30)

    # global axis for the common-cavity node (same convention as the full path)
    f_ref = 0.5 * (c1 + c2)
    delta = 0.25 * (fbw1 + fbw2) * f_ref
    if topology == "common_cavity":
        if cavity_fast and len(cavity_fast) == 4:
            rc, tau1, tau2, xc = [float(v) for v in cavity_fast]
        else:
            d1e = (f_ref - c1) / delta
            d2e = (f_ref - c2) / delta
            rc = math.hypot(d1e, d2e) or 1.0
            tau1, tau2, xc = d1e / rc, d2e / rc, 0.0
        ycav = (1j * ((freq - f_ref) / delta + xc)
                + tau1 * tau1 / z1 + tau2 * tau2 / z2)
        det = ycav + rc * rc
        vcav = -1j * rc / det
        v0 = ycav / det                       # port-node wave
        s11c = 2.0 * v0 - 1.0
        p21 = 4.0 * np.abs(vcav) ** 2 * np.real(tau1 * tau1 / z1)
        p31 = 4.0 * np.abs(vcav) ** 2 * np.real(tau2 * tau2 / z2)
    else:
        y1 = 1.0 / z1
        y2 = 1.0 / z2
        v0 = 1.0 / (1.0 + y1 + y2)
        s11c = 2.0 * v0 - 1.0
        p21 = 4.0 * np.abs(v0) ** 2 * np.real(y1)
        p31 = 4.0 * np.abs(v0) ** 2 * np.real(y2)

    s21 = 20.0 * np.log10(np.maximum(np.sqrt(np.clip(p21, 0.0, None)), 1e-300))
    s31 = 20.0 * np.log10(np.maximum(np.sqrt(np.clip(p31, 0.0, None)), 1e-300))
    s11 = 20.0 * np.log10(np.maximum(np.abs(s11c), 1e-300))
    iso = 20.0 * np.log10(np.maximum(t1c * t2c, 1e-300))

    m1 = (freq >= lo1) & (freq <= hi1)
    m2 = (freq >= lo2) & (freq <= hi2)

    def band_stats(mask, s_trans, s_ret):
        if not mask.any():
            return None
        il = -s_trans[mask]
        rl_ = -s_ret[mask]
        c = int(np.argmin(np.abs(freq[mask] - freq[mask].mean())))
        return {"il_centre_db": float(il[c]), "il_max_db": float(il.max()),
                "il_mean_db": float(il.mean()),
                "rl_worst_db": float(rl_.min()),
                "rl_centre_db": float(rl_[c])}

    worst_iso = float(iso.max())
    if m1.any() or m2.any():
        iso_pb = float(max(iso[m1].max() if m1.any() else -1e300,
                           iso[m2].max() if m2.any() else -1e300))
    else:
        iso_pb = worst_iso
    return {
        "ok": True, "kind": "diplexer", "fast": True, "topology": topology,
        "matched": False,
        "freq_ghz": (freq / 1e9).tolist(),
        "s11_db": [float(v) for v in s11],
        "s21_db": [float(v) for v in s21],
        "s31_db": [float(v) for v in s31],
        "s23_db": [float(v) for v in iso],
        "s32_db": [float(v) for v in iso],
        "bands": [{"f_lo": lo1 / 1e9, "f_hi": hi1 / 1e9},
                  {"f_lo": lo2 / 1e9, "f_hi": hi2 / 1e9}],
        "channels": [
            {"center_ghz": c1 / 1e9, "fbw": fbw1, "n_active": n1,
             "stats": band_stats(m1, s21, s11),
             "zeros_f_ghz": [z / 1e9 for z in z1hz]},
            {"center_ghz": c2 / 1e9, "fbw": fbw2, "n_active": n2,
             "stats": band_stats(m2, s31, s11),
             "zeros_f_ghz": [z / 1e9 for z in z2hz]},
        ],
        "worst_iso_db": worst_iso, "iso_in_passband_db": iso_pb,
        "f0": math.sqrt(c1 * c2), "fbw": (fbw1 + fbw2) / 2.0,
    }


def diplexer_request(req: dict) -> dict:
    """Synthesise a 2-channel diplexer from two single-filter channels.

    Request (kind="diplexer"):
        {"topology": "parallel" | "common_cavity",
         "qu": 1000, "show_loss": true, "span_bw": 6, "points": 1601,
         "channels": [{"order","rl_db","f1","f2","zeros"}, {...}]}

    Returns 3-port S-parameters (S11 / S21=common→ch1 / S31=common→ch2 /
    S23 isolation) over a frequency sweep spanning both passbands, plus the
    merged coupling matrix, port labels, per-channel passband loss/return
    loss and the worst channel-to-channel isolation.
    """
    topology = str(req.get("topology", "parallel"))
    if topology not in ("parallel", "common_cavity"):
        raise ValueError("双工器拓扑必须为 parallel / common_cavity")
    channels = req.get("channels") or []
    if len(channels) != 2:
        raise ValueError("双工器需要恰好两个通道")
    qu = float(req.get("qu", 0.0) or 0.0)
    if qu < 0:
        raise ValueError("无载 Q 必须为正数")
    span = float(req.get("span_bw", 6.0))
    if not 0.5 <= span <= 40.0:
        raise ValueError("显示范围必须在 0.5–40 倍带宽之间")
    pts = int(req.get("points", 1601))
    pts = max(201, min(pts, 4001))
    # fast=True = the drag-preview path: skip the junction LM match (the
    # naive merge is milliseconds) and let the caller slim the sweep.  An
    # explicit match_junction in the request still wins.
    fast = bool(req.get("fast", False))
    match_junction = bool(req.get("match_junction", not fast))
    if fast:
        # CST-style real-time preview: polynomial response only, the merged
        # matrix / metrics cards stay from the last full run client-side.
        return _diplexer_fast_response(channels, pts, topology=topology,
                                       cavity_fast=req.get("cavity_fast"))

    syn1, c1, fbw1, lo1, hi1 = _synth_channel(channels[0])
    syn2, c2, fbw2, lo2, hi2 = _synth_channel(channels[1])
    zeros_hz = [[float(z) for z in (ch.get("zeros") or [])]
                for ch in channels]

    res = synthesize_diplexer(syn1, syn2, c1, fbw1, c2, fbw2,
                              topology=topology, n_sweep=pts,
                              match_junction=match_junction)
    M, ports = res["matrix"], res["ports"]
    f_ref, delta = res["f_ref"], res["delta"]
    n2 = M.shape[0]

    # effort="fine": the ~10 s refinement stage on top of the ~2 s draft -
    # LS re-fit of junction+chain DOF, IRLS rounds that push the WORST
    # in-band |S11| up (least squares only equalises the mean), then a
    # dense-grid polish.  Only meaningful when the junction was matched.
    effort = str(req.get("effort", "draft"))
    bands_hz = [(lo1, hi1), (lo2, hi2)]
    refined = False
    if effort == "fine" and res.get("matched") and match_junction:
        from .diplexer import refine_diplexer
        try:
            M, rinfo = refine_diplexer(
                M, ports, res["omega_nodes"], res["freq"], bands_hz,
                cavity=(topology == "common_cavity"))
            res["matrix"] = M
            refined = True
        except np.linalg.LinAlgError:
            pass                      # keep the draft matrix
    if topology == "common_cavity":
        # cavity_fast must follow the (possibly refined) matrix - the drag
        # preview is driven from it
        Rs1 = float(np.asarray(syn1.matrix)[0, 1])
        Rs2 = float(np.asarray(syn2.matrix)[0, 1])
        cc = M.shape[0] - 1
        res["cavity_fast"] = [float(M[0, cc]), float(M[cc, 1]) / Rs1,
                              float(M[cc, ports[1] + 1]) / Rs2,
                              float(M[cc, cc])]

    # physical sweep + the exact per-node frequency axes (each channel block
    # on its own geometric axis - fixes the finite-zero offset)
    freq_hz = res["freq"]
    freq_ghz = (freq_hz / 1e9).tolist()

    dl = loss_delta(qu, (fbw1 + fbw2) / 2.0) if qu > 0 else 0.0
    S = diplexer_response(M, res["omega_nodes"], ports, delta=dl)

    def db(x):
        return (20.0 * np.log10(np.maximum(np.abs(x), 1e-300))).tolist()

    s11 = db(S[:, 0, 0])     # common-port return loss
    s21 = db(S[:, 1, 0])     # common -> channel 1 (Tx)
    s31 = db(S[:, 2, 0])     # common -> channel 2 (Rx)
    s23 = db(S[:, 2, 1])     # channel 1 -> channel 2 (isolation)
    s32 = db(S[:, 1, 2])     # channel 2 -> channel 1 (isolation)

    # ---- port labels: C (common), Tx / Rx outputs, per-channel resonators
    p1, p2 = ports[1], ports[2]
    labels, c1n, c2n = [], 0, 0
    for i in range(n2):
        if i == 0:
            labels.append("C")
        elif i == p1:
            labels.append("Tx")
        elif i == p2:
            labels.append("Rx")
        elif i < p1:
            c1n += 1; labels.append("T" + str(c1n))
        elif i < p2:
            c2n += 1; labels.append("R" + str(c2n))
        else:
            labels.append("Cav")

    # ---- per-channel passband statistics (lossy if Q_u set) --------------
    def band_stats(mask, s_trans, s_ret):
        if not mask.any():
            return None
        il = -np.array(s_trans)[mask]              # insertion loss (dB, +ve)
        rl = -np.array(s_ret)[mask]                # return loss (dB, +ve)
        c = int(np.argmin(np.abs(freq_hz[mask] - freq_hz[mask].mean())))
        return {"il_centre_db": float(il[c]),
                "il_max_db": float(il.max()),
                "il_mean_db": float(il.mean()),
                "rl_worst_db": float(rl.min()),
                "rl_centre_db": float(rl[c])}

    m1 = (freq_hz >= lo1) & (freq_hz <= hi1)
    m2 = (freq_hz >= lo2) & (freq_hz <= hi2)
    ch_stats = [band_stats(m1, s21, s11), band_stats(m2, s31, s11)]
    worst_iso_db = float(max(max(s23), max(s32)))   # least attenuation
    iso_in_pb = float(max(max(s23[i] for i in range(len(s23)) if m1[i] or m2[i]),
                          1e-300)) if (m1.any() or m2.any()) else worst_iso_db

    # in-band worst return loss from the (lossy) displayed curves - the
    # honest end-user metric for both the draft and the refined matrix
    rl_worst_db = None
    if m1.any() or m2.any():
        cand = [s11[i] for i in range(len(s11)) if m1[i] or m2[i]]
        rl_worst_db = float(max(cand))

    bands = [{"f_lo": lo1 / 1e9, "f_hi": hi1 / 1e9},
             {"f_lo": lo2 / 1e9, "f_hi": hi2 / 1e9}]
    return {
        "ok": True, "kind": "diplexer", "topology": topology,
        "effort": effort, "refined": refined,
        "rl_worst_inband_db": rl_worst_db,
        "qu": qu, "n2": n2, "ports": ports,
        "matrix": [[float(v) for v in row] for row in M],
        "port_labels": labels,
        "f_ref": f_ref, "delta": delta,
        "freq_ghz": freq_ghz,
        "s11_db": s11, "s21_db": s21, "s31_db": s31,
        "s23_db": s23, "s32_db": s32,
        "bands": bands,
        "channels": [
            {"center_ghz": c1 / 1e9, "fbw": fbw1, "n_active": syn1.n_active,
             "stats": ch_stats[0],
             "zeros_f_ghz": [z / 1e9 for z in zeros_hz[0]]},
            {"center_ghz": c2 / 1e9, "fbw": fbw2, "n_active": syn2.n_active,
             "stats": ch_stats[1],
             "zeros_f_ghz": [z / 1e9 for z in zeros_hz[1]]},
        ],
        "matched": bool(res.get("matched", False)),
        "cavity_fast": res.get("cavity_fast"),
        "worst_iso_db": worst_iso_db,
        "iso_in_passband_db": iso_in_pb,
        "f0": f_ref, "fbw": (fbw1 + fbw2) / 2.0,
    }


def _s2p_measure(path):
    from .hfss.s2p import read_touchstone
    f, s11, s21 = read_touchstone(path)
    return f, s11, s21



# ------------------------------------------------------------- HFSS closed loop
# Stateful PyAEDT driver + the AGGRESSIVE SPACE MAPPING loop, driven from the
# GUI.  Two models, as the SM literature names them:
#
#   fine model   R_f(x_f)  HFSS itself; x_f = the real geometry (r1..r8,
#                          r1r2..., in1/in2).  Accurate, ~30-40 s a solve.
#   coarse model R_c(x_c)  the coupling matrix; x_c = M_ii (detuning), M_ij
#                          (couplings), M_ext (external Q).  Milliseconds.
#
# One round:
#   1  predict   x_f from the current mapping: solve B (x_f - x_f^j) = x_c* - x_c^j
#   2  simulate  one HFSS run at x_f
#   3  PE        parameter extraction: recover x_c^j from that s2p (VFSp)
#   4  update    Broyden rank-1 on B = d x_c / d x_f, from (dx_f, dx_c)
#   5  test      ||R_f(x_f) - R_target|| - the RESPONSE, not the matrix
#
# The coarse model is never asked to be accurate; it only has to be
# physically同源 (same topology, same number of resonances), which is exactly
# what a coupling matrix is.  All the accuracy comes from B being re-measured
# every round.
_HFSS = None              # HFSSDriver
_HFSS_STATE = {"connected": False, "project": None, "design": None,
               "solution": "Setup1 : Sweep1", "last_s2p": None,
               "last_error": None}

# v3: 矩阵拟合（耦合矩阵提取）引擎已整体移除，待重写 ---------------------
# 旧实现（vfsp.py / mvf.py / pe_core.py / diplexer_pe.py + spacemap.py ASM
# 闭环）见 filter_studio_v2。hfss_request 的 extract/compare/fit/apply 等
# action 保留为占位桩。

# HFSS session lifecycle / idle watchdog ---------------------------------
# The AEDT desktop is a separate process that PyAEDT keeps alive; if we just
# drop the Python reference the project stays locked ("HFSS 被占用中") and the
# desktop lingers after the GUI is closed.  These globals make sure we release
# it: on an explicit disconnect, on a graceful server exit, and after a long
# idle period with no HFSS activity.
_HFSS_LOCK = threading.Lock()        # serializes the busy counter + release
_HFSS_BUSY = 0                       # number of HFSS requests in flight
_HFSS_LAST_USE = 0.0                 # heartbeat: last HFSS action timestamp
# Auto-disconnect the AEDT session *we* spawned after this many idle seconds.
# Override with the FS_HFSS_IDLE_SECONDS env var.  We never auto-close a
# session the user already had open (see HFSSDriver._spawned).
_HFSS_IDLE_SECONDS = int(os.environ.get("FS_HFSS_IDLE_SECONDS", "1800"))


def _hfss_release():
    """Drop the AEDT connection (idempotent).  Caller must hold _HFSS_LOCK."""
    global _HFSS
    if _HFSS is not None:
        try:
            _HFSS.disconnect()
        except Exception:                                          # noqa: BLE001
            pass
    _HFSS = None
    _HFSS_STATE.update(connected=False)


def _hfss_shutdown():
    """Release AEDT on a graceful server exit (atexit / signal)."""
    with _HFSS_LOCK:
        _hfss_release()


# --- parent-grip self-healing ------------------------------------------
# MEASURED (2026-10-08): every sim_worker CHILD run leaves the PARENT's AEDT
# grip stale.  Reproduced: connect -> read 17 variables (fine) -> one child
# write -> the parent's own read comes back EMPTY while a fresh child still
# reads the same design perfectly.  So the grip is not "closed", it goes dead
# in a way that only shows up on the next call: `GetProjectList` raises
# GrpcApiError inside the closed loop, and `get_variables()` returns {}.
#
# That is what made "开始空间映射闭环" look dead: the round aborted before any
# solve, so no round row and no curves ever appeared.
#
# Fix: probe the grip before any action that uses it directly, and silently
# RE-ATTACH when the probe fails.  Re-attaching costs ~1.6 s (measured) and
# never quits the desktop - we deliberately do NOT release the old grip first,
# because `_hfss_release()` on a session we spawned would close AEDT outright.
def _hfss_grip_alive():
    """True when the parent's own AEDT handle still answers.

    A cheap real gRPC round trip is the only honest test - `ok` just checks
    that the Python object exists, and `design_name` is a cached attribute
    that never touches AEDT.
    """
    global _HFSS
    if _HFSS is None or not getattr(_HFSS, "ok", False):
        return False
    try:
        vs = _HFSS.get_variables() or {}
        return len(vs) > 0
    except Exception:                                          # noqa: BLE001
        return False


def _hfss_ensure_live(action_hint=""):
    """Re-attach a stale parent grip.  Returns (alive, note).

    Only ever RE-ATTACHES: it never launches AEDT and never closes a desktop.
    `_spawned` is carried over so the idle watchdog / shutdown still know
    whether this session is ours to quit.
    """
    global _HFSS
    if _hfss_grip_alive():
        return True, ""
    if _HFSS is None:
        return False, "未连接 HFSS"
    from .hfss import HFSSDriver
    from .hfss import automation as aut
    proj = (_HFSS_STATE.get("project") or _HFSS.project_path
            or _HFSS.project_name)
    des = _HFSS_STATE.get("design") or _HFSS.design_name
    ver = getattr(_HFSS, "version", None) or aut.AEDT_VERSION
    owned = bool(getattr(_HFSS, "_spawned", False))
    # Drop our reference WITHOUT releasing: releasing would close the desktop
    # (and the project in it) whenever the session is one we spawned.
    old = _HFSS
    _HFSS = None
    del old
    drv = HFSSDriver(project=proj, design=des, version=ver)
    ok, msg = drv.connect(new_session=False)
    if not ok:
        _HFSS = None
        _HFSS_STATE.update(connected=False, last_error=msg)
        return False, (f"与 AEDT 的会话已失效，自动重连也失败了（{msg}）。"
                       "请点「重新连接」（必要时先在 HFSS 里关掉弹出的对话框）。")
    drv._spawned = owned or bool(getattr(drv, "_spawned", False))
    _HFSS = drv
    _HFSS_STATE.update(connected=True, project=proj, design=des,
                       last_error=None)
    return True, ("父进程的 AEDT 连接被上一次求解子进程弄陈旧了，已自动重连"
                  + (f"（{action_hint}）" if action_hint else ""))


def _hfss_idle_watchdog():
    """Auto-disconnect an idle, self-spawned AEDT session.

    Runs in a daemon thread started by main().  It only ever touches a session
    we spawned ourselves (HFSSDriver._spawned) and only when no HFSS request is
    in flight - so it can never yank the rug out from under a running solve or
    quit the user's own HFSS.
    """
    while True:
        time.sleep(30)
        try:
            with _HFSS_LOCK:
                if _HFSS_BUSY != 0:
                    continue
                if _HFSS is None or not getattr(_HFSS, "ok", False):
                    continue
                if not getattr(_HFSS, "_spawned", False):
                    continue
                if time.time() - _HFSS_LAST_USE < _HFSS_IDLE_SECONDS:
                    continue
                _hfss_release()
        except Exception:                                          # noqa: BLE001
            pass


# --- HFSS solve isolation -------------------------------------------------
# A fine-model solve is a synchronous COM call into AEDT.  When it hangs (a
# modal AEDT error dialog during the solve, or a solver that never returns)
# the calling thread blocks while holding the GIL, which freezes the whole web
# server - every other request (page load, status poll, "stop") stops answering
# even though the TCP connection is still accepted.  That was the recurring
# "GUI 卡死" the closed loop kept hitting.  To make it impossible we run the
# solve in a CHILD PROCESS: the parent only waits on it (proc.communicate(timeout)
# releases the GIL), so the server stays responsive and "stop" can kill the
# child from the outside.
_ROOT = Path(__file__).resolve().parent.parent
_SIM_PROC = None
_SIM_LOCK = threading.Lock()
_SIM_TIMEOUT = float(os.environ.get("FS_SIM_TIMEOUT", "900"))


def _kill_proc_tree(pid):
    """Best-effort kill of a process tree on Windows; safe no-op elsewhere."""
    try:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       timeout=10, check=False)
    except Exception:                                          # noqa: BLE001
        try:
            os.kill(pid, 9)
        except Exception:                                      # noqa: BLE001
            pass


def _run_aedt_child(cfg, timeout=None):
    """Hand one job to `filtersyn.hfss.sim_worker` and wait for its JSON line.

    `proc.communicate(timeout)` RELEASES the GIL, which is the whole point: the
    child owns the COM call, so if AEDT hangs or raises the server stays
    responsive and the child can be killed from the outside.
    """
    global _SIM_PROC
    fd, cfg_path = tempfile.mkstemp(suffix=".json", prefix="sim_")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(cfg, fh)
        env = dict(os.environ)
        env["PYTHONPATH"] = str(_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        proc = subprocess.Popen(
            [sys.executable, "-m", "filtersyn.hfss.sim_worker", cfg_path],
            cwd=str(_ROOT), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env=env, text=True)
        with _SIM_LOCK:
            _SIM_PROC = proc
        try:
            out, err = proc.communicate(timeout=timeout or _SIM_TIMEOUT)
        except subprocess.TimeoutExpired:
            _kill_proc_tree(proc.pid)
            try:
                out, _ = proc.communicate(timeout=5)
            except Exception:                                   # noqa: BLE001
                out = ""
            return False, (
                f"HFSS 操作超时（>{timeout or _SIM_TIMEOUT:.0f}s）：疑似 AEDT "
                f"弹窗或求解挂起，已强制终止。请检查 AEDT 窗口是否有对话框（如有，"
                f"关闭它），或确认当前几何合法，然后重试。"), {}
        finally:
            with _SIM_LOCK:
                if _SIM_PROC is proc:
                    _SIM_PROC = None
        return _parse_child_json(out, err, proc.returncode)
    finally:
        try:
            os.unlink(cfg_path)
        except OSError:
            pass


def _simulate_via_subprocess(values, out_path, setup="Setup1", sweep="Sweep1"):
    """Run one HFSS solve in a child process (see the note above).

    Returns (ok, message).  On timeout or external kill the child is terminated
    and a clear, actionable error is returned instead of freezing the server.
    """
    # A test double (or any non-AEDT driver) has nothing to isolate: run it
    # inline so the existing FakeHFSS-based tests keep working.  The child
    # process below is only for the real PyAEDT driver, whose synchronous COM
    # solve is the thing that can hang the server.
    from .hfss import HFSSDriver
    if not isinstance(_HFSS, HFSSDriver):
        return _HFSS.simulate(values, out_path, setup=setup, sweep=sweep)
    if _HFSS is None or not _HFSS.ok:
        return False, "未连接 HFSS"
    ok, msg, _ = _run_aedt_child(_aedt_cfg(values, {
        "out": str(out_path), "setup": setup, "sweep": sweep}))
    return ok, msg


def _write_vars_via_subprocess(values, timeout=120.0):
    """Set HFSS design variables in a child process.

    Writing is every bit as able to hang or raise as solving is - measured: the
    parent's `GetVariables` starts throwing "AEDT API Error" while a fresh child
    connection still works, and a restore-write left in the parent then aborted
    the round outright (the loop "ran twice then stopped").  Same isolation,
    shorter timeout: a write has no business taking two minutes.
    """
    from .hfss import HFSSDriver
    if not isinstance(_HFSS, HFSSDriver):
        _HFSS.set_variables(values)
        return True, f"已写入 {len(values)} 个变量"
    if _HFSS is None or not _HFSS.ok:
        return False, "未连接 HFSS"
    ok, msg, _ = _run_aedt_child(_aedt_cfg(values, {"action": "write"}),
                                 timeout=timeout)
    return ok, msg


def _read_vars_via_subprocess(timeout=120.0):
    """Read the design's variables through a fresh child connection.

    Used as a RECOVERY path, not the normal one: the parent's own COM grip is
    perfectly good most of the time, but it goes stale (measured: every read
    came back empty while a fresh child read the same design fine).  Rather than
    leaving the binding table empty, retry here before telling the user.
    """
    from .hfss import HFSSDriver
    if not isinstance(_HFSS, HFSSDriver):
        return True, "inline", _HFSS.get_variables()
    ok, msg, payload = _run_aedt_child(
        _aedt_cfg({}, {"action": "read"}), timeout=timeout)
    return ok, msg, payload.get("values") or {}


def _aedt_cfg(values, extra):
    """The connection half of a sim_worker job: where to attach and what to set."""
    cfg = {
        "project": (getattr(_HFSS, "project", None)
                    or getattr(_HFSS, "project_path", None)
                    or getattr(_HFSS, "project_name", None)),
        "design": (getattr(_HFSS, "design", None)
                   or getattr(_HFSS, "design_name", None)),
        "version": _HFSS.version,
        "values": values,
    }
    cfg.update(extra or {})
    return cfg


def _parse_child_json(out, err, returncode):
    """(ok, message, payload) - payload is the child's whole JSON line.

    Some actions hand data back (a `read` returns the variable dict); the
    caller that needs it reads it out of payload.
    """
    text = (out or "").strip()
    # The child prints exactly one JSON line to stdout; take the last {...}.
    for line in reversed(text.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                obj = json.loads(line)
                return (bool(obj.get("ok")), str(obj.get("message", "")), obj)
            except Exception:                                  # noqa: BLE001
                pass
    if returncode not in (0, None):
        tail = (err or "").strip().splitlines()[-3:]
        detail = " ".join(tail) if tail else f"子进程退出码 {returncode}"
        return False, f"HFSS 子进程异常：{detail}", {}
    return False, "HFSS 子进程未返回有效结果", {}


def _parse_sim_result(out, err, returncode):
    ok, msg, _ = _parse_child_json(out, err, returncode)
    return ok, msg


def _stop_sim_subprocess():
    """Kill any in-flight solve child (called by the "stop" action)."""
    global _SIM_PROC
    with _SIM_LOCK:
        proc = _SIM_PROC
        _SIM_PROC = None
    if proc is not None and proc.poll() is None:
        _kill_proc_tree(proc.pid)
        return True
    return False


def _hfss_activity(fn):
    """Wrap an HFSS handler: count in-flight requests + record a heartbeat."""
    def _wrap(req):
        global _HFSS_LAST_USE, _HFSS_BUSY
        with _HFSS_LOCK:
            _HFSS_BUSY += 1
            _HFSS_LAST_USE = time.time()
        try:
            return fn(req)
        finally:
            with _HFSS_LOCK:
                _HFSS_BUSY -= 1
    return _wrap


@_hfss_activity
def hfss_request(req: dict) -> dict:
    """One endpoint for the HFSS closed loop (action-routed).
    Wrapped by _hfss_activity: every action counts as HFSS activity so the
    idle watchdog never fires while the user is actively working.
    """
    global _HFSS
    from .hfss import automation as aut

    action = str(req.get("action", "status")).lower()

    if action == "status":
        return {"ok": True, "pyaedt": aut.pyaedt_available(),
                **_HFSS_STATE, "found": aut.find_aedt_processes()}

    if action == "projects":
        # list the projects currently open in AEDT so the user can PICK one
        res = aut.list_open_projects(req.get("version") or aut.AEDT_VERSION)
        if not res.get("ok"):
            res["hint"] = ("没能读到 AEDT 里打开的工程——确认 HFSS 已经启动并"
                           "加载了工程；也可以直接在下面填 .aedt 绝对路径。")
        return res

    if action == "scan":
        # find .aedt files on disk (absolute path entry point)
        root = (req.get("dir") or "").strip().strip('"')
        try:
            files = aut.scan_aedt_files(
                root or None, max_depth=int(req.get("depth", 4) or 4),
                limit=int(req.get("limit", 80) or 80))
        except Exception as exc:                               # noqa: BLE001
            return {"ok": False, "message": f"扫描失败：{exc}", "files": []}
        return {"ok": True, "dir": root or "默认目录", "files": files}

    if action == "connect":
        from .hfss import HFSSDriver
        proj = (req.get("project") or "").strip().strip('"') or None
        # release any prior session first so we never leak an AEDT desktop
        with _HFSS_LOCK:
            _hfss_release()
        _HFSS = HFSSDriver(project=proj,
                           design=req.get("design") or None,
                           version=req.get("version") or aut.AEDT_VERSION)
        ok, msg = _HFSS.connect(new_session=bool(req.get("new_session")))
        _HFSS_STATE.update(connected=ok, project=proj,
                           design=req.get("design"),
                           last_error=None if ok else msg)
        res = {"ok": ok, "message": msg, **_HFSS_STATE}
        if ok:
            res["design"] = _HFSS.design_name or req.get("design")
            res["project"] = _HFSS.project_path or _HFSS.project_name or proj
            try:
                res["setups"] = _HFSS.list_setups()
                res["variables"] = _HFSS.get_variables()
            except Exception as exc:                           # noqa: BLE001
                res["read_error"] = f"{type(exc).__name__}: {exc}"
        return res

    if action == "roles":
        return _hfss_roles()

    if action == "bind":
        return _hfss_bind(req)

    if action == "bindings":
        return {"ok": True, "bindings": _load_bindings()}

    if action == "disconnect":
        with _HFSS_LOCK:
            _hfss_release()
        return {"ok": True, **_HFSS_STATE}

    if action == "variables":
        # read the HFSS variable table; optionally from a pasted list (manual)
        pasted = req.get("pasted")
        if pasted or _HFSS is None or not _HFSS.ok:
            if pasted:
                vars_ = aut.parse_variable_list(pasted)
            else:
                vars_ = {}
            if not vars_:
                return {"ok": False, "message":
                        "未连接 HFSS。请先连接，或粘贴变量表（每行 名称=值）。",
                        "variables": {}}
            out = {k: {"value": v,
                       "role": aut.classify_variable(k)[0],
                       "index": aut.classify_variable(k)[1], "unit": "mm"}
                   for k, v in vars_.items()}
            return {"ok": True, "source": "pasted", "variables": out}
        # The parent's grip goes stale after every sim_worker child run
        # (measured - see _hfss_ensure_live).  Re-attach before reading, or
        # this read is the one that reports the stale link.
        alive, note = _hfss_ensure_live("读取变量")
        if not alive:
            return {"ok": False, "message": note or "未连接 HFSS",
                    "variables": {}, "stale_link": True}
        try:
            vars_ = _HFSS.get_variables()
        except Exception as exc:                              # noqa: BLE001
            return {"ok": False,
                    "message": (f"读取变量失败：{exc}（AEDT 的 COM 连接已失效，"
                                f"点「重新连接」或重启 AEDT 后再试）"),
                    "variables": {}, "stale_link": True}
        if not vars_:
            # An empty list from a connection that claims to be up is NOT "this
            # design has no variables" - it is a stale COM grip.  Measured:
            # after the loop had been hammering AEDT every parent-side read came
            # back empty while a FRESH connection to the same design still read
            # every variable.  Retry in a child before telling the user; only if
            # that is empty too do we call the link dead.
            try:
                ok2, _m2, vars2 = _read_vars_via_subprocess()
            except Exception:                                    # noqa: BLE001
                ok2, vars2 = False, {}
            if ok2 and vars2:
                return {"ok": True, "source": "hfss", "variables": vars2,
                        "recovered": True,
                        "message": "父进程的 AEDT 连接已陈旧，改由子进程重读到 "
                                   f"{len(vars2)} 个变量（建议点「重新连接」）"}
            return {"ok": False,
                    "message": ("读了 0 个变量，但连接状态显示已连上：AEDT 的 COM "
                                "接口多半已经失效（子进程重读也没读到）。请点"
                                "「重新连接」（或重启 AEDT）后再绑定。"),
                    "variables": {}, "stale_link": True}
        return {"ok": True, "source": "hfss", "variables": vars_}

    if action == "export_target":
        # write the ideal .s2p (target) from the last synthesis
        cur = last_synthesis
        if not cur.get("matrix"):
            return {"ok": False, "message": "请先综合一次（生成矩阵）再导出目标。"}
        from .hfss.target import export_ideal_s2p
        out = str(req.get("path") or "").strip().strip('"')
        if not out:
            out = str(PROJECT_DIR.parent / "out" /
                      f"ideal_{cur.get('order','N')}_"
                      f"{cur.get('f0',0)/1e9:.3f}GHz.s2p")
        path, info = export_ideal_s2p(
            out, np.asarray(cur["matrix"], float), cur["f0"], cur["fbw"],
            cur["f1"], cur["f2"], span=float(req.get("span", 6.0)),
            n=int(req.get("points", 801)),
            c_ports=tuple(cur.get("port_caps", (0.0, 0.0))))
        _HFSS_STATE["target"] = path
        return {"ok": True, "path": path, **info}

    if action == "run":
        # one HFSS run: set variables (optional) -> analyze -> export s2p
        if _HFSS is None or not _HFSS.ok:
            return {"ok": False, "message": "未连接 HFSS"}
        values = {k: float(v) for k, v in (req.get("values") or {}).items()}
        out = str(req.get("out") or "").strip().strip('"')
        if not out:
            out = str(PROJECT_DIR.parent / "out" / "hfss_run.s2p")
        ok, msg = _simulate_via_subprocess(
            values, out, setup=req.get("setup", "Setup1"),
            sweep=req.get("sweep", "Sweep1"))
        # summarize the run
        summ = None
        if ok and os.path.exists(out):
            try:
                from .hfss.s2p import measure_two_port
                f, s11, s21, res = measure_two_port(out)
                summ = {"n_points": int(f.size), "resonances": res}
            except Exception:                                 # noqa: BLE001
                summ = None
        _HFSS_STATE["last_s2p"] = out if ok else _HFSS_STATE.get("last_s2p")
        return {"ok": ok, "message": msg, "s2p": out, "summary": summ}

    if action == "load_s2p":
        # register an externally produced s2p as the current measurement
        path = str(req.get("path", "")).strip().strip('"')
        if not path or not os.path.exists(path):
            return {"ok": False, "message": "s2p 文件不存在"}
        from .hfss.s2p import measure_two_port
        f, s11, s21, res = measure_two_port(path)
        _HFSS_STATE["last_s2p"] = path
        return {"ok": True, "s2p": path, "n_points": int(f.size),
                "resonances": res,
                "passband_rl_db": _passband_rl(f, s11, req)}


    # v3: the coupling-matrix FITTING engine (VFSp / MVF / pe_core /
    # diplexer_pe) and the ASM closed loop that consumed it were removed for
    # a clean rewrite.  These actions stay as stubs so an old GUI or saved
    # project payload degrades to a clear message instead of a 404.
    if action == "extract":
        return _hfss_extract_vfsp(req)

    if action in ("compare", "fit", "apply", "clear_stop"):
        return {"ok": False,
                "message": "ASM 闭环依赖矩阵提取闭环，将在 VFSp 提取稳定后重建。"}

    if action == "stop":
        # keep the cooperative kill: a manual "run" solve can still be cut
        _stop_sim_subprocess()
        return {"ok": True, "stopped": True,
                "message": "在跑的求解子进程已终止。"}

    return {"ok": False, "message": f"未知 action: {action}"}


def _parse_edge_pairs(raw):
    """User input -> [(i, j), ...] resonator pairs.

    Accepts "3-5" / "3-5,2-5" (also full-width comma), [[3,5], ...],
    or [[3,5]] style lists.  Resonator k == matrix index k (S=0/L=N+1).
    Returns None when the input is empty/absent.
    """
    if raw is None:
        return None
    if isinstance(raw, str):
        txt = raw.replace("，", ",").replace(" ", "")
        if not txt or txt.lower() in ("auto", "none"):
            return None
        raw = [p.split("-") for p in txt.split(",") if p]
    out = []
    for pair in raw:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"无法解析耦合位置：{pair!r}（应如 3-5）")
        i, j = int(pair[0]), int(pair[1])
        if i == j:
            raise ValueError("耦合位置两端相同：3-5 而非 3-3")
        out.append((min(i, j), max(i, j)))
    return out or None


def _hfss_extract_vfsp(req: dict) -> dict:
    """VFSp-family extraction: s2p file -> folded coupling matrix.

    Methods (paper's official MATLAB sources, reference/paper_code/):
    vfsp / vfsp_r1 / mvf / cauchy, plus the two frequency-variant-coupling
    models afvc / dzsp (filtersyn/hfss/fvc.py) which take `fvc_edges` (the
    resonant coupling positions, e.g. "3-5"), `pair_edges` (the full bypass
    list from the synthesis page) and an optional `pole_hint` (Omega_r seed,
    negative = resonance below the band).  `fit_window` is the low-pass
    (w1, w2) the user shifts in the GUI - the ASM loop reuses the same tuple.
    """
    import numpy as np
    from filtersyn.hfss.s2p import read_touchstone_full
    from filtersyn.hfss.vfsp import vfsp_extract, cm_response, lowpass_freq

    path = str(req.get("s2p_path") or "").strip()
    if not path:
        return {"ok": False, "message": "请填写 s2p 文件路径"}
    if not os.path.isfile(path):
        return {"ok": False, "message": f"找不到 s2p 文件：{path}"}

    ls = dict(last_synthesis)
    f0 = float(req.get("f0") or ls.get("f0") or 0.0)
    bw = float(req.get("bw") or 0.0)
    if f0 <= 0 or bw <= 0:
        f0 = float(ls.get("f0") or 0.0)
        fbw_s = float(ls.get("fbw") or 0.0)
        bw = f0 * fbw_s if f0 > 0 and fbw_s > 0 else 0.0
    if f0 <= 0 or bw <= 0:
        return {"ok": False, "message": "缺少 f0/带宽：请先在综合页完成一次综合"}
    n = int(req.get("order") or ls.get("order") or 0)
    nz = int(req.get("nz") or len(ls.get("zeros") or []) or 0)
    if n < 2:
        return {"ok": False, "message": "阶数 N 无效"}
    method = str(req.get("method") or "vfsp").lower()
    win = req.get("fit_window") or None
    if isinstance(win, (list, tuple)) and len(win) == 2:
        fit_window = (float(win[0]), float(win[1]))
    else:
        fit_window = None
    fvc_edges = _parse_edge_pairs(req.get("fvc_edges"))
    pair_edges = _parse_edge_pairs(req.get("pair_edges"))
    pole_hint = req.get("pole_hint")
    try:
        pole_hint = float(pole_hint) if pole_hint not in (None, "") else None
    except (TypeError, ValueError):
        pole_hint = None
    if method in ("afvc", "dzsp") and not fvc_edges:
        return {"ok": False,
                "message": "AFVC/DZSP 需要在「频变耦合位置」指定至少一条边（如 3-5）"}

    note = {}
    freq, s11, s21, s12, s22 = read_touchstone_full(path, band_hz=(f0 - bw, f0 + bw), note=note)
    res = vfsp_extract(freq, s11, s21, s12, s22, n, nz, f0, bw,
                       method=method, fit_window=fit_window,
                       deembed=bool(req.get("deembed", True)),
                       fvc_edges=fvc_edges, pair_edges=pair_edges,
                       pole_hint=pole_hint)
    m = np.asarray(res["matrix"], complex)
    # in-band magnitude rms as the fit-quality metric (the FVC models carry
    # their rational couplings alongside the constant matrix)
    om = lowpass_freq(freq, f0, bw)
    if res.get("fvc_canon") is not None:
        from filtersyn.hfss.fvc import cm_response_fvc
        ef = cm_response_fvc(m, om, res["fvc_canon"])
    else:
        ef = cm_response(m, om)
    ref = (s11, s21, s12, s22)
    band = np.abs(om) <= 1.0
    rms_in = float(np.sqrt(np.mean(
        (np.abs(ef[1][band]) - np.abs(s21[band])) ** 2)))

    # display curves for the page-2 comparison chart: fitted model vs the
    # imported s2p, over a wider span than the fit band (pure display -
    # the extraction above keeps its own band-limited read)
    curves = None
    try:
        wfreq, w11, w21, _s12, _s22 = read_touchstone_full(
            path, band_hz=(f0 - 2.0 * bw, f0 + 2.0 * bw))
        wom = lowpass_freq(wfreq, f0, bw)
        if res.get("fvc_canon") is not None:
            from filtersyn.hfss.fvc import cm_response_fvc
            wf = cm_response_fvc(m, wom, res["fvc_canon"])
        else:
            wf = cm_response(m, wom)

        def _db(x):
            with np.errstate(divide="ignore", invalid="ignore"):
                v = 20.0 * np.log10(np.maximum(np.abs(np.asarray(x, complex)),
                                               1e-10))
            return np.where(np.isfinite(v), v, -200.0)

        curves = {
            "fit_freq_ghz": [round(float(v), 6) for v in wfreq / 1e9],
            "fit_s11_db": [round(float(v), 4) for v in _db(wf[0])],
            "fit_s21_db": [round(float(v), 4) for v in _db(wf[1])],
            "meas_s11_db": [round(float(v), 4) for v in _db(w11)],
            "meas_s21_db": [round(float(v), 4) for v in _db(w21)],
        }
        # passivity guard: a physical coupled-resonator model (real
        # symmetric M, -j/Q diagonal) is unitary -> |S21| <= 0 dB.  A fit
        # that exceeds 0 dB has gone non-physical (large imaginary
        # off-diagonals) - typical constant-M failure on frequency-variant
        # coupling data.
        passive = (max(curves["fit_s21_db"]) <= 0.05
                   and max(curves["fit_s11_db"]) <= 0.05)
    except Exception:                                          # noqa: BLE001
        curves = None
        passive = None

    return {
        "ok": True,
        "method": res["method"],
        # complex entries as [re, im] pairs, row-major (shape = [n2, n2])
        "matrix_c": [[float(v.real), float(v.imag)] for row in m for v in row],
        "shape": [m.shape[0], m.shape[1]],
        "tz": [[float(z.real), float(z.imag)] for z in np.sort_complex(res["tz_selected"])],
        "detune": [float(v) for v in res["detune_list"]],
        "qu": res["qu"],
        "rms_inband": rms_in,
        "iters": res["iters"],
        "fit_window": list(res["fit_window"]),
        "f0": f0, "bw": bw, "order": n, "nz": nz,
        "curves": curves, "passive": passive,
        "note": note.get("opt_line"),
        "fvc_model": res.get("fvc_model"),
        "fvc": res.get("fvc"),
        "fvc_info": res.get("fvc_info"),
    }


BIND_FILE = PROJECT_DIR.parent / "out" / "hfss_bindings.json"


def _load_bindings():
    try:
        if BIND_FILE.exists():
            with open(BIND_FILE, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            return data if isinstance(data, dict) else {}
    except Exception:                                          # noqa: BLE001
        pass
    return {}


def _hfss_bind(req: dict) -> dict:
    """Persist the role -> HFSS-variable mapping for one project+design."""
    binding = req.get("binding") or {}
    key = "|".join([str(req.get("project") or "").strip(),
                    str(req.get("design") or "").strip()])
    data = _load_bindings()
    data[key] = {
        "project": req.get("project"), "design": req.get("design"),
        "solution": req.get("solution") or _HFSS_STATE.get("solution"),
        "binding": binding,
        # the per-role knobs belong to the model as much as the mapping does:
        # reopening the project should not mean retyping every bound
        "limits": req.get("limits") or {},
        "steps": req.get("steps") or {},
        "enabled": req.get("enabled") or {},
        "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    try:
        BIND_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(BIND_FILE, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=1)
    except Exception as exc:                                   # noqa: BLE001
        return {"ok": False, "message": f"保存绑定失败：{exc}"}
    _HFSS_STATE["binding"] = binding
    _HFSS_STATE["binding_key"] = key
    _HFSS_STATE["limits"] = data[key]["limits"]
    _HFSS_STATE["steps"] = data[key]["steps"]
    _HFSS_STATE["enabled"] = data[key]["enabled"]
    n = sum(1 for v in binding.values() if v)
    return {"ok": True, "key": key, "n_bound": n}


def _hfss_roles() -> dict:
    """Roles the HFSS model must provide, derived from the locked synthesis.

    One row per physical degree of freedom of the synthesized filter:
      * resonator i        -> the diagonal (self) coupling / detuning
      * coupling M(i,j)    -> the inter-resonator window
      * tap in1 / in2      -> the external Q of the two ports
    The GUI lets the user pick which HFSS variable drives each row.
    """
    cur = last_synthesis
    m = cur.get("matrix")
    if not m:
        return {"ok": False, "message":
                "请先在步骤 ① 里综合一次滤波器（生成耦合矩阵）"}
    M = np.asarray(m, float)
    n2 = M.shape[0]
    N = n2 - 2
    fbw = float(cur.get("fbw", 0.0) or 0.0)
    roles = []
    # `i`/`j` are carried explicitly (not parsed back out of the key) because
    # the matrix-domain loop needs the actual node indices, and a key like
    # "m12" is ambiguous as soon as the order reaches ten.
    for i in range(1, N + 1):
        roles.append({"key": f"f{i}", "kind": "res", "index": i,
                      "i": i, "j": i,
                      "label": f"谐振器 {i}",
                      "expect": f"r{i}",
                      "target": float(M[i, i]), "unit": "M_ii",
                      "hint": "自耦合（异步调谐量），同步调谐时为 0"})
    for i in range(n2):
        for j in range(i + 1, n2):
            if abs(M[i, j]) <= 1e-9:
                continue
            mij = float(M[i, j])
            if i == 0 and j == 1:
                roles.append({"key": "in1", "kind": "tap", "index": 1,
                              "i": i, "j": j,
                              "label": "抽头 in1（输入）", "expect": "in1",
                              "target": 1.0 / (fbw * mij ** 2) if fbw else 0.0,
                              "unit": "Qe", "hint": "外部 Q（源端）"})
            elif j == n2 - 1 and i == N:
                roles.append({"key": "in2", "kind": "tap", "index": 2,
                              "i": i, "j": j,
                              "label": "抽头 in2（输出）", "expect": "in2",
                              "target": 1.0 / (fbw * mij ** 2) if fbw else 0.0,
                              "unit": "Qe", "hint": "外部 Q（负载端）"})
            else:
                roles.append({"key": f"m{i}{j}", "kind": "coup",
                              "index": int(f"{i}{j}"),
                              "i": i, "j": j,
                              "label": f"耦合 M({i},{j})",
                              "expect": f"r{i}r{j}" if 1 <= i <= N
                                        and 1 <= j <= N else f"m{i}{j}",
                              "target": mij * fbw, "unit": "k",
                              "hint": f"腔 {i} ↔ 腔 {j} 的耦合系数"})
    return {"ok": True, "order": N, "roles": roles,
            "f0": cur.get("f0"), "f1": cur.get("f1"), "f2": cur.get("f2"),
            "fbw": fbw, "rl_db": cur.get("rl_db"),
            "n_zeros": len(cur.get("zeros", []) or []),
            "zeros_omega": [float(z) for z in (cur.get("zeros", []) or [])],
            "locked_at": cur.get("locked_at")}


def _passband_rl(freq, s11, req):
    """Worst in-band return loss (dB) on a quick mask, for progress display."""
    f1 = float(req.get("f1", 0) or 0)
    f2 = float(req.get("f2", 0) or 0)
    if not f1 or not f2:
        cur = last_synthesis
        f1 = f1 or float(cur.get("f1", 0) or 0)
        f2 = f2 or float(cur.get("f2", 0) or 0)
    mask = (freq >= f1) & (freq <= f2) if f1 and f2 else np.ones(freq.size, bool)
    if not mask.any():
        return None
    return float(-20 * np.log10(np.maximum(np.abs(s11[mask]), 1e-12)).min())


def recommend_step(value, lo=None, hi=None, default=0.5):
    """A perturbation step (mm) that suits this variable and its range.

    The finite difference is only informative while the response is still
    locally linear, so the step must be small compared with the geometry; it
    must also be large compared with what HFSS can resolve, which is why it is
    never driven below 0.002 mm, the smallest step HFSS still holds exactly
    (variables are written with 4 decimals).  A *relative* floor is wrong
    here: 1 % of a 4.6 mm resonator is 0.046 mm - wider than a 0.2 mm band
    should be probed by - and it would silently override the range.

    Given a range, the step is 10% of its FULL width - a 1 mm band (±0.5) is
    probed by 0.1 mm.  Big enough that the change dominates solver noise, small
    enough that the response is still locally linear and there is plenty of
    band left for the optimizer afterwards.  Without a range it falls back to
    10% of the value, floored at the default.

    This is what the "推荐" button fills in; the user is free to override.
    """
    # NOTE: the bounds must NOT be abs()'d.  A coupling gap may legitimately
    # run from -0.4 to 0.6, and taking the magnitudes would "see" 0.4..0.6 and
    # measure the wrong amount of room.
    v = float(value)
    lo_f = None if lo is None else float(lo)
    hi_f = None if hi is None else float(hi)
    width = None
    if lo_f is not None and hi_f is not None:
        if lo_f > hi_f:
            lo_f, hi_f = hi_f, lo_f
        width = hi_f - lo_f
    elif lo_f is not None:
        width = 2.0 * abs(v - lo_f)      # a one-sided bound implies a mirror
    elif hi_f is not None:
        width = 2.0 * abs(hi_f - v)
    if width is not None and width > 0:
        step = 0.10 * width
        # never probe further than the nearer edge, whatever the width is
        room = None
        if lo_f is not None and hi_f is not None:
            room = min(v - lo_f, hi_f - v)
        elif lo_f is not None:
            room = abs(v - lo_f)
        else:
            room = abs(hi_f - v)
        if room is not None and room > 0:
            step = min(step, room)
        elif room is not None and room < 0:
            # the value sits outside its own range: put the step on the near
            # side so the difference is still taken from a real point
            step = min(step, -room)
    else:
        step = 0.10 * abs(v) if abs(v) > 1e-9 else float(default)
    return float(round(max(step, 0.002), 4))


def _role_groups(active, mapping=None):
    """Split the active variables into the physical groups a filter has.

    Order is preserved and every variable lands in exactly one bucket, so the
    group probes together move the whole design - nothing is left at its base
    value by accident.  `raw` (a variable whose role could not be read) gets
    one group of its own: we still want its derivative, we just cannot assume
    it behaves like the others.
    """
    from .hfss.automation import classify_variable
    kind_of = {"f": "谐振器", "c": "耦合窗", "in": "端口"}
    buckets = {}
    for var in active:
        kind, _idx = classify_variable(var)
        if kind not in kind_of:
            kind = "raw"
        buckets.setdefault(kind_of[kind] if kind != "raw" else "其他",
                           []).append(var)
    # keep a stable, physically meaningful order
    order = ["谐振器", "耦合窗", "端口", "其他"]
    return {k: buckets[k] for k in order if k in buckets}


# ---------------------------------------------------------------- projects
def _clean_name(name) -> str:
    """Validate a project name (no path separators, no traversal)."""
    if not isinstance(name, str):
        raise ValueError("项目名称必须是字符串")
    n = name.strip()
    if not n:
        raise ValueError("请填写项目名称")
    if len(n) > 80:
        raise ValueError("项目名称过长（最多 80 字符）")
    if n in (".", "..") or not _NAME_RE.match(n):
        raise ValueError(f"项目名称 {name!r} 含非法字符（不能包含 / \\ : * ? \" < > |）")
    return n


def _project_path(name) -> Path:
    return PROJECT_DIR / (_clean_name(name) + PROJECT_SUFFIX)


def list_projects() -> dict:
    PROJECT_DIR.mkdir(parents=True, exist_ok=True)
    out = []
    for fp in PROJECT_DIR.glob("*" + PROJECT_SUFFIX):
        st = fp.stat()
        out.append({
            "name": fp.name[: -len(PROJECT_SUFFIX)],
            "mtime": datetime.fromtimestamp(st.st_mtime).strftime(
                "%Y-%m-%d %H:%M"),
            "size": st.st_size,
        })
    out.sort(key=lambda d: d["mtime"], reverse=True)
    return {"ok": True, "projects": out}


def save_project(name, project) -> dict:
    if not isinstance(project, dict):
        raise ValueError("项目内容必须是对象")
    fp = _project_path(name)
    payload = {
        "version": 1,
        "saved": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "project": project,
    }
    blob = json.dumps(payload, ensure_ascii=False, indent=2)
    if len(blob.encode("utf-8")) > _MAX_PROJECT_BYTES:
        raise ValueError("项目内容过大")
    PROJECT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = fp.with_suffix(PROJECT_SUFFIX + ".tmp")
    tmp.write_text(blob, encoding="utf-8")      # atomic-ish: no half files
    tmp.replace(fp)
    return {"ok": True, "name": fp.name[: -len(PROJECT_SUFFIX)],
            "saved": payload["saved"]}


def load_project(name) -> dict:
    fp = _project_path(name)
    if not fp.exists():
        raise ValueError(f"项目不存在：{name}")
    try:
        data = json.loads(fp.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"项目文件已损坏：{exc}")
    project = data.get("project", data)          # tolerate a bare payload
    if not isinstance(project, dict):
        raise ValueError("项目文件内容格式错误")
    return {"ok": True, "name": fp.name[: -len(PROJECT_SUFFIX)],
            "saved": data.get("saved"), "project": project}


def delete_project(name) -> dict:
    fp = _project_path(name)
    if not fp.exists():
        raise ValueError(f"项目不存在：{name}")
    fp.unlink()
    return {"ok": True, "name": fp.name[: -len(PROJECT_SUFFIX)]}


def explore_request(req: dict) -> dict:
    """Scan order x zero-count and rank every design by insertion loss."""
    order = int(req.get("order", 5))
    rl = float(req.get("rl_db", 22.0))
    zeros = [float(z) for z in req.get("zeros", [])]
    qu = float(req.get("qu", 0.0) or 0.0)
    il_mode = str(req.get("il_mode", "max"))
    if il_mode not in ("max", "centre", "mean"):
        raise ValueError("优化目标必须为 max / centre / mean")
    if not 2 <= order <= 12:
        raise ValueError("阶数 N 必须在 2–12 之间")
    if not 5.0 <= rl <= 45.0:
        raise ValueError("回波损耗 RL 必须在 5–45 dB 之间")
    if qu <= 0:
        raise ValueError("请先填写无载 Q（Q_u）再比较方案")

    f0, bw, fbw, f_lo, f_hi, f1, f2, df1, df2 = _band(req)
    if f0 <= 0 or bw <= 0 or bw >= f0:
        raise ValueError("带宽设置无效：FBW 必须小于 1")
    specs_om = _parse_specs(req, f0, fbw)

    orders = req.get("orders")
    if orders is not None:
        orders = [int(n) for n in orders]
        if not orders:
            raise ValueError("阶数范围不能为空")
        if any(not 2 <= n <= 12 for n in orders):
            raise ValueError("阶数 N 必须在 2–12 之间")

    qu_model = str(req.get("qu_model", "volume"))
    if qu_model not in CWG_Q_MODELS:
        raise ValueError("Q 折算模型必须为 volume / vs")

    widen_pct = float(req.get("widen_pct", 0.0) or 0.0)
    if widen_pct < 0 or widen_pct > 100:
        raise ValueError("通带展宽上限必须在 0–100% BW 之间")
    w_max = widen_pct / 100.0 * (f2 - f1)
    band = Band(f1, f2, _parse_specs_hz(req), qu) if w_max > 0 else None

    res = explore_designs(order, rl, zeros, specs_om, qu, fbw,
                          il_mode=il_mode, orders=orders,
                          qu_exponent=float(req.get("qu_exponent", 1.0)),
                          qu_model=qu_model,
                          band=band, widen_max=w_max)
    for d in res["designs"]:
        # zeros live in the normalized domain of each design's own band
        w = d.get("widen", (0.0, 0.0))
        d["widen_mhz"] = [v / 1e6 for v in w]
        if w[0] or w[1] or not d.get("fbw"):
            a, b = f1 - w[0], f2 + w[1]
            d["fbw"] = (b - a) / math.sqrt(a * b)
        d["f0"] = ((f2 - f1) + w[0] + w[1]) / d["fbw"]
        d["zeros_mhz"] = [_omega_to_f(z, d["f0"], d["fbw"]) / 1e6
                          for z in d["zeros"]]
    res["f0"] = f0
    res["fbw"] = fbw
    res["f_lo"] = f_lo
    res["f_hi"] = f_hi
    res["widen_pct"] = widen_pct
    res["n_specs"] = len(specs_om)
    return res


class Handler(BaseHTTPRequestHandler):
    server_version = "FilterStudio/1.0"

    def log_message(self, fmt, *args):       # quiet access log
        pass

    # -- helpers ----------------------------------------------------------
    def _send(self, code: int, ctype: str, body: bytes):
        # A round costs two real HFSS solves (~50 s each), so the browser has
        # every opportunity to hang up first - hitting 停止 aborts the fetch,
        # and a reload abandons it outright.  Writing to that socket raises
        # WinError 10053/10054.  Swallowing it is not tidiness: the outer
        # except otherwise tries to answer with a 500 down the same dead pipe
        # and produces a second traceback for every single occurrence.
        try:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionAbortedError,
                ConnectionResetError, OSError):
            try:
                self.close_connection = True
            except Exception:                              # noqa: BLE001
                pass

    def handle_one_request(self):
        try:
            super().handle_one_request()
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            self.close_connection = True

    def handle_error(self, request, client_address):
        """A client that vanished is not worth a traceback."""
        import sys
        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionAbortedError,
                            ConnectionResetError)):
            self.close_connection = True
            return
        super().handle_error(request, client_address)

    def _json(self, code: int, payload: dict):
        self._send(code, "application/json; charset=utf-8",
                   json.dumps(payload).encode("utf-8"))

    # -- GET ---------------------------------------------------------------
    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            fp = STATIC_DIR / "index.html"
            if fp.exists():
                self._send(200, "text/html; charset=utf-8", fp.read_bytes())
            else:
                self._json(500, {"ok": False, "error": "index.html missing"})
        elif path == "/api/health":
            self._json(200, {"ok": True})
        elif path == "/api/projects":
            self._json(200, list_projects())
        elif path == "/api/project/load":
            name = parse_qs(urlparse(self.path).query).get("name", [""])[0]
            try:
                self._json(200, load_project(name))
            except (ValueError, OSError) as exc:
                self._json(400, {"ok": False, "error": str(exc)})
        else:
            self._json(404, {"ok": False, "error": "not found"})

    # -- POST ----------------------------------------------------------------
    def do_POST(self):
        path = self.path.split("?")[0]
        if path not in ("/api/synthesize", "/api/optimize", "/api/explore",
                        "/api/diplexer",
                        "/api/hfss",
                        "/api/project/save", "/api/project/delete"):
            self._json(404, {"ok": False, "error": "not found",
                             "message": f"未知的接口：{path}"})
            return
        try:
            n = int(self.headers.get("Content-Length", 0) or 0)
            raw = self.rfile.read(n).decode("utf-8") or "{}"
            req = json.loads(raw)
            if path == "/api/project/save":
                self._json(200, save_project(req.get("name"),
                                             req.get("project")))
            elif path == "/api/project/delete":
                self._json(200, delete_project(req.get("name")))
            elif path == "/api/optimize":
                self._json(200, optimize_request(req))
            elif path == "/api/explore":
                self._json(200, explore_request(req))
            elif path == "/api/diplexer":
                self._json(200, diplexer_request(req))
            elif path == "/api/hfss":
                self._json(200, hfss_request(req))
            else:
                self._json(200, synthesize_request(req))
        except (ValueError, KeyError) as exc:
            # `message` is the key the UI reads; `error` is kept for the log.
            # Handlers that only set `error` used to reach the page as
            # "HFSS 连接失败: " with nothing after the colon.
            self._json(400, {"ok": False, "error": str(exc),
                             "message": f"请求无效：{exc}"})
        except Exception as exc:                    # noqa: BLE001
            detail = f"{type(exc).__name__}: {exc}"
            # A 500 used to reach the page as one opaque line.  Keep the same
            # message, but also drop the traceback where it can be read: the
            # server's stdout is usually not visible on Windows, and "which
            # call into AEDT died" is the whole question.
            where = _log_server_error(detail)
            self._json(500, {"ok": False, "error": detail,
                             "message": f"服务端处理这一请求时出错（{detail}）",
                             "where": where})


# --- step-1 result persistence ----------------------------------------
# last_synthesis is what the whole closed loop keys off (target matrix, Nz,
# f0/BW).  It used to live only in the server process, so restarting the GUI -
# which is what you do after every code change - silently disabled step ②:
# "开始空间映射闭环" then came straight back with 请先综合一次.  Keep it next to
# the projects and reload it at startup.
_SYNTH_CACHE = _ROOT / "out" / "last_synthesis.json"


def _save_last_synthesis():
    try:
        _SYNTH_CACHE.parent.mkdir(parents=True, exist_ok=True)
        with open(_SYNTH_CACHE, "w", encoding="utf-8") as fh:
            json.dump(last_synthesis, fh)
    except Exception:                                          # noqa: BLE001
        pass


def _load_last_synthesis():
    """Restore step ① after a server restart.  Returns True if restored."""
    try:
        if not _SYNTH_CACHE.exists():
            return False
        with open(_SYNTH_CACHE, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        if isinstance(d, dict) and d.get("matrix"):
            last_synthesis.clear()
            last_synthesis.update(d)
            return True
    except Exception:                                          # noqa: BLE001
        pass
    return False


def _log_server_error(detail):
    """Append a 500's traceback to out/server_errors.log; return 'file:line'."""
    where = ""
    try:
        import traceback
        tb = traceback.format_exc()
        # the last frame inside our own package is where it actually died
        for line in reversed(tb.splitlines()):
            if "filtersyn" in line and 'File "' in line:
                where = line.strip().split('"')[1].rsplit("\\", 1)[-1]
                break
        d = _ROOT / "out"
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "server_errors.log", "a", encoding="utf-8") as fh:
            fh.write(time.strftime("%Y-%m-%d %H:%M:%S") + "  " + detail + "\n")
            fh.write(tb + "\n")
    except Exception:                                          # noqa: BLE001
        pass
    return where


def _install_shutdown_hooks():
    """Release the AEDT session when the GUI server goes away.

    Covers Ctrl+C (SIGINT), a terminate signal (SIGTERM), and a plain
    process exit (atexit).  Without this the AEDT desktop process we started
    - and the project it had open - would linger after the GUI was closed,
    which is the "HFSS 还是被占用中" bug.  Release is idempotent, so running
    it from both a signal handler and atexit is harmless.
    """
    def _handler(signum, _frame):
        _hfss_shutdown()
        # let the default behaviour (exit) proceed
        if signum in (signal.SIGINT, signal.SIGTERM,
                      getattr(signal, "SIGBREAK", -1)):
            raise KeyboardInterrupt

    atexit.register(_hfss_shutdown)
    for s in (getattr(signal, "SIGINT", None),
              getattr(signal, "SIGTERM", None),
              getattr(signal, "SIGBREAK", None)):
        if s is not None:
            try:
                signal.signal(s, _handler)
            except (ValueError, OSError):                        # noqa: BLE001
                pass


class _Server(ThreadingHTTPServer):
    """The GUI's HTTP server.

    `daemon_threads`: a round is two real HFSS solves (~50 s each), so handler
    threads live for minutes.  Non-daemon ones keep the interpreter alive past
    Ctrl+C and make an exit look like a hang.

    `request_queue_size`: the stock value is 5.  Chrome happily holds six
    sockets open, and with a round tying up the handler threads for minutes the
    queue fills - at which point Windows *refuses* new connections while the
    process is still listed as LISTENING.  That looks exactly like a dead
    server (and it did, twice) while the loop underneath is fine.
    """

    daemon_threads = True
    request_queue_size = 64
    allow_reuse_address = True


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Filter Studio - coupling matrix synthesis GUI")
    ap.add_argument("--host", default="127.0.0.1",
                    help="bind address (default 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8765,
                    help="port (default 8765)")
    args = ap.parse_args(argv)

    PROJECT_DIR.mkdir(parents=True, exist_ok=True)
    if _load_last_synthesis():
        print(f"restored step-1 synthesis: N={last_synthesis.get('order')} "
              f"f0={float(last_synthesis.get('f0', 0)) / 1e9:.3f} GHz "
              f"(locked at {last_synthesis.get('locked_at')})")
    srv = _Server((args.host, args.port), Handler)
    print(f"Filter Studio synthesis GUI: http://{args.host}:{args.port}/")
    print(f"projects: {PROJECT_DIR}")
    _install_shutdown_hooks()
    watchdog = threading.Thread(target=_hfss_idle_watchdog,
                               name="hfss-idle", daemon=True)
    watchdog.start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")
    finally:
        _hfss_shutdown()


if __name__ == "__main__":
    main()
