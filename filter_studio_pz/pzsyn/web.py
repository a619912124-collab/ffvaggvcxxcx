"""PZ Studio 的 Web 服务：单页应用 + JSON API。

技术栈与 filter_studio_v3 保持一致（标准库 ThreadingHTTPServer，无外部依赖），
端口默认 8770，避免与 v3 的 8767 冲突。
"""
from __future__ import annotations

import json
import math
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

from .matrix import matrix_report, topology_report
from .optimize import compute_spec_margins, explore_designs, optimize_real_zeros
from .pe import DEFAULT_FIT_SPAN, extract_pz
from .poly import Synthesis, synthesize, response_metrics, ripple_to_epsilon
from .circuit import analyze_snp, DEFAULT_EXTERNAL, DEFAULT_CAVITY
from .projects import (delete_project, list_projects, load_project,
                       save_project)
from .touchstone import read_touchstone_full

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
DEFAULT_PORT = 8770


def parse_zeros(raw) -> list[complex]:
    zeros = []
    for z in raw or []:
        if isinstance(z, (list, tuple)) and len(z) == 2:
            zeros.append(complex(float(z[0]), float(z[1])))
        else:
            zeros.append(complex(float(z), 0.0))
    return zeros


def _zero_nodes(body: dict) -> list[tuple[int, int]]:
    """``body["zero_nodes"]`` -> 交叉耦合边列表（空 = 不指定拓扑）。

    每项是 ``[i, j]``（产生该零点的耦合节点，1 起算的腔号）或 ``null``。
    只收**交叉耦合**（``|i-j| >= 2``）：主线与对角由腔数自动补全，写了也
    不该当成「用户拓扑」—— 报出来，免得界面上以为指定了其实被丢掉。
    """
    raw = body.get("zero_nodes") or []
    n = int(body.get("order") or 0)
    out: list[tuple[int, int]] = []
    for item in raw:
        if not item:
            continue
        try:
            i, j = int(item[0]), int(item[1])
        except (TypeError, ValueError, IndexError):
            raise ValueError("零点的耦合节点要填两个整数 i / j（或都留空）")
        if i > j:
            i, j = j, i
        if i == j:
            raise ValueError(f"耦合节点 {i}-{j} 是同一个腔：交叉耦合要两个不同的腔")
        if n and not (1 <= i and j <= n):
            raise ValueError(f"耦合节点 {i}-{j} 超出腔号范围 1..{n}")
        if j == i + 1:
            raise ValueError(f"耦合节点 {i}-{j} 是主线耦合（相邻腔），"
                             "不用指定 —— 交叉耦合要隔一个腔以上（如 1-3、1-4）")
        if (i, j) in out:
            raise ValueError(f"耦合节点 {i}-{j} 被两个零点重复指定")
        out.append((i, j))
    return out


def parse_specs(body) -> list[tuple[float, float, float]]:
    """body["specs"] -> [(f1_mhz, f2_mhz, req_db)]，过滤不完整行。"""
    out = []
    for sp in body.get("specs") or []:
        try:
            f1 = float(sp.get("f1_mhz") or 0.0)
            req = float(sp.get("db") or 0.0)
        except (TypeError, ValueError):
            continue
        if f1 <= 0.0 or req <= 0.0:
            continue
        f2 = float(sp.get("f2_mhz") or 0.0) or f1
        if f2 < f1:
            f1, f2 = f2, f1
        out.append((f1, f2, req))
    return out


def parse_widen_pct(body) -> float:
    """body["widen_pct"] -> 每侧展宽上限（% 需求带宽），夹取到 [0, 100]。"""
    try:
        v = float(body.get("widen_pct") or 0.0)
    except (TypeError, ValueError):
        v = 0.0
    return min(max(v, 0.0), 100.0)


def parse_df_mhz(body) -> tuple[float, float]:
    """body["df_mhz"] -> (Δf_L, Δf_H) 设计带偏移（MHz，下/上）。"""
    raw = body.get("df_mhz") or [0.0, 0.0]
    try:
        d1 = float(raw[0])
        d2 = float(raw[1]) if len(raw) > 1 else 0.0
    except (TypeError, ValueError, IndexError):
        d1 = d2 = 0.0
    return d1, d2


def base_edges(f0_ghz: float, bw_mhz: float) -> tuple[float, float]:
    """几何中心口径：f0=√(fl·fh) -> (fl_hz, fh_hz)。"""
    f0 = f0_ghz * 1e9
    fbw = bw_mhz * 1e6 / f0
    s = math.sqrt(1.0 + 0.25 * fbw * fbw)
    return f0 * (s - 0.5 * fbw), f0 * (s + 0.5 * fbw)


def _complex_payload(z):
    return [float(np.real(z)), float(np.imag(z))]


def _effective_band(body: dict) -> tuple[float, float]:
    """基础频带 + Δf 偏移（下/上）= 实际设计带 -> (f0_hz, fbw)。"""
    f0_ghz = float(body.get("f0_ghz") or 1.91)
    bw_mhz = float(body.get("bw_mhz") or 56.0)
    d1, d2 = parse_df_mhz(body)
    fl_hz, fh_hz = base_edges(f0_ghz, bw_mhz)
    fl_hz += d1 * 1e6
    fh_hz += d2 * 1e6
    if fh_hz <= fl_hz + 1.0:
        raise ValueError("展宽偏移过大：设计带上下边频交叉")
    f0_eff = math.sqrt(fl_hz * fh_hz)
    return f0_eff, (fh_hz - fl_hz) / f0_eff


def synth_from_body(body: dict) -> Synthesis:
    """请求体 -> Synthesis（综合 + 设计带换算），供各接口共用。"""
    order = int(body.get("order") or 5)
    rl_db = float(body.get("rl_db") or 22.0)
    mode = str(body.get("mode") or "equiripple")
    zeros = parse_zeros(body.get("zeros"))
    refl = body.get("refl_zeros")
    if refl:
        refl = [complex(float(z[0]), float(z[1]))
                if isinstance(z, (list, tuple)) else complex(float(z), 0.0)
                for z in refl]
    f0_eff, fbw_eff = _effective_band(body)
    return synthesize(order, rl_db, zeros, mode=mode, refl_zeros=refl,
                     f0_hz=f0_eff, bw_hz=fbw_eff * f0_eff)


def synth_payload(body: dict) -> dict:
    """把一次请求变成完整的响应 JSON（曲线/表格/多项式）。"""
    order = int(body.get("order") or 5)
    rl_db = float(body.get("rl_db") or 22.0)
    qu = float(body.get("qu") or 0.0)
    span_bw = float(body.get("span_bw") or 4.0)
    points = int(body.get("points") or 1601)
    mode = str(body.get("mode") or "equiripple")
    zeros = parse_zeros(body.get("zeros"))
    specs = parse_specs(body)

    f0_eff, fbw_eff = _effective_band(body)
    syn = synth_from_body(body)
    resp = response_metrics(syn, qu=qu, span_bw=span_bw, points=points)

    e_complex = np.max(np.abs(np.imag(syn.e_omega)))
    payload = {
        "ok": True,
        "f0_ghz": f0_eff / 1e9,
        "bw_mhz": fbw_eff * f0_eff / 1e6,
        "order": order,
        "mode": mode,
        "eps": float(syn.eps),
        "eps_rl": float(syn.eps_rl),
        "ripple_theory_db": float(10.0 * np.log10(1.0 + syn.eps_rl ** 2)),
        "qu": float(qu),
        "curves": {
            "freq_ghz": resp["freq_ghz"],
            "s21_db": resp["s21_db"],
            "s11_db": resp["s11_db"],
            "gd_ns": resp["gd_ns"],
        },
        "metrics": resp["metrics"],
        "zeros": syn.tz_table(),
        "reflection": [{"re": float(np.real(z)), "im": float(np.imag(z))}
                       for z in syn.refl_omega],
        "poles": syn.pole_table(),
        "polys": {
            "F": [float(v) for v in np.real(syn.f_omega)],
            "P": [float(v) for v in np.real(syn.p_omega)],
            "E": [_complex_payload(v) for v in syn.e_omega],
            "E_s": [float(v) for v in syn.e_s],
        },
        "e_is_real": bool(e_complex < 1e-9),
        "e_imag_max": float(e_complex),
        "e_s_imag_max": float(np.max(np.abs(np.imag(syn.e_s)))),
    }
    if specs:
        payload["spec_margins"] = compute_spec_margins(syn, qu, specs)
    return payload


class Handler(BaseHTTPRequestHandler):
    server_version = "PZStudio/0.1"

    def log_message(self, fmt, *args):      # 安静：只在 stderr 打错误
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            fn = os.path.join(STATIC_DIR, "index.html")
            try:
                with open(fn, "rb") as fh:
                    self._send(200, fh.read(), "text/html; charset=utf-8")
            except OSError as exc:
                self._send(500, f"index.html 读取失败: {exc}", "text/plain")
            return
        if path == "/api/health":
            self._send(200, json.dumps({"ok": True}))
            return
        if path == "/api/projects":
            self._send(200, json.dumps(list_projects(), ensure_ascii=False))
            return
        if path == "/api/project/load":
            q = parse_qs(urlparse(self.path).query)
            name = (q.get("name") or [""])[0]
            try:
                self._send(200, json.dumps(load_project(name),
                                           ensure_ascii=False))
            except ValueError as exc:
                self._send(200, json.dumps({"ok": False, "error": str(exc)},
                                           ensure_ascii=False))
            return
        self._send(404, "not found", "text/plain")

    def do_POST(self):
        path = urlparse(self.path).path
        if path not in ("/api/synthesize", "/api/optimize", "/api/explore",
                        "/api/matrix", "/api/pe", "/api/circuit", "/api/hfss",
                        "/api/project/save", "/api/project/delete"):
            self._send(404, json.dumps({"ok": False, "error": "未知接口"}))
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
            if path == "/api/optimize":
                out = self._optimize(body)
            elif path == "/api/explore":
                out = self._explore(body)
            elif path == "/api/matrix":
                out = self._matrix(body)
            elif path == "/api/pe":
                out = self._pe(body)
            elif path == "/api/circuit":
                out = self._circuit(body)
            elif path == "/api/hfss":
                out = self._hfss(body)
            elif path == "/api/project/save":
                out = save_project(body.get("name"), body.get("project"))
            elif path == "/api/project/delete":
                out = delete_project(body.get("name"))
            else:
                out = synth_payload(body)
            self._send(200, json.dumps(out, ensure_ascii=False))
        except ValueError as exc:
            # 设计输入问题：只回原始中文提示，别带 ValueError: 前缀
            self._send(200, json.dumps({"ok": False, "error": str(exc)},
                                       ensure_ascii=False))
        except Exception as exc:                                  # noqa: BLE001
            self._send(200, json.dumps(
                {"ok": False, "error": f"{type(exc).__name__}: {exc}"},
                ensure_ascii=False))

    @staticmethod
    def _hfss(body: dict) -> dict:
        """AEDT 联动：连接/读变量/写变量/求解导出 snp/矩阵提取。

        所有 AEDT 交互都在子进程里跑（见 pzsyn/hfss_session.py）。
        """
        from .hfss_session import payload as hfss_payload
        return hfss_payload(body)

    @staticmethod
    def _matrix(body: dict) -> dict:
        """零极点综合 -> N+2 耦合矩阵（横向/折叠/箭头）+ 物理量 + 自校验。

        ``body["zero_nodes"]`` 给了零点对应的耦合节点（``[[i, j] | null, …]``，
        与**未展开**的零点一一对应）就走**拓扑实现**：把矩阵旋到「主线 +
        这些旁路」上，例如 1-3 与 1-4 组成 CQ 出一高一低两个零点。空/None
        = 旧行为（按 form 给规范形）。
        """
        form = str(body.get("form") or "folded").strip().lower()
        syn = synth_from_body(body)
        nodes = _zero_nodes(body)
        if nodes:
            out = topology_report(syn, nodes)
        else:
            out = matrix_report(syn, form=form)
        out["ok"] = True
        return out

    @staticmethod
    def _pe(body: dict) -> dict:
        """从 .s2p 提取零极点（实测识别）。"""
        return pe_payload(body)

    @staticmethod
    def _circuit(body: dict) -> dict:
        """snp 多端口 -> 腔端口端接变换 -> 响应指标 + 逐腔调谐。"""
        return circuit_payload(body)

    @staticmethod
    def _optimize(body: dict) -> dict:
        order = int(body.get("order") or 5)
        rl_db = float(body.get("rl_db") or 22.0)
        f0_ghz = float(body.get("f0_ghz") or 1.91)
        bw_mhz = float(body.get("bw_mhz") or 56.0)
        qu = float(body.get("qu") or 0.0)
        zeros = parse_zeros(body.get("zeros"))
        specs = parse_specs(body)
        widen_pct = parse_widen_pct(body)
        # 手动 Δf 偏移（下为负）作为寻优起点：w=(−Δf_L, +Δf_H)
        d1, d2 = parse_df_mhz(body)
        # 「理想」= 只追抑制/插损，不卡通带回波（Chebyshev 综合本身已等波纹，
        # 寻优拿它当既成事实）；「规格」= 通带回波与阻带抑制**同为硬约束**，
        # 缺一项都不算可行。缺省按规格，rl_req_db 缺省时用综合的 rl_db。
        # 字段名用 opt_mode：**不能叫 mode** —— body() 的 mode 是综合模式
        # （Chebyshev/…），同名会被误读。
        mode = str(body.get("opt_mode") or "spec").lower()
        rl_req = None
        if mode != "ideal":
            v = body.get("rl_req_db")
            rl_req = float(v) if v not in (None, "") else rl_db
        out = optimize_real_zeros(order, rl_db, f0_ghz * 1e9,
                                  bw_mhz * 1e6, qu, zeros, specs,
                                  widen_max_hz=widen_pct / 100.0
                                  * bw_mhz * 1e6,
                                  widen_init_hz=(-d1 * 1e6, d2 * 1e6),
                                  rl_req_db=rl_req)
        out["ok"] = True
        out["mode"] = mode
        return out

    @staticmethod
    def _explore(body: dict) -> dict:
        order = int(body.get("order") or 5)
        rl_db = float(body.get("rl_db") or 22.0)
        f0_ghz = float(body.get("f0_ghz") or 1.91)
        bw_mhz = float(body.get("bw_mhz") or 56.0)
        qu = float(body.get("qu") or 0.0)
        zeros = parse_zeros(body.get("zeros"))
        specs = parse_specs(body)
        nz_current = sum(1 for z in zeros if abs(z.imag) < 1e-9)
        widen_pct = parse_widen_pct(body)
        # workers 缺省=自动并行；传 1 可强制串行（排查/对比用）
        try:
            workers = int(body["workers"]) if body.get("workers") else None
        except (TypeError, ValueError):
            workers = None
        out = explore_designs(order, rl_db, f0_ghz * 1e9,
                              bw_mhz * 1e6, qu, specs, nz_current=nz_current,
                              widen_max_hz=widen_pct / 100.0 * bw_mhz * 1e6,
                              workers=workers)
        out["ok"] = True
        out["widen_pct"] = widen_pct
        return out


def pe_payload(body: dict) -> dict:
    """读 .s2p -> 提取零极点 -> 返回可直接画图的曲线。

    f0/带宽建议直接传**设计值**：极点的 Ω 坐标依赖这组取值，提取与综合
    目标用同一把尺，闭环里才能直接比。不传则从 |S21| 的 −3 dB 带边估计。
    """
    path = str(body.get("path") or "").strip().strip('"')
    if not path:
        raise ValueError("请给出 .s2p 文件路径")
    if not os.path.isfile(path):
        raise ValueError(f"找不到文件：{path}")
    f0 = body.get("f0_ghz")
    bw = body.get("bw_mhz")
    f0_hz = float(f0) * 1e9 if f0 else None
    bw_hz = float(bw) * 1e6 if bw else None
    band = None
    if f0_hz and bw_hz:
        band = (f0_hz - 6.0 * bw_hz, f0_hz + 6.0 * bw_hz)
    note: dict = {}
    f, s11, s21, _s12, s22 = read_touchstone_full(path, band_hz=band, note=note)

    def _int(key):
        v = body.get(key)
        if v in (None, "", 0, "0"):
            return None
        try:
            return int(v)
        except (TypeError, ValueError):
            return None

    def _float(key):
        v = body.get(key)
        if v in (None, ""):
            return None
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    out = extract_pz(f, s11, s21, s22,
                     n=_int("n"), nz=_int("nz"),
                     f0_hz=f0_hz, bw_hz=bw_hz,
                     fit_span=(_float("fit_span")
                               if _float("fit_span") else DEFAULT_FIT_SPAN),
                     edge_db=_float("edge_db") or 3.0)
    syn = out.pop("syn")
    s11m, s21m = syn.s_params(f)
    db = lambda x: 20.0 * np.log10(np.maximum(np.abs(x), 1e-15))
    out["curve"] = {
        "freq_ghz": (f / 1e9).tolist(),
        "s21_db": db(s21).tolist(),
        "s11_db": db(s11).tolist(),
        "s21_model_db": db(s21m).tolist(),
        "s11_model_db": db(s11m).tolist(),
    }
    out["file"] = {
        "path": os.path.abspath(path),
        "n_points": int(f.size),
        "opt_line": note.get("opt_line"),
        "unit_scale": note.get("scale"),
    }
    out["ok"] = True
    return out


def circuit_payload(body: dict) -> dict:
    """读 .sNp -> 腔端口端接 -> 响应指标 + 逐腔调谐建议。

    腔端口默认**开路**（Γ=+1）：HFSS 的内部 lump port 是 50 Ω，直接读
    S21 会把谐振器短路，实测端到端只有 -99 dB。开路后才是真实滤波器响应。
    """
    path = str(body.get("path") or "").strip().strip('"')
    if not path:
        raise ValueError("请给出 .sNp 文件路径")
    if not os.path.isfile(path):
        raise ValueError(f"找不到文件：{path}")

    def _int(key, default=None):
        v = body.get(key)
        if v in (None, "", 0, "0"):
            return default
        try:
            return int(v)
        except (TypeError, ValueError):
            return default

    def _float(key, default=None):
        v = body.get(key)
        if v in (None, ""):
            return default
        try:
            return float(v)
        except (TypeError, ValueError):
            return default

    # 腔端口端接：None = 开路（默认）；给了 z_ohm 就按该阻抗折算
    gamma = None
    z_ohm = _float("cavity_z_ohm")
    if z_ohm is not None and z_ohm > 0:
        z0 = _float("z0", 50.0) or 50.0
        gamma = complex((z_ohm - z0) / (z_ohm + z0))
    elif body.get("cavity_short"):
        gamma = complex(-1.0)                    # 短路

    ext = body.get("external_ports")
    cav = body.get("cavity_ports")
    ext = tuple(int(p) - 1 for p in ext) if ext else DEFAULT_EXTERNAL
    cav = tuple(int(p) - 1 for p in cav) if cav else DEFAULT_CAVITY

    n_cav = len(cav)
    out = analyze_snp(
        path,
        n_ports=_int("n_ports"),
        gamma_t=gamma,
        ext=ext,
        cav=cav,
        z0=_float("z0", 50.0) or 50.0,
        n=_int("order", n_cav) or n_cav,
        fc_hz=(_float("f0_ghz") or 2.684) * 1e9,
        bw_hz=(_float("bw_mhz") or 190.0) * 1e6,
    )
    out["file"] = {"path": os.path.abspath(path)}
    out["ok"] = True
    return out


def serve(port: int = DEFAULT_PORT):
    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"PZ Studio: http://127.0.0.1:{port}/")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    p = DEFAULT_PORT
    if len(sys.argv) > 1:
        p = int(sys.argv[1])
    serve(p)
