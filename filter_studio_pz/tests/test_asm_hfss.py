"""HFSS 真实链路的 ASM 闭环测试。

真实链路是「改几何 → HFSS 求解 → 导出 .s10p → 读 snp → 提取 x_c → 解 Δx_f」。
这里把第一步换成解析模型（几何 → 腔块 Y → 完整 10 端口 Y → S → 写 snp），
**其余每一步都是生产代码**：读 snp、外部端接 Schur 补、裸导纳回归、
腔端口开路取响应、run_asm 主循环。

合成网络故意带上真实链路的三条「脏」特征：
  * 内部 lump port 的耦合系数 κ_k ≠ 1（C_kk = κ_k²，实测 0.16~0.26）；
  * 腔块里带损耗（Re(Y) ≠ 0）；
  * 灵敏度不是 1（1 mm ≠ 1 Ω），逼雅可比必须真的测出来。
"""
from __future__ import annotations

import os

import numpy as np
import pytest

from pzsyn.asm import ASMConfig, Variable, run_asm
from pzsyn.asm_hfss import (ASMDefaults, HFSSMeasurer, SimFailed, build_variables,
                            bypass_edges, extract_xc, payload, start_run,
                            target_matrix_for, xc_from_meas, xc_target)
from pzsyn.matrix import canonicalize_signs, cm_response, realize_topology
from pzsyn.poly import f_to_omega, synthesize
from pzsyn.snp import write_snp, y_to_s

F0 = 2.684e9
BW = 190e6
N = 8
N2 = N + 2


@pytest.fixture(scope="module")
def syn():
    return synthesize(N, 22.0, [complex(-2.2, 0.0), complex(2.6, 0.0)],
                      f0_hz=F0, bw_hz=BW)


@pytest.fixture(scope="module")
def topo(syn):
    """用户拓扑：主线 + (1,3) 写死 + (1,4) 可调。"""
    return target_matrix_for(syn, [{"i": 1, "j": 3}, {"i": 1, "j": 4}])


# ---------------------------------------------------------------------------
# 合成 snp 生成器（几何 → 10 端口 S）
# ---------------------------------------------------------------------------
class FakeHFSS:
    """几何 → 裸网络 10 端口导纳 → S → 写 .s10p。

    口径与真实 snp 一致（``A = Y_bare + R``，``Y_bare = jΩC + jM``）：

        Y_cc = D·(jΩ·I + jM_mode)·D        D = diag(κ)  ← 端口耦合系数
        Y_pc = j·M_Sc·D,  Y_cp = j·D·M_cS,  Y_pp = jΩ·c_S + jM_SS

    于是按参考阻抗端接的 Schur 补 ``Y_cc − Y_ce(Y_ee+I)⁻¹Y_ec`` 正好是
    ``D·[jΩ + jM_mode + M_S1²e₁e₁ᵀ + M_LN²e_Ne_Nᵀ]·D`` —— 腔对角电容 C_kk=κ_k²、
    腔谐振 Ω_k=−M_mode,kk、腔间 M'_ik=M_mode,ik、抽头 |M_S1|=√(Re(Y₁₁)/C₁₁)，
    全部与 κ 无关，正是 ``xc_from_meas`` 读的那几个量。
    """

    def __init__(self, m_star, entries, gains, kappa=None, delta=None,
                 f0_hz=F0, bw_hz=BW, points=201, span_omega=2.5,
                 x_star=None, cross_talk=0.0, seed=0):
        self.m_star = np.asarray(m_star, float)
        self.entries = [tuple(e) for e in entries]
        self.gains = np.asarray(gains, float)
        self.kappa = (np.full(N, 0.45) if kappa is None
                      else np.asarray(kappa, float))
        self.delta = (np.zeros(N) if delta is None
                      else np.asarray(delta, float))
        self.f0_hz = float(f0_hz)
        self.bw_hz = float(bw_hz)
        self.fbw = self.bw_hz / self.f0_hz
        self.x_star = (np.zeros(len(self.entries)) if x_star is None
                       else np.asarray(x_star, float))
        self.omega = np.linspace(-span_omega, span_omega, int(points))
        from pzsyn.poly import omega_to_f
        self.freq = omega_to_f(self.omega, self.f0_hz, self.fbw)
        self.cross_talk = float(cross_talk)
        self.rng = np.random.default_rng(seed)
        if cross_talk:
            t = self.rng.standard_normal((len(self.entries), N, N))
            self.talk = cross_talk * 0.5 * (t + np.swapaxes(t, 1, 2))
        else:
            self.talk = None
        self.n_calls = 0
        self.last_values = None
        self.var_names = []

    # -- 腔模矩阵（不含端口，随几何变） -----------------------------------
    def mode_matrix(self, x_f):
        d = np.asarray(x_f, float) - self.x_star
        m = np.array(self.m_star[1:-1, 1:-1], float)
        m_sc = np.array(self.m_star[0, 1:-1], float)          # 源 → 腔
        m_cl = np.array(self.m_star[1:-1, -1], float)         # 腔 → 负载
        for j, (i, k) in enumerate(self.entries):
            g = self.gains[j] * d[j]
            if i == k:                                        # 腔频 Ω_k += g·d
                m[i - 1, i - 1] -= g
            elif i == 0:                                      # 源抽头
                m_sc[k - 1] += g
            elif k == N2 - 1:                                 # 负载抽头
                m_cl[i - 1] += g
            else:                                             # 腔间 M'_ik += g·d
                m[i - 1, k - 1] += g
            if self.talk is not None:
                m += self.gains[j] * d[j] * self.talk[j]
        return m, m_sc, m_cl

    def y_full(self, x_f):
        m, m_sc, m_cl = self.mode_matrix(x_f)
        d = np.diag(self.kappa)
        y = np.zeros((self.omega.size, N2, N2), complex)
        loss = np.diag(self.delta)
        for idx, om in enumerate(self.omega):
            yc = d @ (1j * om * np.eye(N) + 1j * m + loss) @ d
            y[idx, 2:, 2:] = yc
            y[idx, 0, 2:] = 1j * m_sc * self.kappa
            y[idx, 2:, 0] = 1j * self.kappa * m_sc
            y[idx, 1, 2:] = 1j * m_cl * self.kappa
            y[idx, 2:, 1] = 1j * self.kappa * m_cl
        return y

    def __call__(self, values: dict, out_path: str) -> dict:
        self.n_calls += 1
        self.last_values = dict(values)
        x = np.array([values[name] for name in self.var_names], float)
        s = y_to_s(self.y_full(x))
        write_snp(out_path, self.freq, s, z0=50.0,
                  comment="synthetic 8-cavity network for ASM tests")
        return {"ok": True, "path": out_path, "message": "ok"}


def _entries_full():
    """8 腔 + 主线 7 + 抽头 2 + 交叉 (1,3)(1,4) = 19 个自由度。"""
    ent = [(k, k) for k in range(1, N + 1)]
    ent += [(k, k + 1) for k in range(1, N)]
    ent += [(0, 1), (N, N + 1)]
    ent += [(1, 3), (1, 4)]
    return ent


def _var_names(entries):
    names = []
    for (i, k) in entries:
        if i == k:
            names.append(f"r{i}")
        elif i == 0:
            names.append("in1")
        elif k == N2 - 1:
            names.append("in2")
        else:
            names.append(f"r{i}r{k}")
    return names


def _make_sim(tmp_path, m_star, entries, gains, **kw):
    sim = FakeHFSS(m_star, entries, gains, **kw)
    sim.var_names = _var_names(entries)
    counter = {"n": 0}

    def simulate(values):
        counter["n"] += 1
        out = os.path.join(str(tmp_path), f"sim_{counter['n']:03d}.s10p")
        return sim(values, out)
    return sim, simulate


def _rows(entries, x0, lo=None, hi=None, cap=0.5, step=0.02):
    rows = []
    for (i, k), name, v in zip(entries, _var_names(entries), x0):
        rows.append({"var": name, "i": i, "j": k, "kind":
                     "res" if i == k else ("tap" if (i == 0 or k == N2 - 1)
                                           else "coup"),
                     "x0": float(v), "lo": lo, "hi": hi,
                     "step": step, "cap": cap, "label": name})
    return rows


# ---------------------------------------------------------------------------
# 目标矩阵 / x_c 口径
# ---------------------------------------------------------------------------
def test_realize_topology_puts_zeros_on_1_3_and_1_4(topo):
    m = topo["m"]
    assert topo["method"] in ("givens", "entries")
    assert topo["rmse"] < 1e-6
    # 交叉耦合必须落在 (1,3) 与 (1,4) 上，别处为 0
    assert abs(m[1, 3]) > 1e-3 and abs(m[1, 4]) > 1e-3
    for i in range(N2):
        for k in range(i + 2, N2):
            if (i, k) in ((1, 3), (1, 4)):
                continue
            assert abs(m[i, k]) < 1e-6, f"({i},{k}) 应为 0"
    # 主线全正（符号规范固定）
    for k in range(N2 - 1):
        assert m[k, k + 1] > 0
    # 保响应
    assert topo["verify"]["s11_err"] < 1e-8
    assert topo["verify"]["s21_mag_err"] < 1e-8


def test_bypass_edges_skips_mainline_and_diagonal():
    rows = [{"i": 1, "j": 1}, {"i": 1, "j": 2}, {"i": 0, "j": 1},
            {"i": 1, "j": 3}, {"i": 1, "j": 4}, {"i": 2, "j": 0}]
    assert bypass_edges(rows, N2) == [(0, 2), (1, 3), (1, 4)]

def test_xc_target_and_meas_use_same_convention(topo, tmp_path):
    entries = _entries_full()
    m_star = topo["m"]
    xt = xc_target(m_star, entries)
    # 腔频目标 ≈ 0（同步调谐），抽头取模长
    for j, (i, k) in enumerate(entries):
        if i == k:
            assert abs(xt[j]) < 0.1
        if (i, k) in ((0, 1), (N, N + 1)):
            assert xt[j] > 0

    sim, _simulate = _make_sim(tmp_path, m_star, entries,
                               np.full(len(entries), 20.0))
    sim.var_names = _var_names(entries)
    res = sim({n: 0.0 for n in sim.var_names},
              os.path.join(str(tmp_path), "zero.s10p"))
    ex = extract_xc(res["path"], F0, BW, span=1.2)
    xc, ok, _note = xc_from_meas(ex, entries)
    assert ex["n"] == N
    # x* 处：实测应贴合目标（κ 无关口径成立）
    assert float(np.max(np.abs(xc - xt))) < 0.05
    assert all(ok)


def test_extract_xc_kappa_independent(topo, tmp_path):
    """换一组 κ（端口耦合系数），x_c 不该变 —— 这是选物理量做 x_c 的理由。"""
    entries = _entries_full()
    m_star = topo["m"]
    out = {}
    for tag, kappa in (("a", np.full(N, 0.45)),
                       ("b", np.linspace(0.35, 0.6, N))):
        sim, _simulate = _make_sim(tmp_path, m_star, entries,
                                   np.full(len(entries), 20.0), kappa=kappa)
        sim.var_names = _var_names(entries)
        res = sim({n: 0.0 for n in sim.var_names},
                  os.path.join(str(tmp_path), f"k_{tag}.s10p"))
        ex = extract_xc(res["path"], F0, BW, span=1.2)
        out[tag] = xc_from_meas(ex, entries)[0]
    assert float(np.max(np.abs(out["a"] - out["b"]))) < 0.02


# ---------------------------------------------------------------------------
# 闭环
# ---------------------------------------------------------------------------
def test_measurer_returns_response_and_xc(topo, tmp_path):
    entries = _entries_full()
    m_star = topo["m"]
    gains = np.full(len(entries), 25.0)
    sim, simulate = _make_sim(tmp_path, m_star, entries, gains)
    meas = HFSSMeasurer(syn_placeholder(), entries, _var_names(entries),
                        F0, BW, simulate=simulate, span=1.2)
    out = meas(np.zeros(len(entries)))
    assert out["xc"].shape == (len(entries),)
    assert np.isfinite(out["resp_db"]) and np.isfinite(out["resp_lin"])
    assert meas.n_calls == 1
    assert os.path.isfile(out["path"])


def syn_placeholder():
    return synthesize(N, 22.0, [complex(-2.2, 0.0), complex(2.6, 0.0)],
                      f0_hz=F0, bw_hz=BW)


def test_run_asm_converges_on_synthetic_snp(topo, tmp_path):
    """完整闭环：x_f 从偏移处出发，应在几轮内把响应压到目标。"""
    entries = _entries_full()
    m_star = topo["m"]
    gains = np.full(len(entries), 25.0)      # 1 mm → 25 Ω（远不是 1）
    rng = np.random.default_rng(7)
    x0 = rng.uniform(-0.03, 0.03, len(entries))   # 起始失谐 ≲ 1 带宽

    sim, simulate = _make_sim(tmp_path, m_star, entries, gains,
                              delta=np.full(N, 2e-4))
    rows = _rows(entries, x0, lo=-0.5, hi=0.5, cap=0.05)
    variables = build_variables(rows)
    meas = HFSSMeasurer(syn_placeholder(), entries, [v.name for v in variables],
                        F0, BW, simulate=simulate, span=1.2)
    cfg = ASMConfig(f0_hz=F0, bw_hz=BW, max_iter=12, trust=0.05,
                    trust_max=0.2, jac_mode="probe_diag",
                    tol_xc=0.02, tol_resp_db=0.5, tol_resp_lin=0.02)
    out = run_asm(variables, None, syn_placeholder(), cfg,
                  measure=meas, x_star=xc_target(m_star, entries),
                  m_star=m_star)
    assert out["ok"]
    assert out["n_sim"] <= 14          # 首轮 1 + 探测 1 + 迭代 ≤ 12
    assert out["resp_lin"] < 0.05, out["history"][-1]
    assert out["xc_err"] < 0.2


def test_run_asm_stops_on_request(topo, tmp_path):
    entries = _entries_full()
    m_star = topo["m"]
    gains = np.full(len(entries), 25.0)
    sim, simulate = _make_sim(tmp_path, m_star, entries, gains)
    rows = _rows(entries, np.full(len(entries), 0.03), lo=-0.5, hi=0.5)
    variables = build_variables(rows)
    meas = HFSSMeasurer(syn_placeholder(), entries, [v.name for v in variables],
                        F0, BW, simulate=simulate)
    cfg = ASMConfig(f0_hz=F0, bw_hz=BW, max_iter=20, trust=0.05,
                    jac_mode="probe_diag", tol_xc=1e-9,
                    tol_resp_db=1e-9, tol_resp_lin=1e-9)
    calls = {"n": 0}

    def stop():
        calls["n"] += 1
        return calls["n"] >= 2

    out = run_asm(variables, None, syn_placeholder(), cfg, measure=meas,
                  x_star=xc_target(m_star, entries), m_star=m_star,
                  should_stop=stop)
    assert out["stopped"] is True
    assert out["reason"] == "用户停止"
    assert out["n_sim"] <= 4


def test_start_run_runs_in_background(topo, tmp_path):
    entries = _entries_full()
    m_star = topo["m"]
    gains = np.full(len(entries), 25.0)
    sim, simulate = _make_sim(tmp_path, m_star, entries, gains)
    rows = _rows(entries, np.zeros(len(entries)), lo=-0.5, hi=0.5)
    run = start_run(syn_placeholder(), rows, f0_hz=F0, bw_hz=BW,
                    simulate=simulate, opts={"max_iter": 3})
    for _ in range(200):
        snap = run.snapshot()
        if snap["status"] != "running":
            break
        import time
        time.sleep(0.05)
    assert run.status in ("done", "error", "stopped")
    assert run.result is not None or run.error
    assert run.topology["method"] in ("givens", "entries")


# ---------------------------------------------------------------------------
# 变量表校验
# ---------------------------------------------------------------------------
def test_build_variables_rejects_duplicate_var():
    rows = [{"var": "r1", "i": 1, "j": 1, "x0": 1.0},
            {"var": "r1", "i": 1, "j": 2, "x0": 1.0}]
    with pytest.raises(ValueError, match="两个自由度"):
        build_variables(rows)


def test_build_variables_rejects_x0_out_of_bounds():
    rows = [{"var": "r1", "i": 1, "j": 1, "x0": 2.0, "lo": 0.0, "hi": 1.0}]
    with pytest.raises(ValueError, match="上限"):
        build_variables(rows)


def test_build_variables_swaps_reversed_bounds():
    rows = [{"var": "r1", "i": 1, "j": 1, "x0": 0.5, "lo": 1.0, "hi": 0.0}]
    v = build_variables(rows)[0]
    assert v.lo == 0.0 and v.hi == 1.0


def test_build_variables_needs_at_least_one():
    with pytest.raises(ValueError):
        build_variables([{"var": "", "i": 1, "j": 1, "x0": 1.0}])


# ---------------------------------------------------------------------------
# 仿真失败
# ---------------------------------------------------------------------------
def test_measurer_raises_on_sim_failure(tmp_path):
    entries = [(1, 1)]

    def bad(values):
        return {"ok": False, "message": "求解没返回"}

    meas = HFSSMeasurer(syn_placeholder(), entries, ["r1"], F0, BW,
                        simulate=bad)
    with pytest.raises(SimFailed, match="求解没返回"):
        meas(np.array([0.0]))


# ---------------------------------------------------------------------------
# payload（HTTP 入口）
# ---------------------------------------------------------------------------
_BASE_BODY = {
    "order": 8, "rl_db": 22.0, "f0_ghz": F0 / 1e9, "bw_mhz": BW / 1e6,
    "zeros": [[-2.2, 0], [2.6, 0]],
}


def test_payload_preview_reports_targets():
    rows = [{"var": "r1", "i": 1, "j": 1, "x0": 1.0, "lo": 0.5, "hi": 1.5},
            {"var": "r1r2", "i": 1, "j": 2, "x0": 2.0},
            {"var": "r1r4", "i": 1, "j": 4, "x0": 0.8}]
    # 2 个有限零点要有 2 条旁路（1-3 写死 + 1-4），否则目标矩阵落不到拓扑上
    topo = [{"i": 1, "j": 3}, {"i": 1, "j": 4}]
    j = payload({**_BASE_BODY, "action": "asm_preview", "rows": rows,
                 "topo": topo})
    assert j["ok"]
    assert len(j["variables"]) == 3
    assert j["topology"]["achievable"] is True
    assert j["topology"]["method"] in ("givens", "entries")
    assert len(j["topology"]["zeros"]) == 2          # 综合的有限零点回传
    assert j["topology"]["off_axis"] == []
    assert abs(j["variables"][0]["target"]) < 0.1        # 腔频目标 ≈ 0
    # 真实链路默认分组探测：probe_diag 把 18 个变量塞进同一次探测，
    # 抽头/馈线串扰经外部端接 Schur 补灌进腔 1/腔 8 和两端耦合
    # （腔 8、r1r2、in1、r1r4 灵敏度符号反），实测 6 轮里 5 轮被拒。
    # probe_groups 按影响条目着色分组，8 腔 18 变量只要 3 次探测。
    assert j["defaults"]["jac_mode"] == "probe_groups"
    assert j["defaults"]["escalate_fd"] is True
    assert j["defaults"]["accept_by_rms"] is True


def test_payload_preview_flags_unrealizable_topology():
    """2 个有限零点只给 1 条旁路 → 必须报「不可实现」，不能假装目标就绪。

    这是拓扑 ↔ 零点没绑定的老坑：目标矩阵在拓扑外还留着 1e-3 量级的条目，
    闭环会拿一个几何上达不到的目标去调几十轮仿真。
    """
    rows = [{"var": "r1", "i": 1, "j": 1, "x0": 0.0},
            {"var": "r1r4", "i": 1, "j": 4, "x0": 0.0}]
    j = payload({**_BASE_BODY, "action": "asm_preview", "rows": rows,
                 "topo": [{"i": 1, "j": 4}]})
    assert j["ok"]
    tp = j["topology"]
    assert tp["achievable"] is False
    assert tp["method"] == "unrealizable"
    assert tp["rmse"] > 1e-6
    assert len(tp["zeros"]) == 2


def test_payload_start_refuses_unrealizable_topology():
    """不可实现的拓扑不许启动闭环（除非显式放行）。"""
    rows = [{"var": "r1", "i": 1, "j": 1, "x0": 0.0},
            {"var": "r1r4", "i": 1, "j": 4, "x0": 0.0}]
    j = payload({**_BASE_BODY, "action": "asm_start", "rows": rows,
                 "topo": [{"i": 1, "j": 4}]})
    assert j["ok"] is False
    assert "实现不了" in (j.get("message") or "")


def test_payload_status_unknown_run():
    j = payload({"action": "asm_status", "run_id": "nope"})
    assert j["ok"] is False


def test_payload_unknown_action():
    j = payload({"action": "asm_bogus"})
    assert j["ok"] is False


# ---------------------------------------------------------------------------
# HTTP 入口全流程：start -> 轮询 status -> 收敛 -> apply 写回几何
# ---------------------------------------------------------------------------
def test_payload_start_status_apply_end_to_end(topo, tmp_path, monkeypatch):
    """把「改几何 + 求解 + 导出」换成合成网络，其余走真实 HTTP 入口。

    验证：payload 能起后台闭环、status 轮询能拿到历史与结果、
    apply 把最优几何交回给「写变量」这一步（这里只记录被写入的值）。
    """
    import time

    import pzsyn.asm_hfss as ah
    from pzsyn.hfss_session import STATE

    entries = _entries_full()
    m_star = topo["m"]
    gains = np.full(len(entries), 25.0)
    sim, simulate = _make_sim(tmp_path, m_star, entries, gains)

    written: dict = {}
    monkeypatch.setattr(ah, "_default_simulate",
                        lambda *a, **k: simulate)
    monkeypatch.setattr(ah, "_write_values",
                        lambda values, project, design: written.update(values)
                        or {"ok": True, "path": "fake"})
    monkeypatch.setitem(STATE, "out_dir", str(tmp_path))

    rows = _rows(entries,
                 np.random.default_rng(11).uniform(-0.03, 0.03, len(entries)),
                 lo=-0.5, hi=0.5, cap=0.05)
    body = {**_BASE_BODY, "action": "asm_start", "rows": rows,
            "topo": [{"i": 1, "j": 3}, {"i": 1, "j": 4}],
            "opts": {"max_iter": 10}}
    j = payload(body)
    assert j["ok"], j.get("message")
    run_id = j["run_id"]

    snap = None
    for _ in range(600):
        snap = payload({"action": "asm_status", "run_id": run_id,
                        "history": True})
        assert snap["ok"]
        if snap["status"] != "running":
            break
        time.sleep(0.05)
    assert snap["status"] in ("done", "error", "stopped"), snap.get("error")
    assert snap["status"] == "done", snap.get("error")
    assert snap["history"], "status 应带迭代历史"
    # 起点是失谐的，所以必须真的迭代过（首轮 + 探测雅可比 + 至少一次修正）
    assert snap["result"]["n_sim"] >= 3

    # 写回：拿到的是本次闭环的最优几何，且变量名与绑定表一致
    ap = payload({"action": "asm_apply", "run_id": run_id})
    assert ap["ok"], ap.get("message")
    assert set(written) == set(_var_names(entries))
    assert all(np.isfinite(v) for v in written.values())
    # 闭环确实把几何往目标推了：写回值 ≠ 首步值
    x0 = [r["x0"] for r in rows]
    assert max(abs(written[n] - v) for n, v in zip(_var_names(entries), x0)) > 1e-4

    # reset 写回的是首步值
    written.clear()
    rs = payload({"action": "asm_reset", "run_id": run_id})
    assert rs["ok"]
    for n, v in zip(_var_names(entries), x0):
        assert abs(written[n] - v) < 1e-12


def test_payload_start_refuses_second_run(topo, tmp_path, monkeypatch):
    import time

    import pzsyn.asm_hfss as ah
    from pzsyn.hfss_session import STATE

    entries = _entries_full()
    sim, simulate = _make_sim(tmp_path, topo["m"], entries,
                              np.full(len(entries), 25.0))
    monkeypatch.setattr(ah, "_default_simulate", lambda *a, **k: simulate)
    monkeypatch.setitem(STATE, "out_dir", str(tmp_path))

    rows = _rows(entries, np.zeros(len(entries)), lo=-0.5, hi=0.5)
    body = {**_BASE_BODY, "action": "asm_start", "rows": rows,
            "opts": {"max_iter": 8}}
    first = payload(body)
    assert first["ok"], first.get("message")
    second = payload(body)
    assert second["ok"] is False and "已经有一个闭环" in second["message"]

    payload({"action": "asm_stop", "run_id": first["run_id"]})
    for _ in range(600):
        snap = payload({"action": "asm_status", "run_id": first["run_id"]})
        if snap["status"] != "running":
            break
        time.sleep(0.05)
    assert snap["status"] in ("done", "stopped", "error")


# ---------------------------------------------------------------------------
# 目标频带必须落在 snp 扫频范围内
# ---------------------------------------------------------------------------

def test_extract_flags_window_outside_sweep(topo, tmp_path):
    """目标频带在扫频之外时必须明说，不许静默拿全频带回归。

    实测原型：模型扫频 2.3–3.1 GHz、综合 3.6 GHz —— 回归窗口里一个频点都没有，
    全频带回归出来的 x_c 与目标毫无关系，但残差看着还挺像样。
    """
    entries = _entries_full()
    sim, _simulate = _make_sim(tmp_path, topo["m"], entries,
                               np.full(len(entries), 20.0))
    sim.var_names = _var_names(entries)
    res = sim(values={n: 0.0 for n in sim.var_names},
              out_path=os.path.join(str(tmp_path), "band.s10p"))
    # 仿真是按 F0/BW 生成的；换一个完全不同的 f0 去提取
    ex = extract_xc(res["path"], F0 * 1.34, BW, span=1.2)
    assert ex["window_ok"] is False
    assert ex["n_in_window"] < 8
    assert any("超出" in w for w in ex["warnings"])


def test_measurer_aborts_when_band_outside_sweep(topo, tmp_path):
    """闭环第一轮就中止，而不是拿垃圾 x_c 去改几何。"""
    entries = _entries_full()
    sim, simulate = _make_sim(tmp_path, topo["m"], entries,
                              np.full(len(entries), 20.0))
    sim.var_names = _var_names(entries)
    vs = build_variables(_rows(entries, np.zeros(len(entries))))
    meas = HFSSMeasurer(syn_placeholder(), entries,
                           [v.name for v in vs], F0 * 1.34, BW,
                           simulate=simulate, span=1.2)
    with pytest.raises(SimFailed) as ei:
        meas(np.zeros(len(entries)))
    assert "扫频" in str(ei.value)


# ---------------------------------------------------------------------------
# 僵尸闭环：线程被 BaseException 打死时，不许把 HFSS 独占锁死
# ---------------------------------------------------------------------------

def test_is_live_rejects_zombie_run():
    """``status == "running"`` 但 ``t1`` 已设 = 线程早退出了，不算「在跑」。

    实测 2026-12-06：沙箱的批量删除守卫在第 50 次删 worker 临时文件时抛了个
    ``except Exception`` 接不住的异常，``finally`` 照常设了 ``t1``，``status`` 却
    永远停在 ``running`` —— 之后 ``asm_start`` 一直拒绝起新闭环。
    """
    import time

    import pzsyn.asm_hfss as ah

    r = ah.Run([], ASMConfig(F0, BW), syn_placeholder(), np.zeros(0), None)
    assert ah.is_live(r) is True
    r.t1 = time.time()
    assert ah.is_live(r) is False
    r.t1 = None
    r.status = "done"
    assert ah.is_live(r) is False


def test_run_thread_marks_error_on_base_exception(monkeypatch):
    """BaseException 也必须落成 ``status="error"``，不能留僵尸。"""
    import pzsyn.asm_hfss as ah

    def boom(**_kw):
        raise KeyboardInterrupt("sandbox safe-delete guard")

    monkeypatch.setattr(ah, "run_asm", boom)
    r = ah.Run([], ASMConfig(F0, BW), syn_placeholder(), np.zeros(0), None)
    ah._run_thread(r, {})
    assert r.status == "error"
    assert "KeyboardInterrupt" in r.error
    assert r.t1 is not None
    assert ah.is_live(r) is False


def test_run_thread_never_leaves_status_running(monkeypatch):
    """``run_asm`` 正常返回但收尾自己抛异常时，也不能留下 running。"""
    import pzsyn.asm_hfss as ah

    class Bad(dict):
        def get(self, *_a, **_k):                                  # noqa: D102
            raise RuntimeError("收尾炸了")

    monkeypatch.setattr(ah, "run_asm", lambda **_kw: Bad(x_f=[0.0]))
    r = ah.Run([], ASMConfig(F0, BW), syn_placeholder(), np.zeros(0), None)
    ah._run_thread(r, {})
    assert r.status == "error"
    assert r.t1 is not None


def test_zombie_does_not_block_new_run(monkeypatch):
    """僵尸不拦新闭环，真正在跑的那个仍然拦得住。"""
    import time

    import pzsyn.asm_hfss as ah

    zombie = ah.Run([], ASMConfig(F0, BW), syn_placeholder(), np.zeros(0), None)
    zombie.status = "running"
    zombie.t1 = time.time()
    monkeypatch.setitem(ah.RUNS, zombie.id, zombie)
    assert any(ah.is_live(x) for x in ah.RUNS.values()) is False

    live = ah.Run([], ASMConfig(F0, BW), syn_placeholder(), np.zeros(0), None)
    monkeypatch.setitem(ah.RUNS, live.id, live)
    assert any(ah.is_live(x) for x in ah.RUNS.values()) is True


def test_asm_curves_payload_is_json_serializable(topo, tmp_path):
    """``asm_curves`` 的返回必须能直接 json.dumps —— 曾经因为 curves 里留了
    ndarray，前端拿到的是 {"ok": false, "error": "Object of type ndarray is
    not JSON serializable"}（2026-12-06 实际踩到）。"""
    import json

    import pzsyn.asm_hfss as ah

    entries = _entries_full()
    m_star = topo["m"]
    sim, _simulate = _make_sim(tmp_path, m_star, entries,
                               np.full(len(entries), 20.0))
    res = sim({n: 0.0 for n in sim.var_names},
              os.path.join(str(tmp_path), "curves.s10p"))

    body = {
        "order": N, "rl_db": 22.0, "mode": "equiripple",
        "zeros": [-2.2, 2.6], "f0_ghz": F0 / 1e9, "bw_mhz": BW / 1e6,
        "df_mhz": [0.0, 0.0],
        "rows": _rows(entries, np.zeros(len(entries))),
        "path": res["path"], "opts": {"plot_span": 3.0, "n_om": 121},
    }
    out = ah._curves(body)
    assert out["ok"] is True, out.get("message")
    json.dumps(out)                                   # 不能抛 TypeError
    c = out["curves"]
    assert isinstance(c["f_ghz"], list) and len(c["f_ghz"]) == 121
    for key in ("ideal", "real", "tuned", "circuit"):
        assert isinstance(c[key]["s11_db"], list)
        assert isinstance(c[key]["s21_db"], list)
        assert len(c[key]["s11_db"]) == 121
    assert out["metrics"]["n_free"] == len(entries)
    assert len(out["table"]) == len(entries)
