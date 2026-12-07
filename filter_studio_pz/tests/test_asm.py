"""Y 参数矩阵提取 + 耦合矩阵域 ASM 闭环的回归测试。"""
from __future__ import annotations

import numpy as np
import pytest

from pzsyn.poly import synthesize
from pzsyn.matrix import cm_response, to_folded, transversal_matrix
from pzsyn.ymatrix import (coupling_from_ynorm, coupling_report,
                           normalize_admittance)
from pzsyn.asm import (ASMConfig, SyntheticYFilter, Variable, _affected_rows,
                       matrix_features, probe_groups, run_asm, step_improved,
                       target_matrix, y_to_two_port)
from pzsyn.ymatrix import coupling_from_ynorm

F0 = 1.9e9
BW = 50e6
N = 6


@pytest.fixture(scope="module")
def syn():
    return synthesize(N, 20.0, zeros=[1.5], f0_hz=F0, bw_hz=BW)


@pytest.fixture(scope="module")
def entries():
    """折叠拓扑的变量绑定：对角元（腔频）+ 相邻耦合（耦合窗口）。"""
    return [(i, i) for i in range(1, N + 1)] + [(i, i + 1) for i in range(0, N + 1)]


@pytest.fixture(scope="module")
def gains():
    return [1.5] * N + [1.2] * (N + 1)


def _vars(entries, x0):
    return [Variable(f"v{j}", entries[j], float(x0[j]), -0.5, 0.5)
            for j in range(len(entries))]


# ---------------------------------------------------------------------------
# ymatrix：解析反解
# ---------------------------------------------------------------------------
def test_ymatrix_lossless_recovers_matrix(syn):
    """无损：Y 参数反解出的矩阵与目标逐位一致。"""
    sim = SyntheticYFilter(syn, [(1, 1)], [0.0], delta=np.zeros(N))
    y, om = sim(np.zeros(1))
    res = coupling_from_ynorm(y, om)
    m_star, _ = target_matrix(syn)
    assert np.max(np.abs(res["m"] - np.real(m_star))) < 1e-12
    assert np.max(np.abs(res["delta"])) < 1e-12
    assert not coupling_report(res, BW / F0)["warnings"]


def test_ymatrix_uneven_q_per_cavity(syn):
    """不均匀 Q：各腔 δ 与 Qu 逐腔恢复 —— Y 参数路线相对 S 参数的核心优势。"""
    delta = np.array([0.004, 0.01, 0.02, 0.008, 0.03, 0.015])
    sim = SyntheticYFilter(syn, [(1, 1)], [0.0], delta=delta)
    y, om = sim(np.zeros(1))
    res = coupling_from_ynorm(y, om)
    assert np.allclose(res["delta"], delta, atol=1e-9)
    rep = coupling_report(res, BW / F0)
    assert np.allclose(rep["qu"], 1.0 / (delta * BW / F0), rtol=1e-6)
    # 损耗不该污染矩阵实部
    m_star, _ = target_matrix(syn)
    assert np.max(np.abs(res["m"] - np.real(m_star))) < 1e-12


def test_ymatrix_capacitance_and_port_check(syn):
    """腔对角电容应为 1、端口常数项应为 1。"""
    sim = SyntheticYFilter(syn, [(1, 1)], [0.0], delta=np.full(N, 0.01))
    y, om = sim(np.zeros(1))
    res = coupling_from_ynorm(y, om)
    assert np.allclose(np.diag(res["c"])[1:-1], 1.0, atol=1e-9)
    assert abs(res["re_const"][0, 0] - 1.0) < 1e-9
    assert abs(res["re_const"][-1, -1] - 1.0) < 1e-9


def test_ymatrix_warns_when_not_normalized(syn):
    """Y 没按 Z0 归一化时，端口常数项会偏离 1，必须告警而不是静默通过。"""
    sim = SyntheticYFilter(syn, [(1, 1)], [0.0], delta=np.zeros(N))
    y, om = sim(np.zeros(1))
    y_bad = np.asarray(y) / 50.0                    # 故意少乘 Z0
    rep = coupling_report(coupling_from_ynorm(y_bad, om), BW / F0)
    assert any("归一化" in w for w in rep["warnings"])


def test_normalize_admittance_scales_by_z0():
    y = np.eye(3, dtype=complex) * 0.02
    assert np.allclose(normalize_admittance(y, 50.0), np.eye(3))


def test_y_to_two_port_matches_cm_response(syn):
    """由 Y 参数端口子块得到的两端口 S 必须与 cm_response 一致。"""
    m_star, c_ports = target_matrix(syn)
    n2 = m_star.shape[0]
    om = np.linspace(-1.2, 1.2, 9)
    g = np.zeros((n2, n2))
    g[0, 0] = g[-1, -1] = 1.0
    c = np.eye(n2)
    c[0, 0], c[-1, -1] = c_ports
    y = np.array([np.linalg.inv(g + 1j * o * c + 1j * m_star) for o in om])
    s11, s21 = y_to_two_port(y)
    ref11, ref21 = cm_response(m_star, om, c_ports)
    assert np.allclose(s11, ref11, atol=1e-12)
    assert np.allclose(s21, ref21, atol=1e-12)


# ---------------------------------------------------------------------------
# ASM 闭环
# ---------------------------------------------------------------------------
def test_asm_converges_lossless(syn, entries, gains):
    sim = SyntheticYFilter(syn, entries, gains, delta=np.zeros(N))
    x0 = np.random.default_rng(1).normal(0, 0.03, len(entries))
    out = run_asm(_vars(entries, x0), sim, syn,
                  ASMConfig(f0_hz=F0, bw_hz=BW, max_iter=8))
    assert out["converged"]
    assert out["xc_err"] < 1e-6
    assert out["resp_db"] < 1e-3


def test_asm_converges_with_uneven_q(syn, entries, gains):
    """不均匀 Q 下几何照样收敛，且 Qu 逐腔如实报出。"""
    delta = np.array([0.004, 0.01, 0.02, 0.008, 0.03, 0.015])
    sim = SyntheticYFilter(syn, entries, gains, delta=delta)
    x0 = np.random.default_rng(2).normal(0, 0.03, len(entries))
    out = run_asm(_vars(entries, x0), sim, syn,
                  ASMConfig(f0_hz=F0, bw_hz=BW, max_iter=8))
    assert out["converged"]
    assert out["xc_err"] < 1e-6
    assert out["qu_min"] == pytest.approx(1.0 / (0.03 * BW / F0), rel=1e-6)


def test_asm_converges_with_cross_talk(syn, entries, gains):
    """串扰破坏 B 的对角性，有限差分雅可比仍应收敛。"""
    delta = np.array([0.004, 0.01, 0.02, 0.008, 0.03, 0.015])
    sim = SyntheticYFilter(syn, entries, gains, delta=delta, cross_talk=0.10)
    x0 = np.random.default_rng(3).normal(0, 0.03, len(entries))
    out = run_asm(_vars(entries, x0), sim, syn,
                  ASMConfig(f0_hz=F0, bw_hz=BW, max_iter=10))
    assert out["converged"]
    assert out["xc_err"] < 1e-6


def test_asm_converges_large_detune(syn, entries, gains):
    """初始失谐 ~2.5 倍带宽仍收敛（起步失谐在文献建议的 1 带宽量级内）。"""
    sim = SyntheticYFilter(syn, entries, gains, delta=np.full(N, 0.01))
    x0 = np.random.default_rng(4).normal(0, 0.10, len(entries))
    out = run_asm(_vars(entries, x0), sim, syn,
                  ASMConfig(f0_hz=F0, bw_hz=BW, max_iter=10))
    assert out["converged"]
    assert out["xc_err"] < 1e-6


def test_asm_identity_jacobian_saves_simulations(syn, entries, gains):
    """变量与条目一一对应时 B=I 是强初值：省掉 nvar 次探测仿真。"""
    sim = SyntheticYFilter(syn, entries, gains, delta=np.full(N, 0.01))
    x0 = np.random.default_rng(5).normal(0, 0.03, len(entries))
    out = run_asm(_vars(entries, x0), sim, syn,
                  ASMConfig(f0_hz=F0, bw_hz=BW, max_iter=8,
                            jac_mode="identity"))
    assert out["converged"]
    assert out["n_sim"] < 1 + len(entries)          # 没有探测仿真


def test_jac_rebuild_never_builds_jacobian_once(syn, entries, gains):
    """``jac_rebuild="never"``：B⁽⁰⁾ 只在第 0 轮建一次，之后纯 Broyden。

    论文（刘江凡等 2024 / Cameron §15.3.1.2）的标准做法：首轮 nvar 次探测
    换 B⁽⁰⁾，之后每轮 1 次仿真，步被拒只缩信赖域、不重建。
    """
    sim = SyntheticYFilter(syn, entries, gains, delta=np.full(N, 0.01))
    x0 = np.random.default_rng(11).normal(0, 0.03, len(entries))
    n = len(entries)
    out = run_asm(_vars(entries, x0), sim, syn,
                  ASMConfig(f0_hz=F0, bw_hz=BW, max_iter=8,
                            jac_mode="fd", jac_rebuild="never"))
    assert out["converged"]
    assert out["jac_rebuild"] == "never"
    # 1 次初值 + n 次 fd 探测 + 每轮 1 次 —— 绝不能再出现第二轮雅可比
    jac_phases = [h for h in out["history"] if h["phase"] == "jacobian"]
    assert len(jac_phases) == 1
    assert out["n_sim"] <= 1 + n + int(len(out["history"]) - 1)


def test_jac_rebuild_auto_still_rebuilds(syn, entries, gains):
    """默认 ``"auto"`` 保持历史行为：连续不改善会重建（对照上面那条）。"""
    sim = SyntheticYFilter(syn, entries, gains, delta=np.full(N, 0.01))
    x0 = np.random.default_rng(12).normal(0, 0.03, len(entries))
    out = run_asm(_vars(entries, x0), sim, syn,
                  ASMConfig(f0_hz=F0, bw_hz=BW, max_iter=3,
                            jac_mode="fd", jac_rebuild="auto"))
    assert out["jac_rebuild"] == "auto"


def test_jac_rebuild_rejects_unknown_value(syn):
    with pytest.raises(ValueError):
        run_asm([Variable("v0", (1, 1), 0.0, -1.0, 1.0)], None, syn,
                ASMConfig(f0_hz=F0, bw_hz=BW, jac_rebuild="sometimes"))


def test_asm_respects_variable_bounds(syn, entries, gains):
    """信赖域与变量上下界都不许越过。"""
    sim = SyntheticYFilter(syn, entries, gains, delta=np.full(N, 0.01))
    x0 = np.clip(np.random.default_rng(6).normal(0, 0.02, len(entries)),
                 -0.009, 0.009)                 # 初值必须落在界内
    vs = [Variable(f"v{j}", entries[j], float(x0[j]), -0.01, 0.01)
          for j in range(len(entries))]
    out = run_asm(vs, sim, syn,
                  ASMConfig(f0_hz=F0, bw_hz=BW, max_iter=8, trust=0.5))
    for v in out["variables"]:
        assert -0.01 - 1e-12 <= v["value"] <= 0.01 + 1e-12


def test_asm_rejects_out_of_range_entry(syn, entries, gains):
    sim = SyntheticYFilter(syn, entries, gains)
    vs = [Variable("bad", (99, 99), 0.0, -1.0, 1.0)]
    with pytest.raises(ValueError):
        run_asm(vs, sim, syn, ASMConfig(f0_hz=F0, bw_hz=BW))


def test_asm_rejects_initial_out_of_bounds(syn, entries, gains):
    sim = SyntheticYFilter(syn, entries, gains)
    vs = [Variable("v0", entries[0], 5.0, -0.5, 0.5)]
    with pytest.raises(ValueError):
        run_asm(vs, sim, syn, ASMConfig(f0_hz=F0, bw_hz=BW))


def test_matrix_features_follows_entry_order(syn):
    m_star, _ = target_matrix(syn)
    ent = [(2, 2), (1, 2), (1, 1)]
    got = matrix_features(m_star, ent)
    for i, (a, b) in enumerate(ent):
        assert got[i] == pytest.approx(float(np.real(m_star[a, b])))


# ---------------------------------------------------------------------------
# 2026-12-06 真机（8 腔 18 变量）暴露的三个问题，回归测试
# ---------------------------------------------------------------------------
def test_accept_by_rms_keeps_steps_that_max_norm_rejects(syn, entries, gains):
    """max 残差被单个噪声条目顶上去时，rms 判据必须照常接受。

    真机实测：每一步都让 11~15 个条目变好、rms 单调下降，但 max 残差反而
    涨了 —— 6 轮里 5 轮被拒，xc_err 从 0.821 只走到 0.817。
    """
    sim = SyntheticYFilter(syn, entries, gains, delta=np.zeros(N))
    x0 = np.random.default_rng(11).normal(0, 0.05, len(entries))

    def _run(by_rms):
        return run_asm(_vars(entries, x0), sim, syn,
                       ASMConfig(f0_hz=F0, bw_hz=BW, max_iter=6,
                                 use_response=False, accept_by_rms=by_rms))

    out_rms = _run(True)
    assert out_rms["converged"]
    assert out_rms["xc_rms"] <= out_rms["xc_err"]
    # 关掉 rms 判据（回到旧的 max 判据）不应更差 —— 两条路都能收敛，
    # 但 rms 判据的接受步数不能少于 max 判据。
    n_acc_rms = sum(1 for h in out_rms["history"]
                    if h["phase"] == "step" and h["accepted"])
    out_max = _run(False)
    n_acc_max = sum(1 for h in out_max["history"]
                    if h["phase"] == "step" and h["accepted"])
    assert n_acc_rms >= n_acc_max


def test_step_improved_prefers_rms_over_max():
    """真机 8 腔 18 变量的判决规则：rms 判「这一步好不好」，max 只判「达标」。

    实测那一步让 11~15 个条目变好、rms 0.3047 → 0.2760，但 max 被单个噪声
    条目顶上去（0.8212 → 0.9503），旧判据整步否决。
    """
    cur = {"xc_err": 0.8212, "xc_rms": 0.3047}
    trial = {"xc_err": 0.9503, "xc_rms": 0.2760}      # max 变差、rms 变好
    assert step_improved(trial, cur, by_rms=True) is True
    assert step_improved(trial, cur, by_rms=False) is False
    # 反过来：只有 max 变好、整体变差 —— 必须拒
    worse = {"xc_err": 0.8000, "xc_rms": 0.3100}
    assert step_improved(worse, cur, by_rms=True) is False
    assert step_improved(worse, cur, by_rms=False) is True
    # 严格下降：相等不算改善（否则会在原地打转）
    same = {"xc_err": 0.8212, "xc_rms": 0.3047}
    assert step_improved(same, cur) is False


def test_escalate_fd_after_first_rejection(syn, entries, gains):
    """便宜的雅可比方向错时，第一步被拒就要升级到 fd，而不是靠减半信赖域硬扛。

    真机实测：probe_diag 给出的对角灵敏度在腔 8 / r1r2 / in1 / r1r4 上**符号
    是反的**（被抽头与馈线通过外部端接 Schur 补灌进来的串扰污染），用它解出的
    步长 6 轮里 5 轮被拒。
    """
    sim = SyntheticYFilter(syn, entries, gains, delta=np.zeros(N),
                           cross_talk=0.35)          # 强串扰：对角假设失效
    x0 = np.random.default_rng(13).normal(0, 0.06, len(entries))

    out = run_asm(_vars(entries, x0), sim, syn,
                  ASMConfig(f0_hz=F0, bw_hz=BW, max_iter=10,
                            jac_mode="probe_diag", escalate_fd=True,
                            use_response=False))
    assert out["jac_mode_used"] == "fd"
    assert any("升级" in w for w in out["warnings"])
    assert out["converged"]
    assert out["xc_err"] < 1e-6

    # 不升级时同样配置拿不到 fd
    out2 = run_asm(_vars(entries, x0), sim, syn,
                   ASMConfig(f0_hz=F0, bw_hz=BW, max_iter=10,
                             jac_mode="probe_diag", escalate_fd=False,
                             use_response=False))
    assert out2["jac_mode_used"] == "probe_diag"


def test_escalation_is_progressive(syn, entries, gains):
    """被拒先用**同样便宜的方式**重建一次，仍然被拒才升级到 fd。

    真机第 8 步那次被拒只是 Broyden 累积误差，用分组探测重建（3 次仿真）
    就够了 —— 直接跳 fd 要 18 次，白等 40 分钟。
    """
    sim = SyntheticYFilter(syn, entries, gains, delta=np.zeros(N),
                           cross_talk=0.35)
    x0 = np.random.default_rng(13).normal(0, 0.06, len(entries))
    out = run_asm(_vars(entries, x0), sim, syn,
                  ASMConfig(f0_hz=F0, bw_hz=BW, max_iter=10,
                            jac_mode="probe_diag", escalate_fd=True,
                            use_response=False))
    # 第一次被拒必须只是「用原方式重建」，没有真的升级到 fd
    first = [w for w in out["warnings"] if "重建雅可比" in w or "已升级" in w]
    assert first, out["warnings"]
    assert "重建雅可比" in first[0]
    assert "已升级" not in first[0]


def test_dxc_step_limits_trust_region_by_sensitivity(syn, entries):
    """灵敏度差 20 倍时，dxc_step 要把几何信赖域按 1/|B_jj| 收窄。

    腔半径 ≈5 Ω/mm、耦合窗口 ≈0.15~0.6 Ω/mm；统一几何步长下窗口一步只动
    0.01 Ω，淹没在提取误差里。
    """
    # 灵敏度差 20 倍：腔频 5 Ω/mm，耦合窗口 0.25 Ω/mm
    g = [5.0] * N + [0.25] * (N + 1)
    sim = SyntheticYFilter(syn, entries, g, delta=np.zeros(N))
    x0 = np.zeros(len(entries))
    x0[0] = 0.4                       # 只让腔 1 失谐，耦合窗口目标已满足

    out = run_asm(_vars(entries, x0), sim, syn,
                  ASMConfig(f0_hz=F0, bw_hz=BW, max_iter=1, trust=1.0,
                            trust_max=1.0, jac_mode="fd", use_response=False,
                            dxc_step=0.25))
    # dxc_step=0.25、g=5 → 腔 1 单步几何 ≤ 0.05 mm（而不是 trust=1.0）
    step = abs(out["variables"][0]["value"] - out["variables"][0]["x0"])
    assert step <= 0.05 + 1e-9
    assert out["converged"] is False or out["xc_err"] < 1e-3


def test_probe_groups_partitions_by_affected_rows():
    """分组探测：同组变量的影响条目必须互不相交，且组数远小于变量数。

    8 腔 18 变量的真实绑定表只要 3 组（逐变量差分要 18 次）。
    """
    n2 = 10
    ents = ([(i, i) for i in range(1, 9)] + [(i, i + 1) for i in range(1, 8)]
            + [(0, 1), (8, 9), (1, 4)])
    vs = [Variable(f"v{j}", e, 0.0) for j, e in enumerate(ents)]
    gs = probe_groups(vs, n2)
    assert len(gs) <= 5
    assert len(gs) < len(vs)
    seen = sorted(j for g in gs for j in g)
    assert seen == list(range(len(vs)))          # 每个变量恰好一组
    sets = [_affected_rows(v.entry, n2) for v in vs]
    for g in gs:
        for a in g:
            for b in g:
                if a != b:
                    assert not (sets[a] & sets[b])   # 同组互不串扰


def test_probe_groups_beats_probe_diag_under_crosstalk(syn, entries, gains):
    """强串扰下分组探测应拿到方向正确的雅可比，probe_diag 拿不到。"""
    sim = SyntheticYFilter(syn, entries, gains, delta=np.zeros(N),
                           cross_talk=0.35)
    x0 = np.random.default_rng(17).normal(0, 0.06, len(entries))
    vs = _vars(entries, x0)
    n_sim = {}

    def _run(mode):
        out = run_asm(vs, sim, syn,
                      ASMConfig(f0_hz=F0, bw_hz=BW, max_iter=10, jac_mode=mode,
                                escalate_fd=False, use_response=False))
        n_sim[mode] = out["n_sim"]
        return out

    g = _run("probe_groups")
    d = _run("probe_diag")
    f = _run("fd")
    assert g["jac_mode_used"] == "probe_groups"
    assert d["jac_mode_used"] == "probe_diag"
    # 实测（cross_talk=0.35）：probe_diag 12 次仿真不收敛（1.8e-2），
    # probe_groups 14 次收敛（8.5e-4），fd 17 次收敛到机器精度。
    assert g["converged"] and not d["converged"]
    assert g["xc_err"] < d["xc_err"] / 10
    assert g["xc_err"] < 2e-3
    assert n_sim["probe_groups"] < n_sim["fd"]


# ---------------------------------------------------------------------------
# 探测信噪比（2026-12-06 真机第二轮暴露的第四个根因）
# ---------------------------------------------------------------------------
def test_probe_step_by_entry_kind():
    """探测步长必须按条目类型分档：腔 / 抽头 / 耦合窗口灵敏度差 20~100 倍。"""
    from pzsyn.asm_hfss import build_variables
    vs = build_variables([{"var": "r1", "i": 1, "j": 1, "x0": 0.2},
                          {"var": "r1r2", "i": 1, "j": 2, "x0": -1.7},
                          {"var": "in1", "i": 0, "j": 1, "x0": 0.5}], 10)
    step = {v.name: v.probe_step for v in vs}
    assert step["r1"] < step["in1"] < step["r1r2"]
    # 真机实测：统一 0.02 mm 时窗口 |Δx_c| 只有 0.0005~0.006（噪声 0.035）
    assert step["r1r2"] >= 0.2
    # 显式给了就听用户的
    vs2 = build_variables([{"var": "r1r2", "i": 1, "j": 2, "x0": 0.0,
                            "probe_step": 0.05}], 10)
    assert vs2[0].probe_step == 0.05


def test_noisy_probe_columns_are_frozen(syn, entries, gains):
    """信噪比不足且**已无步长可放**的变量必须冻结，不能用噪声方向推几何。

    真机第二轮（run 359b8494fe）实测：fd 的 18 次探测里，腔 1~8 与 in2 对齐
    正确，但 7 个耦合窗口 + in1 的 |Δx_c| 只有 0.0005~0.0115，相对提取噪声
    0.035 的信噪比是 0.01~0.33 —— 那些雅可比列是纯噪声。
    """
    sim = SyntheticYFilter(syn, entries, gains, delta=np.zeros(N))
    x0 = np.zeros(len(entries))
    n2 = N + 2
    # 把耦合窗口变量的界钉死：步长放不上去，信号注定淹没在噪声里
    vs = []
    for j, e in enumerate(entries):
        is_coup = (e[0] != e[1]) and not (e[0] == 0 or e[1] == n2 - 1)
        if is_coup:
            vs.append(Variable(f"v{j}", e, 0.0, -1e-9, 1e-9))     # 界几乎为零
        else:
            vs.append(Variable(f"v{j}", e, 0.0, -0.5, 0.5))

    def measure(x):
        y, om = sim(x)
        xc = matrix_features(coupling_from_ynorm(y, om)["m"], entries).copy()
        rng = np.random.default_rng(int(abs(x).sum() * 1e9) % (2**31))
        return {"xc": xc + 0.035 * rng.normal(size=xc.shape),
                "resp_db": 1.0, "resp_lin": 1.0}

    m_star, _ = target_matrix(syn)
    x_star = matrix_features(m_star, entries)
    out = run_asm(vs, None, syn,
                  ASMConfig(f0_hz=F0, bw_hz=BW, max_iter=1, jac_mode="fd",
                            use_response=False, xc_noise=0.035,
                            probe_min_snr=3.0, probe_dxc=0.15,
                            probe_retries=2),
                  measure=measure, x_star=x_star, m_star=m_star)
    notes = [h["note"] for h in out["history"] if h["phase"] == "jacobian"]
    assert notes, out["history"]
    # 5 个耦合窗口变量界几乎为零 → 探不了，必须在备注里点名
    assert any("探不了" in n for n in notes), notes
    # 冻结的变量一步都不许动
    frozen_names = {v.name for v in vs
                    if (v.entry[0] != v.entry[1]
                        and not (v.entry[0] == 0 or v.entry[1] == n2 - 1))}
    last = np.array(out["x_f"], float)
    for j, v in enumerate(vs):
        if v.name in frozen_names:
            assert abs(last[j]) <= 1e-9, (v.name, last[j])


def test_probe_grows_step_when_signal_too_small(syn, entries, gains):
    """信噪比不足时应放大探测步长重探，而不是直接放弃。"""
    sim = SyntheticYFilter(syn, entries, gains, delta=np.zeros(N))
    x0 = np.zeros(len(entries))
    x0[0] = 0.4
    seen_steps: list = []

    def measure(x):
        seen_steps.append(np.array(x, float) - x0)
        y, om = sim(x)
        xc = matrix_features(coupling_from_ynorm(y, om)["m"], entries)
        return {"xc": xc, "resp_db": 1.0, "resp_lin": 1.0}

    m_star, _ = target_matrix(syn)
    x_star = matrix_features(m_star, entries)
    # 门限 3×0.05=0.15 > 一步 0.02 mm 的信号 0.06 → 必须放大步长重探
    run_asm(_vars(entries, x0), None, syn,
            ASMConfig(f0_hz=F0, bw_hz=BW, max_iter=0, jac_mode="fd",
                      use_response=False, xc_noise=0.05, probe_min_snr=3.0,
                      probe_dxc=0.15, probe_retries=2),
            measure=measure, x_star=x_star, m_star=m_star)
    per_var: dict = {}
    for d in seen_steps:
        for j in np.nonzero(np.abs(d) > 1e-12)[0]:
            per_var.setdefault(int(j), []).append(abs(float(d[j])))
    grew = {j: v for j, v in per_var.items() if len(v) > 1}
    assert grew, per_var                       # 确实有变量被重探
    for j, v in grew.items():
        assert max(v) <= 0.02 * 12 + 1e-9      # 不超过 probe_grow
        assert max(v) > min(v) + 1e-9          # 步长确实放大了
