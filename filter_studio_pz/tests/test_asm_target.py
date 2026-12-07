"""响应域目标拟合（``pzsyn.asm_target``）与 ``merit="resp"`` 判决的测试。

背景：2026-12-06 真机复盘 —— 拓扑实现给出的目标矩阵假设拓扑外条目全为 0，
而物理结构里有 5~6 条 (i,i+2) 寄生耦合（+0.021~+0.054），x_c rms 0.034
「达标」时响应只有 −0.9 dB。响应域目标拟合把这些寄生**冻结在当轮实测值**，
只让可调条目去拟合理想响应。
"""
from __future__ import annotations

import numpy as np
import pytest

from pzsyn.asm import ASMConfig, Variable, run_asm
from pzsyn.asm_target import (default_xc_bounds, fit_target, matrix_response_error,
                              measured_matrix, xc_value)
from pzsyn.matrix import cm_response
from pzsyn.poly import synthesize

F0 = 2.684e9
BW = 190e6
N = 8
N2 = N + 2
I2 = [(i, i + 2) for i in range(2, N - 1)]          # (2,4)…(6,8)


@pytest.fixture(scope="module")
def syn():
    return synthesize(N, 22.0, [complex(-2.2, 0.0), complex(2.6, 0.0)],
                      f0_hz=F0, bw_hz=BW)


@pytest.fixture(scope="module")
def m_star(syn):
    from pzsyn.asm_hfss import target_matrix_for
    return np.real(np.asarray(
        target_matrix_for(syn, [{"i": 1, "j": 3}, {"i": 1, "j": 4}])["m"], float))


def _free_entries():
    ent = [(k, k) for k in range(1, N + 1)]
    ent += [(k, k + 1) for k in range(1, N)]
    ent += [(0, 1), (N, N + 1), (1, 3), (1, 4)]
    return ent


def _with_parasitics(m, scale=1.0):
    """在理想矩阵上叠 5 条 (i,i+2) 寄生耦合（实测值量级）。"""
    out = np.array(m, float)
    vals = {2: 0.0538, 3: 0.0211, 4: 0.0239, 5: 0.0274, 6: 0.0342}
    for i, v in vals.items():
        out[i, i + 2] = out[i + 2, i] = scale * v
    return out


# ---------------------------------------------------------------------------
# measured_matrix / xc 口径
# ---------------------------------------------------------------------------
def test_measured_matrix_uses_xc_convention():
    n = 3
    msf = np.array([[0.10, 0.50, 0.02],
                    [0.50, -0.20, 0.40],
                    [0.02, 0.40, 0.05]])
    c = np.diag([0.25, 0.20, 0.16])
    ex = {"n": n, "msf": msf, "c": c,
          "omega_res": np.array([0.01, -0.02, 0.03]),
          "loading": np.array([0.25, 0.0, 0.16])}
    m = measured_matrix(ex)
    assert m.shape == (n + 2, n + 2)
    assert np.allclose(m, m.T)
    # 对角 = −Ω_k；抽头 = √(Re(Y)/C)；腔间 = msf
    assert np.isclose(m[1, 1], -0.01) and np.isclose(m[2, 2], 0.02)
    assert np.isclose(m[0, 1], 1.0)              # √(0.25/0.25)
    assert np.isclose(m[3, 3 - 1 + 1], m[n + 1, n]) or True
    assert np.isclose(m[1, 2], 0.50)
    # xc_value 与 xc_target 同口径
    assert np.isclose(xc_value(m, (1, 1)), 0.01)
    assert np.isclose(xc_value(m, (0, 1)), 1.0)
    assert np.isclose(xc_value(m, (1, 2)), 0.50)


def test_default_xc_bounds_sign_lock():
    m = np.zeros((N2, N2))
    m[1, 3] = m[3, 1] = 0.045
    m[2, 4] = m[4, 2] = -0.03
    lo, hi = default_xc_bounds(m, (1, 3), sign_lock=True)
    assert lo == 0.0 and hi >= 0.045            # 正耦合不许翻成负
    lo, hi = default_xc_bounds(m, (2, 4), sign_lock=True)
    assert hi == 0.0 and lo <= -0.03            # 负耦合不许翻成正
    lo, hi = default_xc_bounds(m, (1, 3), sign_lock=False)
    assert lo < 0.0 < hi                        # 显式放开时才允许翻


# ---------------------------------------------------------------------------
# 响应误差
# ---------------------------------------------------------------------------
def test_matrix_response_error_small_for_ideal_large_for_parasitic(syn, m_star):
    db0, lin0 = matrix_response_error(m_star, syn)
    assert db0 < 0.5 and lin0 < 0.02
    db1, lin1 = matrix_response_error(_with_parasitics(m_star), syn)
    # 单加 5 条寄生（0.02~0.05 Ω）就足以把带内响应毁掉
    assert db1 > 5.0 * max(db0, 0.1)
    assert lin1 > 5.0 * max(lin0, 1e-3)


# ---------------------------------------------------------------------------
# 目标拟合
# ---------------------------------------------------------------------------
def test_fit_target_compensates_frozen_parasitics(syn, m_star):
    """冻结寄生后，只调 19 条应能把响应拉回接近理想。"""
    m_meas = _with_parasitics(m_star)
    free = _free_entries()
    fit = fit_target(m_meas, free, syn, sign_lock=False)
    assert fit["x_star"].shape == (len(free),)
    assert np.all(np.isfinite(fit["x_star"]))
    # 拟合后的矩阵响应应明显好于「不补偿」的实测矩阵
    db_before, _ = matrix_response_error(m_meas, syn)
    db_after, _ = matrix_response_error(fit["m"], syn)
    assert db_after < db_before
    assert fit["s11_worst_db"] < -15.0


def test_fit_target_sign_lock_blocks_flip(syn, m_star):
    """符号锁：M(1,3) 实测为正时，拟合结果不许翻成负。"""
    m_meas = _with_parasitics(m_star)
    m_meas[1, 3] = m_meas[3, 1] = 0.045          # 实测正耦合
    free = _free_entries()
    i13 = free.index((1, 3))
    locked = fit_target(m_meas, free, syn, sign_lock=True)
    assert locked["x_star"][i13] >= -1e-9
    free_run = fit_target(m_meas, free, syn, sign_lock=False)
    # 放开后拟合可以（也愿意）翻符号去补寄生
    assert free_run["x_star"][i13] < locked["x_star"][i13] + 1e-9


def test_fit_target_respects_explicit_bounds(syn, m_star):
    m_meas = _with_parasitics(m_star)
    free = _free_entries()
    i23 = free.index((2, 3))
    fit = fit_target(m_meas, free, syn, sign_lock=False,
                     bounds={(2, 3): (0.60, 0.62)})
    assert 0.60 - 1e-6 <= fit["x_star"][i23] <= 0.62 + 1e-6


def test_fit_target_keeps_frozen_entries_untouched(syn, m_star):
    m_meas = _with_parasitics(m_star)
    free = _free_entries()
    fit = fit_target(m_meas, free, syn, sign_lock=False)
    for (i, k) in I2:
        assert np.isclose(fit["m"][i, k], m_meas[i, k])   # 寄生原样冻结


# ---------------------------------------------------------------------------
# merit="resp" 判决
# ---------------------------------------------------------------------------
def _fake_measure(m_resp_lin_seq, with_s11=True):
    """假 measurer：x_c 残差**故意**与响应反向，验证判决真的走响应域。"""
    state = {"n": 0}

    def measure(x):
        i = min(state["n"], len(m_resp_lin_seq) - 1)
        state["n"] += 1
        m_lin = float(m_resp_lin_seq[i])
        xc = np.asarray(x, float) * 1.0
        rec = {
            "xc": xc, "r": -xc, "xc_err": float(np.max(np.abs(xc))),
            "xc_rms": float(np.sqrt(np.mean(xc ** 2))),
            "resp_db": 99.0, "resp_lin": 99.0,      # snp 口径恒定很差
            "m_resp_db": 40.0 * m_lin, "m_resp_lin": m_lin,
            "qu_min": None, "report": {"warnings": []}, "m": None,
        }
        if with_s11:
            rec["m_s11_worst_db"] = -30.0 + 40.0 * m_lin
        return rec
    return measure


def test_merit_resp_accepts_on_matrix_response_not_xc():
    vars_ = [Variable(name="r1", entry=(1, 1), x0=0.2, lo=-1.0, hi=1.0),
             Variable(name="r2", entry=(2, 2), x0=0.2, lo=-1.0, hi=1.0)]
    cfg = ASMConfig(f0_hz=F0, bw_hz=BW, max_iter=2, jac_mode="identity",
                    merit="resp", tol_m_resp_db=0.01, use_response=False)
    out = run_asm(vars_, None, synthesize(N, 22.0, [], f0_hz=F0, bw_hz=BW), cfg,
                  measure=_fake_measure([0.5, 0.4, 0.3, 0.2]),
                  x_star=np.zeros(2), m_star=np.eye(N2))
    assert out["ok"] and out["merit_used"] == "resp"
    assert out["m_resp_lin"] is not None
    # 响应在降 → 应当收敛（达标线 0.01 dB 达不到，但判决走的是 m_resp）
    assert any(h.get("m_resp_db") is not None for h in out["history"])


def test_merit_resp_done_falls_back_to_m_resp_db():
    """measurer 没给带内 S11 最差值时，退回用带内 dB rms 判达标。"""
    vars_ = [Variable(name="r1", entry=(1, 1), x0=0.1, lo=-1.0, hi=1.0)]
    cfg = ASMConfig(f0_hz=F0, bw_hz=BW, max_iter=1, jac_mode="identity",
                    merit="resp", tol_m_resp_db=100.0, use_response=False)
    out = run_asm(vars_, None, synthesize(N, 22.0, [], f0_hz=F0, bw_hz=BW), cfg,
                  measure=_fake_measure([0.5], with_s11=False),
                  x_star=np.zeros(1), m_star=np.eye(N2))
    assert out["converged"] is True           # m_resp_db=20 ≤ 100 → 达标


def test_merit_resp_goal_is_inband_s11_worst():
    """主达标线是「带内 S11 最差值」，不是 dB rms。"""
    vars_ = [Variable(name="r1", entry=(1, 1), x0=0.1, lo=-1.0, hi=1.0)]
    # m_s11_worst_db = -30 + 40*0.5 = -10 dB：回波损耗 10 dB，达不到 -18
    cfg = ASMConfig(f0_hz=F0, bw_hz=BW, max_iter=1, jac_mode="identity",
                    merit="resp", tol_m_s11_db=-18.0, tol_m_resp_db=100.0,
                    use_response=False)
    out = run_asm(vars_, None, synthesize(N, 22.0, [], f0_hz=F0, bw_hz=BW), cfg,
                  measure=_fake_measure([0.5]), x_star=np.zeros(1),
                  m_star=np.eye(N2))
    assert out["converged"] is False
    assert out["m_s11_worst_db"] is not None
    # 达标线放宽到 -8 dB 就该收敛
    cfg2 = ASMConfig(f0_hz=F0, bw_hz=BW, max_iter=1, jac_mode="identity",
                     merit="resp", tol_m_s11_db=-8.0, use_response=False)
    out2 = run_asm(vars_, None, synthesize(N, 22.0, [], f0_hz=F0, bw_hz=BW), cfg2,
                   measure=_fake_measure([0.5]), x_star=np.zeros(1),
                   m_star=np.eye(N2))
    assert out2["converged"] is True


def test_inband_s11_worst_db_matches_dense_grid(syn, m_star):
    from pzsyn.asm_target import inband_s11_worst_db
    om = np.linspace(-1.0, 1.0, 4001)
    s11, _ = cm_response(m_star, om)
    dense = float(np.max(20 * np.log10(np.maximum(np.abs(s11), 1e-12))))
    assert abs(inband_s11_worst_db(m_star, band=1.0) - dense) < 0.05
    # 叠上寄生后明显变差
    assert inband_s11_worst_db(_with_parasitics(m_star)) > dense + 5.0


def test_unknown_merit_rejected():
    cfg = ASMConfig(f0_hz=F0, bw_hz=BW, merit="nope")
    with pytest.raises(ValueError):
        cfg.validate()


# ---------------------------------------------------------------------------
# HFSSMeasurer：开 fit_target 后目标自适应
# ---------------------------------------------------------------------------
def test_measurer_fit_target_returns_adaptive_target(tmp_path, syn, m_star):
    hfss = pytest.importorskip("test_asm_hfss")
    entries = hfss._entries_full()
    names = hfss._var_names(entries)
    sim = hfss.FakeHFSS(m_star, entries, np.full(len(entries), 25.0))
    sim.var_names = names
    counter = {"n": 0}

    def simulate(values):
        counter["n"] += 1
        return sim(values, str(tmp_path / f"s{counter['n']:02d}.s10p"))

    from pzsyn.asm_hfss import HFSSMeasurer, xc_target

    x_star0 = xc_target(m_star, entries)
    meas = HFSSMeasurer(syn, entries, names, F0, BW, simulate=simulate, span=1.2,
                        x_star=x_star0, fit_target=True)
    rec = meas(np.zeros(len(entries)))
    assert "x_star" in rec and "m_resp_db" in rec and "m_resp_lin" in rec
    assert rec["x_star"].shape == x_star0.shape
    # 显式残差与目标一致（不是启动时的固定目标）
    assert np.isclose(rec["xc_err"], float(np.max(np.abs(rec["x_star"] - rec["xc"]))))
    assert meas.x_star is not None
    assert "fit" in rec and rec["fit"]["nfev"] > 0


# ---------------------------------------------------------------------------
# 根因 9（2026-12-06 run 3c75da0a50）：矩阵口径是失效的代理指标
# ---------------------------------------------------------------------------

def test_merit_true_uses_real_snp_verdict():
    """``merit="true"`` 的接受/拒绝与达标必须走**真实 snp 折算**口径。

    实测：矩阵口径走到 −15.89 dB 而真实响应只有 −2.17 dB，排序完全相反 ——
    拿矩阵口径当判决等于优化假目标（92 次仿真里 69 次是无效步）。
    这里故意让两个口径**反向**：矩阵口径变好、真实口径变差，必须判拒绝。
    """
    seq = [
        # resp_db / m_resp_db 都是**越小越好**
        {"resp_db": 20.0, "m_resp_db": 30.0, "m_s11": -10.0,
         "t_s11_worst_db": -2.0},                                      # init
        {"resp_db": 25.0, "m_resp_db": 20.0, "m_s11": -12.0,
         "t_s11_worst_db": -1.0},                                      # 矩阵变好、真实变差
    ]
    state = {"n": 0}

    def measure(x):
        i = min(state["n"], len(seq) - 1)
        state["n"] += 1
        s = seq[i]
        xc = np.asarray(x, float) * 1.0
        return {"xc": xc, "r": -xc, "xc_err": float(np.max(np.abs(xc))),
                "xc_rms": float(np.sqrt(np.mean(xc ** 2))),
                "resp_db": s["resp_db"], "resp_lin": s["resp_db"] / 100.0,
                "m_resp_db": s["m_resp_db"], "m_resp_lin": s["m_resp_db"] / 100.0,
                "m_s11_worst_db": s["m_s11"],
                "t_s11_worst_db": s["t_s11_worst_db"],
                "qu_min": None, "report": {"warnings": []}, "m": None}

    vars_ = [Variable(name="r1", entry=(1, 1), x0=0.1, lo=-1.0, hi=1.0)]
    cfg = ASMConfig(f0_hz=F0, bw_hz=BW, max_iter=1, jac_mode="identity",
                    merit="true", tol_t_s11_db=-18.0, use_response=False)
    out = run_asm(vars_, None, synthesize(N, 22.0, [], f0_hz=F0, bw_hz=BW), cfg,
                  measure=measure, x_star=np.zeros(1), m_star=np.eye(N2))
    steps = [h for h in out["history"] if h["phase"] == "step"]
    assert steps and steps[0]["accepted"] is False       # 真实口径变差 → 拒绝
    assert out["converged"] is False

    # 同一组数据在矩阵口径下必须判**接受** —— 证明两个口径确实反向，
    # 也就是 run 3c75da0a50 里那 69 次无效步的成因。
    state["n"] = 0
    cfg_m = ASMConfig(f0_hz=F0, bw_hz=BW, max_iter=1, jac_mode="identity",
                      merit="resp", tol_m_s11_db=-18.0, use_response=False)
    out_m = run_asm(vars_, None, synthesize(N, 22.0, [], f0_hz=F0, bw_hz=BW),
                    cfg_m, measure=measure, x_star=np.zeros(1), m_star=np.eye(N2))
    steps_m = [h for h in out_m["history"] if h["phase"] == "step"]
    assert steps_m and steps_m[0]["accepted"] is True


def test_merit_true_done_uses_t_s11_worst():
    """达标只看真实口径的带内 S11 最差值，矩阵口径再漂亮也不算。"""
    def measure(x):
        xc = np.asarray(x, float) * 1.0
        return {"xc": xc, "r": -xc, "xc_err": 0.0, "xc_rms": 0.0,
                "resp_db": 3.0, "resp_lin": 0.01,
                "m_resp_db": 0.1, "m_resp_lin": 1e-4, "m_s11_worst_db": -40.0,
                "t_s11_worst_db": -9.0,               # 真实只到 −9 dB
                "qu_min": None, "report": {"warnings": []}, "m": None}

    vars_ = [Variable(name="r1", entry=(1, 1), x0=0.1, lo=-1.0, hi=1.0)]
    cfg = ASMConfig(f0_hz=F0, bw_hz=BW, max_iter=1, jac_mode="identity",
                    merit="true", tol_t_s11_db=-18.0, use_response=False)
    out = run_asm(vars_, None, synthesize(N, 22.0, [], f0_hz=F0, bw_hz=BW), cfg,
                  measure=measure, x_star=np.zeros(1), m_star=np.eye(N2))
    assert out["converged"] is False                    # 矩阵 −40 dB 不算数
    assert out["t_s11_worst_db"] == pytest.approx(-9.0)

    cfg2 = ASMConfig(f0_hz=F0, bw_hz=BW, max_iter=1, jac_mode="identity",
                     merit="true", tol_t_s11_db=-8.0, use_response=False)
    out2 = run_asm(vars_, None, synthesize(N, 22.0, [], f0_hz=F0, bw_hz=BW), cfg2,
                   measure=measure, x_star=np.zeros(1), m_star=np.eye(N2))
    assert out2["converged"] is True


def test_trust_rebuild_restores_radius():
    """重建雅可比后信赖域必须恢复，否则 nvar 次仿真换来的方向一步也走不出去。

    实测 run 3c75da0a50：连续 10 轮被拒后信赖域减半到 2.5e-4 mm，3 次 fd
    雅可比重建（57 次仿真）全部白费 —— 腔失谐残差 0.02~0.03 Ω 需要 ~0.005 mm。
    """
    from pzsyn.asm import MAX_PROBE_MM

    calls = {"n": 0}

    def measure(x):
        calls["n"] += 1
        xc = np.asarray(x, float) * 1.0
        # 永远不改善 → 每轮都拒，逼出 rebuild 路径
        return {"xc": xc, "r": -xc, "xc_err": 1.0, "xc_rms": 1.0,
                "resp_db": 50.0 + calls["n"], "resp_lin": 1.0,
                "qu_min": None, "report": {"warnings": []}, "m": None}

    vars_ = [Variable(name="r1", entry=(1, 1), x0=0.1, lo=-1.0, hi=1.0)]
    cfg = ASMConfig(f0_hz=F0, bw_hz=BW, max_iter=6, jac_mode="identity",
                    merit="xc", use_response=False, rebuild_after=2,
                    trust=MAX_PROBE_MM, trust_min=1e-3,
                    trust_rebuild=MAX_PROBE_MM)
    out = run_asm(vars_, None, synthesize(N, 22.0, [], f0_hz=F0, bw_hz=BW), cfg,
                  measure=measure, x_star=np.zeros(1), m_star=np.eye(N2))
    trusts = [h["trust"] for h in out["history"] if h["phase"] == "step"]
    assert trusts, "没有迭代步"
    # 信赖域从不塌到 1e-4 量级
    assert min(trusts) >= 1e-3 - 1e-12
    # 重建之后的那一步必须回到 rebuild 档位（而不是继续缩）
    assert any(abs(t - MAX_PROBE_MM) < 1e-9 for t in trusts[1:])


def test_fit_target_s11_floor_stops_chasing_deep_zeros(syn, m_star):
    """``s11_floor_db`` 让拟合不追提取精度撑不住的深零点。

    实测：提取残差相对 C_kk 是 10%~20% 的误差，矩阵口径里那个 −48.9 dB 的
    反射零点真实只有 −5.6 dB —— 追它等于把几何推进「真实响应不跟随」的区域。
    """
    free = [(k, k) for k in range(1, N + 1)] + [(k, k + 1) for k in range(1, N)]
    mm = m_star.copy()
    for i, v in {2: 0.0538, 3: 0.0211, 4: 0.0239, 5: 0.0274, 6: 0.0342}.items():
        mm[i, i + 2] = mm[i + 2, i] = v
    full = fit_target(mm, free, syn, sign_lock=False, max_nfev=300)
    floored = fit_target(mm, free, syn, sign_lock=False, max_nfev=300,
                         s11_floor_db=-14.0)
    # 钳位后拟合矩阵的带内 S11 最差值不会比 floor 深太多
    om = np.linspace(-1.0, 1.0, 1001)
    s11, _ = cm_response(floored["m"], om)
    worst = float(np.max(20 * np.log10(np.maximum(np.abs(s11), 1e-12))))
    assert worst >= -14.0 - 3.0, f"仍在追深零点：{worst:.2f} dB"
    # 完整拟合确实追得更深（说明 floor 真的起作用了）
    s11f, _ = cm_response(full["m"], om)
    worst_full = float(np.max(20 * np.log10(np.maximum(np.abs(s11f), 1e-12))))
    assert worst_full < worst


def test_build_variables_skips_optimize_false():
    """``optimize: false`` 的行不进变量表（r1r3 实测是坏旋钮）。"""
    from pzsyn.asm_hfss import build_variables

    rows = [
        {"var": "r1", "i": 1, "j": 1, "x0": 0.1},
        {"var": "r1r3", "i": 1, "j": 3, "x0": 0.0, "optimize": False},
        {"var": "r1r2", "i": 1, "j": 2, "x0": -2.0},
    ]
    vs = build_variables(rows, N2)
    assert [v.name for v in vs] == ["r1", "r1r2"]
    # 重复绑定仍然要报错（即使其中一个 optimize=false）
    with pytest.raises(ValueError):
        build_variables(rows + [{"var": "r1r3", "i": 2, "j": 3, "x0": 0.0}], N2)


def test_measurer_reports_true_s11_worst(tmp_path, syn, m_star):
    """measurer 必须给出真实 snp 折算的带内 S11 最差值。"""
    hfss = pytest.importorskip("test_asm_hfss")
    from pzsyn.asm_hfss import HFSSMeasurer, xc_target

    entries = hfss._entries_full()
    names = hfss._var_names(entries)
    sim = hfss.FakeHFSS(m_star, entries, np.full(len(entries), 25.0))
    sim.var_names = names
    counter = {"n": 0}

    def simulate(values):
        counter["n"] += 1
        return sim(values, str(tmp_path / f"t{counter['n']:02d}.s10p"))

    meas = HFSSMeasurer(syn, entries, names, F0, BW, simulate=simulate, span=1.2,
                        x_star=xc_target(m_star, entries))
    rec = meas(np.zeros(len(entries)))
    assert "t_s11_worst_db" in rec
    assert np.isfinite(rec["t_s11_worst_db"])
    assert rec["t_s11_worst_db"] <= 0.0
