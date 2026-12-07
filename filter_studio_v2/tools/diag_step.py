"""Diagnostic: why the step from round 1 to round 2 overshoots.

Models TWO things the idealised test stand leaves out:

  1. the fine model is nonlinear (it already is, in tests/test_spacemap.py), and
  2. the parameter extraction degrades once the design sits far from the ideal
     response - documented behaviour: within ~1 bandwidth MVF is exact to 1e-3,
     beyond ~1 bandwidth (+-200 MHz here) it returns a matrix that is simply
     wrong (seen: rms still looks like 1e-2 while the matrix is off by 5.8),
     and that matrix is then what the Jacobian update learns from.

Run: python -X frozen_modules=off tools/diag_step.py
"""
import importlib.util
import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

spec = importlib.util.spec_from_file_location(
    "tsm", os.path.join(_ROOT, "tests", "test_spacemap.py"))
tsm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tsm)

from filtersyn.hfss.spacemap import SpaceMapping       # noqa: E402

BW_MHZ = tsm.BW / 1e6
F_SENS, R_STAR, N = tsm.F_SENS, tsm.R_STAR, tsm.N
MAX_LIM_MHZ = 3.0 * BW_MHZ      # the guard the server now applies


def peak_detune_mhz(x):
    return max(abs(F_SENS * (x[f"r{i}"] - R_STAR)) for i in range(1, N + 1))


def pe_extract(stand, x, rng):
    """Fine model + the way PE really fails when you move too far."""
    M = stand.sim(x)
    det = peak_detune_mhz(x)
    # inside ~1 bandwidth the extraction is essentially exact; past it the
    # rational fit starts trading numbers and the matrix goes wrong
    over = max(0.0, det / BW_MHZ - 1.0)
    if over > 0:
        err = min(8.0, 5.8 * over)          # documented: 5.8 units at +-200 MHz
        nz = rng.standard_normal(M.shape) * err
        M = M + np.triu(nz) + np.triu(nz, 1).T
    return M


def run(seed=3, spread=0.33, rounds=14, max_step_mhz=None, cross=0.0):
    """One closed-loop run.  max_step_mhz=None reproduces the old behaviour."""
    rng = np.random.default_rng(seed)
    t = tsm._target_matrix()
    stand = tsm.Stand(t, cross=cross)
    space = tsm._space()
    sm = SpaceMapping(space)
    sm.set_target(t)
    x = stand.mistuned(seed=seed, spread=spread)
    solves, worst, jumped, halted = 0, 0.0, False, False
    for _ in range(rounds):
        M = pe_extract(stand, x, rng)
        solves += 1
        x_c = sm.extract_xc(M, t)
        # how far the extraction itself was off the truth
        err = float(np.max(np.abs(space.vector(M)
                                  - space.vector(stand.sim(x)))))
        worst = max(worst, err)
        if err > 1.0:
            jumped = True
        # is the extraction still worth anything?
        if float(np.max(np.abs(sm.x_c_star - x_c))) > MAX_LIM_MHZ:
            halted = True
            return dict(solves=solves, converged=False, rms=float("nan"),
                        worst=worst, jumped=jumped, halted=True)
        sm.commit(x, x_c)
        rms = sm.rms_mhz()
        if not sm.has_jacobian():
            sm.seed_from_prior()
            xp = {v: x[v] + 0.05 for v in space.vars}
            xc_p = sm.extract_xc(pe_extract(stand, xp, rng), t)
            solves += 1
            for v in space.vars:
                sm.add_probe(space.index(v), 0.05, xc_p,
                             whole_column=(len(space.vars) == 1))
        if rms < 0.05:
            return dict(solves=solves, converged=True, rms=rms, worst=worst,
                        jumped=jumped, halted=False)
        dx, info = sm.predict(max_step_mhz=max_step_mhz)
        if info.get("settled") or not np.all(np.isfinite(dx)):
            break
        x = {v: x[v] + dx[k] for k, v in enumerate(space.vars)}
    return dict(solves=solves, converged=False, rms=rms, worst=worst,
                jumped=jumped, halted=halted)


def main():
    print("=" * 92)
    print("第 1→2 步：给 B⁻¹r 的完整牛顿步（位移上限留空 = 不限） vs 一轮限半个带宽")
    print("=" * 92)
    print(f"带宽 {BW_MHZ:.0f} MHz；起始失谐越大、粗模型越不准（交叉灵敏度），首步线性")
    print("外推越容易把设计甩出 MVF 参数提取的可信区间（≈1 个带宽）。一旦越界，提取的")
    print("矩阵就是虚构的，Broyden 再把虚构数据写进 B —— 残差不再下降。\n")
    hdr = (f"{'起始失谐':>8} {'交叉':>5} | {'不限:求解 残差 提取误差':>34}"
           f" | {'限半带宽:求解 残差 提取误差':>34}")
    print(hdr)
    print("-" * 96)
    tot = {"a": 0, "b": 0, "ac": 0, "bc": 0, "aj": 0, "bj": 0}
    for spread, cross in ((0.33, 0.0), (0.6, 0.0), (0.9, 0.0),
                          (0.33, 0.25), (0.6, 0.25), (0.9, 0.25)):
        a = run(spread=spread, cross=cross, max_step_mhz=None)
        b = run(spread=spread, cross=cross, max_step_mhz=0.5 * BW_MHZ)
        for tag, r in (("a", a), ("b", b)):
            tot[tag] += r["solves"]
            tot[tag + "c"] += bool(r["converged"])
            tot[tag + "j"] += bool(r["jumped"])
        fa = ("收敛" if a["converged"] else
              ("已停机止损" if a["halted"] else "✗发散")) + \
            ("/提取跳变" if a["jumped"] else "")
        fb = ("收敛" if b["converged"] else
              ("已停机止损" if b["halted"] else "✗发散")) + \
            ("/提取跳变" if b["jumped"] else "")
        print(f"{abs(spread * F_SENS):7.0f}M {cross:5.2f} | "
              f"{a['solves']:5d} {a['rms']:11.3f} {a['worst']:8.1f} {fa:>12} | "
              f"{b['solves']:5d} {b['rms']:11.3f} {b['worst']:8.1f} {fb:>12}")
    print("-" * 96)
    print(f"{'合计':>14} | {tot['a']:5d} 次求解，收敛 {tot['ac']}/6，跳变 {tot['aj']}/6"
          f"           | {tot['b']:5d} 次求解，收敛 {tot['bc']}/6，跳变 {tot['bj']}/6")


if __name__ == "__main__":
    main()
