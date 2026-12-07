# -*- coding: utf-8 -*-
"""零极点核心的数值自检：解析 Chebyshev 对照、TZ 命中、能量守恒。"""
import math
import sys
import os

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pzsyn.poly import (synthesize, ripple_to_epsilon, omega_to_f,
                        f_to_omega, response_metrics)


def cheb_tn(x, n):
    return np.cos(n * np.arccos(np.clip(x, -1, 1)))


def check(tag, order, rl, zeros, expect_ripple):
    syn = synthesize(order, rl, zeros, f0_hz=1.91e9, bw_hz=56e6)
    fbw = syn.bw_hz / syn.f0_hz
    om = np.linspace(-1, 1, 401)
    f = omega_to_f(om, syn.f0_hz, fbw)
    s11, s21 = syn.s_params(f)
    eps = ripple_to_epsilon(rl)
    ref = 1.0 / np.sqrt(1.0 + eps * eps * cheb_tn(om, order) ** 2)
    err = float(np.max(np.abs(np.abs(s21) - ref)))
    r = response_metrics(syn)
    print(f"{tag}: eps={syn.eps:.6f} "
          f"|S21| vs Chebyshev err={err:.2e} "
          f"ripple={r['metrics']['ripple_db']:.4f}dB "
          f"RLmin={r['metrics']['rl_min_db']:.2f}dB "
          f"energy={r['metrics']['energy_err']:.1e} "
          f"tz_depth={r['metrics']['tz_depth_db']}")
    return syn, err


print("=== 1) 全极点 Chebyshev n=5, RL=20 ===")
syn, err = check("n=5", 5, 20.0, [], 0.0436)
assert err < 1e-8, err
print("极点:", np.round(syn.poles_omega, 4))

print("\n=== 2) n=5 + 2 个实零点 Ω=2.5, 4.2 ===")
syn2, _ = check("n=5+2TZ", 5, 20.0, [2.5, 4.2], None)
print("零点(s):", np.round(syn2.zeros_omega, 4))
print("实测带内纹波:", response_metrics(syn2)["metrics"]["ripple_db"])

print("\n=== 3) n=5 + 复零点 Ω=1.8±0.6j ===")
syn3 = synthesize(5, 20.0, [1.8 + 0.6j, 1.8 - 0.6j])
r3 = response_metrics(syn3)
print("energy:", r3["metrics"]["energy_err"],
      "ripple:", r3["metrics"]["ripple_db"],
      "RLmin:", r3["metrics"]["rl_min_db"])
print("极点:", np.round(syn3.poles_omega, 4))
print("零点(s):", np.round(syn3.zeros_omega, 4))

print("\n=== 4) 频率映射往返 ===")
f = omega_to_f(np.array([-2.0, 0.0, 0.5, 3.0]), 1.91e9, 56e6 / 1.91e9)
om = f_to_omega(f, 1.91e9, 56e6 / 1.91e9)
print("f:", np.round(f / 1e9, 6), "-> Ω:", np.round(om, 9))
assert np.allclose(om, [-2.0, 0.0, 0.5, 3.0], atol=1e-9)

print("\n=== 5) custom 模式（反射零点自定）===")
syn4 = synthesize(3, 20.0, [], mode="custom",
                  refl_zeros=[-0.8, 0.0, 0.8])
r4 = response_metrics(syn4)
print("energy:", r4["metrics"]["energy_err"],
      "RLmin:", r4["metrics"]["rl_min_db"])
assert r4["metrics"]["energy_err"] < 1e-9

print("\nALL OK")
