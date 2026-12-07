"""Golden validation: Cameron book 4-4 fully canonical example (§8.4.3).

Transversal matrix = Figure 8.20; expected folded result = Figure 8.21a.
Table 8.6 gives the authoritative 6-rotation sequence.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from filtersyn.generalized import _rot, to_folded  # noqa: E402

# ---- Figure 8.20: transversal N+2 matrix (S,1,2,3,4,L), 0-based ----------
T = np.zeros((6, 6))
vals = {
    (0, 1): 0.3641, (0, 2): -0.6537, (0, 3): 0.6677, (0, 4): -0.3433,
    (0, 5): 0.0151,
    (1, 1): 1.3142, (2, 2): 0.7831, (3, 3): -0.8041, (4, 4): -1.2968,
    (1, 5): 0.3641, (2, 5): 0.6537, (3, 5): 0.6677, (4, 5): 0.3433,
}
for (i, j), v in vals.items():
    T[i, j] = T[j, i] = v

# ---- Figure 8.21a: expected folded matrix ---------------------------------
F_EXP = np.zeros((6, 6))
fvals = {
    (0, 1): 1.0600, (0, 5): 0.0151,
    (1, 1): -0.0023, (1, 2): 0.8739, (1, 4): -0.3259, (1, 5): 0.0315,
    (2, 2): 0.0483, (2, 3): 0.8359, (2, 4): 0.0342,
    (3, 3): -0.0668, (3, 4): 0.8723,
    (4, 4): 0.0171, (4, 5): 1.0595,
}
for (i, j), v in fvals.items():
    F_EXP[i, j] = F_EXP[j, i] = v


def _annih_angle(num, den, sign):
    """theta annihilating element `num` against absorber `den` (8.38)."""
    num, den = complex(num), complex(den)
    if abs(den) < 1e-300:
        if abs(num) < 1e-300:
            return 0j
        return sign * np.pi / 2
    return sign * np.arctan(num / den)


def fold_cameron(m):
    """Table 8.6 generalized: sweep rows right-to-left / columns top-to-bottom
    from the outside in.  0-based S=0, L=n2-1; fold support i+j in {N+1, N+2}."""
    m = np.array(m, dtype=complex)
    n2 = m.shape[0]
    L = n2 - 1
    N = n2 - 2                      # degree
    fold = (N + 1, N + 2)

    def keep(r, c):
        if c == r + 1 or r == c:            # mainline / diagonal
            return True
        if r + c in fold:                    # fold families
            return True
        return False

    steps = []
    lo, hi = 0, L
    sweep_row = True
    while lo < hi:
        if sweep_row:
            r = lo
            for j in range(hi - 1, r + 1, -1):
                if keep(r, j):
                    continue
                th = _annih_angle(m[r, j], m[r, j - 1], -1.0)
                m = _rot(m, j - 1, j, th)
                steps.append(("row", r, j, j - 1, j))
            lo += 1
        else:
            c = hi
            for i in range(lo, c - 1):
                if keep(i, c):
                    continue
                th = _annih_angle(m[i, c], m[i + 1, c], +1.0)
                m = _rot(m, i, i + 1, th)
                steps.append(("col", c, i, i, i + 1))
            hi -= 1
        sweep_row = not sweep_row
    return m, steps


def diff(a, b):
    return float(np.max(np.abs(a - b)))


print("=== existing generalized.to_folded vs Fig 8.21 ===")
m1 = to_folded(T)
print("max diff:", round(diff(np.real(m1), F_EXP), 6))

print("=== new Cameron sweep vs Fig 8.21 ===")
m2, steps = fold_cameron(T)
print("steps:", len(steps))
for s in steps:
    print("  ", s)
print("max diff:", round(diff(np.real(m2), F_EXP), 6))
np.set_printoptions(precision=4, suppress=True, linewidth=150)
print("new folded matrix:")
print(np.real(m2))
print("expected:")
print(F_EXP)

# response preservation check
from filtersyn.generalized import cm_response  # noqa: E402
om = np.linspace(-2, 2, 101)
s0 = cm_response(T, om)
s2 = cm_response(np.real(m2), om)
print("response preserved:", float(np.max(np.abs(s0[0] - s2[0]))),
      float(np.max(np.abs(s0[1] - s2[1]))))

# ---- old vs new on EXACT synthetic transversal matrices -------------------
print()
print("=== old generalized.to_folded vs new Cameron sweep (exact inputs) ===")
rng = np.random.default_rng(7)
worst = 0.0
for trial in range(8):
    n = int(rng.integers(4, 10))           # degree
    m0 = int(rng.integers(1, n - 1))
    mags = rng.uniform(1.3, 4.0, size=m0)
    signs = rng.choice([-1.0, 1.0], size=m0)
    zeros = list(np.round(mags * signs, 3))
    from filtersyn.generalized import (generalized_polynomials, epf_to_y,
                                       y_to_transversal)
    p = generalized_polynomials(n, 22.0, zeros)
    yd, y11n, y12n, y22n = epf_to_y(p)
    mt, _caps = y_to_transversal(yd, y11n, y12n, y22n, n)
    a = np.real(to_folded(mt))
    b, _st = fold_cameron(mt)
    d = float(np.max(np.abs(a - b)))
    worst = max(worst, d)
    print(f"  N={n} zeros={zeros}: max|old-new| = {d:.2e}")
print("worst old-vs-new:", worst)
