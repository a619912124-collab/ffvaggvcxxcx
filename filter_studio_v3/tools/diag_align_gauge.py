"""Instrument align() stage-B on the failing shared-node CQ case to find
where the response drift (1.4e-6) enters."""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from filtersyn.generalized import synthesize_general, cm_response_batch  # noqa: E402
import filtersyn.coupling_matrix as CM  # noqa: E402

om = np.linspace(-2.0, 2.0, 201)


def resp(m, syn):
    r1 = cm_response_batch(m, om, syn.port_caps)
    r0 = syn.response(om)
    return max(np.max(np.abs(r0[0] - r1[0])), np.max(np.abs(r0[1] - r1[1])))


syn = synthesize_general(6, 22.0, [-1.6, -2.4], topology="folded")
m_ref = syn.matrix
edges = [(2, 5), (2, 4)]
n2 = m_ref.shape[0]

# monkey-patch _clean to observe its effect
orig_clean = CM.align.__wrapped__ if hasattr(CM.align, "__wrapped__") else None

# replicate align internals step by step
from filtersyn.coupling_matrix import normalize_edges  # noqa: E402
from filtersyn.generalized import _rot, _lm  # noqa: E402

user_edges = normalize_edges(edges, n2)
user_set = set(user_edges)
extra_pos_all = [(i, j) for i in range(n2) for j in range(i + 2, n2)
                 if (i, j) not in user_set]
n_resid = len(extra_pos_all)
stray = np.ones((n2, n2), dtype=bool)
for (i, j) in user_set:
    stray[i, j] = stray[j, i] = False
for k in range(n2 - 1):
    stray[k, k + 1] = stray[k + 1, k] = False
np.fill_diagonal(stray, False)

planes_b = [(i, j) for i in range(1, n2 - 1) for j in range(i + 1, n2 - 1)]
m_ref0 = np.array(m_ref, dtype=complex)
m01_ref = complex(m_ref0[0, 1])
print("m01_ref:", m01_ref)


def build_b(p):
    s = float(np.exp(np.clip(p[-1], -8.0, 8.0)))
    d = np.ones(n2)
    d[0] = d[-1] = s
    m = d[:, None] * m_ref0 / d[None, :]
    for (pp, qq), t in zip(planes_b, p[:len(planes_b)]):
        m = _rot(m, pp, qq, t)
    return m


def resid(p):
    m = build_b(p)
    out = np.empty(2 * n_resid)
    for k, (pp, qq) in enumerate(extra_pos_all):
        v = m[pp, qq]
        out[2 * k] = v.real
        out[2 * k + 1] = v.imag
    return out


rng = np.random.default_rng(2026)
best = None
p0 = np.zeros(len(planes_b) + 1)
p_b, cost, _ = _lm(resid, p0, iters=2400, ftol=1e-14)
m_b = build_b(p_b)
rmse_b = float(np.sqrt(max(cost, 0.0) / n_resid))
print("stage-B rmse:", rmse_b)
print("resp BEFORE clean/gauge:", resp(m_b, syn))
print("m01_found:", m_b[0, 1])

# gauge fix
m01_found = m_b[0, 1]
if abs(m01_found) > 1e-9:
    s_fix = float(np.real(m01_ref / m01_found))
    print("s_fix:", s_fix, "log:", abs(np.log(s_fix)) if s_fix > 0 else "neg")
    if s_fix > 0 and abs(np.log(s_fix)) > 1e-12:
        d = np.ones(n2)
        d[0] = d[-1] = s_fix
        m_b2 = d[:, None] * m_b / d[None, :]
        print("resp AFTER gauge fix:", resp(m_b2, syn))
        m_b = m_b2
else:
    print("gauge fix SKIPPED (|m01_found| <= 1e-9)")

m_clean = m_b.copy()
m_clean[np.abs(m_clean) < 1e-12] = 0.0
m_clean[stray & (np.abs(m_clean) < 5.0e-9)] = 0.0
print("resp AFTER clean:", resp(m_clean, syn))
n_zeroed = int(np.sum(stray & (np.abs(m_b) >= 1e-12) & (np.abs(m_b) < 5e-9)))
print("stray entries zeroed by clean:", n_zeroed)
big_stray = [(i, j, m_b[i, j]) for i in range(n2) for j in range(i + 1, n2)
             if stray[i, j] and abs(m_b[i, j]) >= 5e-9]
print("stray entries ABOVE clean threshold:", big_stray[:10])
