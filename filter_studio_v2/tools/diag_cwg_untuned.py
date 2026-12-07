"""Reproduce the 'cavity-5 flies to 10000+' report: an UNTUNED CWG model
whose cavity 5 resonance sits OUTSIDE the fit window - the unconstrained
LM 'solves' it by detuning M55 out of the window."""
import numpy as np

from filtersyn.topology import synthesize_custom
from filtersyn.hfss import mvf as mvf_mod

rng = np.random.default_rng(7)
F0, BW = 1.6e9, 100e6
FBW = BW / F0
N, NZ = 5, 2
EDGES = [(2, 5), (3, 5)]

syn = synthesize_custom(N, 22.0, [1.3, 1.9], EDGES)
m_seed = np.real(syn.matrix).astype(complex)

# untuned model: cavity 5 is 3 bandwidths high (resonance outside a
# +-3.5-Omega window), others mildly detuned; capacitive 3-5 dispersive
det = np.array([0.05, -0.08, 0.12, -0.1, 3.0])
m_true = m_seed.copy()
for k in range(N):
    m_true[k + 1, k + 1] = det[k] - 1j / (6000.0 * FBW)
md_true = np.zeros_like(m_true)
md_true[3, 5] = md_true[5, 3] = 0.10

om = np.linspace(-4.0, 4.0, 1201)
x = 0.5 * FBW * om
f = F0 * (x + np.sqrt(x * x + 1.0))
n2 = m_true.shape[0]
g = np.zeros((n2, n2), complex)
g[0, 0] = g[-1, -1] = 1.0
c = np.eye(n2, dtype=complex)
c[0, 0] = c[-1, -1] = 0.0
c = c + md_true
ap = np.linalg.inv(g[None] + (1j * om)[:, None, None] * c[None] + 1j * m_true[None])
s11 = -1.0 + 2.0 * ap[:, 0, 0]
s21 = 2.0 * ap[:, -1, 0]
s12 = 2.0 * ap[:, 0, -1]
s22 = -1.0 + 2.0 * ap[:, -1, -1]
amp = 10 ** (-65.0 / 20.0)
for arr in (s11, s21, s12, s22):
    arr += amp * (rng.standard_normal(om.size) + 1j * rng.standard_normal(om.size))

res = mvf_mod.mvf_extract(f, s11, s21, s12, s22, N, NZ, F0, BW,
                          filter_type="monoblock", m_seed=m_seed,
                          md_edges=[(3, 5)])
m = np.asarray(res["matrix"], complex)
print("rms_inband :", res.get("rms_inband"))
print("Md fitted  :", res.get("md"))
print("diag (re)  :", np.round(np.real(np.diag(m)[1:-1]), 2))
print("diag |im|  :", np.round(np.abs(np.imag(np.diag(m)[1:-1])), 4))
print("Q_u        :", [None if q is None else round(q, 1) for q in res["qu"]])
print("max|M|     :", float(np.max(np.abs(m))))
print("M55        :", m[5, 5])
