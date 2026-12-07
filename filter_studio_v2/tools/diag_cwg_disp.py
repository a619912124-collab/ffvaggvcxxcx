"""Diagnose the user's CWG case: 5 cavities, zero paths 2-5 and 3-5,
CAPACITIVE (dispersive) coupling on 3-5, f0 ~ 1.6 GHz.

Two zero placements:
  * split zeros  [-1.45, 1.75] -> bypass couplings NEGATIVE (auto_neg OK)
  * same-side    [ 1.30, 1.90] -> bypass couplings POSITIVE (auto_neg puts
    NO Md at all -> the capacitive coupling's dispersion goes unmodelled;
    this is the classic CWG single-skirt CQ and the reason the user's fit
    is inaccurate unless md_edges designates 3-5 or "all").
"""
import numpy as np

from filtersyn.topology import synthesize_custom
from filtersyn.hfss import mvf as mvf_mod

F0 = 1.6e9
BW = 100e6
FBW = BW / F0
N, NZ = 5, 2
EDGES = [(2, 5), (3, 5)]
MD_TRUE = 0.10
QU_TRUE = 6000.0


def build_case(zeros, seed=2026):
    rng = np.random.default_rng(seed)
    syn = synthesize_custom(N, 22.0, list(zeros), EDGES)
    m_seed = np.real(syn.matrix).astype(complex)
    det_true = rng.uniform(-0.015, 0.015, N)
    m_true = m_seed.copy()
    for k in range(N):
        m_true[k + 1, k + 1] = det_true[k] - 1j / (QU_TRUE * FBW)
    md_true = np.zeros_like(m_true)
    md_true[3, 5] = md_true[5, 3] = MD_TRUE
    om = np.linspace(-4.0, 4.0, 1201)
    x = 0.5 * FBW * om
    f = F0 * (x + np.sqrt(x * x + 1.0))
    n2 = m_true.shape[0]
    g = np.zeros((n2, n2), complex)
    g[0, 0] = g[-1, -1] = 1.0
    c = np.eye(n2, dtype=complex)
    c[0, 0] = c[-1, -1] = 0.0
    c = c + md_true
    ap = np.linalg.inv(g[None] + (1j * om)[:, None, None] * c[None]
                       + 1j * m_true[None])
    s11 = -1.0 + 2.0 * ap[:, 0, 0]
    s21 = 2.0 * ap[:, -1, 0]
    s12 = 2.0 * ap[:, 0, -1]
    s22 = -1.0 + 2.0 * ap[:, -1, -1]
    amp = 10 ** (-65.0 / 20.0)
    for arr in (s11, s21, s12, s22):
        arr += amp * (rng.standard_normal(om.size)
                      + 1j * rng.standard_normal(om.size))
    return m_seed, det_true, f, s11, s21, s12, s22


def run(tag, zeros, **kw):
    m_seed, det_true, f, s11, s21, s12, s22 = build_case(zeros)
    res = mvf_mod.mvf_extract(f, s11, s21, s12, s22, N, NZ, F0, BW,
                              filter_type="monoblock", m_seed=m_seed, **kw)
    md_fit = res.get("md") or {}
    qu = res.get("qu")
    qu_err = (max(abs(q - QU_TRUE) / QU_TRUE for q in qu)
              if qu and all(q for q in qu) else float("nan"))
    print(f"== zeros {zeros} | {tag}")
    r = res.get("refine") or {}
    print("   refine     :", {k: (round(v, 6) if isinstance(v, float) else v)
                              for k, v in r.items() if k != "md"})
    print("   rms window:", res.get("rms"))
    print("   rms_inband:", res.get("rms_inband"))
    print("   Md fitted  :", {k: round(v, 4) for k, v in md_fit.items()},
          f"(true 3-5: {MD_TRUE})")
    print("   Q_u max err:", round(qu_err, 4))
    print("   detune err :", round(float(np.max(np.abs(
        np.asarray(res["detune_list"]) - det_true))), 4))
    print("   M35/M25    :", round(float(np.real(res["matrix"][3, 5])), 4),
          round(float(np.real(res["matrix"][2, 5])), 4),
          "(seed", round(float(np.real(m_seed[3, 5])), 4),
          round(float(np.real(m_seed[2, 5])), 4), ")")
    print()


run("DEFAULT auto_neg", [-1.45, 1.75])
run("md_edges=[(3,5)]", [-1.45, 1.75], md_edges=[(3, 5)])
run("md_edges='all'", [-1.45, 1.75], md_edges="all")
print("---- same-side zeros: bypass couplings POSITIVE ----\n")
run("DEFAULT auto_neg (Md nowhere - the user's symptom)", [1.3, 1.9])
run("md_edges=[(3,5)] (capacitive path designated)", [1.3, 1.9],
    md_edges=[(3, 5)])
run("md_edges='all'", [1.3, 1.9], md_edges="all")
