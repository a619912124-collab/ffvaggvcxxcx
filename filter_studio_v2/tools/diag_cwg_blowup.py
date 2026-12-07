"""Hunt the 'flies to 10000+' blowup: several stress variants."""
import numpy as np

from filtersyn.topology import synthesize_custom
from filtersyn.generalized import synthesize_general
from filtersyn.hfss import mvf as mvf_mod

F0, BW = 1.6e9, 100e6
FBW = BW / F0
N, NZ = 5, 2


def make_data(m_seed, det, qu_list, md35, rng, om_hi=4.0, npts=1201,
              noise_db=-65.0):
    m_true = np.asarray(m_seed, complex).copy()
    for k, (d, q) in enumerate(zip(det, qu_list)):
        m_true[k + 1, k + 1] = d - 1j / (q * FBW)
    md = np.zeros_like(m_true)
    md[3, 5] = md[5, 3] = md35
    om = np.linspace(-om_hi, om_hi, npts)
    x = 0.5 * FBW * om
    f = F0 * (x + np.sqrt(x * x + 1.0))
    n2 = m_true.shape[0]
    g = np.zeros((n2, n2), complex)
    g[0, 0] = g[-1, -1] = 1.0
    c = np.eye(n2, dtype=complex)
    c[0, 0] = c[-1, -1] = 0.0
    c = c + md
    ap = np.linalg.inv(g[None] + (1j * om)[:, None, None] * c[None]
                       + 1j * m_true[None])
    s = [-1.0 + 2.0 * ap[:, 0, 0], 2.0 * ap[:, -1, 0],
         2.0 * ap[:, 0, -1], -1.0 + 2.0 * ap[:, -1, -1]]
    amp = 10 ** (noise_db / 20.0)
    s = [a + amp * (rng.standard_normal(om.size)
                    + 1j * rng.standard_normal(om.size)) for a in s]
    return f, s


def run(tag, m_seed, det, qu, md35, seed=3, **kw):
    rng = np.random.default_rng(seed)
    f, (s11, s21, s12, s22) = make_data(m_seed, det, qu, md35, rng)
    try:
        res = mvf_mod.mvf_extract(f, s11, s21, s12, s22, N, NZ, F0, BW,
                                  filter_type="monoblock", m_seed=m_seed,
                                  **kw)
    except Exception as e:
        print(f"{tag}: EXC {type(e).__name__}: {e}")
        return
    m = np.asarray(res["matrix"], complex)
    diag = np.diag(m)[1:-1]
    print(f"{tag}:")
    print("   rms_ib={:.2e} max|M|={:.1f} diag_re={}".format(
        res.get("rms_inband") or -1, float(np.max(np.abs(m))),
        np.round(np.real(diag), 1)))
    print("   Q_u =", [None if q is None else round(q) for q in res["qu"]],
          " Md =", res.get("md"))


syn = synthesize_custom(N, 22.0, [1.3, 1.9], EDGES := [(2, 5), (3, 5)])
m_seed = np.real(syn.matrix).astype(complex)
folded = np.real(synthesize_general(N, 22.0, [1.3, 1.9],
                                    topology="folded").matrix).astype(complex)
det5 = [0.05, -0.08, 0.12, -0.1, 0.07]
qu6k = [6000.0] * 5

run("A designated 3-5 (healthy ref)", m_seed, det5, qu6k, 0.10,
    md_edges=[(3, 5)])
run("B no designation (Md empty)", m_seed, det5, qu6k, 0.10)
run("C md 'all'", m_seed, det5, qu6k, 0.10, md_edges="all")
run("D FOLDED seed + designated 3-5 (appended edge)",
    folded, det5, qu6k, 0.10, md_edges=[(3, 5)])
run("E heavy detune + strong dispersion", m_seed,
    [0.4, -0.6, 0.8, -0.5, 0.9], qu6k, 0.35, md_edges=[(3, 5)])
run("F Q=50000 + 3-5 disp", m_seed, det5, [50000.0] * 5, 0.10,
    md_edges=[(3, 5)])
run("G narrow window (span=band margin 1)", m_seed, det5, qu6k, 0.10,
    md_edges=[(3, 5)], span="band", margin=1.0)
run("H noisy -45dB", m_seed, det5, qu6k, 0.10, md_edges=[(3, 5)],
    seed=9)
