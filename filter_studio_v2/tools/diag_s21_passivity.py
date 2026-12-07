"""Reproduce: fit S21 blowing past 0 dB (passivity violation)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.chdir(os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from filtersyn.generalized import synthesize_general

rng = np.random.default_rng(7)

def make_data(N, zeros, qu, noise_db=-75.0, detune=0.05):
    syn = synthesize_general(N, 22.0, list(zeros), topology="folded")
    m = np.array(syn.matrix, dtype=float)
    n2 = m.shape[0]
    # lossy: add delta to resonator diagonals (s-domain: delta*C)
    for k in range(1, n2 - 1):
        m[k, k] += -1j * (1.0 / (qu * 0.14)) * 1j  # placeholder, unused
    f0, fbw = 2.0e9, 0.14
    f = np.linspace(1.4e9, 2.6e9, 1601)
    om = (f / f0 - f0 / f) / fbw
    # lossy response via s = delta + jw on polynomials
    from filtersyn.optimizer import lossy_s21, lossy_s11
    delta = 1.0 / (qu * fbw)
    s11 = lossy_s11(syn.polys, om, delta)
    s21 = lossy_s21(syn.polys, om, delta)
    s12 = s21.copy()
    s22 = s11.copy()  # symmetric-ish; good enough
    amp = 10 ** (noise_db / 20.0)
    s11 = s11 + amp * (rng.standard_normal(f.size) + 1j * rng.standard_normal(f.size))
    s21 = s21 + amp * (rng.standard_normal(f.size) + 1j * rng.standard_normal(f.size))
    s12 = s12 + amp * (rng.standard_normal(f.size) + 1j * rng.standard_normal(f.size))
    s22 = s22 + amp * (rng.standard_normal(f.size) + 1j * rng.standard_normal(f.size))
    return f, s11, s21, s12, s22, f0, fbw, syn


def main():
    from filtersyn.hfss.vfsp import vfsp_extract
    qu = 1000.0
    f, s11, s21, s12, s22, f0, fbw, syn = make_data(8, [-1.25, -1.12], qu)
    res = vfsp_extract(f, s11, s21, s12, s22, 8, 2, f0, fbw)
    fs21 = np.asarray(res["full"]["fit_s21"])
    fs11 = np.asarray(res["full"]["fit_s11"])
    print("max |fit_s21| =", float(np.max(np.abs(fs21))))
    print("max |fit_s11| =", float(np.max(np.abs(fs11))))
    print("rms:", round(res["rms"], 5), " rms_inband:", res.get("rms_inband"))
    m = np.asarray(res["matrix"])
    print("diag imag (loss):", np.round(np.imag(np.diag(m))[1:-1], 5))
    k = int(np.argmax(np.abs(fs21)))
    print("peak at f =", res["full"]["freq_hz"][k] / 1e9, "GHz")
    # where does it exceed 1?
    bad = np.abs(fs21) > 1.0
    print("samples > 0 dB:", int(bad.sum()), "of", fs21.size)
    mp = np.asarray(res["multistart"])
    for t in mp:
        print("  try:", {k2: (round(v, 5) if isinstance(v, float) else v)
                         for k2, v in t.items() if k2 != "error"},
              t.get("error", ""))


if __name__ == "__main__":
    main()
