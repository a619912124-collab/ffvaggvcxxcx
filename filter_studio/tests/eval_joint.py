"""Evaluate achievable common-port match of the cross-coupled diplexer joint synthesis."""
import sys
import time

import numpy as np

import filtersyn.gui_server  # noqa: F401 (pins BLAS threads)
from filtersyn.diplexer import (diplexer_response, joint_synthesize,
                                merge_parallel, _shift_matrix,
                                synthesize_matched_diplexer)
from filtersyn.generalized import synthesize_general


def evaluate(M, om, f, ports, bands):
    S = diplexer_response(M, om, ports)
    out = {}
    for k, (lo, hi) in enumerate(bands):
        m = (f >= lo) & (f <= hi)
        which = 1 if k == 0 else 2
        out[f"RL{k+1}"] = round(float((-20 * np.log10(np.maximum(np.abs(S[m, 0, 0]), 1e-300))).min()), 1)
        out[f"IL{k+1}"] = round(float((20 * np.log10(np.maximum(np.abs(S[m, which, 0]), 1e-300))).max()), 2)
    isopb = min(float((-20 * np.log10(np.maximum(np.abs(S[(f >= lo) & (f <= hi), 2, 1]), 1e-300))).min())
                for lo, hi in bands)
    out["isoPB"] = round(isopb, 1)
    return out


def run(label, s1z, s2z, c1, w1, c2, w2, bands, **kw):
    s1 = synthesize_general(5, 22.0, s1z)
    s2 = synthesize_general(5, 22.0, s2z)
    f_ref = 0.5 * (c1 + c2)
    d = 0.5 * (w1 + w2) * f_ref / 2.0
    m1 = _shift_matrix(s1.matrix, (f_ref - c1) / d)
    m2 = _shift_matrix(s2.matrix, (f_ref - c2) / d)
    lo = min(bands[0][0], bands[1][0]) - 0.25e9
    hi = max(bands[0][1], bands[1][1]) + 0.25e9
    om = np.linspace((lo - f_ref) / d, (hi - f_ref) / d, 801)
    f = f_ref + d * om
    naive, ports = merge_parallel(m1, m2)
    t0 = time.time()
    M, info = joint_synthesize(m1, m2, om, f=f, bands=bands, seed=1,
                               iters=kw.pop("iters", 80), grid=kw.pop("grid", 240), **kw)
    dt = time.time() - t0
    nb = evaluate(naive, om, f, ports, bands)
    jb = evaluate(M, om, f, ports, bands)
    ndof = len(info["free_idx"])
    print(f"{label:22s} dof={ndof:2d} | naive RL={nb['RL1']}/{nb['RL2']} iso={nb['isoPB']:6.1f}"
          f" | joint RL={jb['RL1']}/{jb['RL2']} IL={jb['IL1']}/{jb['IL2']} iso={jb['isoPB']:6.1f}"
          f" | cost={info['cost']:.2f} {dt:.0f}s", flush=True)


if __name__ == "__main__":
    bA = ((2.00e9, 2.15e9), (2.30e9, 2.45e9))
    bB = ((1.98e9, 2.12e9), (2.28e9, 2.42e9))
    which = sys.argv[1] if len(sys.argv) > 1 else "A"
    b = bA if which == "A" else bB
    if which == "A":
        z = ([2.60, 2.95], [-2.30, -2.70]); c = (2.074e9, 0.0723, 2.374e9, 0.0632)
    else:
        z = ([2.40, 2.70], [-2.50, -2.80]); c = (2.05e9, 0.085, 2.35e9, 0.075)
    # multi-seed best-of, scored by the TRUE worst-case passband match
    for label, kw in [("7dof  x6seeds", dict(n_free=7, free_all_freqs=False)),
                      ("15dof x6seeds", dict(n_free=7, free_all_freqs=True))]:
        s1 = synthesize_general(5, 22.0, z[0]); s2 = synthesize_general(5, 22.0, z[1])
        c1, w1, c2, w2 = c
        f_ref = 0.5 * (c1 + c2); d = 0.5 * (w1 + w2) * f_ref / 2.0
        m1 = _shift_matrix(s1.matrix, (f_ref - c1) / d)
        m2 = _shift_matrix(s2.matrix, (f_ref - c2) / d)
        lo = min(b[0][0], b[1][0]) - 0.25e9; hi = max(b[0][1], b[1][1]) + 0.25e9
        om = np.linspace((lo - f_ref) / d, (hi - f_ref) / d, 801); f = f_ref + d * om
        t0 = time.time()
        M, info = synthesize_matched_diplexer(m1, m2, om, f, b, n_seeds=6, iters=90, **kw)
        r = evaluate(M, om, f, info["ports"], b)
        print(f"case{which} {label}: RL={r['RL1']}/{r['RL2']} IL={r['IL1']}/{r['IL2']} iso={r['isoPB']:6.1f} {time.time()-t0:.0f}s", flush=True)
