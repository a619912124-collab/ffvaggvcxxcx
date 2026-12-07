"""Focused diagnostic for the parallel roundtrip failure."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
from filtersyn.diplexer import synthesize_diplexer
from filtersyn.generalized import synthesize_general
from filtersyn.hfss.diplexer_pe import (
    cm_response_3p, sign_canonical, diplexer_extract, transversal_to_topology,
    parallel_topology, order_nodes_by_frequency, reorder,
)

def make_target(kind, order, loss=0.0):
    s1 = synthesize_general(order, 22.0)
    s2 = synthesize_general(order, 22.0)
    topo = "common_cavity" if kind == "star" else "parallel"
    r = synthesize_diplexer(
        s1, s2, 2.52e9, 0.09/2.52, 2.67e9, 0.09/2.67, topology=topo)
    M = np.asarray(r["matrix"], complex)
    ports = r["ports"]
    n = M.shape[0]
    if kind == "star":
        c = n-1
        ch1 = list(range(1, ports[1]))
        ch2 = list(range(ports[1]+1, ports[2]))
        perm = [ports[0], ports[1], ports[2], c] + ch1 + ch2
        n1, n2 = len(ch1), len(ch2)
    else:
        perm = ([ports[0], ports[1], ports[2]]
                + list(range(1, ports[1]))
                + list(range(ports[1]+1, ports[2])))
        n1 = ports[1]-1
        n2 = ports[2]-ports[1]-1
    M = M[np.ix_(perm, perm)]
    if loss:
        for i in range(3, M.shape[0]):
            M[i, i] -= 1j*loss
    return M, n1, n2, float(r["f_ref"]), float(r["delta"]), r

kind, order, loss = "parallel", 5, 0.002
M, n1, n2, f_ref, delta, r = make_target(kind, order, loss=loss)
N = M.shape[0]-3
om = np.linspace(-3, 3, 351)
S = cm_response_3p(M, om)
nz = (n2, n1, 0)
topo = {"kind": kind, "n1": n1, "n2": n2}
print("N=%d n1=%d n2=%d" % (N, n1, n2))
print("target matrix real (diag):", np.round(np.real(np.diag(M)),3))
print("target matrix nonzero structure:")
for i in range(M.shape[0]):
    for j in range(i+1, M.shape[0]):
        if abs(M[i,j]) > 1e-9:
            print("  (%d,%d)=%.4f" % (i,j,np.real(M[i,j])))

out = diplexer_extract(
    f_ref + delta*om, S, N, nz, f_ref, 2*delta,
    deembed=False, topology=topo, omega=om)
print("\n--- extract info ---")
print("mvf compactness:", out["mvf"]["compactness"])
print("rms_s:", out["rms_s"])
print("topology:", out["topology"])
print("pattern_fit:", out.get("pattern_fit"))
print("extracted matrix real (diag):", np.round(np.real(np.diag(out["matrix"])),3))

A = sign_canonical(out["matrix"])
B = sign_canonical(M)
worst = np.max(np.abs(A-B))
print("\n--- matrix diff worst = %.4e ---" % worst)

# --- try the STEPPING rotation on the FREQUENCY-ordered M_ord (real pipeline) ---
from filtersyn.hfss.diplexer_pe import rotate_to_topology as _rtt, parallel_topology as _pt
pn_s, al_s = _pt(n1, n2)
seq_real = list(order_nodes_by_frequency(out["transversal"]))
M_ord_real = _reorder(out["transversal"], seq_real)
M_step, sinfo = _rtt(M_ord_real, pn_s, al_s)
S_step = cm_response_3p(M_step, om)
S_tgt = cm_response_3p(M, om)
resp_err = np.max(np.abs(S_step - S_tgt))
print("\n--- stepping on frequency-ordered M_ord ---")
print("step worst:", sinfo["worst"], "ok:", sinfo["ok"], "response err vs target:", resp_err)
print("step nonzero structure:")
for i in range(M_step.shape[0]):
    for j in range(i+1, M_step.shape[0]):
        if abs(M_step[i,j]) > 1e-9:
            print("  (%d,%d)=%.4f" % (i,j,np.real(M_step[i,j])))
print("extracted nonzero structure:")
for i in range(A.shape[0]):
    for j in range(i+1, A.shape[0]):
        if abs(A[i,j]) > 1e-9:
            print("  (%d,%d)=%.4f" % (i,j,np.real(A[i,j])))
print("target nonzero structure:")
for i in range(B.shape[0]):
    for j in range(i+1, B.shape[0]):
        if abs(B[i,j]) > 1e-9:
            print("  (%d,%d)=%.4f" % (i,j,np.real(B[i,j])))

print("\n--- order_nodes_by_frequency ---")
seq = order_nodes_by_frequency(out["transversal"])
print("seq (full indices):", seq)
print("ch1 res freqs:", np.round(-np.real(np.diag(M))[3:3+n1],3))
print("ch2 res freqs:", np.round(-np.real(np.diag(M))[3+n1:],3))

# --- proposed fallback: fit the CORRECT topology pattern (not the failed M_new) ---
from filtersyn.hfss.diplexer_pe import fit_pattern_3p, parallel_topology as pt
pn, al = parallel_topology(n1, n2)
# M_ord is already computed inside diplexer_extract; rebuild here
from filtersyn.hfss.diplexer_pe import reorder as _reorder
seq2 = list(order_nodes_by_frequency(out["transversal"]))
M_ord = _reorder(out["transversal"], seq2)
seed = np.zeros_like(M_ord)
for p, qs in pn.items():
    for q in qs:
        seed[p, q] = M_ord[p, q]; seed[q, p] = M_ord[q, p]
for (i, j) in al:
    seed[i, j] = M_ord[i, j]; seed[j, i] = M_ord[j, i]
for i in range(3, M_ord.shape[0]):
    seed[i, i] = M_ord[i, i]
fit, rmse, ok = fit_pattern_3p(M_ord, seed, omega=om)
print("\n--- correct-pattern fallback ---")
print("rmse:", rmse, "ok:", ok)
Af = sign_canonical(fit); Bf = sign_canonical(M)
print("fallback matrix diff worst:", np.max(np.abs(Af - Bf)))
print("fallback nonzero structure:")
for i in range(Af.shape[0]):
    for j in range(i+1, Af.shape[0]):
        if abs(Af[i,j]) > 1e-9:
            print("  (%d,%d)=%.4f" % (i,j,np.real(Af[i,j])))
