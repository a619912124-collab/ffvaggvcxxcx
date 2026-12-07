"""Cheat-diagnostic: is transversal_to_topology correct when the resonator
ordering is aligned to the target?  Compute the true orthogonal R from the
eigendecomposition of target M and transversal M_tr (they are orthogonally
similar), build M_ord = R M_tr R^T, then ask transversal_to_topology to recover
the topology.  This isolates the rotation code from the (broken) frequency
ordering used in diplexer_extract."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
from filtersyn.diplexer import synthesize_diplexer
from filtersyn.generalized import synthesize_general
from filtersyn.hfss.diplexer_pe import (
    cm_response_3p, sign_canonical, diplexer_extract, transversal_to_topology,
    parallel_topology, star_topology,
)

def make_target(kind, order, loss=0.0):
    s1 = synthesize_general(order, 22.0)
    s2 = synthesize_general(order, 22.0)
    topo = "common_cavity" if kind == "star" else "parallel"
    r = synthesize_diplexer(s1, s2, 2.52e9, 0.09/2.52, 2.67e9, 0.09/2.67, topology=topo)
    M = np.asarray(r["matrix"], complex)
    ports = r["ports"]; n = M.shape[0]
    if kind == "star":
        c = n-1; ch1 = list(range(1, ports[1])); ch2 = list(range(ports[1]+1, ports[2]))
        perm = [ports[0], ports[1], ports[2], c] + ch1 + ch2
        n1, n2 = len(ch1), len(ch2)
    else:
        perm = ([ports[0], ports[1], ports[2]] + list(range(1, ports[1]))
                + list(range(ports[1]+1, ports[2])))
        n1 = ports[1]-1; n2 = ports[2]-ports[1]-1
    M = M[np.ix_(perm, perm)]
    if loss:
        for i in range(3, M.shape[0]):
            M[i, i] -= 1j*loss
    return M, n1, n2, float(r["f_ref"]), float(r["delta"])

for kind in ("parallel", "star"):
    M, n1, n2, f_ref, delta = make_target(kind, 5, loss=0.0)
    N = M.shape[0]-3
    om = np.linspace(-3, 3, 351)
    S = cm_response_3p(M, om)
    nz = (n2, n1, 0)
    # extract -> transversal
    out = diplexer_extract(f_ref + delta*om, S, N, nz, f_ref, 2*delta,
                          deembed=False, topology={"kind": kind, "n1": n1, "n2": n2},
                          omega=om)
    M_tr = out["transversal"]
    # true R from eigenvectors: M = V L V^T, M_tr = Vt L Vt^T -> R = V Vt^T
    ev, V = np.linalg.eigh(np.real(M))
    evt, Vt = np.linalg.eigh(np.real(M_tr))
    # align eigenvalue order
    idx = np.argsort(ev); idt = np.argsort(evt)
    R = V[:, idx] @ Vt[:, idt].T
    M_ord = R @ M_tr @ R.T
    pn, al = (star_topology(n1, n2) if kind == "star" else parallel_topology(n1, n2))
    M_new, tinfo = transversal_to_topology(M_ord, pn, al, restarts=8)
    # also try the stepping approach
    from filtersyn.hfss.diplexer_pe import rotate_to_topology
    M_step, sinfo = rotate_to_topology(M_ord, pn, al)
    A = sign_canonical(M_new); B = sign_canonical(M)
    worst = np.max(np.abs(A - B))
    As = sign_canonical(M_step); worst_s = np.max(np.abs(As - B))
    print(f"\n=== {kind} ===")
    print("LM rotation rms/worst:", tinfo["rms"], tinfo["worst"], "ok:", tinfo["ok"], "diff:", worst)
    print("STEP rotation worst:", sinfo["worst"], "ok:", sinfo["ok"], "diff:", worst_s)
