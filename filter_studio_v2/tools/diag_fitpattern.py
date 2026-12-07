import numpy as np
from filtersyn.hfss.diplexer_pe import (
    cm_response_3p, mvf3_fit, s3_to_y3, transversal_3p,
    transversal_to_topology, sign_canonical, topology_residual,
    parallel_topology, star_topology, order_nodes_by_frequency, reorder,
    fit_pattern_3p)
from filtersyn.diplexer import synthesize_diplexer
from filtersyn.generalized import synthesize_general


def make_target(kind, order, loss=0.0):
    s1 = synthesize_general(order, 22.0)
    s2 = synthesize_general(order, 22.0)
    topo = "common_cavity" if kind == "star" else "parallel"
    r = synthesize_diplexer(s1, s2, 2.52e9, 0.09/2.52, 2.67e9, 0.09/2.67, topology=topo)
    M = np.asarray(r["matrix"], complex)
    ports = r["ports"]
    n = M.shape[0]
    if kind == "star":
        c = n - 1
        ch1 = list(range(1, ports[1]))
        ch2 = list(range(ports[1] + 1, ports[2]))
        perm = [ports[0], ports[1], ports[2], c] + ch1 + ch2
        n1, n2 = len(ch1), len(ch2)
    else:
        perm = ([ports[0], ports[1], ports[2]] + list(range(1, ports[1]))
                + list(range(ports[1] + 1, ports[2])))
        n1 = ports[1] - 1
        n2 = ports[2] - ports[1] - 1
    M = M[np.ix_(perm, perm)]
    if loss:
        for i in range(3, M.shape[0]):
            M[i, i] -= 1j * loss
    return M, n1, n2, float(r["f_ref"]), float(r["delta"])


def run(kind):
    M, n1, n2, f_ref, delta = make_target(kind, 5, loss=0.0)
    N = M.shape[0] - 3
    om = np.linspace(-3, 3, 351)
    S = cm_response_3p(M, om)
    nz = (n2, n1, 0)
    Y = s3_to_y3(S)
    s = 1j * om
    poles, res, const, info = mvf3_fit(s, Y, N, nz, iters=40)
    Mtr = transversal_3p(poles, res, const)
    S2 = cm_response_3p(Mtr, om)
    print(f"\n### {kind}: mvf compactness {info['compactness']:.2e} rms_s {np.sqrt(np.mean(np.abs(S2-S)**2)):.2e}")
    pn, al = (star_topology if kind == "star" else parallel_topology)(n1, n2)
    seq = order_nodes_by_frequency(Mtr)
    if kind == "star":
        common = seq[n1]
        perm_res = [common] + seq[:n1] + seq[n1 + 1:]
    else:
        perm_res = seq
    Mord = reorder(Mtr, perm_res)
    # seed: zero out disallowed entries of Mord
    seed = Mord.copy()
    n2m = seed.shape[0]
    for p in range(3):
        for q in range(3, n2m):
            if q not in pn[p]:
                seed[p, q] = seed[q, p] = 0.0
    for i in range(3, n2m):
        for j in range(i + 1, n2m):
            if (i, j) not in al:
                seed[i, j] = seed[j, i] = 0.0
    fit, rmse, ok = fit_pattern_3p(Mtr, seed, omega=om, iters=400, rmse_cap=1e-3)
    print(f"  fit_pattern: rmse {rmse:.2e} ok {ok}")
    A = sign_canonical(fit)
    B = sign_canonical(M)
    print("  recovered vs target worst:", np.max(np.abs(A - B)))


for kind in ("star", "parallel"):
    run(kind)
