import numpy as np
from filtersyn.hfss.diplexer_pe import (
    cm_response_3p, mvf3_fit, s3_to_y3, transversal_3p,
    transversal_to_topology, sign_canonical, topology_residual,
    parallel_topology, star_topology, order_nodes_by_frequency, reorder)


def build_canonical(kind, order, loss=0.0):
    n1 = order
    n2 = order
    if kind == "star":
        pn, al = star_topology(n1, n2)
        N = n1 + n2 + 1
        common = 3
        ch1 = list(range(4, 4 + n1))
        ch2 = list(range(4 + n1, 4 + n1 + n2))
        freqs = {common: 0.0}
        for k, nde in enumerate(ch1):
            freqs[nde] = 1.4 + 0.12 * k
        for k, nde in enumerate(ch2):
            freqs[nde] = -(1.4 + 0.12 * k)
    else:
        pn, al = parallel_topology(n1, n2)
        N = n1 + n2
        ch1 = list(range(3, 3 + n1))
        ch2 = list(range(3 + n1, 3 + n1 + n2))
        for k, nde in enumerate(ch1):
            freqs[nde] = 1.4 + 0.12 * k
        for k, nde in enumerate(ch2):
            freqs[nde] = -(1.4 + 0.12 * k)
    n2m = N + 3
    M = np.zeros((n2m, n2m), complex)
    for nde, f in freqs.items():
        M[nde, nde] = 1j * 0.0 + 1.0 * f   # real diagonal = resonator frequency
    # port couplings
    for p in (0, 1, 2):
        for q in pn[p]:
            M[p, q] = M[q, p] = 0.9
    # resonator-resonator couplings (chain + junction cross)
    for (i, j) in al:
        M[i, j] = M[j, i] = 0.8
    if loss:
        for k in range(3, n2m):
            M[k, k] -= 1j * loss
    return M, n1, n2, pn, al


def count_tz(om, s):
    """count deep nulls in |s| (transmission zeros)."""
    nulls = 0
    s = np.abs(s)
    for k in range(1, len(s) - 1):
        if s[k] < 0.05 and s[k] <= s[k - 1] and s[k] <= s[k + 1]:
            # group
            if nulls == 0 or om[k] - om[last] > 0.2:
                nulls += 1
                last = k
    return nulls


def run(kind, order, loss):
    M, n1, n2, pn, al = build_canonical(kind, order, loss)
    N = M.shape[0] - 3
    om = np.linspace(-3, 3, 601)
    S = cm_response_3p(M, om)
    nz12 = count_tz(om, S[:, 1, 0])
    nz13 = count_tz(om, S[:, 2, 0])
    nz23 = count_tz(om, S[:, 2, 1])
    print(f"\n### {kind} order={order} loss={loss}: nz=({nz12},{nz13},{nz23})")
    w, t = topology_residual(M, pn, al)
    print("  target topo residual:", w, t)
    Y = s3_to_y3(S)
    s = 1j * om
    poles, res, const, info = mvf3_fit(s, Y, N, (nz13, nz12, nz23), iters=40)
    Mtr = transversal_3p(poles, res, const)
    S2 = cm_response_3p(Mtr, om)
    print("  mvf compactness:", info["compactness"], " rms_s:",
          np.sqrt(np.mean(np.abs(S2 - S) ** 2)))
    # rotate
    seq = order_nodes_by_frequency(Mtr)
    if kind == "star":
        common = seq[n1]
        perm_res = [common] + seq[:n1] + seq[n1 + 1:]
    else:
        perm_res = seq
    Mord = reorder(Mtr, perm_res)
    Mnew, tinfo = transversal_to_topology(Mord, pn, al)
    print("  topo rotate worst:", tinfo["worst"], "rms:", tinfo["rms"])
    A = sign_canonical(Mnew)
    B = sign_canonical(M)
    print("  recovered vs target worst:", np.max(np.abs(A - B)))


for kind in ("star", "parallel"):
    for loss in (0.0, 0.002):
        run(kind, 5, loss)
