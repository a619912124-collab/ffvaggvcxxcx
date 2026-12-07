import numpy as np
from filtersyn.diplexer import synthesize_diplexer
from filtersyn.generalized import synthesize_general

order = 5
s1 = synthesize_general(order, 22.0)
s2 = synthesize_general(order, 22.0)
for topo in ("common_cavity", "parallel"):
    r = synthesize_diplexer(
        s1, s2, 2.52e9, 0.09 / 2.52, 2.67e9, 0.09 / 2.67, topology=topo)
    M = np.asarray(r["matrix"], complex)
    print(f"=== {topo} ===")
    print("ports:", r.get("ports"))
    print("shape:", M.shape)
    print("f_ref:", r.get("f_ref"), "delta:", r.get("delta"))
    diag = np.round(np.diag(M).real, 4)
    print("diag (real):", diag)
    print("diag (imag):", np.round(np.diag(M).imag, 5))
    off = []
    n = M.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            if abs(M[i, j]) > 1e-9:
                off.append((i, j, round(M[i, j].real, 4),
                            round(M[i, j].imag, 4)))
    print("nonzero off-diag count:", len(off))
    for o in off[:40]:
        print("  ", o)
    print()
