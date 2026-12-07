import numpy as np
from filtersyn.diplexer import synthesize_diplexer
from filtersyn.generalized import synthesize_general
from filtersyn.hfss.diplexer_pe import (
    cm_response_3p, diplexer_extract, sign_canonical,
    order_nodes_by_frequency, star_topology, parallel_topology,
    transversal_to_topology, transversal_3p, mvf3_fit, s3_to_y3,
    topology_residual)

order = 5
s1 = synthesize_general(order, 22.0)
s2 = synthesize_general(order, 22.0)
topo = "parallel"
r = synthesize_diplexer(s1, s2, 2.52e9, 0.09/2.52, 2.67e9, 0.09/2.67, topology="parallel")
M = np.asarray(r["matrix"], complex)
ports = r["ports"]
n = M.shape[0]
perm = ([ports[0], ports[1], ports[2]]
        + list(range(1, ports[1]))
        + list(range(ports[1] + 1, ports[2])))
Mp = M[np.ix_(perm, perm)]
n1 = ports[1] - 1
n2 = ports[2] - ports[1] - 1
print("n1,n2 =", n1, n2)
print("target diag(real):", np.round(np.diag(Mp).real, 4))

N = Mp.shape[0] - 3
om = np.linspace(-3, 3, 351)
S = cm_response_3p(Mp, om)
nz = (n2, n1, 0)
out = diplexer_extract(2.595e9 + 4.5037e7*om, S, N, nz, 2.595e9, 2*4.5037e7,
                      deembed=False, topology={"kind":"parallel","n1":n1,"n2":n2},
                      omega=om)
print("\nMVF compactness:", out["mvf"]["compactness"])
print("MVF resid:", out["mvf"]["resid"])
print("topology info:", out.get("topology"))
print("rms_s:", out["rms_s"])

A = sign_canonical(out["matrix"])
B = sign_canonical(Mp)
print("\nmatrix diff worst:", np.max(np.abs(A-B)))
print("\nTarget (canonical) matrix real:")
print(np.round(B.real, 3))
print("\nExtracted matrix real:")
print(np.round(A.real, 3))

# Check topology residual of target under parallel_topology
pn, al = parallel_topology(n1, n2)
w, t = topology_residual(Mp, pn, al)
print("\nTarget topology residual:", w, t)
