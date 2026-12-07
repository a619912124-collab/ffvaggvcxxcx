"""Diagnose deembed: given Sraw = S * exp(j*(phi_p+phi_q)) with phi_p = theta+tau*om,
find a method that recovers phi_p per port so deembed can restore S21 phase."""
import numpy as np
import sys
sys.path.insert(0, ".")
from filtersyn.diplexer import synthesize_diplexer
from filtersyn.generalized import synthesize_general
from filtersyn.hfss.diplexer_pe import cm_response_3p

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
    else:
        perm = ([ports[0], ports[1], ports[2]] + list(range(1, ports[1]))
               + list(range(ports[1] + 1, ports[2])))
    M = M[np.ix_(perm, perm)]
    if loss:
        for i in range(3, M.shape[0]):
            M[i, i] -= 1j * loss
    return M

M = make_target("star", 3, loss=0.001)
om = np.linspace(-3, 3, 301)
S = cm_response_3p(M, om)
theta = np.array([0.35, -0.2, 0.5])
tau = np.array([0.08, -0.05, 0.11])
phi = theta[None, :] + om[:, None] * tau[None, :]
Sraw = np.empty_like(S)
for p in range(3):
    for q in range(3):
        Sraw[:, p, q] = S[:, p, q] * np.exp(1j * (phi[:, p] + phi[:, q]))

print("true 2*theta:", 2*theta, " 2*tau:", 2*tau)

# Method A: linear fit of unwrapped reflection phase
for p in range(3):
    ph = np.unwrap(np.angle(Sraw[:, p, p]))
    A = np.vstack([np.ones_like(om), om]).T
    coef, *_ = np.linalg.lstsq(A, ph, rcond=None)
    print(f"port {p} linear fit: const={coef[0]:.4f} (true 2th={2*theta[p]:.4f}) "
          f"slope={coef[1]:.4f} (true 2tau={2*tau[p]:.4f})")

# Network intrinsic reflection phase variation (to see if it's small)
print("\nNetwork reflection phase (unwrapped) range per port:")
for p in range(3):
    phn = np.unwrap(np.angle(S[:, p, p]))
    print(f"  port {p}: span={phn.max()-phn.min():.4f} rad")

# Method B: use transmission phase sums
# angle(Sraw[p,q]) = angle(S[p,q]) + phi_p + phi_q
# Three pairs -> solve for phi_0,phi_1,phi_2 up to constant; need reference.
# Take phi from reflection linear fit (slope+const) then adjust by mean.
ph_est = np.zeros((om.size, 3))
for p in range(3):
    ph = np.unwrap(np.angle(Sraw[:, p, p]))
    A = np.vstack([np.ones_like(om), om]).T
    coef, *_ = np.linalg.lstsq(A, ph, rcond=None)
    ph_est[:, p] = coef[0] + coef[1]*om
# Now check: for transmission, predicted S21 loading = ph_est[:,1]+ph_est[:,0]; remove it
S21_recovered = Sraw[:, 1, 0] * np.exp(-1j*(ph_est[:, 1] + ph_est[:, 0]))
err = np.max(np.abs(np.angle(S21_recovered) - np.angle(S[:, 1, 0])))
print(f"\nMethod A -> S21 phase err: {err:.4f}")
