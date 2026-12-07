import numpy as np

from filtersyn.generalized import synthesize_general, cm_response
from filtersyn.diplexer import (synthesize_diplexer, diplexer_response,
                                _global_omega, merge_parallel, _shift_matrix)


def _diplex(center1=2.0e9, fbw1=0.05, center2=2.3e9, fbw2=0.05,
            order=4, topology="parallel", match_junction=False):
    # match_junction=False (naive merge) by default so the STRUCTURAL tests stay
    # fast; the matched-quality path has its own dedicated test below.
    s1 = synthesize_general(order, 23.0, [])
    s2 = synthesize_general(order, 23.0, [])
    return synthesize_diplexer(s1, s2, center1, fbw1, center2, fbw2,
                               topology=topology, n_sweep=201,
                               match_junction=match_junction)


def test_parallel_transmission_matches_single():
    """At a channel's passband centre the common->channel transmission must
    equal that channel's own single-filter S21 (the other channel is in its
    stopband)."""
    res = _diplex(topology="parallel")
    s1 = synthesize_general(4, 23.0, [])
    S = diplexer_response(res["matrix"], res["omega_nodes"], res["ports"])
    f = res["freq"]
    i = int(np.argmin(np.abs(f - 2.0e9)))   # ch1 passband centre
    s_single = s1.response(0.0)[1]          # S21 at its own passband centre
    assert abs(abs(S[i, 1, 0]) - abs(s_single)) < 2e-2


def test_parallel_isolation():
    """At ch1 centre, ch2 is far in its stopband -> ch1out<-ch2out isolation
    must be high (small off-diagonal term)."""
    res = _diplex(topology="parallel")
    S = diplexer_response(res["matrix"], res["omega_nodes"], res["ports"])
    f = res["freq"]
    i = int(np.argmin(np.abs(f - 2.0e9)))   # ch1 passband centre
    iso = abs(S[i, 1, 2])                    # ch1out <- ch2out
    assert iso < 0.2                          # > ~14 dB


def test_common_cavity_valid_diplexer():
    """The common-cavity topology yields a valid real, symmetric 3-port
    coupling matrix with one extra shared-resonator node and computable
    S-parameters. Full cavity tuning toward a diplexer isolation goal is a
    later step; this verifies the scaffold is sound."""
    s1 = synthesize_general(4, 23.0, [])
    s2 = synthesize_general(4, 23.0, [])
    n1, n2 = s1.matrix.shape[0], s2.matrix.shape[0]
    res = synthesize_diplexer(s1, s2, 2.00e9, 0.05, 2.30e9, 0.05,
                               topology="common_cavity")
    M, ports = res["matrix"], res["ports"]
    assert np.allclose(M, M.T)
    assert np.isrealobj(M)
    # parallel merge is n1+n2-1; the common cavity adds one node
    assert M.shape[0] == n1 + n2
    assert len(ports) == 3 and ports[0] == 0
    # S-parameters computable and finite across the sweep
    S = diplexer_response(M, res["omega_nodes"], ports)
    assert np.all(np.isfinite(S))


def test_response_convention_matches_cm_response():
    """Degenerate 2-port case must reproduce cm_response exactly."""
    s = synthesize_general(4, 23.0, [])
    M = s.matrix
    w = np.linspace(-2, 2, 50)
    ports = [0, M.shape[0] - 1]
    S = diplexer_response(M, w, ports)
    s11, s21 = cm_response(M, w)
    assert np.allclose(S[:, 0, 0], s11, atol=1e-12)
    assert np.allclose(S[:, 1, 0], s21, atol=1e-12)


def test_shift_matrix_resonates_at_new_reference():
    """After shifting, a channel's resonators tune to the new reference."""
    s = synthesize_general(4, 23.0, [])
    m = _shift_matrix(s.matrix, 2.79)         # shift so resonance at Omega=2.79
    # the first resonator diagonal should now be 2.79
    assert abs(m[1, 1] - 2.79) < 1e-9


def test_merge_parallel_ports():
    s1 = synthesize_general(4, 23.0, [])
    s2 = synthesize_general(5, 23.0, [])
    m1 = _shift_matrix(s1.matrix, 1.0)
    m2 = _shift_matrix(s2.matrix, -1.0)
    M, ports = merge_parallel(m1, m2)
    # 3 ports: common, ch1 out, ch2 out
    assert len(ports) == 3
    assert ports[0] == 0
    # matrix dimension = (n1-1) + n2  (shared node 0)
    assert M.shape[0] == m1.shape[0] + m2.shape[0] - 1
    # symmetric and real
    assert np.allclose(M, M.T)


def test_single_inverse_framework():
    """The literature framework the user described: the whole diplexer is ONE
    (n1+n2-1) coupling matrix, and EVERY S-parameter comes from a SINGLE
    inverse of A = G + j*Omega*C + j*M - including

        S31 (common port -> Rx) = 2 * Ainv[common, Rx]

    This test recomputes the 3-port S-parameters straight from that one
    inverse (no per-port shortcut) and checks they match diplexer_response.
    Port convention: 1=common, 2=Tx, 3=Rx (the user's numbering)."""
    res = _diplex(topology="parallel")
    M, ports = res["matrix"], res["ports"]
    omn = res["omega_nodes"]                     # (n_nodes, m) per-node axes
    n = M.shape[0]
    common, tx, rx = ports                       # user ports 1, 2, 3
    g = np.zeros((n, n))
    for p in ports:
        g[p, p] = 1.0
    c = np.eye(n)
    for p in ports:
        c[p, p] = 0.0                            # ports carry C=0
    S = diplexer_response(M, omn, ports)
    for k in (0, omn.shape[1] // 2, omn.shape[1] - 1):
        a = g + 1j * np.diag(omn[:, k]) @ c + 1j * M
        ainv = np.linalg.inv(a)
        # S11 = -1 + 2*Ainv[cc];  off-diagonal S_ij = 2*Ainv[j,i]
        assert abs(S[k, 0, 0] - (-1 + 2 * ainv[common, common])) < 1e-12
        assert abs(S[k, 1, 0] - 2 * ainv[common, tx]) < 1e-12   # S21
        assert abs(S[k, 2, 0] - 2 * ainv[common, rx]) < 1e-12   # S31
        assert abs(S[k, 2, 1] - 2 * ainv[tx, rx]) < 1e-12       # S23


def test_matched_common_port_and_isolation():
    """The delivered parallel diplexer must be MATCHED at the common port.

    The transmission-fit joint synthesis (fit |S21|->T21, |S31|->T31, let
    unitarity deliver the match) with the Tx-first<->Rx-first cross coupling
    must reach a real common-port return loss (well above the naive merge's
    ~12-14 dB) while keeping the channels isolated and the matrix real/symmetric.
    """
    s1 = synthesize_general(5, 22.0, [2.60, 2.95])
    s2 = synthesize_general(5, 22.0, [-2.30, -2.70])
    args = dict(topology="parallel", n_sweep=401)
    res = synthesize_diplexer(s1, s2, 2.074e9, 0.0723, 2.374e9, 0.0632,
                              match_junction=True, **args)
    naive = synthesize_diplexer(s1, s2, 2.074e9, 0.0723, 2.374e9, 0.0632,
                                match_junction=False, **args)
    M, ports = res["matrix"], res["ports"]
    assert np.allclose(M, M.T) and np.isrealobj(M)
    # the cross-coupling between the two first resonators must be present
    a, b = 1, ports[1] + 1
    assert abs(naive["matrix"][a, b]) < 1e-12      # naive merge: none
    assert abs(M[a, b]) > 1e-6                     # matched: cross-coupled

    f = res["freq"]
    S = diplexer_response(M, res["omega_nodes"], ports)
    Sn = diplexer_response(naive["matrix"], naive["omega_nodes"],
                           naive["ports"])
    for lo, hi, which in ((2.0e9, 2.15e9, 1), (2.3e9, 2.45e9, 2)):
        m = (f >= lo) & (f <= hi)
        rl = (-20 * np.log10(np.maximum(np.abs(S[m, 0, 0]), 1e-300))).min()
        rl_n = (-20 * np.log10(np.maximum(np.abs(Sn[m, 0, 0]), 1e-300))).min()
        assert rl >= 15.0, f"common-port RL only {rl:.1f} dB (naive {rl_n:.1f})"
        assert rl > rl_n + 3.0, "matched synthesis must beat the naive merge"
        # each channel still transmits to its own port across the WHOLE passband
        # (lossless matrix -> |S21| ~ 1 -> 20log|S21| ~ 0 dB; check the worst
        # in-band point stays within the passband ripple)
        il_worst = (20 * np.log10(np.maximum(np.abs(S[m, which, 0]), 1e-300))).min()
        assert il_worst > -1.5, f"passband transmission dips to {il_worst:.2f} dB"
    iso = min((-20 * np.log10(np.maximum(np.abs(S[(f >= lo) & (f <= hi), 2, 1]),
                                        1e-300))).min()
              for lo, hi in ((2.0e9, 2.15e9), (2.3e9, 2.45e9)))
    assert iso >= 40.0, f"channel isolation only {iso:.1f} dB"
