"""Diplexer (2-channel multiplexer) coupling-matrix synthesis.

Two single-band filters share one common (antenna) port. Both supported
topologies share the same scaffold: the two pre-synthesised channel
matrices are shifted onto a *common* frequency reference and then merged.

* "parallel"     -- ideal manifold / star junction: the common port couples
  directly (in parallel) to the first resonator of each channel. Built by
  simply sharing node 0 of the two single-filter (N+2) matrices.

* "common_cavity" -- a shared resonator (common cavity) sits between the
  common port and the two channels. The ideal junction is realised as a
  physical resonator via an extracted-pole transformation: we optimise the
  common-cavity couplings so the 3-port response matches the ideal-parallel
  target (same response, physically realisable form).

Key point: the two channels usually have different centre frequencies, so
each (N+2) matrix -- originally normalised to its own f0/FBW -- must first
be re-referenced to one global (f_ref, delta) before merging. We assume the
two channels share (approximately) the same fractional bandwidth so a single
global delta applies (standard for Tx/Rx diplexers).
"""
from __future__ import annotations

import numpy as np

from .generalized import cm_response, _lm


# ---------------------------------------------------------------------------
# frequency reference helpers
# ---------------------------------------------------------------------------
def _global_omega(freq_hz, f_ref, delta):
    """Map absolute frequency (Hz) to the global normalised frequency Omega."""
    return (np.asarray(freq_hz, float) - f_ref) / delta


def _channel_omega(freq_hz, f0, fbw):
    """Physical frequency (Hz) -> a channel's own normalised lowpass axis.

    The exact geometric mapping (f/f0 - f0/f)/fbw - the true inverse of the
    channel's bandpass transformation.  The old global-linear axis matched
    this only to first order at the band centre, which bent band edges and
    visibly shifted finite transmission zeros."""
    f = np.asarray(freq_hz, float)
    return (f / f0 - f0 / f) / fbw


def build_node_axes(freq_hz, f_ref, delta, blocks, n_nodes):
    """(n_nodes, m) per-node normalised frequency for diplexer_response.

    blocks: iterable of (node_index_array, f0, fbw).  Nodes covered by a
    block evaluate on that channel's geometric axis; all other nodes (ports
    carry C=0 so their value is irrelevant, and the common-cavity node by
    convention) stay on the global linear axis."""
    freq_hz = np.asarray(freq_hz, float)
    w = np.tile(_global_omega(freq_hz, f_ref, delta), (n_nodes, 1))
    for nodes, f0, fbw in blocks:
        w[np.asarray(nodes, int)] = _channel_omega(freq_hz, f0, fbw)
    return w


def _shift_matrix(m, d):
    """Shift a channel (N+2) matrix to a new reference.

    Resonator diagonal (nodes 1..n-2) gets +d so that the resonators tuned
    to the original f0 now resonate at the new reference f_ref. Port nodes
    (0 and n-1) are untouched because they carry no C term.
    """
    m = np.array(m, float)
    n = m.shape[0]
    for i in range(1, n - 1):
        m[i, i] += d
    return m


# ---------------------------------------------------------------------------
# matrix merge (parallel / star junction)
# ---------------------------------------------------------------------------
def merge_parallel(m1, m2):
    """Merge two (N+2) channel matrices sharing the common (source) node 0.

    m1 occupies overall rows/cols [0 .. n1-1]; m2 node 0 maps to overall 0
    and m2 nodes 1..n2-1 map to overall [n1 .. n1+n2-2]. The common port
    therefore couples directly to the first resonator of *both* channels.

    Returns the assembled (n1+n2-1) coupling matrix and the 3 port indices
    [common_port, ch1_output, ch2_output].
    """
    m1 = np.asarray(m1, float)
    m2 = np.asarray(m2, float)
    n1, n2 = m1.shape[0], m2.shape[0]
    n = n1 + n2 - 1
    M = np.zeros((n, n))
    M[:n1, :n1] = m1
    M[0, n1:] = m2[0, 1:]
    M[n1:, 0] = m2[1:, 0]
    M[n1:, n1:] = m2[1:, 1:]
    ports = [0, n1 - 1, n - 1]
    return M, ports


# ---------------------------------------------------------------------------
# multi-port response (K-port generalisation of cm_response)
# ---------------------------------------------------------------------------
def diplexer_response(M, omega, port_indices, delta=0.0):
    """K-port S-parameters, following the exact cm_response convention.

    Diagonal S[p,p] = -1 + 2*Ainv[p,p]; off-diagonal S[i,j] = 2*Ainv[p_j,p_i]
    (i = output port, j = input port), matching cm_response's
    S11 = -1+2*Ainv[0,0] and S21 = 2*Ainv[-1,0].

    `delta` adds uniform resonator loss (the lossless polynomial evaluated at
    s = delta + j*Omega): the per-resonator diagonal of C gets +delta, ports
    (C=0) are untouched, so only the tank nodes lose energy.
    """
    M = np.asarray(M, float)
    omega = np.atleast_1d(np.asarray(omega, dtype=float))
    n = M.shape[0]
    g = np.zeros((n, n))
    for p in port_indices:
        g[p, p] = 1.0
    # C convention matches cm_response: resonator nodes carry C=1, PORT nodes
    # carry C=0 (so the terminal nodes contribute no j*omega*C term).
    c = np.eye(n)
    for p in port_indices:
        c[p, p] = 0.0
    K = len(port_indices)
    m = omega.shape[-1]
    # 批量求逆：一次性对全部频点做 (m,n,n) 逆，而不是在 Python 循环里逐个调
    # np.linalg.inv。少一次 OpenBLAS 调用就少一分本机 OpenBLAS 堆损坏 Heisenbug
    # 的触发窗口（实测逐点调用在重负载下会偶发把 S 这种解释器对象踩坏）。
    w = np.asarray(omega)
    if w.ndim == 1:
        wc = (w - 1j * delta)[:, None, None]          # uniform axis
    else:                        # (n_nodes, m): per-node exact frequency axes
        wc = (w - 1j * delta).T[:, :, None]
    A = g[None, :, :] + 1j * wc * c[None, :, :] + 1j * M[None, :, :]
    Ainv = np.linalg.inv(A)
    S = np.empty((m, K, K), dtype=complex)
    for i, pi in enumerate(port_indices):
        for j, pj in enumerate(port_indices):
            if i == j:
                S[:, i, j] = -1.0 + 2.0 * Ainv[:, pi, pi]
            else:
                S[:, i, j] = 2.0 * Ainv[:, pj, pi]
    return S


# ---------------------------------------------------------------------------
# joint diplexer synthesis (both channels + junction, one optimisation)
# ---------------------------------------------------------------------------
def _two_port_s21(m, omega):
    """|S21| of a single (N+2) channel matrix (ports 0 and n-1) over omega."""
    n = m.shape[0]
    S = diplexer_response(m, omega, [0, n - 1])
    return np.abs(S[:, 1, 0])


def _band_weight(omega, f, bands, floor=0.10):
    """1.0 inside each passband, `floor` elsewhere."""
    w = np.full_like(omega, floor, dtype=float)
    if f is None or bands is None:
        return np.ones_like(omega)
    for lo, hi in bands:
        w[(f >= lo) & (f <= hi)] = 1.0
    return w


def joint_synthesize(m1, m2, omega, f=None, bands=None, n_free=7,
                     iters=150, grid=240, seed=0, free_all_freqs=False,
                     free_internal=False, w_stop=0.5, agg=1.0, n_seeds=6,
                     objective="trans", target_mode="raw", max_starts=30,
                     axes=None):
    """Jointly synthesise the diplexer matrix against the diplexer S-specs.

    The literature does NOT merge two independently-synthesised filters and
    expect a matched common port: the off-resonance channel is a reactive load
    the on-resonance channel cannot compensate, so the whole network has to be
    fitted at once.  This routine frees a physically-meaningful set of
    couplings of the single merged matrix and fits the diplexer conditions

        S11 -> 0  over both passbands     (common port matched)
        S23 -> 0  over the whole sweep    (channels isolated)

    by Levenberg-Marquardt.  For a lossless 3-port these two together imply
    |S21| = 1 in the Tx passband and |S31| = 1 in the Rx passband (unitarity),
    so the transmissions and the isolation fall out of the match condition.

    Free couplings (n_free selects how many are released):
        0 : common->Tx first resonator
        1 : common->Rx first resonator
        2 : Tx first <-> Rx first  (junction cross-coupling)
        3 : Tx output port coupling   (Tx external Q)
        4 : Rx output port coupling   (Rx external Q)
        5 : Tx first-resonator self-coupling (Tx1 frequency)
        6 : Rx first-resonator self-coupling (Rx1 frequency)
    With free_all_freqs=True every resonator self-coupling (all pole
    frequencies) is additionally released, giving the optimiser enough
    freedom to actually reach a matched common port.

    NOTE the topology already contains the Tx-first <-> Rx-first cross
    coupling, which is what makes a matched, lossless diplexer possible at
    all (a bare parallel merge of two independent filters provably cannot be
    both lossless and matched - see the module docstring).

    Returns (M, info) with the fitted matrix and the solved parameters.
    """
    M_par, ports = merge_parallel(m1, m2)
    N = M_par.shape[0]
    a = 1                             # Tx first resonator
    b = ports[1] + 1                  # Rx first resonator
    p_tx, p_rx = ports[1], ports[2]   # Tx / Rx output ports

    # index of each releasable coupling
    idx = [(0, a), (0, b), (a, b),
           (p_tx, p_tx - 1), (p_rx, p_rx - 1), (a, a), (b, b)]
    idx = idx[:max(3, min(7, n_free))]
    if free_all_freqs:
        for k in range(1, N):
            if k in (p_tx, p_rx):     # port nodes carry no self-coupling
                continue
            if (k, k) not in idx:
                idx.append((k, k))
    if free_internal:
        # intra-channel resonator couplings (the chain couplings that set the
        # passband shape / ripple) - needed because a diplexer's channels are
        # NOT the standalone Chebyshev filters once the junction is present
        seen = set(idx)
        for k in range(1, p_tx):
            for l in range(k + 1, p_tx):
                if (k, l) not in seen:
                    idx.append((k, l)); seen.add((k, l))
        for k in range(b, p_rx):
            for l in range(k + 1, p_rx):
                if (k, l) not in seen:
                    idx.append((k, l)); seen.add((k, l))
    p0 = [M_par[i, j] for i, j in idx]

    # subsample the fit grid
    step = max(1, omega.size // max(8, grid))
    om = omega[::step]
    if om.size < 8:
        step = 1
        om = omega
    # optional exact per-node axes: (ch1 axis, ch2 axis, (n,m) node array),
    # all on the same physical grid as `omega`
    om1 = om2 = om_nodes = None
    if axes is not None:
        om1, om2, om_nodes = axes
        if step > 1:
            om1 = om1[::step]
            om2 = om2[::step]
            om_nodes = om_nodes[:, ::step]
    # band weight: 1 inside a passband, small outside
    w = _band_weight(om, (f[::step] if (f is not None and f.size == omega.size)
                          else f), bands, floor=0.10)
    # passband mask (1 inside a passband) and its complement for the stopband
    pb = (w >= 0.999).astype(float)
    st = 1.0 - pb

    def build(p):
        M = np.array(M_par, float)
        for (i, j), v in zip(idx, p):
            M[i, j] = M[j, i] = v
        return M

    # ---- target responses --------------------------------------------
    # f1/f2 = the two channels' own Chebyshev |S21| bandpasses.
    #   "raw"        : fit the network to f1, f2 directly. The match is then
    #                  limited by the passband RIPPLE (f1 dipping below 1 turns
    #                  straight into |S11|^2 = 1 - f1^2 - f2^2), ~19 dB.
    #   "complement" : the ANALYTIC diplexer construction. Normalise by the
    #                  power sum  A = 1/sqrt(f1^2+f2^2), so the targets obey
    #                      |T21|^2 + |T31|^2 = 1   EXACTLY.
    #                  The common port then supplies the "missing" power that
    #                  would otherwise leak into S11, which FILLS IN the passband
    #                  ripple (f1 -> 0.9 gives T21 -> 0.9/sqrt(0.81+f2^2) ~ 1).
    #                  A lossless network that realises these targets therefore
    #                  has S11 = 0 by unitarity. This is the core of the classic
    #                  Cameron power-complement diplexer synthesis.
    f1 = _two_port_s21(m1, om if om1 is None else om1)
    f2 = _two_port_s21(m2, om if om2 is None else om2)
    if target_mode == "complement":
        den = np.maximum(np.sqrt(f1 * f1 + f2 * f2), 1e-12)
        t21, t31 = f1 / den, f2 / den
    else:
        t21, t31 = f1, f2
    # emphasise the passbands (where the match matters) but keep some pull
    # everywhere (drives cross-band rejection / isolation)
    w = 1.0 + 2.0 * pb                                # pb in {0,1}

    def resid(p):
        try:
            S = diplexer_response(build(p), om_nodes if om_nodes is not None else om,
                                  ports)
            if objective == "trans":
                r = np.concatenate([w * (np.abs(S[:, 1, 0]) - t21),
                                    w * (np.abs(S[:, 2, 0]) - t31)])
            else:
                s11 = np.abs(S[:, 0, 0])
                r = np.concatenate([
                    w * s11 ** agg,                    # S11 -> 0 in passbands
                    w_stop * st * (s11 - 1.0) ** agg,  # S11 -> 1 in stopband
                    2.0 * np.abs(S[:, 2, 1]) ** agg])  # S23 -> 0
        except np.linalg.LinAlgError:
            r = None
        if r is None or not np.all(np.isfinite(r)):
            # a singular / ill-conditioned trial matrix must not poison the
            # LM with inf/nan -> hand back a large finite penalty instead
            r = np.full(2 * om.size, 1e3)
        return r

    # multistart: perturb the free couplings around the Chebyshev allocation
    rng = np.random.default_rng(seed)
    starts = [list(p0)]

    def add_cross_seeds():
        kx = idx.index((a, b))
        for x in (0.0, 0.2, -0.2, 0.5, -0.5):
            q = list(p0); q[kx] = x; starts.append(q)

    for k, (i, j) in enumerate(idx):
        if (i, j) == (a, b):        # junction cross-coupling: start near 0
            add_cross_seeds()
            continue
        if i == j:                  # self-coupling = pole frequency: ADDITIVE
            for x in (0.0, 0.3, -0.3, 0.7, -0.7):
                q = list(p0); q[k] = p0[k] + x; starts.append(q)
            continue
        for s in (0.7, 1.0, 1.3):   # real coupling: multiplicative
            q = list(p0); q[k] = p0[k] * s; starts.append(q)

    # a handful of random restarts to escape the Chebyshev basin
    for _ in range(12):
        q = []
        for k in range(len(idx)):
            base = p0[k]
            if idx[k] == (a, b):
                q.append(float(rng.normal(0.0, 0.3)))
            elif idx[k][0] == idx[k][1]:          # frequency: additive jitter
                q.append(float(base + rng.normal(0.0, 0.4)))
            else:
                q.append(float(base * rng.uniform(0.6, 1.4)))
        starts.append(q)

    # cap the total work: with many free couplings the per-index perturbations
    # above grow quickly, and thousands of small LM iterations are what
    # stresses this box. Keep the Chebyshev start, the cross-coupling seeds and
    # the random restarts.
    MAX_STARTS = max_starts
    if len(starts) > MAX_STARTS:
        kx = idx.index((a, b))
        cross = [s for s in starts if s[kx] != p0[kx]][:8]
        starts = ([starts[0]] + cross + starts[-14:])[:MAX_STARTS]

    best = None
    for s in starts:
        sol, cost, _it = _lm(resid, np.array(s, float), iters=iters,
                             ftol=1e-14)
        if best is None or cost < best[1]:
            best = (sol, cost)
    M = build(best[0])
    return M, {"ports": ports, "params": best[0], "cost": float(best[1]),
               "free_idx": idx, "n_starts": len(starts)}


def worst_inband_s11(M, ports, omega_nodes, freq, bands):
    """Worst-case passband |S11| (linear) - the TRUE diplexer match metric.

    Selection between optimisation stages must use this, not the LM cost: the
    least-squares cost trades S11 against S23 and says nothing about how the
    WORST passband point is doing.
    """
    S = diplexer_response(M, omega_nodes, ports)
    s11 = np.abs(S[:, 0, 0])
    w = 0.0
    freq = np.asarray(freq)
    for lo, hi in bands:
        m = (freq >= lo) & (freq <= hi)
        if m.any():
            w = max(w, float(s11[m].max()))
    return w


def refine_diplexer(M, ports, omega_nodes, freq, bands, cavity=True,
                    grid=240, grid_polish=480, iters=160, iters_irls=120,
                    iters_polish=150, max_irls=3):
    """Minimax-flavoured refinement of an already-matched diplexer matrix.

    Why this exists: the junction LM minimises the least-squares ||S11||, which
    equalises the MEAN passband match, not the WORST point.  The band-edge
    points - where the two channels' reactive loads fight each other hardest -
    stay visibly worse, so the passband return loss looks far from the target
    RL even though the "fit" converged.  Refinement runs three stages:

      1  LS base   - plain re-fit of junction + chain couplings on a 240-pt
                     grid (recovers what the small interactive budget missed).
      2  IRLS      - re-weight the in-band S11 samples by their current
                     magnitude (alpha = 1: weight_i ~ |S11_i|), which turns the
                     least-squares solve into a minimax solve; the iterates
                     are only ACCEPTED when the true worst-case in-band |S11|
                     improves, and the first rejected round stops the loop.
      3  polish    - dense-grid (480-pt) re-fit from the best iterate.

    Free couplings: the junction (Rc,t1,t2,x for the common cavity, or
    common->both first resonators + cross coupling for the parallel junction)
    plus each channel's chain couplings.  Resonator self-couplings and
    intra-channel cross couplings are deliberately LEFT ALONE - experiments
    show freeing them doubles the runtime and lands in a worse local optimum
    (22-param fit: 15.2 dB vs 19.6 dB for this set on the reference case).

    Returns (M, info) with info["worst_s11"] (linear) and info["stages"].
    """
    M = np.asarray(M, float)
    n = M.shape[0]
    p1, p2 = ports[1], ports[2]
    c = n - 1
    blk1 = list(range(1, p1))
    blk2 = list(range(p1 + 1, p2))
    if cavity:
        idx = [(0, c), (c, blk1[0]), (c, blk2[0]), (c, c)]
    else:
        idx = [(0, blk1[0]), (0, blk2[0]), (blk1[0], blk2[0])]
    idx += [(k, k + 1) for k in blk1[:-1]] + [(k, k + 1) for k in blk2[:-1]]
    idx = list(dict.fromkeys(idx))

    def build(p):
        Mx = M.copy()
        for (i, j), v in zip(idx, p):
            Mx[i, j] = Mx[j, i] = v
        return Mx

    def make_resid(grid_pts, w11):
        step = max(1, omega_nodes.shape[1] // grid_pts)
        om = omega_nodes[:, ::step]
        ff = freq[::step]
        pb = np.zeros(ff.shape, bool)
        for lo, hi in bands:
            pb |= (ff >= lo) & (ff <= hi)
        wiso = np.where(pb, 0.10, 1.0)

        def resid(p):
            try:
                S = diplexer_response(build(p), om, ports)
                r = np.concatenate([w11 * np.abs(S[:, 0, 0]),
                                    wiso * 2.0 * np.abs(S[:, 2, 1])])
            except np.linalg.LinAlgError:
                r = None
            if r is None or not np.all(np.isfinite(r)):
                r = np.full(2 * ff.size, 1e3)
            return r
        return resid, om

    stages = []

    def solve(grid_pts, w11, p0, it):
        resid, om = make_resid(grid_pts, w11)
        sol, cost, _used = _lm(resid, p0, iters=it, ftol=1e-14)
        return sol, om

    p = np.array([M[i, j] for i, j in idx], float)
    step = max(1, omega_nodes.shape[1] // grid)
    ff = freq[::step]
    pb = np.zeros(ff.shape, bool)
    for lo, hi in bands:
        pb |= (ff >= lo) & (ff <= hi)
    # stage 1: plain LS
    p, _om = solve(grid, np.where(pb, 1.0, 0.1), p, iters)
    w_best = worst_inband_s11(build(p), ports, omega_nodes, freq, bands)
    stages.append(("ls", w_best))
    # stage 2: IRLS (accept only true worst-case improvements)
    for _ in range(max_irls):
        S = diplexer_response(build(p), _om, ports)
        s11 = np.abs(S[:, 0, 0])
        e = np.where(pb, np.maximum(s11, 1e-4), 0.0)
        w11 = np.where(pb, e / max(e[pb].mean(), 1e-12), 0.1)
        sol, _om2 = solve(grid, w11, p, iters_irls)
        w = worst_inband_s11(build(sol), ports, omega_nodes, freq, bands)
        if w < w_best * 0.999:          # accept real improvements only
            w_best, p = w, sol
            stages.append(("irls", w))
        else:
            stages.append(("irls-reject", w))
            break
    # stage 3: dense-grid polish from the best iterate
    step3 = max(1, omega_nodes.shape[1] // grid_polish)
    ff3 = freq[::step3]
    pb3 = np.zeros(ff3.shape, bool)
    for lo, hi in bands:
        pb3 |= (ff3 >= lo) & (ff3 <= hi)
    sol, _om3 = solve(grid_polish, np.where(pb3, 1.0, 0.1), p, iters_polish)
    w = worst_inband_s11(build(sol), ports, omega_nodes, freq, bands)
    if w < w_best * 0.999:
        w_best, p = w, sol
        stages.append(("polish", w))
    else:
        stages.append(("polish-reject", w))
    return build(p), {"worst_s11": w_best, "stages": stages,
                      "free_idx": idx}


def _worst_band_match(M, om, f, ports, bands):
    """(worst passband |S11|, worst passband |S23|) - the TRUE diplexer metrics.

    Selection across seeds must use these worst-case values, not the LM cost:
    the least-squares cost of one run is a poor proxy (the terms trade off), so
    a single run can report a lower cost yet a worse real match.
    """
    S = diplexer_response(M, om, ports)
    s11 = np.abs(S[:, 0, 0])
    s23 = np.abs(S[:, 2, 1])
    w11 = w23 = 0.0
    for lo, hi in (bands or ()):
        m = (f >= lo) & (f <= hi)
        if m.any():
            w11 = max(w11, float(s11[m].max()))
            w23 = max(w23, float(s23[m].max()))
    return w11, w23


def synthesize_matched_diplexer(m1, m2, omega, f, bands, n_seeds=6,
                                iters=90, grid=240, n_free=7,
                                free_all_freqs=True, free_internal=False,
                                seed0=0, **kw):
    """Run the joint synthesis over several seeds and keep the best design.

    The blind LM fit lands on widely varying local optima (the same case has
    produced 8-18 dB common-port return loss across runs).  Each seed is scored
    by the TRUE worst-case passband match and isolation, and the best is kept,
    which makes the delivered diplexer reproducible instead of a lucky draw.
    """
    M_par, ports = merge_parallel(m1, m2)
    best = None
    for si in range(max(1, n_seeds)):
        M, info = joint_synthesize(m1, m2, omega, f=f, bands=bands,
                                   n_free=n_free, iters=iters, grid=grid,
                                   seed=seed0 + si, free_all_freqs=free_all_freqs,
                                   free_internal=free_internal, **kw)
        w11, w23 = _worst_band_match(M, omega, f, ports, bands)
        # rank: match first, then isolation
        rank = (round(w11, 4), round(w23, 4))
        if best is None or rank < best[0]:
            best = (rank, M, info, w11, w23)
    rank, M, info, w11, w23 = best
    info = dict(info)
    info["worst_s11"] = w11
    info["worst_s23"] = w23
    return M, info


# ---------------------------------------------------------------------------
# common-cavity topology (extracted-pole realisation of the ideal junction)
# ---------------------------------------------------------------------------
def merge_common_cavity(M_par, ports, d1=None, d2=None):
    """Insert a shared resonator (common cavity) between the common port and
    the two channels, preserving the parallel-junction topology scaffold.

    The common port (node 0) couples directly to F1's first resonator (a)
    and F2's first resonator (b). We insert a new *resonator* node c (NOT a
    port) that the common port couples to, which in turn couples to a and b:

        common(0) --Rc--> c --t1--> a , c --t2--> b , c has self-coupling x

    NOTE: a single fixed-coupling / self-coupling common cavity cannot make
    both (possibly widely separated) passbands fully transparent at once --
    the extra pole and the a-b cross-coupling it creates make the
    common-cavity diplexer a *different* network from the ideal parallel
    junction. It therefore needs its own synthesis aimed at the diplexer
    specifications (isolation, return loss), NOT a match to the parallel
    junction. This function supplies the correct TOPOLOGY plus a
    centre-transparent initial allocation (Rc*t1 = p1*d1, Rc*t2 = p2*d2 at
    x=0); full cavity tuning toward a specific isolation goal is a later
    step. The parallel junction remains the ready-to-use topology.
    """
    N = M_par.shape[0]
    c = N                       # new common-cavity node index
    a = 1                       # F1 first resonator (overall node 1)
    b = ports[1] + 1            # F2 first resonator (just after m1 block)
    p1 = M_par[0, a]
    p2 = M_par[0, b]
    # first-resonator detuning on the GLOBAL axis; with per-node exact axes
    # the channel matrices are unshifted, so callers pass d1/d2 explicitly
    d1 = M_par[a, a] if d1 is None else float(d1)
    d2 = M_par[b, b] if d2 is None else float(d2)
    # centre-transparent allocation at x=0: Rc*t1 = p1*d1, Rc*t2 = p2*d2
    Rc0 = float(np.hypot(p1 * d1, p2 * d2)) or 1.0
    sol = [Rc0, float(p1 * d1 / Rc0), float(p2 * d2 / Rc0), 0.0]

    Mc = np.zeros((N + 1, N + 1))
    Mc[:N, :N] = M_par
    Mc[0, a] = Mc[a, 0] = 0.0
    Mc[0, b] = Mc[b, 0] = 0.0
    Mc[0, c] = Mc[c, 0] = sol[0]
    Mc[c, a] = Mc[a, c] = sol[1]
    Mc[c, b] = Mc[b, c] = sol[2]
    Mc[c, c] = sol[3]
    return Mc, ports, np.array(sol), 0.0


# ---------------------------------------------------------------------------
# common-cavity junction optimisation (Zhao & Wu 2016 / Cameron §18.5)
# ---------------------------------------------------------------------------
def optimize_common_cavity(Mc, ports, omega, f=None, bands=None,
                           p0=None, iters=120, n_starts=6, axes=None):
    """Fit the four common-cavity degrees of freedom to the diplexer specs.

    The paper model (Zhao & Wu 2016, and the star-junction-with-common-
    resonator diplexer of Cameron §18.5) is exactly this topology: the common
    port couples to a shared RESONANT junction node which couples to the first
    resonator of each channel.  The centre-transparent allocation produced by
    `merge_common_cavity` is only a starting point -- a fixed allocation
    cannot make both passbands transparent at once, so the junction must be
    synthesised against the diplexer conditions (same objective as
    `optimize_junction` for the parallel junction):

        S11 -> 0  over BOTH passbands   (common port matched)
        S23 -> 0  over the whole sweep  (channels isolated)

    by Levenberg-Marquardt over (Rc, t1, t2, x) = (0->c, c->Tx1, c->Rx1,
    c self-coupling).  The channel-internal couplings stay fixed; for a
    lossless 3-port the two conditions above imply the unitary power split
    |S21| = 1 / |S31| = 1 inside each passband.

    Returns (M, params, cost) with params = [Rc, t1, t2, x].
    """
    Mc = np.asarray(Mc, float)
    N = Mc.shape[0]
    c = N - 1                   # common-cavity node (last row/col)
    a = 1                       # Tx first resonator
    b = ports[1] + 1            # Rx first resonator

    # subsample the fit grid (same policy as optimize_junction)
    step = max(1, omega.size // 240)
    om = omega[::step]
    om = om if om.size >= 8 else omega
    omn = None
    if axes is not None:
        omn = axes if step <= 1 else axes[:, ::step]
    if f is None or bands is None:
        w = np.ones_like(om)
    else:
        ff = f[::step] if f.size == omega.size else f
        w = np.full_like(om, 0.10, dtype=float)
        for lo, hi in bands:
            w[(ff >= lo) & (ff <= hi)] = 1.0

    p_init = [float(Mc[0, c]), float(Mc[c, a]), float(Mc[c, b]),
              float(Mc[c, c])]

    def build(p):
        Rc, t1, t2, x = p
        M = np.array(Mc, float)
        M[0, c] = M[c, 0] = Rc
        M[c, a] = M[a, c] = t1
        M[c, b] = M[b, c] = t2
        M[c, c] = x
        return M

    def resid(p):
        try:
            S = diplexer_response(build(p), omn if omn is not None else om,
                                  ports)
            r = np.concatenate([w * np.abs(S[:, 0, 0]),   # S11 -> 0
                                2.0 * np.abs(S[:, 2, 1])])  # S23 -> 0
        except np.linalg.LinAlgError:
            r = None
        if r is None or not np.all(np.isfinite(r)):
            r = np.full(2 * om.size, 1e3)
        return r

    starts = []
    if p0 is not None:
        starts.append([float(v) for v in p0])
    # junction couplings scale together; the cavity self-coupling (pole
    # frequency) is additive around the starting allocation
    for s in (1.0, 0.8, 1.25):
        for x in (p_init[3], p_init[3] + 0.3, p_init[3] - 0.3):
            starts.append([p_init[0] * s, p_init[1] * s, p_init[2] * s, x])
    starts = starts[:max(1, n_starts)]

    best = None
    for s in starts:
        sol, cost, _it = _lm(resid, np.array(s, float), iters=iters,
                             ftol=1e-14)
        if best is None or cost < best[1]:
            best = (sol, cost)
    M = build(best[0])
    return M, best[0], float(best[1])


# ---------------------------------------------------------------------------
# junction cross-coupling (classic coupling-matrix diplexer synthesis)
# ---------------------------------------------------------------------------
def _two_port_s21(m, omega):
    """|S21| of a single (N+2) channel matrix (ports 0 and n-1) over omega."""
    n = m.shape[0]
    S = diplexer_response(m, omega, [0, n - 1])
    return np.abs(S[:, 1, 0])


def optimize_junction(M_par, ports, m1, m2, omega, f=None, bands=None,
                      p0=None, iters=120):
    """Add the channel-to-channel cross-coupling and match the diplexer.

    Sharing the common port (naive parallel) couples node 0 to both channels'
    first resonators but leaves the common port UNMATCHED in each passband,
    because the off-resonance channel presents a reactive load the on-resonance
    channel's match does not account for.  The classic coupling-matrix diplexer
    (Milford / Johannson, and the CST / eModel literature) fixes this with a
    CROSS COUPLING between the two channels' FIRST resonators.  The whole
    diplexer is then ONE (n1+n2-1) matrix and every S-parameter - S11, S21,
    S31(=2*Ainv[common,Rx]), S23 - comes from the same single inverse of
    A = G + j*Omega*C + j*M.

    The three junction degrees of freedom (common->Tx first resonator,
    common->Rx first resonator, Tx-first <-> Rx-first) are fitted by
    Levenberg-Marquardt to the physically correct diplexer conditions:

        S11 -> 0  over BOTH passbands   (common port matched)
        S23 -> 0  over the whole sweep  (the two channels isolated)

    For a lossless 3-port these two together force |S21| = 1 in the Tx passband
    and |S31| = 1 in the Rx passband (unitarity), so the transmissions follow
    automatically and do not have to be over-fitted.

    `bands` = [(lo1,hi1),(lo2,hi2)] in Hz and `f` = f_ref + delta*omega, used
    to weight the S11 term toward the two passbands (S11 is not required to be
    zero in the stopband - there the channels are reflective by design).

    Returns (M, params, cost) where params = [R_s1, R_s2, M_cross].
    """
    N = M_par.shape[0]
    a = 1                       # Tx first resonator (overall node 1)
    b = ports[1] + 1            # Rx first resonator (just after m1 block)

    # subsample the fit grid (sampling is cheap; the LM cost is #points x
    # #iters x #starts, so a moderate grid keeps the interactive latency low
    # without changing the optimum - 241 points still resolves both passbands)
    step = max(1, omega.size // 240)
    om = omega[::step]
    om = om if om.size >= 8 else omega
    if f is None or bands is None:
        w = np.ones_like(om)
    else:
        ff = f[::step] if f.size == omega.size else f
        w = np.full_like(om, 0.10, dtype=float)      # mild in stopband
        for lo, hi in bands:
            w[(ff >= lo) & (ff <= hi)] = 1.0        # hard in passbands

    def build(p):
        R1, R2, X = p
        M = np.array(M_par, float)
        M[0, a] = M[a, 0] = R1
        M[0, b] = M[b, 0] = R2
        M[a, b] = M[b, a] = X
        return M

    def resid(p):
        S = diplexer_response(build(p), om, ports)
        # S11 is the quantity the common port is judged on -> weight it toward
        # the two passbands; S23 (channel isolation) is enforced over the whole
        # sweep as an anchor so the fit does not wander (it kept caseB stable)
        return np.concatenate([w * np.abs(S[:, 0, 0]),      # S11 -> 0
                               2.0 * np.abs(S[:, 2, 1])])    # S23 -> 0

    starts = []
    p1, p2 = M_par[0, a], M_par[0, b]
    for x0 in (0.0, 0.2, -0.2):
        for s in (1.0, 0.8, 1.2):
            starts.append([p1 * s, p2 * s, x0])
    if p0 is not None:
        starts.insert(0, [float(v) for v in p0])

    best = None
    for s in starts:
        sol, cost, _it = _lm(resid, np.array(s, float), iters=iters, ftol=1e-14)
        if best is None or cost < best[1]:
            best = (sol, cost)
    M = build(best[0])
    return M, best[0], float(best[1])


# ---------------------------------------------------------------------------
# high-level entry point
# ---------------------------------------------------------------------------
def synthesize_diplexer(syn1, syn2, center1, fbw1, center2, fbw2,
                        topology="parallel", f_ref=None, fbw_ref=None,
                        omega=None, n_sweep=801, match_junction=True):
    """Synthesise a 2-channel diplexer from two single-filter syntheses.

    Parameters
    ----------
    syn1, syn2 : GeneralSynthesis
        Results of `synthesize_general` for channel 1 and channel 2.
    center1, fbw1, center2, fbw2 : float
        Centre frequency (Hz) and fractional bandwidth of each channel.
    topology : {"parallel", "common_cavity"}
    f_ref, fbw_ref : float, optional
        Global frequency reference. Defaults: f_ref = mean of centres,
        fbw_ref = mean of the two FBWs (both channels must share ~same BW).
    omega : array, optional
        Pre-computed global-normalised frequency sweep (used for the
        common-cavity match). Auto-built if omitted.
    match_junction : bool
        For the parallel topology, run the transmission-fit joint synthesis so
        the common port is matched (~19 dB, deterministic) and the two channels
        are cross-coupled.  Set False to keep the naive share-node-0 merge
        (fast, but the common port is only ~12-14 dB and provably cannot be
        both lossless and matched).
    """
    if topology not in ("parallel", "common_cavity"):
        raise ValueError("topology must be 'parallel' or 'common_cavity'")

    if f_ref is None:
        f_ref = 0.5 * (center1 + center2)
    if fbw_ref is None:
        fbw_ref = 0.5 * (fbw1 + fbw2)
    delta = fbw_ref * f_ref / 2.0

    d1 = (f_ref - center1) / delta
    d2 = (f_ref - center2) / delta
    # Exact per-node frequency axes: the channel matrices stay UNSHIFTED and
    # are evaluated on their own geometric axes.  The previous global-linear
    # axis + _shift_matrix was a first-order match at the band centre only,
    # which bent band edges and visibly shifted finite zeros.
    m1 = np.array(syn1.matrix, float)
    m2 = np.array(syn2.matrix, float)

    M_par, ports = merge_parallel(m1, m2)

    # passbands in absolute Hz (shared by both junction syntheses)
    hb1 = 0.5 * center1 * fbw1
    hb2 = 0.5 * center2 * fbw2
    bands = [(center1 - hb1, center1 + hb1),
             (center2 - hb2, center2 + hb2)]

    if omega is None:
        lo = min(center1, center2)
        hi = max(center1, center2)
        span = 1.6 * max(abs(center1 - center2),
                         center1 * fbw1, center2 * fbw2)
        f_lo, f_hi = lo - span, hi + span
        freq = np.linspace(f_lo, f_hi, n_sweep)
        omega = _global_omega(freq, f_ref, delta)
    freq = f_ref + delta * np.asarray(omega, float)
    n1b = m1.shape[0]
    om1_full = _channel_omega(freq, center1, fbw1)
    om2_full = _channel_omega(freq, center2, fbw2)
    omega_nodes = build_node_axes(
        freq, f_ref, delta,
        [(np.arange(1, n1b - 1), center1, fbw1),
         (np.arange(n1b, M_par.shape[0] - 1), center2, fbw2)],
        M_par.shape[0])
    axes = (om1_full, om2_full, omega_nodes)

    if topology == "parallel":
        if match_junction:
            # Transmission-fit joint synthesis: fit |S21|->T21 and |S31|->T31
            # (the two Chebyshev bandpasses); unitarity then delivers a matched
            # common port (|S11|^2 = 1-|S21|^2-|S31|^2) with the Tx-first<->
            # Rx-first cross coupling present. Deterministic, ~19 dB match.
            M, jinfo = joint_synthesize(m1, m2, omega, f=freq, bands=bands,
                                        n_free=7, free_all_freqs=True,
                                        objective="trans", seed=0,
                                        iters=40, grid=120, max_starts=8,
                                        axes=axes)
            extra = {"rms": 0.0, "matched": True,
                     "junction_params": jinfo["params"],
                     "joint_info": jinfo}
        else:
            M, extra = M_par, {"rms": 0.0, "matched": False}
    else:
        M, ports_out, sol, rms = merge_common_cavity(M_par, ports,
                                                     d1=d1, d2=d2)
        extra = {"rms": rms, "cavity_params": sol, "matched": False}
        # the cavity node is appended last and stays on the global axis
        omega_nodes = np.vstack(
            [omega_nodes, _global_omega(freq, f_ref, delta)[None, :]])
        axes = (om1_full, om2_full, omega_nodes)
        if match_junction:
            # Zhao & Wu 2016 / Cameron §18.5: the common-resonator junction is
            # the practical diplexer structure -- fit its four DOF to the
            # diplexer conditions instead of keeping the fixed allocation.
            try:
                M, cparams, ccost = optimize_common_cavity(
                    M, ports, omega, f=freq, bands=bands, p0=sol,
                    axes=omega_nodes)
                extra = {"rms": ccost, "cavity_params": cparams,
                         "matched": True}
            except np.linalg.LinAlgError:
                pass                      # keep the fixed allocation
        # normalised junction params for the fast network preview:
        # tau_k = t_k / Rs_k (couplings are admittance inverters)
        Rs1 = float(m1[0, 1])
        Rs2 = float(m2[0, 1])
        cc = M.shape[0] - 1
        extra["cavity_fast"] = [float(M[0, cc]), float(M[cc, 1]) / Rs1,
                                float(M[cc, ports[1] + 1]) / Rs2,
                                float(M[cc, cc])]
    ports_out = ports

    extra.update({"f_ref": f_ref, "delta": delta, "omega": omega,
                  "freq": freq, "omega_nodes": omega_nodes,
                  "ports": ports_out})
    return {"matrix": M, "ports": ports_out, "topology": topology,
            "f_ref": f_ref, "delta": delta, "omega": omega, **extra}
