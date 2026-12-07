# -*- coding: utf-8 -*-
"""classify_pattern: the unified topology classification rules.

The rules were agreed with the user (this project's convention):
  0 bypass            -> folded
  1 bypass span 2     -> CT   级联三节点 (0-2 = CT·源端, 1-3 internal, 5-7 = CT·负载端)
  1 bypass span > 2   -> BOX  单零点 (any span)
  2 bypass shared node-> CQ   folded variant (2-5 + 2-4, (0,2)+(2,4), (1,4)+(2,4))
  2 bypass parallel   -> BOX  双零点 ((i,i+2)+(i+1,i+3))
  2 bypass disjoint   -> PAIR
  port span > 2       -> TAP (pure) / CUSTOM (mixed with internal)
"""
import numpy as np

from filtersyn.coupling_matrix import (BOX, CQ, CT, CUSTOM, FOLDED, PAIR,
                                       TAP, align, classify_pattern)


# ---------------------------------------------------------------------------
# classification
# ---------------------------------------------------------------------------
def test_empty_edges_is_folded():
    p = classify_pattern([], 8)
    assert p.kind == FOLDED and p.n_zeros == 0 and not p.needs_refit()


def test_single_bypass_span2_is_ct():
    """The user's convention: S-2 = 0-2 is a CT structure (three consecutive
    nodes starting at S).  Same for the load side and internal triplets."""
    p = classify_pattern([(0, 2)], 8)
    assert p.kind == CT and p.variant == "src" and p.n_zeros == 1
    p = classify_pattern([(1, 3)], 8)
    assert p.kind == CT and p.variant == "internal"
    p = classify_pattern([(5, 7)], 8)
    assert p.kind == CT and p.variant == "load"
    assert all(classify_pattern([e], 8).needs_refit() for e in [(0, 2), (1, 3), (5, 7)])


def test_single_bypass_span3plus_is_box_or_tap():
    p = classify_pattern([(2, 5)], 8)
    assert p.kind == BOX and p.variant == "single" and p.n_zeros == 1
    p = classify_pattern([(1, 5)], 8)
    assert p.kind == BOX and p.variant == "single"
    # port edges with span > 2 stay "tap"
    p = classify_pattern([(0, 3)], 8)
    assert p.kind == TAP and p.variant == "port_s"
    p = classify_pattern([(4, 7)], 8)
    assert p.kind == TAP and p.variant == "port_l"
    p = classify_pattern([(0, 7)], 8)
    assert p.kind == TAP and p.variant == "port_sl"


def test_shared_node_pair_is_cq_folded_variant():
    # the user's examples - internal AND source-anchored shared-node pairs
    for edges in [[(2, 5), (2, 4)], [(2, 5), (3, 5)], [(1, 4), (2, 4)],
                  [(0, 2), (2, 4)]]:
        p = classify_pattern(edges, 8)
        assert p.kind == CQ and p.variant == "folded" and p.n_zeros == 2


def test_parallel_pair_is_double_zero_box():
    p = classify_pattern([(1, 3), (2, 4)], 8)
    assert p.kind == BOX and p.variant == "parallel" and p.n_zeros == 2


def test_disjoint_nodes_are_parallel_pair():
    p = classify_pattern([(1, 4), (3, 6)], 8)
    assert p.kind == PAIR and p.n_zeros == 2


def test_pure_tap_edge_sets():
    p = classify_pattern([(0, 2), (5, 7)], 8)
    assert p.kind == TAP and p.variant == "mixed"
    # disjoint port bypasses (no shared node) stay a tap mix
    p = classify_pattern([(0, 3), (4, 7)], 8)
    assert p.kind == TAP
    # the S-L direct edge is never a CQ member
    p = classify_pattern([(0, 2), (0, 7)], 8)
    assert p.kind == TAP


def test_source_anchored_cq_is_the_users_8_4_rule():
    """Cameron §8.4 convention (user request): with S=0 / L=N+1, the two
    source bypasses 0-2 + 0-3 form a source-anchored CQ (not a tap mix);
    the shared-node principle extends to any S/L-anchored pair
    ((0,3)+(0,4) as well).  The load-side mirror (5-7)+(6-7) is CQ·负载端
    for n2=8."""
    for edges in [[(0, 2), (0, 3)], [(0, 3), (0, 4)]]:
        p = classify_pattern(edges, 8)
        assert p.kind == CQ and p.variant == "src" and p.n_zeros == 2
    p = classify_pattern([(4, 7), (5, 7)], 8)
    assert p.kind == CQ and p.variant == "load" and p.n_zeros == 2
    # name_cn is kind-aware: same variant word, different section size
    assert "四节点" in classify_pattern([(0, 2), (0, 3)], 8).name_cn
    assert "三节点" in classify_pattern([(0, 2)], 8).name_cn


def test_mixed_tap_plus_internal_is_custom():
    p = classify_pattern([(0, 2), (2, 4), (5, 7)], 8)
    assert p.kind == CUSTOM


def test_mainline_and_diagonal_edges_are_dropped():
    # (2,3) is mainline, (4,4) is a diagonal - both vanish, leaving 1 bypass
    p = classify_pattern([(2, 3), (4, 4), (1, 4)], 8)
    assert p.kind == BOX and p.n_zeros == 1


def test_three_bypasses_are_custom():
    p = classify_pattern([(1, 3), (2, 4), (3, 5)], 8)
    assert p.kind == CUSTOM


# ---------------------------------------------------------------------------
# realization: classification integrates with the rotation path
# ---------------------------------------------------------------------------
def _syn_ref(n=6, zeros=(-1.6, -2.4)):
    """N=6 with ASYMMETRIC zeros - the symmetric +-Omega case is degenerate
    (a single anti-symmetric coupling carries both zeros, so the folded
    matrix realizes every 2-bypass pattern with theta=0 and the test would
    prove nothing)."""
    from filtersyn.generalized import synthesize_general
    return synthesize_general(n, 22.0, list(zeros), topology="folded")


def _resp_diff(syn, m):
    from filtersyn.generalized import cm_response_batch
    om = np.linspace(-2.0, 2.0, 201)
    r0 = syn.response(om)
    r1 = cm_response_batch(m, om, syn.port_caps)
    return max(np.max(np.abs(r0[0] - r1[0])), np.max(np.abs(r0[1] - r1[1])))


def test_cq_folded_variant_realizes_exactly():
    """(2,5)+(3,5) on N=6: both edges sit in the folded support, so the
    unified align() path realizes them with zero rotations - this was the
    case that used to show up as "自定义耦合"."""
    syn = _syn_ref()
    from filtersyn.coupling_matrix import realize
    pat = classify_pattern([(2, 5), (3, 5)], syn.matrix.shape[0])
    m, rmse = realize(syn.matrix, None, pattern=pat)
    assert rmse < 1e-7
    assert abs(m[2, 5]) > 1e-6 and abs(m[3, 5]) > 1e-6
    assert _resp_diff(syn, m) < 1e-9


def test_shared_node_variant_realizes_via_full_rotation_group():
    """The user's literal example: 2-5 + 2-4 -> CQ folded variant.

    Stage A (one plane per edge) cannot realize this: R(2,4) never touches
    rows/cols 3 or 5.  Stage B (the full inner rotation group) converges to
    machine precision - the rotation cascade implicitly sweeps the folded
    (3,5) coupling to (2,4)."""
    syn = _syn_ref()
    from filtersyn.coupling_matrix import realize
    pat = classify_pattern([(2, 5), (2, 4)], syn.matrix.shape[0])
    assert pat.kind == CQ
    m, rmse = realize(syn.matrix, None, pattern=pat)
    assert rmse < 1e-7
    assert abs(m[2, 5]) > 1e-6 and abs(m[2, 4]) > 1e-6
    assert _resp_diff(syn, m) < 1e-9


def test_source_tap_ct_realizes_exactly():
    """7cav S-2 (0-2): the stage-A single-plane (1,2) strategy stalls at
    rmse 3e-2; the stage-B full rotation group converges to ~1e-9.  This is
    the user's question 'S-2 也应该可以直接变换' - yes, it can."""
    from filtersyn.generalized import synthesize_general
    syn = synthesize_general(7, 22.0, [-2.0], topology="folded")
    pat = classify_pattern([(0, 2)], syn.matrix.shape[0])
    assert pat.kind == CT
    from filtersyn.coupling_matrix import realize
    m, rmse = realize(syn.matrix, None, pattern=pat)
    assert rmse < 1e-6
    assert abs(m[0, 2]) > 1e-6          # the tap coupling exists
    assert _resp_diff(syn, m) < 1e-9    # response preserved exactly


def test_six_cav_mixed_tap_realizes_exactly():
    """6cav S-2 / 2-4 / 5-L with 3 zeros used to need the LM-by-entry
    fallback; the full-rotation-group stage realizes it directly."""
    from filtersyn.generalized import synthesize_general
    syn = synthesize_general(6, 22.0, [-2.0, -3.0, -4.0], topology="folded")
    from filtersyn.coupling_matrix import realize
    m, rmse = realize(syn.matrix, None,
                      pattern=classify_pattern([(0, 2), (2, 4), (5, 7)],
                                               syn.matrix.shape[0]))
    assert rmse < 1e-7
    assert _resp_diff(syn, m) < 1e-9


def test_topolopy_alias_still_works():
    """topology.apply_topology_rotation stays importable (gui_server and
    older callers) and behaves like align."""
    from filtersyn.topology import apply_topology_rotation
    syn = _syn_ref()
    m_out, thetas, rmse, n = apply_topology_rotation(
        syn.matrix, [(2, 5), (3, 5)], iters=400)
    assert rmse < 1e-7


# ---------------------------------------------------------------------------
# Part III: Cameron's standard transforms (§8.3.1 / §8.4.2 / §10.3)
# ---------------------------------------------------------------------------
def _golden_transversal_4_4():
    """The book's §8.4.3 example: fully canonical 4th-degree filtering
    function, N+2 transversal matrix = Fig. 8.20 (values hardcoded from
    the book; 4-decimal rounding)."""
    T = np.zeros((6, 6))
    vals = {(0, 1): 0.3641, (0, 2): -0.6537, (0, 3): 0.6677,
            (0, 4): -0.3433, (0, 5): 0.0151,
            (1, 1): 1.3142, (2, 2): 0.7831, (3, 3): -0.8041,
            (4, 4): -1.2968,
            (1, 5): 0.3641, (2, 5): 0.6537, (3, 5): 0.6677, (4, 5): 0.3433}
    for (i, j), v in vals.items():
        T[i, j] = T[j, i] = v
    return T


def _golden_folded_4_4():
    """Fig. 8.21a: the folded matrix the book obtains from Fig. 8.20 with
    the six rotations of Table 8.6."""
    F = np.zeros((6, 6))
    vals = {(0, 1): 1.0600, (0, 5): 0.0151,
            (1, 1): -0.0023, (1, 2): 0.8739, (1, 4): -0.3259, (1, 5): 0.0315,
            (2, 2): 0.0483, (2, 3): 0.8359, (2, 4): 0.0342,
            (3, 3): -0.0668, (3, 4): 0.8723,
            (4, 4): 0.0171, (4, 5): 1.0595}
    for (i, j), v in vals.items():
        F[i, j] = F[j, i] = v
    return F


def test_fold_steps_match_table_8_6():
    """For the 4th-degree N+2 matrix the generated sequence IS Table 8.6:
    row-S sweep (pivots (3,4)(2,3)(1,2)), column-L sweep ((2,3)(3,4)),
    then M13 at pivot (2,3) - six steps in that order."""
    from filtersyn.coupling_matrix import fold_steps
    steps = fold_steps(6)
    assert len(steps) == 6
    assert [s[1] for s in steps] == [(3, 4), (2, 3), (1, 2),
                                     (2, 3), (3, 4), (2, 3)]
    assert [s[2] for s in steps] == [-1, -1, -1, +1, +1, -1]
    # total step count for any degree: N(N-1)/2
    for n2 in (5, 7, 9, 12):
        N = n2 - 2
        assert len(fold_steps(n2)) == N * (N - 1) // 2


def test_to_folded_reproduces_the_book_example():
    """GOLDEN: the §8.4.2 sequence applied to Fig. 8.20 reproduces the
    book's folded matrix Fig. 8.21a to within the 4-decimal input
    rounding, and the response is preserved to machine precision."""
    from filtersyn.coupling_matrix import to_folded, fold_support
    from filtersyn.generalized import cm_response
    T, F_exp = _golden_transversal_4_4(), _golden_folded_4_4()
    F = np.real(to_folded(T))
    assert np.max(np.abs(F - F_exp)) < 2e-3      # book rounds to 4 decimals
    # sparsity: exactly the folded support (mainline/diag/fold families),
    # checked on the upper triangle - the matrix is symmetric about it
    sup = fold_support(6)
    for i in range(6):
        for j in range(i, 6):
            if (i, j) not in sup:
                assert abs(F[i, j]) < 1e-9, f"(i,j)=({i},{j}) not in support"
    om = np.linspace(-2, 2, 121)
    s0 = cm_response(T, om)
    s1 = cm_response(F, om)
    assert np.max(np.abs(s0[0] - s1[0])) < 1e-10
    assert np.max(np.abs(s0[1] - s1[1])) < 1e-10


def test_to_arrow_matches_the_book_count_and_response():
    """§10.3.2.2: the arrow sequence has N(N-1)/2 rotations, parks every
    cross-coupling in the last row/column, and preserves the response
    exactly (Table 10.5 structure, 5th-degree check)."""
    from filtersyn.coupling_matrix import to_arrow, arrow_steps
    from filtersyn.generalized import (synthesize_general, cm_response_batch)
    N = 5
    assert len(arrow_steps(N + 2)) == N * (N - 1) // 2
    syn = synthesize_general(N, 22.0, [-1.9, 2.4], topology="folded")
    A = np.real(to_arrow(syn.matrix))
    # every off-mainline/diagonal coupling sits in the last row/column
    n2 = A.shape[0]
    for i in range(n2):
        for j in range(i + 2, n2 - 1):
            assert abs(A[i, j]) < 1e-9, f"({i},{j}) should be arrow-zero"
    om = np.linspace(-2, 2, 121)
    r0 = syn.response(om)
    r1 = cm_response_batch(A, om, syn.port_caps)
    assert np.max(np.abs(r0[0] - r1[0])) < 1e-9
    assert np.max(np.abs(r0[1] - r1[1])) < 1e-9


def test_trisection_create_pull_realizes_the_tz():
    """§10.3.2.3: create a trisection for a known TZ in the arrow matrix,
    pull it up the diagonal, and verify (a) the response never moves,
    (b) the trisection bypass really sits at the target position, (c) the
    trisection determinant relation (10.19) holds:
    M(k-1,k)*M(k,k+1) = M(k-1,k+1)*(omega0 + M(k,k))."""
    from filtersyn.coupling_matrix import (to_arrow, create_trisection,
                                           pull_trisection)
    from filtersyn.generalized import (synthesize_general, cm_response_batch)
    omega0 = -2.0
    syn = synthesize_general(6, 22.0, [omega0], topology="folded")
    A = to_arrow(syn.matrix)
    T1 = create_trisection(A, omega0)          # bypass M[4, 6] at IP 5
    assert abs(T1[4, 6]) > 1e-6
    T2 = pull_trisection(T1, 5, 2)             # bypass M[1, 3] at IP 2
    assert abs(T2[1, 3]) > 1e-6
    # response preserved through the whole cascade
    om = np.linspace(-3, 3, 241)
    r0 = syn.response(om)
    r2 = cm_response_batch(np.real(T2), om, syn.port_caps)
    assert np.max(np.abs(r0[0] - r2[0])) < 1e-9
    assert np.max(np.abs(r0[1] - r2[1])) < 1e-9
    # the pulled trisection still realizes the same TZ (10.19)
    k = 2
    lhs = T2[k - 1, k] * T2[k, k + 1]
    rhs = T2[k - 1, k + 1] * (omega0 + T2[k, k])
    assert abs(lhs - rhs) < 1e-6 * max(1.0, abs(rhs))


def test_merge_quartet_forms_the_cq_section():
    """§10.3.3.2: two conjoined trisections merge into a quartet; with
    kill_outer=True the classic single-diagonal quartet remains
    (Table 10.7), with kill_outer=False both diagonals survive.  The
    first TZ is pulled all the way up BEFORE the second trisection is
    created (Table 10.6 order), so no pull ever crosses an embedded
    section.  The response is bit-exact throughout."""
    from filtersyn.coupling_matrix import (to_arrow, create_trisection,
                                           pull_trisection, merge_quartet)
    from filtersyn.generalized import (synthesize_general, cm_response_batch)
    syn = synthesize_general(8, 22.0, [-1.8, -2.6], topology="folded")
    A = to_arrow(syn.matrix)
    t1 = pull_trisection(create_trisection(A, -1.8), 7, 2)   # IP2: M[1,3]
    t2 = pull_trisection(create_trisection(t1, -2.6), 7, 4)  # IP4: M[3,5]
    assert abs(t2[1, 3]) > 1e-6 and abs(t2[3, 5]) > 1e-6  # conjoined
    q = merge_quartet(t2, 2, kill_outer=False)
    assert abs(q[1, 3]) > 1e-6 and abs(q[2, 4]) > 1e-6   # both diagonals
    om = np.linspace(-3, 3, 241)
    r0 = syn.response(om)
    for m in (t2, q, merge_quartet(t2, 2, kill_outer=True)):
        r1 = cm_response_batch(np.real(m), om, syn.port_caps)
        assert np.max(np.abs(r0[0] - r1[0])) < 1e-9
        assert np.max(np.abs(r0[1] - r1[1])) < 1e-9
