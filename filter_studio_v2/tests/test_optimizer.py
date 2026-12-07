"""Tests for the lossy-response model and the zero optimizer.

The central property under test is the *polynomial shift* identity:

    A_loss(Omega) = G + j*Omega*C + j*M + delta*C = A(Omega - j*delta)

with delta = 1/(Q_u*FBW), because C = diag(0,1,...,1,0) is exactly the
resonator projection.  So the lossy response is the lossless polynomial
pair evaluated at s = delta + j*Omega, and insertion loss depends only on
the response - not on which coupling-matrix realisation is used.
"""
import math

import numpy as np
import pytest

from filtersyn.generalized import (cm_response_batch, generalized_polynomials,
                                   synthesize_even_n2, synthesize_general)
from filtersyn.optimizer import (DB_TOL, GUARD_DB, NM_FULL, Z_MAX, Z_MIN,
                                 _run_plan, _screen_starts, _side_allocations,
                                 _spec_sides, _spread_seed, evaluate_specs,
                                 explore_designs, loss_delta, lossy_s21,
                                 nelder_mead, optimize_zeros, passband_loss,
                                 spec_margin, spec_ok, stopband_attenuation)

FBW = 0.1
QU = 500.0
DELTA = loss_delta(QU, FBW)


def _lossy_matrix(m, delta):
    """Matrix with -j*delta on every resonator diagonal."""
    ml = np.array(m, dtype=complex)
    for i in range(1, ml.shape[0] - 1):
        ml[i, i] -= 1j * delta
    return ml


# ---------------------------------------------------------------------------
# 1. polynomial shift identity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("order,rl,zeros", [
    (5, 22.0, [1.6, -2.0]),
    (5, 22.0, []),
    (7, 20.0, [1.5, -1.5, 2.5]),
    (6, 22.0, [1.8, -2.2]),
    (6, 22.0, []),
])
def test_lossy_response_equals_polynomial_shift(order, rl, zeros):
    """Direct lossy matrix inversion == polynomials at s = delta + j*Omega."""
    polys = generalized_polynomials(order, rl, zeros)
    if order % 2 == 0:
        m, warn = synthesize_even_n2(order, rl, zeros)
        assert not warn, f"even-order N+2 synthesis warned: {warn}"
        caps = (0.0, 0.0)
    else:
        syn = synthesize_general(order, rl, zeros, topology="folded")
        m, caps = syn.matrix, syn.port_caps
    assert abs(caps[0]) < 1e-12 and abs(caps[1]) < 1e-12

    om = np.concatenate([np.linspace(-1.0, 1.0, 25),
                         np.linspace(1.05, 3.0, 15),
                         np.linspace(-3.0, -1.05, 15)])
    s11_m, s21_m = cm_response_batch(_lossy_matrix(m, DELTA), om, caps)
    s11_p = polys.s11(DELTA + 1j * om)
    s21_p = lossy_s21(polys, om, DELTA)

    # S21 may carry a constant unit phase (even-order -90 deg convention,
    # normalize_cm sign flips) - that is invisible in dB and group delay,
    # so compare magnitudes.  S11 has no such freedom.
    assert np.max(np.abs(np.abs(s21_m) - np.abs(s21_p))) < 1e-9
    assert np.max(np.abs(s11_m - s11_p)) < 1e-9


def test_loss_independent_of_realisation():
    """Same response -> same loss: folded and arrow lose identically."""
    order, rl, zeros = 5, 22.0, [1.8, -2.2]
    polys = generalized_polynomials(order, rl, zeros)
    om = np.linspace(-1.0, 1.0, 21)
    ref = np.abs(lossy_s21(polys, om, DELTA))
    for topo in ("folded", "arrow"):
        m = synthesize_general(order, rl, zeros, topology=topo).matrix
        got = np.abs(cm_response_batch(_lossy_matrix(m, DELTA), om)[1])
        assert np.max(np.abs(got - ref)) < 1e-9, f"{topo} realisation differs"


# ---------------------------------------------------------------------------
# 2. insertion-loss behaviour
# ---------------------------------------------------------------------------

def test_loss_vanishes_as_q_grows():
    """No loss at infinite Q; loss scales ~ 1/Q_u for small loss."""
    polys = generalized_polynomials(5, 22.0, [1.8, -2.2])
    il_inf = passband_loss(polys, 0.0)
    # lossless: only the Chebyshev mismatch remains (<= the RL ripple), no
    # dissipation.  The exact match point is not at Omega = 0 for a
    # generalized (zero-carrying) response, hence the small tolerance.
    assert il_inf[0] < 5e-3 and il_inf[1] < 0.1
    il_a = passband_loss(polys, loss_delta(1000.0, FBW))[0]
    il_b = passband_loss(polys, loss_delta(2000.0, FBW))[0]
    assert il_a > il_b > 0.0
    assert abs(il_a / il_b - 2.0) < 0.06               # ~1/Q_u scaling


def test_passband_loss_ordering():
    """centre <= mean <= max over the passband."""
    polys = generalized_polynomials(6, 22.0, [1.6, -2.4])
    c, mx, mean = passband_loss(polys, DELTA)
    assert c <= mean <= mx + 1e-12


# ---------------------------------------------------------------------------
# 3. stopband specs
# ---------------------------------------------------------------------------

def test_spec_attenuation_and_margin():
    polys = generalized_polynomials(6, 22.0, [2.0, -2.0])
    att_zero = stopband_attenuation(polys, 2.0, 2.0)
    assert att_zero > 120.0                            # at the zero itself
    out = evaluate_specs(polys, [(1.5, 1.5, 20.0), (1.5, 1.5, 200.0)])
    assert out[0]["ok"] is True and out[0]["margin"] > 0.0
    assert out[1]["ok"] is False and out[1]["margin"] < 0.0
    assert abs(out[0]["achieved"] - stopband_attenuation(polys, 1.5, 1.5)) < 1e-12


def test_spec_over_a_range_uses_worst_point():
    polys = generalized_polynomials(6, 22.0, [2.0, -2.0])
    single = stopband_attenuation(polys, 2.6, 2.6)
    ranged = stopband_attenuation(polys, 2.4, 2.8)
    assert ranged <= single + 1e-9                     # worst over the range


def test_stopband_grid_resolves_the_dips_between_zeros():
    """A coarse grid steps OVER the dips between the transmission zeros and
    reports attenuation the real response does not have.  Regression: the
    41-point grid used to read up to 1.7 dB optimistic, which made designs
    look like they met a spec they actually missed."""
    polys = generalized_polynomials(10, 23.0, [-1.4, -2.0, -3.0, -4.0])
    lo, hi = -4.32, -1.45                              # a 95 MHz-wide band
    coarse = stopband_attenuation(polys, lo, hi, 41)
    default = stopband_attenuation(polys, lo, hi)
    truth = stopband_attenuation(polys, lo, hi, 20001)
    assert coarse > truth + 0.5, "coarse grid should be visibly optimistic"
    assert abs(default - truth) < 0.05, "default grid must follow the truth"

    # and the grid follows the width of the band (narrow band, narrow step)
    narrow = stopband_attenuation(polys, -2.0, -1.9)
    assert abs(narrow - stopband_attenuation(polys, -2.0, -1.9, 20001)) < 0.05


def test_margin_and_ok_tolerate_the_numerical_knife_edge():
    """The optimum sits ON the constraint; a 1e-5 dB shortfall must not be
    reported as 'does not meet 95.0 dB'."""
    assert spec_ok(95.0 - 1e-5, 95.0) is True
    assert spec_margin(95.0 - 1e-5, 95.0) == 0.0       # shown as +0.0, not -0.0
    assert spec_ok(94.9, 95.0) is False
    assert spec_margin(94.9, 95.0) == pytest.approx(-0.1)
    assert spec_margin(97.5, 95.0) == pytest.approx(2.5)


# ---------------------------------------------------------------------------
# 4. Nelder-Mead
# ---------------------------------------------------------------------------

def test_nelder_mead_minimises_quadratic():
    f = lambda x: float((x[0] - 3.0) ** 2 + (x[1] + 1.5) ** 2 + 0.25)
    x, fx, n = nelder_mead(f, [0.0, 0.0], step=0.5, max_iter=400)
    assert abs(x[0] - 3.0) < 1e-4 and abs(x[1] + 1.5) < 1e-4
    assert abs(fx - 0.25) < 1e-8


# ---------------------------------------------------------------------------
# 5. zero optimization
# ---------------------------------------------------------------------------

def _omega(f_mhz, f0, fbw):
    return (f_mhz / f0 - f0 / f_mhz) / fbw


def _run_opt(order, rl, zeros, specs, qu=500.0, il_mode="max"):
    return optimize_zeros(order, rl, zeros, specs, loss_delta(qu, FBW),
                          il_mode=il_mode)


def test_optimizer_keeps_order_and_zero_count():
    zeros = [2.6, -2.6]
    r = _run_opt(6, 22.0, zeros, [(2.2, 2.2, 40.0)])
    assert len(r["zeros"]) == len(zeros)
    assert all(abs(z) > 1.0 for z in r["zeros"])
    assert r["feasible"] is True


def test_optimizer_satisfies_demanding_spec_and_improves_loss():
    """A spec the zero-free design cannot meet: zeros must come close and
    optimization must land a FEASIBLE placement.

    The spec is judged on the LOSSY response (2026-10-25): loss fills in
    the null bottoms, so a null parked on a single-point spec no longer
    meets it for free - meeting the spec legitimately costs passband loss,
    and the old "loss must improve" assertion encoded exactly the
    optimistic (lossless-judged) bookkeeping this change removes."""
    order, rl = 6, 22.0
    # reference: the zero-free design cannot reach this (lossless curve)
    ref = stopband_attenuation(generalized_polynomials(order, rl, []), 1.31, 1.31)
    assert ref < 60.0, "reference design should NOT meet the spec"

    zeros = [1.5, 1.9]                       # wasteful: both on one side
    r = _run_opt(order, rl, zeros, [(1.31, 1.31, 60.0)])
    assert r["feasible"] is True
    for s in r["specs"]:
        assert s["ok"], f"spec {s['db']} dB not met (got {s['achieved']:.2f})"
    # the achieved figures are the LOSSY response of the returned zeros
    polys = generalized_polynomials(order, rl, r["zeros"])
    for s in r["specs"]:
        truth = stopband_attenuation(polys, 1.31, 1.31, delta=DELTA)
        assert abs(s["achieved"] - truth) < 1e-9


def test_optimizer_does_not_worsen_a_feasible_start():
    """Starting from a feasible point the loss must not increase."""
    order, rl, zeros = 6, 22.0, [3.0, -3.0]
    r = _run_opt(order, rl, zeros, [(2.2, 2.2, 40.0)])
    assert r["feasible"] is True
    assert r["il_db"]["max"] <= r["il_before_db"]["max"] + 1e-6


def test_optimizer_reports_infeasible_spec():
    """Two demanding points with only one zero: impossible, and reported
    honestly instead of silently passing."""
    # (a zero placed exactly ON a spec point gives infinite attenuation, so
    #  a single-point spec is never the way to make this infeasible)
    r = _run_opt(4, 22.0, [1.4], [(1.15, 1.15, 90.0), (2.6, 2.6, 90.0)])
    assert r["feasible"] is False
    assert "未找到" in r["message"]
    assert any(not s["ok"] for s in r["specs"])


def test_optimizer_no_zeros_is_a_no_op():
    r = _run_opt(5, 22.0, [], [(2.0, 2.0, 30.0)])
    assert r["zeros"] == []
    assert "没有有限传输零点" in r["message"]


@pytest.mark.parametrize("il_mode", ["max", "centre", "mean"])
def test_optimizer_il_modes(il_mode):
    # lossless (qu=0): the pure placement trade-off; with a lossy-judged
    # single-point spec the null bottom fills in and the feasible set
    # shrinks, which legitimately costs passband loss (physics, not a bug)
    r = _run_opt(6, 22.0, [1.5, 1.9], [(1.31, 1.31, 60.0)], qu=0.0,
                 il_mode=il_mode)
    assert r["il_mode"] == il_mode
    assert r["feasible"] is True
    # 1e-3 (not 1e-6): the simplex restarts leave ~1e-6..1e-5 dB of
    # numerical noise on the reported loss; the assertion is about not
    # WORSENING the design, not bit-exact reproduction
    assert r["il_db"][il_mode] < r["il_before_db"][il_mode] + 1e-3


def test_optimizer_leaves_a_real_margin_not_a_knife_edge():
    """The solution must sit *inside* the constraint by a real margin, and
    that margin has to survive an independent dense re-evaluation.

    Regression: the old penalty (aiming exactly at the required dB) landed
    on the knife edge, so a 1e-5 dB rounding error flipped a design from
    'meets 95.0 dB' to 'fails' - which is what the GUI then displayed.
    """
    order, rl = 10, 23.0
    zeros = [-1.86, -1.39, -1.51, 2.27, 1.69]
    specs = [(-4.32, -1.45, 95.0), (2.10, 4.26, 95.0)]
    delta = loss_delta(1000.0, 0.038)
    r = optimize_zeros(order, rl, zeros, specs, delta)
    assert r["feasible"] is True
    polys = generalized_polynomials(order, rl, r["zeros"])
    for (lo, hi, db), s in zip(specs, r["specs"]):
        # same LOSSY response the optimizer judged the spec on - comparing
        # against the lossless curve would flag the (intentional) loss
        # contribution as "optimistic reporting"
        truth = stopband_attenuation(polys, lo, hi, 20001, delta=delta)
        assert truth >= db - DB_TOL, f"spec {db} dB really missed ({truth:.3f})"
        assert s["margin"] >= 0.0, f"margin reported as {s['margin']:.2e}"
        assert s["margin"] >= 0.5 * GUARD_DB, "margin is only a rounding error"
        assert abs(s["achieved"] - truth) < 0.05, "reported value is optimistic"


def test_optimizer_result_matches_evaluated_polynomials():
    """The reported loss/specs must match the returned zero positions."""
    r = _run_opt(6, 22.0, [1.5, 1.9], [(1.31, 1.31, 60.0)])
    polys = generalized_polynomials(6, 22.0, r["zeros"])
    c, mx, mean = passband_loss(polys, DELTA)
    assert abs(c - r["il_db"]["centre"]) < 1e-9
    assert abs(mx - r["il_db"]["max"]) < 1e-9
    assert abs(mean - r["il_db"]["mean"]) < 1e-9
    for s in r["specs"]:
        assert abs(s["achieved"]
                   - stopband_attenuation(polys, 1.31, 1.31, delta=DELTA)) < 1e-9


# ---------------------------------------------------------------------------
# zero placement: which side each zero goes to, and how far it is driven
#
# Regression.  Seeding only ever put ALL zeros on one flank (plus the user's
# own split when it happened to be tried), so with asymmetric specs of the
# 018 kind and 7-8 zeros the scan missed the good allocation and reported
# 2.22 dB where the reachable optimum is 2.05 dB - a user spotted that by
# hand-tuning better than the optimizer.
# ---------------------------------------------------------------------------

ASYM_SPECS = [(-4.31, -1.44, 100.0), (2.11, 4.27, 100.0)]   # 018 project


def test_spec_sides_puts_the_harder_flank_first():
    sides = _spec_sides(ASYM_SPECS)
    assert [s for s, _a, _b in sides] == [-1.0, 1.0]   # lower reaches closer
    assert sides[0][1] < sides[1][1]                   # ... so it comes first


def test_side_allocations_split_proportionally_and_try_neighbours():
    allocs = _side_allocations(5, ASYM_SPECS)
    assert allocs, "no allocation generated"
    assert all(len(a) == 5 for a in allocs)
    assert [-1.0, -1.0, -1.0, 1.0, 1.0] in allocs      # 3 lower / 2 upper
    # and an even count must also produce the balanced split somewhere
    assert any(sum(1 for s in a if s < 0) == 4 for a in
               _side_allocations(8, ASYM_SPECS))


def test_spread_seed_keeps_each_zero_inside_its_own_stopband():
    signs = [-1.0, -1.0, -1.0, 1.0, 1.0]
    for mode in ("linear", "cheby"):
        pos = _spread_seed(signs, ASYM_SPECS, mode)
        assert len(pos) == 5
        assert sum(1 for v in pos if v < 0) == 3
        for v in pos:
            a, b = (4.31, 1.44) if v < 0 else (2.11, 4.27)
            assert 1.0 < min(a, b) <= abs(v) <= max(a, b)


def test_screen_starts_honours_the_protected_seeds_and_the_budget():
    cands = []
    for k in range(6):
        sg = tuple([-1.0] * k + [1.0] * (5 - k))
        cands.append((sg, [math.log(1.4 + 0.3 * i) for i in range(5)]))
    out = _screen_starts(10, 23.0, ASYM_SPECS, DELTA, 2, cands,
                         keep=2, probe_iter=0)
    assert len(out) <= 2
    kept = _screen_starts(10, 23.0, ASYM_SPECS, DELTA, 2, cands,
                          keep=1, probe_iter=0, protected=(5,))
    assert kept[0][0] == cands[5][0], "the protected seed was dropped"


def test_restarting_the_simplex_beats_one_long_run():
    """8 zeros: one long NM stalls at ~2.22 dB, restarts reach ~2.06 dB."""
    order, rl, delta = 10, 23.0, loss_delta(1000.0, 0.037947)
    signs = [-1.0] * 4 + [1.0] * 4
    base, pos = {}, []
    for s in signs:
        pos.append(s * 1.3 * (1.45 ** base.get(s, 0)))
        base[s] = base.get(s, 0) + 1
    t0 = [math.log(min(max(abs(v), Z_MIN), Z_MAX)) for v in pos]
    lo, hi = math.log(Z_MIN), math.log(Z_MAX)
    key = 2

    def obj(x):
        z = [s * math.exp(v) for s, v in zip(signs, x)]
        try:
            polys = generalized_polynomials(order, rl, z)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            return 1e6
        viol = 0.0
        for a, b, db in ASYM_SPECS:
            viol += max(0.0, db + GUARD_DB -
                        stopband_attenuation(polys, a, b))
        return passband_loss(polys, delta)[key] + 100.0 * viol

    def loss_of(x):
        z = [s * math.exp(v) for s, v in zip(signs, x)]
        return passband_loss(generalized_polynomials(order, rl, z),
                             delta)[key]

    lone, _, _ = nelder_mead(obj, np.array(t0), step=0.3, max_iter=1200,
                             bounds=(lo, hi))
    restarted = _run_plan(obj, np.array(t0), lo, hi, NM_FULL)
    assert loss_of(restarted) < loss_of(lone) - 0.05, (
        f"restart schedule did not help: {loss_of(restarted):.3f} dB vs "
        f"{loss_of(lone):.3f} dB from one long run")


def test_scan_finds_the_many_zero_designs():
    """The 8-zero design must reach the reworked loss (<= 2.12 dB mean), and
    more zeros must pay off.  The scan window is centred on the current zero
    count, so nz_cur=7 -> {6, 7, 8}.

    Before the rework the 8-zero row came out at 2.22 dB - 8 % worse than
    reachable - which made the "add zeros" advice in the UI look wrong.
    """
    res = explore_designs(10, 23.0,
                          [-1.88, -1.40, -1.52, 2.21, 1.51, 1.90, -1.10],
                          ASYM_SPECS, 1000.0, 0.037947, il_mode="mean",
                          orders=[10])
    by_nz = {d["n_zeros"]: d for d in res["designs"]}
    for nz in (6, 7, 8):
        d = by_nz.get(nz)
        assert d is not None, f"no design for {nz} zeros"
        assert d["feasible"], f"{nz}-zero design infeasible"
    assert by_nz[8]["il_db"]["mean"] <= 2.12, (
        f"8 zeros: {by_nz[8]['il_db']['mean']:.3f} dB > 2.12 rework cap")
    # more zeros really must pay off, otherwise the scan is misleading
    assert by_nz[8]["il_db"]["mean"] < by_nz[6]["il_db"]["mean"] - 0.05
