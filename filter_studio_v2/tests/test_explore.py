"""Design-space scan: order x zero count, with Q_u rescaled per order."""
import math

import numpy as np
import pytest

from filtersyn.generalized import generalized_polynomials
from filtersyn.optimizer import (GUARD_DB, evaluate_specs, explore_designs,
                                 loss_delta, passband_loss, scale_qu,
                                 stopband_attenuation)

F0 = math.sqrt(2.0e9 * 2.3e9)
FBW = 3.0e8 / F0
DELTA = loss_delta(1000.0, FBW)


def om(f_mhz):
    f = f_mhz * 1e6
    return (f / F0 - F0 / f) / FBW


def _run(order=8, zeros=(1.6, 2.2), specs=((1.19, 1.19, 75.0),),
         qu=1000.0, **kw):
    return explore_designs(order, 22.0, list(zeros),
                           [tuple(s) for s in specs], qu, FBW, **kw)


# --------------------------------------------------------------------------
# Q rescaling: same box, fewer cavities -> higher Q
# --------------------------------------------------------------------------

def test_qu_scaling_matches_the_stated_rule():
    """8-pole @ 1000 becomes 7-pole @ 1000*8/7 - the user's rule."""
    assert abs(scale_qu(1000, 8, 7) - 1000 * 8 / 7) < 1e-9
    assert abs(scale_qu(1000, 8, 8) - 1000.0) < 1e-9
    assert abs(scale_qu(1000, 8, 9) - 1000 * 8 / 9) < 1e-9


def test_qu_scaling_monotonic_in_order():
    qs = [scale_qu(1000, 8, n) for n in (6, 7, 8, 9, 10)]
    assert qs == sorted(qs, reverse=True)          # fewer poles -> higher Q


def test_qu_exponent_zero_disables_rescaling():
    assert scale_qu(1000, 8, 5, exponent=0.0) == 1000.0


def test_qu_scaling_degenerate_inputs():
    assert scale_qu(0, 8, 7) == 0.0
    assert scale_qu(1000, 0, 7) == 1000.0


def test_designs_carry_the_rescaled_q():
    r = _run(order=8, qu=1000.0)
    by_n = {d["order"] for d in r["designs"]}
    assert by_n == {7, 8, 9}
    for d in r["designs"]:
        assert abs(d["qu"] - scale_qu(1000.0, 8, d["order"])) < 1e-9


# --------------------------------------------------------------------------
# the scan itself
# --------------------------------------------------------------------------

def test_scan_uses_the_three_by_three_neighbourhood():
    """Only N-1 / N / N+1 and the current zero count +- 1 are scanned
    (at most 3 x 3 = 9 candidate designs)."""
    r = _run(order=6, zeros=(1.6, 2.2))   # current zero count = 2
    assert {d["order"] for d in r["designs"]} == {5, 6, 7}
    assert r["n_designs"] <= 9
    for d in r["designs"]:
        assert d["order"] in (5, 6, 7)
        assert d["n_zeros"] in (1, 2, 3)            # nz_cur +- 1, clamped
        assert d["n_zeros"] <= max(0, d["order"] - 2)


def test_scan_respects_max_zeros():
    r = _run(order=8, max_zeros=2)
    assert all(d["n_zeros"] <= 2 for d in r["designs"])


def test_explicit_order_list():
    r = _run(order=6, orders=[4, 6])
    assert {d["order"] for d in r["designs"]} == {4, 6}


def test_sorted_feasible_first_then_by_loss():
    r = _run(order=8, max_zeros=3)
    keys = [(not d["feasible"], d["il_db"]["max"]) for d in r["designs"]]
    assert keys == sorted(keys)


def test_il_mode_selects_the_sort_key():
    for mode in ("max", "centre", "mean"):
        r = _run(order=7, max_zeros=3, il_mode=mode)
        vals = [d["il_db"][mode] for d in r["designs"] if d["feasible"]]
        assert vals == sorted(vals)


def test_every_design_reports_consistent_loss():
    """The reported loss must be reproducible from the reported zeros."""
    r = _run(order=7, max_zeros=3)
    for d in r["designs"]:
        q = scale_qu(1000.0, 7, d["order"])
        polys = generalized_polynomials(d["order"], 22.0, d["zeros"])
        c, mx, mean = passband_loss(polys, loss_delta(q, FBW))
        assert abs(c - d["il_db"]["centre"]) < 1e-9
        assert abs(mx - d["il_db"]["max"]) < 1e-9
        assert abs(mean - d["il_db"]["mean"]) < 1e-9


def test_reported_zeros_satisfy_the_specs_when_feasible():
    specs = [(om(2330), om(2330), 75.0)]
    r = _run(order=8, specs=specs, max_zeros=4)
    for d in r["designs"]:
        # the scan rescales Q_u per order (scale_qu) before judging specs
        delta = loss_delta(scale_qu(1000.0, 8, d["order"]), FBW)
        polys = generalized_polynomials(d["order"], 22.0, d["zeros"])
        ok = all(s["ok"] for s in evaluate_specs(polys, specs, delta))
        assert ok == d["feasible"], f"flag mismatch at N={d['order']}"


def test_scan_margins_survive_an_independent_dense_evaluation():
    """Regression: the scan used to report margins taken from a 41-point
    grid.  That grid stepped over the dips between the transmission zeros,
    so a design could be listed as 'meets 95 dB' with a margin of +0.0
    while the real response was 1.7 dB short of it."""
    specs = [(om(2350.0), om(2650.0), 60.0)]
    r = _run(order=8, zeros=(1.6, 2.2), specs=specs, max_zeros=4)
    # the scan judges specs on the LOSSY response with Q_u rescaled per
    # order (scale_qu) - the independent truth must use the same delta
    for d in r["designs"]:
        delta = loss_delta(scale_qu(1000.0, 8, d["order"]), FBW)
        polys = generalized_polynomials(d["order"], 22.0, d["zeros"])
        truth = min(stopband_attenuation(polys, lo, hi, 20001, delta=delta)
                    for lo, hi, _db in specs)
        got = min(s["achieved"] for s in d["specs"])
        assert abs(got - truth) < 0.05, f"N={d['order']} margin is optimistic"
        if d["feasible"]:
            assert truth >= 60.0, "feasible design really misses the spec"
            assert d["worst_margin"] >= 0.0


def test_scan_margins_are_not_a_rounding_error():
    """A feasible design must have a real margin, not +1e-8 dB: the scan
    aims GUARD_DB above the requirement, so the knife edge cannot flip the
    verdict from one run to the next."""
    specs = [(om(2330), om(2330), 75.0)]
    r = _run(order=8, zeros=(1.6, 2.2), specs=specs, max_zeros=3)
    feas = [d for d in r["designs"] if d["feasible"]]
    assert feas, "expected feasible designs"
    for d in feas:
        assert d["worst_margin"] >= 0.5 * GUARD_DB, \
            f"N={d['order']} nz={d['n_zeros']} margin {d['worst_margin']:.2e}"
        assert all(s["ok"] for s in d["specs"])


def test_current_design_is_flagged():
    r = _run(order=8, zeros=(1.6, 2.2), max_zeros=4)
    cur = [d for d in r["designs"] if d["is_current"]]
    assert len(cur) == 1
    assert cur[0]["order"] == 8 and cur[0]["n_zeros"] == 2


def test_scan_finds_a_better_design_than_the_starting_one():
    """The whole point: another order / zero count beats the current design."""
    specs = [(om(2330), om(2330), 75.0)]
    r = _run(order=8, zeros=(1.6, 2.2), specs=specs, max_zeros=4)
    cur = next(d for d in r["designs"] if d["is_current"])
    best = next(d for d in r["designs"] if d["feasible"])
    assert best["il_db"]["max"] < cur["il_db"]["max"] - 0.05, (
        f"best {best['il_db']['max']:.3f} vs current {cur['il_db']['max']:.3f}")


def test_fewer_poles_can_win_because_q_rises():
    """Same box: dropping a pole raises Q_u enough to beat the extra order."""
    specs = [(om(2330), om(2330), 75.0)]
    r = _run(order=8, zeros=(1.6, 2.2), specs=specs, max_zeros=4)
    best = next(d for d in r["designs"] if d["feasible"])
    assert best["order"] == 7
    assert best["qu"] > 1000.0


def test_zero_count_zero_is_included_and_unoptimized():
    """When the current design has no zeros, N-1/N/N+1 each carry a
    zero-count-0 design (and it stays unoptimized)."""
    r = _run(order=6, zeros=())   # nz_cur = 0 -> window {0, 1}
    z0 = [d for d in r["designs"] if d["n_zeros"] == 0]
    assert len(z0) == 3                      # one per order
    assert all(d["zeros"] == [] for d in z0)


def test_infeasible_designs_are_reported_not_hidden():
    """A wide, very deep band cannot be met by a low order - it must show up
    as infeasible rather than silently passing.  (A single-frequency spec is
    always satisfiable: a zero parked on it drives attenuation to infinity.)"""
    specs = [(om(2350), om(2650), 95.0)]
    r = _run(order=5, zeros=(1.6,), specs=specs, max_zeros=2)
    assert r["designs"]                      # results exist
    bad = [d for d in r["designs"] if not d["feasible"]]
    assert bad, "expected some designs to fail such a harsh spec"
    for d in bad:
        assert d["worst_margin"] < 0
        polys = generalized_polynomials(d["order"], 22.0, d["zeros"])
        assert not all(s["ok"] for s in evaluate_specs(polys, specs))


def test_two_sided_specs():
    specs = [(om(2400), om(2600), 45.0), (-om(1900), -om(1700), 40.0)]
    r = _run(order=6, zeros=(1.6,), specs=specs, max_zeros=3)
    best = next((d for d in r["designs"] if d["feasible"]), None)
    assert best is not None
    polys = generalized_polynomials(best["order"], 22.0, best["zeros"])
    assert all(s["ok"] for s in evaluate_specs(polys, specs))


def test_scan_time_is_bounded():
    """Guard against a regression that makes the endpoint unusable."""
    import time
    t0 = time.time()
    _run(order=8, zeros=(1.6, 2.2), max_zeros=6)
    dt = time.time() - t0
    assert dt < 30.0, f"scan took {dt:.1f} s"


@pytest.mark.parametrize("order", [4, 5, 6, 7, 8])
def test_scan_works_for_every_order(order):
    specs = [(om(2330), om(2330), 60.0)]
    r = _run(order=order, zeros=(1.6,), specs=specs, max_zeros=3)
    assert r["designs"]
    assert all(d["n_zeros"] <= max(0, d["order"] - 2) for d in r["designs"])
    assert all(np.isfinite(d["il_db"]["max"]) for d in r["designs"])


# --------------------------------------------------------------------------
# CWG cavity Q scaling
# --------------------------------------------------------------------------

def test_cwg_layout_staggers_the_cavities():
    """8 poles -> 4+4, 7 -> 4+3, 9 -> 5+4 (two staggered rows)."""
    from filtersyn.optimizer import cwg_layout
    assert cwg_layout(6) == [3, 3]
    assert cwg_layout(7) == [4, 3]
    assert cwg_layout(8) == [4, 4]
    assert cwg_layout(9) == [5, 4]
    assert cwg_layout(10) == [5, 5]
    for n in range(2, 13):
        assert sum(cwg_layout(n)) == n


def test_volume_model_is_the_classical_rule():
    """Q(7) = 1000*8/7 = 1143, Q(9) = 1000*8/9 = 889."""
    assert scale_qu(1000.0, 8, 7) == pytest.approx(1000 * 8 / 7, rel=1e-12)
    assert scale_qu(1000.0, 8, 9) == pytest.approx(1000 * 8 / 9, rel=1e-12)
    assert scale_qu(1000.0, 8, 8) == pytest.approx(1000.0)


def test_volume_model_matches_geometry_derivation():
    """Hole depth fixed by f0 => cell area ~ 1/N => cavity volume ~ 1/N.

    The rule is only sound because the depth does not follow the pole count;
    this asserts the geometry factor really is the area share.
    """
    from filtersyn.optimizer import cwg_geometry
    for n in (5, 6, 7, 9, 10):
        assert cwg_geometry(n, 8, model="volume") == pytest.approx(8.0 / n)


def test_vs_model_is_more_conservative_than_volume():
    """V/S saturates, so it predicts a smaller spread than raw volume."""
    from filtersyn.optimizer import scale_qu as sq
    for n in (5, 6, 7, 9, 10):
        v = sq(1000.0, 8, n, model="volume")
        s = sq(1000.0, 8, n, model="vs")
        assert abs(s - 1000.0) < abs(v - 1000.0)
    # fewer poles still means a higher Q, more poles a lower one
    assert sq(1000.0, 8, 7, model="vs") > 1000.0
    assert sq(1000.0, 8, 9, model="vs") < 1000.0


def test_q_scaling_is_transitive():
    """Scaling 8 -> 7 -> 6 equals scaling 8 -> 6 directly."""
    assert scale_qu(scale_qu(1000.0, 8, 7), 7, 6) == pytest.approx(
        scale_qu(1000.0, 8, 6), rel=1e-12)


def test_qu_table_reports_layout_and_ratio():
    from filtersyn.optimizer import qu_table
    t = {r["order"]: r for r in qu_table(1000.0, 8, [7, 8, 9])}
    assert set(t) == {7, 8, 9}
    assert t[8]["is_ref"] is True
    assert t[7]["is_ref"] is False
    assert t[7]["layout"] == "4+3" and t[9]["layout"] == "5+4"
    assert t[7]["ratio"] == pytest.approx(8 / 7, rel=1e-12)
    assert t[9]["ratio"] == pytest.approx(8 / 9, rel=1e-12)


def test_explore_reports_the_q_table_it_used():
    r = _run(order=8, max_zeros=2)
    t = {d["order"]: d for d in r["qu_table"]}
    assert r["qu_model"] == "volume"
    assert set(t) == set(r["orders"])
    for d in r["designs"]:
        assert d["qu"] == pytest.approx(t[d["order"]]["qu"], rel=1e-12)


def test_explore_honours_the_vs_model():
    r = _run(order=8, max_zeros=1, qu_model="vs")
    assert r["qu_model"] == "vs"
    t = {d["order"]: d for d in r["qu_table"]}
    for d in r["designs"]:
        assert d["qu"] == pytest.approx(t[d["order"]]["qu"], rel=1e-12)
    assert t[7]["qu"] < scale_qu(1000.0, 8, 7)      # more conservative
