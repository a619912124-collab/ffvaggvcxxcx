"""Tests for the aggressive space-mapping (ASM) closed loop.

The stand-in fine model below is built out of the PHYSICS of the real problem
rather than out of convenient numbers:

  * a resonator knob moves its own resonance by ~600 MHz/mm - the measured
    sensitivity of the user's 0181 model (+0.1 mm -> 35-60 MHz, blind hole
    depth 4 mm at f0);
  * a coupling window moves its coupling exponentially in the window width;
  * a tap moves the external coupling linearly.

and the loop is started from a design that is genuinely mistuned (the
resonators up to ~200 MHz off), which is the case the whole exercise exists
for.  Nothing here needs a live HFSS.

The section numbers in comments refer to 《空间映射在滤波器优化中的应用_整理
与总结》; the equations quoted as (15.x) are from Cameron, Kudsia & Mansour,
*Microwave Filters for Communication Systems*, §15.3, pp. 496-504 - the
original ASM reference the implementation is read against.
"""
import numpy as np
import pytest

from filtersyn.generalized import synthesize_general
from filtersyn.hfss.spacemap import (CoarseSpace, SpaceMapping, gauge_fix,
                                     coarse_space_from_binding, pick_nz,
                                     MAX_SELF_M,
                                     WRITE_GRID_MM)

F0 = 2.5e9
FBW = 0.08
BW = FBW * F0
N = 8

R_STAR = 4.0          # mm, blind hole depth
W_STAR = 0.50         # mm, coupling window
IN_STAR = 1.00        # mm, tap
F_SENS = -600.0       # MHz per mm of resonator knob
K_BETA = 2.0          # 1/mm, coupling window exponential
T_SENS = 0.80         # 1/mm, tap -> external coupling


def _target_matrix():
    return np.asarray(synthesize_general(N, 22.0, [], "folded").matrix, float)


def self_coupling(det_mhz):
    """Resonator detuning (MHz) -> normalised M[i,i].  Exact, not linearised."""
    f_i = F0 + det_mhz * 1e6
    return (F0 / f_i - f_i / F0) / FBW


class Stand:
    """A stand-in fine model: geometry -> coupling matrix -> s2p.

    `sim(x)` is what a real round would produce after HFSS + MVF extraction.
    It is nonlinear in every family, so the loop cannot cheat by being linear.
    """

    def __init__(self, M_target, cross=0.0):
        self.t = M_target
        self.cross = cross          # cross-sensitivity, resonator i -> i+1
        self.calls = 0
        self.x_star = {}
        for i in range(1, N + 1):
            self.x_star[f"r{i}"] = R_STAR
        for i in range(1, N):
            self.x_star[f"r{i}r{i+1}"] = W_STAR
        self.x_star["in1"] = IN_STAR
        self.x_star["in2"] = IN_STAR

    def sim(self, x):
        self.calls += 1
        n2 = N + 2
        M = np.zeros((n2, n2))
        for i in range(1, N + 1):
            d = F_SENS * (x[f"r{i}"] - R_STAR)
            if self.cross and i < N:
                d += self.cross * F_SENS * (x[f"r{i+1}"] - R_STAR)
            M[i, i] = self_coupling(d)
        for i in range(1, N):
            w = x[f"r{i}r{i+1}"] - W_STAR
            M[i, i + 1] = M[i + 1, i] = self.t[i, i + 1] * np.exp(K_BETA * w)
        M[0, 1] = M[1, 0] = self.t[0, 1] * (1.0 + T_SENS * (x["in1"] - IN_STAR))
        M[N, N + 1] = M[N + 1, N] = self.t[N, N + 1] * (
            1.0 + T_SENS * (x["in2"] - IN_STAR))
        return M

    def mistuned(self, seed=3, spread=0.33):
        """A starting design with the resonators up to +/-200 MHz off."""
        rng = np.random.default_rng(seed)
        x = dict(self.x_star)
        for i in range(1, N + 1):
            x[f"r{i}"] += spread * rng.uniform(-1, 1)
        for i in range(1, N):
            x[f"r{i}r{i+1}"] += 0.05 * spread * rng.uniform(-1, 1)
        x["in1"] += 0.15 * rng.uniform(-1, 1)
        x["in2"] += 0.15 * rng.uniform(-1, 1)
        return x


def _write_s2p(M, path, npts=601, span=0.10, header="# HZ S MA R 50",
               freq_div=1.0):
    """Write a coupling matrix out as a Touchstone file the way HFSS would.

    `header` and `freq_div` exist to reproduce an export whose unit is lost:
    pass a comment instead of an option line and divide the frequency column by
    1e9, and the file holds GHz numbers that nothing declares.

    Three traps live here, and each silently produces a *plausible* s2p that
    extracts to nonsense, so they are worth naming:

      * Touchstone `MA` carries the phase in DEGREES.  Writing radians makes
        every curve look reasonable and the extraction return NaN.
      * HFSS writes the full 2-port (9 columns).  An s2p with S22 = 0 is not a
        two-port and Y22 is undefined.
      * the port rows of C are ZERO (the source/load carry G = 1, not C).
        Giving them C = 1 describes a different network, and the extraction
        then fits it perfectly - to a matrix that is not the one written.
    """
    f = np.linspace(F0 * (1 - span), F0 * (1 + span), npts)
    om = (f / F0 - F0 / f) / FBW
    n2 = M.shape[0]
    g = np.zeros((n2, n2))
    g[0, 0] = g[-1, -1] = 1.0
    c = np.eye(n2)
    c[0, 0] = c[-1, -1] = 0.0
    rows = []
    for k in range(f.size):
        ap = np.linalg.inv(g + 1j * om[k] * c + 1j * M)
        s11 = -1.0 + 2.0 * ap[0, 0]
        s21 = 2.0 * ap[-1, 0]
        s12 = 2.0 * ap[0, -1]
        s22 = -1.0 + 2.0 * ap[-1, -1]

        def ma(z):
            return f"{abs(z):.10e} {np.degrees(np.angle(z)):.10e}"
        rows.append(f"{f[k] / freq_div:.10e} {ma(s11)} {ma(s21)} "
                    f"{ma(s12)} {ma(s22)}\n")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"! test\n{header}\n")
        fh.writelines(rows)
    return f


def _space():
    """The coarse space for the 8th-order folded filter: 2N+1 = 17 entries."""
    c = CoarseSpace(BW, F0)
    for i in range(1, N + 1):
        c.add(f"r{i}", "self", i, i, group="谐振器", label=f"腔{i}失谐")
    for i in range(1, N):
        c.add(f"r{i}r{i+1}", "coup", i, i + 1, group="耦合窗",
              label=f"腔{i}↔腔{i+1}")
    c.add("in1", "ext", 0, 1, group="端口", label="端口1")
    c.add("in2", "ext", N, N + 1, group="端口", label="端口2")
    return c


def _drive(stand, space, x0, rounds=8, tol_db=None, jac="diag"):
    """Run the loop the way the GUI does.  Returns (x, log, solves).

    `jac` is the initial-Jacobian strategy.  "diag" is the default and is the
    one the GUI offers first: ONE probe with every knob moved, keep only the
    diagonal of the measured ratio (the independence assumption).
    """
    sm = SpaceMapping(space)
    sm.set_target(stand.t)
    x = dict(x0)
    log, solves = [], 0

    def fine(xv):
        nonlocal solves
        solves += 1
        return stand.sim(xv)

    for _ in range(rounds):
        M_meas = fine(x)                       # step 2: fine model
        x_c = sm.extract_xc(M_meas, stand.t)   # step 3: PE
        sm.commit(x, x_c)                      # step 4: Broyden
        rms = sm.rms_mhz()
        log.append({"rms_mhz": rms, "solves": solves})
        if not sm.has_jacobian():              # first round: initial B
            sm.seed_from_prior()
            batches = ([list(space.vars)] if jac == "diag"
                       else [[v] for v in space.vars] if jac == "full"
                       else list(space.groups.values()))
            for batch in batches:
                xp = dict(x)
                for var in batch:
                    xp[var] = x[var] + 0.05
                xc_p = sm.extract_xc(fine(xp), stand.t)
                for var in batch:
                    sm.add_probe(space.index(var), 0.05, xc_p,
                                 whole_column=(len(batch) == 1))
        if rms < 0.05:
            break
        dx, info = sm.predict()                # step 2: predict
        if info.get("settled"):
            break
        x = {v: x[v] + dx[k] for k, v in enumerate(space.vars)}
    return x, log, solves


# ------------------------------------------------------------ the x_c units
def test_the_diagonal_entry_is_the_detuning_in_mhz():
    """§2.1: x_c is the coupling matrix in MHz; the diagonal IS the detuning.

    dOmega = 2 df / BW near f0, so M[i,i] = -2 (f_i - f0)/BW.  The sign is
    chosen so that "bigger = tuned higher", which is what the table shows.
    """
    c = CoarseSpace(BW, F0)
    c.add("r1", "self", 1, 1)
    M = np.zeros((N + 2, N + 2))
    for det in (-240.0, -60.0, 0.0, 60.0, 240.0):
        M[1, 1] = self_coupling(det)
        assert c.vector(M)[0] == pytest.approx(det, abs=1e-6)


def test_all_three_families_land_on_one_scale():
    """A resonator, a window and a tap have to be comparable in x_c.

    In millimetres they differ by ~25x (2.5 / 0.1 / 1.0); in MHz they sit next
    to each other, which is what makes one probe per family sensible.
    """
    t = _target_matrix()
    c = _space()
    v = c.vector(t)
    assert np.all(np.abs(v) < 400.0)          # no family runs away
    assert np.max(np.abs(v)) > 20.0           # and none is numerically zero
    assert len(c) == 2 * N + 1


# --------------------------------------------------------------------- gauge
def test_gauge_fix_removes_a_pure_sign_flip():
    """A sign flip of one node is not a modelling error - it is bookkeeping.

    Left unfixed it shows up as a huge residual and step 2 walks the design
    the wrong way, so it has to be undone before the residual is formed.
    """
    t = _target_matrix()
    s = np.ones(N + 2)
    s[3] = s[7] = -1.0
    flipped = np.outer(s, s) * t
    fixed, signs, err = gauge_fix(flipped, t)
    assert np.allclose(fixed, t, atol=1e-12)
    assert np.allclose(signs, s)
    assert err < 1e-20


def test_gauge_fix_leaves_a_really_different_matrix_alone():
    """...but it must not be able to manufacture agreement.

    A detuned matrix is a real residual; no sign pattern may hide it.
    """
    t = _target_matrix()
    off = t.copy()
    off[2, 2] += 0.9
    _fixed, _s, err = gauge_fix(off, t)
    assert err > 0.1


# ------------------------------------------------------------- Broyden update
def test_broyden_satisfies_the_secant_condition():
    """§3: after the update B must reproduce the change that was measured."""
    stand = Stand(_target_matrix())
    c = _space()
    sm = SpaceMapping(c)
    sm.set_target(stand.t)
    x0 = stand.x_star
    x1 = dict(x0)
    for i in range(1, N + 1):
        x1[f"r{i}"] += 0.2

    sm.commit(x0, sm.extract_xc(stand.sim(x0), stand.t))
    sm.seed_from_prior()
    xc1 = sm.extract_xc(stand.sim(x1), stand.t)
    dx_f = np.array([x1[v] - x0[v] for v in c.vars])
    dx_c = xc1 - sm.x_c
    sm.commit(x1, xc1)
    # B_new dx_f == dx_c, to solver precision
    assert np.allclose(sm.B @ dx_f, dx_c, atol=1e-6)


def test_our_broyden_update_is_the_textbook_formula():
    """Our update and eq. (15.21) of the book are the same equation.

    Cameron/Kudsia/Mansour §15.3.1.2 writes the rank-1 update as
        B^(j+1) = B^(j) + f^(j+1) h^(j)^T / (h^(j)^T h^(j)),  f = x_c - x_c*,
    whereas `commit` writes the numerator as (dx_c - B dx_f).  These are not
    merely close - they are identically equal whenever dx_f is the ASM step,
    because eq. (15.19) fixes B dx_f = x_c* - x_c, so

        dx_c - B dx_f = (x_c_new - x_c) - (x_c* - x_c) = x_c_new - x_c*.

    Pinning this is what lets the implementation be read against the book line
    by line.  (Our form is the strictly more general one: it still satisfies the
    secant condition when the step was clipped by a travel cap or damped by
    lambda, where the book's numerator alone would not.)
    """
    c = _space()
    sm = SpaceMapping(c)
    sm.set_target(_target_matrix())
    x0 = {v: 1.0 for v in c.vars}
    sm.commit(x0, np.zeros(len(c)))                 # x_f = x0, x_c = 0
    c_star = sm.x_c_star.copy()

    rng = np.random.default_rng(4)
    B0 = 200.0 * np.eye(len(c)) + rng.normal(0.0, 5.0, (len(c), len(c)))
    sm.B = B0.copy()

    # the ASM step: B h = x_c* - x_c  (eq. 15.18-15.19)
    h = np.linalg.solve(B0, sm.residual())
    x1 = {v: x0[v] + h[k] for k, v in enumerate(c.vars)}
    # A fresh measurement at the new point.  It has to be one the loop would
    # actually accept: B predicted c_star for this step, so the measured x_c is
    # c_star plus measurement noise.  Feeding a wildly different x_c on purpose
    # (say, random around zero) trips the extraction-jump gate, which
    # deliberately SKIPS the update - that gate is right, and pinning (15.21)
    # against a skipped update is not what this test is about.
    x_c_new = c_star + rng.normal(0.0, 2.0, len(c))
    sm.commit(x1, x_c_new)
    assert not np.allclose(sm.B, B0), \
        "the update was skipped - the jump gate fired, nothing was pinned"

    f_new = x_c_new - c_star                        # f^(j+1) = x_c^(j+1) - x_c*
    textbook = B0 + np.outer(f_new, h) / (h @ h)    # eq. (15.21)
    assert np.allclose(sm.B, textbook, atol=1e-9)


def test_a_step_below_the_noise_floor_does_not_update_b():
    """§8: fine-model mesh noise must not be fed into the secant update.

    A step so small that dx_c is mostly noise would otherwise rotate B towards
    a random direction and the loop would then walk away from the solution.
    """
    stand = Stand(_target_matrix())
    c = _space()
    sm = SpaceMapping(c)
    sm.set_target(stand.t)
    x0 = stand.x_star
    sm.commit(x0, sm.extract_xc(stand.sim(x0), stand.t))
    sm.seed_from_prior()
    B0 = sm.B.copy()
    x1 = dict(x0)
    x1["r1"] += 1e-5                      # below the 2e-3 mm guard
    assert sm.commit(x1, sm.extract_xc(stand.sim(x1), stand.t)) is None
    assert np.allclose(sm.B, B0)


# --------------------------------------------------------------- convergence
@pytest.mark.parametrize("seed", [3, 5, 7, 11])
def test_asm_converges_from_a_mistuned_start(seed):
    """The whole point: a badly mistuned design comes back in a few solves.

    §7 reports 3-6 fine-model evaluations for the classical filter cases; this
    stand-in starts with the resonators up to 200 MHz off, which is worse.
    """
    stand = Stand(_target_matrix())
    c = _space()
    x, log, solves = _drive(stand, c, stand.mistuned(seed=seed, spread=0.33))
    assert log[-1]["rms_mhz"] < 1.0, log
    assert solves <= 6, (solves, log)
    # and the geometry really is back at the design the target matrix wants
    worst = max(abs(x[v] - stand.x_star[v]) for v in c.vars)
    assert worst < 0.05, worst


def test_one_solve_per_round_after_the_first():
    """ASM spends every solve on moving the design - no separate sampling."""
    stand = Stand(_target_matrix())
    c = _space()
    x, log, solves = _drive(stand, c, stand.mistuned(seed=3, spread=0.33))
    after = [r["solves"] for r in log]
    deltas = [b - a for a, b in zip(after, after[1:])]
    # the first gap carries the ONE initial-Jacobian probe plus the next
    # round's own base solve.  Every gap after that is exactly one.
    assert deltas[0] == 2, deltas
    assert all(d == 1 for d in deltas[1:]), deltas
    assert solves == 1 + 1 + (len(log) - 1), (solves, log)


def test_a_single_all_knobs_probe_matches_three_family_probes():
    """The independence assumption is enough - the extra probes buy nothing.

    Both strategies set the off-diagonals to zero and both read the diagonal
    from a measurement, so the only question is whether moving one family at a
    time separates anything that moving everything at once does not.  It does
    not: the trajectories are identical to the printed digit, and the family
    probes cost two extra solves for it.  This pins that, so nobody adds the
    probes back on intuition.
    """
    for seed in (3, 7):
        for cross in (0.0, 0.25):
            a = Stand(_target_matrix(), cross=cross)
            b = Stand(_target_matrix(), cross=cross)
            c1, c2 = _space(), _space()
            x0 = a.mistuned(seed=seed, spread=0.33)
            _, log_d, s_d = _drive(a, c1, dict(x0), jac="diag")
            _, log_g, s_g = _drive(b, c2, dict(x0), jac="group")
            assert [round(r["rms_mhz"], 9) for r in log_d] == \
                   [round(r["rms_mhz"], 9) for r in log_g], (seed, cross)
            # 2 solves cheaper (one per family -> one for all of them)
            assert s_g - s_d == len(c1.groups) - 1, (seed, cross, s_d, s_g)


def test_cross_sensitivity_is_picked_up_by_broyden():
    """A real iris moves its neighbours too; B has to learn that off-diagonal."""
    stand = Stand(_target_matrix(), cross=0.25)
    c = _space()
    x, log, solves = _drive(stand, c, stand.mistuned(seed=3, spread=0.25))
    assert log[-1]["rms_mhz"] < 1.0, log
    assert solves <= 10, (solves, log)


# ------------------------------------------------------------- trust region
def test_a_bad_round_shrinks_the_trust_region_but_still_updates_b():
    """§4 TRASM: reject the step, keep the measurement.

    The (dx_f, dx_c) pair from a rejected round is real information - throwing
    it away is what makes SM stall - so only the travel budget is rolled back.
    """
    c = _space()
    sm = SpaceMapping(c)
    sm.set_target(_target_matrix())
    sm.commit({v: 1.0 for v in c.vars}, np.zeros(len(c)))
    sm.seed_from_prior()
    tr0 = sm.tr
    vd = sm.verdict(prev_rms=10.0, new_rms=20.0)      # got worse
    assert vd["accepted"] is False
    assert sm.tr < tr0
    assert sm.stalled == 1
    assert sm.needs_rebuild() is False
    sm.verdict(prev_rms=20.0, new_rms=25.0)           # worse again
    assert sm.needs_rebuild() is True


def test_a_good_round_keeps_the_trust_region_open():
    c = _space()
    sm = SpaceMapping(c)
    sm.set_target(_target_matrix())
    sm.commit({v: 1.0 for v in c.vars}, np.zeros(len(c)))
    sm.tr = 0.5
    vd = sm.verdict(prev_rms=10.0, new_rms=1.0)
    assert vd["accepted"] is True
    assert sm.tr > 0.5
    assert sm.stalled == 0


# ---------------------------------------------------------------- step size
def test_a_step_below_the_write_grid_settles_rather_than_being_discarded():
    """Variables are written with 4 decimals: 1e-4 mm is the resolution.

    A correction below that is rounded straight back to the value HFSS already
    holds, the solve becomes a cache hit, and the loop spins forever looking
    alive.  Either promote it if the model still says it helps, or stop.
    """
    c = _space()
    sm = SpaceMapping(c)
    sm.set_target(_target_matrix())
    x0 = {v: 1.0 for v in c.vars}
    sm.commit(x0, np.zeros(len(c)))
    sm.seed_from_prior()
    # a residual so small the step lands under the grid
    sm.x_c = sm.x_c_star - 1e-9
    dx, info = sm.predict()
    assert info["settled"] is True
    assert np.max(np.abs(dx)) <= WRITE_GRID_MM


def test_travel_caps_are_honoured():
    """The ceiling the user typed is a real ceiling on one round's move."""
    c = _space()
    sm = SpaceMapping(c)
    t = _target_matrix()
    sm.set_target(t)
    sm.commit({v: 1.0 for v in c.vars}, np.zeros(len(c)))
    sm.seed_from_prior()
    # a big residual, so the step wants to be big
    sm.x_c = np.zeros(len(c))
    caps = {v: 0.05 for v in c.vars}
    dx, _info = sm.predict(caps=caps)
    assert np.max(np.abs(dx)) <= 0.05 + 1e-12


# ------------------------------------------------------------------ port row
def test_the_port_entry_is_m01_not_the_source_load_path():
    """The tap drives M[0,1] / M[N,N+1].

    M[0,N+1] is the source-load path and is a STRUCTURAL ZERO in a folded
    topology.  Reading the port from there produced two rows of "target 0.0,
    measured 0.0, diff 0.0" on the real 0181 model and left the external-Q
    check dead (1/0).  The coarse space is where that choice now lives, so it
    is pinned here.
    """
    c = _space()
    kinds = {(k, i, j) for (k, i, j, _lab) in c.entries}
    assert ("ext", 0, 1) in kinds
    assert ("ext", N, N + 1) in kinds
    assert not any(k == "ext" and (i, j) == (0, N + 1)
                   for (k, i, j, _lab) in c.entries)


def test_coarse_space_from_binding_needs_explicit_indices():
    """The roles carry i/j: parsing "m12" back apart is ambiguous at order 10."""
    roles = [{"key": "f1", "kind": "res", "i": 1, "j": 1, "expect": "r1",
              "label": "腔1"},
             {"key": "m12", "kind": "coup", "i": 1, "j": 2, "expect": "r1r2",
              "label": "腔1↔腔2"},
             {"key": "in1", "kind": "tap", "i": 0, "j": 1, "expect": "in1",
              "label": "端口1"}]
    binding = {"f1": "r1", "m12": "r1r2", "in1": "in1"}
    c = coarse_space_from_binding(["r1", "r1r2", "in1"], binding, roles, BW)
    assert [e[0] for e in c.entries] == ["self", "coup", "ext"]
    assert [e[1:3] for e in c.entries] == [(1, 1), (1, 2), (0, 1)]
    assert set(c.groups) == {"谐振器", "耦合窗", "端口"}


# ------------------------------------------------------------ end-to-end s2p
def test_the_full_chain_runs_on_real_s2p_files(tmp_path, monkeypatch):
    """The integration the GUI actually performs: s2p -> MVF -> x_c -> step.

    `simulate` re-generates the s2p from the variables it is given - a fake
    that hands back the same file every time would make every probe return
    dx_c = 0 and the test would pass on a Jacobian that is identically zero.
    """
    from filtersyn import gui_server as gs

    t = _target_matrix()
    stand = Stand(t)
    c = _space()
    x0 = stand.mistuned(seed=3, spread=0.15)

    class FakeHFSS:
        ok = True
        calls = 0

        def simulate(self, variables, path, setup=None, sweep=None):
            FakeHFSS.calls += 1
            _write_s2p(stand.sim({v: float(variables[v]) for v in c.vars}), path)
            return True, "ok"

        def set_variables(self, vals):
            return len(vals)

    gs.last_synthesis.clear()
    gs.last_synthesis.update({"f0": F0, "f1": F0 * (1 - FBW / 2),
                              "f2": F0 * (1 + FBW / 2), "fbw": FBW,
                              "order": N, "bw": BW, "zeros": [],
                              "matrix": t.tolist()})

    binding = {}
    for i in range(1, N + 1):
        binding[f"f{i}"] = f"r{i}"
    for i in range(1, N):
        binding[f"m{i}{i+1}"] = f"r{i}r{i+1}"
    binding["in1"] = "in1"
    binding["in2"] = "in2"

    monkeypatch.setattr(gs, "_HFSS", FakeHFSS())
    gs._SM = None
    out = gs._hfss_sm_round({"variables": dict(x0), "active": c.vars,
                             "binding": binding, "reset": True,
                             "dry_run": True})
    assert out["ok"], (out.get("message"), out.get("log"))
    # 1 fine solve + ONE initial-Jacobian probe (all knobs, diagonal kept)
    assert FakeHFSS.calls == 2, out.get("log")
    assert out["rms_mhz"] > 1.0                  # the mistuned design is far off
    assert len(out["report"]) == 2 * N + 1
    moved = max(abs(out["step"][v] - x0[v]) for v in c.vars)
    assert moved > 1e-3, "首轮必须给出可观的修正量"
    # every probed column now carries a measured sensitivity
    assert all(r["sens_mhz_per_mm"] is not None for r in out["report"])
    # ...and the measured magnitude is the physical one, not a guess
    r1 = [r for r in out["report"] if r["var"] == "r1"][0]
    assert abs(abs(r1["sens_mhz_per_mm"]) - abs(F_SENS)) < 0.3 * abs(F_SENS)

    # the PE engine is selectable and reported; the default is the high-order
    # VFSp path (vfsp.py), which is the one that does not invent a parasitic
    # cavity when the assumed zero count is wrong
    assert out["engine"] == "vfsp", out.get("engine")
    assert "VFSp" in out["engine_label"]
    gs._SM = None
    out2 = gs._hfss_sm_round({"variables": dict(x0), "active": c.vars,
                              "binding": binding, "reset": True,
                              "dry_run": True, "engine": "mvf"})
    assert out2["ok"], (out2.get("message"), out2.get("log"))
    assert out2["engine"] == "mvf"
    assert out2["rms_mhz"] > 1.0


def test_the_s2p_round_trip_is_exact_within_one_bandwidth(tmp_path):
    """How far the PE can be trusted - the number the whole loop lives on.

    MVF is a measurement, not an identity: it recovers the matrix exactly
    while every resonance still shows up in the swept band, and it degrades
    once the detuning grows past roughly one bandwidth.  The loop does not
    care about the second regime (it walks out of it in a round or two), but
    the driver has to warn instead of trusting a bad extraction, so the limit
    is pinned here rather than guessed at.
    """
    from filtersyn.hfss import mvf

    t = _target_matrix()
    stand = Stand(t)
    for spread in (0.10, 0.20):
        x = stand.mistuned(seed=5, spread=spread)
        M = stand.sim(x)
        p = tmp_path / f"rt{spread}.s2p"
        _write_s2p(M, str(p))
        res = mvf.mvf_from_s2p(str(p), N, 0, F0, BW)
        got, _signs, _err = gauge_fix(np.real(np.asarray(res["matrix"])), M)
        assert np.max(np.abs(got - M)) < 1e-3, (spread, res["rms"])


def _binding():
    """The binding table the GUI builds: synthesis DOF -> HFSS variable."""
    b = {}
    for i in range(1, N + 1):
        b[f"f{i}"] = f"r{i}"
    for i in range(1, N):
        b[f"m{i}{i+1}"] = f"r{i}r{i+1}"
    b["in1"] = "in1"
    b["in2"] = "in2"
    return b


class _CountingHFSS:
    """A fine model that counts solves and can be told to stop mid-round."""

    def __init__(self, stand, space):
        self.stand, self.space = stand, space
        self.ok = True
        self.calls = 0
        self.written = {}
        self.stop_after = None      # request the stop once N solves are done

    def simulate(self, variables, path, setup=None, sweep=None):
        self.calls += 1
        _write_s2p(self.stand.sim({v: float(variables[v])
                                   for v in self.space.vars}), path)
        if self.stop_after is not None and self.calls >= self.stop_after:
            from filtersyn import gui_server as gs
            gs._SM_STOP["on"] = True
        return True, "ok"

    def set_variables(self, vals):
        self.written.update(vals)
        return len(vals)


def test_a_stop_request_stops_every_further_solve(tmp_path, monkeypatch):
    """Stopping is cooperative, and the part that matters is the probes.

    A solve already handed to HFSS runs to completion - that cannot be helped.
    What the flag buys is that no FURTHER solve is started, including the
    remaining Jacobian probes of the round in flight: with per-variable
    probing at order 8 that is 16 solves x 30-40 s the user gets back.
    """
    from filtersyn import gui_server as gs

    t = _target_matrix()
    stand = Stand(t)
    c = _space()
    x0 = stand.mistuned(seed=3, spread=0.15)
    binding = _binding()
    hfss = _CountingHFSS(stand, c)
    monkeypatch.setattr(gs, "_HFSS", hfss)

    gs.last_synthesis.clear()
    gs.last_synthesis.update({"f0": F0, "f1": F0 * (1 - FBW / 2),
                              "f2": F0 * (1 + FBW / 2), "fbw": FBW,
                              "order": N, "bw": BW, "zeros": [],
                              "matrix": t.tolist()})
    gs._SM = None
    gs._SM_STOP["on"] = False

    # --- (a) stopped before the round starts: no solve at all --------------
    # (reset=true is "start again", which clears the flag - see (c))
    # reset=true means "the user pressed start again", which clears the flag -
    # so the case that must not run anything is a CONTINUING round.
    assert gs.hfss_request({"action": "stop"})["stopped"] is True
    out = gs._hfss_sm_round({"variables": dict(x0), "active": c.vars,
                             "binding": binding, "reset": False,
                             "dry_run": True})
    assert out["ok"] and out["stopped"], out.get("log")
    assert hfss.calls == 0, "停止后不应再启动任何求解"
    # the design is returned untouched - nothing was measured, so nothing moves
    assert max(abs(out["step"][v] - x0[v]) for v in c.vars) < 1e-12

    # --- (b) stopped mid-round: the remaining probes are dropped ----------
    gs._SM = None
    gs._SM_STOP["on"] = False
    hfss.calls = 0
    hfss.stop_after = 2                       # base + the first probe
    out = gs._hfss_sm_round({"variables": dict(x0), "active": c.vars,
                             "binding": binding, "reset": True,
                             "jac_init": "full", "dry_run": True})
    assert out["ok"] and out["stopped"], out.get("log")
    # 1 base + 1 probe instead of 1 + 17
    assert hfss.calls == 2, hfss.calls
    assert any("停止" in s for s in out["log"])

    # --- (c) starting a new loop clears the flag --------------------------
    gs._SM = None
    hfss.calls = 0
    hfss.stop_after = None
    out = gs._hfss_sm_round({"variables": dict(x0), "active": c.vars,
                             "binding": binding, "reset": True,
                             "dry_run": True})
    assert out["ok"] and not out["stopped"]
    assert gs._SM_STOP["on"] is False


def test_apply_writes_the_optimised_values_without_simulating(monkeypatch):
    """The write-back button: land the best geometry without paying a solve.

    Neither a preview loop nor a round that reaches the tolerance writes
    anything, so without this the best point found stays on the page and never
    reaches HFSS.
    """
    from filtersyn import gui_server as gs

    stand = Stand(_target_matrix())
    c = _space()
    hfss = _CountingHFSS(stand, c)
    monkeypatch.setattr(gs, "_HFSS", hfss)

    out = gs.hfss_request({"action": "apply",
                           "variables": {"r1": 4.51234, "r2": 4.6}})
    assert out["ok"] and out["written"] == 2, out
    assert abs(hfss.written["r1"] - 4.51234) < 1e-12
    assert hfss.calls == 0, "写入不得触发任何仿真"

    # a junk entry is skipped rather than crashing the write
    out = gs.hfss_request({"action": "apply",
                           "variables": {"r1": 4.5, "bad": "x"}})
    assert out["ok"] and out["written"] == 1 and "bad" not in hfss.written

    # ...and it says so instead of silently writing nothing
    out = gs.hfss_request({"action": "apply", "variables": {}})
    assert not out["ok"] and "变量" in out["message"]


# ------------------------------------------------- a broken measurement
def test_a_non_physical_extraction_is_not_a_matrix():
    """|M| <= ~1 or it is not a coupling matrix at all (see MAX_ABS_M)."""
    from filtersyn.hfss.spacemap import is_physical_matrix, MAX_ABS_M

    assert is_physical_matrix(_target_matrix())
    assert is_physical_matrix(np.zeros((N + 2, N + 2)))
    # what an s2p read with the frequency unit lost produces: entries of 1e10
    blown = np.zeros((N + 2, N + 2))
    blown[1, 1] = 1.233e10
    blown[1, 2] = blown[2, 1] = 4.98e8
    assert not is_physical_matrix(blown)
    assert not is_physical_matrix(np.full((3, 3), MAX_ABS_M * 1.01))
    assert is_physical_matrix(np.full((3, 3), MAX_ABS_M * 0.99))
    for bad in (np.full((3, 3), np.nan), np.full((3, 3), np.inf)):
        assert not is_physical_matrix(bad), "NaN / inf 不是矩阵"


def test_an_unmeasured_response_is_not_a_zero_db_match():
    """`resp_dev_db` gates convergence, so "not measured" must stay None.

    The bug this pins reported "响应已达标（0.000 dB < 0.05 dB）" - a clean
    convergence - on a round whose extracted matrix had 1e23 entries.  The
    empty in-band mask that caused it came from an s2p read 1e9 too low, but
    the reason it went unnoticed is here: `dev.get("s21_max", 0.0)` and friends
    turned "no samples" into "a perfect match".
    """
    from filtersyn.gui_server import _resp_dev_db

    assert _resp_dev_db(None) is None
    assert _resp_dev_db({}) is None
    assert _resp_dev_db({"n": 0}) is None, "带内无采样点 != 0 dB 偏差"
    assert _resp_dev_db({"n": 40}) is None, "有采样点但没有偏差值 != 0 dB"
    assert _resp_dev_db({"n": 40, "s21_max": 1.2, "s11_max": 0.3}) == 1.2
    assert _resp_dev_db({"n": 40, "s11_max": 0.3}) == 0.3
    # a genuine zero still reads as zero - the guard is about "missing"
    assert _resp_dev_db({"n": 40, "s21_max": 0.0, "s11_max": 0.0}) == 0.0
    # because it is a real measurement, it MUST NOT be falsy
    assert _resp_dev_db({"n": 40, "s21_max": 0.0}) is not None


def test_an_s2p_that_lost_its_unit_is_rescued_and_steps_normally(
        tmp_path, monkeypatch):
    """End to end: the failure that produced a 3e23 MHz residual.

    The export declares no unit and carries GHz numbers.  A naive reader hands
    MVF a grid 1e9 too small -> a "coupling matrix" of 1e10 entries, a residual
    of 1e23 MHz, a step solved from it, and - because the in-band mask came out
    empty - the message "响应已达标（0.000 dB < 0.05 dB）".

    The fix no longer *refuses* that file: HFSS's own band (known to the loop)
    disambiguates GHz from Hz, so the round rescues the unit, reads the s2p
    correctly, and steps with a physical matrix instead of grinding to a halt
    every round.
    """
    from filtersyn import gui_server as gs

    t = _target_matrix()
    stand = Stand(t)
    c = _space()
    x0 = stand.mistuned(seed=3, spread=0.15)

    class BadExportHFSS:
        ok = True
        calls = 0
        written = {}

        def simulate(self, variables, path, setup=None, sweep=None):
            BadExportHFSS.calls += 1
            _write_s2p(stand.sim({v: float(variables[v]) for v in c.vars}),
                       path, header="! no option line here", freq_div=1e9)
            return True, "ok"

        def set_variables(self, vals):
            BadExportHFSS.written.update(vals)
            return len(vals)

    gs.last_synthesis.clear()
    gs.last_synthesis.update({"f0": F0, "f1": F0 * (1 - FBW / 2),
                              "f2": F0 * (1 + FBW / 2), "fbw": FBW,
                              "order": N, "bw": BW, "zeros": [],
                              "matrix": t.tolist()})
    monkeypatch.setattr(gs, "_HFSS", BadExportHFSS())
    gs._SM = None
    gs._SM_STOP["on"] = False

    out = gs._hfss_sm_round({"variables": dict(x0), "active": c.vars,
                             "binding": _binding(), "reset": True})
    assert out["ok"], out
    # the rescue must have fired: a unit-less GHz export is read correctly
    assert any("自动换算" in m for m in out.get("log", [])), out.get("log")
    # and it must NOT have produced the garbage 1e23 MHz residual
    assert out["rms_mhz"] < 1e3, out
    assert BadExportHFSS.calls == 2, "base + 首轮 diag 雅可比探针各一次"
    # the round legitimately moves the design now (the extraction is physical),
    # so we only guard against the GARBAGE outcome, not against writing per se
    assert all(np.isfinite(v) for v in out["step"].values()), out["step"]


def test_a_truly_unreadable_export_stops_the_round(tmp_path, monkeypatch):
    """A file no decade can land on the band must still refuse the round.

    This is the part of the old test that still holds: if the export is not
    merely unit-less but genuinely non-RF (nothing in UNIT_RESCUE reaches the
    known band), the loop must stop, say why, and not touch the design.
    """
    from filtersyn import gui_server as gs

    t = _target_matrix()
    stand = Stand(t)
    c = _space()
    x0 = stand.mistuned(seed=3, spread=0.15)

    class BadExportHFSS:
        ok = True
        calls = 0
        written = {}

        def simulate(self, variables, path, setup=None, sweep=None):
            BadExportHFSS.calls += 1
            # no option line AND a scale no decade can reconcile with the band
            _write_s2p(stand.sim({v: float(variables[v]) for v in c.vars}),
                       path, header="! no option line here", freq_div=1e12)
            return True, "ok"

        def set_variables(self, vals):
            BadExportHFSS.written.update(vals)
            return len(vals)

    gs.last_synthesis.clear()
    gs.last_synthesis.update({"f0": F0, "f1": F0 * (1 - FBW / 2),
                              "f2": F0 * (1 + FBW / 2), "fbw": FBW,
                              "order": N, "bw": BW, "zeros": [],
                              "matrix": t.tolist()})
    monkeypatch.setattr(gs, "_HFSS", BadExportHFSS())
    gs._SM = None
    gs._SM_STOP["on"] = False

    out = gs._hfss_sm_round({"variables": dict(x0), "active": c.vars,
                             "binding": _binding(), "reset": True})
    assert not out["ok"], out
    msg = out["message"]
    assert "频率" in msg or "工作频带" in msg or "不是耦合矩阵" in msg, msg
    assert BadExportHFSS.calls == 1, "第一轮就该停，不该继续烧求解"
    assert BadExportHFSS.written == {}, "坏提取绝不能写回设计"


# --------------------------------------- one round must stay inside sensing
def test_a_step_is_limited_by_what_it_does_to_the_response():
    """The 位移上限 mm column cannot protect every knob: one mm is a tap for a
    resonator and a chasm for a coupling window, so the limit that actually
    matters is how much the RESPONSE moves.
    """
    t = _target_matrix()
    stand = Stand(t)
    space = _space()
    sm = SpaceMapping(space)
    sm.set_target(t)
    x = stand.mistuned(seed=3, spread=0.33)
    x_c = sm.extract_xc(stand.sim(x), t)
    sm.commit(x, x_c)
    sm.seed_from_prior()
    xp = {v: x[v] + 0.05 for v in space.vars}
    xc_p = sm.extract_xc(stand.sim(xp), t)
    # the diag init moves every knob together, so only the diagonal of the
    # measured ratio is kept (whole_column would make B rank-1)
    for v in space.vars:
        sm.add_probe(space.index(v), 0.05, xc_p, whole_column=False)

    free, fi = sm.predict()                      # what the loop asked for
    capped, ci = sm.predict(max_step_mhz=100.0)  # after the response limit
    peak_free = float(np.max(np.abs(sm.B @ free)))
    peak_cap = float(np.max(np.abs(sm.B @ capped)))
    # the unconstrained Newton step moves nearly a whole bandwidth at once,
    # which is exactly the leap that pushes the design out of the range in
    # which MVF can still read it
    assert peak_free > 100.0, peak_free
    assert peak_cap <= 100.0 + 1e-6, peak_cap
    assert 0.0 < ci["resp_scale"] < 1.0
    assert np.linalg.norm(capped) < np.linalg.norm(free)
    # and the direction is kept - we slow the loop down, not steer it elsewhere
    cos = float(np.dot(free, capped) / (np.linalg.norm(free)
                                        * np.linalg.norm(capped)))
    assert cos > 0.999, cos
    assert "resp_scale" not in fi


def test_a_singular_jacobian_predicts_instead_of_crashing():
    """B can go singular once a measurement has gone bad.  It used to raise
    LinAlgError straight through the round - nothing caught it."""
    space = _space()
    sm = SpaceMapping(space)
    sm.set_target(_target_matrix())
    sm.B = np.zeros((len(space), len(space)))     # as rank-deficient as it gets
    sm.x_c = np.zeros(len(space))
    dx, info = sm.predict()
    assert np.all(np.isfinite(dx))
    assert float(np.linalg.norm(dx)) == 0.0


def test_a_corrupt_jacobian_refuses_instead_of_crashing():
    """Once a measurement has gone bad B can carry NaNs.  Nothing downstream
    catches LinAlgError, so it must be refused here - with words, not a trap.
    """
    space = _space()
    sm = SpaceMapping(space)
    sm.set_target(_target_matrix())
    sm.B = np.full((len(space), len(space)), np.nan)
    sm.x_c = np.full(len(space), np.nan)
    try:
        sm.predict()
    except RuntimeError:
        pass                       # refused with a readable message
    else:
        raise AssertionError("a NaN Jacobian must not produce a step")


# -------------------------------------------------- picking Nz for the fit
# The zero count PE receives comes from the SYNTHESIS, so it describes the
# target, not what HFSS produced.  On the 0181 export Nz=0 reported the best
# rms of any count tried (7.6e-4) while claiming resonator 7 sat 1317 MHz -
# 6.6 bandwidths - off tune, which then tripped the distance guard and cost a
# whole round that did nothing.  The fit's own rms cannot arbitrate this; the
# shape of the matrix can.
def _good_matrix():
    return np.asarray(_target_matrix(), float)


def test_pick_nz_moves_past_a_count_that_returns_nonsense():
    """Nz=0 is unusable here; the next one up is fine, and that is the answer."""
    clean = _good_matrix()

    def extract(nz_i):
        return (clean * 11.0, 7.6e-4) if nz_i == 0 else (clean, 3.6e-3)

    nz, M, rms, trials, sound = pick_nz(extract, 0)
    assert nz == 1, trials
    assert np.allclose(M, clean)
    assert rms == 3.6e-3
    assert sound is True
    assert trials[0][0] == 0 and trials[0][1] > MAX_SELF_M


def test_pick_nz_hands_back_the_least_bad_one_but_says_it_is_not_sound():
    """A design genuinely 1.5 bandwidths off still has to reach the distance
    guard downstream, which can name the offending variable - so it must not
    be swallowed here."""
    clean = _good_matrix()

    def extract(nz_i):
        return clean * (3.0 + 0.5 * nz_i), 1e-3

    nz, M, _rms, trials, sound = pick_nz(extract, 0)
    assert sound is False
    assert nz == 0                                  # smallest |M|max wins
    assert np.max(np.abs(M)) == pytest.approx(3.0 * np.max(np.abs(clean)))
    assert all(t[1] > MAX_SELF_M for t in trials)


def test_pick_nz_keeps_the_synthesis_count_when_it_is_already_sound():
    """Adding zeroes that the design does not have is its own way to lie."""
    clean = _good_matrix()
    seen = []

    def extract(nz_i):
        seen.append(nz_i)
        return clean, 1e-3

    nz, _M, _rms, trials, sound = pick_nz(extract, 0)
    assert nz == 0 and seen == [0], (seen, trials)
    assert sound is True


def test_pick_nz_reports_what_it_rejected_and_why():
    clean = _good_matrix()

    def extract(nz_i):
        return (clean * (1e10 if nz_i == 0 else 9.0), 1e-2) if nz_i < 2 \
            else (clean, 1e-3)

    _nz, _M, _rms, trials, _sound = pick_nz(extract, 0)
    assert [t[0] for t in trials] == [0, 1, 2]
    assert all(t[1] > MAX_SELF_M for t in trials[:2])
    assert trials[-1][1] <= MAX_SELF_M


def test_pick_nz_refuses_when_nothing_is_a_coupling_matrix_at_all():
    """Past MAX_ABS_M there is nothing left to hand back - entries of 1e10
    mean the s2p was misread, and stepping on it is how one gets a 1e23 MHz
    residual."""
    clean = _good_matrix()

    def extract(nz_i):
        return clean * (1e10 + nz_i), 1e-3

    with pytest.raises(ValueError, match="都提取不出合理"):
        pick_nz(extract, 0)
    try:
        pick_nz(extract, 0)
    except ValueError as exc:
        assert "Nz=0" in str(exc) and "Nz=1" in str(exc)
    # sanity: the plausibility ceiling really is about one bandwidth
    assert MAX_SELF_M == 2.0     # see the comment next to it


def test_a_round_proceeds_when_the_synthesis_zero_count_is_unusable(monkeypatch):
    """The exact symptom reported: click the loop, one solve, nothing moves.

    PE was handed Nz=0 because that is how many zeroes the TARGET has.  Fitted
    at that order it returned |M|max = 11 with the best-looking rms of the
    whole sweep (hence invisible to the residual checks), read resonator 7 as
    1317 MHz - 6.6 bandwidths - off tune, tripped the distance guard, and cost
    the user a round that did nothing.  The count has to come from the data.
    """
    from filtersyn import gui_server as gs
    from filtersyn.hfss import mvf as mvf_mod

    t = _target_matrix()
    stand = Stand(t)
    c = _space()
    x0 = stand.mistuned(seed=3, spread=0.15)
    real = mvf_mod.mvf_from_s2p
    tried = []

    def fake_from_s2p(path, Nn, Nz, cf, bwidth, band_hz=None, note=None, **kw):
        tried.append(Nz)
        out = real(path, Nn, Nz, cf, bwidth, band_hz=band_hz, note=note, **kw)
        if Nz == 0:                      # what the real 0181 export did
            out = dict(out)
            out["matrix"] = np.asarray(out["matrix"], complex) * 11.0
            out["rms"] = 7.6e-4          # the trap: BEST rms of all counts
        return out

    monkeypatch.setattr(mvf_mod, "mvf_from_s2p", fake_from_s2p)

    class HFSS:
        calls = 0

        def simulate(self, variables, path, setup=None, sweep=None):
            HFSS.calls += 1
            _write_s2p(stand.sim({v: float(variables[v]) for v in c.vars}),
                       path)
            return True, "ok"

        def set_variables(self, vals):
            return len(vals)

    gs.last_synthesis.clear()
    gs.last_synthesis.update({"f0": F0, "f1": F0 * (1 - FBW / 2),
                              "f2": F0 * (1 + FBW / 2), "fbw": FBW,
                              "order": N, "bw": BW, "zeros": [],
                              "matrix": t.tolist()})
    monkeypatch.setattr(gs, "_HFSS", HFSS())
    gs._SM = None
    gs._SM_STOP["on"] = False

    out = gs._hfss_sm_round({"variables": dict(x0), "active": c.vars,
                             "binding": _binding(), "reset": True})
    assert out["ok"], out
    assert tried[0] == 0 and 1 in tried, tried       # tried it, moved on
    assert any("Nz" in line and "不可信" in line for line in out["log"]), \
        out["log"]
    assert HFSS.calls >= 2, "这一轮应该继续到初始雅可比，而不是停在第一张 s2p"
    # and having settled it, the rest of the optimisation reads at that same
    # order - a Jacobian straddling two model orders is pure noise
    assert gs._SM.pe_nz == 1


def test_every_round_hands_back_the_fit_it_just_trusted():
    """The residual in MHz says the matrix moved, not whether the extraction
    reproduces the s2p the step was solved from.  The curves are that same PE
    - no extra solve - so a round that withheld them would leave the user
    watching numbers with no way to see the fit going bad."""
    from filtersyn import gui_server as gs

    t = _target_matrix()
    stand = Stand(t)
    c = _space()
    x0 = stand.mistuned(seed=3, spread=0.15)

    class HFSS:
        def simulate(self, variables, path, setup=None, sweep=None):
            _write_s2p(stand.sim({v: float(variables[v]) for v in c.vars}),
                       path)
            return True, "ok"

        def set_variables(self, vals):
            return len(vals)

    gs.last_synthesis.clear()
    gs.last_synthesis.update({"f0": F0, "f1": F0 * (1 - FBW / 2),
                              "f2": F0 * (1 + FBW / 2), "fbw": FBW,
                              "order": N, "bw": BW, "zeros": [],
                              "matrix": t.tolist()})
    monkeypatched = gs
    old = gs._HFSS
    gs._HFSS = HFSS()
    gs._SM = None
    gs._SM_STOP["on"] = False
    try:
        out = gs._hfss_sm_round({"variables": dict(x0), "active": c.vars,
                                 "binding": _binding(), "reset": True})
    finally:
        gs._HFSS = old
    assert out["ok"], out
    cv = out.get("curves")
    assert cv, "本轮没有把拟合曲线带回来"
    for key in ("freq_ghz", "measured", "fitted"):
        assert key in cv, key
    n = len(cv["freq_ghz"])
    assert n > 10, n
    for grp in ("measured", "fitted"):
        for tr in ("s11_db", "s21_db"):
            assert len(cv[grp][tr]) == n, (grp, tr)
    # the whole sweep, not just the fit window - the plot would look broken
    assert cv["freq_ghz"][0] < F0 / 1e9 < cv["freq_ghz"][-1]
    # and it is the count the round actually stepped with
    assert cv.get("nz") == gs._SM.pe_nz


# --------------------------------------------------- solve-isolation routing
def test_simulate_via_subprocess_routes_real_driver_through_child(monkeypatch):
    """The whole point of the subprocess isolation: a REAL HFSSDriver's solve
    must go to a child process (and the parent must parse its stdout JSON), not
    block the server thread.  Here we stub Popen so no AEDT is touched, and lock
    the JSON contract between gui_server and sim_worker."""
    from filtersyn import gui_server as gs
    from filtersyn.hfss import HFSSDriver
    from filtersyn.hfss import automation as aut

    # a real-driver-shaped object so the isinstance gate passes
    class Realish(HFSSDriver):
        ok = True
        project = None
        design = None
        version = "242"
        project_path = None
        project_name = None
        design_name = None

        def __init__(self):
            pass

    monkeypatch.setattr(gs, "_HFSS", Realish())

    import subprocess as _sp
    captured = {}

    class FakeProc:
        returncode = 0

        def __init__(self, *a, **k):
            captured["args"] = a
            captured["cwd"] = k.get("cwd")

        def communicate(self, timeout=None):
            # what sim_worker prints on success - must survive intact
            return ('PyAEDT INFO: something\n'
                    '{"ok": true, "message": "solved in 47s"}\n', "")

        def poll(self):
            return 0

    monkeypatch.setattr(_sp, "Popen", FakeProc)
    monkeypatch.setattr(gs, "_kill_proc_tree", lambda pid: None)

    ok, msg = gs._simulate_via_subprocess(
        {"r1": 4.0}, "out/x.s2p", "Setup1", "Sweep1")
    assert ok is True, (ok, msg)
    assert msg == "solved in 47s", msg
    # the child must have been launched as the sim_worker module
    assert "sim_worker" in str(captured["args"]), captured["args"]


def test_simulate_via_subprocess_surfaces_child_failure(monkeypatch):
    """A solve that the child reports as failed must come back as (False, msg)
    rather than freezing or masking the error."""
    from filtersyn import gui_server as gs
    from filtersyn.hfss import HFSSDriver
    from filtersyn.hfss import automation as aut

    class Realish(HFSSDriver):
        ok = True
        project = design = version = "242"
        project_path = project_name = design_name = None

        def __init__(self):
            pass

    monkeypatch.setattr(gs, "_HFSS", Realish())
    import subprocess as _sp

    class FakeProc:
        returncode = 1

        def __init__(self, *a, **k):
            pass

        def communicate(self, timeout=None):
            return ('{"ok": false, "message": "分析返回 False"}', "")

        def poll(self):
            return 1

    monkeypatch.setattr(_sp, "Popen", FakeProc)
    monkeypatch.setattr(gs, "_kill_proc_tree", lambda pid: None)
    ok, msg = gs._simulate_via_subprocess({}, "x.s2p", "Setup1", "Sweep1")
    assert ok is False
    assert "分析返回 False" in msg


def test_simulate_via_subprocess_kills_child_on_timeout(monkeypatch):
    """The freeze used to come from a solve that never returned.  Now the parent
    must time it out and kill the child instead of hanging forever."""
    from filtersyn import gui_server as gs
    from filtersyn.hfss import HFSSDriver
    from filtersyn.hfss import automation as aut

    class Realish(HFSSDriver):
        ok = True
        project = design = version = "242"
        project_path = project_name = design_name = None

        def __init__(self):
            pass

    monkeypatch.setattr(gs, "_HFSS", Realish())
    import subprocess as _sp

    killed = {}
    counter = {"n": 0}

    class HangProc:
        returncode = None
        pid = 4242

        def __init__(self, *a, **k):
            pass

        def communicate(self, timeout=None):
            counter["n"] += 1
            if counter["n"] == 1:
                # the hanging solve: never comes back within the timeout
                raise _sp.TimeoutExpired("x", timeout)
            return ("", "")            # after the kill, drain what is there

        def poll(self):
            return None

    monkeypatch.setattr(_sp, "Popen", HangProc)
    monkeypatch.setattr(gs, "_kill_proc_tree",
                       lambda pid: killed.__setitem__("tree", True))
    monkeypatch.setattr(gs, "_SIM_TIMEOUT", 0.01)
    ok, msg = gs._simulate_via_subprocess({}, "x.s2p", "Setup1", "Sweep1")
    assert ok is False
    assert killed.get("tree") is True, "超时后必须杀掉子进程"
    assert "超时" in msg, msg


def test_the_round_carries_the_zero_budget_without_tripping_on_empty_arrays():
    """`res["zeros"]` is an empty ARRAY when the fit selected none, and
    `array or []` raises "truth value of an empty array is ambiguous".  That
    landed inside `_mvf_curves`, which every round calls - so a round without
    zeros died before it could report that it had none."""
    from filtersyn import gui_server as gs
    from filtersyn.hfss import mvf as mvf_mod
    from tests.test_vfsp import make_case

    c = make_case(4)                    # a filter with no transmission zeros
    res = mvf_mod.mvf_extract(c["freq"], c["s11"], c["s21"], c["s12"], c["s22"],
                              c["order"], 0, c["f0"], c["bw"], multistart=False)
    assert np.size(res["zeros"]) == 0
    cur = gs._mvf_curves(res)
    assert cur is not None, "curves must survive a zero-less extraction"
    assert cur["zeros"] == []
    # and the budget the round reports must be self-consistent
    assert res["n_found"] == 0
    assert res["n_dropped"] == res["n_all"]


def test_a_failing_probe_restore_warns_instead_of_aborting_the_round(monkeypatch):
    """The restore after the Jacobian probe is a courtesy, not a result.

    Measured on real AEDT: `set_variables` raises "AEDT API Error on
    set_variable" (the parent's COM grip goes stale) and that used to propagate
    straight out of the round - after the fine solve, the PE and every probe had
    already been paid for.  The user saw the loop "run twice then stop" with
    nothing in the report.  Now it must warn and hand the round back.
    """
    from filtersyn import gui_server as gs

    t = _target_matrix()
    stand = Stand(t)
    c = _space()
    x0 = stand.mistuned(seed=3, spread=0.15)

    class FakeHFSS:
        ok = True

        def simulate(self, variables, path, setup=None, sweep=None):
            _write_s2p(stand.sim({v: float(variables[v]) for v in c.vars}), path)
            return True, "ok"

        def set_variables(self, vals):
            return len(vals)

    gs.last_synthesis.clear()
    gs.last_synthesis.update({"f0": F0, "f1": F0 * (1 - FBW / 2),
                              "f2": F0 * (1 + FBW / 2), "fbw": FBW,
                              "order": N, "bw": BW, "zeros": [],
                              "matrix": t.tolist()})
    binding = {}
    for i in range(1, N + 1):
        binding[f"f{i}"] = f"r{i}"
    for i in range(1, N):
        binding[f"m{i}{i+1}"] = f"r{i}r{i+1}"
    binding["in1"] = "in1"
    binding["in2"] = "in2"

    monkeypatch.setattr(gs, "_HFSS", FakeHFSS())

    def boom(values, timeout=120.0):
        raise RuntimeError("AEDT API Error on set_variable")

    monkeypatch.setattr(gs, "_write_vars_via_subprocess", boom)
    gs._SM = None
    try:
        out = gs._hfss_sm_round({"variables": dict(x0), "active": c.vars,
                                 "binding": binding, "reset": True,
                                 "dry_run": True})
        assert out["ok"], (out.get("message"), out.get("log"))
        assert any("恢复几何失败" in str(x) for x in out["log"]), out["log"]
        # ...and the round still did its job
        assert out["rms_mhz"] > 1.0
        assert len(out["report"]) == 2 * N + 1
    finally:
        gs._SM = None


def test_variable_writes_and_solves_share_one_child_launcher(monkeypatch):
    """Both AEDT actions go through `_run_aedt_child`; only the job differs.

    A write left in the parent is what killed the round (see the test above),
    so this pins the routing rather than the behaviour: a real driver must never
    touch AEDT from the server process.
    """
    from filtersyn import gui_server as gs
    from filtersyn.hfss import HFSSDriver

    class Realish(HFSSDriver):
        ok = True
        version = "2024.2"
        project = "P.aedt"
        design = "D"

        def __init__(self):
            pass

    monkeypatch.setattr(gs, "_HFSS", Realish())
    seen = {}

    def fake_child(cfg, timeout=None):
        seen["cfg"] = cfg
        seen["timeout"] = timeout
        return True, "ok", {}          # (ok, message, payload)

    monkeypatch.setattr(gs, "_run_aedt_child", fake_child)

    ok, _ = gs._write_vars_via_subprocess({"r1": 1.0})
    assert ok
    assert seen["cfg"]["action"] == "write", seen["cfg"]
    assert seen["cfg"]["values"] == {"r1": 1.0}
    assert "out" not in seen["cfg"]          # write must not want an s2p
    assert seen["timeout"] == 120.0          # a write is not a solve

    ok, _ = gs._simulate_via_subprocess({"r1": 1.0}, "x.s2p",
                                        setup="Setup1", sweep="Sweep1")
    assert ok
    assert seen["cfg"]["out"] == "x.s2p"
    assert seen["cfg"]["setup"] == "Setup1"
    assert seen["cfg"]["sweep"] == "Sweep1"
    assert "action" not in seen["cfg"]       # default job = solve


def test_a_collapsing_step_is_written_anyway_the_guard_is_gone(monkeypatch):
    """The <=0 refusal guard was REMOVED at the user's request (2026-10-08):
    a non-positive value can be a legitimate modelling convention, and runaway
    geometry is the per-variable bounds' job in the binding table, not the
    loop's.  This test pins that decision: even a runaway step must be written
    normally - no `refused` key, no abort, no special-casing.
    """
    from filtersyn import gui_server as gs

    t = _target_matrix()
    stand = Stand(t)
    c = _space()
    x0 = stand.mistuned(seed=3, spread=0.15)

    written = []

    class FakeHFSS:
        ok = True

        def simulate(self, variables, path, setup=None, sweep=None):
            _write_s2p(stand.sim({v: float(variables[v]) for v in c.vars}), path)
            return True, "ok"

        def set_variables(self, vals):
            written.append(dict(vals))
            return len(vals)

    gs.last_synthesis.clear()
    gs.last_synthesis.update({"f0": F0, "f1": F0 * (1 - FBW / 2),
                              "f2": F0 * (1 + FBW / 2), "fbw": FBW,
                              "order": N, "bw": BW, "zeros": [],
                              "matrix": t.tolist()})
    binding = {}
    for i in range(1, N + 1):
        binding[f"f{i}"] = f"r{i}"
    for i in range(1, N):
        binding[f"m{i}{i+1}"] = f"r{i}r{i+1}"
    binding["in1"] = "in1"
    binding["in2"] = "in2"

    monkeypatch.setattr(gs, "_HFSS", FakeHFSS())

    # force the collapse: a huge negative correction on every resonator
    import filtersyn.hfss.spacemap as smod
    real_predict = smod.SpaceMapping.predict

    def runaway(self, lam=1e-6, caps=None, tr=None, max_step_mhz=None):
        dx, info = real_predict(self, lam=lam, caps=caps, tr=tr,
                                max_step_mhz=max_step_mhz)
        return dx - 1e3, info

    monkeypatch.setattr(smod.SpaceMapping, "predict", runaway)
    gs._SM = None
    try:
        out = gs._hfss_sm_round({"variables": dict(x0), "active": c.vars,
                                 "binding": binding, "reset": True})
        assert out["ok"]
        # no refusal: the decision that a non-positive dimension is the
        # bounds' problem, not the loop's, must not creep back in
        assert "refused" not in out
        assert not any("拒绝写入" in str(x) for x in out["log"])
        # the geometry advanced and was written like any other round - the
        # runaway correction drives dimensions non-positive, and the round
        # must write them anyway (bounds in the binding table are the user's
        # chosen protection, not a loop-side abort)
        assert out.get("applied") is True
        assert written, "set_variables must have been called"
        assert any(float(w[v]) <= 0.0
                   for w in written for v in c.vars), \
            "the runaway (non-positive) geometry must have been written"
    finally:
        gs._SM = None


# ---------------------------------------------------------------------------
# extraction-jump gate: the PE is a per-round fit over multiple candidates, so
# its answer is only piecewise continuous.  A candidate/zero switch between
# rounds hands Broyden a (dx_f, dx_c) pair whose dx_c has nothing to do with
# the step taken - without a gate that difference is written straight into B
# and the loop then takes confidently wrong steps (the ill-conditioned spiral
# the user asked about).


def _sm_with_two_points():
    """A SpaceMapping that already has B, a history and a running residual."""
    c = CoarseSpace(BW, F0)
    c.add("r1", "self", 1, 1)
    c.add("r1r2", "coup", 1, 2)
    sm = SpaceMapping(c)
    t = _target_matrix()
    sm.set_target(t)
    # first point + a measured B
    sm.commit({"r1": 4.0, "r1r2": 0.5}, c.vector(t))
    B = np.eye(2) * -600.0
    sm.B = B.copy()
    return sm, c, B


def test_an_extraction_jump_is_not_fed_to_broyden():
    from filtersyn.hfss.spacemap import JUMP_RATIO
    sm, c, B0 = _sm_with_two_points()

    # a normal second point: dx_c agrees with the prediction to within the
    # running residual - must update B normally
    x2 = {"r1": 4.05, "r1r2": 0.52}
    xc2 = c.vector(_target_matrix())
    xc2[0] += 2.0          # a few MHz of model error, well inside the gate
    upd = sm.commit(x2, xc2)
    assert upd is not None and not upd.get("jumped")
    assert not np.allclose(sm.B, B0), "a healthy round must update B"

    # the real thing: establish a ~25 MHz running residual, then hand commit
    # a 300 MHz switch that has nothing to do with the 0.05 mm step taken
    sm3, c3, B3 = _sm_with_two_points()
    xc3 = sm3.x_c.copy()
    xc3[1] -= 0.25 * (BW / 2.0 / 1e6)            # ~ -25 MHz coupling change
    sm3.commit({"r1": 4.05, "r1r2": 0.52}, xc3)  # establish the residual
    xc4 = sm3.x_c.copy()
    xc4[0] -= 300.0                              # a 300 MHz switch: 12x residual
    x_f_before = sm3.x_f.copy()
    B_before = sm3.B.copy()
    upd = sm3.commit({"r1": 4.10, "r1r2": 0.55}, xc4)
    assert upd is not None and upd.get("jumped"), upd
    assert upd["jump_mhz"] > JUMP_RATIO * upd["prev_rms_mhz"]
    # B untouched - the switch must not be written into the map
    assert np.array_equal(sm3.B, B_before)
    # both x_f AND x_c advance: keeping the old x_c offsets the base point of
    # every later difference and locks the gate open (measured failure mode)
    assert not np.array_equal(sm3.x_f, x_f_before)
    assert np.array_equal(sm3.x_c, np.asarray(xc4, float))


def test_the_jump_gate_stays_quiet_on_a_smooth_run():
    """No false positives: a smooth descent through real model error must
    never be called a jump, or the gate would starve Broyden of updates."""
    sm, c, B0 = _sm_with_two_points()
    rng = np.random.default_rng(7)
    jumped = 0
    for k in range(1, 8):
        x = {"r1": 4.0 + 0.04 * k, "r1r2": 0.5 + 0.01 * k}
        xc = c.vector(_target_matrix())
        # smooth, gradually shrinking model error - what a real loop sees
        xc[0] += 60.0 * (1.0 - k / 8.0) + rng.normal(0, 1.0)
        upd = sm.commit(x, xc)
        if upd and upd.get("jumped"):
            jumped += 1
    assert jumped == 0, "smooth descent must never trip the jump gate"


def _run_sm_loop(rounds, jump_at=None, jump_scale=0.5, seed=3, spread=0.33):
    """Drive the real closed loop against the Stand model for N rounds.

    `jump_at` injects an extraction jump at that round number (1-based): the
    Stand's couplings come back scaled by (1+jump_scale) for that one solve,
    which is exactly what a candidate switch in the PE looks like - a legal
    matrix that belongs to a different fit, nothing like the geometry asked
    for.  Returns the per-round rms list.
    """
    from filtersyn import gui_server as gs

    t = _target_matrix()
    stand = Stand(t)
    x0 = stand.mistuned(seed=seed, spread=spread)
    c = _space()

    class FakeHFSS:
        ok = True

        def simulate(self, variables, path, setup=None, sweep=None):
            M = stand.sim({v: float(variables[v]) for v in c.vars})
            if jump_at is not None and stand.calls == jump_at:
                # a candidate switch: every coupling read differently at once
                n2 = M.shape[0]
                for i in range(n2):
                    for j in range(i + 1, n2):
                        if M[i, j]:
                            M[i, j] = M[j, i] = M[i, j] * (1.0 + jump_scale)
            _write_s2p(M, path)
            return True, "ok"

        def set_variables(self, vals):
            return len(vals)

    gs.last_synthesis.clear()
    gs.last_synthesis.update({"f0": F0, "f1": F0 * (1 - FBW / 2),
                              "f2": F0 * (1 + FBW / 2), "fbw": FBW,
                              "order": N, "bw": BW, "zeros": [],
                              "matrix": t.tolist()})
    binding = {}
    for i in range(1, N + 1):
        binding[f"f{i}"] = f"r{i}"
    for i in range(1, N):
        binding[f"m{i}{i+1}"] = f"r{i}r{i+1}"
    binding["in1"] = "in1"
    binding["in2"] = "in2"

    import filtersyn.gui_server as gsrv
    gsrv._HFSS = FakeHFSS()
    gsrv._SM = None
    steps = {v: 0.05 for v in c.vars}
    rms_hist, cur, logs = [], dict(x0), []
    try:
        for k in range(rounds):
            out = gsrv._hfss_sm_round({
                "variables": dict(cur), "active": c.vars,
                "binding": binding, "reset": k == 0, "dry_run": True,
                "steps": steps})
            assert out["ok"], (out.get("message"), out.get("log"))
            rms_hist.append(out["rms_mhz"])
            logs.append(out.get("log") or [])
            Object_assign = out.get("step") or {}
            cur = {**cur, **Object_assign}
    finally:
        gsrv._SM = None
    return rms_hist, logs


def test_ten_rounds_converge_cleanly():
    """The user's bar: 10 iterations must be enough.  A clean run reaches the
    sub-MHz regime in the first few rounds (one solve per round after the
    opening Jacobian)."""
    rms, _ = _run_sm_loop(10)
    assert len(rms) == 10
    assert rms[-1] < 1.0, rms
    assert rms[-1] < rms[0] / 10.0, rms


def test_a_mid_run_extraction_jump_does_not_derail_ten_rounds():
    """Round 4's extraction comes back as a different candidate: every
    coupling 50% off - a legal matrix that has nothing to do with the step.
    Without the gate this poisons B and the loop spends its remaining rounds
    walking in circles (the ill-conditioned spiral).  With it, B stays clean,
    the round is reported, and the loop is back on its descent within a round
    or two - still inside the 10-round budget."""
    rms, logs = _run_sm_loop(10, jump_at=4, jump_scale=0.5)
    assert len(rms) == 10
    # the jump round itself shows the warning
    assert any(any("提取跳变" in str(x) for x in lg) for lg in logs)
    # ...the round after the jump is already back near the pre-jump level
    # (the jumped x_c was NOT adopted, so the descent resumes immediately)
    assert rms[4] < 0.5 * rms[3] + 50.0, rms
    # and the loop still converges inside the budget
    assert rms[-1] < 1.5, rms


# ---------------------------------------------------------------------------
# probe-diagonal family consistency: the initial Jacobian's finite difference
# has no jump gate of its own (no previous round to difference against), so a
# candidate switch in the probe extraction lands straight in B[k,k].  Same-
# family knobs are the same physics, so a wrong-sign or off-scale diagonal is
# an artefact and gets pulled to the family median.  Measured case: r4 read
# -80 MHz/mm against a resonator family of ~+500.


def test_a_probe_diagonal_that_contradicts_its_family_is_pulled_to_the_median():
    from filtersyn.hfss.spacemap import family_outlier_fix
    c = _space()
    sm = SpaceMapping(c)
    sm.B = np.eye(len(c.vars)) * 500.0     # a healthy-looking diag probe
    # the artefact: r4 came off the probe wrong-signed and off-scale
    i4 = c.index("r4")
    sm.B[i4, i4] = -80.0
    fixed = family_outlier_fix(sm.B, c)
    assert "r4" in fixed, fixed
    old, new, gname = fixed["r4"]
    assert old == -80.0 and new == 500.0 and gname == "谐振器"
    assert sm.B[i4, i4] == 500.0
    # nothing else in the family was touched
    for v in c.vars:
        if v != "r4":
            assert sm.B[c.index(v), c.index(v)] == 500.0


def test_a_consistent_family_is_left_alone():
    """Real family spread (edge vs centre cavity) must stay inside the window:
    the fix may only fire on artefacts, never on physics."""
    from filtersyn.hfss.spacemap import family_outlier_fix
    c = _space()
    sm = SpaceMapping(c)
    sm.B = np.eye(len(c.vars))
    rng = np.random.default_rng(11)
    # +-30% spread around 500 - generous for real cavities
    for k, v in enumerate(c.vars):
        sm.B[k, k] = 500.0 * rng.uniform(0.7, 1.3)
    fixed = family_outlier_fix(sm.B, c)
    assert not fixed, fixed


def test_the_initial_probe_round_replaces_a_wrong_signed_knob():
    """End to end: the diag probe's extraction flips on ONE resonator; the
    round must report the outlier and hand the loop a B whose every resonator
    diagonal points the right way - the first step then goes the right way."""
    from filtersyn import gui_server as gs
    from filtersyn.hfss.spacemap import family_outlier_fix  # noqa: F401

    t = _target_matrix()
    stand = Stand(t)
    c = _space()
    x0 = stand.mistuned(seed=3, spread=0.33)
    probe_count = [0]

    class FakeHFSS:
        ok = True

        def simulate(self, variables, path, setup=None, sweep=None):
            M = stand.sim({v: float(variables[v]) for v in c.vars})
            # the probe round (2nd solve of the opening round) comes back with
            # r4's detuning mis-extracted: the family moved -30 MHz (F_SENS x
            # 0.05 mm) but r4 reads +25 MHz - wrong SIGN, the measured
            # "-80 MHz/mm against a family of ~+500" artefact
            if probe_count[0] == 1:
                M[4, 4] = self_coupling(
                    F_SENS * (x0["r4"] + 0.05 - R_STAR) + 55.0)
            probe_count[0] += 1
            _write_s2p(M, path)
            return True, "ok"

        def set_variables(self, vals):
            return len(vals)

    gs.last_synthesis.clear()
    gs.last_synthesis.update({"f0": F0, "f1": F0 * (1 - FBW / 2),
                              "f2": F0 * (1 + FBW / 2), "fbw": FBW,
                              "order": N, "bw": BW, "zeros": [],
                              "matrix": t.tolist()})
    binding = {}
    for i in range(1, N + 1):
        binding[f"f{i}"] = f"r{i}"
    for i in range(1, N):
        binding[f"m{i}{i+1}"] = f"r{i}r{i+1}"
    binding["in1"] = "in1"
    binding["in2"] = "in2"

    gs._HFSS = FakeHFSS()
    gs._SM = None
    try:
        out = gs._hfss_sm_round({"variables": dict(x0), "active": c.vars,
                                 "binding": binding, "reset": True,
                                 "dry_run": True,
                                 "steps": {v: 0.05 for v in c.vars}})
        assert out["ok"], (out.get("message"), out.get("log"))
        # the round SAYS the knob was off
        assert any("探针灵敏度离群" in str(x) and "r4" in str(x)
                   for x in out["log"]), out["log"]
        # ...and the reported sensitivity for r4 agrees with its family
        # (here F_SENS = -600, so the family sign is negative; what matters
        # is that it matches the family, not the injected +500 artefact)
        r4 = [r for r in out["report"] if r["var"] == "r4"][0]
        assert r4["sens_mhz_per_mm"] < 0, r4
        assert abs(abs(r4["sens_mhz_per_mm"]) - abs(F_SENS)) < 0.3 * abs(F_SENS), r4
        # the OTHER resonators keep their own measured values (family median
        # is only used for the outlier)
        r1 = [r for r in out["report"] if r["var"] == "r1"][0]
        assert abs(abs(r1["sens_mhz_per_mm"]) - abs(F_SENS)) < 0.3 * abs(F_SENS)
    finally:
        gs._SM = None


# ---------------------------------------------------------------------------
# custom topology in the closed loop: the extraction returns the FOLDED
# matrix, whose sparsity pattern structurally cannot carry bypass edges
# (CT/CQ/parallel).  Measured on the user's input-CQ design (zeros 1-3 and
# 1-4): target M[1,4] = -0.134, extracted 3.2e-17 EVERY round - fitted value
# pinned at zero, Jacobian column zero, the knob permanently dead.  The loop
# now re-fits the target's sparsity pattern to the extracted response.

from filtersyn.topology import synthesize_custom


class CQStand(Stand):
    """Stand whose target carries bypass edges (1,3) and (1,4); the knobs
    r1r3 / r1r4 drive them like the iris knobs drive the mainline."""

    BYPASS = {(1, 3): ("r1r3", 0.50), (1, 4): ("r1r4", 0.40)}

    def __init__(self, M_target):
        super().__init__(M_target)
        for (i, j), (var, w0) in self.BYPASS.items():
            self.x_star[var] = w0

    def mistuned(self, seed=3, spread=0.33):
        x = super().mistuned(seed=seed, spread=spread)
        rng = np.random.default_rng(seed + 100)
        for (i, j), (var, _w0) in self.BYPASS.items():
            x[var] = self.x_star[var] * (1.0 + 0.20 * rng.uniform(-1, 1))
        return x

    def sim(self, x):
        M = super().sim(x)
        for (i, j), (var, w0) in self.BYPASS.items():
            w = x[var] - w0
            M[i, j] = M[j, i] = self.t[i, j] * np.exp(2.0 * w)
        return M


def _cq_binding():
    b = {}
    for i in range(1, N + 1):
        b[f"f{i}"] = f"r{i}"
    for i in range(1, N):
        b[f"m{i}{i+1}"] = f"r{i}r{i+1}"
    b["in1"] = "in1"
    b["in2"] = "in2"
    b["m13"] = "r1r3"
    b["m14"] = "r1r4"
    return b


def _run_cq_round(x0, reset=True, steps=None):
    from filtersyn import gui_server as gs
    t = np.asarray(synthesize_custom(N, 22.0, zeros=[-1.8, 1.6],
                                     edges=[(1, 3), (1, 4)]).matrix, float)
    stand = CQStand(t)

    class FakeHFSS:
        ok = True

        def simulate(self, variables, path, setup=None, sweep=None):
            _write_s2p(stand.sim({v: float(variables[v])
                                   for v in stand.x_star}), path)
            return True, "ok"

        def set_variables(self, vals):
            return len(vals)

    gs.last_synthesis.clear()
    gs.last_synthesis.update({"f0": F0, "f1": F0 * (1 - FBW / 2),
                              "f2": F0 * (1 + FBW / 2), "fbw": FBW,
                              "order": N, "bw": BW, "zeros": [-1.8, 1.6],
                              "matrix": t.tolist()})
    gs._HFSS = FakeHFSS()
    gs._SM = None
    try:
        return gs._hfss_sm_round({
            "variables": dict(x0), "active": sorted(_cq_binding().values()),
            "binding": _cq_binding(), "reset": reset, "dry_run": True,
            "steps": steps or {v: 0.05 for v in _cq_binding().values()}})
    finally:
        gs._SM = None


def test_cq_bypass_entries_come_back_nonzero_in_the_round():
    """The round must read M[1,3]/M[1,4] in the TARGET's basis: nonzero
    measured values, a sensitivity for their knobs, and a topology-refit
    line in the log.  Before the fix the folded reading pinned them at 0."""
    t = np.asarray(synthesize_custom(N, 22.0, zeros=[-1.8, 1.6],
                                     edges=[(1, 3), (1, 4)]).matrix, float)
    x0 = CQStand(t).mistuned(seed=3, spread=0.12)   # small: within refit range
    out = _run_cq_round(x0)
    assert out["ok"], (out.get("message"), out.get("log"))
    assert any("拓扑重拟合" in str(x) for x in out["log"]), out["log"]
    rows = {r["var"]: r for r in out["report"]}
    for var, i, j in [("r1r3", 1, 3), ("r1r4", 1, 4)]:
        r = rows[var]
        # target comes from the synthesis - a real nonzero bypass coupling
        assert abs(r["target_mhz"]) > 1.0, r
        # the measured value is READ (was exactly 0.0 before the fix)
        assert abs(r["meas_mhz"]) > 0.3 * abs(r["target_mhz"]), r
        # and the probe priced the knob (a zero Jacobian column could never
        # step it)
        assert r["sens_mhz_per_mm"] is not None and \
            abs(r["sens_mhz_per_mm"]) > 1e-6, r
    # the bypass knobs belong to their OWN family - the iris family check
    # would otherwise pull their probe sensitivity to the iris median
    from filtersyn.hfss.spacemap import coarse_space_from_binding
    roles = [{"key": f"m{i}{j}", "kind": "coup", "i": i, "j": j,
              "label": f"M({i},{j})"} for i, j in [(1, 3), (1, 4), (2, 3)]]
    space = coarse_space_from_binding(["r1r3", "r1r4", "r2r3"],
                                      {"m13": "r1r3", "m14": "r1r4",
                                       "m23": "r2r3"}, roles, BW, F0)
    assert space.groups["旁路耦合"] == ["r1r3", "r1r4"]
    assert "r2r3" not in space.groups["旁路耦合"]
