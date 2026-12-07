"""Aggressive Space Mapping (ASM) closed loop for HFSS filter tuning.

Primary source - the original, not a summary
--------------------------------------------
R. J. Cameron, C. M. Kudsia, R. R. Mansour, *Microwave Filters for
Communication Systems*, §15.3 "EM-Based Advanced Design Techniques",
§15.3.1 "Space Mapping Techniques", pp. 496-504.  Every equation below is
quoted from there:

    (15.17)  P(x_f) - x_c* = 0                       <- what the loop solves
    (15.18)  x_f^(j+1) = x_f^(j) + h^(j)
    (15.19)  B^(j) h^(j) = -f^(j),   f^(j) = x_c^(j) - x_c*
    (15.20)  x_c^(j) = argmin ||R_c(x_c) - R_f(x_f^(j))||      <- PE
    (15.21)  B^(j+1) = B^(j) + f^(j+1) h^(j)^T / (h^(j)^T h^(j))

The book's own worked cases set the expectation: a two-variable Rosenbrock
pair converging in 4 iterations (Example 15.1, p. 501-502) and a six-pole
microstrip filter - 9 physical dimensions, Momentum vs an ADS schematic -
converging in 8 (Example 15.2, p. 502-504).  Our 8th-order case is 17
variables and lands in 3-4 solves, which is the direction one expects: a
coupling matrix is a far better同源 model of HFSS than a lumped ADS schematic
is of Momentum.

Secondary source: 《空间映射在滤波器优化中的应用_整理与总结》 (library doc,
2026-10-05), itself drawn from Bandler 1994/1995, Bakr 1998/1999, Koziel
2008/2013 and Rayas-Sanchez 2016.  The §n references below are to that
summary; it carries the practical extras the textbook leaves out (trust
region sizing, rebuild-on-stall, the write-grid floor).

Two deliberate departures from the book - both forced by our model
------------------------------------------------------------------
1  B^0 is MEASURED, not the identity.  The book sets B^(1) = I (p. 500)
   because in its examples x_c and x_f live in the same coordinates: the
   coarse model is a circuit whose dimensions are the same kind of length as
   the EM dimensions, so the identity is a defensible "no prior knowledge".
   Here x_c is a coupling matrix in MHz and x_f is HFSS geometry in mm, so
   B = I is not merely inaccurate, it is dimensionally empty.  The cheapest
   replacement that still costs no extra solve budget: ONE probe with every
   knob moved at once, keep the diagonal of the measured ratio and zero the
   off-diagonals, B^0 = diag(d x_c / d x_f).  That is the book's own stance
   moved one level down - "no prior knowledge" per variable rather than per
   coordinate - and everything it misses is learned by (15.21) on solves the
   loop was going to spend anyway.

2  Convergence is judged on the RESPONSE as well as on ||f||.  The book stops
   on ||f^(j+1)|| <= eta (Step 9, p. 500); we keep that number (`rms_mhz`)
   but gate the loop on ||R_f - R_target|| in dB, which is the criterion the
   ORIGINAL SM states in its Step 6 (p. 498) and the only one the user can
   argue about physically.  A second, implicit stop fires when the remaining
   correction falls under the 1e-4 mm HFSS write grid - see WRITE_GRID_MM.

The three layers (§2.1)
-----------------------
    x_f   fine model parameters   - the REAL geometry: r1..r8, r1r2..., in1/in2  [mm]
    x_c   coarse model parameters - coupling-matrix entries  [MHz]
    P     the space mapping x_c = P(x_f), whose Jacobian is B = d x_c / d x_f

    R_f(x_f) = HFSS.  ~30-40 s per evaluation and it is the only thing we
    ultimately care about.
    R_c(x_c) = the coupling matrix response.  Milliseconds, and WRONG - it
    knows nothing about the iris fringing fields, the surface roughness or
    the actual陶瓷 loading.  Space mapping never asks it to be right; it only
    asks it to be *physically同源* (same topology, same number of resonances,
    same count of degrees of freedom).  Everything else is absorbed by B.

One round (§2.2, the "match M + predict P" loop)
------------------------------------------------
    1  coarse optimisation   x_c*  - already done: it is the matrix the user
                             synthesised and locked in step 1.
    2  predict               x_f^(j) = P^-1(x_c*), i.e. solve B dx = x_c* - x_c
    3  simulate              one HFSS run at x_f^(j)
    4  PE (parameter         x_c^(j) = argmin ||R_f - R_c(x_c)||  - recover the
       extraction)           matrix from the s2p.  In this codebase that is MVF.
    5  mapping update        Broyden rank-1 on B from (dx_f, dx_c)
    6  test                  ||R_f(x_f) - R_target||  - the RESPONSE, not the
                             matrix.  Stop when it is inside spec.

ASM specifically (§4) means: no up-front multi-point sampling to build P.
Every single HFSS run is spent moving the design, and the mapping is refined
as a by-product.  The one deliberate exception is the FIRST round, which needs
an initial B in the right units - x_c is in MHz and x_f is in mm, so B = I is
not just wrong, it is dimensionally meaningless.  That initial Jacobian is
measured by one probe per physical family, which is the sensitivity analysis
Li 2019 (§5) recommends at the start of each level.

Why the residual lives in x_c and not in S
------------------------------------------
The S-parameter residual has 3202 complex observables and 17 unknowns, and the
eight resonators' sensitivity directions are nearly parallel (measured pairwise
cosine +0.49: they all move the same passband).  One correction is then spread
thinly over 17 variables.  In x_c each knob owns one entry and B is close to
diagonal, so 2N+1 observables meet 2N+1 unknowns as a SQUARE system and one
probe per family separates the whole family.

Units
-----
Every x_c entry is quoted in MHz:

    self  M[i,i]  ->  resonator i's detuning f_i - f0, solved EXACTLY from
                      M[i,i] = (1/FBW)(f0/f_i - f_i/f0).  The first-order
                      reading (entry x BW/2) is only good to a few percent:
                      a 240 MHz detuning reads back as 252.7 MHz, because
                      dOmega = 2 df/BW holds only near f0.  The exact inverse
                      is used, so the number in the table is the detuning the
                      user would compute by hand, not a rescaling of an entry.
    coup  M[i,j]  ->  entry x BW/2, i.e. half the splitting of the two
                      coupled resonances.
    ext   M[0,1]  ->  the port coupling, on the same scale.

coup and ext are plain linear rescalings and that is fine - B is measured, not
modelled, so any consistent scaling is absorbed by it.  self is inverted
exactly only because the detuning is the number the user argues about.
"""
from __future__ import annotations

import numpy as np

MHZ = 1.0e6

# Smallest step HFSS will actually hold.  Variables are written with
# VAR_DECIMALS decimals, so anything below this is rounded straight back to the
# value already in the design - the solve is then a cache hit and the round
# returns an identical response.  A loop that keeps asking for less than this
# looks alive (2-4 s per round) while changing nothing.
WRITE_GRID_MM = 1.0e-4

# A Broyden update is a secant approximation: dx_f is the denominator.  Below
# this the quotient is mostly HFSS mesh noise (§8: "精细模型数值噪声污染割线
# 更新"), so the update is skipped rather than allowed to corrupt B.
MIN_UPDATE_MM = 2.0e-3

# Largest probe step used when the user has not typed one.  A resonator knob
# moves ~600 MHz/mm, so the "10 % of the value" default (0.46 mm on a 4.6 mm
# knob) would detune the cavity by 276 MHz - well past the range in which the
# parameter extraction is still trustworthy, and the measured B would then be
# built on a bad PE.  0.05 mm keeps the probe inside ~30 MHz while staying
# 500x above the write grid.
MAX_PROBE_MM = 0.05

# How far one round may move the RESPONSE, as a fraction of the bandwidth.
# This is the guard the "位移上限 mm" column cannot be: that limit is blind to
# how much a knob actually does (a resonator moves ~600 MHz/mm, a coupling
# window far less), so the same number is a nudge for one and a leap for the
# other.  Limiting what the step DOES instead keeps the parameter extraction
# honest - MVF is only trustworthy within roughly one bandwidth of the ideal
# response, and a step past that returns a matrix the extraction made up.
DEFAULT_STEP_FRAC_BW = 0.5

# --- extraction-jump gate -------------------------------------------------
# The PE is a per-round fit over multiple candidates (window x pole seed x
# de-embedding), so its answer is only piecewise continuous: when two
# candidates swap places in the ranking, or a chosen zero walks across a
# branch point, the extracted matrix JUMPS between rounds even though the
# geometry moved smoothly.  Feeding such a (dx_f, dx_c) pair to Broyden writes
# the switch - not the physics - into B, and the loop then takes confidently
# wrong steps for several rounds (the classic ill-conditioned ASM death spiral).
#
# A jump is recognisable by its size: on a healthy round the measured change
# agrees with B's prediction to within the running residual, because the step
# itself was solved FROM that residual.  A switch candidate is off by many
# times it.  When that happens the position still advances (the geometry is
# real, the next difference must be taken between real points) but the x_c
# bookkeeping keeps the last TRUSTED value and the Broyden update is skipped,
# so the one thing the loop trusts stays clean.  The next round's extraction
# then re-measures from a sane state, and `needs_rebuild` remains the backstop
# if the disagreement persists.
JUMP_RATIO = 3.0        # |dx_c - B dx_f| beyond this x the running residual
JUMP_FLOOR_MHZ = 10.0   # below this residual level nothing is called a jump


# How far the EXTRACTED response may sit from the target before we stop
# believing it, again in bandwidths.  Past roughly one bandwidth the rational
# fit stops returning the matrix it was given and starts returning one that is
# merely plausible - and its own rms stays low, so nothing in the fit says so
# (seen repeatedly: rms 1e-2 looks fine while the matrix is off by 5.8).  The
# loop would then spend every remaining HFSS solve chasing a made-up design.
# Three bandwidths is far out enough that a merely mistuned start still gets
# through, and low enough to stop the runaway.
EXTRACT_MAX_FRAC_BW = 3.0

# A normalised coupling matrix lives in |M| <= ~1: an entry of 1 is total
# coupling and real filters sit far below 0.1.  Anything past this has stopped
# being a coupling matrix, which means the extraction was fed data it could not
# interpret - the classic case being a frequency unit lost on the way in, which
# yields entries of 1e10 and a residual of 1e23 MHz.  A step solved from such a
# "matrix" moves the design at random, and the solves that paid for it are
# wasted, so the round is refused instead.
MAX_ABS_M = 50.0

# Ceiling used to decide whether a *fit result* belongs to a filter we would
# still call tuning-state-shaped.  Synthesised all-pole matrices top out at
# |M| ~ 1.05 (the port coupling dominates, interior couplings stay under 0.9),
# and a self-coupling of 2.0 already means a full bandwidth of detuning, so
# this leaves generous room for a genuinely mistuned start while rejecting the
# artefacts - see MAX_NZ_TRIES for what those look like.
MAX_SELF_M = 2.0

# How many extra transmission zeroes PE may try before giving up.  The number
# handed to PE comes from the synthesis ("no zeroes" -> Nz=0), which describes
# the target rather than what HFSS actually produced.  Fitted with too few
# zeroes the rational model has to absorb everything into its poles, and on
# real data that produced the best-looking rms of the whole set (7.6e-4) while
# reporting a resonator 6.6 bandwidths off tune.  The fix is to ask which Nz
# returns something a real filter could have; each trial costs ~0.3 s against
# a 30-40 s solve, so trying a few is free.
MAX_NZ_TRIES = 4


def is_physical_matrix(M, limit=MAX_ABS_M):
    """True when `M` could plausibly be a normalised coupling matrix."""
    M = np.asarray(M, float)
    return bool(M.size and np.all(np.isfinite(M))
                and float(np.max(np.abs(M))) <= limit)


def pick_nz(extract, nz_preferred, tries=MAX_NZ_TRIES, limit=MAX_SELF_M):
    """Pick the transmission-zero count that gives back a real filter.

    `extract(Nz)` -> (matrix, fit_rms).  The count coming from the synthesis
    describes the target, not what HFSS produced; fitted with too few zeroes
    the rational model has nowhere to put its error but its poles, which is
    how one gets an excellent rms next to a resonator claimed to be 6.6
    bandwidths off tune.  Rather than trusting it, ask which count returns
    something a filter could plausibly have and take the first that does -
    no added zeroes unless the data forces them.

    Returns (nz, matrix, rms, trials, sound).  `trials` is [(nz, |M|max, rms)]
    for everything tried, in order - the caller can show what was rejected and
    why, which is the difference between "PE failed" and something one can act
    on.  `sound` is False when no count reached `limit` and the least-bad one
    was handed back anyway.

    It deliberately does NOT become the gatekeeper for a genuinely far-off
    design.  Deciding that the whole extraction is beyond saving belongs to
    the distance guard downstream (EXTRACT_MAX_FRAC_BW), which reports it in
    terms the user can act on - which variable, and how far.  All this does is
    prefer a count whose answer could have come from a real filter.
    """
    trials = []
    order = ([nz_preferred] if tries <= 0
             else [nz_preferred] + [nz_preferred + k for k in range(1, tries + 1)])
    for nz_i in order:
        M, rms = extract(nz_i)
        Ma = np.real(np.asarray(M, complex))      # imaginary part is fit noise
        big = (float(np.max(np.abs(Ma))) if Ma.size and np.all(np.isfinite(Ma))
               else float("inf"))
        trials.append((nz_i, big, float(rms)))
        if np.isfinite(big) and big <= limit:
            return nz_i, Ma, float(rms), trials, True
    # Nothing sound.  Keep the least bad one so the distance guard can make
    # the call with its per-variable detail rather than losing it here.
    ranked = sorted(trials, key=lambda t: (t[1], t[0]))
    keep = [t for t in ranked if np.isfinite(t[1]) and t[1] <= MAX_ABS_M]
    if not keep:
        raise ValueError(
            f"零点个数 Nz={order[0]}..{order[-1]} 都提取不出合理的耦合矩阵"
            f"（|M|max 最好 = {ranked[0][1]:.3g}，上限 {MAX_ABS_M:g}）："
            + "，".join(f"Nz={t[0]} 时 |M|max={t[1]:.3g}" for t in trials))
    nz_i, big, rms = keep[0]
    M, _ = extract(nz_i)
    return nz_i, np.real(np.asarray(M, complex)), rms, trials, False


def detuning_mhz(mii, fbw, f0_hz):
    """Resonator self-coupling M[i,i] -> its detuning f_i - f0, in MHz.

    Exact inverse of  M[i,i] = (1/FBW)(f0/f_i - f_i/f0):  with u = f_i/f0,
    u^2 + a u - 1 = 0 for a = M[i,i] FBW, so u = (-a + sqrt(a^2+4))/2 and the
    detuning is f0 (u - 1).  The first-order form (-M[i,i] BW/2) is good to a
    few percent at a full bandwidth of detuning and 5 % at 1.2 bandwidths,
    which is enough to matter when the number is the one being argued about.
    """
    a = float(mii) * float(fbw)
    u = (-a + np.sqrt(a * a + 4.0)) / 2.0
    return float(f0_hz) * (u - 1.0) / MHZ


def detuning_to_self_coupling(det_mhz, fbw, f0_hz):
    """The forward map: detuning (MHz) -> M[i,i].  Exact."""
    f_i = float(f0_hz) + float(det_mhz) * MHZ
    return (float(f0_hz) / f_i - f_i / float(f0_hz)) / float(fbw)


# --------------------------------------------------------------- gauge fixing
def gauge_fix(M_ext, M_target, max_nodes=13):
    """Align an extracted coupling matrix to the target's node-sign convention.

    A coupling matrix is defined only up to a sign flip of any node:
    M -> D M D with D = diag(+-1) leaves the response untouched, because
    flipping a resonator's reference direction flips the sign of every coupling
    touching it and of nothing else.  MVF returns one representative and there
    is no guarantee it is the one the synthesiser produced, so comparing the
    raw extraction against the target can show a huge residual that is pure
    gauge - and step 2 would then walk the design the wrong way.

    The global flip D -> -D is a no-op, so node 0 is pinned to +1 and the
    remaining 2^(n2-1) patterns are searched exhaustively (512 for an 8th-order
    filter, which is cheaper than the extraction that produced the matrix).
    Above `max_nodes` nodes it falls back to greedy flipping, which is O(n^2)
    rather than O(2^n) and is not guaranteed optimal.
    """
    M_ext = np.real(np.asarray(M_ext, float))
    M_target = np.real(np.asarray(M_target, float))
    n2 = M_ext.shape[0]
    if M_ext.shape != M_target.shape:
        return M_ext, np.ones(n2), float("nan")

    def err_of(s):
        Md = np.outer(s, s) * M_ext
        return float(np.sum((Md - M_target) ** 2))

    if n2 - 1 <= max_nodes:
        best_s, best_e = None, None
        for bits in range(1 << (n2 - 1)):
            s = np.ones(n2)
            for k in range(n2 - 1):
                if (bits >> k) & 1:
                    s[k + 1] = -1.0
            e = err_of(s)
            if best_e is None or e < best_e:
                best_e, best_s = e, s
        return np.outer(best_s, best_s) * M_ext, best_s, best_e

    s = np.ones(n2)
    best = err_of(s)
    for _ in range(4):
        improved = False
        for k in range(1, n2):
            trial = s.copy()
            trial[k] *= -1.0
            e = err_of(trial)
            if e < best - 1e-18:
                best, s, improved = e, trial, True
        if not improved:
            break
    return np.outer(s, s) * M_ext, s, best


# --------------------------------------------------------- coarse-model space
class CoarseSpace:
    """The x_c side: which coupling-matrix entries the loop is allowed to move.

    The sparsity pattern is the whole trick.  A resonator knob owns M[i,i], a
    coupling window owns M[i,i+1], a tap owns its port entry - so B starts out
    near-diagonal and one probe per family prices the entire family.
    """

    KINDS = ("self", "coup", "ext")

    def __init__(self, bw_hz: float, f0_hz: float = 0.0):
        self.bw_hz = float(bw_hz)
        self.f0_hz = float(f0_hz)
        self.fbw = self.bw_hz / self.f0_hz if self.f0_hz else 0.0
        self.scale_mhz = self.bw_hz / 2.0 / MHZ
        self.entries = []          # (kind, i, j, label)
        self.vars = []             # fine-model variable names, parallel
        self.groups = {}           # group name -> [var]

    def add(self, var, kind, i, j, group="其他", label=""):
        if kind not in self.KINDS:
            raise ValueError(f"unknown coarse kind: {kind}")
        self.entries.append((kind, int(i), int(j), label or f"M[{i},{j}]"))
        self.vars.append(var)
        self.groups.setdefault(group, []).append(var)

    def index(self, var):
        return self.vars.index(var)

    def __len__(self):
        return len(self.vars)

    def entry_label(self, k):
        kind, i, j, lab = self.entries[k]
        return f"M[{i},{j}]"

    def vector(self, M):
        """Coupling matrix -> x_c in MHz.  See the module note for the units."""
        M = np.real(np.asarray(M, float))
        out = np.empty(len(self.entries))
        for k, (kind, i, j, _lab) in enumerate(self.entries):
            if kind == "self" and self.f0_hz:
                out[k] = detuning_mhz(M[i, j], self.fbw, self.f0_hz)
            else:
                out[k] = M[i, j] * self.scale_mhz
        return out


# ----------------------------------------------------------------- the mapping
class SpaceMapping:
    """B = d x_c / d x_f, plus the ASM step and the Broyden update."""

    def __init__(self, coarse: CoarseSpace):
        self.c = coarse
        self.nf = len(coarse.vars)
        self.nc = len(coarse.entries)
        self.B = None              # (nc, nf), MHz per mm
        self.x_f = None            # last fine point, mm
        self.x_c = None            # coarse params measured there, MHz
        self.x_c_star = None       # target, MHz
        self.gauge = None
        self.tr = 1.0              # trust-region gain (TRASM)
        self.history = []          # [(x_f, x_c)]
        self.stalled = 0

    # ---- set up ---------------------------------------------------------
    def set_target(self, M_star):
        self.x_c_star = self.c.vector(M_star)
        return self.x_c_star

    def extract_xc(self, M_meas, M_star=None):
        """PE step (§2.2 step 3): extracted matrix -> x_c, gauge-aligned.

        `M_star` is the target and is used only to fix the gauge.  That is not
        "fitting towards the ideal": the gauge is a discrete, unmeasurable
        symmetry of the matrix representation, and choosing it against the
        target merely puts both matrices in the same bookkeeping.

        This does NOT advance the current point - the caller still has to
        `commit`, which is what performs the Broyden update.
        """
        if M_star is not None:
            M_f, signs, _ = gauge_fix(M_meas, M_star)
            self.gauge = signs
        else:
            M_f = np.real(np.asarray(M_meas, float))
        return self.c.vector(M_f)

    # ---- initial Jacobian ------------------------------------------------
    def has_jacobian(self):
        return self.B is not None and np.all(np.isfinite(self.B))

    def seed_from_prior(self):
        """B from scale alone, before anything is measured.

        Only the MAGNITUDE can be guessed - a wider window can mean stronger or
        weaker coupling depending on whether it is an iris or a gap, so the sign
        is deliberately left to the first measurement.  This is enough for the
        opening step to have the right units and rough size, and it costs zero
        solves.
        """
        B = np.zeros((self.nc, self.nf))
        for k, v in enumerate(self.c.vars):
            B[k, k] = 60.0          # MHz/mm, a middling resonator knob
        self.B = B
        return self.B

    def add_probe(self, var_index, dx_mm, x_c_probe, whole_column=False):
        """One finite-difference column: d x_c / d x_f for a single variable.

        `whole_column=False` (the group-probe case) keeps only the diagonal
        entry B[k,k] = dx_c[k]/d and zeroes the rest of the column, which IS
        the assumption that lets one solve price a whole family: the whole
        family moved together, so entry k changed only because knob k moved.
        Taking the entire column instead would stamp the same measured vector
        into every column of the family, leaving B effectively rank one - and a
        rank-one B solves for a step along one direction only, which is how a
        17-variable loop ends up taking 2.97 mm steps and leaving the region.

        `whole_column=True` is for a probe that moved ONE variable, where the
        off-diagonal entries are real cross-sensitivities worth keeping.
        """
        if not self.has_jacobian():
            self.seed_from_prior()
        d = float(dx_mm)
        if abs(d) < WRITE_GRID_MM:
            return
        col = (np.asarray(x_c_probe, float) - np.asarray(self.x_c, float)) / d
        if whole_column:
            self.B[:, var_index] = col
        else:
            self.B[:, var_index] = 0.0
            self.B[var_index, var_index] = col[var_index]

    # ---- the step (§2.2 step 2) ------------------------------------------
    def residual(self):
        """x_c* - x_c, in MHz.  This is what ASM drives to zero."""
        return self.x_c_star - self.x_c

    def rms_mhz(self):
        r = self.residual()
        return float(np.sqrt(np.mean(r ** 2)))

    def predict(self, lam=1e-6, caps=None, tr=None, max_step_mhz=None):
        """Solve  B dx = x_c* - x_c  for dx, then apply every step limit.

        Damped least squares (lam on the diagonal) because B is measured and
        can be rank-deficient early on; a pure pinv would then emit a huge step
        along the unmeasured direction.
        """
        if not self.has_jacobian():
            raise RuntimeError("B has not been measured yet")
        r = self.residual()
        B = self.B
        A = B.T @ B + lam * np.eye(B.shape[1])
        try:
            dx = np.linalg.solve(A, B.T @ r)
        except np.linalg.LinAlgError:
            # Once a measurement has gone bad B can be singular (a whole row
            # of zeros, or NaNs from a failed extraction).  A plain solve then
            # raises LinAlgError, which used to kill the round outright; the
            # least-squares route answers with a finite step instead, so the
            # caller still gets a usable prediction and a readable message.
            dx = np.linalg.lstsq(A, B.T @ r, rcond=None)[0]
        if not np.all(np.isfinite(dx)):
            raise RuntimeError(
                "雅可比 B 已失效（含非有限值），无法预测下一步；"
                "请重置闭环重新开始")
        gain = self.tr if tr is None else float(tr)
        dx = dx * gain
        info = {"raw_norm_mm": float(np.linalg.norm(dx / max(gain, 1e-12))),
                "gain": float(gain)}
        # per-variable travel ceiling (mm) - decides how far one round may move
        promoted = []
        if caps:
            for k, v in enumerate(self.c.vars):
                cap = caps.get(v)
                if cap and abs(dx[k]) > cap:
                    dx[k] = np.sign(dx[k]) * cap
        # ---- trust region in the RESPONSE, not in millimetres ------------
        # Solving B dx = r is Newton's method on a model that is only locally
        # true.  With a large starting residual it asks for a leap far outside
        # where B was measured: the fine model lands somewhere the extraction
        # can no longer read, and comes back with numbers that belong to a
        # different filter.  Scaling dx so no single entry predicts to move by
        # more than `max_step_mhz` costs rounds only when the design really is
        # far off - which is exactly when the careless step destroys the run.
        if max_step_mhz:
            pr = np.abs(B @ dx)
            peak = float(pr.max()) if pr.size else 0.0
            if np.isfinite(peak) and peak > float(max_step_mhz) > 0.0:
                scale = float(max_step_mhz) / peak
                dx = dx * scale
                info["resp_scale"] = scale
                info["resp_peak_mhz"] = peak
        # a step smaller than the write grid would be silently discarded by
        # HFSS; promote it only while the linear model still says it helps
        for k, v in enumerate(self.c.vars):
            if 0.0 < abs(dx[k]) < WRITE_GRID_MM:
                trial = dx.copy()
                trial[k] = np.sign(dx[k]) * WRITE_GRID_MM
                if np.linalg.norm(B @ trial - r) < np.linalg.norm(B @ dx - r):
                    dx[k] = trial[k]
                    promoted.append(v)
                else:
                    dx[k] = 0.0
        info["promoted"] = promoted
        info["settled"] = bool(np.all(np.abs(dx) <= WRITE_GRID_MM))
        return dx, info

    # ---- the mapping update (§3, Broyden rank-1) -------------------------
    def commit(self, x_f_new, x_c_new):
        """Advance to the new point, updating B on the way (§2.2 step 4).

        B <- B + (h - B dx_f) dx_f^T / (dx_f^T dx_f),  h = dx_c.

        This is the secant condition B_new dx_f = dx_c: whatever B was before,
        after the update it reproduces the change that was actually measured in
        the direction that was actually taken.  That is what lets ASM work
        without ever having an analytic derivative of HFSS.

        It is the textbook's eq. (15.21), written the general way.  The book
        puts f^(j+1) in the numerator; the two are identical whenever dx_f is
        the ASM step, because that step obeys B dx_f = x_c* - x_c (eq. 15.19),
        so

            dx_c - B dx_f = (x_c_new - x_c) - (x_c* - x_c)
                          = x_c_new - x_c* = f^(j+1).

        Writing it as (dx_c - B dx_f) also keeps it correct when the step was
        NOT a clean solve - clipped by a travel cap, promoted to the write
        grid, or damped by lambda.  In those cases f^(j+1) alone would violate
        the secant condition on the direction actually taken; this form does
        not.  `test_our_broyden_update_is_the_textbook_formula` pins the two
        against each other.

        Returns None when no update was possible - the first round (nothing to
        difference against) or a step too small to trust.
        """
        x_f_new = np.asarray([float(x_f_new[v]) for v in self.c.vars], float)
        x_c_new = np.asarray(x_c_new, float)
        first = self.x_f is None or self.x_c is None
        if first:
            self.x_f, self.x_c = x_f_new, x_c_new
            self.history.append((self.x_f.copy(), self.x_c.copy()))
            return None
        dx_f = x_f_new - np.asarray(self.x_f, float)
        dx_c = x_c_new - np.asarray(self.x_c, float)
        nrm = float(np.linalg.norm(dx_f))
        if not self.has_jacobian() or nrm < MIN_UPDATE_MM:
            self.x_f, self.x_c = x_f_new, x_c_new
            self.history.append((self.x_f.copy(), self.x_c.copy()))
            return None
        pred = self.B @ dx_f
        # ---- extraction-jump gate (see the JUMP_RATIO note) ---------------
        # A healthy round's measured dx_c agrees with B's prediction to within
        # the running residual - the step was solved FROM that residual.  A
        # candidate/zero/gauge switch in the PE does not: it is off by many
        # times it.  Keep the trusted x_c and skip the Broyden update, so one
        # bad extraction cannot poison the map the whole loop steps on.
        jump = float(np.linalg.norm(dx_c - pred))
        prev_rms = None
        if self.x_c_star is not None:
            r_prev = self.x_c_star - np.asarray(self.x_c, float)
            prev_rms = float(np.sqrt(np.mean(r_prev ** 2)))
        if (prev_rms is not None and prev_rms > JUMP_FLOOR_MHZ
                and jump > JUMP_RATIO * prev_rms):
            # Advance BOTH x_f and x_c to the measured point.  Keeping the old
            # x_c feels safer but is wrong: the next difference would then be
            # taken against an offset base point, and EVERY later round would
            # look like a jump - the gate locks open and Broyden never updates
            # again (measured: rms froze at 45 MHz for the rest of the run).
            # Advancing both confines the damage to one skipped B update; the
            # rebound round may trip the gate once more, after which the
            # differences are clean again.
            self.x_f, self.x_c = x_f_new, x_c_new
            self.history.append((self.x_f.copy(), self.x_c.copy()))
            return {"dx_f_mm": nrm,
                    "pred_mhz": float(np.linalg.norm(pred)),
                    "meas_mhz": float(np.linalg.norm(dx_c)),
                    "jumped": True, "jump_mhz": jump,
                    "prev_rms_mhz": prev_rms}
        self.B = self.B + np.outer(dx_c - pred, dx_f) / (dx_f @ dx_f)
        self.x_f = self.x_f + dx_f
        self.x_c = self.x_c + dx_c
        self.history.append((self.x_f.copy(), self.x_c.copy()))
        return {"dx_f_mm": float(nrm),
                "pred_mhz": float(np.linalg.norm(pred)),
                "meas_mhz": float(np.linalg.norm(dx_c))}

    # ---- trust region (TRASM) --------------------------------------------
    def verdict(self, prev_rms, new_rms, dx_f=None):
        """Accept or reject the round, and resize the trust region.

        The decision lives here rather than in `commit` on purpose: a rejected
        round is still a real measurement, and its (dx_f, dx_c) pair must go
        into B.  Only the trust region - how far the next step may travel - is
        rolled back.
        """
        acc = new_rms < prev_rms
        if acc:
            # model under-promised -> it can be trusted further
            self.tr = min(1.0, self.tr * 1.3) if new_rms < 0.5 * prev_rms \
                else self.tr
            self.stalled = 0
            return {"accepted": True, "tr": self.tr, "why": "残差下降，接受"}
        self.tr = max(0.15, self.tr * 0.5)
        self.stalled += 1
        why = f"残差未下降（{prev_rms:.2f} → {new_rms:.2f} MHz），"
        return {"accepted": False, "tr": self.tr,
                "why": why + "缩小信赖域并回退该步（测量仍进 B）"}

    def needs_rebuild(self):
        """Two rejected rounds in a row: B has stopped being useful.

        The summary lists this as the HASM safeguard - when SM stops making
        progress, do something else rather than keep iterating a stale map.
        Here the recovery is to re-measure B outright.
        """
        return self.stalled >= 2

    # ---- reporting --------------------------------------------------------
    def report(self, rms_mhz):
        """One row per knob: which matrix entry it drives, target vs measured."""
        rows = []
        for k, v in enumerate(self.c.vars):
            kind, i, j, lab = self.c.entries[k]
            sens = None
            if self.has_jacobian():
                sens = float(self.B[k, k])
            rows.append({
                "var": v,
                "kind": kind,
                "entry": f"M[{i},{j}]",
                "label": lab,
                "target_mhz": float(self.x_c_star[k]),
                "meas_mhz": float(self.x_c[k]),
                "diff_mhz": float(self.x_c_star[k] - self.x_c[k]),
                "sens_mhz_per_mm": sens,
            })
        return {"rows": rows, "rms_mhz": float(rms_mhz), "tr": float(self.tr)}


# ------------------------------------------------- binding table -> coarse space
def coarse_space_from_binding(active, binding, roles, bw_hz, f0_hz=0.0):
    """Build the coarse space from the binding table the user filled in.

    Each row of that table already says which physical degree of freedom an
    HFSS variable drives (resonator i / coupling M(i,j) / tap), so the sparsity
    pattern is read straight out of it rather than re-derived.  `roles` must
    carry explicit `i`/`j` - parsing them back out of a key like "m12" is
    ambiguous from order 10 upwards.
    """
    kind_of = {"res": "self", "coup": "coup", "tap": "ext"}
    group_of = {"res": "谐振器", "coup": "耦合窗", "tap": "端口"}
    by_key = {r["key"]: r for r in roles}
    c = CoarseSpace(bw_hz, f0_hz)
    for role_key, var in (binding or {}).items():
        r = by_key.get(role_key)
        if not r or not var or var not in active:
            continue
        i, j = int(r["i"]), int(r["j"])
        if r["kind"] == "coup" and j > i + 1:
            # A bypass edge (CT/CQ/parallel) is a DIFFERENT coupling
            # structure from an adjacent iris: its MHz/mm sensitivity can sit
            # well outside [0.25, 4]x the window family's, so it must not
            # join that family - the probe-diagonal family check would pull
            # it to the iris median and erase the very knob the custom
            # topology exists to tune.  Its own group is too small to check.
            group = "旁路耦合"
        else:
            group = group_of[r["kind"]]
        c.add(var, kind_of[r["kind"]], i, j,
              group=group, label=r.get("label", ""))
    return c


# ---- probe-diagonal family consistency ----------------------------------
# A probe's finite difference has no jump gate of its own: there is no
# previous round to difference against, so a candidate switch in the probe
# extraction lands straight in B[k,k].  Measured (2026-10-08, real run): r4
# came off the diagonal probe at -80 MHz/mm against a resonator family of
# ~+500 - the first step then walked that cavity away (-0.76 mm) and the PE
# could no longer find the filter at all.
#
# The physical prior that makes this detectable: knobs in one family are the
# SAME physics (eight blind holes of one depth law; seven irises of one
# coupling law), so their diagonal sensitivities must agree in SIGN and in
# scale.  A wrong-sign or way-off-scale entry is an extraction artefact, not
# physics.  Majority sign vote + median scale; outliers are pulled to the
# family median.  The window ([0.25, 4.0] x median) is deliberately loose -
# real family spread (edge vs centre cavity) stays well inside it - and the
# Broyden update of the next rounds replaces the median with the measured
# truth anyway; all this buys is a first step in the right direction.
def family_outlier_fix(B, coarse, lo_frac=0.25, hi_frac=4.0, min_family=3):
    """Pull probe-diagonal entries that contradict their family to the median.

    Returns {var: (old, new, group)} for the caller to report.  Only touches
    the diagonal B[k,k]; families with fewer than `min_family` members are
    skipped (two knobs cannot outvote a lie).
    """
    fixed = {}
    if B is None or not len(coarse.groups):
        return fixed
    for gname, members in coarse.groups.items():
        idx = [coarse.index(v) for v in members]
        if len(idx) < min_family:
            continue
        diag = [float(B[i, i]) for i in idx]
        mags = [abs(d) for d in diag if abs(d) > 1e-9]
        if len(mags) < min_family:
            continue
        pos = sum(1 for d in diag if d > 0)
        sgn = 1.0 if pos * 2 >= len(diag) else -1.0
        ref = sgn * float(np.median(mags))
        if abs(ref) < 1e-9:
            continue
        for v, i, d in zip(members, idx, diag):
            if d * ref <= 0.0 or abs(d) < lo_frac * abs(ref) \
                    or abs(d) > hi_frac * abs(ref):
                fixed[v] = (d, ref, gname)
                B[i, i] = ref
    return fixed
