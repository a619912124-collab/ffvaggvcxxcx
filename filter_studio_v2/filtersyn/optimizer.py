"""Stopband specifications, lossy insertion loss and zero optimisation.

Theory
------
A uniform unloaded Q on every resonator enters the N+2 coupling matrix as
a conductance delta on each resonator diagonal, with

    delta = 1 / (Q_u * FBW)                      (normalized lowpass domain)

The response formula is  A(Omega) = G + j*Omega*C + j*M  with
C = diag(0, 1, ..., 1, 0) - which is exactly the resonator projection - so

    A_loss(Omega) = G + j*Omega*C + j*M + delta*C = A(Omega - j*delta)

i.e. the lossy response is the lossless polynomial pair evaluated at

    s = delta + j*Omega.

Verified against direct inversion of the lossy coupling matrix to ~1e-13
(see tests/test_optimizer.py).  Two useful consequences:

* insertion loss depends only on the characteristic polynomials (the
  response), not on the particular coupling-matrix realisation, so folded
  / arrow / custom topologies all share the same loss figure;
* optimizing zero positions for minimum loss costs one polynomial
  evaluation per trial - milliseconds, no matrix synthesis involved.

Optimization problem solved here
--------------------------------
Given a fixed order N, fixed return loss and a fixed NUMBER of finite
transmission zeros (the user's current design), move the zeros so that

    minimize   worst-case in-band insertion loss at the given Q_u
    subject to each stopband spec: attenuation over [f_lo, f_hi] >= dB

Zeros are parameterized as Omega_k = sign_k * exp(t_k) so the |Omega| > 1
constraint holds automatically; the sign pattern is inherited from the
starting point (a zero cannot cross the passband).  Several starting
points are tried with a self-contained Nelder-Mead simplex.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .generalized import generalized_polynomials

# search bounds on |Omega|.
# Z_MAX keeps the zeros inside a physically meaningful stopband: |Omega| = 8
# is already ~3.7 GHz for a 2.0-2.3 GHz / 14 % filter, far beyond any
# parasitic-free stopband.  Without it the optimizer pushes unused zeros to
# infinity (which is correct - a zero at infinity is no zero at all - but
# useless: the message then advises to drop zeros instead).
Z_MIN = 1.02
Z_MAX = 8.0
_PEN = 100.0          # penalty weight per dB of stopband violation

# A spec is met when the achieved attenuation is not more than DB_TOL below
# it, and the optimizer aims GUARD_DB above it.  Both exist because the
# optimum of "minimize loss subject to the spec" sits exactly ON the
# constraint: without a guard the solver lands on the knife edge and a
# 1e-5 dB rounding error flips the design from "meets 95.0 dB" to "fails".
GUARD_DB = 0.10       # aim this far above the required attenuation
DB_TOL = 1e-3         # ...and count anything within this as met

# Stopband sampling.  The worst case over a band is a MINIMUM of a curve
# with one lobe per transmission zero, so a coarse grid misses the dips
# between the zeros and reports attenuation that the real response does
# not have (measured: up to 1.7 dB optimistic on a 41-point grid).  A grid
# dense enough to resolve the lobes costs almost nothing - the polynomial
# evaluation is vectorized and ~340 us of every objective call is spent
# building the polynomials, not sampling them.
SB_PTS_PER_OMEGA = 220
SB_MIN_PTS = 161
SB_MAX_PTS = 1201


# ---------------------------------------------------------------------------
# lossy response
# ---------------------------------------------------------------------------

def loss_delta(qu: float, fbw: float) -> float:
    """Normalized resonator loss delta = 1/(Q_u * FBW); 0 if Q_u is unset."""
    if not qu or not fbw or qu <= 0.0 or fbw <= 0.0:
        return 0.0
    return 1.0 / (float(qu) * float(fbw))


def _s(polys, omega, delta):
    return complex(delta) + 1j * np.asarray(omega, dtype=float)


def lossy_s21(polys, omega, delta):
    """S21 including uniform resonator loss, at normalized Omega."""
    return polys.s21(_s(polys, omega, delta))


def lossy_s11(polys, omega, delta):
    """S11 including uniform resonator loss, at normalized Omega."""
    return polys.s11(_s(polys, omega, delta))


def passband_loss(polys, delta, lo: float = -1.0, hi: float = 1.0,
                  n_pts: int = 201):
    """Insertion loss over the passband lo <= Omega <= hi (default |Omega|<=1).

    With a widened design band the REQUIRED band f1..f2 covers only part of
    the design band, so passing its Omega limits measures the loss the user
    actually cares about - and keeps designs with different widenings
    comparable (same physical band).

    Returns (centre_db, max_db, mean_db).  All are -20log10|S21| and
    therefore include the (small) mismatch loss of the ideal response.
    """
    om = np.linspace(float(lo), float(hi), n_pts)
    il = -20.0 * np.log10(np.maximum(np.abs(lossy_s21(polys, om, delta)), 1e-300))
    return float(il[il.size // 2]), float(il.max()), float(il.mean())


def _sb_grid(omega_lo: float, omega_hi: float, n_pts=None) -> np.ndarray:
    """Sampling grid for a stopband interval, dense enough to see the dips."""
    lo, hi = float(omega_lo), float(omega_hi)
    if hi <= lo:                                  # single point
        return np.array([lo])
    if n_pts is None:
        n = int(SB_PTS_PER_OMEGA * (hi - lo)) + 1
        n = max(SB_MIN_PTS, min(SB_MAX_PTS, n))
    else:
        n = max(3, int(n_pts))
    return np.linspace(lo, hi, n)


def stopband_attenuation(polys, omega_lo: float, omega_hi: float,
                         n_pts: int = None, delta: float = 0.0) -> float:
    """Worst-case (smallest) attenuation in dB over an Omega interval.

    The grid follows the width of the interval (see SB_PTS_PER_OMEGA); a
    fixed coarse grid systematically over-reads the attenuation because it
    steps over the dips between the transmission zeros.

    delta > 0 evaluates the LOSSY response (s = delta + j*Omega, uniform
    resonator Q) - what the user actually measures.  Out of band loss only
    adds attenuation, so the lossless figure (delta=0, the default) is the
    conservative one; the optimizer and the spec panel both report the
    lossy number so panel and HFSS agree.
    """
    om = _sb_grid(omega_lo, omega_hi, n_pts)
    s21 = lossy_s21(polys, om, delta)
    att = -20.0 * np.log10(np.maximum(np.abs(s21), 1e-300))
    return float(att.min())


def spec_margin(achieved: float, required: float) -> float:
    """Margin in dB, with the knife edge (-DB_TOL < m < 0) reported as 0."""
    m = float(achieved) - float(required)
    return 0.0 if -DB_TOL < m < 0.0 else m


def spec_ok(achieved: float, required: float) -> bool:
    """Is the spec met, allowing DB_TOL dB of numerical slack?"""
    return float(achieved) >= float(required) - DB_TOL


def evaluate_specs(polys, specs, delta: float = 0.0):
    """Attenuation achieved for each stopband spec (LOSSY at delta).

    specs: iterable of (omega_lo, omega_hi, required_db).
    delta = 1/(Q_u*FBW); 0 keeps the lossless response.  The achieved
    figure is what a measurement would show, so the panel and the
    optimizer both judge the specs on the lossy response.
    Returns a list of dicts with achieved dB and margin.
    """
    out = []
    for lo, hi, db in specs:
        att = stopband_attenuation(polys, lo, hi, delta=delta)
        out.append({"db": float(db), "achieved": att,
                    "margin": spec_margin(att, db), "ok": spec_ok(att, db)})
    return out


# ---------------------------------------------------------------------------
# CWG (ceramic waveguide) single-cavity Q vs pole count
# ---------------------------------------------------------------------------
# A CWG filter is one ceramic block carrying N blind holes; each hole is one
# resonator and its DEPTH is what sets f0.  Typical block: 6 mm tall, holes
# 4 mm deep.
#
# Change the pole count with the outside size pinned down and the holes are
# simply re-spread over the same footprint, in two staggered rows
#
#     8 poles -> 4+4        7 poles -> 4+3        9 poles -> 5+4
#
# sharing it equally.  Because the depth is fixed by f0 it does not follow
# the pole count, so the geometry that does change is the cell area:
#
#     cell area      ~ 1/N        hole diameter ~ sqrt(1/N)
#     hole depth     = const      cavity volume ~ 1/N
#
# and the single-cavity Q follows the volume share,
#
#     Q(N) = Q_ref * (N_ref / N) ** exponent,
#
# exponent = 1 being the usual rule of thumb: an 8-pole block at Q_u = 1000
# becomes a 7-pole at 1000*8/7 = 1143, a 9-pole at 1000*8/9 = 889.
#
# model="vs" is the conservative alternative - it tracks the volume/surface
# ratio of the hole instead of its raw volume, which saturates and therefore
# predicts a smaller spread.  It needs an absolute diameter, so the typical
# hole is taken as deep as it is wide (D0 = depth).
CWG_HEIGHT_MM = 6.0
CWG_HOLE_DEPTH_MM = 4.0
CWG_Q_MODELS = ("volume", "vs")


def cwg_layout(n: int, rows: int = 2):
    """Cavities per row for an N-pole block: 7 -> [4, 3], 8 -> [4, 4]."""
    n = int(n)
    rows = max(1, min(int(rows), n))
    base, extra = divmod(n, rows)
    return [base + (1 if i < extra else 0) for i in range(rows)]


def cwg_geometry(n: int, n_ref: int, model: str = "volume",
                 hole_mm: float = CWG_HOLE_DEPTH_MM):
    """Single-cavity figure of merit of an N-pole block, relative to n_ref.

    Block footprint and height fixed, N holes sharing the footprint equally.
    Returns the factor the single-cavity Q is multiplied by.
    """
    if n <= 0 or n_ref <= 0:
        return 1.0
    area_rel = float(n_ref) / float(n)          # cell area share
    if str(model) != "vs":
        return area_rel
    # V/S of a blind hole (radius-free form):  V/S = D*t / (2D + 4t)
    t = float(hole_mm) if hole_mm and hole_mm > 0 else CWG_HOLE_DEPTH_MM
    d0 = t                                       # typical hole: D0 = depth

    def vs(d):
        return (d * t) / (2.0 * d + 4.0 * t)

    return vs(d0 * math.sqrt(area_rel)) / vs(d0)


def scale_qu(qu_ref: float, n_ref: int, n_new: int, exponent: float = 1.0,
             model: str = "volume"):
    """Unloaded Q of one cavity when the filter size is kept constant.

    Q(N) = Q_ref * geometry(N)/geometry(N_ref) ** exponent, with the geometry
    factor taken from cwg_geometry().  For the default volume model that is
    the familiar Q_ref * (N_ref/N) ** exponent.
    """
    if not qu_ref or qu_ref <= 0 or n_ref <= 0 or n_new <= 0:
        return float(qu_ref or 0.0)
    g = cwg_geometry(n_new, n_ref, model=model)
    return float(qu_ref) * g ** float(exponent)


def qu_table(qu_ref: float, n_ref: int, orders, exponent: float = 1.0,
             model: str = "volume"):
    """Q_u per candidate order plus the CWG row layout, for display."""
    out = []
    for n in sorted({int(x) for x in orders}):
        q = scale_qu(qu_ref, n_ref, n, exponent, model=model)
        out.append({
            "order": n,
            "qu": q,
            "layout": "+".join(str(v) for v in cwg_layout(n)),
            "ratio": (q / float(qu_ref)) if qu_ref else 1.0,
            "is_ref": int(n) == int(n_ref),
        })
    return out


# ---------------------------------------------------------------------------
# the design band as a design variable
# ---------------------------------------------------------------------------
# Widening the DESIGN band around the REQUIRED band (the "external margin"
# df1/df2 of the GUI) is the cheapest lever there is on insertion loss:
#
#     delta = 1/(Q_u * FBW)      ->      IL ~ 1 / FBW
#
# so a band widened by 10 % loses ~10 % less, for free - no extra cavity, no
# extra zero.  It is not free in general, though: the stopband specs sit at
# FIXED frequencies, so widening pushes them towards the band edge in the
# normalized domain,
#
#     Omega_spec = (f/f0 - f0/f) / FBW      |Omega| shrinks as FBW grows
#
# and the attenuation there drops.  Measured on a 10-pole / 100 dB design:
# symmetric +5 MHz per side cut the loss 2.21 -> 1.67 dB but cost 14 dB of
# rejection on the side whose spec was only 15 MHz away, while +10 MHz on
# that side's OPPOSITE flank kept 100.10 dB and still gave 1.85 dB.
#
# So the widening has to be a variable, not a rule - and it has to be two
# variables (lower and upper), because the specs are almost never symmetric.
WIDEN_MAX_FRAC = 0.25        # default search limit: 25 % of BW per side
START_KEEP = 4               # simplex runs kept per design by _screen_starts
SCAN_KEEP = 2                # ... when scanning many (order, zero-count) designs
PROBE_POOL = 8               # candidates probed by a short simplex before that
START_PROBE = 45             # short-simplex iterations used to rank candidates
SCAN_PROBE = 35
NM_QUICK = ((0.30, 120), (0.15, 150))            # ~0.3 s per start
NM_FULL = ((0.30, 300), (0.12, 400), (0.04, 400), (0.012, 400))   # ~1.4 s
SCAN_POLISH_TOP = 4          # best designs re-solved with NM_FULL after a scan


@dataclass
class Band:
    """Required passband, fixed-frequency specs, unloaded Q - one unit (Hz).

    f_lo / f_hi are the band the SPEC demands; the filter is then designed
    over [f_lo - w_lo, f_hi + w_hi] and w_lo, w_hi are the free variables.
    """
    f_lo: float
    f_hi: float
    specs: list = field(default_factory=list)   # [(f_a, f_b, db)]
    qu: float = 0.0

    @property
    def bw(self) -> float:
        return float(self.f_hi) - float(self.f_lo)

    def geometry(self, w_lo: float = 0.0, w_hi: float = 0.0):
        """(f0, FBW) of the design band widened by (w_lo, w_hi)."""
        a, b = float(self.f_lo) - w_lo, float(self.f_hi) + w_hi
        if a <= 0.0 or b <= a:
            return 0.0, 0.0
        f0 = math.sqrt(a * b)
        return f0, (b - a) / f0

    def omega(self, f: float, f0: float, fbw: float) -> float:
        return (f / f0 - f0 / f) / fbw

    def specs_omega(self, w_lo: float = 0.0, w_hi: float = 0.0):
        """Stopband specs in the normalized domain of the widened band."""
        f0, fbw = self.geometry(w_lo, w_hi)
        if fbw <= 0:
            return []
        out = []
        for a, b, db in self.specs:
            oa = self.omega(float(a), f0, fbw)
            ob = self.omega(float(b), f0, fbw)
            out.append((min(oa, ob), max(oa, ob), float(db)))
        return out

    def req_omega(self, w_lo: float = 0.0, w_hi: float = 0.0):
        """Omega limits of the REQUIRED band inside the widened design band."""
        f0, fbw = self.geometry(w_lo, w_hi)
        if fbw <= 0:
            return -1.0, 1.0
        return (self.omega(self.f_lo, f0, fbw),
                self.omega(self.f_hi, f0, fbw))

    def delta(self, w_lo: float = 0.0, w_hi: float = 0.0) -> float:
        return loss_delta(self.qu, self.geometry(w_lo, w_hi)[1])


# ---------------------------------------------------------------------------
# Nelder-Mead simplex (numpy only - no scipy in this environment)
# ---------------------------------------------------------------------------

def nelder_mead(func, x0, step=0.25, tol=1e-10, max_iter=800,
                bounds=None):
    """Minimize func(x) over a real vector. Returns (x, fx, n_eval)."""
    x0 = np.asarray(x0, dtype=float)
    n = x0.size
    if n == 0:
        return x0.copy(), float(func(x0)), 1

    def clip(x):
        if bounds is None:
            return x
        return np.clip(x, bounds[0], bounds[1])

    sim = [clip(x0)]
    for i in range(n):
        p = x0.copy()
        p[i] += step
        sim.append(clip(p))
    sim = np.array(sim)
    fs = np.array([float(func(p)) for p in sim])
    n_eval = sim.shape[0]

    alpha, gamma, rho, sigma = 1.0, 2.0, 0.5, 0.5
    for _ in range(max_iter):
        order = np.argsort(fs)
        sim, fs = sim[order], fs[order]
        if np.max(np.abs(sim[1:] - sim[0])) < tol:
            break
        cen = sim[:-1].mean(axis=0)

        xr = clip(cen + alpha * (cen - sim[-1]))
        fr = float(func(xr))
        n_eval += 1
        if fr < fs[0]:
            xe = clip(cen + gamma * (cen - sim[-1]))
            fe = float(func(xe))
            n_eval += 1
            if fe < fr:
                sim[-1], fs[-1] = xe, fe
            else:
                sim[-1], fs[-1] = xr, fr
        elif fr < fs[-2]:
            sim[-1], fs[-1] = xr, fr
        else:
            if fr < fs[-1]:
                xc = clip(cen + rho * (cen - sim[-1]))
                fc = float(func(xc))
                n_eval += 1
                if fc <= fr:
                    sim[-1], fs[-1] = xc, fc
                    continue
            else:
                xc = clip(cen - rho * (cen - sim[-1]))
                fc = float(func(xc))
                n_eval += 1
                if fc < fs[-1]:
                    sim[-1], fs[-1] = xc, fc
                    continue
            for i in range(1, sim.shape[0]):
                sim[i] = clip(sim[0] + sigma * (sim[i] - sim[0]))
                fs[i] = float(func(sim[i]))
                n_eval += 1

    order = np.argsort(fs)
    return sim[order[0]], float(fs[order[0]]), n_eval


# ---------------------------------------------------------------------------
# zero optimization
# ---------------------------------------------------------------------------

def _wrap(z):
    """Omega -> (sign, log|Omega|) parameterization."""
    return math.copysign(1.0, z), math.log(abs(z))


def _unwrap(sign, t):
    return sign * math.exp(t)


def _obj_factory(order, rl_db, specs, delta, il_mode="max"):
    """Objective in t-space: passband loss + stopband violation penalty."""
    lo_b, hi_b = math.log(Z_MIN), math.log(Z_MAX)

    def obj(t, signs):
        for v in t:
            if not (lo_b - 0.35 <= v <= hi_b + 0.35):
                return 1e6
        zeros = [_unwrap(s, v) for s, v in zip(signs, t)]
        try:
            polys = generalized_polynomials(order, rl_db, zeros)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            return 1e6
        viol = 0.0
        for lo, hi, db in specs:
            try:
                att = stopband_attenuation(polys, lo, hi, delta=delta)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                return 1e6
            # aim GUARD_DB above the requirement so the solution does not
            # end up sitting on the knife edge of the constraint
            viol += max(0.0, float(db) + GUARD_DB - att)
        centre, mx, mean = passband_loss(polys, delta)
        il = {"centre": centre, "max": mx, "mean": mean}[il_mode]
        return il + _PEN * viol

    return obj


def _spec_sides(specs):
    """Merge the specs per side -> [(sign, omega_inner, omega_outer)].

    Sorted hardest first: the side whose innermost point sits closest to
    the band edge needs the most transmission zeros.
    """
    merged = {}
    for lo, hi, _db in specs:
        s = -1.0 if float(lo) < 0.0 else 1.0
        a, b = abs(float(lo)), abs(float(hi))
        a, b = min(a, b), max(a, b)
        if s in merged:
            merged[s] = (min(merged[s][0], a), max(merged[s][1], b))
        else:
            merged[s] = (a, b)
    return sorted(((s, a, b) for s, (a, b) in merged.items()),
                  key=lambda v: v[1])


def _side_allocations(nz, specs):
    """Sign vectors distributing nz zeros over the stopband sides.

    Each side gets a share inversely proportional to |Omega| of its hardest
    point - the side whose spec reaches closest to the band edge is the one
    that needs the most help.  The two neighbouring splits are generated as
    well, because the rounding is arbitrary and one extra zero either way
    can be several per cent of the loss.
    """
    sides = _spec_sides(specs)
    if nz <= 0 or not sides:
        return []
    w = [1.0 / max(a, Z_MIN) for _s, a, _b in sides]
    tot = sum(w)
    exact = [nz * wi / tot for wi in w]
    base = [int(math.floor(v)) for v in exact]
    left = sorted(range(len(sides)), key=lambda i: exact[i] - base[i],
                  reverse=True)
    for _ in range(nz - sum(base)):
        base[left[0]] += 1
        left = sorted(range(len(sides)), key=lambda i: exact[i] - base[i],
                      reverse=True)

    out, seen = [], set()

    def push(counts):
        if min(counts) < 0 or sum(counts) != nz:
            return
        sg = []
        for (s, _a, _b), k in zip(sides, counts):
            sg += [s] * int(k)
        key = tuple(sg)
        if len(sg) == nz and key not in seen:
            seen.add(key)
            out.append(sg)

    push(base)
    if len(sides) > 1:
        for src, dst in ((len(sides) - 1, 0), (0, len(sides) - 1)):
            c = list(base)
            if c[src] <= 0:
                continue
            c[src] -= 1
            c[dst] += 1
            push(c)
    return out


def _spread_seed(signs, specs, mode="linear"):
    """One zero per node of its own side's spec interval.

    Spread instead of clustered: a zero sitting on its side's inner/outer
    endpoint buys the most rejection per unit of added loss, so the seeds
    that matter start there rather than piled up next to the band edge.
    """
    sides = {s: (a, b) for s, a, b in _spec_sides(specs)}
    per = {s: signs.count(s) for s in set(signs)}
    done = {s: 0 for s in per}
    pos = []
    for s in signs:
        k, i = per[s], done[s]
        done[s] += 1
        a, b = sides.get(s, (1.3, 3.0))
        u = (i + 0.5) / k
        if mode == "cheby":                  # clustered to both ends
            u = 0.5 * (1.0 - math.cos(math.pi * u))
        pos.append(s * (a + u * (b - a)))
    return pos


def _start_obj(order, rl_db, specs, delta, il_mode):
    """Penalized objective used both for probing and for the real run."""
    return _obj_factory(order, rl_db, specs, delta, il_mode)


def _screen_starts(order, rl_db, specs, delta, key, cands, keep=None,
                   probe_iter=0, step=0.3, protected=()):
    """Rate the candidate starts cheaply and keep the most promising ones.

    Stage 1 evaluates each candidate once (building the polynomial costs far
    more than evaluating it, so this is ~1 % of a simplex run) and drops the
    ones that violate the specs hardest.

    Stage 2 runs a SHORT simplex from each survivor and ranks by the result:
    ranking by the raw start is a poor predictor, because a candidate that
    violates everything at t=0 can still sit in the basin the optimum is in
    - which is exactly how the distribution below the zeros behaves.  With
    ~50 iterations this costs a few ms per candidate and recovers most of
    the quality of running every candidate to convergence.
    """
    scored = []
    for idx, (sg, t) in enumerate(cands):
        z = [_unwrap(s, v) for s, v in zip(sg, t)]
        try:
            polys = generalized_polynomials(order, rl_db, z)
            sp = evaluate_specs(polys, specs, delta)
            nv = sum(1 for s in sp if not s["ok"])
            vv = sum(max(0.0, s["db"] - s["achieved"]) for s in sp)
            il = passband_loss(polys, delta)[key]
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            continue
        # idx is the caller's index into `cands`, so `protected` stays valid
        scored.append(((nv, round(vv, 6), il), idx, (sg, t)))
    scored.sort(key=lambda r: r[0])
    if keep is not None:
        keep = max(1, int(keep))
    pool = [(i, c) for _r, i, c in scored]          # full ranking, nothing lost
    prot = set(protected)
    mine = [c for i, c in pool if i in prot]
    if not probe_iter or len(pool) <= 1:
        return _compose([c for _i, c in pool], mine, keep)

    lo_b, hi_b = math.log(Z_MIN), math.log(Z_MAX)
    obj = _start_obj(order, rl_db, specs, delta,
                     {0: "centre", 1: "max", 2: "mean"}[key])
    # probe the head of the ranking plus every protected candidate, even if
    # the protected one was ranked nowhere near the head
    todo = list(range(min(PROBE_POOL, len(pool))))
    todo += [k for k, (i, _c) in enumerate(pool) if i in prot
             and k >= min(PROBE_POOL, len(pool))]
    probed = []
    best = {}
    for k in todo:
        idx, (sg, t) = pool[k]
        t0 = [min(max(v, lo_b), hi_b) for v in t]
        x, _f, _e = nelder_mead(lambda x: obj(x, sg), np.array(t0),
                                step=step, max_iter=probe_iter,
                                bounds=(lo_b, hi_b))
        try:
            polys = generalized_polynomials(order, rl_db,
                                            [_unwrap(s, v)
                                             for s, v in zip(sg, x)])
            sp = evaluate_specs(polys, specs, delta)
            nv = sum(1 for s in sp if not s["ok"])
            vv = sum(max(0.0, s["db"] - s["achieved"]) for s in sp)
            il = passband_loss(polys, delta)[key]
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            continue
        # keep the PROBED position: a further simplex from here starts where
        # the short run already arrived, so nothing is thrown away
        best[idx] = (sg, x.tolist())
        probed.append((idx, (nv, round(vv, 6), il)))
    probed.sort(key=lambda r: r[1])
    ranked = [best[i] for i, _r in probed if i in best]
    # the caller's own seeds (hand-drawn set, continuation of nz-1) come
    # first no matter how they ranked - they are what is being improved on
    mine = [best.get(i, c) for i, c in pool if i in prot]
    return _compose(ranked, mine, keep)


def _compose(ranked, mine, keep):
    """From `mine` first, then the best of `ranked`, take up to `keep`."""
    out, seen = [], set()
    for c in list(mine) + list(ranked):
        key = (tuple(c[0]), tuple(round(v, 6) for v in c[1]))
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
        if keep is not None and len(out) >= keep:
            break
    return out


def _starting_points(zeros, specs, order):
    """Candidate (signs, t) start vectors, deduplicated."""
    cands = []
    if zeros:
        sg = [_wrap(z)[0] for z in zeros]
        cands.append((tuple(sg), [math.log(max(abs(z), Z_MIN)) for z in zeros]))

    nz = len(zeros)
    if nz == 0:
        return cands

    # sides demanded by the specs (dominant side first)
    sides = []
    for lo, hi, _db in specs:
        mid = 0.5 * (lo + hi)
        s = math.copysign(1.0, mid) if abs(mid) > 1e-12 else 1.0
        mag = max(abs(lo), abs(hi), 1.2)
        sides.append((s, mag))
    if not sides:
        sides = [(1.0, 2.0)]

    for s, mag in sides:
        # zeros clustered around the spec frequency
        spread = [mag * f for f in (0.75, 0.95, 1.2, 1.6, 2.2)]
        t = [math.log(min(max(m, Z_MIN), Z_MAX)) for m in spread[:nz]]
        cands.append((tuple([s] * nz), t))
        # zeros evenly spread just outside the band on that side
        grid = np.linspace(1.4, max(3.0, mag), nz)
        cands.append((tuple([s] * nz),
                      [math.log(float(g)) for g in grid]))
    # distribute the zeros over the sides in proportion to how hard each
    # side is, each group spread over its own spec interval.  This is the
    # family the optimum belongs to with asymmetric specs (measured: omitting
    # it cost up to 0.17 dB, ~8 % of the loss, at 7-8 zeros).
    for sg in _side_allocations(nz, specs):
        for mode in ("linear", "cheby"):
            t = [math.log(min(max(abs(v), Z_MIN), Z_MAX))
                 for v in _spread_seed(sg, specs, mode)]
            cands.append((tuple(sg), t))
        # geometric ladder per side: the family the optimum sits in when the
        # specs are wide enough that the zeros do not have to fill them
        for base in (1.25, 1.75):
            c = {s: 0 for s in set(sg)}
            pos = []
            for s in sg:
                pos.append(s * base * (1.45 ** c[s]))
                c[s] += 1
            cands.append((tuple(sg),
                          [math.log(min(max(abs(v), Z_MIN), Z_MAX))
                           for v in pos]))

    # symmetric split (only if an even number of zeros)
    if nz % 2 == 0:
        half = nz // 2
        grid = np.linspace(1.5, 3.0, half)
        sg = [1.0] * half + [-1.0] * half
        t = [math.log(float(g)) for g in grid] * 2
        cands.append((tuple(sg), t))

    seen, uniq = set(), []
    for sg, t in cands:
        key = (sg, tuple(round(v, 6) for v in t))
        if key not in seen:
            seen.add(key)
            uniq.append((sg, t))
    return uniq


def _mag_from_specs(specs):
    """Characteristic |Omega| the specs live at (clipped to the search box)."""
    mags = [max(abs(lo), abs(hi)) for lo, hi, _ in specs] if specs else []
    m = max(mags) if mags else 2.0
    return min(max(m, 1.3), 0.8 * Z_MAX)


def _zero_seeds(nz, specs, cur_zeros=None, prev=None, limit=2):
    """Starting zero sets (length nz) to try for one (order, nz) design.

    `prev` is the best solution found for nz-1: seeding nz from it (plus one
    extra zero pushed far out) is far cheaper than restarting from scratch,
    and it is what keeps the whole scan inside a couple of seconds.
    """
    if nz <= 0:
        return []
    mmag = _mag_from_specs(specs)
    mids = [0.5 * (lo + hi) for lo, hi, _ in specs] if specs else []
    up = sum(1 for m in mids if m > 0)
    dn = sum(1 for m in mids if m < 0)
    side = -1.0 if dn > up else 1.0

    seeds = []
    if prev is not None and len(prev) == nz - 1:     # continue from nz-1
        if nz - 1 == 0:
            seeds.append([side * mmag])
        else:
            # The extra zero must start *inside* the useful stopband: parked
            # at the search bound it is inert and the simplex cannot drag it
            # back, which made every higher-nz design look worse than nz-1.
            far = side * min(max(abs(prev[-1]) * 1.25, mmag), 0.55 * Z_MAX)
            seeds.append(list(prev) + [far])
    # A zero on each side of the passband is very often the best design (it
    # buys rejection on both flanks for almost no extra loss), so the
    # symmetric start comes before the user's own one-sided guess.
    if nz % 2 == 0:                                  # symmetric pair
        half = nz // 2
        seeds.append([mmag * (0.9 + 0.5 * k) for k in range(half)]
                     + [-mmag * (0.9 + 0.5 * k) for k in range(half)])
    if cur_zeros:                                    # reuse the user's zeros
        z = [float(v) for v in cur_zeros[:nz]]
        while len(z) < nz:
            z.append((z[-1] if z else side * mmag) * 1.35)
        seeds.append(z[:nz])
    seeds.append([side * mmag * (0.8 + 0.45 * k) for k in range(nz)])
    seeds.append([side * mmag * (1.15 + 0.70 * k) for k in range(nz)])

    out, seen = [], set()
    for z in seeds:
        zc = [min(max(abs(v), Z_MIN), Z_MAX) * (1.0 if v >= 0 else -1.0)
              for v in z]
        key = tuple(round(v, 4) for v in zc)
        if key not in seen:
            seen.add(key)
            out.append(zc)
        if len(out) >= limit:
            break
    return out


def explore_designs(order, rl_db, zeros, specs, qu, fbw, il_mode="max",
                    orders=None, qu_exponent=1.0, qu_model="volume",
                    restarts=1, max_iter=90, max_zeros=None,
                    band: Band = None, widen_max: float = 0.0):
    """Scan order x zero-count and return every design ranked by loss.

    Unlike optimize_zeros (which only moves zeros), this walks the design
    space the user asked about: N-1 / N / N+1 poles and every admissible
    zero count 0 .. N-2.  Q_u is rescaled per order with scale_qu() so the
    comparison is fair - fewer poles in the same box means a higher Q.

    With `band` (and widen_max > 0) every design may also widen its own
    design band; the loss is then measured over the required band, so the
    designs remain comparable.

    Returns the designs sorted feasible-first, then by the chosen loss.
    """
    order = int(order)
    n_ref = order
    if orders is None:
        orders = [order - 1, order, order + 1]
    orders = sorted({int(n) for n in orders if 2 <= int(n) <= 12})
    specs = [(float(a), float(b), float(c)) for a, b, c in specs]
    cur = [float(z) for z in zeros]
    key = {"centre": 0, "max": 1, "mean": 2}[il_mode]
    nz_cur = len(cur)                 # zero-count window is relative to this

    designs = []
    for n in orders:
        q = scale_qu(qu, n_ref, n, qu_exponent, model=qu_model)
        delta = loss_delta(q, fbw)
        # a per-order Band: same required band and specs, Q_u rescaled
        nb = Band(band.f_lo, band.f_hi, band.specs, q) if band else None
        nz_max = max(0, n - 2)
        if max_zeros is not None:
            nz_max = min(nz_max, int(max_zeros))
        # scan only the current zero count and its two neighbours, exactly
        # like the order axis -> at most 3 x 3 = 9 candidate designs.
        nz_list = sorted({z for z in (nz_cur - 1, nz_cur, nz_cur + 1)
                          if 0 <= z <= nz_max})
        prev = None
        prev_w = (0.0, 0.0)
        for nz in nz_list:
            # Build the candidate starts ONCE per (order, zero-count) instead
            # of per seed: every seed's reflections cost the same polynomial
            # build, so screening them together buys far more coverage for
            # the same budget.
            cands, prot = [], []
            seeds = _zero_seeds(nz, specs, cur, prev) or [[]]
            for z0 in seeds:
                # the first entry of each seed is the seed's own zero set:
                # the continuation of nz-1, or the user's hand-drawn one
                own = _starting_points(z0, specs, n)
                prot.append(len(cands))
                cands.extend(own)
            # the first seed doubles as the "before" reference
            z_first = ([_unwrap(s, v) for s, v in zip(*cands[0])]
                       if (nz and cands) else [])
            if nb is not None and widen_max > 0:
                r = optimize_zeros_band(
                    n, rl_db, z_first, nb, il_mode=il_mode,
                    widen_max=widen_max, widen_start=prev_w,
                    restarts=restarts, max_iter=max_iter + 40 * nz,
                    starts=cands, keep=SCAN_KEEP, probe_iter=SCAN_PROBE,
                    protected=prot)
            else:
                r = optimize_zeros(n, rl_db, z_first, specs, delta,
                                   il_mode=il_mode, restarts=restarts,
                                   max_iter=max_iter + 40 * nz,
                                   starts=cands, keep=SCAN_KEEP,
                                   probe_iter=SCAN_PROBE, protected=prot)
            best = r
            if best is None:
                continue
            # each design owns its own band once the widening is a variable,
            # so everything downstream (zero -> MHz, delta, FBW) must use it.
            # f0 is None when nothing was widened: the caller's f0 still applies.
            fbw_n = float(best.get("fbw", fbw))
            f0_n = best.get("f0", None)
            prev = best["zeros"]
            prev_w = tuple(best.get("widen", (0.0, 0.0)))
            margins = [s["margin"] for s in best["specs"]]
            designs.append({
                "order": n,
                "n_zeros": nz,
                "zeros": best["zeros"],
                "qu": q,
                "delta": loss_delta(q, fbw_n),
                "f0": float(f0_n) if f0_n else None, "fbw": fbw_n,
                "widen": best.get("widen", [0.0, 0.0]),
                "il_design_db": best.get("il_design_db", best["il_db"]),
                "il_db": best["il_db"],
                "feasible": best["feasible"],
                "worst_margin": min(margins) if margins else None,
                "specs": best["specs"],
                "at_bound": best["at_bound"],
                "is_current": (n == n_ref and nz == len(cur)),
            })

    designs.sort(key=lambda d: (not d["feasible"], d["il_db"][il_mode]))
    # The scan uses the short schedule so two dozen designs stay affordable;
    # the shortfalls it leaves are not random, they are worst where the
    # landscape is most rugged - high zero counts, i.e. the interesting end.
    # Re-solve the leaders with the long schedule so the numbers that are
    # actually compared (and applied) are converged ones.
    for d in [x for x in designs if x["feasible"]][:SCAN_POLISH_TOP]:
        upd = _polish_design(d, rl_db, specs, il_mode, max_iter,
                             band=band, widen_max=widen_max)
        if upd is not None:
            d.update(upd)
    designs.sort(key=lambda d: (not d["feasible"], d["il_db"][il_mode]))
    return {
        "ok": True,
        "orders": orders,
        "il_mode": il_mode,
        "qu_ref": float(qu), "n_ref": n_ref, "qu_exponent": float(qu_exponent),
        "qu_model": qu_model,
        "qu_table": qu_table(qu, n_ref, orders, qu_exponent, model=qu_model),
        "guard_db": GUARD_DB,
        "widen_max": float(widen_max or 0.0),
        "designs": designs,
        "n_designs": len(designs),
    }


def _polish_design(d, rl_db, specs, il_mode, max_iter, band=None,
                   widen_max=0.0, keep=2):
    """Re-solve one scan design with the long restart schedule.

    Returns the fields to update, or None when the long run could not beat
    what the short one already had.
    """
    n, nz = int(d["order"]), int(d["n_zeros"])
    prev = [float(z) for z in d["zeros"]]
    if not nz:
        return None
    before = float(d["il_db"][il_mode])
    widened = bool(band) and widen_max > 0
    if widened:
        nb = Band(band.f_lo, band.f_hi, band.specs, float(d["qu"]))
        w0 = tuple(float(v) for v in d.get("widen", (0.0, 0.0)))
        starts = _starting_points(prev, nb.specs_omega(*w0), n)
        r = optimize_zeros_band(n, rl_db, prev, nb, il_mode=il_mode,
                                widen_max=widen_max, widen_start=w0,
                                max_iter=max_iter + 40 * nz,
                                starts=starts, keep=keep, plan=NM_FULL,
                                probe_iter=SCAN_PROBE)
    else:
        starts = _starting_points(prev, specs, n)
        r = optimize_zeros(n, rl_db, prev, specs, float(d["delta"]),
                           il_mode=il_mode, max_iter=max_iter + 40 * nz,
                           starts=starts, keep=keep, plan=NM_FULL,
                           probe_iter=SCAN_PROBE)
    if not r["feasible"] or r["il_db"][il_mode] > before - 1e-9:
        return None
    margins = [s["margin"] for s in r["specs"]]
    fbw_out = float(r.get("fbw", d["fbw"]))
    out = {
        "zeros": r["zeros"],
        "delta": loss_delta(float(d["qu"]), fbw_out),
        "f0": float(r["f0"]) if r.get("f0") else None,
        "fbw": fbw_out,
        "widen": r.get("widen", [0.0, 0.0]),
        "il_design_db": r.get("il_design_db", r["il_db"]),
        "il_db": r["il_db"],
        "feasible": True,
        "worst_margin": min(margins) if margins else None,
        "specs": r["specs"],
        "at_bound": r["at_bound"],
    }
    return out


def _run_plan(func, x0, lo_b, hi_b, plan, rank=None):
    """Nelder-Mead with restart inflation: each entry is (step, iterations).

    One long simplex run is NOT enough for this problem.  The loss landscape
    over 5-8 zero positions is rugged (every local minimum of the stopband
    attenuation is a constraint waiting to become active), and a simplex that
    shrinks early parks on the first point that satisfies its contraction
    test - measured on an 8-zero design: 300 iterations stopped at 2.22 dB,
    1200 at 2.22 dB, while re-inflating a fresh small simplex from the same
    point three times reached 2.06 dB.  Same optimizer, same start.
    """
    x = np.asarray(x0, dtype=float)
    if rank is not None:
        best_x, best_rk = np.array(x), rank(x)
    for step, iters in plan:
        x, _f, _n = nelder_mead(func, x, step=step, max_iter=iters,
                                bounds=(lo_b, hi_b))
        if rank is not None:
            x = np.asarray(x, dtype=float)
            rk = rank(x)
            if rk < best_rk:
                best_x, best_rk = np.array(x), rk
            x = np.array(best_x)          # restart from the incumbent
    return x


def optimize_zeros(order, rl_db, zeros, specs, delta, il_mode="max",
                   restarts=None, max_iter=600, starts=None, keep=None,
                   probe_iter=None, protected=(), plan=None):
    """Move the transmission zeros to minimize insertion loss.

    Order and the NUMBER of zeros are kept fixed; only their positions
    move.  Returns a dict with the optimized zeros, the achieved stopband
    margins and the loss before/after.
    """
    zeros = [float(z) for z in zeros]
    specs = [(float(a), float(b), float(c)) for a, b, c in specs]
    delta = float(delta)

    polys0 = generalized_polynomials(order, rl_db, zeros)
    il0 = passband_loss(polys0, delta)
    spec0 = evaluate_specs(polys0, specs, delta)
    feasible0 = all(s["ok"] for s in spec0) if specs else True
    n_viol0 = sum(1 for s in spec0 if not s["ok"])

    if not zeros:
        return {"ok": True, "zeros": [], "feasible": feasible0,
                "feasible_before": feasible0,
                "at_bound": False,
                "il_before_db": {"centre": il0[0], "max": il0[1], "mean": il0[2]},
                "il_db": {"centre": il0[0], "max": il0[1], "mean": il0[2]},
                "specs": spec0,
                "specs_before": spec0,
                "n_evals": 0,
                "message": "当前没有有限传输零点可移动（可增加零点或提高阶数）"}

    key = {"centre": 0, "max": 1, "mean": 2}[il_mode]
    obj = _obj_factory(order, rl_db, specs, delta, il_mode)
    cands = list(starts) if starts is not None else \
        _starting_points(zeros, specs, order)
    if starts is None:
        # index 0 is the user's own zero set - never drop it
        protected = tuple(protected) or ((0,) if zeros else ())
        if restarts is not None:
            cands = cands[:int(restarts)]
    # cheap ranking first: the simplex then only runs on the starts that can
    # plausibly win, which is what pays for the richer allocations above
    cands = _screen_starts(order, rl_db, specs, delta, key, cands,
                           keep=START_KEEP if keep is None else int(keep),
                           probe_iter=(START_PROBE if keep is None
                                       else int(probe_iter or 0)),
                           protected=protected)
    if plan is None:
        plan = NM_FULL if keep is None else NM_QUICK
        # the interactive run can afford the long schedule; a scan of two
        # dozen designs cannot, so those are polished again afterwards
    max_iter = max(120, int(max_iter))

    lo_b, hi_b = math.log(Z_MIN), math.log(Z_MAX)

    def _rank(sg, x):
        """Lexicographic rank: meet the specs first, then minimize loss.

        Comparing the penalized objective alone can prefer a start that
        buys a hair of loss with a hair of violation; ranking the actual
        achieved response keeps the answer on the feasible side.
        """
        z = [_unwrap(s, v) for s, v in zip(sg, x)]
        try:
            polys = generalized_polynomials(order, rl_db, z)
            sp = evaluate_specs(polys, specs, delta)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            return (1 << 30, 1e30, 1e30)
        nv = sum(1 for s in sp if not s["ok"])
        vv = sum(max(0.0, s["db"] - s["achieved"]) for s in sp)
        return (nv, round(vv, 6), passband_loss(polys, delta)[key])

    best = None
    n_eval = 0
    cand_out = []
    for sg, t in cands:
        t = [min(max(v, lo_b), hi_b) for v in t]
        f = lambda x: obj(x, sg)                       # noqa: E731
        x = _run_plan(f, t, lo_b, hi_b, plan,
                      rank=lambda v: _rank(sg, v))
        rk = _rank(sg, x)
        cand_out.append((rk, (sg, x)))
        if best is None or rk < best[0]:
            best = (rk, (sg, x))

    # keep the starting design when nothing beat it (it already satisfies
    # everything and the simplex only made the loss worse)
    rk0 = (n_viol0,
           round(sum(max(0.0, s["db"] - s["achieved"]) for s in spec0), 6),
           il0[key])
    if best is not None and rk0 <= best[0]:
        (sg, x) = ([1.0 if z >= 0 else -1.0 for z in zeros],
                   [math.log(max(abs(z), Z_MIN)) for z in zeros])
    else:
        (sg, x) = best[1]

    z_opt = [_unwrap(s, v) for s, v in zip(sg, x)]
    polys1 = generalized_polynomials(order, rl_db, z_opt)
    il1 = passband_loss(polys1, delta)
    spec_out = evaluate_specs(polys1, specs, delta)
    feasible = all(s["ok"] for s in spec_out) if specs else True

    # a zero parked at the search bound means the stopband spec does not
    # need it - the honest advice is to drop zeros (or the order) instead.
    at_bound = bool(zeros) and all(abs(z) >= 0.92 * Z_MAX for z in z_opt)

    label = {"centre": "中心插损", "max": "插损（通带最差）",
             "mean": "插损（通带平均）"}[il_mode]

    if specs and not feasible:
        worst = min(s["margin"] for s in spec_out)
        msg = ("未找到完全满足全部带外抑制要求的零点分布"
               f"（最差差 {abs(worst):.2f} dB）：可增加零点个数或提高阶数")
    elif at_bound:
        msg = (f"带外要求较宽松：当前 {order} 阶本身已可满足，零点应远离通带"
               f"（已置于搜索上限 |Ω| = {Z_MAX:g}），{label} {il0[key]:.3f} → "
               f"{il1[key]:.3f} dB。可减少零点个数以简化结构")
    elif not feasible0:
        # the starting design violated the specs: meeting them costs loss
        msg = (f"原设计未满足带外要求，零点已移至满足要求的位置"
               f"（留 {GUARD_DB:g} dB 余量）：{label} {il0[key]:.3f} → "
               f"{il1[key]:.3f} dB（满足抑制要求所必需的代价）")
    elif il1[key] > il0[key] - 1e-6:
        msg = "当前零点位置已接近最优（插损无进一步改善）"
    else:
        msg = f"{label} {il0[key]:.3f} dB → {il1[key]:.3f} dB"

    return {
        "ok": True,
        "zeros": z_opt,
        "feasible": feasible,
        "feasible_before": feasible0,
        "at_bound": at_bound,
        "il_mode": il_mode,
        "il_before_db": {"centre": il0[0], "max": il0[1], "mean": il0[2]},
        "il_db": {"centre": il1[0], "max": il1[1], "mean": il1[2]},
        "specs": spec_out,
        "specs_before": spec0,
        "n_evals": n_eval,
        "guard_db": GUARD_DB,
        "message": msg,
    }


# ---------------------------------------------------------------------------
# zeros + design-band width, jointly
# ---------------------------------------------------------------------------

def _obj_factory_band(order, rl_db, band, wmax, key):
    """Objective over (log|Omega_k|..., u_lo, u_hi); u = w / wmax in [0, 1]."""
    lo_z, hi_z = math.log(Z_MIN), math.log(Z_MAX)
    n_u = 2

    def obj(v, signs):
        nz = len(signs)
        t, u = v[:nz], v[nz:nz + n_u]
        for x in t:
            if not (lo_z - 0.35 <= x <= hi_z + 0.35):
                return 1e6
        for x in u:
            if not (-0.05 <= x <= 1.05):
                return 1e6
        w_lo = wmax * min(max(float(u[0]), 0.0), 1.0)
        w_hi = wmax * min(max(float(u[1]), 0.0), 1.0)
        f0, fbw = band.geometry(w_lo, w_hi)
        if fbw <= 0:
            return 1e6
        delta = loss_delta(band.qu, fbw)
        try:
            polys = generalized_polynomials(
                order, rl_db, [_unwrap(s, x) for s, x in zip(signs, t)])
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            return 1e6
        viol = 0.0
        for lo, hi, db in band.specs_omega(w_lo, w_hi):
            try:
                att = stopband_attenuation(polys, lo, hi, delta=delta)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                return 1e6
            viol += max(0.0, db + GUARD_DB - att)
        a, b = band.req_omega(w_lo, w_hi)
        return passband_loss(polys, delta, a, b)[key] + _PEN * viol

    return obj


def _rank_band(order, rl_db, band, key, signs, v, wmax):
    """(violated specs, total violation, in-band loss) of one solution."""
    nz = len(signs)
    w_lo = wmax * min(max(float(v[nz]), 0.0), 1.0)
    w_hi = wmax * min(max(float(v[nz + 1]), 0.0), 1.0)
    try:
        polys = generalized_polynomials(
            order, rl_db, [_unwrap(s, x) for s, x in zip(signs, v[:nz])])
        sp = evaluate_specs(polys, band.specs_omega(w_lo, w_hi),
                            delta=band.delta(w_lo, w_hi))
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        return (1 << 30, 1e30, 1e30)
    nv = sum(1 for s in sp if not s["ok"])
    vv = sum(max(0.0, s["db"] - s["achieved"]) for s in sp)
    a, b = band.req_omega(w_lo, w_hi)
    return (nv, round(vv, 6), passband_loss(polys, band.delta(w_lo, w_hi),
                                            a, b)[key])


def optimize_zeros_band(order, rl_db, zeros, band: Band, il_mode="max",
                        widen_max: float = 0.0, widen_start=(0.0, 0.0),
                        restarts=None, max_iter=600, starts=None, keep=None,
                        probe_iter=None, protected=(), plan=None):
    """Move the zeros AND widen the design band to minimize in-band loss.

    Order and zero COUNT stay fixed; the free variables are the zero
    positions plus how far the design band is widened beyond the required
    band on each side (lower, upper).  Loss is always measured over the
    REQUIRED band, so designs with different widenings stay comparable; the
    stopband specs stay pinned to their fixed frequencies and are what stops
    the widening.  See the Band docstring for the trade-off.

    Returns the same dict as optimize_zeros plus the widening, the resulting
    (f0, FBW, band edges) and the loss over both bands.
    """
    zeros = [float(z) for z in zeros]
    key = {"centre": 0, "max": 1, "mean": 2}[il_mode]
    wmax = max(0.0, float(widen_max))
    w0 = (min(max(float(widen_start[0]), 0.0), wmax) if wmax > 0 else 0.0,
          min(max(float(widen_start[1]), 0.0), wmax) if wmax > 0 else 0.0)
    # Starting at an inherited (large) widening is fast when it works, but a
    # simplex that begins deep in violation does not walk back to w = 0, and
    # the design is then reported infeasible although the un-widened one is
    # fine.  So u = 0 is always tried too, and the better of the two wins.
    u_starts = [(w0[0] / wmax if wmax > 0 else 0.0,
                 w0[1] / wmax if wmax > 0 else 0.0)]
    if wmax > 0 and (u_starts[0][0] > 0.02 or u_starts[0][1] > 0.02):
        u_starts.append((0.0, 0.0))
    u0 = u_starts[0]

    def _eval(w_lo, w_hi, zs):
        """(polys, specs, loss over required band, loss over design band)."""
        f0, fbw = band.geometry(w_lo, w_hi)
        delta = loss_delta(band.qu, fbw)
        polys = generalized_polynomials(order, rl_db, zs)
        sp = evaluate_specs(polys, band.specs_omega(w_lo, w_hi), delta)
        a, b = band.req_omega(w_lo, w_hi)
        return polys, sp, passband_loss(polys, delta, a, b), \
            passband_loss(polys, delta), f0, fbw

    polys0, spec0, il0, il0d, f0_0, fbw_0 = _eval(w0[0], w0[1], zeros)
    feasible0 = all(s["ok"] for s in spec0) if spec0 else True
    n_viol0 = sum(1 for s in spec0 if not s["ok"])

    cands = list(starts) if starts is not None else \
        (_starting_points(zeros, band.specs_omega(*w0), order) or [([], [])])
    if starts is None and restarts is not None:
        cands = cands[:int(restarts)]
    cands = _screen_starts(order, rl_db, band.specs_omega(*w0),
                           band.delta(*w0), key, cands,
                           keep=START_KEEP if keep is None else int(keep),
                           probe_iter=(START_PROBE if keep is None
                                       else int(probe_iter or 0)),
                           protected=protected)
    if plan is None:
        plan = NM_FULL if keep is None else NM_QUICK

    lo_z, hi_z = math.log(Z_MIN), math.log(Z_MAX)
    # every start must have the same dimension as the zero vector below
    if cands:
        n_dim = len(cands[0][1])
        cands = [c for c in cands if len(c[1]) == n_dim and
                 len(c[0]) == n_dim]
    lo_v = np.array([lo_z] * n_dim + [0.0, 0.0]) if cands else \
        np.array([0.0, 0.0])
    hi_v = np.array([hi_z] * n_dim + [1.0, 1.0]) if cands else \
        np.array([1.0, 1.0])
    obj = _obj_factory_band(order, rl_db, band, wmax, key)

    best, n_eval = None, 0
    for u0 in u_starts:
        for sg, t in cands:
            t = [min(max(v, lo_z), hi_z) for v in t]
            v = np.array(list(t) + list(u0))
            f = lambda x: obj(x, sg)                       # noqa: E731
            x = _run_plan(f, v, lo_v, hi_v, plan,
                          rank=lambda q: _rank_band(order, rl_db, band, key,
                                                    sg, q, wmax))
            rk = _rank_band(order, rl_db, band, key, sg, x, wmax)
            if best is None or rk < best[0]:
                best = (rk, (sg, x))
    u0 = u_starts[0]

    rk0 = (n_viol0,
           round(sum(max(0.0, s["db"] - s["achieved"]) for s in spec0), 6),
           il0[key])
    n_dim = len(cands[0][1]) if cands else 0
    if n_dim and len(zeros) != n_dim:      # keep the vector dimensions in sync
        zeros = [_unwrap(s, v) for s, v in zip(*cands[0])]
        polys0, spec0, il0, il0d, f0_0, fbw_0 = _eval(w0[0], w0[1], zeros)
        n_viol0 = sum(1 for s in spec0 if not s["ok"])
        rk0 = (n_viol0,
               round(sum(max(0.0, s["db"] - s["achieved"])
                         for s in spec0), 6), il0[key])
    if best is None or rk0 <= best[0]:     # nothing better than the start
        sg = [1.0 if z >= 0 else -1.0 for z in zeros]
        x = np.array([math.log(max(abs(z), Z_MIN)) for z in zeros]
                     + list(u0))
    else:
        sg, x = best[1]

    nz = len(sg)
    u = (min(max(float(x[nz]), 0.0), 1.0),
         min(max(float(x[nz + 1]), 0.0), 1.0))
    w = (wmax * u[0], wmax * u[1])
    z_opt = [_unwrap(s, val) for s, val in zip(sg, x[:nz])]
    polys1, spec_out, il1, il1d, f0, fbw = _eval(w[0], w[1], z_opt)
    feasible = all(s["ok"] for s in spec_out) if spec_out else True
    at_bound = bool(zeros) and all(abs(z) >= 0.92 * Z_MAX for z in z_opt)

    label = {"centre": "中心插损", "max": "插损（通带最差）",
             "mean": "插损（通带平均）"}[il_mode]
    widened = w[0] > 1e-9 or w[1] > 1e-9
    bw = max(band.bw, 1e-30)
    # widening is quoted in % of the required bandwidth: the message stays
    # correct whatever frequency unit the caller used
    w_txt = (f"通带展宽 下 {w[0] / bw * 100:.2f}% / 上 {w[1] / bw * 100:.2f}% BW"
             f"（FBW {fbw_0 * 100:.3f}% → {fbw * 100:.3f}%），"
             if widened else "")

    if spec_out and not feasible:
        worst = min(s["margin"] for s in spec_out)
        msg = ("未找到完全满足全部带外抑制要求的方案"
               f"（最差差 {abs(worst):.2f} dB）：可增加零点个数或提高阶数")
    elif il1[key] > il0[key] - 1e-6:
        msg = ("当前设计已接近最优（展宽与零点均无进一步改善）" if widened
               else "当前零点位置已接近最优（插损无进一步改善）")
    else:
        msg = (f"{w_txt}{label} {il0[key]:.3f} → {il1[key]:.3f} dB"
               "（需求带内）")

    f_lo, f_hi = band.f_lo - w[0], band.f_hi + w[1]
    return {
        "ok": True,
        "zeros": z_opt,
        "feasible": feasible,
        "feasible_before": feasible0,
        "at_bound": at_bound,
        "il_mode": il_mode,
        "widen": [float(w[0]), float(w[1])],
        "widen_max": wmax,
        "f_lo": float(f_lo), "f_hi": float(f_hi),
        "f0": float(f0), "fbw": float(fbw),
        "fbw_before": float(fbw_0),
        "il_before_db": {"centre": il0[0], "max": il0[1], "mean": il0[2]},
        "il_db": {"centre": il1[0], "max": il1[1], "mean": il1[2]},
        "il_design_db": {"centre": il1d[0], "max": il1d[1], "mean": il1d[2]},
        "il_design_before_db": {"centre": il0d[0], "max": il0d[1],
                                "mean": il0d[2]},
        "specs": spec_out,
        "specs_before": spec0,
        "n_evals": n_eval,
        "guard_db": GUARD_DB,
        "message": msg,
    }
