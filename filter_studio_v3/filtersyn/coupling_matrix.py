"""Unified coupling-matrix object + topology classification + Cameron's
standard transforms (§8.3-§8.4, §10.3).

This module is the SINGLE passage for a coupling matrix between synthesis,
extraction (VFSp) and the ASM closed loop.  A ``CouplingMatrix`` carries
both the (N+2)x(N+2) matrix AND a ``TopoPattern`` describing the
bypass-coupling topology it realizes.  The pattern is classified ONCE by
``classify_pattern`` - CQ / BOX / parallel pair / tap / custom - so the
rest of the pipeline never re-derives the topology kind from a raw edge
set (the old behaviour: every user edge list degraded to "custom").

Node convention (Cameron §8.4 "Synthesis of the N+2 Coupling Matrix"):
an N-th order filter is an (N+2)x(N+2) matrix, node 0 = source S,
nodes 1..N = resonators, node N+1 = load L.

Classification rules (this project's convention, agreed with the user;
Cameron §9-§11 gives the canonical forms, the folded-variant labels are
local):

    0 bypass edges             -> FOLDED  折叠 canonical
    1 bypass, span 2           -> CT      级联三节点（含源端 0-2 / 负载端
                                          k-L 变体，用户约定：S-2 = CT）
    1 bypass, span > 2         -> BOX     单零点 Box（任意跨度）
    2 bypass, shared node      -> CQ      folded 变体（如 2-5 + 2-4）；共享
                                          节点为 S/L 时是源端/负载端 CQ
                                          （如 0-2 + 0-3 = CQ·源端）
    2 bypass, parallel pair    -> BOX     双零点 Box ((i,i+2)+(i+1,i+3))
    2 bypass, disjoint nodes   -> PAIR    并列对
    mixed tap + internal       -> CUSTOM  端抽头 + 内部旁路混合
    other                      -> CUSTOM  自定义耦合

Standard transforms (Part III below) - the analytic similarity-rotation
sequences of the book, each one a short, auditable list of
(element, pivot, sign) annihilation steps in the sense of §8.3.1 eqs.
(8.37)/(8.38):

    to_folded     §8.4.2 / Table 8.6 - N+2 transversal -> folded canonical
                  (fold support = mainline + diagonal + anti-diagonals
                  i+j in {N+1, N+2})
    to_arrow      §10.3.2.2 / Table 10.5 - any canonical form -> arrow
                  (all cross-couplings parked in the last row/column)
    create_trisection / pull_trisection
                  §10.3.2.3 eqs. (10.16)-(10.19) - create a CT for a given
                  TZ at the arrow tip and pull it up the diagonal (complex
                  TZs supported: eq. (10.20)/(10.21) complex angles)
    merge_quartet §10.3.3.2/10.3.3.3 - two conjoined trisections -> CQ
                  ("gather in" + fold within the 4x4 submatrix)

Realization (synthesis side) of an arbitrary user pattern stays on the
generic LM Givens path (``realize`` / ``align``, Cameron §11.5 "moving a
zero by rotation") - it realizes every well-posed case to machine
precision, including the port-anchored patterns the pure rotation group
cannot reach without the D(s) port-scale gauge.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from .generalized import _lm, _rot


# ---------------------------------------------------------------------------
# pattern model
# ---------------------------------------------------------------------------
FOLDED = "folded"
CT = "ct"            # single bypass with span 2 (triplet: 0-2 / 1-3 / k-L)
BOX = "box"          # single bypass with span > 2, or 2-bypass parallel pair
CQ = "cq"            # 2-bypass diagonal pair (canonical) or folded variant
PAIR = "pair"        # 2 disjoint bypasses
TAP = "tap"          # port-touching bypass (S-k / k-L / S-L), kept for the
                     # pure-tap edge sets the CT rule does not absorb
CUSTOM = "custom"

_KIND_CN = {
    FOLDED: "折叠 canonical",
    CT: "CT",
    BOX: "Box",
    CQ: "CQ",
    PAIR: "并列对",
    TAP: "端抽头",
    CUSTOM: "自定义耦合",
}

_VARIANT_CN = {
    "single": "·单零点",
    "internal": "·级联三节点",
    "ct_chain": "·级联三节点链",
    "diagonal": "·级联四节点（双零点）",
    "parallel": "·平行对（双零点）",
    "folded": "·folded 变体（双零点，共享节点）",
    "port_s": "·源端抽头",
    "port_l": "·负载端抽头",
    "port_sl": "·源-负载直接耦合",
    "mixed": "·混合端抽头",
}

# kind-specific overrides (the same variant word means different sections
# for a CT and a CQ)
_VARIANT_CN_BY_KIND = {
    ("ct", "src"): "·源端（S 起三节点）",
    ("ct", "load"): "·负载端（三节点收 L）",
    ("cq", "src"): "·源端（S 起四节点）",
    ("cq", "load"): "·负载端（四节点收 L）",
}


@dataclass
class TopoPattern:
    """Classified bypass-coupling topology of one coupling matrix."""
    edges: list                  # normalized bypass edges (i, j), 0-based, i<j
    n2: int                      # matrix dimension (N+2)
    kind: str                    # FOLDED / BOX / CQ / PAIR / TAP / CUSTOM
    variant: str = ""            # sub-label, see _VARIANT_CN
    n_zeros: int = 0             # bypass count == expected finite-zero count
    notes: str = ""

    @property
    def name_cn(self) -> str:
        v = (_VARIANT_CN_BY_KIND.get((self.kind, self.variant))
             or _VARIANT_CN.get(self.variant, ""))
        return _KIND_CN[self.kind] + v

    def needs_refit(self) -> bool:
        """True when the topology carries entries the folded canonical form
        cannot hold.  The PE pipeline always returns the folded matrix; a
        bypass target (CQ/BOX/PAIR/TAP/...) must be re-fitted onto its own
        sparsity pattern (fit_pattern_response) so the closed loop can read
        the bypass knobs."""
        return self.kind != FOLDED


@dataclass
class CouplingMatrix:
    """Matrix + pattern + the metadata synthesis/extraction attach to it."""
    m: np.ndarray                        # (n2, n2) real or complex
    pattern: TopoPattern
    port_caps: tuple = (0.0, 0.0)
    polys: object = None                 # Polys (synthesis side); None on extraction side
    source: str = "synthesis"            # synthesis / extraction / target
    rmse: float = 0.0                    # realization / alignment residual
    warnings: list = field(default_factory=list)

    @property
    def n2(self) -> int:
        return int(self.m.shape[0])

    @property
    def na(self) -> int:
        return int(self.m.shape[0]) - 2


def normalize_edges(edges, n2: int) -> list:
    """Normalize raw user edges: sort (i<j), drop mainline (j=i+1) and
    diagonal, dedup.  Used by classification AND by callers that need the
    canonical edge list."""
    norm = []
    for e in edges or []:
        i, j = int(e[0]), int(e[1])
        if i > j:
            i, j = j, i
        if j == i + 1 or i == j:
            continue
        if (i, j) not in norm:
            norm.append((i, j))
    return norm


# ---------------------------------------------------------------------------
# classification
# ---------------------------------------------------------------------------
def classify_pattern(edges, n2: int, zeros=()) -> TopoPattern:
    """Identify the standard topology kind of a user bypass-edge set.

    ``n2`` is the full matrix dimension (order + 2); node 0 is the source,
    node n2-1 the load, 1..n2-2 the resonators.
    """
    SRC, LOAD = 0, n2 - 1
    norm = normalize_edges(edges, n2)

    if not norm:
        return TopoPattern(edges=[], n2=n2, kind=FOLDED, n_zeros=0,
                           notes="无旁路耦合（折叠 canonical）")

    # ---- single bypass: CT (span 2) / Box (span > 2) / port tap ----------
    if len(norm) == 1:
        i, j = norm[0]
        if j - i == 2:
            v = ("src" if i == SRC
                 else ("load" if j == LOAD else "internal"))
            return TopoPattern(edges=norm, n2=n2, kind=CT, variant=v,
                               n_zeros=1,
                               notes=f"跨 {i}-{j} 三个连续节点 → CT·级联三节点"
                                     f"（{'源端' if v == 'src' else '负载端' if v == 'load' else '内部'}）")
        if i == SRC or j == LOAD:
            v = ("port_sl" if (i == SRC and j == LOAD)
                 else ("port_s" if i == SRC else "port_l"))
            return TopoPattern(edges=norm, n2=n2, kind=TAP, variant=v,
                               n_zeros=1,
                               notes="跨端口节点的旁路（跨度 > 2）→ 端抽头零点")
        return TopoPattern(edges=norm, n2=n2, kind=BOX, variant="single",
                           n_zeros=1,
                           notes=f"单旁路（{i}-{j}，跨度 {j - i}）→ 单零点 Box")

    # ---- 2 bypasses: shared-node CQ first (S/L-anchored included) --------
    # 用户的 §8.4 约定：0-2 + 0-3（共享 S）= CQ·源端；内部 2-5 + 2-4 =
    # CQ·folded 变体；负载端镜像 k-L + (k-1)-L = CQ·负载端。
    # S-L 直连边不属于任何 CQ，留给下面的端抽头分支。
    if len(norm) == 2:
        (a, b), (c, d) = norm
        nodes = sorted({a, b, c, d})
        shared = [n for n in nodes if (n in (a, b)) and (n in (c, d))]
        has_sl = any(e == (SRC, LOAD) for e in norm)
        if len(nodes) == 3 and not has_sl:
            v = ("src" if shared[0] == SRC
                 else ("load" if shared[0] == LOAD else "folded"))
            label = ("S" if shared[0] == SRC
                     else ("L" if shared[0] == LOAD else str(shared[0])))
            return TopoPattern(edges=norm, n2=n2, kind=CQ, variant=v,
                               n_zeros=2,
                               notes=f"共享节点 {label} 的两条旁路 "
                                     f"({a}-{b})({c}-{d}) → CQ"
                                     + ("·源端" if v == "src" else
                                        "·负载端" if v == "load" else
                                        "·folded 变体"))

    # ---- port-touching edge SETS (2+ edges) ------------------------------
    has_s = any(i == SRC for i, _ in norm)
    has_l = any(j == LOAD for _, j in norm)
    if has_s or has_l:
        internal = [(i, j) for i, j in norm if i != SRC and j != LOAD]
        if not internal:
            sl_direct = any(i == SRC and j == LOAD for i, j in norm)
            v = "port_sl" if sl_direct else ("mixed" if (has_s and has_l)
                                             else ("port_s" if has_s else "port_l"))
            return TopoPattern(edges=norm, n2=n2, kind=TAP, variant=v,
                               n_zeros=len(norm),
                               notes="端抽头零点（含端口节点的 bypass）")
        taps = [(i, j) for i, j in norm if i == SRC or j == LOAD]
        if all(j - i == 2 for (i, j) in norm):
            # every edge spans exactly 3 consecutive nodes: a cascade of
            # trisections (port taps included) - realizable section by
            # section, just beyond the named 1/2-bypass forms
            v = "ct_chain"
            notes = (f"级联三节点链（{len(norm)} 段，均为跨 2）："
                     f"端抽头 {len(taps)} 段 + 内部三节点 {len(internal)} 段，"
                     f"逐段 CT 可综合")
        else:
            v = ""
            notes = ("端抽头 + 内部旁路混合：自定义耦合")
        return TopoPattern(edges=norm, n2=n2, kind=CUSTOM, variant=v,
                           n_zeros=len(norm), notes=notes)

    if len(norm) == 2:
        (a, b), (c, d) = norm
        nodes = sorted({a, b, c, d})
        if len(nodes) == 4:
            lo, hi = nodes[0], nodes[-1]
            consecutive = (hi - lo == 3 and nodes == list(range(lo, lo + 4)))
            if consecutive:
                # NOTE: the Cameron "diagonal" pair (i,i+3)+(i+1,i+2) can
                # never appear here - (i+1,i+2) is mainline and was dropped
                # by normalize_edges.  The only realizable 4-consecutive-node
                # 2-bypass form without a shared node is the parallel pair.
                pair_set = {(a, b), (c, d)}
                if pair_set == {(lo, lo + 2), (lo + 1, lo + 3)}:
                    return TopoPattern(
                        edges=norm, n2=n2, kind=BOX, variant="parallel",
                        n_zeros=2,
                        notes=f"平行对 ({lo}-{lo + 2})({lo + 1}-{lo + 3}) "
                              f"→ 双零点 Box")
                return TopoPattern(edges=norm, n2=n2, kind=CUSTOM,
                                   n_zeros=2,
                                   notes=f"4 连续节点但非平行对：{norm}")
            return TopoPattern(edges=norm, n2=n2, kind=PAIR, n_zeros=2,
                               notes=f"并列旁路（节点 {nodes} 不连续）→ 并列对")

    return TopoPattern(edges=norm, n2=n2, kind=CUSTOM, n_zeros=len(norm),
                       notes=f"{len(norm)} 条旁路（{norm}）→ 自定义耦合")


# ---------------------------------------------------------------------------
# Part III - Cameron's standard transforms (§8.3.1 / §8.4.2 / §10.3)
# ---------------------------------------------------------------------------
# Every transform is a sequence of similarity ("Givens") rotations
#     M <- R(pivot; theta) . M . R^T          (8.35)
# with R[i,i]=R[j,j]=cos(theta), R[j,i]=-R[i,j]=sin(theta) (Fig. 8.10,
# implemented by generalized._rot).  A step annihilates one element
# M[k,l] against an absorber M[m,n] in the same row/column:
#     theta = atan(c * M[k,l] / M[m,n])       (Table 8.6 header; (8.38))
# with c = -1 annihilating along a ROW sweep and c = +1 along a COLUMN
# sweep.  Only rows/columns i,j of the pivot change (property 1, §8.3.1),
# and two zeros facing each other across the pivot stay zero (property 2)
# - that is what makes the fixed sequences below non-regenerating.
# ---------------------------------------------------------------------------

def annihilation_angle(m, target, absorber, c=1.0):
    """theta of the §8.3.1 rotation that zeroes M[target] using M[absorber]
    in the same row or column (eq. (8.38a)-(8.38d)).  Complex-safe: an
    off-axis TZ pair yields complex angles ((10.20)-(10.21) in one step,
    since atan of a complex argument IS a+j*b)."""
    num = complex(m[target[0], target[1]])
    den = complex(m[absorber[0], absorber[1]])
    if abs(den) < 1e-300:
        if abs(num) < 1e-300:
            return 0j                       # nothing to do
        return c * np.pi / 2                # pure swap of the two entries
    return c * np.arctan(num / den)


def rot_annihilate(m, target, pivot, c=1.0):
    """One annihilation step: rotate in `pivot` so M[target] becomes zero.
    Returns (m_new, theta)."""
    th = annihilation_angle(m, target, _absorber_of(target, pivot, c), c)
    return _rot(m, pivot[0], pivot[1], th), th


def _absorber_of(target, pivot, c):
    """The absorber position paired with `target` across the pivot.

    Row sweeps (c=-1): target (r, j) lies in the pivot COLUMNS -> absorber
    (r, other column).  Column sweeps (c=+1): target (i, c) lies in the
    pivot ROWS -> absorber (other row, c).  The sign convention of
    Table 8.6/10.5 encodes which."""
    p, q = pivot
    if c < 0:
        r = target[0]
        other = q if target[1] == p else p
        return (r, other)
    col = target[1]
    other = q if target[0] == p else p
    return (other, col)


def fold_support(n2: int) -> set:
    """Positions allowed to stay nonzero in the N+2 folded canonical form
    (Fig. 8.19): mainline, diagonal, and the two fold anti-diagonals
    i+j in {N+1, N+2} (0-based, S=0, L=n2-1) - M[S,L] and M[1,L] included."""
    N = n2 - 2
    sup = {(k, k + 1) for k in range(n2 - 1)}          # mainline
    sup |= {(k, k) for k in range(n2)}                 # diagonal
    for i in range(n2):
        for j in range(i + 1, n2):
            if i + j in (N + 1, N + 2):
                sup.add((i, j))
    return sup


def fold_steps(n2: int) -> list:
    """The §8.4.2 reduction sequence (Table 8.6 generalized): annihilate
    entries right-to-left along rows and top-to-bottom down columns,
    starting from the outermost row/column and working inward.  Returns
    [(target, pivot, c), ...]; total = N(N-1)/2 steps."""
    L = n2 - 1
    sup = fold_support(n2)
    steps = []
    lo, hi = 0, L
    sweep_row = True
    while lo < hi:
        if sweep_row:
            r = lo
            for j in range(hi - 1, r + 1, -1):
                if (r, j) in sup:
                    continue
                steps.append(((r, j), (j - 1, j), -1.0))
            lo += 1
        else:
            c = hi
            for i in range(lo, c - 1):
                if (i, c) in sup:
                    continue
                steps.append(((i, c), (i, i + 1), +1.0))
            hi -= 1
        sweep_row = not sweep_row
    return steps


def to_folded(m_in: np.ndarray) -> np.ndarray:
    """§8.4.2 / Table 8.6: reduce the N+2 transversal (or any full) matrix
    to the folded canonical form.  Exactly response-preserving."""
    m = np.array(m_in, dtype=complex)
    for target, pivot, c in fold_steps(m.shape[0]):
        m, _th = rot_annihilate(m, target, pivot, c)
    return m


def arrow_steps(n2: int) -> list:
    """The §10.3.2.2 sequence (Table 10.5 generalized): reduce any canonical
    form to the downward-pointing arrow (all cross-couplings parked in the
    last row/column).  Row r keeps only its mainline entry - every
    M[r, j], j >= r+2 up to the last RESONATOR column is annihilated; the
    M[r, L] spokes survive.  Total = N(N-1)/2 steps."""
    L = n2 - 1
    N = n2 - 2                       # last resonator index
    steps = []
    for r in range(0, N - 1):
        for j in range(r + 2, N + 1):
            steps.append(((r, j), (r + 1, j), -1.0))
    return steps


def to_arrow(m_in: np.ndarray) -> np.ndarray:
    """§10.3.2.2: rotate any N+2 coupling matrix into the arrow (wheel)
    canonical form.  Exactly response-preserving."""
    m = np.array(m_in, dtype=complex)
    for target, pivot, c in arrow_steps(m.shape[0]):
        m, _th = rot_annihilate(m, target, pivot, c)
    return m


def create_trisection(m_in: np.ndarray, omega0: float) -> np.ndarray:
    """§10.3.2.3 eq. (10.17): embed a trisection realizing the TZ s0 = j*omega0
    at index position N-1 of the ARROW matrix (pivot [N-1, N]).

    omega0 is the omega-domain zero (real for an axis TZ; a complex value
    gives a complex rotation angle - eq. (10.20)/(10.21) in one step).
    The created bypass M[N-2, N] together with the mainline M[N-2, N-1],
    M[N-1, N] is the trisection.  Exactly response-preserving."""
    m = np.array(m_in, dtype=complex)
    n2 = m.shape[0]
    N = n2 - 2                       # last resonator (0-based)
    th = np.arctan(m[N - 1, N] / (omega0 + m[N, N]))
    return _rot(m, N - 1, N, th)


def pull_trisection(m_in: np.ndarray, ip_from: int, ip_to: int) -> np.ndarray:
    """§10.3.2.3 eqs. (10.18)/(10.19): pull a trisection up the diagonal.

    A trisection at index position k occupies nodes (k-1, k, k+1) with its
    bypass at M[k-1, k+1].  One pull-up rotates at pivot (k-1, k) to
    annihilate that bypass; the trisection re-embeds one position up
    (bypass M[k-2, k]) and its determinant stays zero automatically.
    ip_from > ip_to; IP 1 (bypass M[0, 2], the source CT of the user's
    convention) is reachable because its pivot (1, 2) is still an internal
    plane - only a hypothetical IP 0 would need the port plane itself."""
    m = np.array(m_in, dtype=complex)
    for k in range(ip_from, ip_to, -1):
        if k - 1 < 1:
            break                    # pivot would enter the port plane
        th = np.arctan(m[k - 1, k + 1] / m[k, k + 1])
        m = _rot(m, k - 1, k, th)
    return m


def merge_quartet(m_in: np.ndarray, ip: int, kill_outer: bool = True
                  ) -> np.ndarray:
    """§10.3.3.2/§10.3.3.3: merge the two conjoined trisections at index
    positions ip and ip+2 into a quartet occupying nodes (ip-1 .. ip+2).

    Stage 1 "gather in": rotate at pivot (ip+1, ip+2) annihilating the
    outer trisection bypass M[ip+1, ip+3] - this creates M[ip-1, ip+2] and
    M[ip, ip+3] inside the 4x4 submatrix, so the quartet then carries BOTH
    diagonal couplings (the 2-TZ folded quartet).
    Stage 2 (kill_outer=True, Table 10.7): rotate at pivot (ip, ip+1)
    annihilating M[ip-1, ip+2], leaving the single diagonal M[ip, ip+2]."""
    m = np.array(m_in, dtype=complex)
    k = ip
    m, _t1 = rot_annihilate(m, (k + 1, k + 3), (k + 1, k + 2), +1.0)
    if kill_outer:
        m, _t2 = rot_annihilate(m, (k - 1, k + 2), (k, k + 1), -1.0)
    return m


def quartet_shift(m_in: np.ndarray, ip: int, down: bool = True) -> np.ndarray:
    """§10.3.3.3: shift a quartet one index position along the diagonal.
    Down (away from S): pivot (ip, ip+2) annihilating M[ip-1, ip+2]
    (creates M[ip, ip+3]), then pivot (ip+1, ip+2) annihilating
    M[ip, ip+2] if required."""
    m = np.array(m_in, dtype=complex)
    if down:
        m, _ = rot_annihilate(m, (ip - 1, ip + 2), (ip, ip + 2), +1.0)
        m, _ = rot_annihilate(m, (ip, ip + 2), (ip + 1, ip + 2), -1.0)
    else:
        m, _ = rot_annihilate(m, (ip, ip + 2), (ip - 1, ip + 1), -1.0)
        m, _ = rot_annihilate(m, (ip - 1, ip + 1), (ip - 2, ip - 1), +1.0)
    return m


# ---------------------------------------------------------------------------
# similarity-rotation realization / alignment (moved from topology.py)
# ---------------------------------------------------------------------------
def align(m_init, edges, iters=200, ftol=1e-14, tol=1e-9, time_budget=None):
    """Align a folded canonical coupling matrix to a bypass pattern by
    similarity (Givens) rotations - Cameron §11.5.

    Two-stage strategy (both EXACTLY response-preserving, since every
    rotation acts in an internal (i, j) plane and therefore leaves
    G = diag(g_S, 0..., g_L) and C = diag(c_S, 1..., c_L) invariant):

    * stage A - one rotation plane per user edge (tap edges mapped to the
      port-safe inner planes (1, k) / (k, n2-2)).  Minimal parametrization;
      exact for CQ folded variants and other "aligned" patterns.
    * stage B - the FULL inner rotation group (every internal plane),
      LM with zero init plus random restarts.  Rotations among internal
      resonators keep the matrix symmetric and leave G/C invariant, so a
      converged stage-B matrix is a valid reciprocal coupling matrix.
      Patterns the rotation orbit cannot reach (e.g. (2,5)+(2,4)) stall
      here honestly and fall to the entry-level LM in synthesize_custom,
      which may also vary mainline/diagonal entries (still symmetric).

    Port-touching extras get NO rotation plane (rotating there would break
    the response decomposition) but DO count in the residual, so
    ``rmse ~ 0`` genuinely means the full user topology was realized.

    Returns (m_out, thetas, rmse, n_resid) - thetas refer to the plane list
    of whichever stage produced the best matrix.
    """
    n2 = m_init.shape[0]
    SRC, LOAD = 0, n2 - 1
    user_edges = normalize_edges(edges, n2)
    user_set = set(user_edges)

    extra_pos_all = [(i, j) for i in range(n2) for j in range(i + 2, n2)
                     if (i, j) not in user_set]
    n_resid = len(extra_pos_all)
    if n_resid == 0:
        return (np.array(m_init, dtype=complex), [], 0.0, 0)

    def _clean(m):
        # Zero NUMERICAL DUST ONLY (1e-12).  NOT the stray entries below
        # 5*tol: zeroing an entry of magnitude eps shifts the response by
        # ~5*eps (measured), so cleaning at the LM's own residual level
        # (strays of 1e-8..1e-7 when the fit stalls just above tol) broke
        # the response-equivalence guarantee by up to 1e-6 - the closed
        # loop and the extraction alignment both read this matrix.  An
        # imperfectly-converged fit now honestly shows its stray couplings;
        # rmse reports how large they are.
        m[np.abs(m) < 1e-12] = 0.0
        return m

    def _user_planes():
        planes = []
        for (i, j) in user_edges:
            if i == SRC and j != LOAD:
                planes.append((1, j))          # S-k tap -> rotate (1, k)
            elif j == LOAD and i != SRC:
                planes.append((i, n2 - 2))     # k-L tap -> rotate (k, n2-2)
            elif i == SRC and j == LOAD:
                continue                       # direct S-L: cannot rotate
            else:
                planes.append((i, j))          # internal edge
        return planes

    def _solve(planes, thetas0, iters_each):
        def build(th):
            m = np.array(m_init, dtype=complex)
            for (p, q), t in zip(planes, th):
                m = _rot(m, p, q, t)
            return m

        def resid(th):
            m = build(th)
            out = np.empty(2 * n_resid)
            for k, (p, q) in enumerate(extra_pos_all):
                v = m[p, q]
                out[2 * k] = v.real
                out[2 * k + 1] = v.imag
            return out

        th, cost, _used = _lm(resid, thetas0, iters=iters_each, ftol=ftol)
        rmse = float(np.sqrt(max(cost, 0.0) / n_resid))
        return th, build(th), rmse

    # ---- stage A: minimal planes ----------------------------------------
    planes_a = _user_planes()
    th_a, m_a, rmse_a = _solve(planes_a, np.zeros(len(planes_a)), iters)
    if rmse_a <= tol or not planes_a:
        return _clean(m_a), list(th_a), rmse_a, n_resid

    # ---- stage B: full inner rotation group + restarts -------------------
    # The per-edge planes of stage A have too few degrees of freedom; stage
    # B rotates in EVERY internal plane (1..n2-2).  Pure internal rotations
    # keep the matrix SYMMETRIC and preserve G/C exactly, so anything this
    # stage converges on is a valid reciprocal coupling matrix.
    #
    # NOTE: an earlier revision also conjugated by a port scale
    # D(s) = diag(s, 1..., 1, s).  That IS an exact response symmetry of
    # the state-space formula (R = diag(r_S,0..,r_L) is invariant under
    # this particular D), but it does NOT preserve matrix symmetry -
    # D M D^-1 of a symmetric M is asymmetric, and the residual (measured
    # on the upper triangle only) then reported fake 1e-9 convergence on
    # matrices whose lower triangle carried D-scaled garbage (measured:
    # M[1,0] = -3396 vs M[0,1] = -4e-4).  Port-touching freedom is the
    # entry-level LM's job (it varies mainline/diagonal entries and stays
    # symmetric by construction); see synthesize_custom.
    planes_b = [(i, j) for i in range(1, n2 - 1)
                for j in range(i + 1, n2 - 1)]

    def _build_b(p):
        m = np.array(m_init, dtype=complex)
        for (pp, qq), t in zip(planes_b, p[:len(planes_b)]):
            m = _rot(m, pp, qq, t)
        return m

    def _solve_b(p0, iters_each):
        def resid(p):
            m = _build_b(p)
            out = np.empty(2 * n_resid)
            for k, (pp, qq) in enumerate(extra_pos_all):
                v = m[pp, qq]
                out[2 * k] = v.real
                out[2 * k + 1] = v.imag
            return out

        p, cost, _used = _lm(resid, p0, iters=iters_each, ftol=ftol)
        rmse = float(np.sqrt(max(cost, 0.0) / n_resid))
        return p, _build_b(p), rmse

    rng = np.random.default_rng(2026)
    best = (th_a, m_a, rmse_a)
    inits = [np.zeros(len(planes_b))]
    inits += [rng.uniform(-1.2, 1.2, len(planes_b)) for _ in range(3)]
    # Optional wall-clock budget (interactive callers): each single LM run
    # keeps a bounded iteration count and the restart loop stops once the
    # budget is spent.  Unbounded (None) keeps the offline-convergence
    # behaviour the regression tests rely on.
    t_start = time.perf_counter()
    iters_cap = 600 if time_budget is not None else None
    for i0, p0 in enumerate(inits):
        if (time_budget is not None and i0 > 0
                and time.perf_counter() - t_start > time_budget):
            break
        iters_each = (max(4 * iters, 2400) if i0 == 0
                      else max(2 * iters, 1500))
        if iters_cap is not None:
            iters_each = min(iters_each, iters_cap)
        p_b, m_b, rmse_b = _solve_b(p0, iters_each)
        if rmse_b < best[2]:
            best = (p_b, m_b, rmse_b)
        if rmse_b <= tol:
            break
    p_best, m_best, rmse_best = best
    m_best = _clean(m_best)
    return m_best, list(p_best[:len(planes_a)]), rmse_best, n_resid


def canonicalize_signs(m_in: np.ndarray) -> np.ndarray:
    """Gauge-fix resonator signs so EVERY mainline coupling is positive.

    Flipping the sign of resonator k (x_k -> -x_k) flips every coupling
    touching k, leaves the diagonal unchanged and the response unchanged
    (diagonal ±1 similarity; the load port sign s_L may flip the global
    S21 phase by 180 deg - physically void).  The mainline chain is a
    tree, so the sign sequence is always solvable by propagation:
    s_0 = +1,  s_{k+1} = s_k * sign(M[k, k+1]).  Bypass / port-bypass
    signs inherit whatever the loop sign-parity invariants demand - a
    negative bypass after this fix is PHYSICAL (trisection/CQ loop
    parity), never removable by gauge.

    Returns a real copy; zero mainline entries (split filter) keep sign +.
    """
    m = np.array(np.real(m_in), dtype=float)
    n2 = m.shape[0]
    s = np.ones(n2)
    for k in range(n2 - 1):
        # s_{k+1} = s_k * sign(M[k, k+1])  ->  M'[k,k+1] = s_k s_{k+1} M >= 0
        s[k + 1] = -s[k] if m[k, k + 1] < 0.0 else s[k]
    return s[:, None] * m * s[None, :]


def push_trisection(m_in: np.ndarray, ip_from: int, ip_to: int) -> np.ndarray:
    """Move a trisection DOWN the diagonal (inverse sense of (10.18)).

    Bypass (k-1, k+1) at IP k -> (k, k+2) at IP k+1, by a rotation at
    pivot (k, k+1) with theta = atan(M[k-1, k+1] / M[k-1, k]): the column
    mix annihilates the current bypass through the mainline M[k-1, k]
    ABOVE it, and the row mix creates the new bypass from the mainline
    M[k+1, k+2] below.  Exactly response-preserving.  Needed for load-side
    taps (i, L): the create step lands at IP N-1 and the (n2-3, L) tap is
    IP N - one push below the creation point.
    """
    m = np.array(m_in, dtype=complex)
    for k in range(ip_from, ip_to):
        # column mixing gives M'[k-1,k+1] = s*M[k-1,k] + c*M[k-1,k+1]
        # (opposite sign to the pull's row mixing) -> theta = -atan(num/den)
        den, num = m[k - 1, k], m[k - 1, k + 1]
        if abs(den) > 1e-300:
            th = -np.arctan(num / den)
        elif num.real > 0:
            th = -np.pi / 2
        elif num.real < 0:
            th = np.pi / 2
        else:
            th = 0.0
        m = _rot(m, k, k + 1, th)
    return m


def ct_chain_from_arrow(m_arrow: np.ndarray, zeros, edges) -> np.ndarray:
    """§10.3.2.3 + Table 10.6: realize a CHAIN of span-2 bypasses
    (trisections) from the arrow matrix, classically.

    edges: normalized span-2 bypasses (i, i+2); bypass (i, i+2) is the
    trisection at IP i+1.  zeros: exactly one TZ per edge (the response
    only sees the SET of TZs; following the book, the first zero is
    paired with the deepest target).

    Each cycle: create_trisection embeds a trisection at IP N-1
    (bypass (N-2, N)); pull_trisection / push_trisection then walks it to
    the target IP.  Every rotation is an exact response symmetry, and
    pulling through the arrowhead annihilates the spokes automatically
    ("the wheel loses a spoke") - no separate arrow cleanup is needed.
    Deepest targets are placed first so later pulls never cross an
    already-placed trisection (Table 10.6 order).
    """
    m = np.array(m_arrow, dtype=complex)
    N = m.shape[0] - 2
    if len(zeros) != len(edges):
        raise ValueError("ct_chain needs exactly one TZ per bypass edge")
    for idx in np.argsort([i + 1 for (i, _j) in edges]):
        i, _j = edges[idx]
        ip = i + 1
        if not 1 <= ip <= N:
            raise ValueError(f"trisection IP {ip} out of range 1..{N}")
        m = create_trisection(m, zeros[idx])      # lands at IP N-1
        if ip < N - 1:
            m = pull_trisection(m, N - 1, ip)
        elif ip == N:                              # load tap (n2-3, L)
            m = push_trisection(m, N - 1, N)
        # ip == N - 1: the create position IS the target
    return m


def realize(m_ref, edges, pattern: Optional[TopoPattern] = None,
            iters=400, ftol=1e-14):
    """Realize a bypass pattern starting from the folded canonical matrix.

    The realization path for ALL classified kinds is the same similarity
    rotation ``align`` - the classification decides the *label* and the
    closed-loop handling, not (yet) a per-section closed-form rotation
    sequence.  Returns (m_out, rmse) with m_out real.
    """
    if pattern is None:
        pattern = classify_pattern(edges, m_ref.shape[0])
    m_out, _thetas, rmse, _n = align(m_ref, pattern.edges,
                                     iters=iters, ftol=ftol)
    return np.real(m_out), rmse
