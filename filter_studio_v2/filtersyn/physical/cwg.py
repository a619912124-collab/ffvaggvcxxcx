"""CWG (Ceramic WaveGuide) physical mapping for the coupling-matrix synthesis.

The CWG realisation is a high-permittivity ceramic block with a row of blind
holes drilled into it; each hole is a half-wave dielectric resonator and adjacent
holes are coupled through the ceramic septum between them.  The whole filter is
therefore ONE piece of machined (or 3D-printed) ceramic - no separate resonators.

Model (all SI internally, mm in/out as named):

* Resonator depth.  A blind hole resonates at the half-wave condition

      f0 = c / (2 * d * sqrt(er))   =>   d = c / (2 * f0 * sqrt(er))

  With er ~ 200 (modified BaTiO3-class microwave ceramic) a 4 mm hole resonates
  at ~2.4 GHz - the classic CWG dimension.  The synthesis frequency therefore
  *fixes* the hole depth; it is not a free dimension.

* Hole diameter.  For a high-eps resonator the loss is dominated by the bulk
  dielectric, so Q scales with the resonant VOLUME:

      Q ~ V = pi/4 * w^2 * d   =>   w = sqrt(4*Q/(pi*Q0*d))

  where Q0 is the loss figure (Q per unit volume).  Because the block footprint
  is fixed, more resonators => smaller holes (w ~ 1/sqrt(N)) and hence
  Q(N) = Q_ref * (N_ref / N) - the Q roll-up the tool reports.

* Coupling -> gap.  Edge coupling between neighbouring dielectric resonators
  falls off with the septum thickness g; a standard fringing estimate gives an
  inverse-ish law which we invert per gap.  We use a monotone calibrated form

      g = g_min * (m_max / m) ** GAP_EXPONENT

  preserving the *ratios* of the synthesis couplings, with the strongest
  coupling set to the minimum manufacturable gap.  This is a first-order
  starting point whose absolute scale HFSS refines; the coupling RATIOS (which
  set the response shape) are what the synthesis actually determines.

* Layout.  Resonators are laid out in two staggered rows (a serpentine chain),
  matching the fixed-footprint CWG format.  Consecutive resonators along the
  chain are physically adjacent, so their gap comes from their coupling.

Everything the user types (order, loaded Q) is honoured; the dimensions are
derived.  There is deliberately no dimension input box.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict

# --- CWG material / process defaults ---------------------------------------
CWG_ER = 200.0          # ceramic relative permittivity (modified BaTiO3 class)
CWG_LOSS_TAN = 2e-4     # dielectric loss tangent (sets the volume-Q figure)
CWG_HEIGHT_MM = 6.0     # block thickness (through-hole depth sits inside it)
CWG_MIN_GAP_MM = 0.30   # minimum ceramic septum (manufacturing limit)
CWG_EDGE_MARGIN_MM = 1.0  # ceramic margin around the outer holes
CWG_ROW_GAP_MM = 1.2    # septum between the two staggered rows
GAP_EXPONENT = 0.7      # coupling -> gap calibration exponent
GAP_CAL = 1.6           # global gap scale (refined by HFSS)
C = 299792458.0

# Q per unit resonant volume at er=200, loss tangent 2e-4.  Chosen so a
# ~4 mm deep, ~1.5 mm dia hole lands near Q ~ 1000 (a typical CWG cavity Q).
_Q0_VOLUME = 1.0e3 / (math.pi / 4 * 1.5e-3 ** 2 * 4.0e-3)


@dataclass
class CWGGeometry:
    """Full physical description of a CWG diplexer/filter (mm, GHz)."""
    f0_ghz: float
    order: int
    er: float
    hole_dia_mm: float
    hole_depth_mm: float
    block_w_mm: float
    block_d_mm: float
    block_h_mm: float
    # per-resonator centre coordinates (mm) and the gap to its chain neighbour
    centres: list = field(default_factory=list)   # [(x, y), ...] length order
    gaps_mm: list = field(default_factory=list)   # gap after each resonator
    q_geom: float = 0.0        # geometry-predicted single-cavity Q
    q_loaded: float = 0.0      # loaded Q from the synthesis
    feed_gap_mm: float = 0.0   # feed aperture (external coupling)
    notes: list = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------------------
def resonator_depth(f0_hz: float, er: float = CWG_ER) -> float:
    """Blind-hole depth (m) for a half-wave resonance at f0."""
    return C / (2.0 * f0_hz * math.sqrt(er))


def hole_diameter(q_loaded: float, depth_m: float, er: float = CWG_ER) -> float:
    """Hole diameter (m) giving the requested loaded Q from the volume law."""
    q0 = _Q0_VOLUME * (200.0 / er) ** 0.5      # higher eps -> lower Q/vol
    return math.sqrt(4.0 * max(q_loaded, 1.0) / (math.pi * q0 * depth_m))


def q_from_diameter(w_m: float, depth_m: float, er: float = CWG_ER) -> float:
    """Inverse of hole_diameter - the geometry Q of one hole."""
    q0 = _Q0_VOLUME * (200.0 / er) ** 0.5
    return math.pi * q0 * w_m * w_m * depth_m / 4.0


def _chain_couplings(couplings, order: int) -> list:
    """Pull the N-1 main-line couplings out of a coupling-matrix payload.

    Accepts a list of (i, j, m) triples or a dense (N+2)x(N+2) matrix.  Falls
    back to consecutive pairs (1-2, 2-3, ...) if the payload is unusable.
    """
    if couplings is None:
        return [1.0] * (order - 1)
    if hasattr(couplings, "shape") and couplings.ndim == 2:
        n = couplings.shape[0]
        chain = []
        for k in range(order - 1):
            # resonators sit at nodes 1..order in an (order+2) matrix
            i, j = 1 + k, 2 + k
            chain.append(float(abs(couplings[i, j])) if i < n and j < n else 0.0)
        return chain
    if isinstance(couplings, (list, tuple)) and couplings and \
            isinstance(couplings[0], (list, tuple)) and len(couplings[0]) >= 3:
        out = []
        for (i, j, m) in couplings:
            out.append((int(i), int(j), float(m)))
        out.sort(key=lambda t: t[0])
        return [m for (_, _, m) in out]
    return [float(couplings[k]) for k in range(order - 1)]


def _coupling_gap(m: float, m_max: float) -> float:
    """Monotone coupling -> septum gap (mm); strongest coupling -> min gap."""
    if m_max <= 0:
        m_max = 1.0
    ratio = max(m, 1e-6) / m_max
    return GAP_CAL * CWG_MIN_GAP_MM / (ratio ** GAP_EXPONENT)


def _layout_two_rows(order: int, w_mm: float, gaps: list) -> tuple:
    """Serpentine layout in two staggered rows, per-gap spacing.

    The chain runs left->right along the top row, turns down at the right end,
    then right->left along the bottom row.  The horizontal pitch between
    in-row neighbours uses THAT pair's own gap (from its coupling), so the
    footprint reflects the real coupling distribution.  Returns
    (centres, block_w_mm, block_d_mm).
    """
    n_top = (order + 1) // 2
    n_bot = order - n_top
    centres = []
    # horizontal pitch for top-row pair k (gap between chain k and k+1)
    def pitch_for(k):
        g = gaps[k] if k < len(gaps) else (gaps[-1] if gaps else CWG_MIN_GAP_MM)
        return w_mm + g

    # top row, left -> right (chain 0 .. n_top-1)
    x = CWG_EDGE_MARGIN_MM + w_mm / 2
    for k in range(n_top):
        centres.append((x, w_mm / 2))
        if k < n_top - 1:
            x += pitch_for(k)
    # bottom row, right -> left (continues the serpentine)
    x = CWG_EDGE_MARGIN_MM + w_mm / 2 + (n_bot - 1) * (
        pitch_for(n_top - 1) if n_top - 1 < len(gaps) else w_mm + CWG_MIN_GAP_MM)
    y = w_mm + CWG_ROW_GAP_MM + w_mm / 2
    for k in range(n_bot):
        centres.append((x, y))
        idx = n_top + k                       # chain index of this resonator
        if k < n_bot - 1:
            x -= pitch_for(idx)
    block_w = 2 * CWG_EDGE_MARGIN_MM + w_mm + \
        (max(n_top, n_bot) - 1) * (w_mm + (sum(gaps) / len(gaps) if gaps else CWG_MIN_GAP_MM))
    block_d = 2 * w_mm + CWG_ROW_GAP_MM
    return centres, block_w, block_d


def bind_to_measurement(geom, measured, targets, freq_dim="depth",
                        radius_freq_sensitivity=1.0):
    """Re-solve the CWG dimensions from an HFSS .s2p so they hit the targets.

    This is the second half of the user's loop: HFSS models the part, exports an
    s2p, `extract_resonances` pulls each resonator's (f0, Q) out of it, and this
    function inverts those back into the dimensions to change in HFSS.

    Frequency and Q are bound to DIFFERENT dimensions (separable in a CWG):

    * frequency  -> the along-field length.  For a blind half-wave hole that is
      the DEPTH: f = c/(2 d sqrt(er)), so
          d_new = d_old * (f_meas / f_target)
      (if the hole is too short HFSS reads high, and lengthening it brings the
      resonance back down).  If the user instead tunes frequency with the hole
      RADIUS (`freq_dim="radius"`), a lumped sensitivity is used instead:
          r_new = r_old * (f_meas / f_target) ** radius_freq_sensitivity.

    * loaded Q  -> the transverse size, via the volume law Q ~ r^2 d:
          r_new = r_old * sqrt( (Q_target/Q_meas) * (d_old/d_new) )

    `measured` and `targets` are lists of {"f0": Hz, "Q": ...}, one per
    resonator (resonator k is the k-th pair).  Returns a list of per-resonator
    correction dicts ready to print / export.
    """
    depth_mm = geom.hole_depth_mm
    dia_mm = geom.hole_dia_mm
    out = []
    n = min(len(measured), len(targets), len(geom.centres))
    for k in range(n):
        fm = float(measured[k]["f0"])
        ft = float(targets[k]["f0"])
        qm = float(measured[k].get("Q", 0.0) or 0.0)
        qt = float(targets[k].get("Q", 0.0) or 0.0)
        if freq_dim == "radius":
            r_new = dia_mm * (fm / ft) ** radius_freq_sensitivity
            d_new = depth_mm
        else:
            d_new = depth_mm * (fm / ft)          # half-wave: f ~ 1/d
            r_new = dia_mm
        if qm > 0 and qt > 0:
            # Q ~ r^2 d  ->  correct radius for Q (accounting for new depth)
            r_new = r_new * math.sqrt((qt / qm) * (depth_mm / d_new))
        out.append({
            "resonator": k + 1,
            "f_meas_ghz": fm / 1e9, "f_target_ghz": ft / 1e9,
            "df_ghz": (ft - fm) / 1e9,
            "Q_meas": qm, "Q_target": qt,
            "depth_mm": d_new, "hole_dia_mm": r_new,
        })
    return out

def cwg_footprint_q(order: int, f0_hz: float, block_w_mm: float,
                    block_d_mm: float, er: float = CWG_ER) -> dict:
    """Fixed-footprint Q roll-up: how much Q a given block yields at N cavities.

    With the block held constant, N cavities split the area -> hole diameter
    ~ 1/sqrt(N) -> single-cavity volume ~ 1/N -> Q ~ 1/N (bulk dielectric
    loss).  This is the Q(N) = Q_ref*(N_ref/N) guidance the design-space
    explorer quotes, expressed directly in geometry.
    """
    depth_m = resonator_depth(f0_hz, er)
    # usable area per cavity after margins and the inter-row septum
    n_rows = 2 if order > 1 else 1
    area = (block_w_mm - 2 * CWG_EDGE_MARGIN_MM) * \
           (block_d_mm - 2 * CWG_EDGE_MARGIN_MM if n_rows == 1
            else block_d_mm - CWG_ROW_GAP_MM)
    a_per = max(area / order, 1e-6)              # mm^2 per cavity
    w_mm = math.sqrt(4.0 * a_per / math.pi)      # disc footprint
    q = q_from_diameter(w_mm * 1e-3, depth_m, er)
    return {"order": order, "hole_dia_mm": w_mm,
            "q_geom": q, "block_w_mm": block_w_mm, "block_d_mm": block_d_mm}



def cwg_geometry(order: int, f0_hz: float, q_loaded: float, couplings=None,
                 qe: float | None = None, er: float = CWG_ER) -> CWGGeometry:
    """Map a coupling-matrix synthesis to CWG ceramic dimensions.

    order      : number of resonators
    f0_hz      : centre frequency
    q_loaded   : loaded Q per cavity (drives the hole diameter)
    couplings  : main-line couplings (matrix, list of (i,j,m), or list of m)
    qe         : external Q (sets the feed aperture); None -> use 1/sqrt rule
    er         : ceramic relative permittivity
    """
    if order < 1:
        raise ValueError("order must be >= 1")
    depth_m = resonator_depth(f0_hz, er)
    w_m = hole_diameter(q_loaded, depth_m, er)
    q_geom = q_from_diameter(w_m, depth_m, er)

    chain = _chain_couplings(couplings, order)
    chain = [abs(c) for c in chain]
    while len(chain) < order - 1:
        chain.append(chain[-1] if chain else 1.0)
    m_max = max(chain) if chain else 1.0
    gaps_mm = [_coupling_gap(m, m_max) for m in chain[:order - 1]]

    w_mm = w_m * 1e3
    # per-gap serpentine layout (uses each pair's own coupling gap)
    centres, block_w, block_d = _layout_two_rows(order, w_mm, gaps_mm)

    # feed aperture from external Q: weaker coupling (higher Qe) -> smaller gap
    if qe and qe > 0:
        feed_gap = CWG_MIN_GAP_MM * math.sqrt(30.0 / qe)
    else:
        feed_gap = CWG_MIN_GAP_MM

    notes = [
        f"half-wave depth from f0 & er: d = c/(2 f0 sqrt(er))",
        f"Q from volume law Q ~ V = pi/4 w^2 d (bulk dielectric loss)",
        "gaps from coupling ratios (first-order; HFSS refines absolute scale)",
    ]
    return CWGGeometry(
        f0_ghz=f0_hz / 1e9, order=order, er=er,
        hole_dia_mm=w_mm, hole_depth_mm=depth_m * 1e3,
        block_w_mm=block_w, block_d_mm=block_d, block_h_mm=CWG_HEIGHT_MM,
        centres=centres, gaps_mm=gaps_mm,
        q_geom=q_geom, q_loaded=float(q_loaded), feed_gap_mm=feed_gap,
        notes=notes,
    )
