"""Physical implementation mapping (Phase 3).

Selected technologies: CWG ceramic block (primary), cavity bandpass, waveguide.

The CWG mapper is the one the Filter Studio GUI drives: a high-eps ceramic
block with half-wave blind holes, mapped straight from the coupling matrix
(order + loaded Q + coupling ratios), so the user never types dimensions.
"""
from .cwg import (CWGGeometry, cwg_geometry, resonator_depth, hole_diameter,
                  q_from_diameter, cwg_footprint_q, bind_to_measurement,
                  CWG_ER, CWG_HEIGHT_MM, CWG_MIN_GAP_MM, CWG_LOSS_TAN)
from .cavity import cavity_dimensions
from .waveguide import iris_dimensions

__all__ = [
    "CWGGeometry", "cwg_geometry", "resonator_depth", "hole_diameter",
    "q_from_diameter", "cwg_footprint_q", "bind_to_measurement",
    "CWG_ER", "CWG_HEIGHT_MM", "CWG_MIN_GAP_MM", "CWG_LOSS_TAN",
    "cavity_dimensions", "iris_dimensions",
]
