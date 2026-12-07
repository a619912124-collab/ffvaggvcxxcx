"""Cavity bandpass filter physical mapping (Phase 2 - stub).

Maps synthesis output to cavity dimensions:
- Qe1/Qe2  -> input/output coupling iris or loop/probe geometry
- kappa_ij -> coupling window width between adjacent cavities
- resonator size from f0 (TE011 cylindrical or combline)

Reference: Hong & Lancaster, "Microstrip Filters for RF/Microwave
Applications"; Matthaei/Young/Jones for iris empirical curves.
"""
from __future__ import annotations


def cavity_dimensions(synthesis):
    """Return initial cavity dimensions (TODO Phase 2)."""
    raise NotImplementedError("Phase 2: cavity physical mapping")
