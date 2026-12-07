"""Waveguide filter physical mapping (Phase 2 - stub).

Maps synthesis output to waveguide iris filter dimensions:
- lowpass prototype inverters -> inductive iris K-values
- K-values -> iris aperture via Cohn's design curves / Marcuvitz
  equivalent reactance of an inductive window
- cavity lengths from resonance condition beta*l + arg(...) = n*pi

Reference: Matthaei/Young/Jones Ch. on waveguide filters.
"""
from __future__ import annotations


def iris_dimensions(synthesis, waveguide="WR-90"):
    """Return initial iris filter dimensions (TODO Phase 2)."""
    raise NotImplementedError("Phase 2: waveguide physical mapping")
