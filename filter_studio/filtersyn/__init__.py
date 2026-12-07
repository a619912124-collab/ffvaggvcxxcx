"""filtersyn - microwave filter synthesis kernel (Phase 1).

Chebyshev prototype -> coupling matrix -> ideal S-parameters.
"""

__version__ = "0.1.0"

from .prototype import Prototype, chebyshev_prototype, ripple_to_epsilon
from .coupling import FilterSpec, Synthesis, synthesize
from .response import ideal_s_parameters

__all__ = [
    "Prototype",
    "chebyshev_prototype",
    "ripple_to_epsilon",
    "FilterSpec",
    "Synthesis",
    "synthesize",
    "ideal_s_parameters",
]
