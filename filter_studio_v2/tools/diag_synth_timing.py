"""Profile the synthesis paths behind the GUI to locate the lag."""
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from filtersyn.generalized import synthesize_general, generalized_polynomials  # noqa: E402
from filtersyn.topology import synthesize_custom  # noqa: E402


def t(fn, *a, **kw):
    t0 = time.perf_counter()
    r = fn(*a, **kw)
    return time.perf_counter() - t0, r


# 1. polynomial only (the drag fast path's core cost)
dt, _ = t(generalized_polynomials, 8, 22.0, [1.6, 2.2])
print(f"polys only (drag fast path core): {dt*1e3:8.1f} ms")

# 2. plain folded synthesis (release, no pairs)
dt, syn = t(synthesize_general, 8, 22.0, [1.6, 2.2], topology="folded")
print(f"synthesize_general folded N=8:   {dt*1e3:8.1f} ms  warn={syn.warnings}")

# 3. custom topology WITH pairs (release with i/j edges)
for edges in ([(1, 3)], [(1, 3), (2, 4)], [(1, 3), (1, 4)]):
    dt, s = t(synthesize_custom, 8, 22.0, [1.6, 2.2], list(edges))
    w0 = s.warnings[0][:46] if s.warnings else ""
    print(f"synthesize_custom {str(edges):22s}: {dt*1e3:8.1f} ms  "
          f"rmse={s.rmse:.1e} iters={s.iterations} restarts={s.restarts}  {w0}")

# 4. N=6 variations (typical drag session)
dt, syn = t(synthesize_general, 6, 22.0, [1.6, 2.2], topology="folded")
print(f"synthesize_general folded N=6:   {dt*1e3:8.1f} ms")
dt, s = t(synthesize_custom, 6, 22.0, [1.6, 2.2], [(1, 3), (1, 4)])
print(f"synthesize_custom N=6 CQ:        {dt*1e3:8.1f} ms  "
      f"rmse={s.rmse:.1e} iters={s.iterations} restarts={s.restarts}")
