"""Environment guards: fail loudly on the setups that break this project.

These are not preferences - each one here has produced a run that looked
healthy and was not.  The numpy one is the worst of them: 2.5.x does not
raise, it segfaults (exit 139) or silently corrupts memory, so without this
test a routine `pip install -U` would quietly poison every numerical result.
"""
import os

import numpy as np
import pytest

# numpy 2.5.3: thousands of small np.linalg.inv calls (LM Jacobians, diplexer
# S-parameter sweeps) segfault or return corrupted values - an `enumerate`
# object once turned up where an int index belongs, with no error at all.
# 2.2.6 is the version this project is validated against.
NUMPY_MAX = (2, 3)

BLAS_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def test_numpy_is_a_version_that_does_not_corrupt_results():
    parts = tuple(int(p) for p in np.__version__.split(".")[:2])
    assert parts < NUMPY_MAX, (
        f"numpy {np.__version__} is known to segfault / silently corrupt "
        f"memory on this project's workload (many small np.linalg.inv). "
        f"Use < {NUMPY_MAX[0]}.{NUMPY_MAX[1]} - e.g. "
        f"`python -m pip install --no-deps numpy==2.2.6`. "
        f"See tests/stress_diplexer.py for the reproducer.")


def test_blas_is_pinned_to_one_thread():
    """Multi-threaded BLAS is slower here and has been seen to crash mid-run.

    Pinned in conftest.py before numpy is imported; this only catches the case
    where a test module somehow re-imports numpy with the pins already gone.
    """
    bad = {v: os.environ.get(v) for v in BLAS_VARS
           if os.environ.get(v, "1") != "1"}
    if bad:
        pytest.fail(f"BLAS thread env vars not pinned to 1: {bad}")
