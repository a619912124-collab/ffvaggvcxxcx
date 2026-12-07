"""Pytest bootstrap - MUST run before numpy is imported.

This project's heavy paths (LM Jacobians, diplexer S-parameter sweeps) are
thousands of *small* np.linalg.inv calls.  On this machine multi-threaded
BLAS is both slower for them and has been observed to segfault / corrupt
memory mid-run (exit 139, or an ``enumerate`` object appearing where an int
index belongs).  Pin the BLAS/OpenMP thread pools to 1 here, before pytest
imports numpy, so every test run is reproducible.  The server process gets
the same guard in filtersyn/gui_server.py.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

# Keep pytest's temporary directories inside the project.
#
# By default they go to %TEMP%\pytest-of-<user>, where an interrupted run
# leaves a `garbage-*` tree behind.  Those accumulate: this machine once had
# 33 stale trees totalling ~1000 entries, and pytest's end-of-session cleanup
# of them tripped the bulk-delete confirmation (50 entries).  That swallowed
# the summary line and made the suite exit 1 with zero failures - a failure
# mode that looks exactly like broken tests.
#
# Per-process, not merely per-project.  Two sessions sharing one root collide
# on `pytest-N/.lock` and each one garbage-collects the other's directories
# mid-run - which surfaced as a run with zero failures but seven ERRORs.  A
# tree of its own also keeps each session's end-of-session cleanup below the
# bulk-delete threshold, so the summary line survives.
#
# PYTEST_DEBUG_TEMPROOT is pytest's own switch for the location
# (_pytest/tmpdir.py reads it lazily), and setting it here covers every way
# pytest can be started, including a bare `pytest` with no environment and no
# arguments.
_ROOT = os.path.dirname(os.path.abspath(__file__))
_TMPROOT = os.path.join(_ROOT, ".pytest_tmp", "pid-%d" % os.getpid())
# pytest does `rootdir.mkdir(exist_ok=True)` - no parents - so anything we
# insert below the configured root has to exist already.
os.makedirs(_TMPROOT, exist_ok=True)
os.environ.setdefault("PYTEST_DEBUG_TEMPROOT", _TMPROOT)
