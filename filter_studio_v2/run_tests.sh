#!/bin/sh
# Run the test suite.
#
# Uses the CLEAN venv (numpy 2.2.6), NOT the old `envs/default` (numpy 2.5.3).
# The old environment intermittently segfaulted (exit 139) or silently corrupted
# memory (an `enumerate` object appearing where an int index belongs) during the
# many-small-np.linalg.inv workload (LM Jacobians, diplexer S-sweeps).  The clean
# venv runs the full suite and the diplexer stress reproducer deterministically.
# See memory/2026-10-03.md.
#
# BLAS is pinned to one thread: for this workload (thousands of tiny inversions)
# threading gives no speed-up anyway.
#
# pytest's temporary directories are kept INSIDE this project.  They used to go
# to %TEMP%\pytest-of-<user>, where an interrupted run leaves a `garbage-*`
# tree behind; those accumulate (33 stale trees / ~1000 entries were found
# here once) and pytest's end-of-session cleanup of them trips this machine's
# bulk-delete confirmation at 50 entries.  That swallowed the summary line and
# made the whole suite exit 1 with zero failures - every time.
# PYTEST_DEBUG_TEMPROOT is pytest's own switch for this location
# (see _pytest/tmpdir.py).  Note it must be an absolute path.
#
# It MUST be per-process (`pid-$$`), not merely per-project.  Exporting the
# shared `<repo>/.pytest_tmp` here overrides the pid-isolated default that
# conftest.py installs (env vars win over `setdefault`), and two sessions then
# fight over `pytest-N/.lock` while each garbage-collects the other's
# directories mid-run.  The symptom is unmistakable once you know it: a run
# with zero failures but a dozen `E`s, and pytest's end-of-session cleanup
# tripping the bulk-delete gate so the summary line never prints.  Keep this
# value identical in shape to conftest.py's.
#
# Usage:  sh run_tests.sh [pytest args]      (default: tests -q)
set -e
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export PYTEST_DEBUG_TEMPROOT="$(pwd)/.pytest_tmp/pid-$$"
mkdir -p "$PYTEST_DEBUG_TEMPROOT"
PY="C:/Users/arisp/.workbuddy/binaries/python/envs/clean/Scripts/python.exe"
if [ "$#" -eq 0 ]; then
  exec "$PY" -X frozen_modules=off -m pytest tests -q
else
  exec "$PY" -X frozen_modules=off -m pytest "$@"
fi
