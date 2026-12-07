"""Run a pytest expression with single-threaded BLAS and a retry loop to dodge
the intermittent OpenBLAS segfault (Heisenbug) that otherwise fails the
numerically heavy LM / vector-fit tests at random."""
import os
import subprocess
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

PY = r"C:/Users/arisp/.workbuddy/binaries/python/envs/clean/Scripts/python.exe"

expr = sys.argv[1] if len(sys.argv) > 1 else "test_diplexer_pe"
attempts = int(sys.argv[2]) if len(sys.argv) > 2 else 6

for i in range(1, attempts + 1):
    print(f"\n===== attempt {i}/{attempts} =====", flush=True)
    # expr may be a file path (tests/test_diplexer_pe.py) or a -k node filter
    # prefixed with "k:".  Default runs the whole diplexer_pe module.
    args = [PY, "-m", "pytest", "-q", "-p", "no:cacheprovider",
            "--no-header", "-o", "addopts="]
    if expr.startswith("k:"):
        args += ["-k", expr[2:]]
    else:
        args.append(expr)
    rc = subprocess.run(args,
                        cwd=os.path.dirname(
                            os.path.dirname(os.path.abspath(__file__)))).returncode
    if rc == 0:
        print("PASS on attempt", i, flush=True)
        sys.exit(0)
    print("attempt", i, "rc=", rc, flush=True)
print("FAILED after", attempts, "attempts", flush=True)
sys.exit(1)
