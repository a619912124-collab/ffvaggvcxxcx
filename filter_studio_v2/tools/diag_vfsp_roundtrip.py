"""Quick round-trip probe: can VFSp recover the matrix that made the response?"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"C:\Users\arisp\WorkBuddy\2026-09-30-22-26-09\filter_studio")
sys.path.insert(0, str(ROOT))
TESTS = ROOT / "tests"
sys.path.insert(0, str(TESTS))

from test_mvf import make_case                     # noqa: E402
from filtersyn.hfss.mvf import mvf_extract         # noqa: E402
from filtersyn.hfss.vfsp import vfsp_extract       # noqa: E402


def run(order, zeros, qu=400.0):
    c = make_case(order, zeros=zeros, qu=qu)
    ref = np.abs(c["m"])
    print(f"\n=== N={order} zeros={zeros} qu={qu} caps={c['caps']}")
    for name, fn in (("VFSp", vfsp_extract), ("MVF", mvf_extract)):
        try:
            out = fn(c["freq"], c["s11"], c["s21"], c["s12"], c["s22"],
                     c["order"], c["nz"], c["f0"], c["bw"])
            got = np.abs(np.real(out["matrix"]))
            d = np.max(np.abs(got - ref))
            print(f"  {name}: rms={out['rms']:.2e}  max|M|diff={d:.2e}  "
                  f"|M|max={np.max(got):.4f} (ref {np.max(ref):.4f})")
        except Exception as exc:                            # noqa: BLE001
            print(f"  {name}: FAILED {type(exc).__name__}: {exc}")


for o, z in [(9, (1.6, -1.6, 2.4)), (4, ()), (6, ()), (6, (1.5, -1.5)),
             (8, ()), (8, (1.4, -1.4, 2.2, -2.2))]:
    run(o, z)
