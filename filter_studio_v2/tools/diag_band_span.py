"""Decisive A/B: make_case(5) data checksum + band-span window,
run under current code vs stashed generalized.py."""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
from tests.test_mvf import make_case  # noqa: E402
from filtersyn.hfss import vfsp  # noqa: E402

c = make_case(5)
m = c["m"]
print("matrix checksum:", float(np.sum(m * np.arange(m.size).reshape(m.shape))))
print("mainline:", np.round([m[i, i + 1] for i in range(m.shape[0] - 1)], 9))
print("s21 checksum:", float(np.sum(np.abs(c["s21"]) ** 2)))
out = vfsp.vfsp_extract(c["freq"], c["s11"], c["s21"], c["s12"], c["s22"],
                        c["order"], c["nz"], c["f0"], c["bw"],
                        span="band", w_lim=2.5)
print("window:", np.asarray(out["window"]))
print("rms:", out["rms"])
