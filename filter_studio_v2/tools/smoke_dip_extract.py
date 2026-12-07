"""Smoke test for the new /api/extract diplexer route (backend only).

Builds a synthetic star diplexer, writes a .s3p, and drives
gui_server._hfss_extract_diplexer directly to confirm the full
read -> extract -> payload path works.
"""
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from tests.test_diplexer_pe import make_target  # noqa: E402
from filtersyn.hfss.diplexer_pe import (  # noqa: E402
    cm_response_3p, mvf3_fit, s3_to_y3, transversal_3p, read_touchstone_3p)
import filtersyn.gui_server as G  # noqa: E402


def main():
    M, n1, n2, f_ref, delta = make_target("star", 5, loss=0.001)
    N = M.shape[0] - 3
    om = np.linspace(-3, 3, 201)
    S = cm_response_3p(M, om)

    fbw = (2 * delta) / f_ref
    freq = f_ref * (om * fbw + np.sqrt((om * fbw) ** 2 + 4.0)) / 2.0

    tmp = tempfile.mkdtemp()
    s3p = os.path.join(tmp, "dip.s3p")
    with open(s3p, "w") as fh:
        fh.write("# GHz S MA R 50\n")
        for k in range(freq.size):
            row = [freq[k] / 1e9]
            for i in range(3):
                for j in range(3):
                    v = S[k, i, j]
                    row += [abs(v), np.angle(v, deg=True)]
            fh.write(" ".join(f"{x:.10g}" for x in row) + "\n")

    # --- diagnostic: round-trip the s3p read vs the matrix S ---
    fr, Sr = read_touchstone_3p(s3p, band_hz=[f_ref - 2 * delta, f_ref + 2 * delta])
    rterr = float(np.max(np.abs(Sr - S)))
    print("s3p round-trip max|S_read - S|:", rterr)
    Yr = s3_to_y3(Sr)
    yf = np.empty((6, fr.size), complex)
    yf[0] = Yr[:, 0, 0]; yf[1] = Yr[:, 0, 1]; yf[2] = Yr[:, 0, 2]
    yf[3] = Yr[:, 1, 1]; yf[4] = Yr[:, 1, 2]; yf[5] = Yr[:, 2, 2]
    pol, res, const, info = mvf3_fit(1j * om, yf, N, (n2, n1, 0), iters=30)
    Mtr = transversal_3p(pol, res, const)
    print("direct mvf3 on read S compactness:", info["compactness"])

    req = {
        "path": s3p,
        "f0": f_ref,
        "bw": 2 * delta,
        "topology": "star",
        "n1": n1,
        "n2": n2,
        "nz_tuple": (n2, n1, 0),
        "deembed": "auto",
    }
    out = G._hfss_extract_diplexer(req)
    print("ok:", out.get("ok"))
    if not out.get("ok"):
        print("message:", out.get("message"))
        sys.exit(1)
    print("N, n1, n2:", out["N"], out["n1"], out["n2"])
    print("matrix size:", len(out["matrix"]), "labels:", out["labels"])
    print("curves keys:", list(out["curves"].keys()))
    print("compactness:", out["compactness"])
    print("rms_s:", out["rms_s"])
    print("max_db_dev:", out["max_db_dev"])
    print("topology:", out.get("topology"))
    print("n_poles:", len(out["poles"]))

    # sanity: compactness should be tiny, topology worst tiny for star
    assert out["compactness"] < 1e-6, out["compactness"]
    topo = out.get("topology") or {}
    assert topo.get("worst", 0.0) < 1e-6, topo.get("worst")
    assert len(out["matrix"]) == N + 3
    print("SMOKE_OK")


if __name__ == "__main__":
    main()
