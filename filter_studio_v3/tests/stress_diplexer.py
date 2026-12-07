"""Reproduce the heavy numerical workload that used to segfault / corrupt memory.

Runs the real diplexer joint synthesis (many small LM Jacobians + thousands of
np.linalg.inv) in a loop and validates the resulting matrices. A clean run with
no exceptions and self-consistent results is the signal that the environment is
healthy.
"""
import numpy as np

import filtersyn.gui_server  # noqa: F401  (pins BLAS threads before numpy)
from filtersyn.diplexer import (diplexer_response, joint_synthesize,
                                merge_parallel, _shift_matrix)
from filtersyn.generalized import synthesize_general


def one_round(seed):
    s1 = synthesize_general(5, 22.0, [2.60, 2.95])
    s2 = synthesize_general(5, 22.0, [-2.30, -2.70])
    c1, w1, c2, w2 = 2.074e9, 0.0723, 2.374e9, 0.0632
    f_ref = 0.5 * (c1 + c2)
    d = 0.5 * (w1 + w2) * f_ref / 2.0
    m1 = _shift_matrix(s1.matrix, (f_ref - c1) / d)
    m2 = _shift_matrix(s2.matrix, (f_ref - c2) / d)
    om = np.linspace((2.0e9 - 0.3e9 - f_ref) / d, (2.45e9 + 0.3e9 - f_ref) / d, 401)
    f = f_ref + d * om
    bands = ((2.0e9, 2.15e9), (2.3e9, 2.45e9))
    M, info = joint_synthesize(m1, m2, om, f=f, bands=bands, seed=seed,
                               iters=25, grid=160)
    # validate: matrix symmetric/real, ports are plain ints, S finite
    assert np.all(np.isfinite(M)), "non-finite matrix"
    assert np.allclose(M, M.T), "matrix not symmetric"
    for p in info["ports"]:
        assert type(p) is int, f"port type corrupted: {type(p)}"
    S = diplexer_response(M, om, info["ports"])
    assert np.all(np.isfinite(S)), "non-finite S"
    return float(info["cost"])


if __name__ == "__main__":
    n = int(__import__("sys").argv[1]) if len(__import__("sys").argv) > 1 else 8
    for i in range(n):
        cost = one_round(i)
        print(f"round {i}: OK cost={cost:.3f}", flush=True)
    print("ALL ROUNDS PASSED")
