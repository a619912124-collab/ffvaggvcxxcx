"""Ideal S-parameters of the synthesized coupled-resonator network.

Circuit model (exact within ideal elements, no narrowband approximation):

N parallel resonators with L = C = 1 (f0 = 1/sqrt(LC)), coupled by ideal
admittance inverters J_ij = kappa[i, j].  Source and load are unit
terminations coupled through inverters J01 = 1/sqrt(Qe1) and
JNL = 1/sqrt(Qe2).  Node equations give:

    A(w) = diag(1/Qe1, 0, ..., 0, 1/Qe2) + j(x(w) I + K)
    x(w) = w/w0 - w0/w

    S11(w) = 1 - 2 J01^2 [A^-1]_11
    S21(w) = -2 J01 JNL [A^-1]_N1

Because ideal inverters are frequency independent and the resonator
susceptance is exactly j*x, the network response equals the low-pass
prototype response at Omega = x / FBW exactly (not only narrowband).
"""
from __future__ import annotations

import numpy as np


def ideal_s_parameters(freqs, f0: float, kappa, qe1: float, qe2: float):
    """Compute S11/S21 of the lossless coupled-resonator bandpass network.

    Parameters
    ----------
    freqs : array-like, frequencies in Hz
    f0 : center frequency, Hz
    kappa : (n, n) inter-resonator coupling matrix (physical values)
    qe1, qe2 : external quality factors

    Returns
    -------
    (s11, s21) : complex ndarrays
    """
    freqs = np.atleast_1d(np.asarray(freqs, dtype=float))
    n = kappa.shape[0]
    j01 = 1.0 / np.sqrt(qe1)
    jnl = 1.0 / np.sqrt(qe2)

    d = np.zeros(n)
    d[0] = j01 ** 2
    d[-1] = jnl ** 2

    w = 2.0 * np.pi * freqs
    w0 = 2.0 * np.pi * f0
    eye = np.eye(n)

    s11 = np.empty(freqs.size, dtype=complex)
    s21 = np.empty(freqs.size, dtype=complex)
    for k in range(freqs.size):
        x = w[k] / w0 - w0 / w[k]
        a = np.diag(d) + 1j * (x * eye + kappa)
        ainv = np.linalg.inv(a)
        s11[k] = 1.0 - 2.0 * j01 ** 2 * ainv[0, 0]
        s21[k] = -2.0 * j01 * jnl * ainv[n - 1, 0]
    return s11, s21
