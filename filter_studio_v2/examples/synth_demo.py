"""Demo: synthesize a 5th-order 0.1 dB Chebyshev bandpass and plot."""
from __future__ import annotations

import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from filtersyn.coupling import FilterSpec, synthesize
from filtersyn.response import ideal_s_parameters


def main():
    spec = FilterSpec(order=5, ripple_db=0.1, f0=1e9, bandwidth=100e6)
    syn = synthesize(spec)

    print("Order      :", spec.order)
    print("Ripple     : %.3f dB" % spec.ripple_db)
    print("f0 / BW    : %.4g Hz / %.4g Hz" % (spec.f0, spec.bandwidth))
    print("g-values   :", [round(v, 4) for v in syn.g])
    print("Qe1 / Qe2  : %.3f / %.3f" % (syn.qe1, syn.qe2))
    print("Couplings  :")
    for i in range(spec.order - 1):
        print("  M[%d,%d] = %.4f  (normalized %.4f)"
              % (i + 1, i + 2, syn.kappa[i, i + 1], syn.kappa_normalized[i, i + 1]))

    f = np.linspace(0.6e9, 1.4e9, 1601)
    s11, s21 = ideal_s_parameters(f, spec.f0, syn.kappa, syn.qe1, syn.qe2)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(f / 1e9, 20 * np.log10(np.abs(s21) + 1e-15), lw=1.6, label="|S21|")
    ax.plot(f / 1e9, 20 * np.log10(np.abs(s11) + 1e-15), lw=1.0, label="|S11|", alpha=0.8)
    lo = (spec.f0 - spec.bandwidth / 2) / 1e9
    hi = (spec.f0 + spec.bandwidth / 2) / 1e9
    ax.axvspan(lo, hi, alpha=0.08, color="gray")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("Magnitude (dB)")
    ax.set_title("5th-order 0.1 dB Chebyshev bandpass, f0 = 1 GHz, BW = 100 MHz")
    ax.set_ylim(-80, 2)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    out = os.path.join(os.path.dirname(__file__), "example_response.png")
    fig.savefig(out, dpi=150)
    print("Saved:", out)


if __name__ == "__main__":
    main()
