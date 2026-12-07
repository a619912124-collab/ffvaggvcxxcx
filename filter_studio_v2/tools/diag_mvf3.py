"""MVF 三端口拟合的诊断：调 nz / 频率窗 / 初始极点，看哪个是关键。"""
from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

from filtersyn.diplexer import synthesize_diplexer                 # noqa: E402
from filtersyn.generalized import synthesize_general                # noqa: E402
from filtersyn.hfss import diplexer_pe as dp                        # noqa: E402


def real_star(order=5, ret=22.0, loss=0.002):
    s1 = synthesize_general(order, ret)
    s2 = synthesize_general(order, ret)
    r = synthesize_diplexer(s1, s2, 2.52e9, 0.09 / 2.52, 2.67e9,
                            0.09 / 2.67, topology="common_cavity")
    Mc = np.asarray(r["matrix"], float)
    ports = r["ports"]
    c = Mc.shape[0] - 1
    ch1 = list(range(1, ports[1]))
    ch2 = list(range(ports[1] + 1, ports[2]))
    perm = [ports[0], ports[1], ports[2], c] + ch1 + ch2
    M = np.asarray(Mc[np.ix_(perm, perm)], complex)
    if loss:
        for i in range(3, M.shape[0]):
            M[i, i] -= 1j * loss
    return M, len(ch1), len(ch2), float(r["delta"]), float(r["f_ref"])


def main():
    M, n1, n2, delta, f_ref = real_star()
    N = M.shape[0] - 3
    print(f"N={N} n1={n1} n2={n2} delta={delta:.4g} f_ref={f_ref:.4g}")
    # 全局低通映射：整个双工器跨度 -> Omega in [-1, 1]
    f_lo, f_hi = 2.52e9 - 0.045e9, 2.67e9 + 0.045e9
    cf = float(np.sqrt(f_lo * f_hi))
    bw = float(f_hi - f_lo)
    print(f"cf={cf/1e9:.4f} GHz bw={bw/1e9:.4f} GHz")

    for span in (1.2, 2.0, 3.0, 5.0):
        npts = 601
        om = np.linspace(-span, span, npts)
        f = cf * (om * bw / cf + np.sqrt((om * bw / cf) ** 2 + 4)) / 2
        S = dp.cm_response_3p(M, om)
        Y = dp.s3_to_y3(S)
        yf = np.empty((6, om.size), complex)
        yf[0] = Y[:, 0, 0]
        yf[1] = Y[:, 0, 1]
        yf[2] = Y[:, 0, 2]
        yf[3] = Y[:, 1, 1]
        yf[4] = Y[:, 1, 2]
        yf[5] = Y[:, 2, 2]
        for nz in ((n2, n1, 0), (n2, n1, 1), (n2 + 1, n1 + 1, 2)):
            try:
                poles, res, const, info = dp.mvf3_fit(
                    1j * om, yf, N, nz, iters=30)
            except Exception as exc:                     # noqa: BLE001
                print(f"span={span} nz={nz}: 异常 {exc}")
                continue
            Mtr = dp.transversal_3p(poles, res, const)
            err = np.max(np.abs(dp.cm_response_3p(Mtr, om) - S))
            print(f"span={span:4} nz={nz}: 丢弃{info['n_dropped']:3d} "
                  f"resid={info['resid']:.2e} 紧致={info['compactness']:.2e} "
                  f"响应差={err:.2e}")


if __name__ == "__main__":
    main()
