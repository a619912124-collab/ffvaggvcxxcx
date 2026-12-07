"""三端口双工器提取的回环诊断（Zhao & Wu 2016）。

合成一个已知的双工器耦合矩阵 -> 生成 S -> 加端口相位加载/噪声 -> 提取，
比较 (a) 响应 (b) 矩阵（消掉节点符号自由度之后）。
"""
from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

from filtersyn.diplexer import merge_common_cavity, merge_parallel   # noqa: E402
from filtersyn.generalized import synthesize_general                  # noqa: E402
from filtersyn.hfss import diplexer_pe as dp                          # noqa: E402


def _rereference(m, shift, ratio):
    """把信道的归一化矩阵搬到一个"更宽"的全局参考上。

    换参考时对角和耦合都要按带宽比缩放（k = 实际耦合 / FBW），对角再额外
    平移 (f0 - f_ref)/delta。
    """
    m = np.array(m, float) * ratio
    for i in range(1, m.shape[0] - 1):
        m[i, i] += shift
    return m


def build_star(order=5, ret=22.0, sep=0.5, bw_ratio=0.225, loss=0.002):
    """合成一个星结（公共谐振器）双工器，返回 (M, n1, n2)，节点已是论文布局。

    顺序很重要：必须先换参考（两个信道分到 ∓sep）再插公共腔 ——
    merge_common_cavity 用 M_par 的对角（就是那个频移）算公共腔的耦合，
    没移频时它会算出 t1 = t2 = 0，公共谐振器悬空，S21 恒为 0。
    """
    s1 = synthesize_general(order, ret)
    s2 = synthesize_general(order, ret)
    m1 = _rereference(s1.matrix, -sep, bw_ratio)
    m2 = _rereference(s2.matrix, +sep, bw_ratio)
    M_par, ports = merge_parallel(m1, m2)
    Mc, ports, _sol, _x = merge_common_cavity(M_par, ports)
    c = Mc.shape[0] - 1                         # 公共谐振器追加在末尾
    ch1 = list(range(1, ports[1]))
    ch2 = list(range(ports[1] + 1, ports[2]))
    # 论文布局: 0,1,2 = P1,P2,P3 ; 3 = 公共谐振器 ; 4.. 信道1 ; 之后信道2
    perm = [ports[0], ports[1], ports[2], c] + ch1 + ch2
    M = Mc[np.ix_(perm, perm)]
    if loss:
        M = np.asarray(M, dtype=complex)
        # 损耗：Im(M_kk) = -delta（本项目的约定，见 diplexer_response 的
        # wc = omega - 1j*delta）。无耗网络的 Y 在 j*Omega 轴上有真极点，
        # 拿它做回环测试是在考一个真实器件不会出的病态情况。
        for i in range(3, M.shape[0]):
            M[i, i] -= 1j * loss
    return M, len(ch1), len(ch2)


def main():
    M, n1, n2 = build_star()
    N = M.shape[0] - 3
    print(f"M {M.shape}, 谐振器 N={N} (信道 {n1}+{n2}, 公共 1)")

    om = np.linspace(-3.0, 3.0, 601)
    S = dp.cm_response_3p(M, om)
    print("|S21| 峰值 dB:", round(20 * np.log10(np.max(np.abs(S[:, 1, 0]))), 2),
          " |S31| 峰值 dB:", round(20 * np.log10(np.max(np.abs(S[:, 2, 0]))), 2))

    # 加端口相位加载（常数 + 线性项）和一点噪声
    rng = np.random.default_rng(0)
    theta = np.array([0.35, -0.2, 0.5])
    tau = np.array([0.08, -0.05, 0.11])
    phi = theta[None, :] + om[:, None] * tau[None, :]
    Sraw = np.empty_like(S)
    for p in range(3):
        for q in range(3):
            Sraw[:, p, q] = S[:, p, q] * np.exp(1j * (phi[:, p] + phi[:, q]))
    Sraw = Sraw + 1e-4 * (rng.standard_normal(Sraw.shape)
                          + 1j * rng.standard_normal(Sraw.shape))

    # --- 去嵌入 ---
    Sde, dinfo = dp.deembed_phase_3p(om, Sraw, N=N)
    err_pp = np.max(np.abs(Sde[:, [0, 1, 2], [0, 1, 2]] - S[:, [0, 1, 2], [0, 1, 2]]))
    err_t = np.max(np.abs(Sde[:, 1, 0] - S[:, 1, 0]))
    print(f"去嵌入后与真值之差: 反射 {err_pp:.2e}  传输 {err_t:.2e}")
    print("   alpha(dB):", [round(v["alpha_db"], 2) for v in dinfo["ports"]],
          " 大极点/零点:", [(v["n_large_pole"], v["n_large_zero"])
                            for v in dinfo["ports"]])

    # --- MVF ---
    for nz in ((n2, n1, 0), (n2 + 1, n1 + 1, 1), (n2, n1, 1)):
        out = dp.diplexer_extract(
            np.linspace(2.3e9, 2.7e9, om.size), Sraw, N, nz,
            2.5e9, 0.4e9, deembed=True,
            topology={"kind": "star", "n1": n1, "n2": n2},
            omega=om, fit_pattern=False)
        print(f"nz={nz}: rms_y={out['rms_y']:.3e} "
              f"compact={out['mvf']['compactness']:.2e} "
              f"rotate worst={out['rotate']['worst']:.2e} "
              f"resid={out['rotate']['residual']:.2e}")
    return out


if __name__ == "__main__":
    main()
