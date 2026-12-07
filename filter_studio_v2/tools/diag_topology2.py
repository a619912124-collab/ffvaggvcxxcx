"""拓扑变换：端口约束解析定死 R 的三行，剩余自由度用正交群优化。

横向矩阵写成
    M = [[ Mp ,  T ],
         [ T^T,  Λ ]]          Λ 对角（谐振器互不耦合），T 是端口-谐振器耦合
目标拓扑 = 对谐振器子空间做相似变换 R（复数正交，R R^T = I）：
    T' = T R^T         支撑在"允许"的列上
    B  = R Λ R^T       目标稀疏

端口 p 只允许连到 A_p 时，T' 的第 p 行必须 ∝ e_{c_p}，即
    R v_p = β_p e_{c_p}      (v_p = T[p,:]^T)
=> R 的第 c_p 行 = v_p^T / β_p，β_p^2 = v_p·v_p = Σ_k r_pp,k。

这三个解析已知；剩下的行只需要在 W = {w : w·v_p = 0}（8 维）里取一组正交基，
再用 O(8) 混合。参数从 110 个降到 56 个，而且端口约束是构造满足的。
"""
from __future__ import annotations

import sys
import time

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

from filtersyn.generalized import _lm                          # noqa: E402
from filtersyn.hfss import diplexer_pe as dp                    # noqa: E402
from tools.diag_diplexer_pe import build_star                   # noqa: E402


def bilinear_gram_schmidt(vecs, tol=1e-10):
    """对一组向量做（双线性）Gram-Schmidt：|<a,b>| = a·b = Σ a_i b_i。"""
    out = []
    for v in vecs:
        w = np.array(v, complex)
        for u in out:
            w = w - (w @ u) * u          # u·u = 1
        n2 = w @ w
        if abs(n2) < tol:
            continue
        w = w / np.sqrt(n2)
        out.append(w)
    return out


def build_fixed_rows(T):
    """返回 (rows, s)：rows[p] = v_p/sqrt(s_p)，s[p] = v_p·v_p。"""
    rows, s = [], []
    for p in range(3):
        v = np.asarray(T[p, :], complex)
        sp = v @ v
        s.append(sp)
        rows.append(v / np.sqrt(sp))
    return rows, np.array(s)


def complement_basis(rows, nn):
    """W = {w : w·v_p = 0} 的一组（双线性）标准正交基。"""
    cand = []
    for i in range(nn):
        w = np.zeros(nn, complex)
        w[i] = 1.0
        for v in rows:
            w = w - (w @ v) * v
        cand.append(w)
    return bilinear_gram_schmidt(cand)[: nn - len(rows)]


def givens_product(theta, nn, pairs):
    """R = Π Givens(i,j,θ)，复数角（cos/sin 用复数，得到复数正交阵）。"""
    R = np.eye(nn, dtype=complex)
    for (i, j), th in zip(pairs, theta):
        c, s = np.cos(th), np.sin(th)
        G = np.eye(nn, dtype=complex)
        G[i, i] = c
        G[i, j] = s
        G[j, i] = -s
        G[j, j] = c
        R = G @ R
    return R


def solve_topology(Lam, T, pn, al, nn, iters=400, seed_theta=None):
    rows, s = build_fixed_rows(T)
    W = np.array(complement_basis(rows, nn))       # (nn-3) x nn
    free_n = W.shape[0]
    # 行 -> 谐振器下标 的指派：端口行占掉 A_p，其余按顺序填
    taken = {}
    for p in range(3):
        taken[int(pn[p][0]) - 3] = p
    slots = [i for i in range(nn) if i not in taken]
    assert len(slots) == free_n, (len(slots), free_n)

    pairs = [(a, b) for a in range(free_n) for b in range(a + 1, free_n)]
    nk = len(pairs)

    def assemble_R(theta):
        U = givens_product(theta[:nk] + 1j * theta[nk:], free_n, pairs)
        R = np.zeros((nn, nn), complex)
        for idx, p in taken.items():
            R[idx, :] = rows[p]
        for k, idx in enumerate(slots):
            R[idx, :] = U[k] @ W
        return R

    def resid(theta):
        R = assemble_R(theta)
        B = R @ np.diag(Lam) @ R.T
        Tp = T @ R.T
        out = []
        for p in range(3):
            ok = set(v - 3 for v in pn[p])
            for q in range(nn):
                if q in ok:
                    continue
                out += [Tp[p, q].real, Tp[p, q].imag]
        for i in range(nn):
            for j in range(i + 1, nn):
                if (i + 3, j + 3) in al:
                    continue
                out += [B[i, j].real, B[i, j].imag]
        return np.array(out)

    x0 = np.zeros(2 * nk) if seed_theta is None else \
        np.concatenate([np.real(seed_theta), np.imag(seed_theta)])
    r0 = float(np.sqrt(np.mean(resid(x0) ** 2)))
    x, cost, used = _lm(resid, x0, iters=iters, ftol=1e-18)
    R = assemble_R(x)
    return R, float(np.sqrt(cost / resid(x).size)), used, r0


def assemble(Mo, R):
    nn = R.shape[0]
    Lam = np.diag(Mo)[3:]
    T = Mo[:3, 3:]
    B = R @ np.diag(Lam) @ R.T
    Tp = T @ R.T
    out = np.zeros((nn + 3, nn + 3), complex)
    out[:3, :3] = Mo[:3, :3]
    out[:3, 3:] = Tp
    out[3:, :3] = Tp.T
    out[3:, 3:] = B
    return out


def run(M, pn, al, nz, om, label, loss=0.0):
    N = M.shape[0] - 3
    M = np.asarray(M, complex)
    if loss:
        for i in range(3, M.shape[0]):
            M[i, i] -= 1j * loss
    S = dp.cm_response_3p(M, om)
    Y = dp.s3_to_y3(S)
    yf = np.empty((6, om.size), complex)
    yf[0] = Y[:, 0, 0]
    yf[1] = Y[:, 0, 1]
    yf[2] = Y[:, 0, 2]
    yf[3] = Y[:, 1, 1]
    yf[4] = Y[:, 1, 2]
    yf[5] = Y[:, 2, 2]
    poles, res, const, info = dp.mvf3_fit(1j * om, yf, N, nz, iters=25)
    Mtr = dp.transversal_3p(poles, res, const)
    r_tr = np.max(np.abs(dp.cm_response_3p(Mtr, om) - S))
    seq = list(dp.order_nodes_by_frequency(Mtr))
    Mo = dp.reorder(Mtr, seq)
    Lam = np.diag(Mo)[3:]
    T = Mo[:3, 3:]
    print(f"[{label}] N={N} 紧致性={info['compactness']:.2e} "
          f"横向矩阵响应差={r_tr:.2e}")
    t0 = time.time()
    R, rms, used, r0 = solve_topology(Lam, T, pn, al, N)
    Mt = assemble(Mo, R)
    print(f"   {time.time()-t0:5.2f}s 拓扑残差 {r0:.3e} -> {rms:.3e} "
          f"(used {used})")
    print("   响应差", np.max(np.abs(dp.cm_response_3p(Mt, om) - S)))
    print("   与真值差(消符号)",
          np.max(np.abs(dp.sign_canonical(Mt) - dp.sign_canonical(M))))
    return Mt


def main():
    om = np.linspace(-3.0, 3.0, 601)
    # --- 手搓的星结（公共腔耦合偏大，属于病态样本）---
    M, n1, n2 = build_star()
    pn, al = dp.star_topology(n1, n2)
    run(M, pn, al, (n2, n1, 0), om, "手搓星结")

    # --- 项目自身综合出来的公共腔双工器 ---
    from filtersyn.diplexer import synthesize_diplexer
    from filtersyn.generalized import synthesize_general
    s1 = synthesize_general(5, 22.0)
    s2 = synthesize_general(5, 22.0)
    r = synthesize_diplexer(s1, s2, 2.52e9, 0.09 / 2.52, 2.67e9,
                            0.09 / 2.67, topology="common_cavity")
    Mc = np.asarray(r["matrix"], float)
    ports = r["ports"]
    c = Mc.shape[0] - 1
    ch1 = list(range(1, ports[1]))
    ch2 = list(range(ports[1] + 1, ports[2]))
    perm = [ports[0], ports[1], ports[2], c] + ch1 + ch2
    M2 = Mc[np.ix_(perm, perm)]
    pn2, al2 = dp.star_topology(len(ch1), len(ch2))
    run(M2, pn2, al2, (len(ch2), len(ch1), 0), om, "综合公共腔")


if __name__ == "__main__":
    main()
