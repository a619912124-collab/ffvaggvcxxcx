"""三端口拓扑变换策略对比：贪心旋转 vs 正交群（Cayley）优化。"""
from __future__ import annotations

import sys
import time

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

from filtersyn.generalized import _lm                          # noqa: E402
from filtersyn.hfss import diplexer_pe as dp                    # noqa: E402
from tools.diag_diplexer_pe import build_star                   # noqa: E402


def transversal_of(M, om, nz):
    S = dp.cm_response_3p(M, om)
    Y = dp.s3_to_y3(S)
    yf = np.empty((6, om.size), complex)
    yf[0] = Y[:, 0, 0]
    yf[1] = Y[:, 0, 1]
    yf[2] = Y[:, 0, 2]
    yf[3] = Y[:, 1, 1]
    yf[4] = Y[:, 1, 2]
    yf[5] = Y[:, 2, 2]
    N = M.shape[0] - 3
    poles, res, const, info = dp.mvf3_fit(1j * om, yf, N, nz, iters=25)
    return dp.transversal_3p(poles, res, const), S, info


def ordered_transversal(Mtr, n1, kind="star"):
    seq = list(dp.order_nodes_by_frequency(Mtr))
    if kind == "star":
        perm = [seq[n1]] + seq[:n1] + seq[n1 + 1:]
    else:
        perm = seq
    return dp.reorder(Mtr, perm)


def cayley_solve(Lam, T, pn, al, x0=None, iters=400, nn=None):
    """在正交群上最小化"不该有的"条目。R = (I-X)(I+X)^-1, X 反对称。

    `_lm` 只接受实参数向量，所以复角拆成 [实部..., 虚部...] 两段。
    """
    nn = int(nn)
    idx = [(i, j) for i in range(nn) for j in range(i + 1, nn)]
    nk = len(idx)

    def cayley(x):
        X = np.zeros((nn, nn), complex)
        for (i, j), v in zip(idx, x[:nk] + 1j * x[nk:]):
            X[i, j] = v
            X[j, i] = -v
        return np.linalg.solve((np.eye(nn) + X).T, (np.eye(nn) - X).T).T

    def resid(x):
        R = cayley(x)
        B = R @ np.diag(Lam) @ R.T
        Tp = T @ R.T
        out = []
        for pp in range(3):
            ok = set(v - 3 for v in pn[pp])
            for q in range(nn):
                if q in ok:
                    continue
                out += [Tp[pp, q].real, Tp[pp, q].imag]
        for i in range(nn):
            for j in range(i + 1, nn):
                if (i + 3, j + 3) in al:
                    continue
                out += [B[i, j].real, B[i, j].imag]
        return np.array(out)

    if x0 is None:
        x0 = np.zeros(2 * nk)
    else:
        x0 = np.concatenate([np.real(x0), np.imag(x0)])
    r0 = float(np.sqrt(np.mean(resid(x0) ** 2)))
    x, cost, used = _lm(resid, x0, iters=iters, ftol=1e-18)
    R = cayley(x)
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


def main():
    M, n1, n2 = build_star()
    N = M.shape[0] - 3
    om = np.linspace(-3, 3, 601)
    Mtr, S, info = transversal_of(M, om, (n2, n1, 0))
    print(f"N={N} 紧致性={info['compactness']:.2e}")
    pn, al = dp.star_topology(n1, n2)
    Mo = ordered_transversal(Mtr, n1)

    # ---- 策略 A：贪心旋转 ----
    t0 = time.time()
    Mr, ri = dp.rotate_to_topology(Mo, pn, al, max_pass=12)
    print(f"A 贪心旋转  {time.time()-t0:5.2f}s worst={ri['worst']:.2e} "
          f"resid={ri['residual']:.2e}")

    # ---- 策略 B：Cayley 从单位阵 ----
    nn = N
    Lam = np.diag(Mo)[3:]
    T = Mo[:3, 3:]
    t0 = time.time()
    R0, rms0, used0, _ = cayley_solve(Lam, T, pn, al, nn=nn)
    Mb = assemble(Mo, R0)
    print(f"B Cayley(I) {time.time()-t0:5.2f}s rms={rms0:.2e} used={used0} "
          f"与真值差={np.max(np.abs(dp.sign_canonical(Mb)-dp.sign_canonical(M))):.2e}")

    # ---- 策略 C：Step1 旋转做初值 + Cayley ----
    Mx = Mo.copy()
    R = np.eye(nn)
    for pp in range(3):
        acc = pn[pp][0] - 3
        ok = set(v - 3 for v in pn[pp])
        for q in range(nn):
            if q in ok:
                continue
            cs = dp.c_s_zero_port(Mx, pp, acc, q)
            if not cs:
                continue
            R = dp._rot(nn, acc, q, cs[0], cs[1]) @ R
            Mx = dp.rotate(Mx, acc + 3, q + 3, c=cs[0], s=cs[1])
    X1 = np.linalg.solve(np.eye(nn) + R, np.eye(nn) - R)
    idx = [(i, j) for i in range(nn) for j in range(i + 1, nn)]
    x0 = np.array([X1[i, j] for i, j in idx], complex)
    t0 = time.time()
    R1, rms1, used1, r_init = cayley_solve(Lam, T, pn, al, x0=x0, nn=nn)
    Mc = assemble(Mo, R1)
    print(f"C Cayley(S1){time.time()-t0:5.2f}s rms={rms1:.2e} (init {r_init:.2e}) "
          f"used={used1} "
          f"与真值差={np.max(np.abs(dp.sign_canonical(Mc)-dp.sign_canonical(M))):.2e}")
    print("   响应差", np.max(np.abs(dp.cm_response_3p(Mc, om) - S)))

    # ---- 策略 D：Cayley 结果裁到目标模式 -> 响应域 LM 精修 ----
    def threshold(A):
        A = np.array(A, complex)
        n = A.shape[0]
        for pp in range(3):
            ok = set(pn[pp])
            for q in range(3, n):
                if q not in ok:
                    A[pp, q] = A[q, pp] = 0
        for i in range(3, n):
            for j in range(i + 1, n):
                if (i, j) not in al:
                    A[i, j] = A[j, i] = 0
        return A

    for name, base in (("D1 贪心", Mr), ("D2 Cayley(I)", Mb), ("D3 Cayley(S1)", Mc)):
        seed = threshold(base)
        t0 = time.time()
        fit, rmse, ok = dp.fit_pattern_3p(Mtr, seed)
        err = np.max(np.abs(dp.sign_canonical(fit) - dp.sign_canonical(M)))
        print(f"{name:14s} -> LM {time.time()-t0:5.2f}s rmse={rmse:.2e} "
              f"ok={ok} 与真值差={err:.2e}")


if __name__ == "__main__":
    main()
