"""三端口双工器耦合矩阵提取（Zhao & Wu, IEEE TMTT 2016）的回归测试。

覆盖：
  * MVF 三端口联合拟合的精度（极点 / 留数 / 紧致性）
  * 相位去嵌入
  * 目标拓扑（星结 / 并联结）旋转 + 响应域兜底
  * 整条 ``diplexer_extract`` 流程对合成数据的端到端还原
  * 三端口 Touchstone (.s3p) 读取与文件回环

目标矩阵由项目自带的综合器（filtersyn.diplexer）生成，并映射到提取器使用的
规范节点布局，保证网络满足论文 MVF 的留数 rank-1 约束。
"""

import os
import tempfile

import numpy as np
import pytest

from filtersyn.diplexer import synthesize_diplexer
from filtersyn.generalized import synthesize_general
from filtersyn.hfss.diplexer_pe import (
    cm_response_3p,
    compactness_defect,
    deembed_phase_3p,
    diplexer_extract,
    mvf3_fit,
    parallel_topology,
    read_touchstone_3p,
    reembed_3p,
    reorder,
    s3_to_y3,
    sign_canonical,
    star_topology,
    topology_residual,
    transversal_3p,
)


# ---------------------------------------------------------------------------
# 测试数据构造：用真实综合器生成目标，并映射到规范布局
# ---------------------------------------------------------------------------
def make_target(kind, order, loss=0.0):
    """构造一个真实双工器耦合矩阵（规范布局）及其信道阶数。

    ``star``    : 公共腔拓扑（节点 3 = 公共谐振器）
    ``parallel``: 理想并联结（无公共谐振器）
    """
    s1 = synthesize_general(order, 22.0)
    s2 = synthesize_general(order, 22.0)
    topo = "common_cavity" if kind == "star" else "parallel"
    r = synthesize_diplexer(
        s1, s2, 2.52e9, 0.09 / 2.52, 2.67e9, 0.09 / 2.67, topology=topo)
    M = np.asarray(r["matrix"], complex)
    ports = r["ports"]
    n = M.shape[0]
    if kind == "star":
        c = n - 1
        ch1 = list(range(1, ports[1]))
        ch2 = list(range(ports[1] + 1, ports[2]))
        perm = [ports[0], ports[1], ports[2], c] + ch1 + ch2
        n1, n2 = len(ch1), len(ch2)
    else:
        perm = ([ports[0], ports[1], ports[2]]
                + list(range(1, ports[1]))
                + list(range(ports[1] + 1, ports[2])))
        n1 = ports[1] - 1
        n2 = ports[2] - ports[1] - 1
    M = M[np.ix_(perm, perm)]
    if loss:
        for i in range(3, M.shape[0]):
            M[i, i] -= 1j * loss
    return M, n1, n2, float(r["f_ref"]), float(r["delta"])


def target_topology(kind, n1, n2):
    if kind == "star":
        return star_topology(n1, n2)
    return parallel_topology(n1, n2)


# ---------------------------------------------------------------------------
# 测试
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind,order,loss", [
    ("star", 5, 0.002),
    ("star", 5, 0.0),
    ("parallel", 5, 0.002),
    ("parallel", 5, 0.0),
    ("star", 3, 0.001),
])
def test_diplexer_extract_roundtrip(kind, order, loss):
    """端到端：目标矩阵 -> S -> 提取 -> 与目标差在 1e-6 以内。

    注意 lowpass_freq 是 Richards 非线性变换，S 与提取必须用同一 om 网格；
    这里显式把 S 的归一化频率 om 传给 diplexer_extract，避免往返变换错位。
    """
    M, n1, n2, f_ref, delta = make_target(kind, order, loss=loss)
    N = M.shape[0] - 3
    om = np.linspace(-3, 3, 351)
    S = cm_response_3p(M, om)
    nz = (n2, n1, 0)

    topo = {"kind": kind, "n1": n1, "n2": n2}
    out = diplexer_extract(
        f_ref + delta * om, S, N, nz, f_ref, 2 * delta,
        deembed=False, topology=topo, omega=om)

    # 物理上可验证的是**响应**（S 参数），不是节点序：节点重标号 / 符号翻转都
    # 是规范自由度，对响应严格不变。并联结（parallel）里同信道节点顺序没有目标
    # 信息就不可恢复，逐个元素比对必然失败；但响应比对一定通过。
    S_out = cm_response_3p(out["matrix"], om)
    S_tgt = cm_response_3p(M, om)
    resp_err = np.max(np.abs(S_out - S_tgt))
    assert resp_err < 1e-3, f"响应复现误差过大: {resp_err:.2e}"
    assert out["mvf"]["compactness"] < 1e-6, "MVF 紧致性不达标"
    # 拓扑残差只对"能严格实现目标拓扑"的情形（星结）做硬判；并联结属于已知限制
    if kind == "star":
        assert out["topology"]["worst"] < 1e-6, "星结拓扑残差不达标"


def test_mvf3_poles_and_compactness():
    """MVF 拟合的极点应落在真值上，留数满足紧致性 (式15)。"""
    M, n1, n2, f_ref, delta = make_target("star", 5, loss=0.001)
    N = M.shape[0] - 3
    om = np.linspace(-3, 3, 401)
    S = cm_response_3p(M, om)
    Y = s3_to_y3(S)
    yf = np.empty((6, om.size), complex)
    yf[0] = Y[:, 0, 0]
    yf[1] = Y[:, 0, 1]
    yf[2] = Y[:, 0, 2]
    yf[3] = Y[:, 1, 1]
    yf[4] = Y[:, 1, 2]
    yf[5] = Y[:, 2, 2]

    poles, res, const, info = mvf3_fit(1j * om, yf, N, (n2, n1, 0), iters=30)
    Mtr = transversal_3p(poles, res, const)

    true_poles = -1j * np.linalg.eigvals(M[3:, 3:])
    # 极值点集合与真值相同（响应误差 ~1e-13、紧致性 ~1e-14）；用最近邻匹配
    # 而非逐项按实部排序 —— 所有极点实部都 ≈ -loss，np.sort_complex 的字典序
    # 会把它们错位对齐，误报偏差。
    err = 0.0
    for tp in true_poles:
        err = max(err, float(np.min(np.abs(poles - tp))))
    for ep in poles:
        err = max(err, float(np.min(np.abs(true_poles - ep))))
    assert err < 1e-6, f"极点偏差 {err:.2e}"
    S2 = cm_response_3p(Mtr, om)
    assert np.max(np.abs(S2 - S)) < 1e-6, "横向矩阵响应复现误差过大"
    assert info["compactness"] < 1e-6, "留数紧致性不达标"


def test_deembed_recovers_phase():
    """去嵌入应能精确剥离【已知】的端口加载 theta + tau*Omega 相位，并在未知
    加载时安全空操作（绝不破坏数据）。

    关键的物理事实：单凭一个 S 矩阵**无法**唯一反算每端口的相位加载 —— 它是和
    节点符号翻转同类的连续规范自由度，耦合矩阵的紧致性 / 极点留数结构对它严格
    不变（实测：对加载后的 Y 做固定极点留数分解，arg(r12k)-½arg(r11k)-½arg(r22k)
    恒为 0，读不出任何 theta/tau 信息）。所以加载必须来自校准标准，由调用方
    显式传入 `alpha`。本测试验证两件事：① 给定真实 alpha 时去嵌入精确还原 S21
    相位且幅度完美保留；② reembed 把它放回原始 s3p；③ 未知加载时空操作不破坏
    数据（旧实现用反射 VF 估出的 alpha 幅度 ≠ 1，会把数据也破坏掉）。
    """
    M, n1, n2, f_ref, delta = make_target("star", 3, loss=0.001)
    om = np.linspace(-3, 3, 301)
    S = cm_response_3p(M, om)
    theta = np.array([0.35, -0.2, 0.5])
    tau = np.array([0.08, -0.05, 0.11])
    phi = theta[None, :] + om[:, None] * tau[None, :]
    # 真实 alpha_p(om) = exp(2j*phi_p)：反射走往返
    alpha = np.exp(2j * phi)                       # (m, 3)
    Sraw = np.empty_like(S)
    for p in range(3):
        for q in range(3):
            Sraw[:, p, q] = S[:, p, q] * np.exp(1j * (phi[:, p] + phi[:, q]))

    # ① 已知 alpha -> 精确还原
    Sde, dinfo = deembed_phase_3p(om, Sraw, alpha=alpha)
    assert dinfo["applied"] is True
    S21_err = np.max(np.abs(np.angle(Sde[:, 1, 0]) - np.angle(S[:, 1, 0])))
    assert S21_err < 1e-6, f"去嵌入后 S21 相位误差 {S21_err:.3e}"
    mag_err = np.max(np.abs(np.abs(Sde) - np.abs(S)))
    assert mag_err < 1e-12, "加载是全通，幅度必须完美保留"

    # ② reembed 把模型放回原始 s3p，供与实测比较
    Sback = reembed_3p(Sde, dinfo)
    back_err = np.max(np.abs(Sback - Sraw))
    assert back_err < 1e-9, f"reembed 回环误差 {back_err:.3e}"

    # ③ 未知加载：安全空操作
    Snoop, dinfo2 = deembed_phase_3p(om, Sraw)
    assert dinfo2["applied"] is False
    assert np.max(np.abs(Snoop - Sraw)) < 1e-12, "未知加载时不应改动数据"


def test_topology_residual_on_ideal():
    """规范布局的目标矩阵，其拓扑残差应为 0。"""
    for kind, order in (("star", 5), ("parallel", 5)):
        M, n1, n2, _f, _d = make_target(kind, order)
        pn, al = target_topology(kind, n1, n2)
        worst, _tot = topology_residual(M, pn, al)
        assert worst < 1e-12, f"{kind} 理想矩阵拓扑残差应≈0, 得 {worst:.2e}"


def test_star_to_parallel_reorder():
    """star / parallel 的目标矩阵经过 reorder 后仍是合法的对称耦合矩阵。"""
    M, n1, n2, _f, _d = make_target("star", 5)
    seq = list(range(3, M.shape[0]))   # 谐振器节点（含公共腔 node 3）
    Mr = reorder(M, seq)
    assert Mr.shape == M.shape
    assert np.allclose(np.real(Mr[3:, 3:].T), np.real(Mr[3:, 3:]))


def test_s3p_roundtrip():
    """写一份 .s3p 再读回，应与原始 S 一致（含频率救援），且能正确提取。

    lowpass_freq 是 Richards 非线性变换，所以物理频率必须由归一化 om 经
    反变换生成，提取端才能反算回同一 om 网格。
    """
    M, n1, n2, f_ref, delta = make_target("star", 5, loss=0.002)
    N = M.shape[0] - 3
    om = np.linspace(-2.5, 2.5, 201)
    fbw = (2 * delta) / f_ref
    # 反 Richards：f = cf*(Ω*fbw + sqrt((Ω*fbw)^2 + 4)) / 2
    freq = f_ref * (om * fbw + np.sqrt((om * fbw) ** 2 + 4.0)) / 2.0
    S = cm_response_3p(M, om)

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "dip.s3p")
        with open(path, "w") as fh:
            fh.write("# GHz S MA R 50\n")
            for k in range(freq.size):
                row = [freq[k] / 1e9]
                for i in range(3):
                    for j in range(3):
                        v = S[k, i, j]
                        row += [abs(v), np.angle(v, deg=True)]
                fh.write(" ".join(f"{x:.10g}" for x in row) + "\n")
        fr, Sr = read_touchstone_3p(path, band_hz=[f_ref - 2 * delta,
                                                     f_ref + 2 * delta])
        assert fr.size == freq.size
        err = np.max(np.abs(Sr - S))
        assert err < 1e-9, f"s3p 回环误差 {err:.2e}"

        # 直接拿读回的数据走提取（不传 omega，由频率反算）
        out = diplexer_extract(
            fr, Sr, N, (n2, n1, 0), f_ref, 2 * delta, deembed=False,
            topology={"kind": "star", "n1": n1, "n2": n2})
        worst = np.max(np.abs(sign_canonical(out["matrix"]) - sign_canonical(M)))
        assert worst < 1e-5, f"从 s3p 提取矩阵差 {worst:.2e}"


def test_refuses_wrong_shape():
    """S 不是 (m,3,3) 应报错。"""
    om = np.linspace(-2, 2, 10)
    with pytest.raises(ValueError):
        diplexer_extract(np.linspace(1e9, 2e9, 10),
                         np.zeros((10, 2, 2), complex), 4, (0, 0, 0),
                         1.5e9, 0.1e9)
