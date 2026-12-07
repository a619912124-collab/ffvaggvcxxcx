"""snp 多端口端接变换与电路调谐的回归测试。"""
import numpy as np
import pytest

from pzsyn.snp import read_snp, s_to_y, normalize_admittance
from pzsyn import circuit
from pzsyn.circuit import (terminate, cavity_resonances, response_metrics,
                           analyze_snp, DEFAULT_EXTERNAL, DEFAULT_CAVITY)

S10P = "C:/Users/arisp/Desktop/Project1_HFSSDesign1.s10p"
import os
HAVE_REAL = os.path.isfile(S10P)

pytestmark = pytest.mark.skipif(not HAVE_REAL, reason="真实 s10p 不在")


@pytest.fixture(scope="module")
def raw():
    f, s, z0 = read_snp(S10P)
    return f, s, z0


def test_read_s10p_shape(raw):
    f, s, z0 = raw
    assert f.size == 801
    assert s.shape == (801, 10, 10)
    assert abs(z0 - 50.0) < 1e-9
    assert abs(f[0] - 2.3e9) < 1e3
    assert abs(f[-1] - 3.1e9) < 1e3


def test_reciprocal_and_passive(raw):
    """真实数据必须互易（HFSS 导出的是互易网络）。"""
    f, s, _ = raw
    asym = np.max(np.abs(s - np.swapaxes(s, 1, 2)))
    assert asym < 1e-9
    sv = np.linalg.svd(s, compute_uv=False)
    assert np.max(sv) < 1.001 + 1e-6


def test_50ohm_cavity_gives_dead_transmission(raw):
    """腔端口被 50 Ω 端接 = 谐振器被短路，端到端传输应几乎为零。

    这是本模块存在的理由：直接读 S21 会得到 -99 dB 的假象。
    """
    f, s, _ = raw
    assert np.max(np.abs(s[:, 1, 0])) < 1e-4


def test_open_cavity_recovers_bandpass(raw):
    """腔端口开路（Γ=+1）后应恢复出干净的带通响应。"""
    f, s, z0 = raw
    term = terminate(f, s, gamma_t=None, z0=z0)
    a = np.abs(term.s21)
    assert a.max() > 0.99                       # 通带峰值接近 0 dB
    met = response_metrics(term)
    assert 2.55 < met["f_lo_ghz"] < 2.65
    assert 2.72 < met["f_hi_ghz"] < 2.82
    assert met["ripple_db"] < 6.0
    # 端接变换后仍须互易、无源
    chk = term.check()
    assert chk["reciprocity"] < 1e-9
    assert chk["passivity_max_sv"] < 1.001 + 1e-6


def test_open_circuit_matches_explicit_gamma(raw):
    """gamma_t=None 与显式给全 1 应逐位一致。"""
    f, s, z0 = raw
    t1 = terminate(f, s, gamma_t=None, z0=z0)
    t2 = terminate(f, s, gamma_t=np.ones(8, complex), z0=z0)
    assert np.allclose(t1.s, t2.s, atol=0, rtol=0)


def test_termination_identity_when_no_coupling(raw):
    """腔端口与外部端口完全解耦时，端接变换应退化为恒等。"""
    f, s, z0 = raw
    n = 4
    s2 = np.zeros((3, n, n), complex)
    rng = np.random.default_rng(0)
    for i in range(3):
        a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
        a = 0.5 * (a + a.T) * 0.1
        # 外部 0/1 互相耦合，腔 2/3 自成一块
        s2[i] = a
        s2[i, 0:2, 2:] = 0.0
        s2[i, 2:, 0:2] = 0.0
        np.fill_diagonal(s2[i], 0.2)
    term = terminate(np.array([1e9, 2e9, 3e9]), s2, gamma_t=None,
                     ext=(0, 1), cav=(2, 3))
    assert np.allclose(term.s, s2[:, :2, :2])


def test_cavity_resonances_flags_dead_ports(raw):
    """腔 1/8 接在谐振器上（群时延 >3 ns），腔 2~7 不在（<1 ns）。"""
    f, s, _ = raw
    res = cavity_resonances(f, s)
    rows = res["rows"]
    assert len(rows) == 8
    on = [r["cavity"] for r in rows if r["gd_peak_ns"] > 3.0]
    assert on == [1, 8]


def test_tuning_direction(raw):
    """调谐建议：腔频应可读出，且首尾腔被标记为 on_cavity。"""
    f, s, z0 = raw
    tun = circuit.tuning_from_snp(f, s, n=8, fc_hz=2.684e9, bw_hz=190e6)
    items = tun["items"]
    assert len(items) == 8
    assert items[0]["on_cavity"] and items[-1]["on_cavity"]
    meas = [it["f_meas_ghz"] for it in items if it["f_meas_ghz"]]
    assert len(meas) >= 6
    assert all(2.55 < v < 2.85 for v in meas)


def test_analyze_snp_end_to_end():
    r = analyze_snp(S10P)
    assert r["n_ports"] == 10
    assert r["termination"] == "open"
    assert r["external_ports"] == [1, 2]
    assert r["cavity_ports"] == [3, 4, 5, 6, 7, 8, 9, 10]
    assert len(r["curve"]["f_ghz"]) > 10
    assert r["metrics"]["s21_peak_db"] > -1.0


def test_tx_zeros_one_low_one_high():
    """1-3 / 1-4 CQ 结构应产生一低一高两个传输零点。"""
    r = analyze_snp(S10P)
    tz = [z["f_ghz"] for z in r["metrics"]["tx_zeros"]]
    assert len(tz) >= 2
    assert min(tz) < 2.55 and max(tz) > 2.80


def test_s_to_y_roundtrip(raw):
    """S -> Y -> S 应往返一致（归一化路径，实测 1.3e-14）。

    口径：``normalize_admittance`` 给 Y_n = sqrt(Z0)·Y_phys·sqrt(Z0)，
    于是 Z_n = Y_n⁻¹ 端口对角为 1，S = (Z_n − I)(Z_n + I)⁻¹。
    """
    f, s, z0 = raw
    n = s.shape[-1]
    z0v = np.full(n, z0)
    y = s_to_y(s, z0v)
    eye = np.eye(n, dtype=complex)
    back = np.zeros_like(s)
    for i in range(s.shape[0]):
        zz = np.linalg.inv(normalize_admittance(y[i:i + 1], z0v)[0])
        back[i] = (zz - eye) @ np.linalg.inv(zz + eye)
    assert np.max(np.abs(back - s)) < 1e-9


def test_normalized_z_is_purely_reactive(raw):
    """这份 HFSS Terminal data 的 Z_n 实部恒为 0（纯电抗网络）。

    实测 ``Re(Z_n)`` 全矩阵 ≈ 0，说明腔端口是开路探针、没有接 50 Ω 负载吸收
    功率 —— 所以直接读 S21 会被腔端口"短路"，必须做端接变换（见
    test_open_cavity_recovers_bandpass）。
    """
    f, s, z0 = raw
    n = s.shape[-1]
    z0v = np.full(n, z0)
    y = s_to_y(s, z0v)
    i = int(np.argmin(np.abs(f - 2.7e9)))
    zz = np.linalg.inv(normalize_admittance(y[i:i + 1], z0v)[0])
    assert np.max(np.abs(np.real(zz))) < 1e-6
    # 虚部非零（确有电抗）
    assert np.max(np.abs(np.imag(zz))) > 0.1
