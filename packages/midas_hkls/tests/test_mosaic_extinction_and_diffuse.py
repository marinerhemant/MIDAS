"""Mosaic/white-beam extinction and the thermal-diffuse kernel, each against something computed another way.

Closed forms against the quadrature functions already in the package, the secondary factor against an ODE solution of the
Darwin energy-transfer equations, the Christoffel inverse against numpy on an explicit cubic matrix and an eigen-decomposition,
and the isotropic limit of the implied Debye-Waller B against its analytic value.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

import midas_hkls as mh
from midas_hkls.diffuse import KB_GPA_NM3_PER_K


HC_A = 12.398419739
NI = {"C11": 246.5, "C12": 147.3, "C44": 124.7}


# ── extinction ────────────────────────────────────────────────────────────

def test_closed_form_equals_quadrature():
    A = np.array([0.0, 1e-9, 0.01, 0.1, 0.5, 1, 2, 5, 20, 100.3])
    ref = np.array([mh.laue_extinction_factor(a / math.pi, 1.0) for a in A])
    got = mh.laue_extinction_factor_closed_form(A * 7.0 / math.pi, 7.0)      # path / Lambda = A / pi, any Lambda
    assert np.abs(got - ref).max() < 1e-12
    assert mh.laue_extinction_factor_closed_form(0.0, 3.0) == 1.0
    assert isinstance(mh.laue_extinction_factor_closed_form(1.0, 3.0), float)


def _darwin_fraction(kind, sigma_t):
    """Diffracted fraction from integrating the two-beam ODEs (not the closed forms)."""
    from scipy.integrate import solve_ivp
    from scipy.linalg import expm

    s = float(sigma_t)
    if kind == "laue":
        return float((expm(s * np.array([[-1.0, 1.0], [1.0, -1.0]])) @ [1.0, 0.0])[1])
    rhs = lambda _z, y: [-y[0] + y[1], -y[0] + y[1]]     # Bragg: beams counter-propagate, I1(depth T) = 0
    ya = solve_ivp(rhs, [0.0, s], [1.0, 0.0], rtol=1e-11, atol=1e-13).y[:, -1]
    yb = solve_ivp(rhs, [0.0, s], [0.0, 1.0], rtol=1e-11, atol=1e-13).y[:, -1]
    return float(-ya[1] / yb[1])


def _ode_factor(kind, x):
    from scipy.integrate import quad

    val, _ = quad(lambda u: _darwin_fraction(kind, x * math.exp(-0.5 * u * u)), -12, 12,
                  epsabs=1e-12, epsrel=1e-10, limit=400)
    return val / (x * math.sqrt(2 * math.pi))


@pytest.mark.parametrize("kind", ["laue", "bragg"])
def test_mosaic_factor_against_darwin_ode(kind):
    for x in (0.01, 0.3, 1.0, 4.0, 30.0, 1000.0):
        assert mh.mosaic_extinction_factor(x, kind) == pytest.approx(_ode_factor(kind, x), rel=2e-5, abs=1e-9)


@pytest.mark.parametrize("kind", ["laue", "bragg"])
def test_mosaic_factor_limits_and_monotone(kind):
    x = np.logspace(-8, 8, 300)
    y = mh.mosaic_extinction_factor(x, kind)
    assert np.all(np.diff(y) <= 1e-12) and y[0] == pytest.approx(1.0, abs=1e-7) and 0 < y[-1] < 1e-6
    small = np.array([1e-4, 1e-3])
    assert np.allclose(mh.mosaic_extinction_factor(small, kind), 1 - small / math.sqrt(2),
                       rtol=0, atol=2e-7 + 4 * small ** 2)
    with pytest.raises(ValueError, match="geometry"):
        mh.mosaic_extinction_factor(1.0, "diagonal")


def _direct(F2, V, lam, th_deg, sig, block, eta, path, kind):
    """White-beam factor from the package's scalar functions and the ODE-integrated secondary factor."""
    th = math.radians(th_deg)
    c2 = abs(math.cos(2 * th))
    ys = {}
    for name, C in (("s", 1.0), ("p", c2)):
        Lam = mh.extinction_length_um(math.sqrt(F2), unit_cell_volume_A3=V, wavelength_A=lam,
                                      theta_deg=th_deg, polarization_factor=C)
        y = float(mh.laue_extinction_factor(block, Lam)) if block else 1.0
        yp = y
        if eta:
            q = (math.pi * math.cos(th) / (Lam * 1e4)) ** 2 * lam / math.sin(2 * th)
            y = yp * _ode_factor(kind, q * yp * path * 1e4 / (math.sqrt(2 * math.pi) * eta))
        ys[name] = y
    w_s, w_p = sig, (1 - sig) * c2 ** 2
    return (w_s * ys["s"] + w_p * ys["p"]) / (w_s + w_p)


@pytest.mark.parametrize("block,eta,path,kind", [
    (2.0, None, None, "laue"), (0.3, None, None, "laue"),
    (None, 2e-4, 20.0, "laue"), (3.0, 8e-4, 40.0, "laue"), (None, 3e-4, 15.0, "bragg"),
])
def test_white_beam_factor_matches_independent_evaluation(block, eta, path, kind):
    V = 43.757
    F2 = np.array([900.0, 400.0, 50.0])
    lam = np.array([0.9, 0.7, 1.1])
    th = np.array([12.0, 21.0, 33.0])
    got = mh.white_beam_extinction_factor(F2, unit_cell_volume_A3=V, wavelength_A=lam, theta_deg=th,
                                          sigma_share=0.65, pi_share=0.35, block_um=block,
                                          mosaic_sigma_rad=eta, path_um=path, geometry=kind)
    for i in range(3):
        want = _direct(F2[i], V, lam[i], th[i], 0.65, block, eta, path, kind)
        assert got[i] == pytest.approx(want, rel=1e-5)
    assert np.all(got <= 1.0) and got[0] < got[2]            # the strong reflection loses most


def test_white_beam_factor_validation():
    kw = dict(unit_cell_volume_A3=40.0, wavelength_A=1.0, theta_deg=20.0)
    with pytest.raises(ValueError, match="block_um"):
        mh.white_beam_extinction_factor(10.0, **kw)
    with pytest.raises(ValueError, match="go together"):
        mh.white_beam_extinction_factor(10.0, block_um=1.0, mosaic_sigma_rad=1e-3, **kw)
    assert mh.white_beam_extinction_factor(0.0, block_um=1.0, **kw) == pytest.approx(1.0)   # |F| = 0: nothing to lose


def test_torch_version_equals_numpy_with_per_element_settings():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(2)
    n = 4000
    F2 = rng.uniform(0, 4000, n)
    lam = rng.uniform(0.4, 1.8, n)
    th = np.deg2rad(rng.uniform(5, 80, n))
    sig = rng.uniform(0.2, 0.8, n)
    block = np.where(rng.random(n) < 0.7, 10 ** rng.uniform(-1, 1.7, n), -1.0)
    eta = np.where(rng.random(n) < 0.6, 10 ** rng.uniform(-5, -2, n), -1.0)
    eta = np.where((block <= 0) & (eta <= 0), 1e-3, eta)
    path = rng.uniform(1, 100, n)
    bragg = rng.random(n) < 0.5
    got = mh.white_beam_extinction_factor_torch(
        torch.as_tensor(F2), unit_cell_volume_A3=43.757, wavelength_A=torch.as_tensor(lam),
        theta_rad=torch.as_tensor(th), sigma_share=torch.as_tensor(sig), pi_share=torch.as_tensor(1 - sig),
        block_um=torch.as_tensor(block), mosaic_sigma_rad=torch.as_tensor(eta), path_um=torch.as_tensor(path),
        bragg=torch.as_tensor(bragg)).numpy()
    for i in range(0, n, 37):
        want = mh.white_beam_extinction_factor(
            F2[i], unit_cell_volume_A3=43.757, wavelength_A=lam[i], theta_deg=math.degrees(th[i]),
            sigma_share=sig[i], pi_share=1 - sig[i], block_um=block[i] if block[i] > 0 else None,
            mosaic_sigma_rad=eta[i] if eta[i] > 0 else None, path_um=path[i] if eta[i] > 0 else None,
            geometry="bragg" if bragg[i] else "laue")
        assert got[i] == pytest.approx(want, rel=2e-6), (i, block[i], eta[i])


# ── thermal diffuse kernel ────────────────────────────────────────────────

def _cubic_gamma(c11, c12, c44, n):
    n1, n2, n3 = n
    return np.array([
        [c11 * n1 ** 2 + c44 * (n2 ** 2 + n3 ** 2), (c12 + c44) * n1 * n2, (c12 + c44) * n1 * n3],
        [(c12 + c44) * n1 * n2, c11 * n2 ** 2 + c44 * (n1 ** 2 + n3 ** 2), (c12 + c44) * n2 * n3],
        [(c12 + c44) * n1 * n3, (c12 + c44) * n2 * n3, c11 * n3 ** 2 + c44 * (n1 ** 2 + n2 ** 2)]])


def test_christoffel_inverse_against_explicit_cubic_matrix_and_eigen_decomposition():
    rng = np.random.default_rng(3)
    n = rng.normal(size=(20, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    C4 = mh.elastic_tensor(mh.elastic_matrix_gpa(NI))
    got = mh.christoffel_inverse(C4, n)
    for i in range(20):
        g = _cubic_gamma(NI["C11"], NI["C12"], NI["C44"], n[i])
        assert np.allclose(got[i], np.linalg.inv(g), rtol=1e-12, atol=0)
        w, v = np.linalg.eigh(g)
        assert np.allclose(got[i], (v / w) @ v.T, rtol=1e-10)


def test_christoffel_inverse_torch_matches_numpy():
    torch = pytest.importorskip("torch")
    n = np.random.default_rng(0).normal(size=(5, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    C4 = mh.elastic_tensor(mh.elastic_matrix_gpa(NI))
    t = mh.christoffel_inverse(torch.as_tensor(C4), torch.as_tensor(n))
    assert isinstance(t, torch.Tensor) and np.allclose(t.numpy(), mh.christoffel_inverse(C4, n))


def test_elastic_tensor_symmetries_and_voigt_mapping():
    a = np.random.default_rng(0).normal(size=(6, 6))
    C6 = a @ a.T + 6 * np.eye(6)
    C = mh.elastic_tensor(C6)
    assert np.allclose(C, C.transpose(1, 0, 2, 3)) and np.allclose(C, C.transpose(0, 1, 3, 2))
    assert np.allclose(C, C.transpose(2, 3, 0, 1))
    assert C[0, 0, 1, 1] == C6[0, 1] and C[1, 2, 1, 2] == C6[3, 3] and C[0, 1, 0, 1] == C6[5, 5]
    assert C[0, 0, 1, 2] == C6[0, 3]


def test_elastic_matrix_validation():
    for bad, match in [
        ({"C11": 1, "C12": 2}, "cubic"),
        ({"C11": 100, "C12": 200, "C44": 50}, "not positive definite"),
        (np.eye(5).tolist(), "6x6"),
        ((np.eye(6) + np.triu(np.ones((6, 6)))).tolist(), "symmetric"),
        ({"C11": float("nan"), "C12": 1, "C44": 1}, "finite"),
    ]:
        with pytest.raises(ValueError, match=match):
            mh.elastic_matrix_gpa(bad)
    hexa = mh.elastic_matrix_gpa({"C11": 160, "C12": 90, "C13": 66, "C33": 181, "C44": 46})
    assert hexa[5, 5] == 35.0 and hexa[2, 2] == 181 and np.allclose(hexa, hexa.T)


def test_isotropic_limit_of_the_implied_debye_waller_b():
    mu, lam = 80.0, 100.0
    C4 = mh.elastic_tensor(mh.elastic_matrix_gpa({"C11": lam + 2 * mu, "C12": lam, "C44": mu}))
    q_cut = mh.debye_cutoff_per_nm(40.0, 4)
    # <u_x^2> = k_B T q_cut / (2 pi)^3 * 4 pi * [2 / (3 mu) + 1 / (3 (lam + 2 mu))]
    u2 = (KB_GPA_NM3_PER_K * 300 * q_cut / (2 * math.pi) ** 3 * 4 * math.pi
          * (2 / (3 * mu) + 1 / (3 * (lam + 2 * mu))))
    assert mh.isotropic_b_from_elastic_A2(C4, 300, q_cut) == pytest.approx(8 * math.pi ** 2 * u2 * 100, rel=2e-6)


def test_implied_b_is_near_the_debye_value_for_nickel():
    hbar, kb, amu = 1.054571817e-34, 1.380649e-23, 1.66053907e-27
    b_debye = 8 * math.pi ** 2 * 3 * hbar ** 2 * 300 / (58.693 * amu * kb * 450 ** 2) * 1e20   # classical Debye, 450 K
    C4 = mh.elastic_tensor(mh.elastic_matrix_gpa(NI))
    b = mh.isotropic_b_from_elastic_A2(C4, 300, mh.debye_cutoff_per_nm(43.757, 4))
    assert b == pytest.approx(b_debye, rel=0.25)             # two different models agree to 25 %


def test_cutoff_volume_is_one_brillouin_zone():
    for z in (1, 2, 4):
        q = mh.debye_cutoff_per_nm(50.0, z)
        assert 4 / 3 * math.pi * q ** 3 == pytest.approx((2 * math.pi) ** 3 * z / 50e-3, rel=1e-12)
    assert mh.debye_cutoff_per_nm(50.0, 1, 0.5) == pytest.approx(0.5 * mh.debye_cutoff_per_nm(50.0, 1))


def test_draw_average_equals_the_mean_square_displacement():
    """E[amp * G.Gamma^-1.G] over uniform q directions is |G|^2 <u^2>: the elastic model's own 2M of that node."""
    C4 = mh.elastic_tensor(mh.elastic_matrix_gpa(NI))
    q_cut = mh.debye_cutoff_per_nm(43.757, 4)
    amp = mh.tds_amplitude(300, q_cut)
    rng = np.random.default_rng(5)
    n = rng.normal(size=(1 << 17, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    G = np.array([0.0, 0.0, 40.0])
    w = amp * np.einsum("i,nij,j->n", G, mh.christoffel_inverse(C4, n), G)
    u2_nm2 = mh.isotropic_b_from_elastic_A2(C4, 300, q_cut) / (8 * math.pi ** 2) / 100
    assert w.mean() == pytest.approx(40.0 ** 2 * u2_nm2, rel=5e-3)
    assert mh.tds_amplitude(300, q_cut, scale=0.5) == pytest.approx(0.5 * amp)
