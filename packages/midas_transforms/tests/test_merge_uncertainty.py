"""Input-sigma propagation through the cross-frame merge (MergedSpotsSigma)."""
from __future__ import annotations

import numpy as np
import pytest

from midas_transforms.merge.uncertainty import (
    SIGMA_COLUMNS,
    merged_spot_sigmas,
    omega_step_from_frames,
    peak_yz_cov,
    read_merged_sigma_csv,
    write_merged_sigma_csv,
)


def _ps_row(spot_id, ii, ome, R, eta, ycen=1000.0, zcen=1000.0):
    r = np.zeros(29)
    e = np.deg2rad(eta)
    r[[0, 1, 2, 6, 7]] = spot_id, ii, ome, R, eta
    r[3] = R * np.sin(e) + ycen
    r[4] = R * np.cos(e) + zcen
    return r


def _cov_row(sR, sE, rho, sII, mode=0, margin=10.0):
    c = np.full(9, np.nan)
    c[[0, 1, 2, 4, 7, 8]] = sR, sE, rho, sII, margin, mode
    return c


def test_yz_cov_matches_finite_difference():
    R, eta = np.array([500.0]), np.array([37.0])
    sR, sE, rho = np.array([0.03]), np.array([0.004]), np.array([0.3])
    C = peak_yz_cov(R, eta, sR, sE, rho)[0]
    rng = np.random.default_rng(0)
    L = np.linalg.cholesky([[sR[0] ** 2, rho[0] * sR[0] * sE[0]],
                            [rho[0] * sR[0] * sE[0], sE[0] ** 2]])
    d = rng.standard_normal((200000, 2)) @ L.T
    Rs, Es = R[0] + d[:, 0], np.deg2rad(eta[0] + d[:, 1])
    emp = np.cov(np.c_[Rs * np.sin(Es), Rs * np.cos(Es)].T)
    np.testing.assert_allclose(C, emp, rtol=0.02, atol=1e-7)


def test_merged_sigma_matches_monte_carlo():
    """Three-frame spot: propagated (Y, Z, omega) sigma == MC of the merge."""
    om = np.array([10.0, 10.25, 10.5])
    I = np.array([300.0, 900.0, 400.0])
    R = np.array([500.0, 500.1, 500.05])
    E = np.array([30.0, 30.01, 30.02])
    sR, sE, sI = np.array([0.03, 0.02, 0.04]), np.array([3e-3, 2e-3, 4e-3]), np.array([20, 30, 25.0])
    rho = np.array([0.2, -0.1, 0.0])
    ps = [np.array([_ps_row(1, I[k], om[k], R[k], E[k])]) for k in range(3)]
    cov = [np.array([_cov_row(sR[k], sE[k], rho[k], sI[k])]) for k in range(3)]
    mm = np.array([[7, 1, 1], [7, 2, 1], [7, 3, 1]])
    out, chk = merged_spot_sigmas(ps, cov, mm, omega_step=0.25, return_check=True)
    assert out.shape == (1, len(SIGMA_COLUMNS)) and out[0, 0] == 7
    # reconstructed merge = intensity-weighted means
    y = np.array([p[0, 3] for p in ps])
    np.testing.assert_allclose(chk[0, :3], [(I * om).sum() / I.sum(),
                                            (I * y).sum() / I.sum(),
                                            chk[0, 2]])
    rng = np.random.default_rng(1)
    n = 200000
    Ys, Zs, Os = [], [], []
    Rk = R + rng.standard_normal((n, 3)) * sR
    Ek = E + (rho * (Rk - R) / sR + np.sqrt(1 - rho ** 2) * rng.standard_normal((n, 3))) * sE
    Ik = I + rng.standard_normal((n, 3)) * sI
    e = np.deg2rad(Ek)
    Yk, Zk = Rk * np.sin(e), Rk * np.cos(e)
    S = Ik.sum(1)
    for arr, lst in ((Yk, Ys), (Zk, Zs), (np.broadcast_to(om, (n, 3)), Os)):
        lst.append((Ik * arr).sum(1) / S)
    emp = [np.std(Ys[0]), np.std(Zs[0]), np.std(Os[0])]
    np.testing.assert_allclose(out[0, [1, 2, 4]], emp, rtol=0.03)
    assert out[0, 8] == 3 and out[0, 10] == 0
    np.testing.assert_allclose(out[0, 11], 0.25 / np.sqrt(12))


def test_single_frame_spot_has_zero_omega_sigma_and_peak_sigma():
    ps = [np.array([_ps_row(5, 400.0, 3.0, 600.0, -45.0)])]
    cov = [np.array([_cov_row(0.02, 2e-3, 0.0, 15.0)])]
    out = merged_spot_sigmas(ps, cov, np.array([[1, 1, 5]]), omega_step=0.25)
    C = peak_yz_cov(np.array([600.0]), np.array([-45.0]), np.array([0.02]),
                    np.array([2e-3]), np.array([0.0]))[0]
    np.testing.assert_allclose(out[0, [1, 2]], np.sqrt(np.diag(C)))
    assert out[0, 4] == 0.0


@pytest.mark.parametrize("bad", ["singular", "missing"])
def test_unpropagatable_spot_is_nan(bad):
    ps = [np.array([_ps_row(1, 400.0, 3.0, 600.0, 10.0)]),
          np.array([_ps_row(1, 300.0, 3.25, 600.0, 10.0)])]
    cov = [np.array([_cov_row(0.02, 2e-3, 0.0, 15.0)]),
           np.array([_cov_row(np.nan, np.nan, np.nan, np.nan, mode=2)])]
    mm = np.array([[1, 1, 1], [1, 2, 1 if bad == "singular" else 99]])
    out = merged_spot_sigmas(ps, cov, mm, omega_step=0.25)
    assert np.isnan(out[0, 1]) and np.isnan(out[0, 4])


def test_csv_roundtrip_and_omega_step(tmp_path):
    ps = [np.array([_ps_row(1, 400.0, 180.0 - 0.25 * f, 600.0, 10.0)]) for f in range(5)]
    assert omega_step_from_frames(ps) == pytest.approx(-0.25)
    cov = [np.array([_cov_row(0.02, 2e-3, 0.1, 15.0)]) for _ in range(5)]
    mm = np.array([[1, 1, 1], [1, 2, 1], [2, 4, 1]])
    out = merged_spot_sigmas(ps, cov, mm, omega_step=-0.25)
    write_merged_sigma_csv(tmp_path / "s.csv", out)
    back = read_merged_sigma_csv(tmp_path / "s.csv")
    np.testing.assert_allclose(back, out, rtol=1e-6, equal_nan=True)


def test_stale_sigma_tables_removed_without_cov(tmp_path):
    """A run without input sigma must not leave an earlier run's sigma tables."""
    from midas_transforms.fit_setup.uncertainty import (
        SPOT_SIGMA_FILE, write_spot_sigmas_if_available)
    from midas_transforms.merge.uncertainty import (
        SIGMA_FILE, write_merged_sigmas_if_available)
    temp, out = tmp_path / "Temp", tmp_path
    temp.mkdir()
    (out / "MergeMap.csv").write_text("x\n")
    (out / SIGMA_FILE).write_text("old\n")
    (out / SPOT_SIGMA_FILE).write_text("old\n")
    assert write_merged_sigmas_if_available(temp, out) is None
    assert not (out / SIGMA_FILE).exists() and not (out / SPOT_SIGMA_FILE).exists()
    (out / SPOT_SIGMA_FILE).write_text("old\n")
    assert write_spot_sigmas_if_available(out, None, None) is None
    assert not (out / SPOT_SIGMA_FILE).exists()
