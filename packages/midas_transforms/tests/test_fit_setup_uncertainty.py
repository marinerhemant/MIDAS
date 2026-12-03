"""px -> lab Jacobian used for input-sigma propagation (SpotsSigma.csv)."""
from __future__ import annotations

import numpy as np
import pytest

from midas_transforms.fit_setup.uncertainty import (
    lab_jacobian,
    omega_correction_partials,
    spot_lab_sigmas,
)
from midas_transforms.params import ZarrParams


def _zp(wedge=0.0, tgap=0.0):
    zp = ZarrParams()
    zp.Lsd, zp.YCen, zp.ZCen = 800000.0, 1030.0, 990.0
    zp.tx, zp.ty, zp.tz = 0.2, -0.28, 0.03
    zp.p0, zp.p1, zp.p2, zp.p3 = -2e-5, -1e-4, -7e-4, -0.64
    zp.PixelSize, zp.RhoD, zp.MaxRingRad = 200.0, 204800.0, 204800.0
    zp.Wedge, zp.Wavelength = wedge, 0.173
    zp.tGap, zp.tInt, zp.OmegaStep, zp.NrPixels = tgap, 0.3, -0.25, 2048
    return zp


@pytest.mark.parametrize("wedge", [0.0, 0.05])
def test_jacobian_matches_finite_difference(wedge):
    zp = _zp(wedge=wedge)
    rng = np.random.default_rng(0)
    Y = rng.uniform(300, 1800, 20)
    Z = rng.uniform(300, 1800, 20)
    O = rng.uniform(-170, 170, 20)
    f0, J = lab_jacobian(Y, Z, O, zp)
    h = 1e-4
    for j, (dy, dz, do) in enumerate(((h, 0, 0), (0, h, 0), (0, 0, h))):
        fp, _ = lab_jacobian(Y + dy, Z + dz, O + do, zp)
        fm, _ = lab_jacobian(Y - dy, Z - dz, O - do, zp)
        np.testing.assert_allclose(J[:, :, j], (fp - fm) / (2 * h), rtol=1e-5, atol=1e-6)


def test_omega_timing_partials_match_finite_difference():
    zp = _zp(tgap=0.15)
    Z = np.array([200.0, 1500.0])
    Y = np.array([500.0, 900.0])
    f = 0.15 / 0.45 * -0.25
    corr = lambda z: f * (1 - np.abs(2 * z - 2048) / 2048)
    _, dZ = omega_correction_partials(Y, Z, zp)
    h = 1e-3
    # OmegaIni = Omega - corr(Z)  ->  dOmegaIni/dZ = -corr'(Z)
    np.testing.assert_allclose(dZ, -(corr(Z + h) - corr(Z - h)) / (2 * h), rtol=1e-6)


def test_spot_lab_sigmas_propagates_and_checks_forward():
    zp = _zp()
    Y = np.array([700.0, 1400.0])
    Z = np.array([900.0, 1200.0])
    O = np.array([10.0, -50.0])
    fwd, J = lab_jacobian(Y, Z, O, zp)
    extra = np.zeros((2, 20))
    extra[:, 0], extra[:, 1], extra[:, 2] = fwd[:, 0], fwd[:, 1], fwd[:, 2]
    extra[:, 4] = [1, 2]
    extra[:, 8], extra[:, 11], extra[:, 12] = O, Y, Z
    extra[:, 18] = [11, 12]
    merged = np.array([[11, 0.02, 0.03, 0.1, 1e-3, 0, 0, 5, 2, 10, 0, 0.07],
                       [12, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 1, 3, 2, 0.07]])
    out = spot_lab_sigmas(extra, merged, zp)
    s = np.array([0.02, 0.03, 1e-3])
    R = np.array([[1, 0.1, 0], [0.1, 1, 0], [0, 0, 1]])
    C = J[0] @ (np.outer(s, s) * R) @ J[0].T
    np.testing.assert_allclose(out[0, [2, 3, 5]], np.sqrt(np.diag(C)), rtol=1e-10)
    assert out[0, 1] == 11 and np.isnan(out[1, 2])
    # with an omega timing correction the chain picks up dOmegaIni/dZ
    zt = _zp(tgap=0.15)
    _, dZ = omega_correction_partials(Y, Z, zt)
    fwd_t, J_t = lab_jacobian(Y, Z, O, zt)
    ex_t = extra.copy()
    ex_t[:, 0], ex_t[:, 1] = fwd_t[:, 0], fwd_t[:, 1]
    out_t = spot_lab_sigmas(ex_t, merged, zt)
    A = np.eye(3); A[2, 1] = dZ[0]
    Ct = (J_t[0] @ A) @ (np.outer(s, s) * R) @ (J_t[0] @ A).T
    np.testing.assert_allclose(out_t[0, [2, 3, 5]], np.sqrt(np.diag(Ct)), rtol=1e-10)
    extra[0, 0] += 1.0                                   # corrupt forward check
    with pytest.raises(RuntimeError, match="geometry mismatch"):
        spot_lab_sigmas(extra, merged, zp)
