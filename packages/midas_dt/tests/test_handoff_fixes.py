"""Regression tests for the frame-to-map hand-off.

Each of these failed on midas-dt 0.9.0.
"""

from __future__ import annotations

import numpy as np
import pytest

from midas_dt.channels import Channel
from midas_dt.conventions import ScanKnownLimits, eta_to_horizontal
from midas_dt.geometry import DTGeometry, from_calibration, parse_legacy_params, geometry_from_legacy_params
from midas_dt.sinogram import SinogramStack, collapse_eta, empty_bins


def _geo(n=512, **kw):
    c = (n - 1) / 2.0
    base = dict(lsd_um=1.0e5, bc_y_px=c, bc_z_px=c, px_um=200.0, n_pixels_y=n,
                n_pixels_z=n, wavelength_a=0.18)
    base.update(kw)
    return DTGeometry(**base)


# ------------------------------------------------------------- coverage
def test_collapse_eta_keeps_the_scale_where_coverage_is_partial():
    v = np.full((4, 3), 5.0)
    v[2:, 1] = np.nan            # half the ring off the detector
    v[:, 2] = np.nan             # nothing at all
    total, var = collapse_eta(v, np.ones_like(v), axis=0)
    assert total[0] == 20.0 and total[1] == 20.0 and np.isnan(total[2])
    assert var[0] == 4.0 and var[1] == pytest.approx(2 * 4.0)


def test_a_flat_frame_stays_flat_to_the_detector_corner():
    pytest.importorskip("midas_integrate_v2")
    from midas_dt.reduce import FrameReducer
    ch = Channel(10, 350, r_bin=1.0, eta_bin=5.0)
    red = FrameReducer(_geo(), ch).reduce_frame(np.full((512, 512), 100.0))
    r = ch.radii()
    assert np.isnan(red.intensity[:, r > 270]).any(), "test needs partial rings"
    line = red.lineout
    covered = np.isfinite(red.intensity).any(axis=0)
    np.testing.assert_allclose(line[covered], 100.0 * ch.n_eta)
    assert np.isnan(line[~covered]).all()


# ------------------------------------------------------------- non-finite bins
def _stack(inten):
    n_b, n_w, n_t = inten.shape
    return SinogramStack(intensity=inten, variance=np.ones_like(inten),
                         omega_deg=np.linspace(0, 180, n_w, endpoint=False),
                         channel=Channel(1, 1 + n_b, r_bin=1.0, eta_bin=360),
                         bin_shape=(1, n_b),
                         limits=ScanKnownLimits(snake_corrected=False, omega_negated=False))


def test_an_empty_bin_does_not_destroy_its_neighbour():
    pytest.importorskip("midas_tomo")
    from midas_dt.recon import reconstruct
    rng = np.random.default_rng(0)
    inten = rng.random((4, 30, 32)) + 1.0
    clean = reconstruct(_stack(inten.copy()), n_cpus=1).intensity
    inten[1] = np.nan
    got = reconstruct(_stack(inten), n_cpus=1, variance_samples=2)
    assert np.isnan(got.intensity[1]).all() and np.isnan(got.variance[1]).all()
    for k in (0, 2, 3):
        assert np.isfinite(got.intensity[k]).all()
        np.testing.assert_allclose(got.intensity[k], clean[k], rtol=1e-3,
                                   atol=1e-3 * np.abs(clean[k]).max())


def test_a_partly_non_finite_bin_is_refused():
    inten = np.ones((2, 8, 16))
    inten[0, 3, 4] = np.nan
    with pytest.raises(ValueError, match="partly non-finite"):
        empty_bins(inten)


@pytest.mark.parametrize("method", ["sirt", "tv_reconstruct"])
def test_iterative_solvers_pass_empty_bins_through(method):
    pytest.importorskip("torch")
    if method == "tv_reconstruct":
        pytest.importorskip("midas_invert")
    import midas_dt.iterative as it
    rng = np.random.default_rng(0)
    inten = rng.random((3, 20, 16)) + 1.0
    inten[1] = np.nan
    kw = {"n_iter": 5} if method == "sirt" else {"steps": 5}
    out = getattr(it, method)(_stack(inten), **kw).intensity
    assert np.isnan(out[1]).all() and np.isfinite(out[[0, 2]]).all()


# ------------------------------------------------------------- geometry
def test_corrections_are_off_by_default_and_reach_the_spec_when_asked():
    pytest.importorskip("midas_integrate_v2")
    from midas_integrate_v2.binning.pixel_correction import pixel_divisor_from_spec
    assert pixel_divisor_from_spec(_geo(64).to_integration_spec(Channel(1, 20))) is None
    spec = _geo(64, solid_angle_correction=True, polarization_correction=True,
                polarization_fraction=0.95).to_integration_spec(Channel(1, 20))
    assert spec.SolidAngleCorrection == 1 and spec.PolarizationCorrection == 1
    assert spec.PolarizationFraction == 0.95
    d = pixel_divisor_from_spec(spec)
    assert d is not None and float(d.min()) < 0.999


def test_image_transform_reaches_the_spec():
    pytest.importorskip("midas_integrate_v2")
    spec = _geo(64, im_trans=(2,)).to_integration_spec(Channel(1, 20))
    assert list(spec.TransOpt) == [2] and spec.NrTransOpt == 1


def test_from_calibration_uses_the_recorded_radius_and_transform():
    class R:
        Lsd = 5.0e5; BC_y = 10.0; BC_z = 700.0; pxY = 150.0; pxZ = 150.0
        NrPixelsY = 1440; NrPixelsZ = 1440; wavelength_A = 0.18
        tx = ty = tz = 0.0; distortion = {}; residual_corr_bin_path = None
        rho_d_um = 123456.0; im_trans = (1,); seed_Lsd = 5.0e5; seed_BC_y = 12.0; seed_BC_z = 702.0
    g = from_calibration(R())
    assert g.rho_d_um == 123456.0 and g.im_trans == (1,)


def test_legacy_params_read_the_correction_keys(tmp_path):
    f = tmp_path / "ps.txt"
    f.write_text("Lsd 1000\nBC 10 10\npx 172\nNrPixelsY 20\nNrPixelsZ 20\n"
                 "Wavelength 0.1\nPolarizationCorrection 1\nPolarizationFraction 0.97\n")
    g = geometry_from_legacy_params(f)
    assert g.polarization_correction and not g.solid_angle_correction
    assert g.polarization_fraction == pytest.approx(0.97)


# ------------------------------------------------------------- azimuth
def test_eta_conventions():
    np.testing.assert_allclose(eta_to_horizontal([0.0, 90.0], "midas", caller="t"), [90.0, 180.0])
    np.testing.assert_allclose(eta_to_horizontal([10.0], "horizontal", caller="t"), [10.0])
    with pytest.warns(UserWarning, match=r"measured from \+z"):
        eta_to_horizontal([10.0], None, caller="t")
    with pytest.raises(ValueError):
        eta_to_horizontal([10.0], "diffractom", caller="t")


def test_midas_azimuth_maps_onto_the_integrator_lab_frame():
    """eta_midas = 0 is +z and +90 is -y; the horizontal frame must agree."""
    pytest.importorskip("torch")
    from midas_dt.tensor_strain import q_hat_sample_frame
    q0 = q_hat_sample_frame(1e-6, eta_to_horizontal(0.0, "midas", caller="t"), 0.0)
    q90 = q_hat_sample_frame(1e-6, eta_to_horizontal(90.0, "midas", caller="t"), 0.0)
    np.testing.assert_allclose(q0, [0, 0, 1], atol=1e-6)
    np.testing.assert_allclose(q90, [0, -1, 0], atol=1e-6)


# ------------------------------------------------------------- absorption
def _march(mu, ax, ay, step=0.25):
    """Independent line integral from each pixel back along the beam (ax, ay)."""
    from scipy.ndimage import map_coordinates
    n = mu.shape[0]
    c = (n - 1) / 2.0
    yy, xx = np.meshgrid(np.arange(n) - c, np.arange(n) - c, indexing="ij")
    out = np.zeros_like(mu)
    for k in np.arange(step, 1.5 * n, step):
        out += step * map_coordinates(mu, [yy - k * ay + c, xx - k * ax + c],
                                      order=1, mode="constant", cval=0.0)
    return out


def _blobs(n=64):
    c = (n - 1) / 2.0
    yy, xx = np.meshgrid(np.arange(n) - c, np.arange(n) - c, indexing="ij")
    g = lambda x0, y0, s: np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * s * s))
    return 0.03 * g(9, 4, 5) + 0.015 * g(-8, -11, 4), (xx ** 2 + yy ** 2) < 22 ** 2


@pytest.mark.parametrize("omega", [0.0, 30.0, 90.0, 200.0, 305.0])
def test_absorption_follows_the_projector_geometry(omega):
    """The beam in the image is the line the projector integrates along:
    t = x sin(w) + y cos(w) constant, travelling along (cos w, -sin w)."""
    pytest.importorskip("scipy")
    from midas_dt.absorption import attenuation_factors
    mu, inside = _blobs()
    th = np.deg2rad(omega)
    d = (np.cos(th), -np.sin(th))
    want = np.exp(-(_march(mu, *d) + _march(mu, -d[0], -d[1])))
    got = attenuation_factors(mu, np.array([omega]))[0]
    err = np.abs(np.log(got[inside]) - np.log(want[inside])).mean()
    assert err < 0.05 * np.abs(np.log(want[inside])).mean(), err


def test_the_two_legs_are_the_right_way_round_at_large_angle():
    pytest.importorskip("scipy")
    from midas_dt.absorption import attenuation_factors
    mu, inside = _blobs()
    omega, tt, eta = 30.0, 30.0, 60.0
    th = np.deg2rad(omega)
    t, e = np.deg2rad(tt), np.deg2rad(eta)
    lab = np.array([np.cos(t), -np.sin(t) * np.sin(e), np.sin(t) * np.cos(e)])
    R = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])   # lab -> sample
    sx, sy = R @ lab[:2]
    stretch = 1.0 / np.hypot(lab[0], lab[1])
    l_in = _march(mu, np.cos(th), -np.sin(th))
    norm = np.hypot(sx, sy)
    l_out = _march(mu, -sx / norm, -sy / norm) * stretch
    want = l_in + l_out
    got = -np.log(attenuation_factors(mu, np.array([omega]), two_theta_deg=tt, eta_deg=eta)[0])
    assert np.abs(got - want)[inside].mean() < 0.05 * want[inside].mean()


def test_mean_attenuation_matches_the_single_angle_factors():
    pytest.importorskip("scipy")
    from midas_dt.absorption import attenuation_factors, mean_attenuation
    mu, _ = _blobs(32)
    om = np.linspace(0, 360, 8, endpoint=False)
    etas = [-90.0, 0.0, 90.0, 180.0]
    got = mean_attenuation(mu, om, [20.0], eta_deg=etas)[0]
    want = np.mean([attenuation_factors(mu, om, two_theta_deg=20.0, eta_deg=e,
                                        small_angle=False) for e in etas], axis=(0, 1))
    np.testing.assert_allclose(got, want, rtol=1e-10)


def test_mu_from_transmission_shares_the_reconstruction_grid_and_scale():
    pytest.importorskip("midas_tomo")
    torch = pytest.importorskip("torch")
    from midas_dt.absorption import mu_from_transmission
    from midas_dt.direct import projection_matrix
    from midas_dt.recon import reconstruct
    n = 64
    mu, _ = _blobs(n)
    om = np.linspace(0, 180, 101, endpoint=False)
    sino = torch.sparse.mm(projection_matrix(n, om, n),
                           torch.as_tensor(mu.reshape(-1, 1))).numpy().reshape(101, n)
    got = mu_from_transmission(np.exp(-sino), om)
    ref = reconstruct(_stack(sino[None].copy()), n_cpus=1).intensity[0]
    assert got.shape == ref.shape
    assert got.max() == pytest.approx(mu.max(), rel=0.1)
