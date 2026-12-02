"""PDF computed tomography, from synthetic detector frames to voxel G(r).

The synthetic scan (midas_dt.pdfct.synthetic) has no absorption, detector
efficiency or realistic noise; these tests establish that the chain is
consistent and that each switch does something, not that a measurement works.
Several are negative controls: they require the answer to get WORSE when a step
is turned off, so that a switch that is silently ignored fails.
"""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("h5py")
pytest.importorskip("midas_pdf")
midas_tomo = pytest.importorskip("midas_tomo")

from midas_pdf import Composition                                      # noqa: E402

from midas_dt.h5scan import H5Scan, read_monitor                       # noqa: E402
from midas_dt.pdfct import (QBinner, QSinogram, QVolume, PDFVolume,    # noqa: E402
                            apply_absorption, cluster_voxels, difference_pdf,
                            pattern_pdf, reconstruct_volume, reference_fit,
                            reconstruct_with_absorption, reduce_pattern, roi_pdf,
                            volume_pdf)
from midas_dt.pdfct import pipeline                                    # noqa: E402
from midas_dt.pdfct.cli import main as cli_main                        # noqa: E402
from midas_dt.pdfct.config import TEMPLATE, load_config                # noqa: E402
from midas_dt.pdfct.synthetic import COMPOSITIONS, make_demo           # noqa: E402


# --------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    d = tmp_path_factory.mktemp("pdfct")
    dm = make_demo(d / "demo", n_translations=20, n_omega=32, n_pixels=160)
    cfg = load_config(dm.config_path)
    pipeline.run(cfg)
    return dm, cfg


def _truth_pattern(dm, name, q, q_step):
    u = dm.unit_intensity[name]
    return np.array([u[(dm.q_fine >= a - q_step / 2) & (dm.q_fine < a + q_step / 2)].mean()
                     for a in q])


def _intensity_error(dm, cfg, volume, name="CeO2"):
    """Shape error of a region's reconstructed pattern against the planted one."""
    m = dm.truth_labels(volume.size)[name]
    got = volume.intensity[:, m].mean(axis=1)
    want = _truth_pattern(dm, name, volume.q, cfg["reduce"]["q_step"])
    ok = np.isfinite(got) & (volume.q > 1.5)
    k = (got[ok] @ want[ok]) / (want[ok] @ want[ok])
    return float(np.sqrt(np.mean((got[ok] / (k * want[ok]) - 1.0) ** 2)))


def _variant(tmp_path, cfg, **changes):
    c = copy.deepcopy(cfg)
    for dotted, value in changes.items():
        section, key = dotted.split("__")
        c[section][key] = value
    c["output_dir"] = str(tmp_path / "variant")
    pipeline.step_reduce(c)
    pipeline.step_recon(c)
    return c, QVolume.load(tmp_path / "variant" / "volume.h5")


def _rw(a, b, r, lo=1.5, hi=8.0):
    s = (r >= lo) & (r <= hi)
    return float(np.sqrt(((a[s] - b[s]) ** 2).sum() / (b[s] ** 2).sum()))


# --------------------------------------------------------------- end to end
def test_axis_labels_and_voxel_pdfs(demo):
    dm, cfg = demo
    out = pipeline._out(cfg)
    vol = QVolume.load(out / "volume.h5")
    truth = json.loads((dm.directory / "truth.json").read_text())
    assert vol.shift == pytest.approx(truth["shift"], abs=0.15)
    res = PDFVolume.load(out / "pdf.h5")
    masks = dm.truth_labels(vol.size)
    assert (res.labels[masks["CeO2"]] == 0).all() and (res.labels[masks["Ni"]] == 1).all()
    z = np.load(out / "references.npz")
    for name, limit in (("CeO2", 0.03), ("Ni", 0.12)):
        mean = np.nanmean(res.G[:, masks[name]], axis=1)
        right = _rw(mean, z[f"G_{name}"], res.r)
        other = "Ni" if name == "CeO2" else "CeO2"
        wrong = _rw(mean, z[f"G_{other}"], res.r)          # negative control
        assert right < limit, (name, right)
        assert wrong > 0.5, (name, wrong)
        assert np.nanmedian(z[f"coef_{name}"][masks[name]]) == pytest.approx(1.0, abs=0.15)
        assert np.nanmedian(z[f"coef_{other}"][masks[name]]) < 0.1
    assert np.isnan(res.G[:, res.labels < 0]).all()
    assert (out / "labels.png").is_file() and (out / "report.json").is_file()


def test_volume_grid_is_centred_on_the_rotation_axis(demo):
    dm, cfg = demo
    vol = QVolume.load(pipeline._out(cfg) / "volume.h5")
    img = np.nan_to_num(vol.mean_image((1.5, 8.0)))
    w = np.where(img > 0.5 * np.percentile(img, 99), 1.0, 0.0)
    yy, xx = np.mgrid[0:vol.size, 0:vol.size] - vol.size // 2
    x0, y0, _ = dm.discs["CeO2"]                      # the matrix disc is on the axis
    assert (w * xx).sum() / w.sum() == pytest.approx(x0, abs=0.6)
    assert (w * yy).sum() / w.sum() == pytest.approx(y0, abs=0.6)


@pytest.mark.parametrize("change", [
    {"geometry__polarization": False},
    {"geometry__solid_angle": False},
    {"scan__snake": False},
], ids=["polarization", "solid_angle", "snake"])
def test_every_switch_changes_the_answer_for_the_worse(demo, tmp_path, change):
    dm, cfg = demo
    base = _intensity_error(dm, cfg, QVolume.load(pipeline._out(cfg) / "volume.h5"))
    _, vol = _variant(tmp_path, cfg, **change)
    assert _intensity_error(dm, cfg, vol) > 1.5 * base, (base, change)


def test_switching_the_monitor_off_puts_flux_noise_into_the_image(demo, tmp_path):
    """The flux fluctuates by +-15 % from frame to frame.  It scales every Q
    alike, so it shows up across voxels, not in the shape of a pattern."""
    dm, cfg = demo

    def scatter(vol):
        v = vol.mean_image((1.5, 8.0))[dm.truth_labels(vol.size)["CeO2"]]
        return float(v.std() / v.mean())

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    _, on = _variant(tmp_path / "a", cfg, air__files=None)
    _, off = _variant(tmp_path / "b", cfg, air__files=None, scan__monitor_path=None)
    assert scatter(off) > 1.5 * scatter(on), (scatter(on), scatter(off))


def test_air_subtraction_empties_the_rays_that_miss_the_sample(demo, tmp_path):
    """Air is checked in the sinogram.  A constant offset hardly reaches the
    voxels of a filtered back-projection (about 0.2 % here), so the image is the
    wrong place to look for it."""
    dm, cfg = demo
    on = QSinogram.load(pipeline._out(cfg) / "qsino.h5")
    _variant(tmp_path, cfg, air__files=None)
    off = QSinogram.load(tmp_path / "variant" / "qsino.h5")
    iq = int(np.argmin(np.abs(on.q - 3.0)))
    centre = on.intensity[iq].mean(axis=0).max()
    assert abs(on.intensity[iq][:, 0].mean()) < 1e-3 * centre
    assert off.intensity[iq][:, 0].mean() > 0.02 * centre
    np.testing.assert_allclose(off.intensity[iq] - on.intensity[iq],
                               off.intensity[iq][:, 0].mean(), rtol=1e-3)
    assert on.common_variance.max() >= 0 and off.common_variance.max() == 0


# --------------------------------------------------------------- reader
def test_scan_reader_monitor_and_skip(demo, tmp_path):
    dm, _ = demo
    files = sorted((dm.directory / "scan").glob("*.h5"))
    kw = dict(negate_omega=True, omega_start=0.0, omega_step=1.0,
              monitor_path="instrument/Scalers/C/IC1")
    s = H5Scan.from_files(files, skip_frames=1, **kw)
    full = H5Scan.from_files(files, **kw)
    assert s.n_frames == full.n_frames - 1
    np.testing.assert_allclose(s.omega_deg, -np.arange(1, full.n_frames))
    np.testing.assert_allclose(s.monitor(0), full.monitor(0)[1:])
    np.testing.assert_array_equal(s.frame(2, 0), full.frame(2, 1))
    assert 8000 < s.monitor(0).min() and s.monitor(0).max() < 12000   # dark removed
    with pytest.raises(TypeError):
        H5Scan.from_files(files, omega_start=0.0, omega_step=1.0)      # sense unstated
    with pytest.raises(ValueError, match="omega_start"):
        H5Scan.from_files(files, negate_omega=False)


def test_monitor_that_cannot_be_matched_is_refused(tmp_path):
    import h5py

    f = tmp_path / "a.h5"
    with h5py.File(f, "w") as fh:
        fh["exchange/data"] = np.ones((3, 4, 4))
        fh["mon"] = np.arange(5.0)                     # 5 entries, 3 frames, no DetSaveDest
        fh["ok"] = np.array([10.0, 11.0, 12.0])
    with pytest.raises(ValueError, match="does not identify"):
        read_monitor(f, "mon")
    with pytest.warns(UserWarning, match="offset is taken as zero"):
        np.testing.assert_allclose(read_monitor(f, "ok"), [10, 11, 12])
    s = H5Scan.from_files([f], negate_omega=False, omega_start=0, omega_step=1,
                          monitor_path="ok", monitor_dark=11.0, dark_path=None)
    with pytest.raises(ValueError, match="not positive"):
        s.monitor(0)


def test_one_file_per_frame_layout(tmp_path):
    import h5py

    files = []
    for t in range(2):
        row = []
        for k in range(3):
            f = tmp_path / f"t{t}_{k}.h5"
            with h5py.File(f, "w") as fh:
                fh["exchange/data"] = np.full((1, 4, 5), 10 * t + k, np.float32)
            row.append(f)
        files.append(row)
    s = H5Scan.from_files(files, negate_omega=False, omega_start=0, omega_step=1,
                          dark_path=None)
    assert (s.n_translations, s.n_frames, s.frame_shape) == (2, 3, (4, 5))
    assert s.frame(1, 2)[0, 0] == 12 and s.dark(0) is None


# --------------------------------------------------------------- binning
def _binner(dm, cfg, **changes):
    c = copy.deepcopy(cfg)
    for dotted, value in changes.items():
        section, key = dotted.split("__")
        c[section][key] = value
    return pipeline.build_binner(c)


def test_flat_signal_stays_flat_and_the_mask_is_in_raw_orientation(demo):
    dm, cfg = demo
    b = _binner(dm, cfg, geometry__polarization=False, geometry__solid_angle=False)
    i, v = b.reduce(np.full(b.raw_shape, 7.0))
    np.testing.assert_allclose(i[b.covered], 7.0)
    assert np.isnan(i[~b.covered]).all()
    import dataclasses

    spec = dataclasses.replace(b.spec, TransOpt=[2], NrTransOpt=1)          # flip rows
    mask = np.zeros(b.raw_shape, bool)
    mask[:40] = True                                   # top of the RAW frame
    bb = QBinner(spec, q_min=0.8, q_max=10.0, q_step=0.2, mask=mask)
    frame = np.where(mask, 1.0e9, 3.0)
    i, _ = bb.reduce(frame)
    np.testing.assert_allclose(i[bb.covered], 3.0)


def test_detector_efficiency_divides_by_the_sensor_response(demo):
    from midas_pdf.corrections import detector_efficiency

    dm, cfg = demo
    eff = {"material": {"Cs": 132.9, "I": 126.9}, "thickness_um": 200.0, "density_g_cm3": 4.5}
    off = _binner(dm, cfg)
    on = _binner(dm, cfg, geometry__detector_efficiency=eff)
    img = np.full(off.raw_shape, 100.0)
    a, _ = off.reduce(img)
    b, _ = on.reduce(img)
    want = detector_efficiency(off.q, wavelength_A=dm.wavelength_a, **eff).numpy()
    ok = off.covered & (off.n_pixels > 50)
    np.testing.assert_allclose((a / b)[ok], want[ok], rtol=0.01)


@pytest.mark.parametrize("model", ["poisson", "azimuthal"])
def test_sliver_check_reads_one_on_pure_counting_noise(demo, model):
    dm, cfg = demo
    b = _binner(dm, cfg, geometry__polarization=False, geometry__solid_angle=False,
                reduce__variance=model)
    img = np.random.default_rng(0).poisson(400.0, b.raw_shape).astype(float)
    got = b.sliver_check(img, sliver_deg=3.0)["robust_std"]
    assert 0.7 < got < 1.35, got
    if model == "poisson":                           # planted: variance x 4 -> half
        b.gain = 0.25
        assert b.sliver_check(img, sliver_deg=3.0)["robust_std"] == pytest.approx(got / 2, rel=1e-6)


def test_reference_pattern_is_per_monitor_count(demo):
    dm, cfg = demo
    b = pipeline.build_binner(cfg)
    f = dm.directory / "air_000000.vrx.h5"
    p = reduce_pattern(b, f, monitor_path="instrument/Scalers/C/IC1")
    raw = reduce_pattern(b, f)
    assert p.n_frames == 4 and p.monitor == pytest.approx(1.0e4, rel=0.06)
    np.testing.assert_allclose((raw.intensity / p.intensity)[b.covered], p.monitor, rtol=1e-6)


# --------------------------------------------------------------- uncertainty
def test_monte_carlo_sigma_matches_repeated_noisy_scans():
    rng = np.random.default_rng(1)
    n_q, n_w, n_t = 6, 30, 16
    om = np.arange(n_w) * 6.0
    x = np.arange(n_t) - 7.5
    clean = np.tile(2 * np.sqrt(np.clip(36 - x ** 2, 0, None)), (n_q, n_w, 1)) + 5.0
    var = np.full_like(clean, 0.04)
    common = np.full(n_q, 0.01)

    def qs(data):
        return QSinogram(q=np.arange(1.0, 1 + n_q), intensity=data, variance=var,
                         common_variance=common, omega_deg=om)

    mask = np.zeros((19, 19), bool)
    mask[7:12, 7:12] = True
    mc = reconstruct_volume(qs(clean), shift=0.5, variance_samples=60, rois={"c": mask}, n_cpus=1)
    reals = [reconstruct_volume(qs(clean + rng.normal(0, 0.2, clean.shape)
                                   + rng.normal(0, 0.1, (n_q, 1, 1))), shift=0.5,
                                rois={"c": mask}, n_cpus=1) for _ in range(60)]
    emp = np.std([r.intensity for r in reals], axis=0, ddof=1)
    ratio = np.median(mc.sigma[:, mask] / emp[:, mask])
    assert 0.8 < ratio < 1.2, ratio
    roi_emp = np.std([r.roi_mean["c"] for r in reals], axis=0, ddof=1)
    assert 0.75 < np.median(mc.roi_sigma["c"] / roi_emp) < 1.3
    # the region sigma is NOT voxel sigma / sqrt(N): voxels are correlated
    naive = mc.sigma[:, mask].mean(axis=1) / np.sqrt(mask.sum())
    assert np.median(mc.roi_sigma["c"] / naive) > 1.5


# --------------------------------------------------------------- absorption
def _march(mu, ax, ay, step=0.25):
    from scipy.ndimage import map_coordinates

    n = mu.shape[0]
    c = (n - 1) / 2.0
    yy, xx = np.mgrid[0:n, 0:n] - c
    out = np.zeros_like(mu)
    for k in np.arange(step, 1.5 * n, step):
        out += step * map_coordinates(mu, [yy - k * ay + c, xx - k * ax + c], order=1,
                                      mode="constant", cval=0.0)
    return out


@pytest.mark.parametrize("mu_voxel", [0.01, 0.08])
def test_absorption_corrections_against_an_independent_forward_model(mu_voxel):
    """Attenuated sinograms from a line march written here (not the package's),
    then both package corrections.  Truth: a uniform disc of intensity 1."""
    torch = pytest.importorskip("torch")
    from midas_dt.conventions import shift_to_axis
    from midas_dt.direct import projection_matrix

    lam = 0.18
    q = np.array([2.0, 8.0, 16.0])
    n = 24
    om = np.arange(72) * 5.0
    half = n // 2 + 1
    size = 2 * half + 1
    c = (size - 1) / 2
    yy, xx = np.mgrid[0:size, 0:size] - c
    rho = ((xx ** 2 + yy ** 2) <= 8.0 ** 2).astype(float)
    mu = mu_voxel * rho
    etas = np.arange(8) * 45.0 - 157.5
    shift = 0.5
    A = projection_matrix(size, om, n, axis_column=shift_to_axis(shift, n)).to_dense().numpy()
    A = A.reshape(om.size, n, size, size)
    sino = np.zeros((q.size, om.size, n))
    for a, w in enumerate(np.deg2rad(om)):
        t_in = np.exp(-_march(mu, np.cos(w), -np.sin(w)))
        for k, qq in enumerate(q):
            tt = 2 * np.arcsin(qq * lam / (4 * np.pi))
            att = np.zeros_like(mu)
            for eta in np.deg2rad(etas):
                lab = (np.cos(tt), -np.sin(tt) * np.sin(eta))
                sx = np.cos(w) * lab[0] + np.sin(w) * lab[1]
                sy = -np.sin(w) * lab[0] + np.cos(w) * lab[1]
                norm = np.hypot(sx, sy)
                att += np.exp(-_march(mu, -sx / norm, -sy / norm) / norm)
            weight = rho * t_in * att / etas.size
            sino[k, a] = np.tensordot(A[a], weight, axes=([1, 2], [0, 1]))

    qs = QSinogram(q=q, intensity=sino, variance=np.zeros_like(sino),
                   common_variance=np.zeros(q.size), omega_deg=om)
    inner = (xx ** 2 + yy ** 2) <= 6.0 ** 2
    err = lambda v: float(np.sqrt(np.mean((v.intensity[:, inner] - 1.0) ** 2)))  # noqa: E731
    raw = reconstruct_volume(qs, shift=shift, n_cpus=1)
    divided = apply_absorption(raw, mu, wavelength_A=lam, eta_deg=etas, n_two_theta=6)
    forward = reconstruct_with_absorption(qs, mu, wavelength_A=lam, shift=shift, eta_deg=etas,
                                          n_two_theta=6, n_iter=300)
    e_raw, e_div, e_fwd = err(raw), err(divided), err(forward)
    assert e_raw > 8 * mu_voxel, "the test needs real absorption"
    assert e_div < 0.45 * e_raw, (e_raw, e_div, e_fwd)
    assert e_fwd < 0.05, (e_raw, e_div, e_fwd)
    if mu_voxel > 0.05:                 # where dividing is visibly not enough
        assert e_fwd < 0.25 * e_div, (e_div, e_fwd)
    assert divided.meta["absorption"]["approximate"] is True
    with pytest.raises(ValueError, match="mu must be"):
        apply_absorption(raw, mu[:-1, :-1], wavelength_A=lam)
    with pytest.raises(ValueError, match="mu must be"):
        reconstruct_with_absorption(qs, mu[:-1, :-1], wavelength_A=lam)


# --------------------------------------------------------------- PDF pieces
def test_voxel_and_region_pdfs_are_the_same_chain(demo):
    dm, cfg = demo
    vol = QVolume.load(pipeline._out(cfg) / "volume.h5")
    masks = dm.truth_labels(vol.size)
    comp = Composition(COMPOSITIONS["CeO2"], number_density=12 / 5.411 ** 3)
    r = np.arange(0.5, 8.0, 0.05)
    opt = dict(wavelength_A=dm.wavelength_a, r=r, q_tail=(8.0, 12.0),
               q_range=(0.8, float(vol.q.max())))
    labels = np.where(masks["CeO2"], 0, -1)
    res = volume_pdf(vol, labels, {0: comp}, chunk=7, r_low=1.8, **opt)
    iy, ix = np.argwhere(masks["CeO2"])[3]
    one = pattern_pdf(vol.q, vol.intensity[:, iy, ix], comp, r_low=1.8, **opt)
    np.testing.assert_allclose(res.G[:, iy, ix], one.G, rtol=1e-4, atol=1e-4)
    assert res.lowr_ratio[iy, ix] == pytest.approx(one.lowr_ratio, rel=1e-4)
    with pytest.raises(KeyError, match="no composition"):
        volume_pdf(vol, np.where(masks["Ni"], 1, labels), {0: comp}, **opt)
    withroi = reconstruct_volume(QSinogram.load(pipeline._out(cfg) / "qsino.h5"),
                                 rois={"ceo2": masks["CeO2"]}, n_cpus=1)
    reg = roi_pdf(withroi, "ceo2", comp, **opt)
    want = pattern_pdf(vol.q, withroi.intensity[:, masks["CeO2"]].mean(axis=1), comp, **opt)
    np.testing.assert_allclose(reg.G, want.G, rtol=1e-4, atol=1e-4)
    with pytest.raises(KeyError, match="no region"):
        roi_pdf(vol, "ceo2", comp, **opt)


def test_warnings_for_a_q_step_too_coarse_for_the_r_range():
    q = np.arange(1.0, 20.0, 0.5)
    comp = Composition({"Ni": 1})
    with pytest.warns(UserWarning, match="pi/dQ"):
        pattern_pdf(q, np.full(q.size, 800.0), comp, wavelength_A=0.18, r=np.arange(0.5, 20.0, 0.1),
                    q_tail=(14.0, 20.0))
    with pytest.raises(ValueError, match="q_tail"):
        pattern_pdf(q, np.ones(q.size), comp, wavelength_A=0.18, r=np.arange(0.5, 4.0, 0.1),
                    q_tail=(19.0, 20.0))


def test_reference_fit_and_difference_pdf():
    r = np.arange(0.5, 10.0, 0.02)
    a = np.sin(3 * r) * np.exp(-r / 8)
    b = np.sin(4.3 * r + 1) * np.exp(-r / 5)
    G = np.stack([0.7 * a + 0.3 * b, b, np.full(r.size, np.nan)], axis=1)
    coef, rw = reference_fit(r, G, {"a": a, "b": b}, r_range=(1.0, 9.0))
    np.testing.assert_allclose(coef["a"][:2], [0.7, 0.0], atol=1e-8)
    np.testing.assert_allclose(coef["b"][:2], [0.3, 1.0], atol=1e-8)
    assert np.isnan(rw[2]) and np.nanmax(rw) < 1e-8
    d, sd, sig = difference_pdf(G[:, :2], a, sigma=np.full(r.size, 0.01),
                                reference_sigma=np.full(r.size, 0.01))
    np.testing.assert_allclose(d[:, 0], G[:, 0] - a)
    np.testing.assert_allclose(sd, np.sqrt(2) * 0.01)
    assert sig[:, 1].mean() > 0.9


def test_cluster_voxels_separates_two_shapes():
    q = np.arange(1.0, 6.0, 0.25)
    inten = np.zeros((q.size, 9, 9), np.float32)
    inten[:, 1:5, 1:8] = (2 + np.sin(q))[:, None, None]
    inten[:, 5:8, 1:8] = 5 * (2 + np.cos(2 * q))[:, None, None]       # brighter, other shape
    vol = QVolume(q=q, intensity=inten, sigma=None, shift=0.0, omega_deg=np.arange(10.0))
    mask = inten.mean(0) > 0
    labels, centres = cluster_voxels(vol, 2, mask=mask)
    assert (labels[1:5, 1:8] == 0).all() and (labels[5:8, 1:8] == 1).all()    # by size
    assert (labels[~mask] == -1).all() and centres.shape == (2, q.size)
    with pytest.raises(ValueError):
        cluster_voxels(vol, 200, mask=mask)


# --------------------------------------------------------------- config / CLI
def test_configuration_refuses_typos_and_missing_values(tmp_path):
    with pytest.raises(KeyError, match="geometry.polarisation"):
        load_config({"geometry": {"polarisation": True}})
    with pytest.raises(ValueError, match="negate_omega"):
        load_config(copy.deepcopy(TEMPLATE))
    assert cli_main(["template", str(tmp_path / "c.json")]) == 0
    assert cli_main(["template", str(tmp_path / "c.json")]) == 2        # no overwrite
    assert cli_main(["run", str(tmp_path / "c.json")]) == 2             # not filled in


def test_cli_check_and_run_needs_compositions(demo, tmp_path, capsys):
    dm, cfg = demo
    assert cli_main(["check", str(dm.config_path)]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["empty_q_bins_inside"] == 0 and rep["r_resolution_A"] < 0.4
    c = json.loads(dm.config_path.read_text())
    c["pdf"]["compositions"] = None
    path = dm.directory / "nocomp.json"
    path.write_text(json.dumps(c))
    assert cli_main(["run", str(path)]) == 2
    assert "compositions" in capsys.readouterr().err
    assert cli_main(["demo", str(dm.directory)]) == 2                   # not empty


def test_the_pixel_q_map_and_the_binning_see_one_geometry(demo):
    """A pixel-valued RhoD is rewritten by validation; both must see the result."""
    import dataclasses

    import torch

    dm, cfg = demo
    spec = pipeline.build_spec(cfg)
    # intensity corrections off: reduce() would otherwise divide the Q map by them
    spec = dataclasses.replace(spec, RhoD=96.0, iso_R2=torch.tensor(2.0e-3, dtype=torch.float64),
                               SolidAngleCorrection=0, PolarizationCorrection=0)
    with pytest.warns(Warning, match="RhoD"):
        b = QBinner(spec, q_min=0.8, q_max=10.0, q_step=0.2)
    q, _ = b._pixel_q()
    img = q.numpy()
    got, _ = b.reduce(img)
    ok = b.covered
    assert np.all(np.abs(got[ok] - b.q[ok]) <= 0.5 * b.q_step + 1e-9)
