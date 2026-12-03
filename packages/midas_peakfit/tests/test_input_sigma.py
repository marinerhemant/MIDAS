"""Per-pixel input uncertainty -> fitted-peak covariance (AllPeaks_PS_cov.bin).

Covers the math (sandwich covariance against a Monte Carlo, the uniform-sigma
identity, the shape-fixed mask), the sigma-map geometry, and the end-to-end
wiring: an archive with ``exchange/sigma`` (or an ``abs_error_bound``
attribute) writes the sidecar and leaves the fitted peaks bit-identical.
"""
from __future__ import annotations

import multiprocessing
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
import zarr

from midas_peakfit.compat.reference_decoder import read_ps
from midas_peakfit.lm import LMConfig, lm_solve
from midas_peakfit.model import forward_pseudo_voigt
from midas_peakfit.orchestrator import run
from midas_peakfit.preprocess import correct_frame, correct_sigma_frame
from midas_peakfit.uncertainty import (
    COV_MODE_FULL,
    N_COV_COLS,
    input_sigma_covariance,
    shape_fixed_free_mask,
)

torch.set_default_dtype(torch.float64)


def _grid():
    r = np.arange(-6, 7, dtype=float) + 500.0
    e = np.arange(-6, 7, dtype=float) * 0.05 + 30.0
    RR, EE = np.meshgrid(r, e, indexing="ij")
    return RR.ravel(), EE.ravel()


X_TRUE = np.array([5.0, 300.0, 500.0, 30.0, 0.4, 1.3, 1.1, 0.06, 0.05])
LO = np.array([-50, 1, 498, 29.8, 0, 0.2, 0.2, 0.005, 0.005])
HI = np.array([100, 1500, 502, 30.2, 1, 5, 5, 0.3, 0.3])


def _clean(Rs, Etas):
    return forward_pseudo_voigt(torch.as_tensor(X_TRUE)[None], torch.as_tensor(Rs)[None],
                                torch.as_tensor(Etas)[None], 1)[0].numpy()


def test_sandwich_matches_monte_carlo_single_peak():
    """Predicted sigma(R), sigma(Eta) match refit scatter under known noise."""
    rng = np.random.default_rng(0)
    Rs, Etas = _grid()
    clean = _clean(Rs, Etas)
    sd = 2.0 + 0.5 * np.sqrt(clean)                     # heteroscedastic
    n = 300
    z = clean + rng.standard_normal((n, clean.size)) * sd
    T = lambda a: torch.as_tensor(np.broadcast_to(a, (n,) + a.shape).copy())
    x0 = T(X_TRUE) + torch.as_tensor(0.02 * (HI - LO) * rng.standard_normal((n, 9)))
    x0 = torch.minimum(torch.maximum(x0, T(LO) + 1e-6), T(HI) - 1e-6)
    xf, _, rc, _ = lm_solve(x0, T(LO), T(HI), torch.as_tensor(z), T(Rs), T(Etas),
                            torch.ones(n, clean.size), 1, config=LMConfig(max_iter=300))
    ok = (rc == 0).numpy()
    assert ok.mean() > 0.9
    cov, sii, chi2 = input_sigma_covariance(
        torch.as_tensor(X_TRUE)[None], torch.as_tensor(clean)[None],
        torch.as_tensor(Rs)[None], torch.as_tensor(Etas)[None],
        torch.ones(1, clean.size), torch.as_tensor(sd ** 2)[None], 1)
    pred = np.sqrt(np.diag(cov[0].numpy()))
    xf = xf.numpy()[ok]
    for idx in (2, 3):                                  # R, Eta
        v = xf[:, idx]
        rob = 1.4826 * np.median(np.abs(v - np.median(v)))
        assert 0.8 < rob / pred[idx] < 1.25, (idx, rob, pred[idx])
    # noiseless residual -> chi2 ~ 0
    assert float(chi2[0]) < 1e-12


def test_uniform_sigma_equals_weighted_ls_covariance():
    Rs, Etas = _grid()
    clean = _clean(Rs, Etas)
    s2 = 4.0
    args = (torch.as_tensor(X_TRUE)[None], torch.as_tensor(clean)[None],
            torch.as_tensor(Rs)[None], torch.as_tensor(Etas)[None],
            torch.ones(1, clean.size))
    cov, _, _ = input_sigma_covariance(*args, torch.full((1, clean.size), s2), 1)
    from midas_peakfit.uncertainty import _model_jacobian_x
    J = _model_jacobian_x(args[0], args[2], args[3], 1)[0]
    ref = s2 * torch.linalg.inv(J.T @ J)
    c, r = cov[0].numpy(), ref.numpy()
    # ill-conditioned (Imax / widths / Mu correlate); compare in the
    # correlation-normalised frame plus the diagonal
    np.testing.assert_allclose(np.diag(c), np.diag(r), rtol=1e-4)
    d = np.sqrt(np.diag(r))
    np.testing.assert_allclose(c / np.outer(d, d), r / np.outer(d, d), atol=1e-4)


def test_free_mask_zeroes_fixed_parameters():
    Rs, Etas = _grid()
    clean = _clean(Rs, Etas)
    fm = torch.as_tensor(shape_fixed_free_mask(1))[None]
    cov, _, _ = input_sigma_covariance(
        torch.as_tensor(X_TRUE)[None], torch.as_tensor(clean)[None],
        torch.as_tensor(Rs)[None], torch.as_tensor(Etas)[None],
        torch.ones(1, clean.size), torch.full((1, clean.size), 4.0), 1, free_mask=fm)
    c = cov[0].numpy()
    fixed = ~fm[0].numpy()
    assert np.all(c[fixed] == 0) and np.all(c[:, fixed] == 0)
    assert np.all(np.diag(c)[~fixed] > 0)
    # holding the shape fixed can only tighten the centroid sigma
    full, _, _ = input_sigma_covariance(
        torch.as_tensor(X_TRUE)[None], torch.as_tensor(clean)[None],
        torch.as_tensor(Rs)[None], torch.as_tensor(Etas)[None],
        torch.ones(1, clean.size), torch.full((1, clean.size), 4.0), 1)
    assert c[2, 2] <= full[0, 2, 2].item() + 1e-15


@pytest.mark.parametrize("trans", [[0], [1], [2], [3], [1, 2]])
def test_sigma_frame_follows_intensity_geometry(trans):
    """correct_sigma_frame == correct_frame applied to the sigma map with no
    dark (the correction is linear), squared."""
    rng = np.random.default_rng(1)
    ny, nz = 40, 32
    sig = rng.uniform(0.5, 3.0, (nz, ny))
    n = max(ny, nz)
    flood = rng.uniform(0.8, 1.2, (n, n))
    good = (rng.uniform(size=(n, n)) > 0.1).astype(float)
    kw = dict(NrPixels=n, NrPixelsY=ny, NrPixelsZ=nz, transform_options=trans,
              flood=flood, good_coords=good, bc=1.3)
    ref = correct_frame(sig, dark=np.zeros((n, n)), bad_px_intensity=0.0,
                        make_map=0, **kw)
    np.testing.assert_allclose(correct_sigma_frame(sig, **kw), ref ** 2, rtol=1e-12)


# ── end-to-end wiring ──────────────────────────────────────────────────────

def _copy_with_sigma(src: Path, dst: Path, *, array=True, eb=5.0, shape=None):
    shutil.copy(src, dst)
    with zarr.ZipStore(str(dst), mode="a") as store:
        root = zarr.open_group(store=store, mode="a")
        data = root["exchange/data"]
        if array:
            shp = shape or data.shape
            sig = np.full(shp, eb / np.sqrt(3.0), dtype=np.float32)
            root.create_dataset("exchange/sigma", data=sig, chunks=(1,) + shp[1:])
            root["exchange/sigma"].attrs["uq_model"] = "test_uniform"
        else:
            data.attrs["abs_error_bound"] = eb
    return dst


def _run(zip_path: Path, out: Path, **kw):
    out.mkdir(parents=True, exist_ok=True)
    return run(str(zip_path), block_nr=0, n_blocks=1, num_procs=2,
               result_folder_cli=str(out), device="cpu", dtype="float64",
               producer=kw.pop("producer", "thread"), **kw)


def _read_cov(path: Path):
    b = path.read_bytes()
    n = np.frombuffer(b, np.int32, 1, 0)[0]
    npk = np.frombuffer(b, np.int32, n, 4)
    offs = np.frombuffer(b, np.int64, n, 4 + 4 * n)
    return [np.frombuffer(b, np.float64, int(npk[f]) * N_COV_COLS, int(offs[f]))
            .reshape(-1, N_COV_COLS) for f in range(n)]


@pytest.mark.parametrize("array", [True, False], ids=["sigma_array", "eb_attr"])
def test_archive_sigma_writes_cov_and_keeps_fit(synthetic_zarr, tmp_path, array):
    base = _run(synthetic_zarr, tmp_path / "base")
    assert not (tmp_path / "base" / "Temp" / "AllPeaks_PS_cov.bin").exists()
    zs = _copy_with_sigma(synthetic_zarr, tmp_path / "s.MIDAS.zip", array=array)
    s = _run(zs, tmp_path / "sig", input_sigma="on")
    assert Path(s["ps_path"]).read_bytes() == Path(base["ps_path"]).read_bytes()
    cov = _read_cov(tmp_path / "sig" / "Temp" / "AllPeaks_PS_cov.bin")
    ps = read_ps(s["ps_path"])
    assert [len(c) for c in cov] == list(ps.n_peaks)
    allc = np.vstack([c for c in cov if len(c)])
    assert np.all(allc[:, 8] == COV_MODE_FULL)           # big synthetic peaks
    assert np.all(np.isfinite(allc[:, :6])) and np.all(allc[:, 0] > 0)
    assert np.all(np.abs(allc[:, 2]) <= 1.0)


def test_default_is_off_and_ignores_archive_sigma(synthetic_zarr, tmp_path):
    """Legacy routine by default: an archive WITH a sigma gives the same PS
    bytes and no cov file unless propagation is asked for."""
    base = _run(synthetic_zarr, tmp_path / "base")
    zs = _copy_with_sigma(synthetic_zarr, tmp_path / "s.MIDAS.zip")
    d = _run(zs, tmp_path / "default")
    o = _run(zs, tmp_path / "off", input_sigma="off")
    for r, name in ((d, "default"), (o, "off")):
        assert not (tmp_path / name / "Temp" / "AllPeaks_PS_cov.bin").exists()
        assert Path(r["ps_path"]).read_bytes() == Path(base["ps_path"]).read_bytes()


def test_on_without_sigma_raises_auto_runs_without(synthetic_zarr, tmp_path):
    with pytest.raises(ValueError, match="no sigma was found"):
        _run(synthetic_zarr, tmp_path / "on", input_sigma="on")
    _run(synthetic_zarr, tmp_path / "auto", input_sigma="auto")
    assert not (tmp_path / "auto" / "Temp" / "AllPeaks_PS_cov.bin").exists()


def test_sigma_source_given_while_off_raises(synthetic_zarr, tmp_path):
    with pytest.raises(ValueError, match="input_sigma is 'off'"):
        _run(synthetic_zarr, tmp_path / "x", abs_error_bound=5.0)


def _data_shape(zip_path):
    with zarr.ZipStore(str(zip_path), mode="r") as store:
        return tuple(zarr.open_group(store=store, mode="r")["exchange/data"].shape)


@pytest.mark.parametrize("fmt", ["npy", "npz", "npz_named", "h5", "h5_named",
                                 "archive_named", "eb_arg", "const_arg"])
def test_external_sigma_sources_match_archive_sigma(synthetic_zarr, tmp_path, fmt):
    """Every way of supplying the same sigma gives the same covariance file."""
    eb = 5.0
    ref_zip = _copy_with_sigma(synthetic_zarr, tmp_path / "ref.MIDAS.zip", eb=eb)
    _run(ref_zip, tmp_path / "ref", input_sigma="on")
    ref = (tmp_path / "ref" / "Temp" / "AllPeaks_PS_cov.bin").read_bytes()

    shp = _data_shape(synthetic_zarr)
    sig = np.full(shp, eb / np.sqrt(3.0), dtype=np.float32)
    data_zip, kw = synthetic_zarr, {}
    if fmt == "npy":
        f = tmp_path / "s.npy"; np.save(f, sig); kw = dict(sigma_file=str(f))
    elif fmt == "npz":
        f = tmp_path / "s.npz"; np.savez(f, anything=sig); kw = dict(sigma_file=str(f))
    elif fmt == "npz_named":
        f = tmp_path / "s.npz"; np.savez(f, a=sig, b=sig * 9)
        kw = dict(sigma_file=str(f), sigma_dataset="a")
    elif fmt in ("h5", "h5_named"):
        import h5py
        f = tmp_path / "s.h5"
        ds = "exchange/sigma" if fmt == "h5" else "entry/my_sigma"
        with h5py.File(f, "w") as h:
            h.create_dataset(ds, data=sig)
        kw = dict(sigma_file=str(f)) if fmt == "h5" else dict(sigma_file=str(f), sigma_dataset=ds)
    elif fmt == "archive_named":
        data_zip = tmp_path / "n.MIDAS.zip"
        shutil.copy(synthetic_zarr, data_zip)
        with zarr.ZipStore(str(data_zip), mode="a") as store:
            zarr.open_group(store=store, mode="a").create_dataset(
                "uq/pixel_sigma", data=sig, chunks=(1,) + shp[1:])
        kw = dict(sigma_dataset="uq/pixel_sigma")
    elif fmt == "eb_arg":
        kw = dict(abs_error_bound=eb)
    elif fmt == "const_arg":
        kw = dict(sigma_const=eb / np.sqrt(3.0))
    _run(data_zip, tmp_path / fmt, input_sigma="on", **kw)
    got = (tmp_path / fmt / "Temp" / "AllPeaks_PS_cov.bin").read_bytes()
    if fmt in ("eb_arg", "const_arg"):
        # float64 eb/sqrt(3) vs the float32-rounded map: equal to ~1e-7
        ca = np.vstack([c for c in _read_cov(tmp_path / "ref" / "Temp" / "AllPeaks_PS_cov.bin") if len(c)])
        cb = np.vstack([c for c in _read_cov(tmp_path / fmt / "Temp" / "AllPeaks_PS_cov.bin") if len(c)])
        np.testing.assert_allclose(cb, ca, rtol=1e-6)
    else:
        assert got == ref


@pytest.mark.parametrize("bad", ["2d_npy", "wrong_frames_h5", "tif", "missing_key"])
def test_external_sigma_rejects_bad_input(synthetic_zarr, tmp_path, bad):
    shp = _data_shape(synthetic_zarr)
    if bad == "2d_npy":
        f = tmp_path / "s.npy"; np.save(f, np.ones(shp[1:], np.float32))
        kw, err = dict(sigma_file=str(f)), ValueError
    elif bad == "wrong_frames_h5":
        import h5py
        f = tmp_path / "s.h5"
        with h5py.File(f, "w") as h:
            h.create_dataset("exchange/sigma", data=np.ones((shp[0] + 1,) + shp[1:], np.float32))
        kw, err = dict(sigma_file=str(f)), ValueError
    elif bad == "tif":
        f = tmp_path / "s.tif"; f.write_bytes(b"x")
        kw, err = dict(sigma_file=str(f)), ValueError
    else:
        import h5py
        f = tmp_path / "s.h5"
        with h5py.File(f, "w") as h:
            h.create_dataset("other", data=np.ones(shp, np.float32))
        kw, err = dict(sigma_file=str(f)), KeyError
    with pytest.raises(err):
        _run(synthetic_zarr, tmp_path / "x", input_sigma="on", **kw)


def test_rerun_without_sigma_removes_stale_cov(synthetic_zarr, tmp_path):
    zs = _copy_with_sigma(synthetic_zarr, tmp_path / "s.MIDAS.zip")
    out = tmp_path / "same"
    _run(zs, out, input_sigma="on")
    assert (out / "Temp" / "AllPeaks_PS_cov.bin").exists()
    _run(zs, out)                                   # default: off
    assert not (out / "Temp" / "AllPeaks_PS_cov.bin").exists()


def test_sigma_scales_linearly(synthetic_zarr, tmp_path):
    a = _copy_with_sigma(synthetic_zarr, tmp_path / "a.MIDAS.zip", eb=2.0)
    b = _copy_with_sigma(synthetic_zarr, tmp_path / "b.MIDAS.zip", eb=8.0)
    _run(a, tmp_path / "a", input_sigma="on")
    _run(b, tmp_path / "b", input_sigma="on")
    ca = np.vstack([c for c in _read_cov(tmp_path / "a" / "Temp" / "AllPeaks_PS_cov.bin") if len(c)])
    cb = np.vstack([c for c in _read_cov(tmp_path / "b" / "Temp" / "AllPeaks_PS_cov.bin") if len(c)])
    # R, Eta, Imax, BG sigmas are exactly linear in the input sigma; the
    # IntegratedIntensity sigma is not (its step smoothing scales with sigma)
    np.testing.assert_allclose(cb[:, [0, 1, 3, 5]], 4.0 * ca[:, [0, 1, 3, 5]],
                               rtol=1e-6)
    assert np.all(cb[:, 4] >= 4.0 * ca[:, 4] * (1 - 1e-9))


def test_sigma_shape_mismatch_raises(synthetic_zarr, tmp_path):
    zs = _copy_with_sigma(synthetic_zarr, tmp_path / "s.MIDAS.zip", shape=(3, 128, 128))
    with pytest.raises(ValueError, match="must match exchange/data"):
        _run(zs, tmp_path / "x", input_sigma="on")


@pytest.mark.skipif(multiprocessing.get_start_method() != "fork",
                    reason="process producer needs the fork start method")
def test_process_producer_matches_thread(synthetic_zarr, tmp_path):
    zs = _copy_with_sigma(synthetic_zarr, tmp_path / "s.MIDAS.zip")
    _run(zs, tmp_path / "t", producer="thread", input_sigma="on")
    _run(zs, tmp_path / "p", producer="process", input_sigma="on")
    assert ((tmp_path / "t" / "Temp" / "AllPeaks_PS_cov.bin").read_bytes()
            == (tmp_path / "p" / "Temp" / "AllPeaks_PS_cov.bin").read_bytes())


def test_tiny_region_gets_mc_sigma():
    """A 3-pixel single-peak region is too small for a fit covariance; it gets
    the empirical (mode 3) sigma, reproducibly."""
    from midas_peakfit.connected import Region
    from midas_peakfit.fit import fit_regions
    from midas_peakfit.seeds import attach_pixel_variance, seed_region
    from midas_peakfit.uncertainty import COV_MODE_MC

    img = np.zeros((64, 64))
    img[30, 30], img[30, 31], img[31, 30] = 400.0, 250.0, 180.0
    rows, cols = np.nonzero(img)
    reg = Region(id=0, pixel_rows=rows.astype(np.int32), pixel_cols=cols.astype(np.int32),
                 intensities=img[rows, cols], threshold=60.0, raw_sum=float(img.sum()))
    var = np.full_like(img, 25.0)

    def once():
        sr = seed_region(reg, img, mask=np.zeros((0, 0), np.int8), Ycen=10.0, Zcen=10.0,
                         int_sat=1e9, max_n_peaks=5, panels=[])
        attach_pixel_variance(sr, var)
        out, _ = fit_regions([sr], omega=0.0, Ycen=10.0, Zcen=10.0, do_peak_fit=1,
                             local_maxima_only=0, device=torch.device("cpu"),
                             dtype=torch.float64)
        return out[0].rows_cov

    a, b = once(), once()
    assert a.shape[1] == N_COV_COLS
    assert np.all(a[:, 8] == COV_MODE_MC)
    assert np.all(a[:, 0] > 0) and np.all(np.isfinite(a[:, :5]))
    np.testing.assert_array_equal(a, b)
