"""-sigmaLoc copies a per-pixel sigma map from raw HDF5 into exchange/sigma.

Off by default: without -sigmaLoc the archive is built exactly as before
(no exchange/sigma), even when the raw file carries one.
"""
from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
zarr = pytest.importorskip("zarr")

PARAMS = ("FileStem scan\nStartFileNrFirstLayer 1\nPadding 6\nNrPixelsY 32\n"
          "NrPixelsZ 32\nOmegaStep 0.25\nOmegaFirstFile 0\nPx 200\nLsd 1000000\n"
          "Wavelength 0.17\nSpaceGroup 225\nLatticeConstant 3.6 3.6 3.6 90 90 90\n"
          "RingThresh 1 10\n")


def _build(tmp_path, sigma_loc=None, sigma_shape=None):
    rng = np.random.default_rng(0)
    d = rng.uniform(0, 200, (6, 32, 32)).astype(np.uint16)
    sg = rng.uniform(0.5, 3, sigma_shape or d.shape).astype(np.float32)
    with h5py.File(tmp_path / "scan_000001.h5", "w") as h:
        h["exchange/data"] = d
        h["exchange/dark"] = np.zeros((2, 32, 32), np.uint16)
        h["uq/sig"] = sg
    (tmp_path / "ps.txt").write_text(PARAMS)
    out = tmp_path / "out"
    out.mkdir()
    cmd = [sys.executable, "-m", "midas_zipper.ff_zip", "-resultFolder", str(out),
           "-paramFN", str(tmp_path / "ps.txt"),
           "-dataFN", str(tmp_path / "scan_000001.h5"), "-numPxY", "32", "-numPxZ", "32"]
    if sigma_loc:
        cmd += ["-sigmaLoc", sigma_loc]
    r = subprocess.run(cmd, capture_output=True, text=True)
    zips = list(out.glob("*.MIDAS.zip"))
    return r, (zips[0] if zips else None), d, sg


def _read(zp):
    with zarr.ZipStore(str(zp), mode="r") as st:
        g = zarr.open_group(store=st, mode="r")
        return g["exchange/data"][:], (g["exchange/sigma"][:] if "exchange/sigma" in g else None)


def test_sigma_copied_with_sigma_loc(tmp_path):
    r, zp, d, sg = _build(tmp_path, "uq/sig")
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-800:]
    data, sig = _read(zp)
    np.testing.assert_array_equal(data, d)
    np.testing.assert_array_equal(sig, sg)


def test_no_sigma_without_sigma_loc(tmp_path):
    r, zp, d, _ = _build(tmp_path)
    assert r.returncode == 0
    data, sig = _read(zp)
    np.testing.assert_array_equal(data, d)
    assert sig is None


def test_sigma_shape_mismatch_fails(tmp_path):
    r, zp, _, _ = _build(tmp_path, "uq/sig", sigma_shape=(5, 32, 32))
    assert zp is None or r.returncode != 0 or "FATAL" in r.stdout
