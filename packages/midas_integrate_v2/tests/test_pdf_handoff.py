"""``integrate_to_Gr_with_variance`` and the ``midas-integrate-v2-pdf`` command.

Up to 0.9.1 the mask did not reach the G(r) path, radial bins off the detector
entered the transform as zeros, a Q_max beyond the data was filled by constant
extrapolation, and --compton / --absorption-mu-R were accepted and ignored.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from midas_integrate_v2.cli import _load_h5_frame, pdf_main
from midas_integrate_v2.pdf import integrate_to_Gr_with_variance
from midas_integrate_v2.spec import IntegrationSpec


def _spec(n=128):
    t = lambda v: torch.tensor(float(v), dtype=torch.float64)
    return IntegrationSpec(NrPixelsY=n, NrPixelsZ=n, pxY=150.0, pxZ=150.0,
                           Lsd=t(30000.0), BC_y=t(n / 2), BC_z=t(n / 2),
                           Wavelength=t(0.18), RhoD=1.0e4, RMin=2.0, RMax=120.0,
                           RBinSize=1.0, EtaBinSize=30.0)


@pytest.mark.parametrize("binning", ["hard", "polygon"])
def test_mask_reaches_the_pdf_path(binning):
    r = torch.linspace(0.5, 5.0, 50, dtype=torch.float64)
    img = torch.full((128, 128), 5.0, dtype=torch.float64)
    dirty = img.clone()
    dirty[:, 90:] = 1.0e7
    mask = np.zeros((128, 128), bool)
    mask[:, 90:] = True
    kw = dict(binning=binning, Q_min=2.0, Q_max=12.0, Q_step=0.1)
    _, clean, _ = integrate_to_Gr_with_variance(img, _spec(), r, **kw)
    _, masked, _ = integrate_to_Gr_with_variance(dirty, _spec(), r, mask=mask, **kw)
    torch.testing.assert_close(masked, clean, rtol=1e-9, atol=1e-9)


def test_q_range_is_limited_to_the_data():
    r = torch.linspace(0.5, 5.0, 50, dtype=torch.float64)
    img = torch.full((128, 128), 5.0, dtype=torch.float64)
    with pytest.warns(UserWarning, match="exceeds the measured"):
        _, far, _ = integrate_to_Gr_with_variance(img, _spec(), r, binning="hard",
                                                  Q_min=2.0, Q_max=60.0, Q_step=0.1)
    assert torch.isfinite(far).all()


@pytest.mark.parametrize("flag", [["--compton", "Ni:1"], ["--absorption-mu-R", "0.5"]])
def test_unimplemented_corrections_are_refused(flag, tmp_path, capsys):
    with pytest.raises(SystemExit):
        pdf_main([str(tmp_path / "p.txt"), str(tmp_path / "i.tif"),
                  "--out-prefix", str(tmp_path / "o"), *flag])
    assert "not implemented" in capsys.readouterr().err


def test_h5_frames_are_averaged_and_shape_checked(tmp_path):
    h5py = pytest.importorskip("h5py")
    f = tmp_path / "a.vrx.h5"
    with h5py.File(f, "w") as fh:
        fh["exchange/data"] = np.stack([np.full((4, 6), 1.0), np.full((4, 6), 3.0)])
    np.testing.assert_allclose(_load_h5_frame(f, "exchange/data", NY=6, NZ=4), 2.0)
    with pytest.raises(ValueError, match="parameters say"):
        _load_h5_frame(f, "exchange/data", NY=4, NZ=6)
    with pytest.raises(KeyError):
        _load_h5_frame(f, "exchange/nothing", NY=6, NZ=4)


# ------------------------------------------------------------- Q binning
from midas_integrate_v2.binning import (HardBinGeometry, PolygonBinGeometry,
                                        SubpixelBinGeometry, integrate_hard,
                                        integrate_hard_with_variance)
from midas_integrate_v2.binning.soft import SoftBinGeometry


def _pixel_q(n=128):
    yy, zz = np.meshgrid(np.arange(n), np.arange(n), indexing="xy")
    R = np.hypot(yy - n / 2, zz - n / 2)
    return 4 * np.pi / 0.18 * np.sin(0.5 * np.arctan(R * 150.0 / 30000.0))


@pytest.mark.parametrize("cls", [HardBinGeometry, PolygonBinGeometry,
                                 SubpixelBinGeometry, SoftBinGeometry])
def test_a_q_mode_spec_is_not_silently_binned_in_radius(cls):
    s = _spec()
    s.QMin, s.QMax, s.QBinSize = 2.0, 10.0, 0.5
    with pytest.raises(NotImplementedError, match="uniform Q"):
        cls.from_spec(s)


def test_from_spec_q_bins_on_a_uniform_q_grid():
    Q = _pixel_q()
    s = _spec()
    s.EtaBinSize = 360.0
    geom = HardBinGeometry.from_spec_q(s, 2.0, 0.5, 20)
    got = integrate_hard(torch.as_tensor(Q), geom)[0].numpy()
    for k in range(20):
        sel = (Q >= 2.0 + 0.5 * k) & (Q < 2.5 + 0.5 * k)
        assert got[k] == pytest.approx(Q[sel].mean(), rel=1e-12)
    # a spec with no radial binning at all (as a calibration hands it over)
    bare = _spec()
    bare.RMin = bare.RMax = bare.RBinSize = 0.0
    bare.EtaBinSize = 360.0
    again = HardBinGeometry.from_spec_q(bare, 2.0, 0.5, 20)
    assert torch.equal(again.flat_bin[again.valid], geom.flat_bin[geom.valid])


def test_from_spec_q_honours_mask_and_corrections():
    s = _spec()
    s.EtaBinSize = 360.0
    s.PolarizationCorrection = 1
    mask = np.zeros((128, 128), bool)
    mask[:64] = True
    geom = HardBinGeometry.from_spec_q(s, 2.0, 0.5, 20, mask=mask)
    assert geom.pixel_divisor is not None
    img = torch.where(torch.as_tensor(mask), torch.tensor(1e9, dtype=torch.float64),
                      torch.tensor(1.0, dtype=torch.float64))
    mean, sigma = integrate_hard_with_variance(img, geom)
    assert float(torch.nan_to_num(mean).max()) < 10.0
    with pytest.raises(ValueError):
        HardBinGeometry.from_spec_q(s, 2.0, 0.0, 20)
