"""The calibration -> integrator hand-off carries the whole geometry.

Up to 0.26.0 ``AutoCalibrationResult.to_integration_spec()`` set no distortion
radius, no image transform and no residual map, and no result recorded the
radius the fit had used.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("midas_integrate_v2")

from midas_calibrate_v2.compat.to_integrate import (distortion_radius_um,
                                                    spec_from_calibration_json,
                                                    spec_from_calibration_result)
from midas_calibrate_v2.pipelines.auto import AutoCalibrationResult, calibrate


def _result(**kw):
    base = dict(Lsd=5.0e5, BC_y=10.0, BC_z=700.0, tx=0.0, ty=0.3, tz=-0.2,
                pxY=150.0, pxZ=150.0, NrPixelsY=1440, NrPixelsZ=1440,
                wavelength_A=0.18, distortion={"iso_R2": 1e-4}, im_trans=(2,),
                rho_d_um=234567.0, seed_Lsd=5.0e5, seed_BC_y=14.0, seed_BC_z=702.0)
    base.update(kw)
    return AutoCalibrationResult(**base)


def test_method_and_function_build_the_same_geometry(tmp_path):
    rmap = tmp_path / "residual_corr.bin"
    rmap.write_bytes(b"\0" * 8)
    r = _result(residual_corr_bin_path=str(rmap))
    a = r.to_integration_spec(RMin=10, RMax=900, RBinSize=1.0)
    b = spec_from_calibration_result(r, RBinSize=1.0, RMin=10, RMax=900)
    for s in (a, b):
        assert s.RhoD == pytest.approx(234567.0)
        assert list(s.TransOpt) == [2] and s.NrTransOpt == 1
        assert s.ResidualCorrectionMap == str(rmap)
        assert float(s.iso_R2) == pytest.approx(1e-4)
    for f in ("Lsd", "BC_y", "BC_z", "ty", "tz", "Wavelength"):
        assert float(getattr(a, f)) == float(getattr(b, f))


def test_overrides_and_missing_map(tmp_path):
    r = _result(residual_corr_bin_path=str(tmp_path / "gone.bin"))
    with pytest.warns(UserWarning, match="does not exist"):
        s = r.to_integration_spec()
    assert s.ResidualCorrectionMap == ""
    assert r.to_integration_spec(residual_corr_map="").ResidualCorrectionMap == ""
    assert r.to_integration_spec(RhoD=1.0e5, residual_corr_map="").RhoD == 1.0e5


def test_radius_falls_back_to_the_seed_centre_then_the_refined_one():
    seeded = _result(rho_d_um=0.0)
    # farthest corner from (14, 702) on a 1440 x 1440 panel
    assert distortion_radius_um(seeded) == pytest.approx(
        np.hypot(1439 - 14.0, 1439 - 702.0) * 150.0)
    unseeded = _result(rho_d_um=0.0, seed_Lsd=0.0, seed_BC_y=0.0, seed_BC_z=0.0)
    assert distortion_radius_um(unseeded) == pytest.approx(
        np.hypot(1439 - 10.0, 1439 - 700.0) * 150.0)


def test_json_round_trip_follows_a_moved_calibration_folder(tmp_path):
    (tmp_path / "residual_corr.bin").write_bytes(b"\0" * 8)
    c = {"NrPixelsY": 1440, "NrPixelsZ": 1440, "pxY_um": 150.0, "pxZ_um": 150.0,
         "Lsd_um": 5.0e5, "BC_y_px": 10.0, "BC_z_px": 700.0, "tx_deg": 0.0,
         "ty_deg": 0.3, "tz_deg": -0.2, "wavelength_A": 0.18, "distortion": {},
         "RhoD_um": 234567.0, "im_trans": [1],
         "residual_corr_bin": "/somewhere/else/residual_corr.bin"}
    (tmp_path / "calibration.json").write_text(json.dumps(c))
    s = spec_from_calibration_json(tmp_path / "calibration.json", RBinSize=1.0)
    assert s.RhoD == pytest.approx(234567.0)
    assert list(s.TransOpt) == [1]
    assert s.ResidualCorrectionMap == str(tmp_path.resolve() / "residual_corr.bin")


def test_calibrate_records_the_radius_it_used(tmp_path):
    from test_multiphase_e2e import _simulate, _truth
    truth = _truth()
    img = _simulate(truth)
    r = calibrate(img, wavelength=truth.Wavelength, pxY=truth.pxY,
                  calibrant="CeO2", initial_BC_y=truth.BC_y,
                  initial_BC_z=truth.BC_z, initial_Lsd=truth.Lsd,
                  max_ring_radius_px=480.0, n_iter=1, output_dir=str(tmp_path),
                  build_residual_corr=False, verbose=False)
    corner = np.hypot(max(r.seed_BC_y, 1023 - r.seed_BC_y),
                      max(r.seed_BC_z, 1023 - r.seed_BC_z)) * truth.pxY
    assert r.rho_d_um == pytest.approx(corner, rel=1e-6)
    saved = json.loads((tmp_path / "calibration.json").read_text())
    assert saved["RhoD_um"] == pytest.approx(r.rho_d_um)
    assert saved["im_trans"] == []
    assert r.to_integration_spec(residual_corr_map="").RhoD == pytest.approx(r.rho_d_um)
