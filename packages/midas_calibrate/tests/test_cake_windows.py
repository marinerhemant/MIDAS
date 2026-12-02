"""integrate_cake(bins="windows") maps only the R bins fit extraction reads.

Every cell it fills must equal the full cake's, and fit extraction must return
the same points, for any geometry, mask or caking mode.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from midas_calibrate.estep import extract_fitted_points, integrate_cake, run_estep
from midas_calibrate.rings import build_ring_table

from test_clipped_bin_rejection import _params, _ring_image

GEOMS = {
    "centred": dict(),
    "tilted_distorted": dict(ty=0.4, tz=-0.3, p0=2e-4, p2=1.5e-4, p3=20.0),
    "bc_off_centre": dict(BC_y=150.0, BC_z=400.0),
    "narrow_width": dict(Width=300.0),
    "wide_width": dict(Width=3000.0),          # windows overlap
}


def _windows(cake, rt, p):
    px = 0.5 * (p.pxY + p.pxZ) if p.pxZ > 0 else p.pxY
    half = 0.5 * p.Width / px
    keep = np.zeros(cake.R_centers.size, dtype=bool)
    for r in rt.r_ideal_px:
        keep |= np.abs(cake.R_centers - r) <= half
    return keep


def _fits_key(fits):
    return [dataclasses.astuple(f) if dataclasses.is_dataclass(f) else tuple(vars(f).values())
            for f in fits]


@pytest.mark.parametrize("geom", sorted(GEOMS))
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("mode", ["bilinear", "floor"])
def test_window_cells_and_fits_identical(geom, masked, mode):
    p = _params(**GEOMS[geom])
    img = _ring_image(p)
    mask = None
    if masked:
        mask = (np.random.default_rng(1).random(img.shape) < 0.05).astype(np.uint8)
    rt = build_ring_table(p)
    full = integrate_cake(p, img, rt, mask=mask, cake_mode=mode)
    win = integrate_cake(p, img, rt, mask=mask, cake_mode=mode, bins="windows")
    keep = _windows(full, rt, p)
    assert keep.any()
    assert full.intensity.shape == win.intensity.shape
    assert full.R_centers.tobytes() == win.R_centers.tobytes()
    assert full.eta_centers.tobytes() == win.eta_centers.tobytes()
    assert full.intensity[keep].tobytes() == win.intensity[keep].tobytes()
    assert full.coverage[keep].tobytes() == win.coverage[keep].tobytes()
    assert (win.intensity[~keep] == 0).all() and (win.coverage[~keep] == 0).all()
    assert _fits_key(extract_fitted_points(full, rt, p)) == \
        _fits_key(extract_fitted_points(win, rt, p))


def test_run_estep_passes_bins_through():
    p = _params(ty=0.3)
    img = _ring_image(p)
    rt = build_ring_table(p)
    _, f_all = run_estep(p, img, rt)
    _, f_win = run_estep(p, img, rt, bins="windows")
    assert _fits_key(f_all) == _fits_key(f_win) and len(f_all) > 0


def test_bad_bins_value_is_rejected():
    p = _params()
    with pytest.raises(ValueError):
        integrate_cake(p, _ring_image(p), build_ring_table(p), bins="ring")
