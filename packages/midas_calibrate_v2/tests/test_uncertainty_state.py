"""Regression coverage for best-state rollback and matched uncertainty data."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from midas_calibrate_v2.parameters import CalibrationSpec, Parameter
from midas_calibrate_v2.pipelines import single
from midas_calibrate_v2.inference.calibration_uncertainty import calibration_uncertainty

DT = torch.float64


@pytest.mark.parametrize("tie", [False, True])
def test_best_return_restores_spec_and_optimized_observations(monkeypatch, tie):
    """Force later moving windows past a selected earlier geometry."""
    from midas_calibrate_v2.forward import sanity
    monkeypatch.setattr(sanity, "resolve_v1_rho_d_um", lambda *a, **k: (100., "test"))
    spec = CalibrationSpec()
    for name, value in dict(Lsd=10., BC_y=0., BC_z=0., ty=0., tz=0.).items():
        spec.add(Parameter(name, value, refined=name == "Lsd",
                           bounds=(9., 11.) if name == "Lsd" else None))
    frames = []
    def estep(*args, **kwargs):
        marker = len(frames) + 1
        fd = SimpleNamespace(Y_pix=torch.full((6,), float(marker), dtype=DT),
                             Z_pix=torch.zeros(6, dtype=DT),
                             ring_two_theta_deg=torch.ones(6, dtype=DT),
                             rho_d=None, weights=None, ring_idx=None, panel_idx=None)
        frames.append(fd)
        return fd
    steps = []
    def optimize(s, residual, **kwargs):
        value = [10.2, 11.1, 12.0][len(steps)]
        assert s.get("Lsd").bounds[0] < value < s.get("Lsd").bounds[1]
        steps.append(value)
        u = {n: torch.tensor(p.init, dtype=DT) for n, p in s.parameters.items()}
        u["Lsd"] = torch.tensor(value, dtype=DT)
        return u, 1., 0
    def score(y, z, theta, u, **kwargs):
        r = torch.ones_like(y) * (2. if tie else y[0]) * 1e-4
        return r, r
    monkeypatch.setattr(single, "run_estep_v1", estep)
    monkeypatch.setattr(single, "lm_minimise", optimize)
    monkeypatch.setattr(single, "pseudo_strain_residual_both", score)
    v1 = SimpleNamespace(validate=lambda: None, Lsd=10., BC_y=0., BC_z=0., ty=0., tz=0.)
    result = single.autocalibrate(v1, np.zeros((2, 2)), spec=spec,
                                  n_iter=3, build_residual_corr=False, verbose=False)
    index = 1 if tie else 0
    value = steps[index]
    assert float(result.unpacked["Lsd"]) == value
    assert result.spec.get("Lsd").init == value
    assert result.spec.get("Lsd").bounds == pytest.approx((value-1, value+1))
    assert result.uncertainty_fits is frames[2*index]
    assert result.fits_final is frames[2*index+1]
    # The statistical calculation must see the window used by that M-step,
    # not the window recentered for a subsequent attempted iteration.
    center = 10. if index == 0 else steps[index-1]
    assert result.uncertainty_spec.get("Lsd").bounds == pytest.approx((center-1, center+1))


def _linear_case(monkeypatch, *, vector=False, duplicate=False, n=9):
    import midas_calibrate_v2.inference.calibration_uncertainty as module
    t = torch.linspace(-1., 1., n, dtype=DT)
    columns = [torch.ones_like(t), t]
    if vector:
        columns.append(torch.ones_like(t) if duplicate else t*t)
    design = torch.stack(columns, dim=1)
    y = torch.sin(t*5.)*.03 + design @ torch.arange(1, len(columns)+1, dtype=DT)
    beta = torch.linalg.lstsq(design, y).solution
    spec = CalibrationSpec()
    if vector:
        spec.add(Parameter("a", torch.zeros(2, dtype=DT), refined=True, bounds=(-10., 10.)))
        spec.add(Parameter("b", 0., refined=True, bounds=(-10., 10.)))
        u = {"a": beta[:2], "b": beta[2]}
    else:
        for name in ["a", "b"]: spec.add(Parameter(name, 0., refined=True, bounds=(-10., 10.)))
        u = dict(zip(["a", "b"], beta))
    def residual(yy, zz, theta, unp, **kwargs):
        values = torch.cat([unp[k].reshape(-1) for k in ["a", "b"]])
        return design @ values - yy
    monkeypatch.setattr(module, "pseudo_strain_residual", residual)
    fd = SimpleNamespace(Y_pix=y, Z_pix=None, ring_two_theta_deg=None,
                         rho_d=None, weights=None, panel_idx=None, ring_idx=None)
    # Deliberately different quality observations: using these would change
    # both stationarity and variance, as on the real LaB6 failures.
    quality = SimpleNamespace(Y_pix=y+3.)
    return SimpleNamespace(uncertainty_spec=spec, uncertainty_fits=fd,
                           fits_final=quality, unpacked=u), design, y, beta


@pytest.mark.parametrize("vector", [False, True])
def test_covariance_matches_analytic_least_squares_and_counts_dimensions(monkeypatch, vector):
    result, design, y, beta = _linear_case(monkeypatch, vector=vector)
    out = calibration_uncertainty(result)
    p = design.shape[1]
    variance = float(((design @ beta - y)**2).sum())/(len(y)-p)
    expected = variance * torch.linalg.inv(design.T @ design)
    assert out.valid, (out.status, out.metrics)
    assert out.fits is result.uncertainty_fits
    assert out.metrics["dof"] == len(y)-p
    assert out.metrics["n_free_dimensions"] == p
    assert out.metrics["stationarity_score"] < 1e-8
    torch.testing.assert_close(out.laplace.cov, expected, rtol=1e-6, atol=1e-10)


def test_nonstationary_positive_covariance_is_not_certified(monkeypatch):
    result, *_ = _linear_case(monkeypatch)
    result.unpacked["a"] = result.unpacked["a"] + .2
    out = calibration_uncertainty(result)
    assert out.matrix_valid
    assert not out.valid and out.status == "nonstationary"


def test_true_optimization_boundary_is_reported(monkeypatch):
    result, *_ = _linear_case(monkeypatch)
    result.unpacked["a"] = torch.tensor(10., dtype=DT)
    out = calibration_uncertainty(result)
    assert not out.valid and out.status == "at_optimization_bounds"
    assert out.at_bounds == ["a"]


def test_outside_bounds_is_rejected_instead_of_clamped(monkeypatch):
    result, *_ = _linear_case(monkeypatch)
    result.unpacked["a"] = torch.tensor(11., dtype=DT)
    with pytest.raises(ValueError, match="outside its M-step bounds"):
        calibration_uncertainty(result)


def test_rank_deficiency_is_not_hidden_by_regularization(monkeypatch):
    result, *_ = _linear_case(monkeypatch, vector=True, duplicate=True)
    out = calibration_uncertainty(result)
    assert not out.valid and out.status == "rank_deficient"


def test_missing_optimized_observations_does_not_fall_back_to_scored_set(monkeypatch):
    result, *_ = _linear_case(monkeypatch)
    result.uncertainty_fits = None
    with pytest.raises(ValueError, match="fits_final must not be substituted"):
        calibration_uncertainty(result)


def test_nonpositive_actual_dof_is_not_floored(monkeypatch):
    result, *_ = _linear_case(monkeypatch, n=2)
    with pytest.raises(ValueError, match="nonpositive uncertainty degrees of freedom"):
        calibration_uncertainty(result)


# ------------------------------------------- structurally unmeasurable elements

def _cell_case(monkeypatch, n_per=7):
    """Global slope + per-(panel, ring) offsets; 3 of 6 cells carry fits."""
    import midas_calibrate_v2.inference.calibration_uncertainty as module
    observed = [(0, 0), (0, 2), (1, 1)]
    t = torch.linspace(-1., 1., n_per, dtype=DT)
    tt = t.repeat(len(observed))
    pidx = torch.tensor([p for p, _ in observed for _ in range(n_per)])
    ridx = torch.tensor([k for _, k in observed for _ in range(n_per)])
    onehot = torch.stack([((pidx == p) & (ridx == k)).to(DT) for p, k in observed], 1)
    design = torch.cat([tt[:, None], onehot], 1)
    y = design @ torch.tensor([.5, 1., -1., 2.], dtype=DT) + torch.sin(tt * 7. + pidx) * .02
    beta = torch.linalg.lstsq(design, y).solution
    def residual(yy, zz, theta, unp, *, panel_idx, ring_idx, **kwargs):
        return unp["a"] * tt + unp["panel_ring_delta_r"][panel_idx, ring_idx] - yy
    monkeypatch.setattr(module, "pseudo_strain_residual", residual)
    spec = CalibrationSpec()
    spec.add(Parameter("a", 0., refined=True, bounds=(-10., 10.)))
    spec.add(Parameter("panel_ring_delta_r", torch.zeros(2, 3, dtype=DT),
                       refined=True, bounds=(-10., 10.)))
    prd = torch.full((2, 3), .3, dtype=DT)       # unobserved cells: arbitrary
    for (p, k), b in zip(observed, beta[1:]):
        prd[p, k] = b
    fd = SimpleNamespace(Y_pix=y, Z_pix=None, ring_two_theta_deg=None, rho_d=None,
                         weights=None, panel_idx=pidx, ring_idx=ridx)
    result = SimpleNamespace(uncertainty_spec=spec, uncertainty_fits=fd,
                             unpacked={"a": beta[0], "panel_ring_delta_r": prd})
    return result, design, y, beta


def test_cells_without_fits_are_excluded_not_counted(monkeypatch):
    """Empty panel-ring cells used to count as free: rank_deficient, a dof
    that is too small (sigmas too large), and nonpositive dof — losing every
    sigma and gate — once the cells outnumber the fits."""
    result, design, y, beta = _cell_case(monkeypatch)
    out = calibration_uncertainty(result, panel_layout=object())
    assert out.excluded == {f"panel_ring_delta_r[{i}]": "no fits" for i in (1, 3, 5)}
    p = design.shape[1]
    assert out.valid, (out.status, out.metrics)
    assert out.metrics["n_free_dimensions"] == p
    assert out.metrics["n_refined_dimensions"] == 7
    assert out.metrics["dof"] == len(y) - p
    assert out.metrics["jacobian_rank"] == p
    variance = float(((design @ beta - y) ** 2).sum()) / (len(y) - p)
    expected = variance * torch.linalg.inv(design.T @ design)
    active = [0, 1, 3, 5]                        # a, then cells (0,0), (0,2), (1,1)
    sub = out.laplace.cov[active][:, active]
    torch.testing.assert_close(sub, expected, rtol=1e-6, atol=1e-10)
    sig = out.laplace.sigma_per_dim
    assert torch.isnan(sig[[2, 4, 6]]).all() and torch.isfinite(sig[active]).all()


def test_more_cells_than_fits_still_gives_uncertainty(monkeypatch):
    result, design, y, beta = _cell_case(monkeypatch, n_per=2)
    assert len(y) < 7                            # 6 fits, 7 refined dimensions
    out = calibration_uncertainty(result, panel_layout=object())
    assert out.metrics["dof"] == len(y) - 4 > 0


def test_gauge_panel_and_empty_panel_are_excluded(monkeypatch):
    """The forward model zeroes the gauge panel's shift and rotation, so their
    Jacobian columns are zero: they are not parameters (``shift`` 2x2 used to
    report rank 9 of 12 for this alone)."""
    import midas_calibrate_v2.inference.calibration_uncertainty as module
    n = 9
    t = torch.linspace(-1., 1., n, dtype=DT)
    tt = t.repeat(2)
    pidx = torch.tensor([0] * n + [1] * n)      # panel 2 has no fits
    one = (pidx == 1).to(DT)
    design = torch.stack([tt ** 3, one, one * tt, one * tt * tt], 1)
    y = design @ torch.tensor([.4, .1, -.2, .3], dtype=DT) + torch.cos(tt * 5.) * .01
    beta = torch.linalg.lstsq(design, y).solution
    seen = {}
    def residual(yy, zz, theta, unp, *, panel_idx, fix_panel_id, **kwargs):
        seen["fix"] = fix_panel_id
        keep = torch.ones(3, dtype=DT)
        keep[fix_panel_id] = 0.
        dyz = unp["panel_delta_yz"] * keep[:, None]
        th = unp["panel_delta_theta"] * keep
        return (unp["a"] * tt ** 3 + dyz[panel_idx, 0] + dyz[panel_idx, 1] * tt
                + th[panel_idx] * tt * tt - yy)
    monkeypatch.setattr(module, "pseudo_strain_residual", residual)
    spec = CalibrationSpec()
    spec.add(Parameter("a", 0., refined=True, bounds=(-10., 10.)))
    spec.add(Parameter("panel_delta_yz", torch.zeros(3, 2, dtype=DT), refined=True,
                       bounds=(-3., 3.)))
    spec.add(Parameter("panel_delta_theta", torch.zeros(3, dtype=DT), refined=True,
                       bounds=(-1., 1.)))
    dyz = torch.tensor([[.7, -.7], [beta[1], beta[2]], [0., 0.]], dtype=DT)
    th = torch.tensor([.5, beta[3], 0.], dtype=DT)
    fd = SimpleNamespace(Y_pix=y, Z_pix=None, ring_two_theta_deg=None, rho_d=None,
                         weights=None, panel_idx=pidx, ring_idx=None)
    result = SimpleNamespace(uncertainty_spec=spec, uncertainty_fits=fd, unpacked={
        "a": beta[0], "panel_delta_yz": dyz, "panel_delta_theta": th})
    out = calibration_uncertainty(result, panel_layout=object())
    assert seen["fix"] == module.M_STEP_FIX_PANEL_ID == 0
    gauge, empty = module.EXCLUDED_GAUGE_PANEL, module.EXCLUDED_NO_FITS
    assert out.excluded == {
        "panel_delta_yz[0]": gauge, "panel_delta_yz[1]": gauge,
        "panel_delta_theta[0]": gauge,
        "panel_delta_yz[4]": empty, "panel_delta_yz[5]": empty,
        "panel_delta_theta[2]": empty}
    assert out.valid, (out.status, out.metrics)
    assert out.metrics["jacobian_rank"] == out.metrics["n_free_dimensions"] == 4
    variance = float(((design @ beta - y) ** 2).sum()) / (len(y) - 4)
    expected = variance * torch.linalg.inv(design.T @ design)
    active = [0, 3, 4, 8]                        # a, yz[1,0], yz[1,1], theta[1]
    torch.testing.assert_close(out.laplace.cov[active][:, active], expected,
                               rtol=1e-6, atol=1e-10)


def test_active_laplace_with_nothing_excluded_matches_laplace_at_map():
    from midas_calibrate_v2.inference.calibration_uncertainty import _laplace_on_active
    from midas_calibrate_v2.inference.laplace import laplace_at_map
    t = torch.linspace(0., 1., 11, dtype=DT)
    y = torch.exp(.7 * t) + .2 + torch.sin(9. * t) * .01
    spec = CalibrationSpec()
    spec.add(Parameter("k", 0., refined=True, bounds=(-2., 2.)))
    spec.add(Parameter("c", torch.zeros(2, dtype=DT), refined=True, bounds=(-1., 1.)))
    u = {"k": torch.tensor(.69, dtype=DT), "c": torch.tensor([.21, .05], dtype=DT)}
    def nll(unp):
        r = torch.exp(unp["k"] * t) + unp["c"][0] + unp["c"][1] * (t - .5) ** 3 - y
        return .5 * (r * r).sum() / 1e-4
    ref = laplace_at_map(spec, nll, u)
    lap, _ = _laplace_on_active(spec, nll, u, torch.ones(3, dtype=torch.bool),
                                dtype=DT, device="cpu")
    torch.testing.assert_close(lap.cov, ref.cov, rtol=1e-12, atol=0.)
    torch.testing.assert_close(lap.sigma_per_dim, ref.sigma_per_dim, rtol=1e-12, atol=0.)


# --------------------------------------------- end to end through calibrate()

def _ceo2_frame(N=512, PX=200.0, LSD=400_000.0, WL=0.172973, A=5.4116):
    """The frame of test_vector_sigma.test_panel_stage_reports_per_element_sigma."""
    import math
    from midas_integrate.geometry import pixel_to_REta, build_tilt_matrix
    Yi, Zi = np.meshgrid(np.arange(N, dtype=float), np.arange(N, dtype=float),
                         indexing="xy")
    R, _ = pixel_to_REta(Yi, Zi, Ycen=N / 2.0, Zcen=N / 2.0,
                         TRs=build_tilt_matrix(0.0, 0.30, -0.45), Lsd=LSD,
                         RhoD=float(N) * PX, px=PX,
                         **{f"p{k}": 0.0 for k in range(15)}, parallax=False)
    img = np.full_like(R, 25.0)
    seen = set()
    for h in range(8):
        for k in range(8):
            for l in range(8):
                if h == k == l == 0 or not (h % 2 == k % 2 == l % 2):
                    continue
                s2 = h * h + k * k + l * l
                if s2 in seen:
                    continue
                ratio = WL / (2.0 * (A / math.sqrt(s2)))
                if ratio >= 1.0:
                    continue
                seen.add(s2)
                R0 = LSD * math.tan(2.0 * math.asin(ratio)) / PX
                if 25 < R0 < 0.70 * N:
                    img += 4000.0 * np.exp(-((R - R0) ** 2) / (2 * 1.6 ** 2))
    return np.random.default_rng(0).poisson(np.clip(img, 0, None)).astype(float)


def _calibrate_8x8(tmp_path):
    import warnings
    from midas_calibrate_v2 import calibrate
    from midas_calibrate_v2.forward.panels import PanelLayout
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = calibrate(_ceo2_frame(), wavelength=0.172973, pxY=200.0, pxZ=200.0,
                      calibrant="CeO2", refine_tilts=True, refine_distortion=False,
                      build_residual_corr=False, verbose=False, n_iter=2,
                      panel_layout=PanelLayout.regular(n_y=8, n_z=8, sy=64, sz=64),
                      panel_mode="radius", output_dir=tmp_path)
    return r, [str(w.message) for w in caught]


@pytest.mark.slow
def test_calibrate_with_more_cells_than_fits_keeps_sigmas_and_gates(tmp_path, monkeypatch):
    """Hemant's 8x8 case: 576 panel-ring cells for ~430 fits used to raise on
    dof inside the shared try and return no sigma and no gates."""
    import json
    import midas_calibrate_v2.inference.calibration_uncertainty as module
    real = module.calibration_uncertainty
    def tagged(*args, **kwargs):
        # Inject one vector element on its window to check that vector
        # elements reach result.at_bounds and calibration.json.
        out = real(*args, **kwargs)
        assert out.laplace.refined_names == ["panel_ring_delta_r"]  # globals frozen
        k = int(torch.nonzero(out.active).reshape(-1)[0])          # first observed cell
        out.at_bounds.append(f"panel_ring_delta_r[{k}]")
        return out
    monkeypatch.setattr(module, "calibration_uncertainty", tagged)
    r, msgs = _calibrate_8x8(tmp_path)
    unc = r.uncertainty
    assert unc is not None, msgs
    m = unc.metrics
    assert m["n_refined_dimensions"] > m["n_observations"], m   # the regime under test
    assert m["n_free_dimensions"] == m["n_refined_dimensions"] - m["n_excluded_dimensions"]
    assert m["dof"] == m["n_observations"] - m["n_free_dimensions"] > 0
    assert set(unc.excluded.values()) == {module.EXCLUDED_NO_FITS}
    assert r.excluded == unc.excluded
    assert np.isfinite(r.sigma["Lsd"]) and r.sigma["Lsd"] > 0     # tiled global sigma
    assert len(r.diagnostics) > 0
    v = r.sigma_vector["panel_ring_delta_r"]
    nan = {f"panel_ring_delta_r[{i}]" for i in np.flatnonzero(np.isnan(v))}
    assert nan == set(unc.excluded)
    assert not nan & (set(r.undetermined) | set(r.unconstrained))
    injected = unc.at_bounds[-1]
    assert injected in r.at_bounds
    summary = json.loads((tmp_path / "calibration.json").read_text())
    assert summary["uncertainty"]["status"] == unc.status
    assert summary["uncertainty"]["metrics"]["dof"] == m["dof"]
    assert len(summary["uncertainty"]["excluded"]) == len(unc.excluded)
    assert injected in summary["at_bounds"]


@pytest.mark.slow
def test_uncertainty_failure_does_not_take_out_tiled_sigma_or_gates(tmp_path, monkeypatch):
    import json
    import midas_calibrate_v2.inference.calibration_uncertainty as module
    def broken(*args, **kwargs):
        raise RuntimeError("forced")
    monkeypatch.setattr(module, "calibration_uncertainty", broken)
    r, msgs = _calibrate_8x8(tmp_path)
    assert r.uncertainty is None and r.excluded == {}
    assert any("conditional uncertainty could not be computed" in s and "forced" in s
               for s in msgs), msgs
    assert np.isfinite(r.sigma["Lsd"]) and r.sigma["Lsd"] > 0
    assert len(r.diagnostics) > 0
    assert json.loads((tmp_path / "calibration.json").read_text())["uncertainty"] is None
