"""Conditional uncertainty of the observations actually optimized by LM.

The alternating pipeline's re-extracted ``fits_final`` grade image quality;
they are not the M-step observations. Mixing those with a restored best
geometry and a later sigmoid window can produce an indefinite Hessian even
when the physical residual Hessian is positive definite.

Some refined elements carry no information by construction: a per-(panel,
ring) offset cell with no fits, a per-panel term on a panel with no fits, and
the shift/rotation of the gauge panel that the forward model holds at zero.
Their Jacobian columns are identically zero. They are left out of the
parameter count, the rank and stationarity checks and the covariance, and are
reported in ``excluded`` with NaN sigma, instead of being counted as free.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List

import torch

from midas_peakfit.pack import (pack_spec, refined_bounds, refined_indices,
                                unpack_spec, write_refined_back)
from ..loss.pseudo_strain import pseudo_strain_residual

#: Gauge panel of the M-step. ``pipelines.single.autocalibrate`` passes this
#: to its residual, and the forward model zeroes that panel's
#: ``panel_delta_yz`` and ``panel_delta_theta`` (``forward.panels``).
M_STEP_FIX_PANEL_ID = 0

#: Per-panel parameters, first axis = panel.
_PER_PANEL = ("panel_delta_yz", "panel_delta_theta",
              "panel_delta_lsd", "panel_delta_p2")
#: The subset the forward model zeroes on the gauge panel.
_GAUGE_ZEROED = ("panel_delta_yz", "panel_delta_theta")

EXCLUDED_NO_FITS = "no fits"
EXCLUDED_GAUGE_PANEL = "gauge panel (held at zero by the forward model)"


@dataclass
class CalibrationUncertainty:
    """Original full Laplace result, matched inputs and explicit validity.

    Bounds are M-step optimization windows, not independently measured
    physical constraints. Active windows invalidate symmetric Gaussian error
    bars. Errors exclude peak-extraction/model/fixed-input systematics.

    ``laplace.cov`` / ``laplace.sigma_per_dim`` span every refined dimension
    in pack order; rows, columns and sigmas of ``excluded`` elements are NaN.
    """
    laplace: object = field(repr=False)
    spec: object = field(repr=False)
    fits: object = field(repr=False)
    metrics: dict
    at_bounds: List[str]
    matrix_valid: bool
    valid: bool
    status: str
    #: Element name (``name`` or ``name[flat_index]``) -> reason it carries
    #: no information. Not free parameters, not "undetermined" either.
    excluded: Dict[str, str] = field(default_factory=dict)
    #: Boolean mask over the refined dimensions, True where measurable.
    active: object = field(default=None, repr=False)
    observation_source: str = "selected M-step observations (before quality re-extraction)"


def m_step_residual(fd, unpacked, panel_layout=None):
    """The residual the M-step minimises, on observations ``fd``."""
    return pseudo_strain_residual(
        fd.Y_pix, fd.Z_pix, fd.ring_two_theta_deg, unpacked,
        rho_d=fd.rho_d, weights=fd.weights, panel_layout=panel_layout,
        panel_idx=fd.panel_idx, ring_idx=fd.ring_idx,
        fix_panel_id=M_STEP_FIX_PANEL_ID)


def _element_names(names, sizes):
    out = []
    for name, size in zip(names, sizes):
        out.extend([name] if size == 1 else [f"{name}[{i}]" for i in range(size)])
    return out


def _structural_mask(info, unpacked, fd, panel_layout, fix_panel_id):
    """Per refined dimension: can the data measure it at all?

    Returns ``(active [p_total] bool, reasons {element: reason})``. Purely
    structural (which panel/cell has fits, which panel is the gauge), so it
    never hides a parameter the data merely constrain badly.
    """
    masks, reasons = [], {}
    pidx = getattr(fd, "panel_idx", None)
    ridx = getattr(fd, "ring_idx", None)
    for name, size, refined in zip(info.names, info.sizes, info.refined):
        if not refined:
            continue
        keep = torch.ones(size, dtype=torch.bool)
        why = [None] * size
        shape = tuple(torch.as_tensor(unpacked[name]).shape) if name in unpacked else ()
        if pidx is not None and panel_layout is not None and len(shape) >= 1:
            n_panels = int(shape[0])
            per_el = size // max(n_panels, 1)
            ok = pidx >= 0
            if name == "panel_ring_delta_r" and ridx is not None and len(shape) == 2:
                n_rings = int(shape[1])
                flat = pidx[ok].long() * n_rings + ridx[ok].long()
                cnt = torch.bincount(flat, minlength=n_panels * n_rings)[:size]
                for i in torch.nonzero(cnt == 0).reshape(-1).tolist():
                    keep[i], why[i] = False, EXCLUDED_NO_FITS
            elif name in _PER_PANEL:
                cnt = torch.bincount(pidx[ok].long(), minlength=n_panels)[:n_panels]
                for pnl in range(n_panels):
                    reason = None
                    if name in _GAUGE_ZEROED and fix_panel_id is not None \
                            and fix_panel_id >= 0 and pnl == fix_panel_id:
                        reason = EXCLUDED_GAUGE_PANEL
                    elif int(cnt[pnl]) == 0:
                        reason = EXCLUDED_NO_FITS
                    if reason is not None:
                        for j in range(pnl * per_el, (pnl + 1) * per_el):
                            keep[j], why[j] = False, reason
        el_names = _element_names([name], [size])
        for i, reason in enumerate(why):
            if reason is not None:
                reasons[el_names[i]] = reason
        masks.append(keep)
    active = torch.cat(masks) if masks else torch.zeros(0, dtype=torch.bool)
    return active, reasons


def _laplace_on_active(spec, nll_fn, map_unpacked, active, *,
                       fallback_span=1.0, ridge=1e-9, dtype, device):
    """``midas_peakfit.laplace.laplace_at_map`` restricted to ``active``.

    Same u-space Hessian, ridge and u->x transform; the excluded dimensions
    are held at their MAP value and returned as NaN.
    """
    from midas_peakfit.laplace import LaplaceResult
    from midas_peakfit.reparam import x_to_u, u_to_x

    x_full, info = pack_spec(spec, dtype=dtype, device=device)
    lo, hi = refined_bounds(spec, info, fallback_span=fallback_span,
                            dtype=dtype, device=device)
    refined_idx = refined_indices(info).to(device)
    x_full_map = x_full.clone()
    for name, val in map_unpacked.items():
        sl = info.slice(name)
        x_full_map[sl] = val.detach().to(dtype=dtype, device=device).reshape(-1)
    x_ref_map = x_full_map.index_select(0, refined_idx)
    u_map = x_to_u(x_ref_map, lo, hi)
    act = torch.nonzero(active.to(device)).reshape(-1)

    def nll_of_ua(ua):
        u = u_map.detach().index_put((act,), ua)
        x_ref = u_to_x(u, lo, hi)
        x_full_now = write_refined_back(x_full_map, x_ref, info)
        return nll_fn(unpack_spec(x_full_now, info, spec))

    H = torch.autograd.functional.hessian(nll_of_ua, u_map.index_select(0, act).detach().clone())
    H = 0.5 * (H + H.transpose(-1, -2))
    eye = torch.eye(H.shape[0], dtype=H.dtype, device=H.device)
    cov_u = torch.linalg.inv(H + ridge * eye)
    s = torch.sigmoid(u_map.index_select(0, act))
    dxdu = (hi - lo).index_select(0, act) * s * (1.0 - s)
    cov_a = cov_u * dxdu.unsqueeze(0) * dxdu.unsqueeze(1)

    n_ref = int(u_map.numel())
    cov = torch.full((n_ref, n_ref), float("nan"), dtype=cov_a.dtype, device=cov_a.device)
    cov[act.unsqueeze(1), act.unsqueeze(0)] = cov_a
    sigma = torch.full((n_ref,), float("nan"), dtype=cov_a.dtype, device=cov_a.device)
    sigma[act] = torch.sqrt(torch.diag(cov_a).clamp(min=0.0))

    names, offsets, sizes, cur = [], [], [], 0
    for n, s_, r_ in zip(info.names, info.sizes, info.refined):
        if r_:
            names.append(n)
            offsets.append(cur)
            sizes.append(s_)
            cur += s_
    return LaplaceResult(map_unpacked=map_unpacked, refined_names=names,
                         refined_offsets=offsets, refined_sizes=sizes,
                         map_refined=x_ref_map.detach(), cov=cov,
                         sigma_per_dim=sigma), cov_a


def calibration_uncertainty(result, *, panel_layout=None,
                            stationarity_tolerance=1e-3):
    """Evaluate one selected M-step without fitting or extracting peaks again.

    Raises ValueError for missing/mismatched state or nonpositive residual
    dof. A returned matrix is never silently certified by its availability:
    inspect ``valid``, ``status``, ``at_bounds`` and ``metrics``. Stationarity
    is measured by the norm of the residual's projection onto the normalized
    Jacobian column space, in estimated observation-noise units.

    Elements with no possible data sensitivity (see module docstring) are
    excluded from the count, the checks and the covariance; see ``excluded``.
    """
    spec = getattr(result, "uncertainty_spec", None)
    fd = getattr(result, "uncertainty_fits", None)
    if spec is None or fd is None:
        raise ValueError("matching M-step observations/spec are unavailable; "
                         "fits_final must not be substituted")
    u = result.unpacked
    dtype = next(iter(u.values())).dtype
    device = next(iter(u.values())).device
    x_full, info = pack_spec(spec, dtype=dtype, device=device)
    for name, value in u.items():
        x_full[info.slice(name)] = value.detach().to(x_full).reshape(-1)
    idx = refined_indices(info).to(device)
    active, excluded = _structural_mask(info, u, fd, panel_layout, M_STEP_FIX_PANEL_ID)
    active = active.to(device)
    if active.numel() != idx.numel():
        raise ValueError("structural mask does not match the refined dimensions")
    act = torch.nonzero(active).reshape(-1)
    x_all = x_full.index_select(0, idx)
    lo_all, hi_all = refined_bounds(spec, info, dtype=dtype, device=device)
    x, lo, hi = x_all[act], lo_all[act], hi_all[act]
    span = hi - lo
    if not x.numel():
        raise ValueError("no free parameters for calibration uncertainty")
    if not bool(torch.isfinite(span).all() and (span > 0).all()):
        raise ValueError("uncertainty requires finite positive M-step window widths")
    margin = 1e-10 * span.abs().clamp(min=1.)
    if bool(((x < lo - margin) | (x > hi + margin)).any()):
        raise ValueError("selected geometry lies outside its M-step bounds")

    def residual(unp):
        return m_step_residual(fd, unp, panel_layout)

    r = residual(u).detach()
    n, p = int(r.numel()), int(x.numel())
    dof = n - p  # measurable scalar dimensions, not parameter blocks
    if dof <= 0:
        raise ValueError(f"nonpositive uncertainty degrees of freedom: {n} - {p} = {dof} "
                         f"({len(excluded)} structurally unmeasurable elements already excluded)")
    rss = float((r * r).sum())
    variance = rss / dof
    if not torch.isfinite(r).all() or not math.isfinite(variance) or not variance > 0:
        raise ValueError("nonfinite residuals or nonpositive empirical variance")

    # Freeze the noise estimate AT the selected fit. Recomputing RSS/dof
    # inside this closure makes its numerical value constant in geometry,
    # although detach() can hide that inconsistency from autograd.
    def nll(unp):
        rr = residual(unp)
        return 0.5 * (rr * rr).sum() / variance

    # Physical parameter scaling avoids interpreting mixed um/px/deg units
    # as Jacobian rank loss. No sigmoid saturation is used for this audit.
    scale = span / 2
    x_ref_all = x_all.detach()
    def scaled_residual(z):
        xx = write_refined_back(x_full, x_ref_all.index_put((act,), x + scale * z), info)
        return residual(unpack_spec(xx, info, spec)) / variance**0.5

    zero = torch.zeros_like(x)
    # Calibration normally has many more observations than parameters.
    # Forward mode needs P passes rather than one reverse pass per point,
    # matching the LM wrapper's Jacobian strategy on large detector frames.
    try:
        jac = torch.func.jacfwd(scaled_residual)(zero)
    except NotImplementedError:  # an operator without forward-AD support
        jac = torch.autograd.functional.jacobian(scaled_residual, zero)
    rank = int(torch.linalg.matrix_rank(jac))
    projected = jac @ torch.linalg.lstsq(jac, r / variance**0.5).solution
    score = float(torch.linalg.vector_norm(projected))

    lap, cov = _laplace_on_active(spec, nll, u, active, dtype=dtype, device=device)
    names = _element_names(lap.refined_names, lap.refined_sizes)
    names_act = [names[i] for i in act.tolist()]
    flags = ((x - lo).abs().minimum((hi - x).abs()) < 1e-4 * span)
    at_bounds = [name for name, flag in zip(names_act, flags.tolist()) if flag]
    cov = cov.detach()
    finite = bool(torch.isfinite(cov).all())
    positive_diag = finite and bool((torch.diag(cov) > 0).all())
    matrix_valid = False
    if positive_diag:
        std = torch.sqrt(torch.diag(cov))
        corr = cov / (std[:, None] * std[None, :])
        matrix_valid = bool(torch.linalg.eigvalsh((corr + corr.T) / 2).min() > 0)
    stationary = score <= stationarity_tolerance
    status = ("rank_deficient" if rank < p else "at_optimization_bounds" if at_bounds
              else "nonstationary" if not stationary else "invalid_covariance" if not matrix_valid
              else "available")
    return CalibrationUncertainty(
        laplace=lap, spec=spec, fits=fd, at_bounds=at_bounds,
        matrix_valid=matrix_valid, valid=status == "available", status=status,
        excluded=excluded, active=active,
        metrics={"n_observations": n, "n_free_dimensions": p, "dof": dof,
                 "n_refined_dimensions": int(idx.numel()),
                 "n_excluded_dimensions": len(excluded),
                 "weighted_residual_sum_squares": rss, "residual_variance": variance,
                 "jacobian_rank": rank, "stationarity_score": score,
                 "stationarity_tolerance": stationarity_tolerance,
                 "noise_scale_source": "empirical residuals of selected M-step"})


__all__ = ["CalibrationUncertainty", "calibration_uncertainty", "m_step_residual",
           "M_STEP_FIX_PANEL_ID"]
