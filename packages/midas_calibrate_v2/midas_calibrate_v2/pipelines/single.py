"""Single-image v2 pipeline — drop-in replacement for v1 autocalibrate.

The control flow is the alternating engine (E-step from v1, M-step from v2's
LM over the parameter spec).  v2's value over v1 here is:
  - pxY, pxZ, tx are first-class refinable.
  - Per-panel parameters live in the same spec.
  - Priors and additional losses can be layered without rewriting the closure.
"""
from __future__ import annotations

import copy
import hashlib
import pickle
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import torch

from midas_calibrate.params import CalibrationParams as V1Params
from midas_peakfit import GenericLMConfig

from ..compat.from_v1 import spec_from_v1_params
from ..io.transforms import apply_im_trans
from ..forward.panels import PanelLayout
from ..inference.lm import lm_minimise
from ..loss.pseudo_strain import pseudo_strain_residual, pseudo_strain_residual_both
from ..parameters.spec import CalibrationSpec
from ._common import FittedDataset, run_estep_v1


#: Reuse the E-step when ``autocalibrate`` revisits a geometry it already
#: measured (see ``_estep`` in ``autocalibrate``).  Exists so the equivalence
#: test can switch it off and compare against the un-memoised path.
_MEMOIZE_ESTEP = True


@dataclass
class IterRecord:
    iteration: int
    n_fitted: int
    cost: float
    rc: int
    mean_strain_uE: float
    Lsd: float
    BC_y: float
    BC_z: float
    ty: float
    tz: float
    # Robust strain summaries: ACZ rejects outlier fits before reporting the
    # calibration quality, so the plain mean over *all* fits overstates it.
    # median_strain_uE and trim_strain_uE (mean after dropping the worst 5%)
    # are the apples-to-apples numbers vs the C tool.
    median_strain_uE: float = 0.0
    trim_strain_uE: float = 0.0
    # Absolute radial residual (pixels), R_pred - R_obs.  Unlike the
    # *_strain_uE fields above (fractional, 1/Lsd-scaled — see
    # loss/pseudo_strain.py), this does not read higher on a short-Lsd
    # setup for the same physical pointing accuracy.  Feeds
    # diagnostics.pointing_precision_check.
    mean_abs_px: float = 0.0
    median_abs_px: float = 0.0
    trim_abs_px: float = 0.0


@dataclass
class CalibrationResult:
    spec: CalibrationSpec
    unpacked: dict
    history: List[IterRecord] = field(default_factory=list)
    fits_final: Optional[FittedDataset] = None
    # Empirical residual-correction map built post-MAP (port of v1 C
    # dg_residual_corr_lookup).  None when ``build_residual_corr=False``.
    residual_corr_map: Optional[torch.Tensor] = None
    post_residual_strain_uE: Optional[float] = None
    #: Median / 5 %-trimmed mean of the SAME residuals as ``post_residual_strain_uE``
    #: (after the residual map when it is kept, else the adopted iterate's).
    post_residual_strain_median_uE: Optional[float] = None
    post_residual_strain_trim_uE: Optional[float] = None


def _array_digest(a: Optional[np.ndarray]):
    """Content fingerprint of an E-step input array (None stays None)."""
    if a is None:
        return None
    a = np.ascontiguousarray(a)
    return (a.shape, a.dtype.str,
            hashlib.blake2b(a.view(np.uint8).reshape(-1), digest_size=20).hexdigest())


def _summary_of(rec):
    """(median, 5 %-trimmed mean) of one iterate, in microstrain."""
    return rec.median_strain_uE, rec.trim_strain_uE


def autocalibrate(
    v1_params: V1Params,
    image: np.ndarray,
    *,
    dark: Optional[np.ndarray] = None,
    mask: Optional[np.ndarray] = None,
    spec: Optional[CalibrationSpec] = None,
    panel_layout: Optional[PanelLayout] = None,
    n_iter: int = 5,
    lm_max_iter: int = 200,
    dtype=torch.float64, device: str = "cpu",
    verbose: bool = True,
    build_residual_corr: bool = True,
    residual_corr_outlier_pct: float = 90.0,
    residual_corr_path: Optional[str] = None,
    honest_strain: bool = True,
    estep_cache: Optional[dict] = None,
) -> CalibrationResult:
    """Run alternating E↔M with the v2 spec.

    Parameters
    ----------
    v1_params : v1 CalibrationParams
        Used for the E-step (cake build, peak extraction) and as a default
        spec source if ``spec`` is None.
    image, dark : numpy arrays.
    spec : optional v2 CalibrationSpec
        Overrides the v1-derived spec.  Use this to enable extra refinable
        parameters (pxY, pxZ, panels) or attach priors.  Its
        ``rings_to_exclude`` / ``max_ring_number`` are now honoured by the
        E-step (they used to be read only by the pseudo-Voigt pipelines).
    panel_layout : optional :class:`PanelLayout` for multi-panel detectors.
    honest_strain : bool
        Re-extract the peaks at the post-LM geometry before scoring each
        iteration, so the reported strain -- and the best-iterate choice --
        reflect fit quality rather than the M-step objective.  Costs one extra
        E-step per iteration.  Set False to restore the old (optimistic)
        in-loop number; the results are not comparable across the two modes.
    estep_cache : dict, optional
        Share E-step results across calls. ``calibrate`` passes one dict to its
        monolithic and per-panel stages, whose first E-step repeats the last
        geometry the previous stage measured. Entries are keyed on every
        E-step input, including a digest of the (transformed) image, dark and
        mask, so a hit is a repeat of an identical computation. Default: a
        cache local to this call.
    """
    v1_params.validate()
    # Resolve RhoD to µm (RhoD enters only as ρ = R_um / RhoD). Auto-detect
    # the units of the supplied value, and default to the BC-to-farthest-edge
    # distance for the automated / from-scratch case.
    from ..forward.sanity import resolve_v1_rho_d_um
    rho_d_um, _rho_how = resolve_v1_rho_d_um(   # canonical µm, written back
        v1_params, verbose=verbose, label="autocalibrate")
    if spec is None:
        spec = spec_from_v1_params(v1_params)
    # The image transform is part of the calibration description and rides on
    # the spec (see io/transforms.apply_im_trans for the three ways doing this
    # by hand fails silently). Guarded so the no-transform path -- every caller
    # that has ever worked -- is byte-identical to before.
    if spec.im_trans:
        image, dark, mask, spec.NrPixelsY, spec.NrPixelsZ = apply_im_trans(
            image, dark, mask, spec.im_trans)

    history: List[IterRecord] = []
    fits_final: Optional[FittedDataset] = None
    unpacked = None
    # The alternating E<->M loop is NOT monotonic: the E-step re-extracts peaks
    # at the new geometry, so a late iteration can land in a worse basin than an
    # earlier one (observed on real CeO2: iter 3 = 17.9 ue, iter 4 = 72.0 ue).
    # Returning the LAST iterate therefore silently ships a worse calibration
    # than the run actually found. v1 C keeps the best across nIterations
    # (FF_HEDM/Example/Parameters.txt: "Number of full optimization iterations
    # (best result is kept)"); mirror that here.
    best_strain = float("inf")
    best_unpacked = None
    best_fits = None
    best_rec = None

    # E-step memo, local to this call.  The E-step is a pure function of
    # (v1_params, the ring-table switches on ``spec``, image/dark/mask, dtype,
    # device) and image/dark/mask do not change inside this function.  The
    # post-LM "honest" scoring E-step of iteration k therefore runs at EXACTLY
    # the geometry the E-step of iteration k+1 starts from, and the final
    # post-residual-map E-step runs at the adopted iterate -- which is the
    # geometry one of the earlier E-steps already measured.  Keying on a
    # byte-exact fingerprint of every input means a hit is an identical
    # recomputation; any difference, however small, is a miss.
    #
    # A cache shared across calls (``estep_cache``) can also see different
    # image/dark/mask arrays, so its keys add a digest of their contents.
    _estep_memo: dict = {} if estep_cache is None else estep_cache
    _data_key = (() if estep_cache is None else
                 (_array_digest(image), _array_digest(dark), _array_digest(mask)))

    def _estep(verbose_flag: bool = False) -> FittedDataset:
        key = (
            pickle.dumps(vars(v1_params), protocol=4),
            tuple(getattr(spec, "rings_to_exclude", ()) or ()),
            getattr(spec, "max_ring_number", 0),
            str(dtype), str(device),
        ) + _data_key
        hit = _estep_memo.get(key) if _MEMOIZE_ESTEP else None
        if hit is None:
            hit = run_estep_v1(v1_params, image, dark=dark, mask=mask, spec=spec,
                               dtype=dtype, device=device, verbose=verbose_flag)
            _estep_memo[key] = hit
        elif verbose_flag:
            print("[v2] E-step: these inputs were already measured; reusing "
                  "that result", flush=True)
        # Callers attach ``panel_idx`` to what they get back; hand each one its
        # own shell so that never leaks between uses (tensors are shared and
        # never mutated in place).
        return copy.copy(hit)

    for it in range(n_iter):
        # E-step (v1, proven).  Uses current v1_params geometry.
        fits = _estep(verbose and it == 0)
        # Multi-panel detectors: tag each fitted point with its panel so the
        # M-step can refine per-panel rigid-body shifts.  The E-step has no
        # panel awareness, so we assign indices here from the panel mask.
        if panel_layout is not None and fits.panel_idx is None:
            from ..forward.panels import panel_idx_for_points
            fits.panel_idx = panel_idx_for_points(panel_layout, fits.Y_pix, fits.Z_pix)

        # M-step closure operates on the v2 unpacked dict.
        def residual_fn(unpacked_now: dict) -> torch.Tensor:
            r = pseudo_strain_residual(
                fits.Y_pix, fits.Z_pix, fits.ring_two_theta_deg, unpacked_now,
                rho_d=fits.rho_d, weights=fits.weights,
                panel_layout=panel_layout, panel_idx=fits.panel_idx,
                ring_idx=fits.ring_idx,
            )
            return r

        unpacked, cost, rc = lm_minimise(
            spec, residual_fn,
            config=GenericLMConfig(max_iter=lm_max_iter, ftol_rel=1e-9, xtol_rel=1e-9),
            dtype=dtype, device=device,
        )

        # Push refined values back into v1 params for the next E-step.
        for name, val in unpacked.items():
            scalar = float(val.detach().reshape(-1)[0]) if val.numel() == 1 else None
            if scalar is None:
                continue
            if hasattr(v1_params, name):
                cur = getattr(v1_params, name)
                try:
                    setattr(v1_params, name, type(cur)(scalar))
                except Exception:
                    setattr(v1_params, name, scalar)

        # ...and into the SPEC, so the next M-step warm-starts from this
        # iterate instead of restarting from the original seed.
        #
        # ``spec`` is built once before this loop; only ``v1_params`` was being
        # updated, so the E-step improved each iteration while every LM call
        # began again at the seed. MEASURED on a synthetic CeO2 round trip,
        # truth Lsd = 800 000, seed 801 600 -- the LM's starting point across
        # three iterations was 801600, 801600, 801600 while its answers were
        # 800934.8, 800369.7, 799945.6. The refinement was being thrown away
        # and re-derived from scratch every time.
        #
        # Bounds move with the value: they were built as init +- tol, so
        # leaving them anchored to the original seed would let the trust
        # region drift off-centre as the fit walks.
        for name, val in unpacked.items():
            if val.numel() != 1:
                continue
            try:
                prm = spec.get(name)
            except Exception:
                continue
            if prm is None or not prm.refined:
                continue
            new_init = float(val.detach().reshape(-1)[0])
            if prm.bounds is not None and isinstance(prm.init, (int, float)):
                half = 0.5 * (float(prm.bounds[1]) - float(prm.bounds[0]))
                prm.bounds = (new_init - half, new_init + half)
            prm.init = new_init

        # Strain at the converged unpacked dict, plus robust summaries
        # (median + 5%-trimmed mean) for ACZ-comparable reporting.
        #
        # ``residual_fn`` holds the peaks extracted BEFORE this LM ran, so
        # evaluating it at ``unpacked`` measures how far the forward model
        # moved away from the old peak positions -- it is the M-step objective,
        # not fit quality, and it is systematically optimistic.  Selecting the
        # "best" iterate on it picks a geometry the E-step does not reproduce:
        # on a real two-phase 1-ID frame it read 41 ue where re-extracting at
        # the same geometry gave 418 ue.  So re-run the E-step at the post-LM
        # geometry (v1_params was just pushed to it) and score there.
        # ``multi.py`` has always done this at MAP; do it every iteration so
        # the iterate SELECTION is honest too.
        fits_scored = fits
        if honest_strain:
            fits_scored = _estep()
            if panel_layout is not None and fits_scored.panel_idx is None:
                from ..forward.panels import panel_idx_for_points
                fits_scored.panel_idx = panel_idx_for_points(
                    panel_layout, fits_scored.Y_pix, fits_scored.Z_pix)

        def _score(fd, unp):
            return pseudo_strain_residual_both(
                fd.Y_pix, fd.Z_pix, fd.ring_two_theta_deg, unp,
                rho_d=fd.rho_d, weights=fd.weights,
                panel_layout=panel_layout, panel_idx=fd.panel_idx,
                ring_idx=fd.ring_idx,
            )

        def _robust_summary(x: torch.Tensor) -> Tuple[float, float, float]:
            mean_x = float(x.mean())
            median_x = float(x.median())
            if x.numel() >= 20:
                cut = torch.quantile(x, 0.95)
                inl = x[x <= cut]
                trim_x = float(inl.mean()) if inl.numel() else mean_x
            else:
                trim_x = mean_x
            return mean_x, median_x, trim_x

        with torch.no_grad():
            r_final, d_px_final = _score(fits_scored, unpacked)
            abs_r = r_final.abs()
            mean_strain_uE, median_strain_uE, trim_strain_uE = _robust_summary(abs_r)
            mean_strain_uE *= 1e6
            median_strain_uE *= 1e6
            trim_strain_uE *= 1e6
            mean_abs_px, median_abs_px, trim_abs_px = _robust_summary(d_px_final.abs())

        rec = IterRecord(
            iteration=it, n_fitted=int(fits_scored.Y_pix.numel()),
            cost=cost, rc=rc, mean_strain_uE=mean_strain_uE,
            mean_abs_px=mean_abs_px, median_abs_px=median_abs_px,
            trim_abs_px=trim_abs_px,
            Lsd=float(unpacked["Lsd"]),
            BC_y=float(unpacked["BC_y"]), BC_z=float(unpacked["BC_z"]),
            ty=float(unpacked["ty"]), tz=float(unpacked["tz"]),
            median_strain_uE=median_strain_uE, trim_strain_uE=trim_strain_uE,
        )
        history.append(rec)
        fits_final = fits_scored
        if mean_strain_uE < best_strain:
            best_strain = mean_strain_uE
            best_rec = rec
            best_unpacked = {k: v.detach().clone() for k, v in unpacked.items()}
            best_fits = fits_scored
        if verbose:
            print(f"[v2 iter {it}] n_fits={rec.n_fitted:4d}  rc={rc}  "
                  f"strain={mean_strain_uE:8.1f}μϵ "
                  f"(med={median_strain_uE:6.1f}, trim5%={trim_strain_uE:6.1f})  "
                  f"|Δr|={mean_abs_px:.3f}px  "
                  f"Lsd={rec.Lsd:.2f}  BC=({rec.BC_y:.3f},{rec.BC_z:.3f})  "
                  f"ty={rec.ty:.4f}  tz={rec.tz:.4f}")

        if len(history) >= 2:
            prev = history[-2].mean_strain_uE
            cur_ms = history[-1].mean_strain_uE
            if cur_ms < 1.0 or abs(prev - cur_ms) < 0.01 * max(prev, 1.0):
                if verbose:
                    print(f"[v2 iter {it}] converged")
                break

    # ---- `tx` is STRUCTURALLY UNFITTABLE from a powder — say so out loud.
    #
    # A rotation about the beam axis leaves concentric rings EXACTLY unchanged,
    # so `tx` is absent from the refine set and stays at its seed (0 unless the
    # template carried one). Every other geometry scalar is pinned by the rings;
    # this one is invisible to them, and to every diagnostic computed from them
    # — strain, ring overlay, per-ring ppm all pass while it is wrong.
    #
    # Consequence measured at 20-ID-E (Varex, 2026-08-18): an uncorrected roll
    # of tx = -0.267 deg was the dominant systematic in FF `DiffPos` on every
    # dataset at that station. It is purely TANGENTIAL, so the radial residual
    # stayed at +-20 ppm and the calibration reported 60.4 ue and a clean
    # overlay. Correcting it took DiffPos from 365 to 237 um.
    #
    # tx is recoverable only from single-crystal spots:
    #     midas-joint-ff-calibrate grain-tx --paramstest <master> --layer-dir <layer>
    # and that tool is ITERATIVE — compose and repeat until the reported
    # residual is ~0.
    if verbose:
        _tx = float(getattr(v1_params, "tx", 0.0) or 0.0)
        if _tx == 0.0:
            print("[v2] NOTE: tx is not refined here and is 0 — a powder pattern is "
                  "invariant under rotation about the beam, so this calibration "
                  "CANNOT see a detector roll. If the recon shows a tangential "
                  "residual with a clean radial one, recover tx from grains "
                  "(midas-joint-ff-calibrate grain-tx) and iterate.")

    # ---- Adopt the best iterate, not the last (see the loop preamble).
    # v1_params must be moved with it: the residual-corr stage below re-runs the
    # E-step off v1_params, so leaving it on the last iterate would extract peaks
    # at one geometry and evaluate them at another.
    if best_unpacked is not None and best_strain < (
            history[-1].mean_strain_uE if history else float("inf")):
        if verbose:
            print(f"[v2] adopting best iterate ({best_strain:.1f}μϵ) over the "
                  f"last ({history[-1].mean_strain_uE:.1f}μϵ)")
        unpacked = best_unpacked
        fits_final = best_fits
        for name, val in unpacked.items():
            if val.numel() != 1:
                continue
            scalar = float(val.detach().reshape(-1)[0])
            if hasattr(v1_params, name):
                cur = getattr(v1_params, name)
                try:
                    setattr(v1_params, name, type(cur)(scalar))
                except Exception:
                    setattr(v1_params, name, scalar)

    # ---- Post-MAP empirical residual-correction map (v1 parity stage).
    residual_map = None
    post_strain = None
    post_med = None
    post_trim = None
    if build_residual_corr and fits_final is not None and unpacked:
        from ..forward.residual_corr import (
            build_residual_corr_map, save_residual_corr_bin,
        )
        from ..forward.bragg import R_ideal_px
        with torch.no_grad():
            r_un = pseudo_strain_residual(
                fits_final.Y_pix, fits_final.Z_pix,
                fits_final.ring_two_theta_deg, unpacked,
                rho_d=fits_final.rho_d, weights=None,
                panel_layout=panel_layout, panel_idx=fits_final.panel_idx,
                ring_idx=fits_final.ring_idx,
            )
            pxY = float(unpacked.get("pxY", torch.as_tensor(v1_params.pxY)))
            pxZ = float(unpacked.get("pxZ", torch.as_tensor(pxY)))
            px_mean = 0.5 * (pxY + pxZ)
            R_ideal = R_ideal_px(
                fits_final.ring_two_theta_deg,
                unpacked["Lsd"].detach(),
                torch.as_tensor(px_mean, dtype=fits_final.Y_pix.dtype),
            )
            delta_R_um = (-R_ideal * r_un) * px_mean
            abs_r = r_un.abs().cpu().numpy()
            if abs_r.size >= 50:
                import numpy as _np
                cutoff = float(_np.percentile(abs_r, residual_corr_outlier_pct))
                keep = torch.as_tensor(abs_r < cutoff)
                if int(keep.sum()) >= 50:
                    if verbose:
                        print(f"[v2] building residual corr map from "
                              f"{int(keep.sum())} non-outlier fits...",
                              flush=True)
                    residual_map = build_residual_corr_map(
                        fits_final.Y_pix[keep].detach().cpu(),
                        fits_final.Z_pix[keep].detach().cpu(),
                        delta_R_um[keep].detach().cpu(),
                        NrPixelsY=int(v1_params.NrPixelsY),
                        NrPixelsZ=int(v1_params.NrPixelsZ),
                        pxY=pxY, px_mean=px_mean, dtype=dtype,
                    ).to(device=device)
                    if residual_corr_path is not None:
                        save_residual_corr_bin(residual_map, residual_corr_path)
                        if verbose:
                            print(f"[v2] saved residual map -> {residual_corr_path}",
                                  flush=True)
                    # Honest post-residual strain at MAP.
                    fits_post = _estep()
                    if panel_layout is not None and fits_post.panel_idx is None:
                        from ..forward.panels import panel_idx_for_points
                        fits_post.panel_idx = panel_idx_for_points(
                            panel_layout, fits_post.Y_pix, fits_post.Z_pix)
                    unpacked_with_map = {**unpacked, "residual_corr_map": residual_map}
                    r_post = pseudo_strain_residual(
                        fits_post.Y_pix, fits_post.Z_pix,
                        fits_post.ring_two_theta_deg, unpacked_with_map,
                        rho_d=fits_post.rho_d, weights=fits_post.weights,
                        panel_layout=panel_layout, panel_idx=fits_post.panel_idx,
                        ring_idx=fits_post.ring_idx,
                    )
                    abs_post = r_post.abs()
                    post_strain = float(abs_post.mean()) * 1e6
                    post_med = float(abs_post.median()) * 1e6
                    if abs_post.numel() >= 20:
                        cut = torch.quantile(abs_post, 0.95)
                        inl = abs_post[abs_post <= cut]
                        post_trim = float(inl.mean()) * 1e6 if inl.numel() else post_strain
                    else:
                        post_trim = post_strain
                    if verbose:
                        print(f"[v2] strain after residual map: {post_strain:.1f} μϵ "
                              f"(med={post_med:.1f}, trim5%={post_trim:.1f})",
                              flush=True)
                    # Guard: the empirical residual map can overfit and *worsen*
                    # strain on low-fit-count / off-panel cases. Keep it only if
                    # it actually reduced the post-MAP strain; otherwise discard.
                    # Compare against the strain of the ADOPTED iterate, not the
                    # last one, or the map gets judged against the wrong baseline.
                    pre_strain = best_strain if history else None
                    if pre_strain is not None and post_strain >= pre_strain:
                        if verbose:
                            print(f"[v2] residual map did not help "
                                  f"({pre_strain:.1f} -> {post_strain:.1f} μϵ); "
                                  f"discarding it", flush=True)
                        residual_map = None
                        post_strain = pre_strain
                        post_med, post_trim = _summary_of(best_rec or history[-1])

    # Always report the achieved strain, even when no residual map was applied.
    if post_strain is None and history:
        post_strain = best_strain
        post_med, post_trim = _summary_of(best_rec or history[-1])

    return CalibrationResult(spec=spec, unpacked=unpacked or {},
                              history=history, fits_final=fits_final,
                              residual_corr_map=residual_map,
                              post_residual_strain_uE=post_strain,
                              post_residual_strain_median_uE=post_med,
                              post_residual_strain_trim_uE=post_trim)


__all__ = ["IterRecord", "CalibrationResult", "autocalibrate"]
