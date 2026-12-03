"""Bucket dispatcher + per-region fit orchestration.

Groups regions by ``(n_peaks, padded_npixels_bucket)`` so each LM call sees a
uniform tensor batch. Pixel padding is masked via ``pixel_mask`` (zeros in
padded slots → zero residual contribution).
"""
from __future__ import annotations

import math
import zlib
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import torch

from midas_peakfit.adam_fallback import adam_polish
from midas_peakfit.lm import LMConfig, lm_solve
from midas_peakfit.model import integrated_intensity, residuals
from midas_peakfit.postfit import N_PEAK_COLS, build_peak_rows
from midas_peakfit.seeds import SeededRegion
from midas_peakfit.uncertainty import (
    COV_MIN_DOF,
    COV_MODE_FULL,
    COV_MODE_SHAPE_FIXED,
    COV_MODE_MC,
    build_cov_rows,
    shape_fixed_free_mask,
    compute_moment_sigma,
    input_sigma_covariance,
)


# Pixel-count buckets. Powers of two are convenient and limit the number
# of distinct shapes (cuts kernel-launch overhead on GPU).
_PIXEL_BUCKETS = [32, 64, 128, 256, 512, 1024, 2048, 4096, 10000]


def _pixel_bucket(n: int) -> int:
    for b in _PIXEL_BUCKETS:
        if n <= b:
            return b
    return _PIXEL_BUCKETS[-1]


N_UNC_COLS = 9  # BG_sigma + 8 per-peak sigmas (Imax, R, Eta, Mu, sgR, slR, sgE, slE)

# Moment-sidecar layout per peak (Modregger 2025; see uncertainty.compute_moment_sigma):
#   col 0: M_0                     — background-subtracted integrated counts
#   col 1: quality_flag (0/1/2)    — Modregger photon-count regime (cast to double)
#   col 2: u_M1_R   [pixel]        — shot-noise σ on radial centroid
#   col 3: u_M1_Eta [degree]       — shot-noise σ on azimuthal centroid
#   col 4: u_M2_R   [pixel²]       — shot-noise σ on radial M_2
#   col 5: u_M2_Eta [degree²]      — shot-noise σ on azimuthal M_2
N_MOMENT_COLS = 6


@dataclass
class FitOutput:
    """Result of fitting one ``SeededRegion``: 29-column rows + raw pixel coords.

    ``rows_unc`` (optional, set only when ``compute_uncertainty`` is on) holds
    a ``(n_peaks, 9)`` per-peak σ table: column 0 is the shared region BG σ
    (duplicated across the region's peaks for downstream parsing convenience);
    columns 1..8 are σ for (Imax, R, Eta, Mu, σGR, σLR, σGEta, σLEta) — same
    parameter order as in the LM ``x`` vector.

    ``rows_moment`` (optional, set only when ``compute_moments`` is on) holds
    a ``(n_peaks, 6)`` per-peak moment-sensitivity table per the layout
    documented at ``N_MOMENT_COLS`` above. Model-free, derived from the
    seed-stage Voronoi-partitioned moments; complementary to the
    Hessian-based ``rows_unc``.
    """

    region_id: int
    rows: np.ndarray  # (n_peaks_this_region, 29) float64
    pixel_y: np.ndarray  # int16 (n_pixels_this_region,)  Y row
    pixel_z: np.ndarray  # int16 (n_pixels_this_region,)  Z col
    rows_unc: np.ndarray | None = None  # (n_peaks, 9) float64 or None
    rows_moment: np.ndarray | None = None  # (n_peaks, 6) float64 or None
    rows_cov: np.ndarray | None = None  # (n_peaks, N_COV_COLS) or None


# Cap on the per-chunk Jacobian (B * M * N doubles) for the input-sigma
# covariance pass, so a large pooled bucket cannot blow device memory.
_COV_JAC_BYTES = 256 * 1024 * 1024


def input_cov_rows(
    srs: List[SeededRegion],
    x_fit: torch.Tensor,
    z: torch.Tensor,
    Rs: torch.Tensor,
    Etas: torch.Tensor,
    pmask: torch.Tensor,
    n_peaks: int,
    lm_config: "LMConfig | None" = None,
    mc_k: int | None = None,
) -> List[np.ndarray] | None:
    """Per-region ``rows_cov`` for one fitted bucket, or ``None``.

    Runs only when every region carries ``var_values`` (the archive supplied
    an input uncertainty). Computed in float64 regardless of the fit dtype.
    """
    if not srs or any(sr.var_values is None for sr in srs):
        return None
    if mc_k is None:
        mc_k = (lm_config or LMConfig()).sigma_mc_k
    B, M = z.shape
    N = x_fit.shape[1]
    var_np = np.zeros((B, M), dtype=np.float64)
    for b, sr in enumerate(srs):
        var_np[b, : sr.n_pixels] = sr.var_values
    f64 = dict(dtype=torch.float64, device=z.device)
    var = torch.from_numpy(var_np).to(**f64)
    # Regions with too few pixels for 1+8P parameters: hold the shape fixed.
    shape_fixed = np.array([sr.n_pixels < N + COV_MIN_DOF for sr in srs])
    free_np = np.ones((B, N), dtype=bool)
    free_np[shape_fixed] = shape_fixed_free_mask(n_peaks)
    free = torch.from_numpy(free_np).to(z.device)
    x64, z64, R64, E64, m64 = (t.detach().to(**f64) for t in (x_fit, z, Rs, Etas, pmask))
    chunk = max(1, int(_COV_JAC_BYTES // max(1, M * N * 8 * (3 + n_peaks))))
    rows: List[np.ndarray] = []
    for s in range(0, B, chunk):
        sl = slice(s, min(B, s + chunk))
        cov, sii, chi2 = input_sigma_covariance(
            x64[sl], z64[sl], R64[sl], E64[sl], m64[sl], var[sl], n_peaks,
            free_mask=free[sl] if shape_fixed.any() else None)
        cov_np = cov.cpu().numpy()
        sii_np = sii.cpu().numpy()
        chi2_np = chi2.cpu().numpy()
        for j, sr in enumerate(srs[sl]):
            mode = COV_MODE_SHAPE_FIXED if shape_fixed[s + j] else COV_MODE_FULL
            cj = cov_np[j]
            if sr.n_pixels < int(free_np[s + j].sum()):
                cj = np.full_like(cj, np.nan)   # fewer pixels than free params
            rows.append(build_cov_rows(
                cj, sii_np[j], float(chi2_np[j]), sr.n_peaks,
                sr.maxima_values, sr.threshold, sr.peak_var, mode=mode))
    # Regions too small for the full covariance (shape-fixed or singular):
    # replace with the empirical MC sigma, which is calibrated for them; the
    # analytic shape-fixed values remain only where MC fails.
    sing = [i for i, r in enumerate(rows) if np.all(r[:, 8] != COV_MODE_FULL)]
    if sing and mc_k > 0:
        mc = mc_cov_rows([srs[i] for i in sing], n_peaks, M, lm_config,
                         k=mc_k, device=z.device,
                         x_start=x64[sing].cpu().numpy())
        for i, r_mc in zip(sing, mc):
            if (r_mc is not None and np.all(r_mc[:, 0] > 1e-6)
                    and np.all(r_mc[:, 1] > 1e-9)):
                rows[i][:, [0, 1, 2, 3, 4, 5]] = r_mc[:, [0, 1, 2, 3, 4, 5]]
                rows[i][:, 8] = COV_MODE_MC
    return rows


def _region_seed(sr: SeededRegion) -> int:
    """Deterministic RNG seed from a region's own content (pool batching and
    thread/process producers then give identical MC draws)."""
    h = zlib.crc32(np.ascontiguousarray(sr.z_values).tobytes())
    h = zlib.crc32(np.ascontiguousarray(sr.pixels_y).tobytes(), h)
    return zlib.crc32(np.ascontiguousarray(sr.pixels_z).tobytes(), h)


def mc_cov_rows(
    srs: List[SeededRegion],
    n_peaks: int,
    M: int,
    lm_config: "LMConfig | None",
    *,
    k: int = 16,
    device: torch.device | None = None,
    x_start: np.ndarray | None = None,
) -> List[np.ndarray | None]:
    """Empirical input-noise sigma for regions too small for a covariance.

    Each region is refit ``k`` times from its production seed ``x0`` within
    the same bounds, on ``z + N(0, var)`` noise, with the production LM (and
    the Adam fallback for non-converged refits). Returns per region a
    ``(n_peaks, N_COV_COLS)`` array whose cols 0-5 hold the sample sigma of
    R, Eta, (their correlation), Imax, IntegratedIntensity, BG; ``None`` if
    too few refits survive. Float64 throughout.
    """
    from midas_peakfit.uncertainty import N_COV_COLS

    if not srs:
        return []
    base = (lm_config or LMConfig()).__dict__
    cfg = LMConfig(**{**base, "compute_uncertainty": False,
                      **({"max_iter": int(base["sigma_mc_max_iter"])}
                         if base.get("sigma_mc_max_iter", 0) else {})})
    B = len(srs)
    N = 1 + 8 * n_peaks
    warm = cfg.sigma_mc_start == "fit" and x_start is not None
    if cfg.sigma_mc_start not in ("seed", "fit"):
        raise ValueError(f"sigma_mc_start must be 'seed' or 'fit', got {cfg.sigma_mc_start!r}")
    z = np.zeros((B * k, M))
    Rs = np.zeros((B * k, M))
    Et = np.zeros((B * k, M))
    pm = np.zeros((B * k, M))
    x0 = np.zeros((B * k, N))
    lo = np.zeros((B * k, N))
    hi = np.zeros((B * k, N))
    for b, sr in enumerate(srs):
        n = sr.n_pixels
        rng = np.random.default_rng(_region_seed(sr))
        sd = np.sqrt(np.clip(sr.var_values, 0.0, None))
        sl = slice(b * k, (b + 1) * k)
        z[sl, :n] = sr.z_values + rng.standard_normal((k, n)) * sd
        Rs[sl, :n] = sr.Rs
        Et[sl, :n] = sr.Etas
        pm[sl, :n] = 1.0
        x0[sl], lo[sl], hi[sl] = sr.x0, sr.xl, sr.xu
        if warm:
            x0[sl] = x_start[b]
    T = lambda a: torch.from_numpy(a).to(dtype=torch.float64, device=device)
    z_t, R_t, E_t, m_t = T(z), T(Rs), T(Et), T(pm)
    lo_t, hi_t = T(lo), T(hi)
    xf, _, rc, _ = lm_solve(T(x0), lo_t, hi_t, z_t, R_t, E_t, m_t, n_peaks, config=cfg)
    bad = rc != 0
    if bad.any():
        idx = bad.nonzero(as_tuple=False).squeeze(-1)
        xa, _ = adam_polish(xf[idx], lo_t[idx], hi_t[idx], z_t[idx], R_t[idx],
                            E_t[idx], m_t[idx], n_peaks)
        xf[idx] = xa
    ii = integrated_intensity(xf, R_t, E_t, m_t, n_peaks)[0].cpu().numpy()
    xf = xf.cpu().numpy()
    out: List[np.ndarray | None] = []
    for b in range(B):
        xb = xf[b * k:(b + 1) * k]
        ib = ii[b * k:(b + 1) * k]
        ok = np.all(np.isfinite(xb), axis=1)
        if ok.sum() < max(8, k // 2):
            out.append(None)
            continue
        xb, ib = xb[ok], ib[ok]
        # sample std is biased low by c4(K) = sqrt(2/(K-1)) G(K/2)/G((K-1)/2)
        kk = len(xb)
        c4 = math.exp(0.5 * math.log(2.0 / (kk - 1)) + math.lgamma(kk / 2)
                      - math.lgamma((kk - 1) / 2))
        r = np.full((n_peaks, N_COV_COLS), np.nan)
        for p in range(n_peaks):
            base = 1 + 8 * p
            R, E = xb[:, base + 1], xb[:, base + 2]
            r[p, 0], r[p, 1] = R.std(ddof=1) / c4, E.std(ddof=1) / c4
            den = r[p, 0] * r[p, 1]
            r[p, 2] = np.cov(R, E)[0, 1] / den if den > 0 else 0.0
            r[p, 3] = xb[:, base].std(ddof=1) / c4
            r[p, 4] = ib[:, p].std(ddof=1) / c4
            r[p, 5] = xb[:, 0].std(ddof=1) / c4
        out.append(r)
    return out


def _build_unc_rows(sigma_x_b: np.ndarray, n_peaks: int) -> np.ndarray:
    """Format the per-region [N] sigma vector into (n_peaks, 9).

    Column 0: BG sigma (shared, replicated across peaks).
    Columns 1..8: per-peak (Imax, R, Eta, Mu, σGR, σLR, σGEta, σLEta) — matches
    the ``model.split_params`` slot order.
    """
    out = np.zeros((n_peaks, N_UNC_COLS), dtype=np.float64)
    out[:, 0] = float(sigma_x_b[0])  # BG_sigma replicated
    per_peak = sigma_x_b[1:].reshape(n_peaks, 8)
    out[:, 1:9] = per_peak
    return out


def _build_moment_rows(sr: SeededRegion) -> np.ndarray | None:
    """Build the per-peak moment-sensitivity table for one seeded region.

    Returns ``None`` if higher-moment data was not collected (i.e. the seed
    pass ran with ``compute_moments=False``).
    """
    if sr.peak_M2_R is None:
        return None
    n = sr.n_peaks
    out = np.zeros((n, N_MOMENT_COLS), dtype=np.float64)
    out[:, 0] = sr.peak_M0
    out[:, 1] = sr.peak_quality.astype(np.float64)
    # dx = 1.0: R is in pixel units, η is in degree units; both already
    # parameterise the per-pixel coordinate at sampling spacing 1.
    u_M0_R, u_M1_R, u_M2_R = compute_moment_sigma(
        sr.peak_M0, sr.peak_M2_R, sr.peak_M4_R, dx=1.0
    )
    u_M0_E, u_M1_E, u_M2_E = compute_moment_sigma(
        sr.peak_M0, sr.peak_M2_Eta, sr.peak_M4_Eta, dx=1.0
    )
    out[:, 2] = u_M1_R
    out[:, 3] = u_M1_E
    out[:, 4] = u_M2_R
    out[:, 5] = u_M2_E
    return out


def fit_regions(
    seeded: List[SeededRegion],
    *,
    omega: float,
    Ycen: float,
    Zcen: float,
    do_peak_fit: int,
    local_maxima_only: int,
    device: torch.device,
    dtype: torch.dtype,
    lm_config: LMConfig = LMConfig(),
    use_adam_fallback: bool = True,
    spot_id_start: int = 1,
) -> Tuple[List[FitOutput], int]:
    """Fit a list of seeded regions; emit one ``FitOutput`` per region.

    Returns ``(outputs, next_spot_id_start)``.

    If ``do_peak_fit == 0`` or ``local_maxima_only == 1``, the fit is skipped
    and rows are filled from initial seed values (matches C semantics).
    """
    outputs: List[FitOutput] = []
    if not seeded:
        return outputs, spot_id_start

    if do_peak_fit == 0 or local_maxima_only == 1:
        # No fitting: emit one row per regional max with seed parameters
        for sr in seeded:
            rows = _emit_seed_only_rows(
                sr,
                omega=omega,
                Ycen=Ycen,
                Zcen=Zcen,
                spot_id_start=spot_id_start,
            )
            outputs.append(
                FitOutput(
                    region_id=sr.region_id,
                    rows=rows,
                    pixel_y=sr.pixels_y.astype(np.int16),
                    pixel_z=sr.pixels_z.astype(np.int16),
                    rows_moment=_build_moment_rows(sr),
                )
            )
            spot_id_start += sr.n_peaks
        return outputs, spot_id_start

    # ── Bucket by (n_peaks, padded_n_pixels) ────────────────────────────
    buckets: Dict[Tuple[int, int], List[SeededRegion]] = defaultdict(list)
    for sr in seeded:
        key = (sr.n_peaks, _pixel_bucket(sr.n_pixels))
        buckets[key].append(sr)

    # ── Fit each bucket via batched LM ──────────────────────────────────
    fitted_per_region: Dict[int, np.ndarray] = {}  # region_id → x_fit (N_total,)
    cost_per_region: Dict[int, float] = {}
    rc_per_region: Dict[int, int] = {}
    sigma_per_region: Dict[int, np.ndarray] = {}  # region_id → sigma_x (N_total,)
    cov_per_region: Dict[int, np.ndarray] = {}  # region_id → rows_cov

    for (n_peaks, M_pad), srs in buckets.items():
        B = len(srs)
        N_params = 1 + 8 * n_peaks
        x_init = torch.zeros((B, N_params), dtype=dtype, device=device)
        lo = torch.zeros((B, N_params), dtype=dtype, device=device)
        hi = torch.zeros((B, N_params), dtype=dtype, device=device)
        z = torch.zeros((B, M_pad), dtype=dtype, device=device)
        Rs = torch.zeros((B, M_pad), dtype=dtype, device=device)
        Etas = torch.zeros((B, M_pad), dtype=dtype, device=device)
        pmask = torch.zeros((B, M_pad), dtype=dtype, device=device)

        for b, sr in enumerate(srs):
            x_init[b] = torch.from_numpy(sr.x0).to(dtype=dtype, device=device)
            lo[b] = torch.from_numpy(sr.xl).to(dtype=dtype, device=device)
            hi[b] = torch.from_numpy(sr.xu).to(dtype=dtype, device=device)
            n = sr.n_pixels
            z[b, :n] = torch.from_numpy(sr.z_values).to(dtype=dtype, device=device)
            Rs[b, :n] = torch.from_numpy(sr.Rs).to(dtype=dtype, device=device)
            Etas[b, :n] = torch.from_numpy(sr.Etas).to(dtype=dtype, device=device)
            pmask[b, :n] = 1.0

        x_fit, c_fit, rc, sigma_x = lm_solve(
            x_init, lo, hi, z, Rs, Etas, pmask, n_peaks, config=lm_config
        )
        sigma_x_np_per_bucket = (
            sigma_x.detach().cpu().numpy() if sigma_x.numel() > 0 else None
        )

        # Adam fallback for non-zero return codes
        if use_adam_fallback:
            non_conv = (rc != 0)
            if non_conv.any():
                idx = non_conv.nonzero(as_tuple=False).squeeze(-1)
                x_a, c_a = adam_polish(
                    x_fit[idx], lo[idx], hi[idx], z[idx], Rs[idx],
                    Etas[idx], pmask[idx], n_peaks,
                )
                # Adam result replaces LM result; mark with rc=-1 (per design)
                x_fit[idx] = x_a
                c_fit[idx] = c_a
                rc[idx] = -1

        cov_rows = input_cov_rows(srs, x_fit, z, Rs, Etas, pmask, n_peaks,
                                  lm_config=lm_config)
        x_fit_np = x_fit.detach().cpu().numpy()
        c_fit_np = c_fit.detach().cpu().numpy()
        rc_np = rc.detach().cpu().numpy()
        for b, sr in enumerate(srs):
            if cov_rows is not None:
                cov_per_region[sr.region_id] = cov_rows[b]
            fitted_per_region[sr.region_id] = x_fit_np[b]
            cost_per_region[sr.region_id] = float(c_fit_np[b])
            rc_per_region[sr.region_id] = int(rc_np[b])
            if sigma_x_np_per_bucket is not None:
                sigma_per_region[sr.region_id] = sigma_x_np_per_bucket[b]

    # ── Compute integrated intensity per region (post-fit) ─────────────
    # Re-batch by bucket (cheaper than per-region) — same buckets as above.
    integrated_per_region: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for (n_peaks, M_pad), srs in buckets.items():
        B = len(srs)
        x = torch.zeros((B, 1 + 8 * n_peaks), dtype=dtype, device=device)
        Rs = torch.zeros((B, M_pad), dtype=dtype, device=device)
        Etas = torch.zeros((B, M_pad), dtype=dtype, device=device)
        pmask = torch.zeros((B, M_pad), dtype=dtype, device=device)

        for b, sr in enumerate(srs):
            x[b] = torch.from_numpy(fitted_per_region[sr.region_id]).to(
                dtype=dtype, device=device
            )
            n = sr.n_pixels
            Rs[b, :n] = torch.from_numpy(sr.Rs).to(dtype=dtype, device=device)
            Etas[b, :n] = torch.from_numpy(sr.Etas).to(dtype=dtype, device=device)
            pmask[b, :n] = 1.0

        ii, np_ = integrated_intensity(x, Rs, Etas, pmask, n_peaks)
        ii_np = ii.detach().cpu().numpy()
        np_np = np_.detach().cpu().numpy()
        for b, sr in enumerate(srs):
            integrated_per_region[sr.region_id] = (
                ii_np[b][: sr.n_peaks],
                np_np[b][: sr.n_peaks],
            )

    # ── Build the per-region rows ──────────────────────────────────────
    for sr in seeded:
        x_fit = fitted_per_region[sr.region_id]
        cost_v = cost_per_region[sr.region_id]
        rc_v = rc_per_region[sr.region_id]
        ii, n_pix_per_peak = integrated_per_region[sr.region_id]

        # Slice fitted parameters
        bg_f = float(x_fit[0])
        per_peak = x_fit[1:].reshape(sr.n_peaks, 8)
        Imax_f = per_peak[:, 0]
        R_f = per_peak[:, 1]
        Eta_f = per_peak[:, 2]
        Mu_f = per_peak[:, 3]
        sgR_f = per_peak[:, 4]
        slR_f = per_peak[:, 5]
        sgE_f = per_peak[:, 6]
        slE_f = per_peak[:, 7]

        rmse = float(np.sqrt(max(cost_v, 0.0)))

        rows = build_peak_rows(
            spot_id_start=spot_id_start,
            omega=omega,
            Ycen=Ycen,
            Zcen=Zcen,
            n_peaks_in_region=sr.n_peaks,
            n_pixels_in_region=sr.n_pixels,
            raw_sum_intensity=sr.raw_sum,
            mask_touched=sr.mask_touched,
            return_code=rc_v,
            fit_rmse=rmse,
            bg=bg_f,
            Imax=Imax_f,
            R=R_f,
            Eta=Eta_f,
            sigmaGR=sgR_f,
            sigmaLR=slR_f,
            sigmaGEta=sgE_f,
            sigmaLEta=slE_f,
            Mu=Mu_f,
            integrated_intensity=ii,
            n_pixels_per_peak=n_pix_per_peak,
            maxY=sr.maxY,
            maxZ=sr.maxZ,
            raw_imax=sr.maxima_values,
        )
        rows_unc = None
        if sr.region_id in sigma_per_region:
            rows_unc = _build_unc_rows(
                sigma_per_region[sr.region_id], sr.n_peaks
            )
        outputs.append(
            FitOutput(
                region_id=sr.region_id,
                rows=rows,
                pixel_y=sr.pixels_y.astype(np.int16),
                pixel_z=sr.pixels_z.astype(np.int16),
                rows_unc=rows_unc,
                rows_moment=_build_moment_rows(sr),
                rows_cov=cov_per_region.get(sr.region_id),
            )
        )
        spot_id_start += sr.n_peaks

    return outputs, spot_id_start


def _emit_seed_only_rows(
    sr: SeededRegion,
    *,
    omega: float,
    Ycen: float,
    Zcen: float,
    spot_id_start: int,
) -> np.ndarray:
    """For ``doPeakFit=0`` or ``localMaximaOnly=1``: row per regional max with
    seed-only values (no fitted widths)."""
    n_peaks = sr.n_peaks
    # Seed values from x0
    bg = float(sr.x0[0])
    per_peak = sr.x0[1:].reshape(n_peaks, 8)
    return build_peak_rows(
        spot_id_start=spot_id_start,
        omega=omega,
        Ycen=Ycen,
        Zcen=Zcen,
        n_peaks_in_region=n_peaks,
        n_pixels_in_region=sr.n_pixels,
        raw_sum_intensity=sr.raw_sum,
        mask_touched=sr.mask_touched,
        return_code=0,
        fit_rmse=0.0,
        bg=bg,
        Imax=per_peak[:, 0],
        R=per_peak[:, 1],
        Eta=per_peak[:, 2],
        sigmaGR=per_peak[:, 4],
        sigmaLR=per_peak[:, 5],
        sigmaGEta=per_peak[:, 6],
        sigmaLEta=per_peak[:, 7],
        Mu=per_peak[:, 3],
        integrated_intensity=sr.maxima_values,  # placeholder = peak intensity
        n_pixels_per_peak=np.ones(n_peaks, dtype=np.int32),
        maxY=sr.maxY,
        maxZ=sr.maxZ,
        raw_imax=sr.maxima_values,
    )


__all__ = ["FitOutput", "fit_regions", "input_cov_rows", "mc_cov_rows", "N_UNC_COLS", "N_MOMENT_COLS"]
