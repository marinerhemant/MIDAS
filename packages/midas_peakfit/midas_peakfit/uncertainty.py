"""Per-parameter uncertainty from the inverse Hessian at LM convergence.

For least-squares with Gaussian residuals, the parameter covariance is

    Cov_u = σ_r² × (J^T J)^{-1}

where J = ∂r/∂u is the residual Jacobian at the converged point and
σ_r² = (r·r) / max(M_eff − N, 1) is the residual-variance estimator
(M_eff is the count of unmasked pixels per region).

We optimize in unbounded ``u`` space (sigmoid reparameterization) but report
σ in the bounded ``x`` space the user thinks in. Because the reparam is
element-wise

    x_i = lo_i + (hi_i − lo_i) × σ(u_i)

the Jacobian D = ∂x/∂u is diagonal, and

    Cov_x = D × Cov_u × D     →     σ_x[i] = |D_ii| × √diag(Cov_u)[i]

When a parameter is pinned to a bound, σ(u) saturates and D_ii → 0; we
report σ_x = 0 there (the model has no informational degrees of freedom
left in that direction). When (J^T J) is rank-deficient (degenerate peaks,
zero curvature direction) Cholesky fails and we report σ_x = NaN.

This is a frequentist 1-σ standard error under Gaussian-residual /
Cramér–Rao assumptions. Validity at low photon counts and on strongly
overlapping peaks should be checked empirically (see paper §5.1).

This module also exposes a complementary, **model-free** sensitivity from
the first three angular moments — the shot-noise-limited σ derived in
Modregger et al., J. Appl. Cryst. 58, 1653 (2025). The two estimators are
independent: the Hessian σ is the Cramér–Rao bound under the
Pseudo-Voigt model; the moment σ assumes only Poisson statistics on the
pixel counts. They should agree to within the constant ~1.5× factor
documented in the paper for any well-behaved single peak.
"""
from __future__ import annotations

from typing import Tuple, Union

import numpy as np
import torch


# Photon-count regime thresholds per Modregger et al. 2025 (§3 + Appendix A
# of the midas-peakfit paper). M_0 ≳ 25 is the regime in which both
# moment-based and Hessian-based σ are well-calibrated; below ~5 photons
# per peak both estimators become systematically optimistic and a
# likelihood-based treatment is required.
QUALITY_OK = 0           # M_0 ≥ M0_MARGINAL_THRESHOLD
QUALITY_MARGINAL = 1     # M0_DEEP_POISSON_THRESHOLD ≤ M_0 < M0_MARGINAL_THRESHOLD
QUALITY_DEEP_POISSON = 2  # M_0 < M0_DEEP_POISSON_THRESHOLD

M0_DEEP_POISSON_THRESHOLD = 5.0
M0_MARGINAL_THRESHOLD = 25.0


def compute_moment_sigma(
    M0: Union[np.ndarray, float],
    M2: Union[np.ndarray, float],
    M4: Union[np.ndarray, float],
    dx: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shot-noise-limited 1-σ uncertainty for the first three angular moments.

    Closed-form result from Modregger et al., J. Appl. Cryst. 58, 1653 (2025),
    equations (6)–(8). Applies to a 1-D photon-count distribution sampled at
    spacing ``dx``:

        u(M_0) = sqrt(dx · M_0)
        u(M_1) = sqrt(dx · M_2 / M_0)
        u(M_2) = sqrt(dx · (M_4 − M_2^2) / M_0)

    These are the photon-shot-noise floor under Poisson statistics — the
    smallest uncertainty achievable on a single diffraction frame. Valid
    when M_0 ≳ 25; for lower counts use a Poisson-likelihood treatment.

    Parameters
    ----------
    M0, M2, M4 : array-like or float
        Zeroth, second, and fourth moments of the (background-subtracted)
        per-peak intensity distribution along the axis of interest. Shapes
        must broadcast; M_0 is in photon counts, M_2 in ``dx``-units²,
        M_4 in ``dx``-units⁴.
    dx : float, default 1.0
        Sampling spacing (e.g. detector pixel size in pixels, or angular
        pixel width in radians/degrees). The returned uncertainties carry
        the same units as M_1 / sqrt(M_2) along that axis.

    Returns
    -------
    u_M0, u_M1, u_M2 : ndarrays (or floats)
        Shot-noise 1-σ uncertainties on M_0, M_1, M_2. ``np.nan`` where
        M_0 ≤ 0 (no signal — formulas not applicable).

    Notes
    -----
    The argument of the square root in u(M_2), namely ``M_4 − M_2^2``, is
    non-negative by the Cauchy–Schwarz inequality (equivalent to
    kurtosis ≥ 1, see Modregger 2025 §2). We clip tiny negative values
    that arise from floating-point cancellation.
    """
    M0_a = np.asarray(M0, dtype=np.float64)
    M2_a = np.asarray(M2, dtype=np.float64)
    M4_a = np.asarray(M4, dtype=np.float64)

    valid = M0_a > 0.0
    u_M0 = np.where(valid, np.sqrt(dx * np.maximum(M0_a, 0.0)), np.nan)
    # Guard division by zero where M_0 ≤ 0.
    safe_M0 = np.where(valid, M0_a, 1.0)
    u_M1 = np.where(valid, np.sqrt(dx * M2_a / safe_M0), np.nan)
    # M_4 − M_2^2 ≥ 0 in exact arithmetic; clip tiny negative roundoff.
    m4_m2sq = np.maximum(M4_a - M2_a * M2_a, 0.0)
    u_M2 = np.where(valid, np.sqrt(dx * m4_m2sq / safe_M0), np.nan)

    if M0_a.ndim == 0:
        return float(u_M0), float(u_M1), float(u_M2)
    return u_M0, u_M1, u_M2


def classify_peak_quality(
    M0: Union[np.ndarray, float],
) -> Union[np.ndarray, int]:
    """Classify per-peak photon-count regime per Modregger 2025.

    Returns an ``int8`` array (or scalar) with values

        0 = QUALITY_OK            (M_0 ≥ 25 photons — both Hessian and
                                   moment σ are well-calibrated)
        1 = QUALITY_MARGINAL      (5 ≤ M_0 < 25 — σ may be optimistic
                                   by a small constant factor)
        2 = QUALITY_DEEP_POISSON  (M_0 < 5 — Gaussian-residual / inverse-
                                   Hessian assumption breaks down;
                                   downstream code should down-weight
                                   or drop these peaks)

    The thresholds match the ranges discussed in the paper's Appendix A
    "Practical caveats" section.
    """
    M0_a = np.asarray(M0, dtype=np.float64)
    flag = np.where(
        M0_a < M0_DEEP_POISSON_THRESHOLD, QUALITY_DEEP_POISSON,
        np.where(M0_a < M0_MARGINAL_THRESHOLD, QUALITY_MARGINAL, QUALITY_OK),
    ).astype(np.int8)
    if M0_a.ndim == 0:
        return int(flag)
    return flag


def compute_param_sigma(
    u: torch.Tensor,            # [B, N]   — converged params in u-space
    lo: torch.Tensor,           # [B, N]
    hi: torch.Tensor,           # [B, N]
    J: torch.Tensor,            # [B, M, N] — ∂r/∂u at u
    r: torch.Tensor,            # [B, M]    — residual at u
    pixel_mask: torch.Tensor,   # [B, M]    — 1.0 active, 0.0 padded
    *,
    ridge: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (sigma_x, dof) where

      sigma_x  : [B, N] — 1-σ in the bounded x-space (NaN where rank-deficient)
      dof      : [B]    — degrees of freedom (M_eff − N) per region

    Numerical strategy: Cholesky-factor (J^T J + ridge·max_diag·I) and
    invert via two triangular solves to get diag((J^T J)^{-1}).
    """
    B, N = u.shape
    M = r.shape[-1]

    # Active pixel count per region; pixel_mask carries 0/1 with float dtype.
    n_active = pixel_mask.sum(dim=-1)            # [B]
    dof = (n_active - float(N)).clamp(min=1.0)   # [B]

    # σ_r² per region (residual variance estimator).
    rss = (r * r).sum(dim=-1)                    # [B]
    sigma_r2 = rss / dof                          # [B]

    # J^T J. Match the precision policy used in lm.py: assemble in fp32 with
    # TF32 matmul on CUDA, cast to fp64 for Cholesky stability. On CPU or
    # when J is fp32 we just use the native dtype.
    if J.device.type == "cuda" and J.dtype == torch.float64:
        J32 = J.float()
        Jt32 = J32.transpose(-1, -2)
        H = (Jt32 @ J32).double()
    else:
        Jt = J.transpose(-1, -2)
        H = Jt @ J

    # Tiny diagonal ridge so a numerically rank-deficient Hessian still
    # gives a finite Cholesky. The ridge is scaled by max(diag(H)) so it's
    # invariant to overall problem scale.
    diagH = torch.diagonal(H, dim1=-2, dim2=-1)   # [B, N]
    max_diag = diagH.amax(dim=-1).clamp(min=1.0)  # [B]
    eye = torch.eye(N, dtype=H.dtype, device=H.device)
    H_reg = H + (ridge * max_diag).view(-1, 1, 1) * eye

    L_chol, info = torch.linalg.cholesky_ex(H_reg)        # [B, N, N], [B]
    # cholesky_solve(I, L) gives H_reg^{-1}. The diagonal is what we need.
    inv_H = torch.cholesky_solve(eye.expand(B, -1, -1), L_chol)  # [B, N, N]
    diag_invH = torch.diagonal(inv_H, dim1=-2, dim2=-1)          # [B, N]

    # Cov_u = σ_r² × (J^T J)^{-1}; we only need its diagonal.
    var_u = sigma_r2.unsqueeze(-1) * diag_invH               # [B, N]
    # Numerical noise can drop var_u slightly negative for tightly-converged
    # near-singular directions; clamp.
    var_u = var_u.clamp(min=0.0)
    sigma_u = var_u.sqrt()

    # Map to x-space: |dx/du| = (hi − lo) × σ(u) × (1 − σ(u)).
    s = torch.sigmoid(u)
    dxdu = (hi - lo) * s * (1.0 - s)             # [B, N]
    sigma_x = dxdu.abs() * sigma_u

    # Mark singular regions as NaN.
    bad = info != 0
    if bad.any():
        sigma_x[bad] = float("nan")

    return sigma_x, dof


def peak_param_sigma_to_lab_sigma(
    R: np.ndarray,
    Eta_deg: np.ndarray,
    sigma_R_px: np.ndarray,
    sigma_Eta_deg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert per-peak ``(σ_R, σ_Eta)`` to per-peak ``(σ_y_pix, σ_z_pix)``.

    ``compute_param_sigma`` returns Laplace σ on the peak parameters
    (radial position ``R`` in pixel units, azimuthal angle ``Eta`` in
    degrees, plus shape parameters). Downstream consumers (grain
    refinement, calibration-uncertainty propagation) need σ on the
    *detector-frame* spot position ``(y_pixel, z_pixel)``. The map is

        y_pixel − y_BC = −R · cos(Eta · π/180)
        z_pixel − z_BC = −R · sin(Eta · π/180)

    so the per-coord Jacobian is

        ∂y/∂R    = −cos(Eta)             ∂y/∂Eta = +R · sin(Eta) · π/180
        ∂z/∂R    = −sin(Eta)             ∂z/∂Eta = −R · cos(Eta) · π/180

    Treating ``σ_R`` and ``σ_Eta`` as independent (diagonal Laplace cov,
    the default Cramér–Rao output of :func:`compute_param_sigma`), the
    detector-frame standard deviations are

        σ_y² = cos²(Eta) · σ_R² + (R sin(Eta) · π/180)² · σ_Eta²
        σ_z² = sin²(Eta) · σ_R² + (R cos(Eta) · π/180)² · σ_Eta²

    Parameters
    ----------
    R : array_like (N,)            Peak radial position in pixels.
    Eta_deg : array_like (N,)      Peak azimuthal angle in degrees.
    sigma_R_px : array_like (N,)   1-σ on R in pixels.
    sigma_Eta_deg : array_like (N,)  1-σ on Eta in degrees.

    Returns
    -------
    (sigma_y_pix, sigma_z_pix) : tuple of arrays (N,)
        Per-peak Laplace standard deviation on the lab-frame pixel
        coordinates.
    """
    R = np.asarray(R, dtype=np.float64)
    Eta = np.asarray(Eta_deg, dtype=np.float64)
    sR = np.asarray(sigma_R_px, dtype=np.float64)
    sE = np.asarray(sigma_Eta_deg, dtype=np.float64)
    if not (R.shape == Eta.shape == sR.shape == sE.shape):
        raise ValueError(
            f"Inputs must be 1-D arrays of the same length; got "
            f"R={R.shape}, Eta={Eta.shape}, sR={sR.shape}, sE={sE.shape}"
        )
    deg2rad = np.pi / 180.0
    c = np.cos(Eta * deg2rad)
    s = np.sin(Eta * deg2rad)
    var_y = (c * sR) ** 2 + (R * s * deg2rad * sE) ** 2
    var_z = (s * sR) ** 2 + (R * c * deg2rad * sE) ** 2
    return np.sqrt(var_y), np.sqrt(var_z)


def export_lab_frame_sigma_file(
    allpeaks_ps_path: "str | Path",
    allpeaks_ps_unc_path: "str | Path",
    out_path: "str | Path",
    *,
    R_col: int = 8,
    Eta_col: int = 9,
    sigma_R_col_in_unc: int = 2,    # BG(0) + Imax(1) + R(2)
    sigma_Eta_col_in_unc: int = 3,  # BG(0) + Imax(1) + R(2) + Eta(3)
) -> int:
    """Read ``AllPeaks_PS.bin`` + ``AllPeaks_PS_unc.bin`` and write a
    per-peak ``(σ_y_pix, σ_z_pix)`` sidecar ready for downstream consumers.

    Output layout (numpy ``.npz``)::

        np.load(out_path) → {
            "spot_id":    (N,) int64,        # one-based, matches Spots.bin
            "frame_nr":   (N,) int32,
            "y_pixel":    (N,) float64,      # raw centroid (R, Eta) → lab pix
            "z_pixel":    (N,) float64,
            "sigma_y":    (N,) float64,      # Laplace centroid σ (pixels)
            "sigma_z":    (N,) float64,
        }

    The frame omega σ is *not* produced by peak fitting (omega comes from
    the frame index, not a fit parameter). Downstream consumers should use
    ``ω_step / 2`` as the omega uncertainty floor or an empirical estimate
    from per-grain refinement residuals.

    Column numbers default to the layout in
    :mod:`midas_peakfit.postfit` (29-col ``rows`` for ``AllPeaks_PS.bin``
    and 9-col ``rows_unc`` for ``AllPeaks_PS_unc.bin``).
    """
    raise NotImplementedError(
        "export_lab_frame_sigma_file: scaffold — fill in the binary readers "
        "for AllPeaks_PS.bin / AllPeaks_PS_unc.bin per the layout in "
        "midas_peakfit/output.py, then call peak_param_sigma_to_lab_sigma "
        "on the (R, Eta, σ_R, σ_Eta) per-peak arrays and write the .npz."
    )


# ─── Input-sigma (per-pixel) covariance propagation ─────────────────────────
#
# Per-peak sidecar ``AllPeaks_PS_cov.bin`` layout (``N_COV_COLS`` doubles):
#   0 sigma_R      [px]       1 sigma_Eta [deg]     2 rho(R, Eta)
#   3 sigma_Imax   [counts]   4 sigma_IntegratedIntensity [counts]
#   5 sigma_BG     [counts]   6 chi2_nu of the region under the input sigma
#   7 detection margin: (raw IMax - threshold) / sigma at the max pixel
#   8 cov mode: 0 = all 1+8P parameters free; 1 = peak shape (Mu and the four
#     widths) held at the fitted values because the region has too few
#     pixels to constrain it (n_pixels < N + COV_MIN_DOF); 2 = singular (NaN);
#     3 = mc: a region too small for any fit covariance gets an empirical
#     sigma from K noisy refits (noise drawn from the input sigma; same seed
#     and bounds as the production fit); see ``fit.mc_cov_rows``
N_COV_COLS = 9
COV_MIN_DOF = 3
COV_MODE_FULL, COV_MODE_SHAPE_FIXED, COV_MODE_SINGULAR, COV_MODE_MC = 0, 1, 2, 3


def shape_fixed_free_mask(n_peaks: int) -> np.ndarray:
    """Free-parameter mask with only bg and each peak's Imax, R, Eta free."""
    m = np.zeros(1 + 8 * n_peaks, dtype=bool)
    m[0] = True
    for k in range(n_peaks):
        m[1 + 8 * k: 4 + 8 * k] = True
    return m


def _model_jacobian_x(x, Rs, Etas, n_peaks):
    """d model / d x (bounded space) for a batch: [B, M, N] (forward mode)."""
    from torch.func import jacfwd, vmap

    from midas_peakfit.model import forward_pseudo_voigt

    def f(xb, rb, eb):
        return forward_pseudo_voigt(xb[None], rb[None], eb[None], n_peaks)[0]

    return vmap(jacfwd(f), in_dims=(0, 0, 0))(x, Rs, Etas)


def _ii_jacobian_x(x, Rs, Etas, pixel_mask, n_peaks):
    """d IntegratedIntensity / d x: [B, P, N]."""
    from torch.func import jacfwd, vmap

    from midas_peakfit.model import integrated_intensity

    def f(xb, rb, eb, mb):
        return integrated_intensity(xb[None], rb[None], eb[None], mb[None],
                                    n_peaks)[0][0]

    return vmap(jacfwd(f), in_dims=(0, 0, 0, 0))(x, Rs, Etas, pixel_mask)


def _peak_minus_bg_jacobian(x, Rs, Etas, n_peaks):
    """(peak_ik - bg) and its x-Jacobian: ([B, M, P], [B, M, P, N])."""
    from torch.func import jacfwd, vmap

    from midas_peakfit.model import split_params

    def f(xb, rb, eb):
        bg, Imax, R, Eta, Mu, sgR, slR, sgE, slE = split_params(xb, n_peaks)
        dR2 = (rb.unsqueeze(-1) - R.unsqueeze(-2)) ** 2
        dE2 = (eb.unsqueeze(-1) - Eta.unsqueeze(-2)) ** 2
        eps = 1e-12
        L = 1.0 / ((dR2 / (slR * slR + eps) + 1.0) * (dE2 / (slE * slE + eps) + 1.0))
        G = torch.exp(-0.5 * (dR2 / (sgR * sgR + eps) + dE2 / (sgE * sgE + eps)))
        return Imax * (Mu * L + (1.0 - Mu) * G) - bg

    d = vmap(f)(x, Rs, Etas)
    return d, vmap(jacfwd(f))(x, Rs, Etas)


def input_sigma_covariance(
    x: torch.Tensor,           # [B, N]  converged params (bounded x-space)
    z: torch.Tensor,           # [B, M]  observed pixel values
    Rs: torch.Tensor,          # [B, M]
    Etas: torch.Tensor,        # [B, M]
    pixel_mask: torch.Tensor,  # [B, M]  1 active / 0 padded
    pixel_var: torch.Tensor,   # [B, M]  input variance per pixel (counts^2)
    n_peaks: int,
    *,
    free_mask: torch.Tensor | None = None,  # [B, N] bool; None = all free
    ridge: float = 1e-12,
    ii_model: str = "smooth",
):
    """Propagate a per-pixel input variance to the fitted peak parameters.

    The fit is ordinary (unweighted) least squares, so the linearised
    estimator covariance under pixel noise ``Sigma = diag(pixel_var)`` is the
    sandwich

        Cov_x = (J^T J)^-1  J^T Sigma J  (J^T J)^-1,     J = d model / d x,

    evaluated at the converged ``x``. Unlike :func:`compute_param_sigma` this
    does NOT rescale by the residual variance: the result is the parameter
    scatter the supplied input uncertainty alone would cause (when the input
    sigma is uniform over a region, as for an absolute compressor bound, it
    equals the weighted-LS covariance ``sigma^2 (J^T J)^-1``). Parameters held
    at a bound are reported as if free (linear sensitivity).

    ``free_mask`` holds selected parameters fixed (their rows/columns of the
    covariance are 0): use it when a region has too few pixels to constrain
    the full peak shape -- the fit is then underdetermined and the full
    covariance is meaningless (measured on SZ3 data: regions with fewer than
    1+8P pixels gave predicted sigma ~10x the observed shifts).

    Returns ``(cov_x [B,N,N], sigma_ii [B,P], chi2_nu [B])`` where
    ``sigma_ii`` is the delta-method 1-sigma of each peak's integrated
    intensity and ``chi2_nu = sum(r^2/var) / (n_var - N)`` over pixels with
    ``var > 0`` (how much of the actual residual the input sigma explains;
    ~1 only if the input sigma is the dominant noise).
    """
    from midas_peakfit.model import forward_pseudo_voigt

    B, N = x.shape
    x = x.detach()
    J = _model_jacobian_x(x, Rs, Etas, n_peaks) * pixel_mask.unsqueeze(-1)
    if free_mask is not None:
        fm = free_mask.to(dtype=J.dtype)
        J = J * fm.unsqueeze(-2)
    var = (pixel_var * pixel_mask).clamp(min=0.0)
    Jt = J.transpose(-1, -2)
    H = Jt @ J
    eye = torch.eye(N, dtype=H.dtype, device=H.device)
    if free_mask is not None:
        # unit diagonal on fixed parameters keeps H invertible; their J
        # columns are zero so they decouple and get zero covariance
        H = H + torch.diag_embed(1.0 - fm)
    diagH = torch.diagonal(H, dim1=-2, dim2=-1)
    max_diag = diagH.amax(dim=-1).clamp(min=1e-300)
    L, info = torch.linalg.cholesky_ex(H + (ridge * max_diag).view(-1, 1, 1) * eye)
    Hinv = torch.cholesky_solve(eye.expand(B, -1, -1), L)
    meat = Jt @ (var.unsqueeze(-1) * J)
    cov = Hinv @ meat @ Hinv
    if free_mask is not None:
        cov = cov * (fm.unsqueeze(-1) * fm.unsqueeze(-2))
    cov = 0.5 * (cov + cov.transpose(-1, -2))
    bad = info != 0
    if bad.any():
        cov[bad] = float("nan")

    G = _ii_jacobian_x(x, Rs, Etas, pixel_mask, n_peaks)        # [B, P, N]
    if ii_model == "delta":
        var_ii = torch.einsum("bpn,bnm,bpm->bp", G, cov, G)
    else:
        # MIDAS IntegratedIntensity adds bg on every pixel where
        # peak_ik > bg: a step the plain delta method sees as zero-gradient.
        # Smooth it with the pixel's own propagated spread s_ik
        # (H -> Phi(d/s), d = peak_ik - bg): the coherent part enters the
        # gradient; "+flip" adds the independent flip variance
        # bg^2 * sum_i Phi(1 - Phi).
        bg = x[:, 0]
        d, D = _peak_minus_bg_jacobian(x, Rs, Etas, n_peaks)  # [B,M,P], [B,M,P,N]
        s2 = torch.einsum("bmpn,bnk,bmpk->bmp", D, torch.nan_to_num(cov), D)
        s = s2.clamp(min=1e-300).sqrt()
        t = d / s
        nrm = torch.distributions.Normal(torch.zeros((), dtype=x.dtype),
                                         torch.ones((), dtype=x.dtype))
        pdf = torch.exp(nrm.log_prob(t))
        cdf = nrm.cdf(t)
        m = pixel_mask.unsqueeze(-1)
        Gs = G + torch.einsum("bmp,bmpn->bpn",
                              m * bg.view(-1, 1, 1) * pdf / s, D)
        var_ii = torch.einsum("bpn,bnm,bpm->bp", Gs, cov, Gs)
        if ii_model == "smooth+flip":
            var_ii = var_ii + (bg.view(-1, 1) ** 2) * (m * cdf * (1 - cdf)).sum(-2)
    var_ii = var_ii.clamp(min=0.0)

    with torch.no_grad():
        r = (forward_pseudo_voigt(x, Rs, Etas, n_peaks) - z) * pixel_mask
        has = (var > 0) & (pixel_mask > 0)
        chi2 = torch.where(has, r * r / torch.where(has, var, torch.ones_like(var)),
                           torch.zeros_like(r)).sum(-1)
        n_free = float(N) if free_mask is None else free_mask.sum(-1).to(x.dtype)
        dof = (has.sum(-1).to(x.dtype) - n_free).clamp(min=1.0)
    return cov, var_ii.sqrt(), chi2 / dof


def build_cov_rows(cov_b: np.ndarray, sigma_ii_b: np.ndarray, chi2_b: float,
                   n_peaks: int, maxima_values: np.ndarray, threshold: float,
                   peak_var: np.ndarray, mode: int = COV_MODE_FULL) -> np.ndarray:
    """Format one region's covariance into ``(n_peaks, N_COV_COLS)`` rows."""
    out = np.full((n_peaks, N_COV_COLS), np.nan, dtype=np.float64)
    if not np.all(np.isfinite(cov_b)):
        mode = COV_MODE_SINGULAR
    d = np.sqrt(np.clip(np.diag(cov_b), 0.0, None))
    for k in range(n_peaks):
        b = 1 + 8 * k
        iI, iR, iE = b, b + 1, b + 2
        out[k, 0] = d[iR]
        out[k, 1] = d[iE]
        den = d[iR] * d[iE]
        out[k, 2] = cov_b[iR, iE] / den if den > 0 else 0.0
        out[k, 3] = d[iI]
        out[k, 4] = sigma_ii_b[k]
        out[k, 5] = d[0]
        out[k, 6] = chi2_b
        if not (d[iR] > 1e-6 and d[iE] > 1e-9):
            # a vanishing centroid sigma means the centre is not identified
            # (degenerate shape, e.g. width collapsed): report as singular
            out[k, :6] = np.nan
            out[k, 8] = COV_MODE_SINGULAR
    with np.errstate(divide="ignore", invalid="ignore"):
        sd = np.sqrt(np.asarray(peak_var, dtype=np.float64))
        out[:, 7] = np.where(sd > 0, (np.asarray(maxima_values) - threshold) / sd,
                             np.inf)
    out[:, 8] = np.where(np.isnan(out[:, 8]), float(mode), out[:, 8])
    return out


__all__ = [
    "N_COV_COLS",
    "COV_MIN_DOF",
    "shape_fixed_free_mask",
    "input_sigma_covariance",
    "build_cov_rows",
    "compute_param_sigma",
    "compute_moment_sigma",
    "classify_peak_quality",
    "peak_param_sigma_to_lab_sigma",
    "export_lab_frame_sigma_file",
    "QUALITY_OK",
    "QUALITY_MARGINAL",
    "QUALITY_DEEP_POISSON",
    "M0_DEEP_POISSON_THRESHOLD",
    "M0_MARGINAL_THRESHOLD",
]
