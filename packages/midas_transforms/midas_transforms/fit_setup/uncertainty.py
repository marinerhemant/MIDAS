"""Input-uncertainty propagation through fit_setup (detector px -> lab).

``fit_setup`` maps each merged spot's (YCen px, ZCen px, Omega) to the lab
frame: omega timing corrections (tGap/tInt, detector readout), then
tilt + spatial distortion (``apply_tilt_distortion``) and the wedge
correction. This module re-evaluates that same chain in torch at each final
spot's stored inputs (InputAllExtraInfoFittingAll: YRawPx, ZRawPx,
OmegaIni), takes its Jacobian by autograd, and carries the merged-spot
covariance (``MergedSpotsSigma.csv``, keyed by OrigSpotID) to

    Cov(YLab, ZLab, Omega) = J Cov(Ypx, Zpx, Omega_merged) J^T

Output ``SpotsSigma.csv`` (one row per final SpotID, the ID used by
InputAll / Spots.bin / indexing / refinement / process_grains):

    SpotID OrigSpotID sigmaYLab_um sigmaZLab_um rhoYZ sigmaOme_deg rhoYOme
    rhoZOme sigmaIntInt nFrames minMargin covMode omeQuant_deg

The forward chain is checked against the stored YLab/ZLab/Omega before the
Jacobian is trusted (``max_forward_err_um``).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch

from .transform import apply_tilt_distortion, correct_wedge_full, correct_wedge_no_op

SPOT_SIGMA_COLUMNS = ("SpotID", "OrigSpotID", "sigmaYLab_um", "sigmaZLab_um", "rhoYZ",
                      "sigmaOme_deg", "rhoYOme", "rhoZOme", "sigmaIntInt", "nFrames",
                      "minMargin", "covMode", "omeQuant_deg")
SPOT_SIGMA_FILE = "SpotsSigma.csv"

# InputAllExtraInfoFittingAll columns used
_X_YLAB, _X_ZLAB, _X_OME, _X_SPOTID = 0, 1, 2, 4
_X_OMEINI, _X_YRAW, _X_ZRAW, _X_ORIG = 8, 11, 12, 18


def _p_v1(zp) -> np.ndarray:
    from midas_distortion import v1_to_v2_coeffs, v2_to_v1_coeffs
    c2 = zp.dist_coeffs_v2
    if c2 is None:
        c2 = v1_to_v2_coeffs(np.array([getattr(zp, f"p{i}") for i in range(15)],
                                      dtype=np.float64))
    return np.asarray(v2_to_v1_coeffs(np.asarray(c2, dtype=np.float64)))


def omega_correction_partials(Y_px: np.ndarray, Z_px: np.ndarray, zp):
    """d OmegaIni / d (Ypx, Zpx) of fit_setup's omega timing corrections."""
    dY = np.zeros_like(Y_px)
    dZ = np.zeros_like(Z_px)
    tg, ti = float(zp.tGap), float(zp.tInt)
    n = zp.NrPixels if zp.NrPixels > 0 else 1
    if tg + ti != 0:
        f = tg / (tg + ti) * float(zp.OmegaStep)
        # Omega -= f * (1 - |2Z - n| / n)  ->  dOmega/dZ = f * 2 sign(2Z - n) / n
        dZ += f * 2.0 * np.sign(2 * Z_px - n) / n
    shift = float(getattr(zp, "OmegaReadoutShift", 0.0) or 0.0)
    if shift:
        axis = int(getattr(zp, "OmegaReadoutAxis", 0) or 0)
        shape = int(getattr(zp, "OmegaReadoutShape", 0) or 0)
        nn = (zp.NrPixelsY or zp.NrPixels) if axis == 1 else (zp.NrPixelsZ or zp.NrPixels)
        cen = float(getattr(zp, "OmegaReadoutCentre", 0.0) or 0.0)
        c = cen if cen > 0 else nn / 2.0
        x = Y_px if axis == 1 else Z_px
        if shape == 0:   # g = 1 - |x - c| / (n/2); Omega -= shift * g
            d = shift * np.sign(x - c) / (nn / 2.0)
            (dY if axis == 1 else dZ)[:] += d
        # shape 1 (split halves) is piecewise constant: zero derivative
    return dY, dZ


def lab_jacobian(Y_px, Z_px, omega_ini, zp, *, refine=None, dtype=torch.float64,
                 residual_corr_map=None):
    """Forward (YLab, ZLab, Omega) and d(out)/d(Ypx, Zpx, OmegaIni): (n,3), (n,3,3)."""
    T = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64), dtype=dtype)
    y = T(Y_px).requires_grad_(True)
    z = T(Z_px).requires_grad_(True)
    om = T(omega_ini).requires_grad_(True)
    Lsd, BCy, BCz = zp.Lsd, zp.YCen, zp.ZCen
    ty, tz = zp.ty, zp.tz
    if refine is not None:
        Lsd, BCy, BCz, ty, tz = refine.Lsd, refine.BC_y, refine.BC_z, refine.ty, refine.tz
    rho_d = zp.RhoD if zp.RhoD > 0 else zp.MaxRingRad
    sc = lambda v: torch.tensor(float(v), dtype=dtype)
    Yl, Zl = apply_tilt_distortion(
        y, z, Lsd=sc(Lsd), BC_y=sc(BCy), BC_z=sc(BCz), tx=sc(zp.tx), ty=sc(ty),
        tz=sc(tz), p_coeffs=torch.as_tensor(_p_v1(zp), dtype=dtype),
        px=sc(zp.PixelSize), rho_d=sc(rho_d), residual_corr_map=residual_corr_map)
    if abs(zp.Wedge) < 1e-10:
        Yw, Zw, Ow, _, _ = correct_wedge_no_op(Yl, Zl, sc(Lsd), om)
    else:
        Yw, Zw, Ow, _, _ = correct_wedge_full(Yl, Zl, sc(Lsd), om,
                                              sc(zp.Wavelength), sc(zp.Wedge))
    outs = (Yw, Zw, Ow)
    J = np.zeros((len(Y_px), 3, 3))
    for i, o in enumerate(outs):
        g = torch.autograd.grad(o.sum(), (y, z, om), retain_graph=i < 2,
                                allow_unused=True)
        for j, gj in enumerate(g):
            if gj is not None:
                J[:, i, j] = gj.detach().numpy()
    fwd = np.stack([o.detach().numpy() for o in outs], axis=1)
    return fwd, J


def spot_lab_sigmas(extra: np.ndarray, merged_sigma: np.ndarray, zp, *, refine=None,
                    residual_corr_map=None, max_forward_err_um: float = 1e-3):
    """Per final spot lab-frame sigma from the merged-spot sigma table."""
    extra = np.asarray(extra, dtype=np.float64)
    kept = (extra[:, _X_SPOTID] > 0) & np.isfinite(extra[:, _X_YRAW])
    kept &= ~((extra[:, _X_YLAB] == 0) & (extra[:, _X_ZLAB] == 0))
    X = extra[kept]
    Yp, Zp, Oi = X[:, _X_YRAW], X[:, _X_ZRAW], X[:, _X_OMEINI]
    fwd, J = lab_jacobian(Yp, Zp, Oi, zp, refine=refine,
                          residual_corr_map=residual_corr_map)
    err = np.abs(fwd[:, :2] - X[:, [_X_YLAB, _X_ZLAB]]).max() if len(X) else 0.0
    if err > max_forward_err_um:
        raise RuntimeError(
            f"fit_setup sigma: re-evaluated lab coordinates differ from "
            f"InputAllExtraInfoFittingAll by {err:.3g} um; geometry mismatch, "
            f"refusing to propagate")
    dOy, dOz = omega_correction_partials(Yp, Zp, zp)
    # chain: inputs (Ypx, Zpx, Omega_merged) -> (Ypx, Zpx, OmegaIni) -> lab
    A = np.zeros((len(X), 3, 3))
    A[:, 0, 0] = A[:, 1, 1] = A[:, 2, 2] = 1.0
    A[:, 2, 0], A[:, 2, 1] = dOy, dOz        # partials already of OmegaIni
    Jt = J @ A
    lut = {int(r[0]): r for r in merged_sigma}
    out = np.full((len(X), len(SPOT_SIGMA_COLUMNS)), np.nan)
    out[:, 0] = X[:, _X_SPOTID]
    out[:, 1] = X[:, _X_ORIG]
    for i, oid in enumerate(X[:, _X_ORIG].astype(np.int64)):
        m = lut.get(int(oid))
        if m is None:
            continue
        out[i, 8:13] = m[7:12]
        sY, sZ, rYZ, sO, rYO, rZO = m[1], m[2], m[3], m[4], m[5], m[6]
        if not np.all(np.isfinite([sY, sZ, sO])):
            continue
        s = np.array([sY, sZ, sO])
        R = np.array([[1, rYZ, rYO], [rYZ, 1, rZO], [rYO, rZO, 1]])
        C = Jt[i] @ (np.outer(s, s) * R) @ Jt[i].T
        d = np.sqrt(np.clip(np.diag(C), 0, None))
        out[i, 2], out[i, 3], out[i, 5] = d
        out[i, 4] = C[0, 1] / (d[0] * d[1]) if d[0] * d[1] > 0 else 0.0
        out[i, 6] = C[0, 2] / (d[0] * d[2]) if d[0] * d[2] > 0 else 0.0
        out[i, 7] = C[1, 2] / (d[1] * d[2]) if d[1] * d[2] > 0 else 0.0
    return out


def write_spot_sigma_csv(path, arr):
    fmt = ["%d", "%d"] + ["%.10g"] * 7 + ["%d", "%.6g", "%d", "%.6g"]
    a = arr.copy()
    a[:, 9] = np.nan_to_num(a[:, 9], nan=0)
    a[:, 11] = np.nan_to_num(a[:, 11], nan=2)
    np.savetxt(path, a, fmt=fmt, header=" ".join(SPOT_SIGMA_COLUMNS), comments="")


def read_spot_sigma_csv(path) -> np.ndarray:
    return np.loadtxt(path, skiprows=1, ndmin=2)


def write_spot_sigmas_if_available(out_dir: Union[str, Path], zp, fit_setup_result,
                                   *, residual_corr_map=None) -> Optional[Path]:
    """Write ``SpotsSigma.csv`` when ``MergedSpotsSigma.csv`` is present."""
    from ..merge.uncertainty import SIGMA_FILE, read_merged_sigma_csv
    out_dir = Path(out_dir)
    ms = out_dir / SIGMA_FILE
    if not ms.exists() or fit_setup_result is None:
        stale = out_dir / SPOT_SIGMA_FILE
        if not ms.exists() and stale.exists():
            stale.unlink()
            print(f"[fit_setup] removed {stale} left by an earlier run "
                  f"(no {SIGMA_FILE}: no input sigma this run)")
        return None
    extra = fit_setup_result.extra.detach().cpu().numpy()
    arr = spot_lab_sigmas(extra, read_merged_sigma_csv(ms), zp,
                          refine=fit_setup_result.refine_result,
                          residual_corr_map=residual_corr_map)
    p = out_dir / SPOT_SIGMA_FILE
    write_spot_sigma_csv(p, arr)
    return p


__all__ = ["SPOT_SIGMA_COLUMNS", "SPOT_SIGMA_FILE", "lab_jacobian",
           "omega_correction_partials", "read_spot_sigma_csv", "spot_lab_sigmas",
           "write_spot_sigma_csv", "write_spot_sigmas_if_available"]
