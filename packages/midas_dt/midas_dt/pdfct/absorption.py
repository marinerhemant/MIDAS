"""Self-absorption in PDF tomography, two ways.

:func:`apply_absorption` divides each voxel's reconstructed pattern by the
attenuation it suffered on average.  Fast, and APPROXIMATE, because attenuated
projections are not exact Radon data: on a synthetic cylinder with known mu it
took the intensity error from 16 % to 3 % at mu x diameter 0.16, but only from
75 % to 23 % at 1.3 (:func:`reconstruct_with_absorption`: 2 % and 4 %).
:func:`reconstruct_with_absorption` instead puts the attenuation into the
forward operator of an iterative reconstruction, which models the data as
measured (within the assumptions below) at the cost of iterating.

The factor is :func:`midas_dt.absorption.mean_attenuation`: the voxel's
attenuation averaged over rotation and azimuth, as a function of scattering
angle.  It removes the near/far bias and the angle dependence.  It does not
undo the distortion absorption causes in the reconstruction itself, because
attenuated projections are not exact Radon data.  The sample is assumed uniform
along the rotation axis over the height a scattered ray climbs inside it, and
sample-environment attenuation outside the reconstructed field is not included.
"""

from __future__ import annotations

import dataclasses
import logging

import numpy as np

from ..absorption import mean_attenuation, rotation_attenuation
from ..center import find_centre
from ..conventions import centred_shift, shift_to_axis
from ..sinogram import empty_bins
from .scan_reduce import QSinogram
from .volume import QVolume

__all__ = ["apply_absorption", "reconstruct_with_absorption"]

log = logging.getLogger(__name__)


def apply_absorption(volume: QVolume, mu, *, wavelength_A: float,
                     n_two_theta: int = 8, eta_deg=None, floor: float = 0.05) -> QVolume:
    """Correct *volume* for self-absorption.

    Parameters
    ----------
    mu : (size, size) array
        Linear attenuation coefficient **per voxel** (``mu_per_cm *
        voxel_um * 1e-4``) on the volume's grid: a uniform value over
        :func:`~midas_dt.pdfct.segment.sample_mask`, or a transmission
        reconstruction.
    n_two_theta : int
        Scattering angles the factor is computed at; it is interpolated onto the
        Q grid.
    eta_deg : sequence, optional
        Azimuths that were integrated (MIDAS convention).
    floor : float
        Voxels whose factor is below this are set to NaN rather than amplified.
    """
    mu = np.asarray(mu, dtype=np.float64)
    if mu.shape != (volume.size, volume.size):
        raise ValueError(f"mu must be ({volume.size}, {volume.size}), got {mu.shape}")
    arg = volume.q * float(wavelength_A) / (4.0 * np.pi)
    if np.any(np.abs(arg) > 1.0):
        raise ValueError("Q exceeds 4 pi / wavelength")
    tt = np.degrees(2.0 * np.arcsin(arg))
    nodes = np.linspace(tt.min(), tt.max(), max(int(n_two_theta), 2))
    factors = mean_attenuation(mu, volume.omega_deg, nodes, eta_deg=eta_deg)
    hi = np.clip(np.searchsorted(nodes, tt), 1, nodes.size - 1)
    w = (tt - nodes[hi - 1]) / (nodes[hi] - nodes[hi - 1])
    a = factors[hi - 1] * (1.0 - w)[:, None, None] + factors[hi] * w[:, None, None]
    low = a < floor
    if low.any():
        log.warning("%d voxel/Q values have attenuation below %g and are set to NaN",
                    int(low.sum()), floor)
        a = np.where(low, np.nan, a)
    sigma = None if volume.sigma is None else (volume.sigma / a).astype(np.float32)
    # Region means cannot be re-derived from the averaged patterns alone.
    meta = dict(volume.meta, absorption={
        "corrected": True, "approximate": True,
        "min_factor": float(np.nanmin(a)), "n_two_theta": int(nodes.size)})
    return dataclasses.replace(volume, intensity=(volume.intensity / a).astype(np.float32),
                               sigma=sigma, roi_mean={}, roi_sigma={}, meta=meta)


def _nodes_and_weights(q, wavelength_A, n_two_theta):
    """Scattering angles to compute factors at, and each Q's weights on them."""
    arg = q * float(wavelength_A) / (4.0 * np.pi)
    if np.any(np.abs(arg) > 1.0):
        raise ValueError("Q exceeds 4 pi / wavelength")
    tt = np.degrees(2.0 * np.arcsin(arg))
    nodes = np.linspace(tt.min(), tt.max(), max(int(n_two_theta), 2))
    hi = np.clip(np.searchsorted(nodes, tt), 1, nodes.size - 1)
    frac = (tt - nodes[hi - 1]) / (nodes[hi] - nodes[hi - 1])
    W = np.zeros((nodes.size, q.size))
    W[hi - 1, np.arange(q.size)] = 1.0 - frac
    W[hi, np.arange(q.size)] += frac
    return nodes, W


def reconstruct_with_absorption(
    qs: QSinogram, mu, *, wavelength_A: float, shift: float | None = None,
    n_iter: int = 200, n_two_theta: int = 6, eta_deg=None, non_negative: bool = False,
    relaxation: float = 1.0, device: str = "cpu", progress=None,
) -> QVolume:
    """SIRT with the self-absorption inside the forward operator.

    The operator at each Q is the projector weighted, ray by ray and voxel by
    voxel, by the attenuation at that scattering angle (linearly interpolated
    between ``n_two_theta`` computed angles, so one iteration costs about
    ``2 x n_two_theta`` sparse products over all Q at once).

    SIRT has no stopping rule: ``n_iter`` is the regularisation.  Compare with
    :func:`~midas_dt.pdfct.volume.reconstruct_volume` and check that the answer
    has stopped changing.  No error estimate is returned; empty Q bins are NaN.

    ``mu``: attenuation per voxel on the ``(size, size)`` grid that
    :func:`~midas_dt.pdfct.volume.reconstruct_volume` produces for this scan.
    """
    import torch

    from ..direct import projection_matrix

    stack = qs.to_stack()
    n_q, n_w, n_t = stack.intensity.shape
    size = 2 * (n_t // 2 + 1) + 1
    mu = np.asarray(mu, dtype=np.float64)
    if mu.shape != (size, size):
        raise ValueError(f"mu must be ({size}, {size}), got {mu.shape}")
    empty = empty_bins(stack.intensity)
    if shift is None:
        res = find_centre(stack, method="com", cross_check=False)
        shift = res.shift if res.well_determined else centred_shift(n_t)
        # Absorption pulls the apparent centre of mass; an independently known
        # axis is better.
        log.warning("rotation axis estimated from attenuated data (shift %+.3f); "
                    "give shift= if you know it", shift)
    nodes, W = _nodes_and_weights(qs.q, wavelength_A, n_two_theta)
    factors = rotation_attenuation(mu, qs.omega_deg, nodes, eta_deg=eta_deg)

    dt = torch.float64
    A = projection_matrix(size, qs.omega_deg, n_t, axis_column=shift_to_axis(shift, n_t),
                          dtype=dt, device=device)
    idx, val = A.indices(), A.values()
    ang = torch.div(idx[0], n_t, rounding_mode="floor")
    forward, backward = [], []
    for k in range(nodes.size):
        f = torch.as_tensor(factors[k].reshape(n_w, -1), dtype=dt, device=device)
        Ak = torch.sparse_coo_tensor(idx, val * f[ang, idx[1]], A.shape, dtype=dt,
                                     device=device).coalesce()
        forward.append(Ak.to_sparse_csr())
        backward.append(Ak.t().coalesce().to_sparse_csr())
    Wt = torch.as_tensor(W, dtype=dt, device=device)            # (n_nodes, n_q)

    b = torch.as_tensor(np.where(empty[:, None, None], 0.0, stack.intensity),
                        dtype=dt, device=device).reshape(n_q, -1).T      # (n_ray, n_q)

    def A_x(x):                                                   # x: (n_vox, n_q)
        return sum((Ak @ x) * Wt[k] for k, Ak in enumerate(forward))

    def At_y(y):
        return sum(Bk @ (y * Wt[k]) for k, Bk in enumerate(backward))

    ones_vox = torch.ones((size * size, n_q), dtype=dt, device=device)
    row = A_x(ones_vox)
    col = At_y(torch.ones_like(b))
    R = torch.where(row > 1e-12, 1.0 / row, torch.zeros_like(row))
    C = torch.where(col > 1e-12, 1.0 / col, torch.zeros_like(col))
    x = torch.zeros_like(ones_vox)
    for it in range(n_iter):
        x = x + relaxation * C * At_y(R * (b - A_x(x)))
        if non_negative:
            x = torch.clamp(x, min=0.0)
        if progress is not None:
            progress(it + 1, n_iter)
    resid = float(torch.linalg.matrix_norm(b - A_x(x))
                  / torch.clamp(torch.linalg.matrix_norm(b), min=1e-30))
    img = x.T.reshape(n_q, size, size).cpu().numpy()
    img[empty] = np.nan
    meta = dict(qs.meta, method="sirt+absorption", n_iter=int(n_iter),
                relative_residual=resid, axis_column=float(shift_to_axis(shift, n_t)),
                monitor_reference=qs.monitor_reference,
                absorption={"corrected": True, "in_forward_operator": True,
                            "n_two_theta": int(nodes.size),
                            "min_factor": float(factors.min())})
    return QVolume(q=qs.q.copy(), intensity=img.astype(np.float32), sigma=None,
                   shift=float(shift), omega_deg=np.asarray(qs.omega_deg), meta=meta)
