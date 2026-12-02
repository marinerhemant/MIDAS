"""Self-absorption: the correction, and where it can honestly be applied.

The beam is attenuated on the way in to a voxel and the diffracted beam is
attenuated on the way out. A voxel at the far side of the sample therefore
contributes less signal than an identical voxel at the near side, and an
uncorrected map reads as though the sample were richer at its surface. This is
the first entry in the known-limits ledger, and it is the one that most often
turns a phase-fraction map from qualitative into wrong.

The measured projection is

    P(omega, t, R) = sum over voxels v on the ray of  I_v(R) * A(v, omega)

with ``A = exp(-(mu-path in) - (mu-path out))``. The attenuation sits **inside**
the sum, weighting each voxel differently, so absorption is not a property of
the ray -- which is precisely why it biases along the ray and why no rescaling
of the sinogram can undo it.

That gives two honest options and one dishonest one:

**Exact (branch C).** Fold ``A`` into the forward operator and solve with it in
place: :func:`attenuated_projection_matrix`, passed to
``run_direct(attenuation=...)``. The model then describes the measurement, so
nothing needs undoing. This is the real payoff of having a forward model.

**Approximate (branches A and B).** Reconstruct as usual, then divide each
voxel by the attenuation it suffered *on average over the rotation*:
:func:`correct_reconstruction`. This removes the bulk near/far bias. It does
NOT undo the distortion absorption already caused in the reconstruction
itself, because the omega-dependence of ``A`` violates the Radon model the
reconstruction assumed. Results are marked approximate and the limits ledger
keeps saying so.

**Dishonest.** Dividing the sinogram by a per-ray factor. It looks like a
correction and cannot be one: a single number per ray cannot invert a
position-dependent weighting inside the sum. Not provided.

Geometry
--------
The same one :func:`~midas_dt.direct.projection_matrix` and the gridrec images
use: image columns are ``x``, rows are ``y``, and detector (translation)
coordinate ``t = x sin(omega) + y cos(omega)``.  So in the image the incident
beam travels along ``(cos omega, -sin omega)``, i.e. at ``-omega`` from ``+x``.
Azimuth is the integrator's (MIDAS) ``eta``: 0 along +z (the rotation axis),
+90 deg along -y.  Releases up to 0.9.0 integrated along a different direction
and treated ``eta = 0`` as in-plane.

Everything here needs ``mu`` at the beam energy. The usual source is the
transmission channel recorded alongside the diffraction -- an absorption CT
reconstruction, in units of inverse pixels. :func:`mu_from_transmission` does
that through ``midas-tomo``. A uniform ``mu`` over a sample mask
(:func:`uniform_mu`) is a cruder alternative that still captures most of the
near/far bias for a roughly homogeneous sample.
"""

from __future__ import annotations

import logging

import numpy as np

from .conventions import ScanKnownLimits
from .recon import Reconstruction, reconstruct
from .sinogram import SinogramStack

__all__ = [
    "attenuation_factors",
    "attenuated_projection_matrix",
    "mean_attenuation",
    "rotation_attenuation",
    "correct_reconstruction",
    "mu_from_transmission",
    "uniform_mu",
    "in_plane_deflection_deg",
]

log = logging.getLogger(__name__)


def uniform_mu(mask, mu_per_pixel: float) -> np.ndarray:
    """A constant attenuation coefficient inside *mask*, zero outside.

    ``mu_per_pixel`` is the linear attenuation coefficient in **inverse
    pixels** of the reconstruction grid, not inverse cm: everything downstream
    integrates over voxel counts. Convert with ``mu_cm * pixel_size_cm``.
    """
    m = np.asarray(mask, dtype=bool)
    if m.ndim != 2 or m.shape[0] != m.shape[1]:
        raise ValueError(f"mask must be a square 2-D grid, got {m.shape}")
    if mu_per_pixel < 0:
        raise ValueError(f"mu must be >= 0, got {mu_per_pixel}")
    return np.where(m, float(mu_per_pixel), 0.0)


def mu_from_transmission(
    transmission_sinogram,
    omega_deg,
    *,
    pixel_size: float = 1.0,
    shift: float | None = None,
    **recon_kw,
) -> np.ndarray:
    """Reconstruct ``mu`` from a transmission sinogram, via ``midas-tomo``.

    *transmission_sinogram* is ``(n_omega, n_translations)`` of
    ``I / I_0`` -- already normalised by the incident flux. The log is taken
    here, so pass transmittance and not its logarithm.

    ``shift`` and ``recon_kw`` are those of :func:`~midas_dt.recon.reconstruct`;
    use the same ones as for the diffraction data, so the two images share a
    grid.

    Returns ``mu`` in inverse pixels on the reconstruction grid, ready for
    :func:`attenuation_factors`. Negative values (noise around zero
    attenuation in air) are clipped to zero: a negative mu is unphysical and
    would *amplify* rather than attenuate downstream.
    """
    t = np.asarray(transmission_sinogram, dtype=np.float64)
    if t.ndim != 2:
        raise ValueError(f"transmission must be (n_omega, n_trans), got {t.shape}")
    if np.nanmax(t) > 10:
        raise ValueError(
            "transmission values exceed 10, which suggests raw counts rather "
            "than I/I_0. Normalise by the incident flux first."
        )
    # -log(I/I0) is the projection of mu. Floor the transmittance: a zero or
    # negative reading (a dead pixel, or a beamstop) would give an infinite
    # path integral and poison the whole reconstruction.
    proj = -np.log(np.clip(t, 1e-6, None))

    stack = SinogramStack(
        intensity=proj[None, :, :], variance=np.zeros((1, *proj.shape)),
        omega_deg=np.asarray(omega_deg, dtype=np.float64),
        channel=None, bin_shape=(1, 1),
        limits=ScanKnownLimits(snake_corrected=False, omega_negated=False))
    rec = reconstruct(stack, shift=shift, **recon_kw)
    mu = np.asarray(rec.intensity[0], dtype=np.float64) / max(float(pixel_size), 1e-12)
    n_neg = int((mu < 0).sum())
    if n_neg:
        log.info("clipped %d negative mu voxels (%.1f%%) to zero",
                 n_neg, 100.0 * n_neg / mu.size)
    return np.clip(mu, 0.0, None)


def in_plane_deflection_deg(two_theta_deg: float, eta_deg: float) -> float:
    """Angle of the scattered ray's in-slice projection from the incident beam.

    Degrees, signed, positive toward +y.  ``eta`` is the MIDAS azimuth: at
    ``eta = +-90`` the ray lies in the slice and the deflection is the whole
    ``-+2theta``; at ``eta = 0`` or ``180`` it leaves the slice (along the
    rotation axis) and its in-plane projection is undeflected.
    """
    tt = np.deg2rad(two_theta_deg)
    return float(np.degrees(np.arctan2(
        -np.sin(tt) * np.sin(np.deg2rad(eta_deg)), np.cos(tt))))


def _exit_path_stretch(two_theta_deg: float, eta_deg: float) -> float:
    """Path length per unit in-slice length for the scattered ray.

    For a sample that does not change along the rotation axis over the height
    the ray climbs before leaving it, the 3-D exit path is the in-slice path
    divided by the cosine of the ray's elevation.
    """
    tt = np.deg2rad(two_theta_deg)
    cos_el = np.hypot(np.cos(tt), np.sin(tt) * np.sin(np.deg2rad(eta_deg)))
    return float(1.0 / max(cos_el, 1e-6))


def _upstream(mu: np.ndarray, direction_deg: float) -> np.ndarray:
    """``mu`` integrated from outside up to each voxel's CENTRE, for a ray
    travelling at *direction_deg* from +x (columns) toward +y (rows): the
    voxels before it plus half of its own.  (Leaving the voxel itself out, as
    releases up to 0.9.0 did, drops one voxel of path over the two legs.)"""
    from scipy.ndimage import rotate

    rot = rotate(mu, direction_deg - 90.0, reshape=False, order=1,
                 mode="constant", cval=0.0)
    acc = np.cumsum(rot, axis=0) - 0.5 * rot
    back = rotate(acc, 90.0 - direction_deg, reshape=False, order=1,
                  mode="constant", cval=0.0)
    return np.clip(back, 0.0, None)


def _downstream(mu: np.ndarray, direction_deg: float) -> np.ndarray:
    """``mu`` integrated from each voxel out of the sample along
    *direction_deg*: the upstream integral for the opposite direction."""
    return _upstream(mu, direction_deg + 180.0)


def attenuation_factors(
    mu: np.ndarray,
    omega_deg,
    *,
    two_theta_deg: float = 0.0,
    eta_deg: float = 0.0,
    small_angle: bool | None = None,
) -> np.ndarray:
    """``A(voxel, omega)`` in ``(0, 1]``, shape ``(n_omega, size, size)``.

    The product of the incoming and outgoing attenuation for every voxel at
    every rotation.

    Parameters
    ----------
    mu : (size, size) array
        Linear attenuation coefficient in inverse pixels.
    two_theta_deg, eta_deg : float
        Scattering geometry of the channel being corrected (MIDAS ``eta``).
        The outgoing ray leaves the voxel at
        :func:`in_plane_deflection_deg` from the beam, and its path is
        lengthened by its elevation out of the slice, assuming the sample is
        uniform along the rotation axis over that height.
    small_angle : bool, optional
        Treat the outgoing ray as parallel to the incoming one. Defaults to
        True when ``2theta`` is under 5 degrees, the normal case for XRD-CT at
        synchrotron energies. It is NOT safe for high-angle rings, so it is
        computed rather than assumed.

    Notes
    -----
    Returns 1.0 everywhere if ``mu`` is all zeros, which makes "no absorption
    information" a no-op rather than an error.
    """
    mu = np.asarray(mu, dtype=np.float64)
    if mu.ndim != 2 or mu.shape[0] != mu.shape[1]:
        raise ValueError(f"mu must be a square 2-D grid, got {mu.shape}")
    if np.any(mu < 0):
        raise ValueError("mu has negative entries; attenuation cannot amplify")

    omega = np.asarray(omega_deg, dtype=np.float64).ravel()
    if not mu.any():
        return np.ones((omega.size, *mu.shape))

    if small_angle is None:
        small_angle = abs(two_theta_deg) < 5.0
    defl = 0.0 if small_angle else in_plane_deflection_deg(two_theta_deg, eta_deg)
    stretch = 1.0 if small_angle else _exit_path_stretch(two_theta_deg, eta_deg)

    out = np.empty((omega.size, *mu.shape))
    for i, om in enumerate(omega):
        # In: what the incident beam already crossed to reach this voxel.
        # Out: what the diffracted beam still has to cross to escape -- the
        # DOWNSTREAM integral, not the upstream one. Using upstream for both
        # would say a voxel at the entry face escapes for free, which is
        # backwards and would bias the correction the wrong way.
        l_in = _upstream(mu, -om)
        l_out = _downstream(mu, -om + defl) * stretch
        out[i] = np.exp(-(l_in + l_out))
    np.clip(out, 1e-12, 1.0, out=out)
    return out


def _check_mean_inputs(mu, two_theta_deg, eta_deg):
    mu = np.asarray(mu, dtype=np.float64)
    if mu.ndim != 2 or mu.shape[0] != mu.shape[1]:
        raise ValueError(f"mu must be a square 2-D grid, got {mu.shape}")
    if np.any(mu < 0):
        raise ValueError("mu has negative entries; attenuation cannot amplify")
    tts = np.atleast_1d(np.asarray(two_theta_deg, dtype=np.float64))
    etas = (np.arange(8) * 45.0 - 180.0 + 22.5 if eta_deg is None
            else np.atleast_1d(np.asarray(eta_deg, dtype=np.float64)))
    return mu, tts, etas


def mean_attenuation(
    mu: np.ndarray,
    omega_deg,
    two_theta_deg,
    *,
    eta_deg=None,
) -> np.ndarray:
    """Attenuation of every voxel, averaged over rotation and azimuth.

    ``(n_two_theta, size, size)``: the factor an azimuthally integrated pattern
    suffered at each scattering angle, for dividing a reconstructed pattern by.
    This is what total scattering needs: ``2theta`` spans tens of degrees, so a
    single-angle factor does not apply.

    APPROXIMATE for the same reason as :func:`correct_reconstruction`: the
    reconstruction assumed the unattenuated Radon model.  Factors vary smoothly
    with ``2theta``, so a handful of angles interpolated onto the Q axis is
    enough.

    Parameters
    ----------
    two_theta_deg : sequence of float
    eta_deg : sequence of float, optional
        Azimuths that were integrated (MIDAS convention).  Default: eight,
        spread over the full circle.  Pass the covered range for a detector
        that sees only part of it.
    """
    mu, tts, etas = _check_mean_inputs(mu, two_theta_deg, eta_deg)
    omega = np.asarray(omega_deg, dtype=np.float64).ravel()
    if not mu.any():
        return np.ones((tts.size, *mu.shape))

    out = np.zeros((tts.size, *mu.shape))
    for om in omega:
        out += _factors_at(mu, om, tts, etas)
    out /= omega.size
    np.clip(out, 1e-12, 1.0, out=out)
    return out


def _factors_at(mu, om, tts, etas) -> np.ndarray:
    """Azimuth-averaged attenuation at one rotation, ``(n_two_theta, X, X)``."""
    t_in = np.exp(-_upstream(mu, -om))
    out = np.empty((tts.size, *mu.shape))
    for k, tt in enumerate(tts):
        acc = np.zeros_like(mu)
        for eta in etas:
            defl = in_plane_deflection_deg(tt, eta)
            acc += np.exp(-_downstream(mu, -om + defl) * _exit_path_stretch(tt, eta))
        out[k] = t_in * acc / etas.size
    return out


def rotation_attenuation(mu, omega_deg, two_theta_deg, *, eta_deg=None) -> np.ndarray:
    """Azimuth-averaged attenuation of every voxel at every rotation.

    ``(n_two_theta, n_omega, size, size)``, float32: what
    :func:`mean_attenuation` averages over rotation, for putting into a forward
    operator instead.  Same parameters.
    """
    mu, tts, etas = _check_mean_inputs(mu, two_theta_deg, eta_deg)
    omega = np.asarray(omega_deg, dtype=np.float64).ravel()
    out = np.ones((tts.size, omega.size, *mu.shape), dtype=np.float32)
    if mu.any():
        for i, om in enumerate(omega):
            out[:, i] = np.clip(_factors_at(mu, om, tts, etas), 1e-12, 1.0)
    return out


def attenuated_projection_matrix(
    size: int,
    angles_deg,
    n_det: int,
    factors: np.ndarray,
    *,
    axis_column=None,
    dtype=None,
    device=None,
):
    """The Radon operator with per-(voxel, omega) attenuation folded in.

    This is the exact route: the operator now describes what the instrument
    actually measures, so ``run_direct`` solves the right inverse problem
    rather than a corrected version of the wrong one.

    *factors* is ``(n_omega, size, size)`` from :func:`attenuation_factors`.
    """
    import torch

    from .direct import projection_matrix

    A = projection_matrix(size, angles_deg, n_det, axis_column=axis_column,
                          dtype=dtype, device=device)
    f = np.asarray(factors, dtype=np.float64)
    n_ang = len(np.asarray(angles_deg).ravel())
    if f.shape != (n_ang, size, size):
        raise ValueError(
            f"factors must be (n_omega, size, size) = "
            f"({n_ang}, {size}, {size}); got {f.shape}")

    idx = A.indices()
    vals = A.values()
    # Row index encodes (angle, detector); scale each entry by the attenuation
    # of ITS voxel at ITS angle. Doing it on the COO values keeps the operator
    # sparse and keeps the adjoint exact -- torch transposes it for us.
    ang_of_row = torch.div(idx[0], n_det, rounding_mode="floor")
    flat = torch.as_tensor(f.reshape(n_ang, -1), dtype=vals.dtype,
                           device=vals.device)
    scaled = vals * flat[ang_of_row, idx[1]]
    return torch.sparse_coo_tensor(idx, scaled, A.shape, dtype=vals.dtype,
                                   device=vals.device).coalesce()


def correct_reconstruction(
    recon: Reconstruction,
    factors: np.ndarray,
    *,
    floor: float = 1e-3,
) -> Reconstruction:
    """Divide each voxel by its rotation-averaged attenuation. APPROXIMATE.

    For branches A and B, which reconstruct before they know about absorption.
    It removes the bulk near/far bias and does not pretend to more: the
    reconstruction it corrects was produced by an algorithm that assumed the
    Radon model, which absorption violates, so the residual distortion stays.
    Branch C with :func:`attenuated_projection_matrix` is the exact route.

    *floor* bounds the amplification. A voxel deep inside a strongly absorbing
    sample can have a mean attenuation near zero, and dividing by it turns
    noise into a bright artefact that looks like a real feature; anything below
    the floor is left as NaN instead, which propagates visibly.
    """
    f = np.asarray(factors, dtype=np.float64)
    if f.ndim != 3:
        raise ValueError(f"factors must be (n_omega, size, size); got {f.shape}")
    mean_a = f.mean(axis=0)
    if mean_a.shape != recon.intensity.shape[-2:]:
        raise ValueError(
            f"factors grid {mean_a.shape} does not match the reconstruction "
            f"{recon.intensity.shape[-2:]}")

    safe = np.where(mean_a >= floor, mean_a, np.nan)
    n_dropped = int(np.isnan(safe).sum())
    if n_dropped:
        log.warning(
            "%d of %d voxels have mean attenuation below %.3g and were set to "
            "NaN rather than amplified by more than %.0fx",
            n_dropped, safe.size, floor, 1.0 / floor)

    limits = recon.limits
    for setter in ("with_note", "note", "add_note"):
        if hasattr(limits, setter):
            try:
                limits = getattr(limits, setter)(
                    "self-absorption corrected by the rotation-averaged factor "
                    "(approximate: the reconstruction itself assumed the Radon "
                    "model, which absorption violates)")
            except Exception:                        # pragma: no cover
                pass
            break

    return Reconstruction(
        intensity=recon.intensity / safe[None, :, :],
        variance=(None if recon.variance is None
                  else recon.variance / (safe[None, :, :] ** 2)),
        bin_shape=recon.bin_shape, channel=recon.channel, limits=limits,
        sign_applied=recon.sign_applied,
    )
