"""Sinograms in Q to an intensity pattern for every voxel."""

from __future__ import annotations

import json
import logging
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..center import find_centre
from ..conventions import axis_pixel, centred_shift, shift_to_axis
from ..recon import reconstruct
from ..sinogram import SinogramStack, empty_bins
from .scan_reduce import QSinogram

__all__ = ["QVolume", "reconstruct_volume"]

log = logging.getLogger(__name__)


@dataclass
class QVolume:
    """``intensity[iq, row, col]``: the reconstructed pattern of every voxel.

    The grid is square, ``size`` voxels of one translation step each, with the
    rotation axis at its central voxel ``(size // 2, size // 2)``.  Columns are
    the sample ``x`` axis and rows ``y``, in the frame where translation
    coordinate ``t = x sin(omega) + y cos(omega)``.
    """

    q: np.ndarray
    intensity: np.ndarray
    sigma: np.ndarray | None
    shift: float
    omega_deg: np.ndarray
    roi_mean: dict = field(default_factory=dict)
    roi_sigma: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    @property
    def size(self) -> int:
        return int(self.intensity.shape[-1])

    def mean_image(self, q_range: tuple[float, float] | None = None) -> np.ndarray:
        """Mean intensity over a Q range, ``(size, size)``."""
        sel = np.isfinite(self.intensity).any(axis=(1, 2))
        if q_range is not None:
            sel &= (self.q >= q_range[0]) & (self.q <= q_range[1])
        if not sel.any():
            raise ValueError(f"no reconstructed Q point in {q_range}")
        return self.intensity[sel].mean(axis=0)

    def save(self, path: str | Path) -> Path:
        import h5py

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as fh:
            fh["q"] = self.q
            fh.create_dataset("intensity", data=self.intensity.astype(np.float32),
                              compression="gzip", compression_opts=1, shuffle=True)
            if self.sigma is not None:
                fh.create_dataset("sigma", data=self.sigma.astype(np.float32),
                                  compression="gzip", compression_opts=1, shuffle=True)
            fh["omega_deg"] = self.omega_deg
            for name, v in self.roi_mean.items():
                fh[f"roi/{name}/mean"] = v
                fh[f"roi/{name}/sigma"] = self.roi_sigma[name]
            fh.attrs["shift"] = self.shift
            fh.attrs["meta"] = json.dumps(self.meta, default=str)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "QVolume":
        import h5py

        with h5py.File(path, "r") as fh:
            rois = list(fh["roi"]) if "roi" in fh else []
            return cls(q=fh["q"][:], intensity=fh["intensity"][:],
                       sigma=fh["sigma"][:] if "sigma" in fh else None,
                       shift=float(fh.attrs["shift"]), omega_deg=fh["omega_deg"][:],
                       roi_mean={n: fh[f"roi/{n}/mean"][:] for n in rois},
                       roi_sigma={n: fh[f"roi/{n}/sigma"][:] for n in rois},
                       meta=json.loads(fh.attrs["meta"]))


def _crop_window(shift: float, full: int, half: int) -> tuple[slice, slice]:
    r0, c0 = axis_pixel(shift, full)
    if min(r0, c0) - half < 0 or max(r0, c0) + half + 1 > full:
        raise ValueError(
            f"the rotation axis (shift {shift:+.2f}) is too far off centre for a "
            f"{full}-voxel reconstruction; check the shift")
    return slice(r0 - half, r0 + half + 1), slice(c0 - half, c0 + half + 1)


def reconstruct_volume(
    qs: QSinogram,
    *,
    shift: float | None = None,
    method: str = "gridrec",
    variance_samples: int = 0,
    seed: int = 0,
    rois: dict[str, np.ndarray] | None = None,
    filter_nr: int = 2,
    sirt_iterations: int = 100,
    n_cpus: int = 8,
    progress=None,
) -> QVolume:
    """Reconstruct every Q point of *qs*.

    Parameters
    ----------
    shift : float, optional
        Rotation axis (:func:`midas_dt.conventions.axis_to_shift`).  ``None``
        estimates it from the centre of mass of the summed sinograms, which
        assumes the sample stays inside the scanned range.
    method : {"gridrec", "sirt"}
    variance_samples : int
        Monte-Carlo reconstructions of the sinogram resampled from its variance,
        including one common draw per Q point for the subtracted air pattern.
        0 skips the error estimate; 16 to 32 gives sigma to 10-20 %.
    rois : dict name -> (size, size) bool, optional
        Regions whose mean pattern and its sigma are accumulated over the same
        samples.  Needed because neighbouring voxels are correlated: the sigma
        of a region mean is NOT the voxel sigma over root N.  Build the masks on
        the grid of a first call without ``variance_samples``.
    """
    if method not in ("gridrec", "sirt"):
        raise ValueError(f"method must be 'gridrec' or 'sirt', got {method!r}")
    if variance_samples == 1 or variance_samples < 0:
        raise ValueError("variance_samples must be 0 or >= 2")
    stack = qs.to_stack()
    n_t = stack.n_translations
    empty = empty_bins(stack.intensity)

    axis_note = "given"
    if shift is None:
        res = find_centre(stack, method="com", cross_check=False)
        if res.well_determined:
            shift, axis_note = res.shift, "centre of mass"
        else:
            shift, axis_note = centred_shift(n_t), "centre of mass poorly determined: assumed midway"
            warnings.warn(
                "the rotation axis could not be determined from the data; assuming "
                "it is midway through the translations. Give shift= after looking "
                "at the sinograms.", UserWarning, stacklevel=2)
    axis_column = shift_to_axis(shift, n_t)
    log.info("rotation axis at translation %.3f (shift %+.3f, %s)", axis_column, shift, axis_note)

    half = n_t // 2 + 1
    size = 2 * half + 1

    def run(sino: np.ndarray) -> np.ndarray:
        s = SinogramStack(intensity=sino, variance=np.zeros_like(sino), omega_deg=stack.omega_deg,
                          channel=stack.channel, bin_shape=stack.bin_shape, limits=stack.limits)
        if method == "gridrec":
            out = reconstruct(s, shift=shift, filter_nr=filter_nr, n_cpus=n_cpus).intensity
            rows, cols = _crop_window(shift, out.shape[-1], half)
            return np.asarray(out[:, rows, cols], dtype=np.float64)
        from ..iterative import sirt

        return sirt(s, size=size, n_iter=sirt_iterations, shift=shift,
                    non_negative=False).intensity

    inten = run(stack.intensity)
    rois = rois or {}
    for name, m in rois.items():
        if np.asarray(m).shape != (size, size) or not np.asarray(m).any():
            raise ValueError(f"roi {name!r} must be a non-empty ({size}, {size}) mask")
    roi_mean = {n: inten[:, np.asarray(m, bool)].mean(axis=1) for n, m in rois.items()}
    roi_sigma = {n: np.full(qs.n_q, np.nan) for n in rois}

    sigma = None
    if variance_samples:
        rng = np.random.default_rng(seed)
        sd = np.sqrt(np.clip(np.nan_to_num(stack.variance), 0.0, None))
        sd_common = np.sqrt(np.clip(np.nan_to_num(qs.common_variance), 0.0, None))
        base = np.where(empty[:, None, None], np.nan, stack.intensity)
        mean = np.zeros_like(inten)
        m2 = np.zeros_like(inten)
        r_mean = {n: np.zeros(qs.n_q) for n in rois}
        r_m2 = {n: np.zeros(qs.n_q) for n in rois}
        for k in range(variance_samples):
            noisy = (base + sd * rng.standard_normal(sd.shape)
                     + (sd_common * rng.standard_normal(qs.n_q))[:, None, None])
            sample = run(noisy)
            delta = sample - mean
            mean += delta / (k + 1)
            m2 += delta * (sample - mean)
            for n, m in rois.items():
                v = sample[:, np.asarray(m, bool)].mean(axis=1)
                d = v - r_mean[n]
                r_mean[n] += d / (k + 1)
                r_m2[n] += d * (v - r_mean[n])
            if progress is not None:
                progress(k + 1, variance_samples)
        sigma = np.sqrt(m2 / (variance_samples - 1))
        roi_sigma = {n: np.sqrt(r_m2[n] / (variance_samples - 1)) for n in rois}

    meta = dict(qs.meta, method=method, axis_column=float(axis_column), axis_source=axis_note,
                variance_samples=int(variance_samples), filter_nr=int(filter_nr),
                monitor_reference=qs.monitor_reference)
    return QVolume(q=qs.q.copy(), intensity=inten.astype(np.float32),
                   sigma=None if sigma is None else sigma.astype(np.float32),
                   shift=float(shift), omega_deg=np.asarray(qs.omega_deg),
                   roi_mean=roi_mean, roi_sigma=roi_sigma, meta=meta)
