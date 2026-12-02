"""A whole scan to sinograms in Q: dark, flux, air, snake."""

from __future__ import annotations

import json
import logging
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..channels import Channel
from ..conventions import ScanKnownLimits
from ..sinogram import SinogramStack, assemble
from .reduce import Pattern, QBinner

__all__ = ["QSinogram", "reduce_scan"]

log = logging.getLogger(__name__)


@dataclass
class QSinogram:
    """Sinograms on a uniform Q grid, ``(n_q, n_omega, n_translations)``.

    ``intensity`` is per ``monitor_reference`` monitor counts (or per frame
    when no monitor was used) with air scatter already subtracted.  ``variance``
    is independent from ray to ray; ``common_variance`` ``(n_q,)`` is the part
    shared by every ray (the subtracted air pattern).
    """

    q: np.ndarray
    intensity: np.ndarray
    variance: np.ndarray
    common_variance: np.ndarray
    omega_deg: np.ndarray
    monitor_reference: float | None = None
    meta: dict = field(default_factory=dict)

    @property
    def n_q(self) -> int:
        return int(self.q.size)

    @property
    def n_translations(self) -> int:
        return int(self.intensity.shape[-1])

    def to_stack(self) -> SinogramStack:
        """The view midas_dt's reconstructors take (one bin per Q point)."""
        return SinogramStack(
            intensity=self.intensity, variance=self.variance,
            omega_deg=self.omega_deg,
            channel=Channel(0.0, float(self.n_q), r_bin=1.0, eta_bin=360.0, label="Q"),
            bin_shape=(1, self.n_q),
            limits=ScanKnownLimits(snake_corrected=bool(self.meta.get("snake", False)),
                                   omega_negated=bool(self.meta.get("negate_omega", False))))

    def save(self, path: str | Path) -> Path:
        import h5py

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as fh:
            fh["q"] = self.q
            fh.create_dataset("intensity", data=self.intensity.astype(np.float32),
                              compression="gzip", compression_opts=1, shuffle=True)
            fh.create_dataset("variance", data=self.variance.astype(np.float32),
                              compression="gzip", compression_opts=1, shuffle=True)
            fh["common_variance"] = self.common_variance
            fh["omega_deg"] = self.omega_deg
            fh.attrs["monitor_reference"] = (np.nan if self.monitor_reference is None
                                             else self.monitor_reference)
            fh.attrs["meta"] = json.dumps(self.meta, default=str)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "QSinogram":
        import h5py

        with h5py.File(path, "r") as fh:
            ref = float(fh.attrs["monitor_reference"])
            return cls(q=fh["q"][:], intensity=fh["intensity"][:].astype(np.float64),
                       variance=fh["variance"][:].astype(np.float64),
                       common_variance=fh["common_variance"][:], omega_deg=fh["omega_deg"][:],
                       monitor_reference=None if np.isnan(ref) else ref,
                       meta=json.loads(fh.attrs["meta"]))


def reduce_scan(scan, binner: QBinner, *, air: Pattern | None = None,
                air_scale: float = 1.0, snake: bool = False,
                variance_scale: float = 1.0, progress=None) -> QSinogram:
    """Reduce every frame of an :class:`~midas_dt.h5scan.H5Scan`.

    Per frame: dark subtraction, the binner's pixel corrections, division by
    that frame's monitor.  Then the air pattern (reduced the same way, by
    :func:`~midas_dt.pdfct.reduce.reduce_pattern`) is subtracted from every ray
    and everything is multiplied by the median monitor of the scan.

    Parameters
    ----------
    air : Pattern, optional
        Scatter with no sample (beam path only), on the same Q grid.  It does
        not rotate with the sample, so left in place it reconstructs into the
        image.  With a monitor configured for the scan, ``air`` must carry one
        too.  The subtraction is not attenuated by the sample's transmission,
        which over-subtracts air scatter originating downstream of an absorbing
        ray.
    air_scale : float
        Multiplies the air pattern.
    variance_scale : float
        Multiplies every variance; the square of
        :meth:`QBinner.sliver_check`'s ``robust_std`` calibrates it.
    snake : bool
        Alternate translations were rotated backwards.
    progress : callable(done, total), optional
    """
    if air is not None:
        if air.q.shape != binner.q.shape or not np.allclose(air.q, binner.q):
            raise ValueError("the air pattern is on a different Q grid; reduce it with the same binner")
        if (scan.monitor_path is None) != (air.monitor is None):
            raise ValueError(
                "the scan and the air pattern must both be monitor-normalised, "
                "or neither")
    n_t, n_f, n_q = scan.n_translations, scan.n_frames, binner.n_q
    inten = np.empty((n_t, n_f, 1, n_q))
    var = np.empty_like(inten)
    monitors = []
    for t in range(n_t):
        dark = scan.dark(t)
        mon = scan.monitor(t)
        with scan.reader(t) as read:
            for f in range(n_f):
                i, v = binner.reduce(read(f), dark=dark)
                if mon is not None:
                    i = i / mon[f]
                    v = v / mon[f] ** 2
                inten[t, f, 0] = i
                var[t, f, 0] = v
        if mon is not None:
            monitors.append(mon)
        if progress is not None:
            progress(t + 1, n_t)

    common = np.zeros(n_q)
    if air is not None:
        inten -= air_scale * air.intensity
        common = (air_scale ** 2) * np.nan_to_num(air.variance)
    reference = None
    if monitors:
        all_mon = np.concatenate(monitors)
        reference = float(np.median(all_mon))
        inten *= reference
        var *= reference ** 2
        common = common * reference ** 2
        spread = float(np.percentile(all_mon, 99) / np.percentile(all_mon, 1))
        if spread > 1.5:
            warnings.warn(
                f"the monitor varies by a factor {spread:.2f} over the scan. If it "
                "sits behind the sample it measures absorption and must not be "
                "used to normalise.", UserWarning, stacklevel=2)
    elif scan.monitor_path is None:
        log.warning("no monitor: frames are used as recorded; beam decay or "
                    "top-up reconstructs into the image")
    var *= float(variance_scale)
    common = common * float(variance_scale)

    stack = assemble(inten, var, scan.omega_deg,
                     Channel(0.0, float(n_q), r_bin=1.0, eta_bin=360.0, label="Q"),
                     snake=snake)
    meta = {"snake": bool(snake), "binner": binner.describe(),
            "air_subtracted": air is not None, "air_scale": float(air_scale),
            "variance_model": binner.variance_model,
            "variance_scale": float(variance_scale),
            "monitor_path": scan.monitor_path, "scan": scan.describe()}
    return QSinogram(q=binner.q.copy(), intensity=stack.intensity, variance=stack.variance,
                     common_variance=common, omega_deg=np.asarray(scan.omega_deg),
                     monitor_reference=reference, meta=meta)
