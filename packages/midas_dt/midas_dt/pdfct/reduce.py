"""Detector frames to I(Q) on a uniform Q grid, with a variance.

Pixels are binned **directly in Q** (:meth:`HardBinGeometry.from_spec_q`), so
every pixel lands in one bin and the bins stay statistically independent.  The
alternative, integrating in radius and interpolating onto Q, correlates
neighbouring bins, which the error propagation downstream ignores.

The intensity corrections are the ones the geometry spec switches on
(polarisation, solid angle), plus an optional flat-sensor detector efficiency.
Each pixel is divided by their product.

Variance models
---------------
``"azimuthal"``  the scatter of the pixels within each Q bin, divided by their
    number.  Needs no detector model.  It also counts real structure around the
    ring (texture, coarse grains, shadows, gain steps) as noise.
``"poisson"``    photon counting: ``counts / gain`` plus the dark's own counts.
    Wrong for integrating detectors unless ``gain`` and ``read_noise`` were
    measured.
``"linear"``     ``variance_offset + gain * signal`` per pixel, from a
    photon-transfer measurement.

**None of these is validated for a particular detector.**  On five 180-frame
sums from one 1-ID Varex (April 2026) :meth:`QBinner.sliver_check` read, for
these estimators over full rings, 0.5 to 0.8 for ``"azimuthal"`` (sigma too
LARGE by 1.2 to 1.9: it counts structure around the ring as noise) and 1.0 to
4.2 for ``"poisson"`` with gain 1 (sigma too small).  Other estimators on the
same frames have been much further off.  Run the check on your own frames and
scale the variance by the square of what it returns; the check cannot see
errors common to a whole ring.
"""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from ..h5scan import _h5, _mean_frames, _stack_shape, read_monitor
from ..reduce import poisson_variance

__all__ = ["QBinner", "Pattern", "reduce_pattern"]

log = logging.getLogger(__name__)

VARIANCE_MODELS = ("azimuthal", "poisson", "linear")


@dataclass
class Pattern:
    """A 1-D intensity on the binner's Q grid, per monitor count if one was used."""

    q: np.ndarray
    intensity: np.ndarray
    variance: np.ndarray
    monitor: float | None = None          # mean net monitor counts per frame
    n_frames: int = 1

    @property
    def sigma(self) -> np.ndarray:
        return np.sqrt(self.variance)


class QBinner:
    """Bins frames of one detector geometry onto a uniform Q grid.

    Parameters
    ----------
    spec : midas_integrate_v2.IntegrationSpec
        The calibrated geometry, including ``SolidAngleCorrection`` and
        ``PolarizationCorrection`` set to what you want applied.  Its radial
        binning is ignored.
    q_min, q_max, q_step : float
        Bin EDGES run from ``q_min`` in steps of ``q_step``; the last edge is
        the first one at or beyond ``q_max``.  ``q`` holds the bin centres.
    mask : 2-D array, optional
        Pixels to exclude (non-zero), **in the orientation the frames are
        stored in**; the calibration's image transform is applied to it.
    eta_range : (lo, hi), optional
        Azimuths to use, MIDAS convention.  Default: all.
    detector_efficiency : dict, optional
        ``{"material": ..., "thickness_um": ..., "density_g_cm3": ...}`` for
        :func:`midas_pdf.corrections.detector_efficiency`.  The thickness must
        be the sensor's real one: choosing it to make S(Q) look right fits the
        correction to the check.
    min_pixels : int
        Bins with fewer covered pixels are NaN.
    """

    def __init__(self, spec, *, q_min: float, q_max: float, q_step: float,
                 mask=None, eta_range: tuple[float, float] = (-180.0, 180.0),
                 detector_efficiency: dict | None = None,
                 variance: str = "azimuthal", gain: float = 1.0,
                 read_noise: float = 0.0, variance_offset: float = 0.0,
                 min_pixels: int = 2):
        import torch
        from midas_integrate_v2.binning import HardBinGeometry

        if variance not in VARIANCE_MODELS:
            raise ValueError(f"variance must be one of {VARIANCE_MODELS}, got {variance!r}")
        if not (q_step > 0 and q_max > q_min >= 0):
            raise ValueError("need 0 <= q_min < q_max and q_step > 0")
        self.variance_model = variance
        self.gain, self.read_noise = float(gain), float(read_noise)
        self.variance_offset = float(variance_offset)
        self.min_pixels = int(min_pixels)
        if variance == "azimuthal" and self.min_pixels < 2:
            raise ValueError("the azimuthal variance needs min_pixels >= 2")
        self.q_step = float(q_step)
        self.n_q = int(np.ceil((q_max - q_min) / q_step - 1e-9))
        self.q = q_min + (np.arange(self.n_q) + 0.5) * self.q_step
        self.q_min = float(q_min)
        self.eta_range = (float(eta_range[0]), float(eta_range[1]))
        # One validated spec for everything below. validate() may rewrite the
        # geometry (a pixel-valued RhoD), so the binning and the per-pixel Q map
        # must share it. It insists on a radial binning, which a spec from a
        # calibration lacks and the Q binning ignores.
        self.spec = dataclasses.replace(
            spec, EtaMin=self.eta_range[0], EtaMax=self.eta_range[1],
            EtaBinSize=self.eta_range[1] - self.eta_range[0],
            RMin=0.0, RMax=1.0, RBinSize=1.0, QBinSize=0.0)
        self.spec.validate()
        self.raw_shape = self._raw_shape(self.spec)
        self._mask_post = self._to_geometry_frame(mask)
        self._efficiency = detector_efficiency
        self.geometry = self._geometry(self._mask_post)
        ones = torch.ones(int(self.geometry.valid.numel()), dtype=torch.float64)
        counts = torch.zeros(self.n_q, dtype=torch.float64)
        v = self.geometry.valid
        counts.index_add_(0, self.geometry.flat_bin[v], ones[v])
        self.n_pixels = counts.numpy()
        self.covered = self.n_pixels >= self.min_pixels
        if not self.covered.any():
            raise ValueError("no Q bin has enough pixels: check q_min/q_max against the geometry")
        inside = np.flatnonzero(self.covered)
        holes = np.flatnonzero(~self.covered[inside[0]:inside[-1] + 1])
        if holes.size:
            log.warning(
                "%d Q bins inside the covered range have fewer than %d pixels "
                "(first at Q %.3f): q_step %.4g is fine compared with the pixel "
                "spacing, or a mask removes whole shells", holes.size,
                self.min_pixels, self.q[inside[0] + holes[0]], self.q_step)
        self._sliver = None

    # ------------------------------------------------------------- geometry
    @staticmethod
    def _raw_shape(spec) -> tuple[int, int]:
        ny, nz = int(spec.NrPixelsY), int(spec.NrPixelsZ)
        # NrPixelsY/Z describe the frame AFTER the transform; a transpose swaps them.
        if sum(1 for op in spec.TransOpt if op == 3) % 2:
            ny, nz = nz, ny
        return nz, ny

    def _to_geometry_frame(self, mask):
        if mask is None:
            return None
        import torch
        from midas_integrate_v2.binning.trans_opt import apply_trans_opt_forward

        m = np.asarray(mask) != 0
        if m.shape != self.raw_shape:
            raise ValueError(f"mask is {m.shape}, frames are {self.raw_shape}")
        t = torch.as_tensor(m.astype(np.float64))
        if any(op != 0 for op in self.spec.TransOpt):
            t = apply_trans_opt_forward(t, self.spec.TransOpt,
                                        NrPixelsY=m.shape[1], NrPixelsZ=m.shape[0])
        return t.numpy() > 0.5

    def _pixel_q(self):
        import torch
        from midas_integrate_v2.forward import eval_pixel_REta
        from midas_integrate_v2.pdf import R_px_to_Q

        with torch.no_grad():
            R, eta = eval_pixel_REta(self.spec)
            q = R_px_to_Q(R, Lsd_um=self.spec.Lsd, px_um=self.spec.mean_pixel_um(),
                          lambda_A=self.spec.Wavelength)
        return q, eta

    def _geometry(self, mask_post):
        import torch
        from midas_integrate_v2.binning import HardBinGeometry

        spec = self.spec
        geom = HardBinGeometry.from_spec_q(spec, self.q_min, self.q_step, self.n_q,
                                           mask=mask_post)
        if self._efficiency:
            from midas_pdf.corrections import detector_efficiency

            q, _ = self._pixel_q()
            eff = detector_efficiency(
                q.reshape(-1), wavelength_A=float(spec.Wavelength), **self._efficiency)
            base = geom.pixel_divisor
            geom.pixel_divisor = eff if base is None else base * eff
        return geom

    # ------------------------------------------------------------ reduction
    def _integrate(self, image, dark, geometry):
        import torch
        from midas_integrate_v2 import integrate_hard_with_variance

        raw = np.asarray(image, dtype=np.float64)
        if raw.shape != self.raw_shape:
            raise ValueError(f"frame is {raw.shape}, the geometry expects {self.raw_shape}")
        signal = raw - dark if dark is not None else raw
        if not np.isfinite(signal).all():
            raise ValueError(
                f"{int((~np.isfinite(signal)).sum())} non-finite pixels in the frame or dark")
        if self.variance_model == "poisson":
            var = poisson_variance(raw, dark=dark, gain=self.gain, read_noise=self.read_noise)
            model = "poisson"
        elif self.variance_model == "linear":
            var = self.variance_offset + self.gain * np.clip(signal, 0.0, None)
            model = "poisson"           # "use the per-pixel variance given"
        else:
            var, model = None, "azimuthal"
        mean, sigma = integrate_hard_with_variance(
            torch.as_tensor(signal), geometry,
            variance_image=None if var is None else torch.as_tensor(var),
            error_model=model)
        return mean.numpy()[0], sigma.numpy()[0] ** 2

    def reduce(self, image, *, dark=None) -> tuple[np.ndarray, np.ndarray]:
        """``(intensity, variance)`` on :attr:`q`; NaN where :attr:`covered` is False."""
        inten, var = self._integrate(image, dark, self.geometry)
        return (np.where(self.covered, inten, np.nan),
                np.where(self.covered, var, np.nan))

    def sliver_check(self, image, *, dark=None, sliver_deg: float = 1.0,
                     q_range: tuple[float, float] | None = None) -> dict:
        """Is the variance right?  Compare two interleaved halves of one frame.

        The azimuth is cut into slivers of ``sliver_deg``; odd and even ones are
        integrated separately.  The two halves see the same intensity, so
        ``z = (I_odd - I_even) / sqrt(var_odd + var_even)`` should scatter with
        unit width over Q.  Returns ``robust_std`` (1.4826 x median absolute
        deviation of z): multiply sigma by it.  It also catches only noise that
        differs between neighbouring slivers, so errors common to the whole
        ring (flux, dark offset, a correction) are invisible to it.
        """
        if self._sliver is None or self._sliver[0] != sliver_deg:
            _, eta = self._pixel_q()
            odd = (np.floor((eta.numpy() - self.eta_range[0]) / sliver_deg).astype(np.int64) % 2) == 1
            base = (np.zeros(odd.shape, bool) if self._mask_post is None
                    else self._mask_post)
            self._sliver = (sliver_deg, self._geometry(base | ~odd), self._geometry(base | odd))
        _, g_odd, g_even = self._sliver
        a, va = self._integrate(image, dark, g_odd)
        b, vb = self._integrate(image, dark, g_even)
        with np.errstate(invalid="ignore", divide="ignore"):
            z = (a - b) / np.sqrt(va + vb)
        ok = np.isfinite(z) & self.covered
        if q_range is not None:
            ok &= (self.q >= q_range[0]) & (self.q <= q_range[1])
        if ok.sum() < 20:
            raise ValueError(f"only {int(ok.sum())} usable Q bins for the sliver check")
        zz = z[ok]
        robust = float(1.4826 * np.median(np.abs(zz - np.median(zz))))
        return {"robust_std": robust, "median_z": float(np.median(zz)),
                "n_bins": int(ok.sum()), "sliver_deg": float(sliver_deg),
                "z": z, "q": self.q}

    def describe(self) -> str:
        inside = self.q[self.covered]
        on = [n for n in ("SolidAngleCorrection", "PolarizationCorrection")
              if int(getattr(self.spec, n, 0) or 0)]
        if self._efficiency:
            on.append("detector efficiency")
        return (f"{self.n_q} Q bins of {self.q_step:g} A^-1, covered "
                f"{inside.min():.2f}..{inside.max():.2f}; corrections: "
                f"{', '.join(on) or 'NONE'}; variance: {self.variance_model}")


def reduce_pattern(
    binner: QBinner,
    files: Sequence[str | Path] | str | Path,
    *,
    data_path: str = "exchange/data",
    dark_path: str | None = "exchange/data_dark",
    dark_file: str | Path | None = None,
    monitor_path: str | None = None,
    monitor_dark: float | None = None,
    skip_frames: int = 0,
) -> Pattern:
    """One pattern from single-position frames (air scatter, a bulk reference).

    All frames of all files are combined as ``sum(I) / sum(monitor)``, or as a
    plain mean without a monitor.
    """
    h5py = _h5()
    if isinstance(files, (str, Path)):
        files = [files]
    if not files:
        raise ValueError("reduce_pattern needs at least one file")
    total = np.zeros(binner.n_q)
    var = np.zeros(binner.n_q)
    mon_sum, n = 0.0, 0
    for f in map(Path, files):
        with h5py.File(f, "r") as fh:
            n_frames = _stack_shape(fh, f, data_path)[0]
            dark = None
            if dark_path is not None:
                if dark_file is None:
                    dark = _mean_frames(fh, dark_path)
                else:
                    with h5py.File(dark_file, "r") as dh:
                        dark = _mean_frames(dh, dark_path)
            d = fh[data_path]
            mon = None
            if monitor_path is not None:
                mon = read_monitor(f, monitor_path, data_path=data_path,
                                   dark_path=dark_path, monitor_dark=monitor_dark)
            for k in range(skip_frames, n_frames):
                img = np.asarray(d if d.ndim == 2 else d[k])
                i, v = binner.reduce(img, dark=dark)
                total += i
                var += v
                n += 1
                if mon is not None:
                    if not mon[k] > 0:
                        raise ValueError(f"{f}: monitor not positive in frame {k}")
                    mon_sum += float(mon[k])
    if n == 0:
        raise ValueError("no frames left after skipping")
    if monitor_path is None:
        return Pattern(binner.q.copy(), total / n, var / n ** 2, None, n)
    return Pattern(binner.q.copy(), total / mon_sum, var / mon_sum ** 2, mon_sum / n, n)
