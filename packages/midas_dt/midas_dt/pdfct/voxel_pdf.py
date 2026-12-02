"""Patterns to S(Q) and G(r), through midas_pdf.

One chain for a bulk pattern, a region mean and a map of voxels, so that a
voxel can be compared with a bulk reference measured on the same instrument:

    S = [scale (I - b) - Compton - (<f²> - <f>²)] / <f>²        midas_pdf.faber_ziman_S
    scale: <S - 1> = 0 over the high-Q window ``q_tail``       midas_pdf.high_q_scale
    G(r) = (2/π) ∫ Q (S - 1) sin(Qr) W dQ                     fourier_sine_transform

The scale is anchored on each pattern's own tail, so anything additive left
there (multiple scattering, fluorescence, an uncorrected angle-dependent
efficiency) goes into it.  Nothing here corrects multiple scattering.
``sigma`` carries the pattern's noise through the transform; it does not
include the uncertainty of the scale or of any correction.
"""

from __future__ import annotations

import json
import logging
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

import numpy as np

from .volume import QVolume

__all__ = ["PDFResult", "PDFVolume", "pattern_pdf", "volume_pdf", "roi_pdf"]

log = logging.getLogger(__name__)


@dataclass
class PDFResult:
    """``S`` on ``q`` and ``G`` on ``r``; leading axes are those of the input."""

    q: np.ndarray
    S: np.ndarray
    sigma_S: np.ndarray
    r: np.ndarray
    G: np.ndarray
    sigma_G: np.ndarray
    scale: np.ndarray
    lowr_ratio: np.ndarray | None = None


@dataclass
class PDFVolume:
    """G(r) of every labelled voxel: ``G[ir, row, col]``, NaN elsewhere."""

    r: np.ndarray
    G: np.ndarray
    sigma_G: np.ndarray | None
    scale: np.ndarray
    labels: np.ndarray
    q: np.ndarray
    S: np.ndarray
    lowr_ratio: np.ndarray | None = None
    meta: dict = field(default_factory=dict)

    def save(self, path: str | Path) -> Path:
        import h5py

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as fh:
            for name in ("r", "q", "labels", "scale"):
                fh[name] = getattr(self, name)
            for name in ("G", "sigma_G", "S", "lowr_ratio"):
                v = getattr(self, name)
                if v is not None:
                    fh.create_dataset(name, data=v.astype(np.float32), compression="gzip",
                                      compression_opts=1, shuffle=True)
            fh.attrs["meta"] = json.dumps(self.meta, default=str)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "PDFVolume":
        import h5py

        with h5py.File(path, "r") as fh:
            get = lambda n: fh[n][:] if n in fh else None          # noqa: E731
            return cls(r=fh["r"][:], G=fh["G"][:], sigma_G=get("sigma_G"), scale=fh["scale"][:],
                       labels=fh["labels"][:], q=fh["q"][:], S=fh["S"][:],
                       lowr_ratio=get("lowr_ratio"), meta=json.loads(fh.attrs["meta"]))


def _lowr_ratio(r, G, number_density, r_low):
    """rms of ``G + 4 pi rho0 r`` below ``r_low`` over the largest peak above it."""
    low = (r > 0.3) & (r <= r_low)
    high = r > r_low
    if low.sum() < 3 or high.sum() < 3:
        raise ValueError(f"r grid does not straddle r_low = {r_low}")
    dev = np.sqrt(np.mean((G[..., low] + 4 * np.pi * number_density * r[low]) ** 2, axis=-1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return dev / np.max(G[..., high], axis=-1)


def pattern_pdf(
    q, intensity, composition, *,
    wavelength_A: float,
    r,
    q_tail: tuple[float, float],
    q_range: tuple[float, float] | None = None,
    sigma=None,
    window: str = "lorch",
    compton: bool = True,
    background=None,
    r_low: float | None = None,
) -> PDFResult:
    """Reduce ``intensity`` ``(..., n_q)`` to S(Q) and G(r).

    Q points that are non-finite in EVERY pattern (no detector coverage) are
    dropped; a pattern with other non-finite values gives NaN.

    Parameters
    ----------
    q_tail : (lo, hi)
        High-Q window that anchors the scale.
    q_range : (lo, hi), optional
        Points used in the transform.  The upper limit is also the window's.
    r_low : float, optional
        With ``composition.number_density`` set, report ``lowr_ratio``: how far
        G departs from ``-4 pi rho0 r`` below ``r_low``, relative to the largest
        peak.  A physical G(r) follows that line there.
    """
    import torch
    from midas_pdf import faber_ziman_S, fourier_sine_transform, high_q_scale

    q = np.asarray(q, dtype=np.float64)
    inten = np.asarray(intensity, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    if inten.shape[-1] != q.size:
        raise ValueError(f"intensity {inten.shape} does not end in n_q = {q.size}")
    flat = inten.reshape(-1, q.size)
    use = np.isfinite(flat).any(axis=0)
    if q_range is not None:
        use &= (q >= q_range[0]) & (q <= q_range[1])
        inside = q[np.isfinite(flat).any(axis=0)]
        if inside.size and q_range[1] > inside.max() + 2 * np.median(np.diff(q)):
            warnings.warn(f"q_range reaches {q_range[1]} but data end at {inside.max():.2f}",
                          UserWarning, stacklevel=2)
    use &= q > 0
    if use.sum() < 10:
        raise ValueError("fewer than 10 usable Q points")
    qu = q[use]
    tail_used = (qu >= q_tail[0]) & (qu <= q_tail[1])
    if tail_used.sum() < 10:
        raise ValueError(f"q_tail {q_tail} holds fewer than 10 of the Q points used")
    dq = float(np.median(np.diff(qu)))
    if r.max() > np.pi / dq:
        warnings.warn(
            f"r up to {r.max():g} A exceeds pi/dQ = {np.pi / dq:.1f} A for a Q step "
            f"of {dq:g}: use a finer Q step", UserWarning, stacklevel=2)

    iu = torch.as_tensor(inten[..., use])
    qt = torch.as_tensor(qu)
    bg = None
    if background is not None:
        bg = torch.as_tensor(np.asarray(background, dtype=np.float64)[..., use])
    cmp = composition.compton(qt, wavelength_A=wavelength_A) if compton else None
    scale = high_q_scale(iu, qt, composition, wavelength_A=wavelength_A, q_tail=q_tail,
                         compton=cmp, background=bg)
    sig = None
    if sigma is not None:
        sig = torch.as_tensor(np.nan_to_num(np.asarray(sigma, dtype=np.float64)[..., use]))
    S, sigma_S = faber_ziman_S(iu, qt, composition, wavelength_A=wavelength_A, scale=scale,
                               compton=cmp, background=bg, sigma_intensity=sig)
    upper = None if q_range is None else float(min(q_range[1], qu[-1]))
    G, sigma_G = fourier_sine_transform(qt, S, torch.as_tensor(r), Q_max=upper,
                                        window=window, sigma_S=sigma_S)
    G = G.numpy()
    ratio = None
    if r_low is not None:
        if composition.number_density is None:
            raise ValueError("r_low needs composition.number_density")
        ratio = _lowr_ratio(r, G, composition.number_density, r_low)
    return PDFResult(q=qu, S=S.numpy(), sigma_S=sigma_S.numpy(), r=r, G=G,
                     sigma_G=sigma_G.numpy(), scale=scale.numpy(), lowr_ratio=ratio)


def volume_pdf(
    volume: QVolume, labels, compositions: Mapping[int, object], *,
    wavelength_A: float, r, q_tail, chunk: int = 2000, r_low: float | None = None,
    **kw,
) -> PDFVolume:
    """G(r) for every voxel with a label that has a composition.

    ``labels`` is ``(size, size)`` int (``-1`` = leave out);
    ``compositions[label]`` a :class:`midas_pdf.Composition`.  Remaining keywords
    go to :func:`pattern_pdf`.
    """
    labels = np.asarray(labels)
    if labels.shape != (volume.size, volume.size):
        raise ValueError(f"labels must be ({volume.size}, {volume.size}), got {labels.shape}")
    present = [int(v) for v in np.unique(labels) if v >= 0]
    missing = [v for v in present if v not in compositions]
    if missing:
        raise KeyError(f"no composition for label(s) {missing}")
    if not present:
        raise ValueError("no labelled voxel")
    r = np.asarray(r, dtype=np.float64)
    shape = (volume.size, volume.size)
    G = np.full((r.size, *shape), np.nan, np.float32)
    sig = None if volume.sigma is None else np.full_like(G, np.nan)
    scale = np.full(shape, np.nan)
    ratio = np.full(shape, np.nan) if r_low is not None else None
    S_all, q_used = None, None
    covered = np.isfinite(volume.intensity[:, labels >= 0]).any(axis=1)
    for lab in present:
        rows, cols = np.nonzero(labels == lab)
        for k in range(0, rows.size, chunk):
            rr, cc = rows[k:k + chunk], cols[k:k + chunk]
            pat = volume.intensity[:, rr, cc].T.astype(np.float64)
            pat[:, ~covered] = np.nan
            s = None if volume.sigma is None else volume.sigma[:, rr, cc].T
            res = pattern_pdf(volume.q, pat, compositions[lab], wavelength_A=wavelength_A,
                              r=r, q_tail=q_tail, sigma=s, r_low=r_low, **kw)
            if S_all is None:
                q_used = res.q
                S_all = np.full((q_used.size, *shape), np.nan, np.float32)
            G[:, rr, cc] = res.G.T
            S_all[:, rr, cc] = res.S.T
            scale[rr, cc] = res.scale
            if sig is not None:
                sig[:, rr, cc] = res.sigma_G.T
            if ratio is not None:
                ratio[rr, cc] = res.lowr_ratio
    bad = int(np.isnan(scale[labels >= 0]).sum())
    if bad:
        warnings.warn(f"{bad} voxels could not be normalised (non-positive tail or "
                      "non-finite pattern) and are NaN", UserWarning, stacklevel=2)
    meta = {"wavelength_A": wavelength_A, "q_tail": list(q_tail), "r_low": r_low,
            "compositions": {str(k): compositions[k].as_dict() for k in present},
            "options": {k: (v if np.isscalar(v) or v is None else list(v)) for k, v in kw.items()
                        if k != "background"},
            "volume": volume.meta}
    return PDFVolume(r=r, G=G, sigma_G=sig, scale=scale, labels=labels, q=q_used, S=S_all,
                     lowr_ratio=ratio, meta=meta)


def roi_pdf(volume: QVolume, name: str, composition, **kw) -> PDFResult:
    """G(r) of a region whose mean pattern was accumulated during reconstruction.

    Its sigma comes from the Monte-Carlo samples of the region mean, which
    includes the correlation between the voxels.
    """
    if name not in volume.roi_mean:
        raise KeyError(f"no region {name!r}; pass rois= to reconstruct_volume "
                       f"(have {sorted(volume.roi_mean)})")
    s = volume.roi_sigma[name]
    return pattern_pdf(volume.q, volume.roi_mean[name], composition,
                       sigma=None if np.isnan(s).all() else s, **kw)
