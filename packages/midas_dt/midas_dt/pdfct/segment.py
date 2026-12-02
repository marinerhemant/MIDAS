"""Which voxels are sample, and which belong together.

Composition is an input to the normalisation and cannot be read off a single
voxel, so voxels are first grouped by the SHAPE of their patterns; you then say
what each group is.  Check the grouping against the images: it is a k-means
clustering, not a phase identification.
"""

from __future__ import annotations

import logging

import numpy as np

from .volume import QVolume

__all__ = ["sample_mask", "cluster_voxels"]

log = logging.getLogger(__name__)


def sample_mask(volume: QVolume, *, q_range: tuple[float, float] | None = None,
                threshold: float = 0.2) -> np.ndarray:
    """Voxels whose mean intensity exceeds ``threshold`` x the 99th percentile."""
    img = volume.mean_image(q_range)
    top = np.nanpercentile(img, 99)
    if not top > 0:
        raise ValueError(
            "the reconstructed intensity is not positive: check the dark, the air "
            "subtraction and the rotation axis")
    return np.nan_to_num(img, nan=-np.inf) > threshold * top


def cluster_voxels(volume: QVolume, n_clusters: int, *, mask: np.ndarray | None = None,
                   q_range: tuple[float, float] | None = None, seed: int = 0,
                   n_restarts: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Group sample voxels by pattern shape.

    Each voxel's pattern over ``q_range`` is divided by its own mean (removing
    density and partial filling) and clustered with k-means.

    Returns ``(labels, centres)``: ``labels`` is ``(size, size)`` int, ``-1``
    outside the mask and ``0..n-1`` ordered by decreasing size; ``centres`` is
    ``(n_clusters, n_q_used)``.
    """
    from scipy.cluster.vq import kmeans2

    if n_clusters < 1:
        raise ValueError("n_clusters must be >= 1")
    if mask is None:
        mask = sample_mask(volume, q_range=q_range)
    sel_q = np.isfinite(volume.intensity).all(axis=(1, 2))
    if not sel_q.any():
        sel_q = np.isfinite(volume.intensity[:, mask]).all(axis=1)
    if q_range is not None:
        sel_q &= (volume.q >= q_range[0]) & (volume.q <= q_range[1])
    if sel_q.sum() < 2:
        raise ValueError("fewer than 2 usable Q points for clustering")
    x = volume.intensity[sel_q][:, mask].T.astype(np.float64)       # (n_vox, n_q)
    mean = x.mean(axis=1, keepdims=True)
    good = (mean[:, 0] > 0) & np.isfinite(x).all(axis=1)
    if good.sum() < n_clusters:
        raise ValueError(f"only {int(good.sum())} usable voxels for {n_clusters} clusters")
    x = x[good] / mean[good]

    best = None
    for k in range(max(1, n_restarts)):
        centres, lab = kmeans2(x, n_clusters, minit="++", iter=100,
                               seed=np.random.default_rng(seed + k))
        if np.unique(lab).size < n_clusters:
            continue
        inertia = float(((x - centres[lab]) ** 2).sum())
        if best is None or inertia < best[0]:
            best = (inertia, centres, lab)
    if best is None:
        raise ValueError(
            f"k-means could not form {n_clusters} non-empty clusters; ask for fewer")
    _, centres, lab = best
    order = np.argsort(-np.bincount(lab, minlength=n_clusters), kind="stable")
    rank = np.empty(n_clusters, int)
    rank[order] = np.arange(n_clusters)
    labels = np.full(mask.shape, -1, dtype=np.int64)
    flat = np.flatnonzero(mask.reshape(-1))[good]
    labels.reshape(-1)[flat] = rank[lab]
    return labels, centres[order]
