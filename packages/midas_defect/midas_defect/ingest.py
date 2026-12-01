"""Front end: raw rotation frames → mask, background, 3-D spot list.

Everything else in `midas_defect` starts from a q-space voxel cloud or a spot
list and assumes somebody else produced it. This module is that somebody.

Why it is 3-D and not per-frame
-------------------------------
`midas_peakfit.connected` labels 8-connected blobs **within one frame**, which
is right for FF-HEDM peak fitting. It is wrong here. A reflection is a single
object that sweeps through the Bragg condition over several ω frames, so
per-frame segmentation counts it once per frame and leaves no way to tell a
genuine second reflection from the same one a frame later. Labelling in
(ω, row, col) makes one reflection one object and returns ω as a fitted
coordinate rather than a label.

Why the background is polar
---------------------------
An isotropic rolling median is the wrong shape: the background is strongly
radial (beamstop falloff, powder rings), so a disk straddling a radial gradient
mis-estimates it. Taking the median within (2θ, azimuth-sector) cells removes
what is azimuthally uniform — smooth background *and* powder rings — and keeps
what is localised — Bragg spots, streaks, rods.

The number of azimuth sectors is not a free knob. One sector assumes the
background is azimuthally uniform, which it is not for a cell that absorbs
through anvils and a gasket by an azimuth-dependent amount. :func:`choose_sectors`
picks it by a control that can fail: the signal is positive-only, so every
coherent *negative* structure the subtraction leaves behind is an artifact of
the background model. Fewer negatives is a better model.

Counting what was discarded
---------------------------
Every function here that selects a subset also reports how many it rejected.
This is not decoration. In the analysis this module was extracted from, "keep
one, discard the rest" silently drove a result four separate times — the worst
case discarded 43 of 45 reflections and then reported a rate over the surviving
2 as if it were a rate over 45.

Why ``max_workers`` means threads, not processes
-------------------------------------------------
:func:`subtract_background`, :func:`choose_sectors` and :func:`find_blobs_3d` (via
:func:`_bridge_gaps`) accept a ``max_workers`` keyword, default ``1`` (today's serial
behaviour, unchanged). Measured on frames/candidates/gap-bridge chunks: ``scipy.ndimage``'s
filter/label C code and ``pandas``'s groupby-median Cython code both release the GIL for long
enough that plain ``concurrent.futures.ThreadPoolExecutor`` gives real wall-clock parallelism,
with no pickling, no ``multiprocessing.shared_memory`` bookkeeping, and no risk of the
``spawn``-context "unguarded top-level code re-executes in every worker" trap. Each parallel
unit of work (one frame, one sector-candidate, one frame-chunk) writes to a disjoint slice of a
pre-allocated output array and touches no other shared state, so the result is bit-identical to
the serial path *by construction* for any ``max_workers``, not merely "tested and passed" --
confirmed over randomized trials in ``test_ingest.py`` regardless.

Pass ``max_workers`` explicitly rather than defaulting to ``os.cpu_count()``: a caller already
running inside its own worker pool (e.g. a raster-position-level
:func:`midas_defect.bootstrap.parallel.bootstrap_pool` across many positions) must be able to
keep these inner thread pools at 1 to avoid oversubscribing the same cores twice.
:func:`choose_sectors` treats ``max_workers`` as one total budget: it threads its own
candidate loop first and hands each candidate's :func:`subtract_background` only the threads
left over (``max_workers // concurrent candidates``), so pools nest without ever exceeding the
budget.

References
----------
Extracted and generalised from the La₃Ni₂O₇ DAC analysis (HPCAT Sector 16,
Aug 2026); see that project's ``PORT_TO_MIDAS.md``.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import ndimage

__all__ = [
    "MaskResult", "BackgroundChoice", "RingSet",
    "build_mask", "polar_median_background", "subtract_background",
    "count_signed_blobs", "choose_sectors",
    "find_blobs_3d", "SPOT_COLUMNS",
    "detect_powder_rings", "flag_powder",
]

#: 26-connectivity in (ω, row, col).
_CONN3 = np.ones((3, 3, 3), bool)

#: Columns of the spot table returned by :func:`find_blobs_3d`. Everything up to and including
#: ``kurt_omega`` describes ONE row's own sub-peak (post-watershed-split, if it split at all);
#: everything from ``extent_frame`` on describes the SAME shape statistics computed on the whole,
#: unsplit connected-component blob that row's sub-peak came from -- see ``find_blobs_3d``'s own
#: docstring for why both are reported, and why they are IDENTICAL for a row whose blob never
#: split (``full_n_sub_peaks == 1``), by construction rather than by coincidence.
SPOT_COLUMNS = (
    "blob_id", "sub_id", "frame", "row", "col",
    "integrated", "volume_vox", "n_frames", "peak_counts",
    "length_px", "width_px", "pos_angle_deg", "aspect",
    "skew_length", "skew_width", "kurt_length", "kurt_width",
    "omega_width_frames", "skew_omega", "kurt_omega",
    "extent_frame", "extent_row", "extent_col",
    "full_volume_vox", "full_n_frames", "full_peak_counts",
    "full_length_px", "full_width_px", "full_pos_angle_deg", "full_aspect",
    "full_skew_length", "full_skew_width", "full_kurt_length", "full_kurt_width",
    "full_omega_width_frames", "full_skew_omega", "full_kurt_omega",
    "full_extent_frame", "full_extent_row", "full_extent_col",
    "full_n_sub_peaks",
)


# ---------------------------------------------------------------------------
# 1. mask
# ---------------------------------------------------------------------------

@dataclass
class MaskResult:
    """A detector mask plus an account of where each masked pixel came from."""
    mask: np.ndarray                 # (n_rows, n_cols) bool, True = masked
    negative: np.ndarray             # bool, vendor gap/defect convention
    low_count: np.ndarray            # bool, persistently low = dead or shadowed
    median_frame: np.ndarray         # per-pixel median over the frames
    grow: int
    low_count_threshold: float

    @property
    def counts(self) -> Dict[str, int]:
        return {
            "negative": int(self.negative.sum()),
            "low_count": int(self.low_count.sum()),
            "grown": int(self.mask.sum() - (self.negative | self.low_count).sum()),
            "total": int(self.mask.sum()),
            "pixels": int(self.mask.size),
        }

    def __str__(self) -> str:
        c = self.counts
        return (f"mask: {c['total']} px ({100*c['total']/c['pixels']:.2f} %) = "
                f"{c['negative']} gap/defect + {c['low_count']} low-count "
                f"(< {self.low_count_threshold:g}) + {c['grown']} from grow="
                f"{self.grow}")


def build_mask(frames: np.ndarray, *,
               low_count_threshold: float = 20.0,
               grow: int = 2) -> MaskResult:
    """Build a detector mask from a rotation series.

    Two components, both explicit and separately reported:

    1. **Vendor gap/defect** — the Pilatus/Eiger convention that a negative
       pixel value marks a module gap or a known bad pixel.
    2. **Persistently low count** — dead pixels and the beamstop-mount shadow.
       Applied to the per-pixel *median over frames*, never to one frame: a
       pixel low once is counting statistics, a pixel low always is bad.

    ``grow`` dilates the finished mask. Pixels bordering a module gap have
    anomalous response and, after background subtraction, produce coherent
    *negative* structures. Growing removes them at negligible cost to signal;
    verify with :func:`count_signed_blobs` rather than assuming.

    ``low_count_threshold`` should sit in a plateau — sweep it and check the
    added-pixel count is flat, which separates "shadowed or dead" (near zero)
    from "normal". A tuned value that is not on a plateau is a red flag.

    Parameters
    ----------
    frames : (n_frames, n_rows, n_cols) array
        The raw rotation series, unmodified.
    """
    frames = np.asarray(frames)
    if frames.ndim != 3:
        raise ValueError(f"frames must be (n_frames, n_rows, n_cols), got {frames.shape}")
    if frames.shape[0] < 1:
        raise ValueError("need at least one frame")

    negative = frames[0] < 0
    median_frame = np.median(frames, axis=0)
    low_count = (median_frame < low_count_threshold) & ~negative
    mask = negative | low_count
    if grow:
        mask = ndimage.binary_dilation(mask, iterations=int(grow))
    return MaskResult(mask=mask, negative=negative, low_count=low_count,
                      median_frame=median_frame, grow=int(grow),
                      low_count_threshold=float(low_count_threshold))


# ---------------------------------------------------------------------------
# 2. background
# ---------------------------------------------------------------------------

def _grouped_median(cell: np.ndarray, value: np.ndarray, n_cells: int,
                    min_pixels_per_cell: int) -> Tuple[np.ndarray, np.ndarray]:
    """Per-group median of ``value``, grouped by the integer labels in
    ``cell`` (each in ``[0, n_cells)``, neither sorted nor grouped on
    input). Returns ``(med, have)``, both length ``n_cells``: ``med[i]`` is
    ``np.median`` of every ``value[j]`` with ``cell[j] == i`` (``0.0`` if
    fewer than ``min_pixels_per_cell`` such values), ``have[i]`` whether
    that group met the minimum.

    Replaces a ``for i in range(n_cells): np.median(value[cell == i])``
    loop -- for :func:`polar_median_background`'s default bin/sector grid
    that is tens of thousands of Python-level ``np.median`` calls per
    frame, the single dominant cost of solve-cell ingest (see
    ``midas_gui``'s ``solve_cell/pipeline.py``, ``choose_sectors``'s own
    docstring).

    Uses ``pandas.Series.groupby`` (hash-based, implemented in Cython;
    ``pandas`` is already a hard dependency of this module) rather than a
    ``cell``-and-``value`` ``lexsort``: at full-detector-resolution group
    counts (hundreds of thousands of pixels over tens of thousands of
    cells), a two-key sort over every pixel turned out to cost MORE than
    the Python loop it was meant to replace, while a hash-based group-by
    over the same data is close to an order of magnitude faster still --
    measured, not assumed, see the equivalence/timing script this change
    was validated with. Verified against ``np.median``'s own definition
    (including its even-count ``0.5 * (lo + hi)`` averaging) bit-for-bit
    over thousands of random groupings.
    """
    if value.size == 0:
        return np.zeros(n_cells), np.zeros(n_cells, bool)
    g = pd.Series(value).groupby(cell)
    idx = np.arange(n_cells)
    counts = g.size().reindex(idx, fill_value=0).to_numpy()
    have = counts >= min_pixels_per_cell
    med = g.median().reindex(idx, fill_value=0.0).to_numpy()
    med = np.where(have, med, 0.0)
    return med, have


def _polar_bins(tth_deg: np.ndarray, azimuth_deg: np.ndarray, mask: np.ndarray,
                n_sectors: int, tth_bin: float):
    """The (2θ, azimuth-sector) bin geometry :func:`polar_median_background` needs --
    everything that depends on ``tth_deg``/``azimuth_deg``/``mask``/``n_sectors``/``tth_bin``
    and NOT on one frame's pixel values.

    Split out so :func:`subtract_background` can compute it ONCE per call instead of once per
    frame: ``tth_deg``, ``azimuth_deg`` and ``mask`` never change across the frames of one
    rotation series, so recomputing ``ti``/``ai``/``good``/``cell`` every frame was pure waste.
    Returns ``(ti, ai, good, cell, n_tth, n_cells)``.
    """
    lo, hi = float(np.nanmin(tth_deg)), float(np.nanmax(tth_deg))
    n_tth = int((hi - lo) / tth_bin) + 1
    ti = np.clip(((tth_deg - lo) / tth_bin).astype(np.int32), 0, n_tth - 1)
    ai = np.clip(((azimuth_deg + 180.0) / (360.0 / n_sectors)).astype(np.int32),
                 0, n_sectors - 1)
    good = ~np.asarray(mask, bool)
    cell = (ti * n_sectors + ai)[good]
    n_cells = n_tth * n_sectors
    return ti, ai, good, cell, n_tth, n_cells


def _polar_median_background_from_bins(frame: np.ndarray, ti: np.ndarray, ai: np.ndarray,
                                       good: np.ndarray, cell: np.ndarray,
                                       n_tth: int, n_cells: int, n_sectors: int,
                                       min_pixels_per_cell: int, smooth_bins: int) -> np.ndarray:
    """:func:`polar_median_background`'s own computation, given bin geometry from
    :func:`_polar_bins` already computed -- see that function's docstring for why this split
    exists. ``frame`` must already be ``float64`` and shape-checked by the caller.
    """
    value = frame[good]
    med, have = _grouped_median(cell, value, n_cells, min_pixels_per_cell)
    med = med.reshape(n_tth, n_sectors)
    have = have.reshape(n_tth, n_sectors)

    # Fill along 2θ within each sector, then smooth in 2θ only. Smoothing
    # across sectors would undo the azimuthal dependence we are modelling.
    for j in range(n_sectors):
        nz = np.flatnonzero(have[:, j])
        if nz.size:
            med[:, j] = np.interp(np.arange(n_tth), nz, med[nz, j])
    if smooth_bins > 1:
        med = ndimage.uniform_filter1d(med, int(smooth_bins), axis=0)
    return med[ti, ai]


def polar_median_background(frame: np.ndarray,
                            tth_deg: np.ndarray,
                            azimuth_deg: np.ndarray,
                            mask: np.ndarray, *,
                            n_sectors: int = 8,
                            tth_bin: float = 0.02,
                            min_pixels_per_cell: int = 8,
                            smooth_bins: int = 5) -> np.ndarray:
    """Median background in (2θ, azimuth-sector) cells.

    ``n_sectors = 1`` reduces to a full-azimuth median, i.e. the assumption
    that the background is azimuthally uniform. Test that assumption before
    relying on it; see :func:`choose_sectors`.

    Masked pixels contribute nothing to the estimate but still receive a
    background value, so the returned array is the same shape as ``frame``.

    .. warning::

       The model is smoothed over ``smooth_bins`` bins in 2θ, so **it cannot
       follow a ring narrower than that window** and such a ring survives
       subtraction largely intact. Keep ``smooth_bins * tth_bin`` below the
       narrowest ring you need removed, or a sharp calibrant line will be
       carried through into the spot list as a train of false reflections.
       :func:`detect_powder_rings` measures the ring widths present, so the
       window can be checked against the data rather than guessed.
    """
    frame = np.asarray(frame, dtype=np.float64)
    for name, arr in (("tth_deg", tth_deg), ("azimuth_deg", azimuth_deg),
                      ("mask", mask)):
        if np.shape(arr) != frame.shape:
            raise ValueError(f"{name} shape {np.shape(arr)} != frame {frame.shape}")
    if n_sectors < 1:
        raise ValueError("n_sectors must be >= 1")

    ti, ai, good, cell, n_tth, n_cells = _polar_bins(tth_deg, azimuth_deg, mask,
                                                     n_sectors, tth_bin)
    return _polar_median_background_from_bins(frame, ti, ai, good, cell, n_tth, n_cells,
                                              n_sectors, min_pixels_per_cell, smooth_bins)


def subtract_background(frames: np.ndarray,
                        tth_deg: np.ndarray,
                        azimuth_deg: np.ndarray,
                        mask: np.ndarray, *,
                        n_sectors: int = 8,
                        tth_bin: float = 0.02,
                        max_workers: int = 1) -> np.ndarray:
    """Polar-median-subtract every frame; masked pixels come back as zero.

    ``max_workers`` (default 1, i.e. today's serial behaviour) runs that many frames at once on
    their own threads -- see the module docstring's "Why ``max_workers`` means threads, not
    processes" for why this is both real parallelism and never changes the result: each frame
    ``k`` writes only to its own ``out[k]`` row.
    """
    frames = np.asarray(frames)
    mask = np.asarray(mask, bool)
    out = np.empty(frames.shape, dtype=np.float32)
    # tth_deg/azimuth_deg/mask are the SAME for every frame of one rotation series, so the bin
    # geometry polar_median_background would otherwise recompute per frame is hoisted out here
    # and computed once -- see _polar_bins's own docstring. min_pixels_per_cell=8, smooth_bins=5
    # match polar_median_background's own defaults, which this call relied on implicitly before.
    ti, ai, good, cell, n_tth, n_cells = _polar_bins(tth_deg, azimuth_deg, mask,
                                                     n_sectors, tth_bin)

    def _one_frame(k: int) -> None:
        a = frames[k].astype(np.float64, copy=True)
        # Masked pixels must not drag the median of their own cell.
        a[mask] = np.median(a[~mask]) if (~mask).any() else 0.0
        bg = _polar_median_background_from_bins(a, ti, ai, good, cell, n_tth, n_cells,
                                                n_sectors, min_pixels_per_cell=8, smooth_bins=5)
        s = a - bg
        s[mask] = 0.0
        out[k] = s.astype(np.float32)

    n_workers = max(1, min(int(max_workers), frames.shape[0]))
    if n_workers <= 1:
        for k in range(frames.shape[0]):
            _one_frame(k)
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            list(ex.map(_one_frame, range(frames.shape[0])))
    return out


def count_signed_blobs(stack: np.ndarray, mask: np.ndarray, *,
                       threshold: float = 200.0,
                       min_vol: int = 10,
                       min_frames: int = 2) -> Tuple[int, int]:
    """Count coherent positive and negative structures in a subtracted stack.

    Diffraction is positive-only, so any coherent **negative** structure is an
    artifact of the background model. This is the control that lets a
    background be chosen rather than asserted — and it can fail.

    Returns ``(n_positive, n_negative)``.
    """
    stack = np.asarray(stack)
    real = ~np.broadcast_to(np.asarray(mask, bool), stack.shape)
    out: List[int] = []
    for sign in (1, -1):
        lab, n = ndimage.label(sign * stack > threshold, structure=_CONN3)
        if n == 0:
            out.append(0)
            continue
        vol = np.bincount(lab[real].ravel(), minlength=n + 1)
        ids = np.where(vol >= min_vol)[0]
        ids = ids[ids > 0]
        if not ids.size:
            out.append(0)
            continue
        # Number of DISTINCT frames each label appears in -- equivalent to
        # the `present` boolean matrix this replaced
        # (`present[ids].sum(1) >= min_frames`), built from one global
        # pairing of (label, frame) instead of an `np.unique` call per
        # frame.
        n_frames_total = stack.shape[0]
        nz = lab > 0
        frame_idx = np.broadcast_to(
            np.arange(n_frames_total)[:, None, None], lab.shape)[nz]
        pairs = lab[nz].astype(np.int64) * n_frames_total + frame_idx.astype(np.int64)
        uniq_label_per_frame = np.unique(pairs) // n_frames_total
        frames_per_label = np.bincount(uniq_label_per_frame, minlength=n + 1)
        out.append(int((frames_per_label[ids] >= min_frames).sum()))
    return out[0], out[1]


@dataclass
class BackgroundChoice:
    """Which azimuth-sector count won, and the control that chose it."""
    n_sectors: int
    stack: np.ndarray
    table: pd.DataFrame          # one row per candidate: n_sectors, pos, neg, ratio

    def __str__(self) -> str:
        return (f"background: {self.n_sectors} azimuth sectors "
                f"(negative/positive = "
                f"{self.table.set_index('n_sectors').loc[self.n_sectors, 'neg_over_pos']:.3f})")


def choose_sectors(frames: np.ndarray,
                   tth_deg: np.ndarray,
                   azimuth_deg: np.ndarray,
                   mask: np.ndarray, *,
                   candidates: Sequence[int] = (1, 8, 24, 48, 96),
                   threshold: float = 200.0,
                   min_vol: int = 10,
                   tth_bin: float = 0.02,
                   max_workers: int = 1) -> BackgroundChoice:
    """Pick the azimuth-sector count by the negative-structure control.

    Returns the winning subtracted stack together with the full comparison
    table, so the choice is auditable rather than asserted.

    ``max_workers`` (default 1, i.e. today's serial behaviour) is a total thread budget -- see
    the module docstring's "Why ``max_workers`` means threads, not processes". Up to
    ``min(max_workers, len(candidates))`` candidates run at once, and each candidate's own
    :func:`subtract_background` frame loop gets ``max_workers // that`` threads, so the total
    never exceeds ``max_workers`` and a single-candidate call still uses the whole budget.
    Candidates are reduced to the winner in ``candidates``' own order, not completion order, so
    a tied ``neg_over_pos`` keeps the same winner as the serial loop for any ``max_workers``.

    Memory: each candidate produces a full float32 subtracted stack. Losing stacks are freed
    as soon as they are beaten, so at most ``min(max_workers, len(candidates)) + 1`` stacks
    are alive at once (2 when serial).
    """
    def _run_one(n: int, inner: int) -> Tuple[np.ndarray, int, int]:
        stack = subtract_background(frames, tth_deg, azimuth_deg, mask,
                                    n_sectors=int(n), tth_bin=tth_bin, max_workers=inner)
        pos, neg = count_signed_blobs(stack, mask, threshold=threshold,
                                      min_vol=min_vol)
        return stack, pos, neg

    candidates = list(candidates)
    n_workers = max(1, min(int(max_workers), len(candidates)))
    # Threads the candidate pool cannot use (fewer candidates than max_workers, e.g. the common
    # single-candidate call once a panel's n_sectors is known) go to each candidate's own frame
    # loop instead, so the total stays <= max_workers and a one-candidate call is not serial.
    inner_workers = max(1, int(max_workers) // n_workers)

    rows = []
    best: Optional[Tuple[float, int, np.ndarray]] = None

    def _reduce(n: int, stack: np.ndarray, pos: int, neg: int) -> None:
        nonlocal best
        ratio = neg / max(pos, 1)
        rows.append({"n_sectors": int(n), "positive": pos, "negative": neg,
                     "neg_over_pos": ratio})
        if best is None or ratio < best[0]:
            best = (ratio, int(n), stack)

    # Reduce to the running best as results arrive, in `candidates` order, so a losing
    # candidate's full subtracted stack is freed instead of every candidate's stack being held
    # until the end (that held len(candidates) full float32 stacks at once). The threaded path
    # runs candidates in waves of n_workers for the same reason: at most n_workers + 1 stacks
    # (one wave plus the running best) are alive at any time.
    if n_workers <= 1:
        for n in candidates:
            _reduce(n, *_run_one(n, inner_workers))
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            for i in range(0, len(candidates), n_workers):
                wave = candidates[i:i + n_workers]
                for n, res in zip(wave, list(ex.map(lambda m: _run_one(m, inner_workers), wave))):
                    _reduce(n, *res)
                del res
    assert best is not None
    return BackgroundChoice(n_sectors=best[1], stack=best[2],
                            table=pd.DataFrame(rows))


# ---------------------------------------------------------------------------
# 3. 3-D spot finding
# ---------------------------------------------------------------------------

def _close_one(binary: np.ndarray, size: int) -> np.ndarray:
    """The box closing itself (odd ``size``: separable fast path; even: generic box path),
    on whatever frame-axis extent ``binary`` happens to have -- including a single frame, or
    any contiguous slice of the stack.

    Correct on an arbitrary slice because the structuring element never has extent along axis 0
    (see :func:`_bridge_gaps`'s own docstring): closing the whole stack in one call or closing
    each of several frame-chunks separately and concatenating gives the identical result, which
    is what lets :func:`_bridge_gaps` split this across threads.
    """
    if size % 2 == 1:
        # A box structuring element is separable: closing with the full
        # (1, size, size) box is IDENTICAL to dilating then eroding along
        # row and col independently as 1-D passes, because the box
        # neighbourhood is the Cartesian product of the row- and
        # col-neighbourhoods (no extent along the frame axis either way).
        # `cval=0` on every pass matches `binary_closing(..., border_value=0)`
        # -- scipy passes that same `border_value` to BOTH its internal
        # dilation and erosion step, not 0 then 1 as a "closing shouldn't
        # shrink at the border" convention might suggest (checked against
        # scipy's own source).
        #
        # `ndimage.maximum_filter1d`/`minimum_filter1d` replace scipy's
        # generic O(size^2)-per-voxel box morphology with an O(1)-per-voxel
        # sliding window, independent of `size` -- about 13x faster at the
        # default `size=21` on a 1024x1024x60 stack (measured). Restricted to
        # ODD sizes: `maximum_filter1d`'s `origin` convention for an EVEN
        # window does not line up with `binary_closing`'s for a box
        # structuring element, so even `gap_bridge` keeps the slower,
        # unconditionally-correct box path below. Verified bit-for-bit
        # against it for every odd size by
        # test_ingest.py::test_bridge_gaps_separable_fast_path_matches_box_closing.
        closed = ndimage.maximum_filter1d(binary, size=size, axis=1, mode="constant", cval=0)
        closed = ndimage.maximum_filter1d(closed, size=size, axis=2, mode="constant", cval=0)
        closed = ndimage.minimum_filter1d(closed, size=size, axis=1, mode="constant", cval=0)
        closed = ndimage.minimum_filter1d(closed, size=size, axis=2, mode="constant", cval=0)
    else:
        # A structuring element with no extent along axis 0 (the frame axis)
        # closes each frame independently of its neighbours -- same result as
        # a per-frame loop, in one call instead of `n_frames`.
        st = np.ones((1, size, size), bool)
        closed = ndimage.binary_closing(binary, structure=st)
    return closed


#: Working-set budget of :func:`_bridge_gaps`: total bytes of boolean input in flight across all
#: concurrent frame chunks.
_BRIDGE_CHUNK_BYTES = 32 * 2**20


def _bridge_gaps(binary: np.ndarray, mask: np.ndarray, size: int, *,
                 max_workers: int = 1) -> np.ndarray:
    """Reconnect a feature cut by a detector gap, frame by frame.

    Connectivity is added **only at masked pixels**, and only where a binary
    closing shows the feature continues on both sides. Nothing is invented in
    blank regions: a closing that spans a gap requires signal on either side.

    The frame axis is processed in contiguous chunks, with ``_BRIDGE_CHUNK_BYTES`` of input in
    flight in total across the concurrent chunks (and at least one chunk per worker), which
    keeps the closing's temporaries chunk-sized rather than stack-sized. ``max_workers > 1`` closes chunks on that many threads
    (``scipy.ndimage``'s filter/morphology C code releases the GIL for long enough that this is
    real parallelism, not pickling-bound multiprocessing -- see the module docstring's "Why
    ``max_workers`` means threads, not processes"). The structuring element has no extent
    along the frame axis and each chunk writes only its own disjoint slice of the output, so
    the result is identical to one unchunked call for any chunk size and any ``max_workers``.
    """
    if size <= 1:
        return binary
    n = binary.shape[0]
    n_workers = max(1, min(int(max_workers), n))
    # Frame-axis chunks bound the working set: closing the whole stack in one call holds
    # several full-stack temporaries at once (each separable pass allocates a new array, plus
    # the mask-AND and the final OR). Per chunk the temporaries are chunk-sized, and the result
    # is written into `out` in place. The budget is shared by the n_workers chunks in flight,
    # and there is at least one chunk per worker so every thread has work.
    frame_bytes = max(1, int(np.prod(binary.shape[1:])) * binary.itemsize)
    chunk = max(1, min(_BRIDGE_CHUNK_BYTES // (frame_bytes * n_workers), -(-n // n_workers)))
    starts = range(0, n, chunk)
    out = binary.copy()

    def _work(k0: int) -> None:
        sl = slice(k0, min(k0 + chunk, n))
        closed = _close_one(binary[sl], size)
        np.logical_and(closed, mask, out=closed)
        np.logical_or(out[sl], closed, out=out[sl])

    if n_workers <= 1:
        for k0 in starts:
            _work(k0)
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            list(ex.map(_work, starts))
    return out


def _split_blob(sub_img: np.ndarray, sub_mask: np.ndarray,
                ratio: float, floor: float) -> np.ndarray:
    """Watershed one blob into sub-peaks, seeded by SCALE-FREE prominence.

    ``ratio`` is how far a maximum must rise above its saddle as a *multiple*
    of the saddle, not as a count. Implemented as h-maxima on log intensity,
    where a constant h is a constant ratio, so a 10³-count peak and a 10⁶-count
    peak are judged on equal terms.

    Two scale-dependent criteria were tried first and both failed, for the same
    reason — the threshold was tied to something other than the peak itself.
    Absolute prominence shatters bright streaks; prominence relative to the
    *blob* maximum annihilates weak-but-real lobes in a blob that spans orders
    of magnitude. Neither failure is visible without hand-marked ground truth.
    """
    from skimage.morphology import h_maxima
    from skimage.segmentation import watershed

    if ratio <= 1:
        seeds = (sub_img == ndimage.maximum_filter(sub_img, size=(3, 5, 5))) & sub_mask
    else:
        lg = np.log10(np.clip(sub_img, floor, None))
        seeds = (h_maxima(lg, np.log10(float(ratio))) > 0) & sub_mask
    if not seeds.any():
        return sub_mask.astype(np.int32)
    seed_lab, n_seed = ndimage.label(seeds, structure=_CONN3)
    if n_seed <= 1:
        return sub_mask.astype(np.int32)
    return watershed(-sub_img, markers=seed_lab, mask=sub_mask)


def _weighted_central_moments(d: np.ndarray, w: np.ndarray) -> Tuple[float, float, float]:
    """Weighted variance, skewness, and excess (Fisher) kurtosis of a 1-D deviation.

    Skewness/kurtosis are ``nan`` when the variance is exactly zero — an honest
    value, not a divide-by-epsilon that reads like a measurement (matches how
    :func:`find_blobs_3d` reports ``aspect`` as ``inf`` rather than a huge
    finite number for the same reason).
    """
    W = float(w.sum())
    var = float((w * d * d).sum() / W)
    if var <= 0.0:
        return var, float("nan"), float("nan")
    skew = float((w * d ** 3).sum() / W) / var ** 1.5
    kurt = float((w * d ** 4).sum() / W) / var ** 2 - 3.0
    return var, skew, kurt


def _region_shape_stats(idx: np.ndarray, wt: np.ndarray) -> dict:
    """Extent, in-plane second/third/fourth moments, and the ω-axis moments for one set of
    weighted voxels -- the exact computation :func:`find_blobs_3d` needs twice per blob: once on
    a single watershed sub-peak's own voxels, and once more on the WHOLE unsplit connected
    -component blob's voxels, so "segmented" and "full" shape numbers come from one
    implementation rather than two that can quietly drift apart.

    ``idx`` is ``(3, N)`` local ``(frame, row, col)`` integer indices, ``wt`` the intensity
    weight at each -- both already restricted to the region being described (a sub-peak's ``mm``
    or a blob's ``m``); this function has no opinion on how that region was chosen, only on what
    to report about it.

    ``extent_*`` is the plain axis-aligned bounding-box size (``max - min + 1`` voxels along each
    raw axis) -- deliberately NOT the same thing as ``length_px``/``width_px`` below: extent
    answers "how many voxels does this span, in the array's own axes", the covariance-ellipse
    length/width answer "how wide is it along ITS OWN major/minor axis, intensity-weighted". A
    long thin streak lying at 45 degrees can have `extent_row` and `extent_col` both much larger
    than `width_px`, and that gap is itself informative (an axis-aligned bounding box inflated by
    an oblique streak, not a genuinely wide feature) -- report both, do not derive one from the
    other.
    """
    W = float(wt.sum())
    extent_frame = int(idx[0].max() - idx[0].min() + 1)
    extent_row = int(idx[1].max() - idx[1].min() + 1)
    extent_col = int(idx[2].max() - idx[2].min() + 1)

    fcom = (idx * wt).sum(1) / W
    dy = idx[1] - fcom[1]
    dx = idx[2] - fcom[2]
    cyy = float((wt * dy * dy).sum() / W)
    cxx = float((wt * dx * dx).sum() / W)
    cyx = float((wt * dy * dx).sum() / W)
    ev, evec = np.linalg.eigh(np.array([[cyy, cyx], [cyx, cxx]]))
    length = float(np.sqrt(max(ev[1], 0.0)))
    width = float(np.sqrt(max(ev[0], 0.0)))
    vy, vx = evec[0, 1], evec[1, 1]
    pos_angle = float(np.degrees(np.arctan2(-vy, vx)) % 180.0)
    # A single-voxel-wide region has width 0. Report the aspect ratio as infinite rather than
    # dividing by an epsilon and emitting 3e5, which reads like a measurement and silently
    # survives a filter.
    aspect = float(length / width) if width > 0 else float("inf")

    # 3rd/4th moments on the same major/minor axes as length/width.
    proj_major = dy * evec[0, 1] + dx * evec[1, 1]
    proj_minor = dy * evec[0, 0] + dx * evec[1, 0]
    _, skew_length, kurt_length = _weighted_central_moments(proj_major, wt)
    _, skew_width, kurt_width = _weighted_central_moments(proj_minor, wt)

    # omega/frame axis: an independent 1-D moment, not fused into a 3-D covariance with
    # (row, col) -- see find_blobs_3d's own docstring.
    domega = idx[0] - fcom[0]
    omega_var, skew_omega, kurt_omega = _weighted_central_moments(domega, wt)
    omega_width = float(np.sqrt(max(omega_var, 0.0)))

    return dict(extent_frame=extent_frame, extent_row=extent_row, extent_col=extent_col,
               length_px=length, width_px=width, pos_angle_deg=pos_angle, aspect=aspect,
               skew_length=skew_length, skew_width=skew_width,
               kurt_length=kurt_length, kurt_width=kurt_width,
               omega_width_frames=omega_width, skew_omega=skew_omega, kurt_omega=kurt_omega)


def find_blobs_3d(stack: np.ndarray, mask: np.ndarray, *,
                  threshold: float = 200.0,
                  min_vol: int = 10,
                  split_ratio: float = 3.0,
                  gap_bridge: int = 21,
                  core_frac: float = 0.5,
                  return_counts: bool = False,
                  return_labels: bool = False,
                  max_workers: int = 1):
    """Find reflections as 3-D objects in (ω, row, col).

    Steps: threshold → bridge detector gaps → label with 26-connectivity →
    drop blobs below ``min_vol`` *real* (unmasked) voxels → watershed-split
    each survivor by scale-free prominence → report per sub-peak.

    Position comes from the high-intensity **core** only (voxels above
    ``core_frac`` × the sub-region maximum). An intensity-weighted centroid
    over the whole sub-region is dragged down a streak's faint tail; the core
    restriction is flat over ``core_frac`` = 0.3–0.7, so it is not tuned.
    Intensity and shape still use the full region.

    In-plane shape is reported as second **moments**, not a Gaussian fit: these
    features are elongated streaks, so a Gaussian is a misspecified model that
    reports a meaningless width and drags the centroid.

    Third and fourth in-plane moments (``skew_length``/``skew_width``,
    ``kurt_length``/``kurt_width``) are reported on the same major/minor axes
    as ``length_px``/``width_px``, using the same full-region weighting. A
    single symmetric peak has both near zero; an asymmetric blend of two
    unequal-weight overlapping features pulls skewness away from zero, while a
    roughly equal-weight blend instead flattens/bimodalizes the profile and
    pulls kurtosis negative with skewness staying near zero — the two are
    complementary diagnostics for spot contamination, not redundant.

    ``omega_width_frames``/``skew_omega``/``kurt_omega`` are the same
    second/third/fourth moments along the ω/frame axis, kept as an
    **independent 1-D axis** rather than folded into a 3-D covariance with
    (row, col): ``frame`` is a fractional array index here, not a physical
    angle, and this function has no ω-step to convert it with. Fusing an
    index axis and a pixel axis into one Euclidean metric would need an
    arbitrary, undocumented relative scale, so the ω axis is measured on its
    own, the same way ``n_frames`` already stands in as a coarser existing
    proxy for the same extent.

    **Every shape statistic above is reported TWICE per row** (2026-09-16): once for that row's
    own watershed sub-peak (unprefixed, as always), and once more, prefixed ``full_``, for the
    WHOLE unsplit connected-component blob that sub-peak came from -- plus ``extent_frame``/
    ``extent_row``/``extent_col`` (the plain axis-aligned bounding-box size in voxels, a
    different question from the covariance-ellipse ``length_px``/``width_px`` -- see
    :func:`_region_shape_stats`'s own docstring) and ``full_n_sub_peaks`` (how many sub-peaks
    ``blob_id`` split into in total). This exists so a caller who does not trust the watershed
    split (see ``multiplicity.py``'s whole reason for existing: that split is a deterministic,
    scale-free heuristic, not a calibrated model, and is known to over/under-fragment) always has
    the FULL peak's own numbers on hand too, without a second call or a second pass over the raw
    frames -- compare ``length_px`` against ``full_length_px`` directly to see whether splitting
    this blob actually changed its apparent shape, or barely moved it. For a blob that never
    split (``full_n_sub_peaks == 1``), every ``full_*`` column equals its unprefixed counterpart
    exactly, by construction (both come from :func:`_region_shape_stats` on the identical set of
    voxels) -- a useful sanity check in its own right.

    Returns
    -------
    pandas.DataFrame with :data:`SPOT_COLUMNS`. ``row``/``col`` index the array
    exactly as supplied — this function applies no flip and knows of none.
    With ``return_counts=True``, also returns ``counts``, recording how many
    blobs each step rejected. With ``return_labels=True``, also returns
    ``labels``, a ``stack``-shaped int array where each voxel holds the
    1-based row index (``i + 1``) of the sub-peak it belongs to in the
    returned DataFrame, and 0 where nothing survived thresholding/rejection.
    This is a QC hook for the watershed split in particular: overlay
    ``labels`` on the raw frames to check it split a genuine two-domain
    overlap and did not needlessly fragment one real peak, or the reverse.
    The two flags combine: with both, the order is ``(df, counts, labels)``.

    ``max_workers`` (default 1, i.e. today's serial behaviour) is forwarded to
    :func:`_bridge_gaps`, the single largest cost here at full-detector scale -- see the module
    docstring's "Why ``max_workers`` means threads, not processes" for why threads and not
    processes, and why this never changes the result.
    """
    stack = np.asarray(stack, dtype=np.float32)
    mask = np.asarray(mask, bool)
    if stack.ndim != 3:
        raise ValueError(f"stack must be 3-D (ω, row, col), got {stack.shape}")
    if mask.shape != stack.shape[1:]:
        raise ValueError(f"mask {mask.shape} does not match frames {stack.shape[1:]}")
    if not 0.0 < core_frac < 1.0:
        raise ValueError("core_frac must be in (0, 1)")

    stack = stack.copy()
    stack[:, mask] = 0.0

    binary = _bridge_gaps(stack > threshold, mask, int(gap_bridge), max_workers=max_workers)
    lab, n_lab = ndimage.label(binary, structure=_CONN3)
    real = ~np.broadcast_to(mask, stack.shape)
    vol = np.bincount(lab[real].ravel(), minlength=n_lab + 1)
    keep = np.zeros(n_lab + 1, bool)
    keep[1:] = vol[1:] >= min_vol

    counts = {"labelled": int(n_lab),
              "rejected_small": int(n_lab - keep.sum()),
              "kept": int(keep.sum()),
              "blobs_split": 0}

    labels = np.zeros(stack.shape, dtype=np.int32) if return_labels else None
    objects = ndimage.find_objects(lab)
    rows: List[dict] = []
    for L in np.flatnonzero(keep):
        sl = objects[L - 1]
        m = (lab[sl] == L)
        img = stack[sl] * m
        sub = _split_blob(img, m, split_ratio, threshold)
        ids = np.unique(sub)
        ids = ids[ids > 0]
        if ids.size > 1:
            counts["blobs_split"] += 1

        # The FULL, unsplit blob's own shape stats -- computed once per blob (not per
        # sub-peak) and stamped onto every sub-peak row below with a `full_` prefix, so a
        # caller can compare "this watershed sub-peak" against "the whole connected component
        # it came from" without a second pass over the data. For an unsplit blob (ids.size==1)
        # `m` and the sole sub-peak's own mask are the SAME set of voxels, so the `full_*`
        # columns equal the unprefixed ones exactly -- by construction, not coincidence.
        full_idx = np.array(np.nonzero(m))
        full_wt = img[m]
        full_stats = _region_shape_stats(full_idx, full_wt)
        full_stats["volume_vox"] = int(m.sum())
        full_stats["n_frames"] = int(np.unique(full_idx[0]).size)
        full_stats["peak_counts"] = float(img.max())
        full_stats["n_sub_peaks"] = int(ids.size)

        for j in ids:
            mm = (sub == j)
            w = img * mm
            total = float(w.sum())
            if total <= 0:
                continue
            idx = np.array(np.nonzero(mm))
            wt = w[mm]

            if labels is not None:
                labels[sl][mm] = len(rows) + 1   # 1-based row index of THIS sub-peak

            # Position comes from the high-intensity CORE only (see docstring) -- this stays
            # separate from _region_shape_stats, which always uses the full sub-peak region.
            core = mm & (w > core_frac * w.max())
            if not core.any():
                core = mm
            cidx = np.array(np.nonzero(core))
            cwt = w[core]
            com = (cidx * cwt).sum(1) / cwt.sum()
            k0, r0, c0 = sl[0].start, sl[1].start, sl[2].start

            stats = _region_shape_stats(idx, wt)

            row = dict(blob_id=int(L), sub_id=int(j),
                      frame=float(com[0] + k0), row=float(com[1] + r0), col=float(com[2] + c0),
                      integrated=total, volume_vox=int(mm.sum()),
                      n_frames=int(np.unique(idx[0]).size), peak_counts=float(w.max()))
            row.update(stats)
            row.update({f"full_{k}": v for k, v in full_stats.items()})
            missing = set(SPOT_COLUMNS) - set(row)
            assert not missing, f"find_blobs_3d row missing column(s): {sorted(missing)}"
            rows.append(row)

    df = pd.DataFrame(rows, columns=list(SPOT_COLUMNS))
    counts["sub_peaks"] = len(df)
    if return_labels:
        return (df, counts, labels) if return_counts else (df, labels)
    return (df, counts) if return_counts else df


# ---------------------------------------------------------------------------
# 4. powder separation — no ring table
# ---------------------------------------------------------------------------

@dataclass
class RingSet:
    """Powder rings detected from the data itself."""
    centre_deg: np.ndarray
    width_deg: np.ndarray
    profile_tth_deg: np.ndarray = field(repr=False, default=None)
    profile: np.ndarray = field(repr=False, default=None)
    occupancy: np.ndarray = field(repr=False, default=None)
    """Fraction of azimuthal sectors each ring actually occupies.

    NaN when :func:`detect_powder_rings` was called without an azimuth map, in
    which case the ring-continuity test did not run.
    """

    def __len__(self) -> int:
        return len(self.centre_deg)


def detect_powder_rings(image: np.ndarray,
                        tth_deg: np.ndarray,
                        mask: np.ndarray, *,
                        azimuth_deg: Optional[np.ndarray] = None,
                        tth_bin: float = 0.01,
                        tth_range: Tuple[float, float] = (2.0, 25.0),
                        prominence_sigma: float = 3.0,
                        width_floor_deg: float = 0.03,
                        min_occupancy: float = 0.5,
                        n_sectors: int = 36,
                        min_pixels_per_sector: int = 12) -> RingSet:
    r"""Find powder rings in the azimuthal-median radial profile.

    The median over azimuth is the first half of the trick: a powder ring
    occupies every azimuth so it survives, a Bragg spot occupies a few so it
    does not. Rings come from the data, so this transfers to a gasket,
    substrate or capillary that has never been seen before — no ring table, no
    phase list.

    The median alone is not enough. A strongly diffracting single crystal puts
    several reflections of one multiplicity family at exactly one \|G\|; on a
    max-projection over a rotation those, plus their streaks, lift the profile
    enough to be found as a peak. Measured on La3Ni2O7 in a DAC, that admitted
    114 "rings" over 23° of 2θ whose median azimuthal occupancy was 0.19 —
    blanketing 44% of the range and destroying the ring half of
    :func:`flag_powder`'s two-sided test, which then discarded the crystal's
    own brightest reflections.

    So a candidate must also be *continuous*: pass ``azimuth_deg`` and each
    peak is kept only if it is present in at least ``min_occupancy`` of the
    azimuthal sectors that have enough unmasked pixels to judge. Sectors lost
    to module gaps are excluded from the denominator rather than counted
    absent.

    Omitting ``azimuth_deg`` skips the continuity test and restores the older,
    permissive behaviour; ``occupancy`` is then NaN. Prefer passing it.
    """
    from scipy import signal

    image = np.asarray(image, dtype=np.float64)
    good = ~np.asarray(mask, bool)
    lo, hi = tth_range
    sel = good & (tth_deg >= lo) & (tth_deg < hi)
    n_bin = int((hi - lo) / tth_bin) + 1
    idx = ((tth_deg[sel] - lo) / tth_bin).astype(np.int32)
    val = image[sel]
    # Same grouped-median this module already uses for polar_median_background's per-cell
    # medians (see _grouped_median's own docstring) in place of a `for i in range(n_bin):
    # np.median(chunk)` loop over every 2θ bin (~2300 of them at the default tth_bin=0.01 over
    # a 23 degree range) -- same bit-exact result, measured ~3x faster.
    med, have = _grouped_median(idx, val, n_bin, min_pixels_per_cell=8)
    prof = np.where(have, med, np.nan)
    finite = np.isfinite(prof)
    if finite.sum() < 10:
        return RingSet(np.array([]), np.array([]))
    prof = np.interp(np.arange(n_bin), np.flatnonzero(finite), prof[finite])

    baseline = ndimage.median_filter(prof, size=max(3, int(0.5 / tth_bin)))
    excess = prof - baseline
    noise = 1.4826 * np.median(np.abs(excess - np.median(excess)))
    peaks, props = signal.find_peaks(
        excess, prominence=max(prominence_sigma * noise, 1e-9))
    axis = lo + tth_bin * np.arange(n_bin)
    if not peaks.size:
        return RingSet(np.array([]), np.array([]), axis, prof, np.array([]))
    widths = signal.peak_widths(excess, peaks, rel_height=0.5)[0] * tth_bin
    widths = np.maximum(widths, width_floor_deg)
    centres = lo + tth_bin * peaks

    if azimuth_deg is None:
        occ = np.full(centres.shape, np.nan)
        return RingSet(centres, widths, axis, prof, occ)

    # Ring continuity. A powder ring is present at nearly every azimuth; a
    # single-crystal multiplicity family is present at a handful.
    azimuth_deg = np.asarray(azimuth_deg, dtype=np.float64)
    if azimuth_deg.shape != tth_deg.shape:
        raise ValueError("azimuth_deg must have the same shape as tth_deg")
    sector_all = ((azimuth_deg + 180.0) / 360.0 * n_sectors).astype(np.int64)
    np.mod(sector_all, n_sectors, out=sector_all)
    occ = np.empty(centres.shape, dtype=np.float64)
    for i, (c, w) in enumerate(zip(centres, widths)):
        band = good & (np.abs(tth_deg - c) <= w)
        if not band.any():
            occ[i] = 0.0
            continue
        vals = image[band]
        secs = sector_all[band]
        base = float(np.interp(c, axis, baseline))
        thresh = base + 2.0 * noise
        counts = np.bincount(secs, minlength=n_sectors)
        judged = counts >= min_pixels_per_sector
        if not judged.any():
            occ[i] = 0.0
            continue
        order = np.argsort(secs, kind="stable")
        secs_s, vals_s = secs[order], vals[order]
        bnd = np.searchsorted(secs_s, np.arange(n_sectors + 1))
        present = np.zeros(n_sectors, dtype=bool)
        for j in np.flatnonzero(judged):
            present[j] = np.median(vals_s[bnd[j]:bnd[j + 1]]) > thresh
        occ[i] = float(present[judged].sum()) / float(judged.sum())

    keep = occ >= min_occupancy
    return RingSet(centres[keep], widths[keep], axis, prof, occ[keep])


def flag_powder(spot_tth_deg: np.ndarray,
                spot_azimuth_deg: np.ndarray,
                spot_radius_px: np.ndarray,
                rings: RingSet, *,
                min_companions: int = 8,
                azimuth_separation_deg: float = 8.0,
                radius_tolerance_px: float = 4.0) -> np.ndarray:
    """Flag spots that are powder, using a **two-sided** discriminant.

    Neither half works alone, which is why both are required:

    - *"many azimuthal companions"* alone flags a large fraction of a perfectly
      good single-crystal index — a crystal with complete (hkL) rows genuinely
      puts several reflections at one |G|.
    - *"sits at a detected ring 2θ"* alone flags every real reflection that
      happens to coincide with a gasket or anvil line, and there are many.

    A spot is powder only if it lies inside a detected ring **and** has at
    least ``min_companions`` neighbours at its own radius and a different
    azimuth.

    Returns a boolean array, True = powder.
    """
    tth = np.asarray(spot_tth_deg, float)
    eta = np.asarray(spot_azimuth_deg, float)
    rad = np.asarray(spot_radius_px, float)
    if not (tth.shape == eta.shape == rad.shape):
        raise ValueError("spot arrays must have the same shape")

    on_ring = np.zeros(tth.shape, bool)
    for c, w in zip(rings.centre_deg, rings.width_deg):
        on_ring |= np.abs(tth - c) <= w
    if not on_ring.any():
        return on_ring

    n_comp = np.zeros(tth.shape, int)
    for i in np.flatnonzero(on_ring):
        d_eta = np.abs(((eta - eta[i] + 180.0) % 360.0) - 180.0)
        near = (np.abs(rad - rad[i]) <= radius_tolerance_px) & \
               (d_eta >= azimuth_separation_deg)
        n_comp[i] = int(near.sum())
    return on_ring & (n_comp >= min_companions)


def live_frames(frames: "np.ndarray", *, frac_of_median: float = 0.002):
    """Which frames of a rotation stack contain signal. Returns (mask, maxima).

    Threshold the frame MAXIMUM, not the sum. A dead frame still sums to ~3e5
    because hundreds of thousands of pixels sit at low values, so a sum
    threshold never fires -- and did not: a full 621-position raster ran with
    two dead frames included before this was caught. The maxima separate by
    three orders of magnitude. Measured on La3Ni2O7 2604: live frames peak at
    5031-687086 counts while frames 0 and 39 peak at 44 and 58.

    The cut is a FRACTION OF THE MEDIAN maximum, not an absolute count, so it
    transfers between samples and exposure times.

    **The default is 0.002, not 0.05.** A first attempt at 0.05 discarded REAL
    frames: at 2604 p=329 it dropped four (0, 1, 2, 39) where only 0 and 39 are
    dead, because frames 1 and 2 peak at 5031 and 30660 counts -- 0.8 % and
    4.8 % of the 639779 median, i.e. below a 5 % cut but carrying obvious
    signal. Raster-wide that threshold threw away 1724 frames, 247 of them
    peaking above 1000 counts. The genuinely dead frames sit at 0.007-0.009 %
    of the median, two orders of magnitude below the faintest real one, so the
    cut belongs between those scales and nowhere near 5 %.
    """
    mx = frames.reshape(len(frames), -1).max(axis=1)
    return mx > frac_of_median * np.median(mx), mx
