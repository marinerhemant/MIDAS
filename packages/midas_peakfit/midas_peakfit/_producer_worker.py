"""Per-worker process state + per-frame work function for the multi-process
producer pool.

The producer side of the pipeline (decompress + dark/flood/threshold +
connected-components + seed) is CPU-bound and benefits from real
parallelism via processes when the GIL or numpy-internal locks limit
threads. Each worker process holds:

  - the Zarr archive path (handles are opened lazily, per-worker)
  - the parsed ``ZarrParams`` (with dark / flood / mask / residual map)
  - the precomputed ``goodCoords`` and ``panels``

These are loaded once via ``init_worker`` (the ProcessPool initializer)
and then used by ``process_frame_in_worker`` for every frame the
worker is given.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import zarr

from midas_peakfit.connected import find_regions, filter_regions_by_size
from midas_peakfit.preprocess import (
    apply_threshold, correct_frame, correct_sigma_frame, mask_touch_map,
)
from midas_peakfit.seeds import (
    SeededRegion, attach_pixel_variance, saturated_region, seed_region,
)
from midas_peakfit.zarr_io import frame_omega, read_with_retry

# Workers each cache the Zarr handle once. Per-worker decompression
# overlaps with CC + seed and beats a bulk-read in main on this hardware
# (sequential bulk decompresses ~3.6 GB/s; 64 workers in parallel beat that).
_state: dict = {}


def init_worker(
    zarr_path: str,
    params_pickle: bytes,
    dark: np.ndarray,
    flood: np.ndarray,
    mask: np.ndarray,
    good_coords: np.ndarray,
    panels_pickle: bytes,
    compute_moments: bool = False,
    bg_bins: object = None,
    snr_bins: object = None,
) -> None:
    """ProcessPoolExecutor initializer. Runs once per worker process.

    Opens the Zarr archive ONCE per worker (vs. once per frame originally)
    and caches the data array handle. Per-frame reads decompress just one
    chunk — no zip-footer reparse cost.
    """
    import pickle

    p = pickle.loads(params_pickle)
    panels = pickle.loads(panels_pickle)

    p.dark = dark
    p.flood = flood
    p.mask = mask

    store = zarr.ZipStore(zarr_path, mode="r")
    root = zarr.open_group(store=store, mode="r")
    data = root["exchange/data"]

    _state.clear()
    _state.update(
        zarr_path=zarr_path,
        params=p,
        dark=dark,
        flood=flood,
        mask=mask,
        mask_touch=mask_touch_map(mask),
        good_coords=good_coords,
        panels=panels,
        store=store,
        data=data,
        compute_moments=compute_moments,
        # Built once in the parent (full-detector distortion evaluation) and
        # shipped to each worker rather than recomputed per process.
        bg_bins=bg_bins,
        # Separate from bg_bins: the MinPeakSNR filter needs cells even when
        # BgSubtract is off, in which case bg_bins is None.
        snr_bins=snr_bins,
    )


def _reopen_store() -> None:
    """Replace this worker's cached ZipStore/data handle with a fresh one."""
    old = _state.get("store")
    try:
        if old is not None:
            old.close()
    except Exception:
        pass
    store = zarr.ZipStore(_state["zarr_path"], mode="r")
    _state["store"] = store
    _state["data"] = zarr.open_group(store=store, mode="r")["exchange/data"]


def _sigma_frame(src, idx: int, shape) -> np.ndarray:
    """One raw-layout sigma frame; a failed read drops the handle for the retry."""
    try:
        return src.frame(idx, shape)
    except Exception:
        src.reopen()
        raise


def process_frame_in_worker(
    local_idx: int,
) -> Tuple[int, float, int, List[SeededRegion], int]:
    """Process one frame inside a worker process.

    ``local_idx`` is the position within the block's frame range (already
    adjusted for skipFrame in the main process). Returns
    (local_idx, _omega_placeholder, n_regions_total, seeded_list); the
    caller computes the real omega from the absolute frame index.
    """
    p = _state["params"]
    dark = _state["dark"]
    flood = _state["flood"]
    mask = _state["mask"]
    good_coords = _state["good_coords"]
    panels = _state["panels"]
    compute_moments = _state.get("compute_moments", False)
    bg_bins = _state.get("bg_bins")

    # No fallback to an empty frame: an unreadable frame raises
    # FrameReadError, which the pool re-raises in the parent and fails the
    # run. On retry the cached store is reopened in case the handle is stale.
    raw = read_with_retry(
        lambda: np.asarray(_state["data"][local_idx], dtype=np.float64),
        f"Frame (zarr index) {local_idx} of {_state['zarr_path']}",
        on_retry=_reopen_store,
    )

    corrected = correct_frame(
        raw,
        NrPixels=p.NrPixels,
        NrPixelsY=p.NrPixelsY,
        NrPixelsZ=p.NrPixelsZ,
        transform_options=p.TransOpt,
        dark=dark,
        flood=flood,
        good_coords=good_coords,
        bc=p.bc,
        bad_px_intensity=p.BadPxIntensity,
        make_map=p.makeMap,
        bg_bins=bg_bins,
        mask=mask,
    )
    var_img = None
    src = getattr(p, "sigmaSource", None)
    if getattr(p, "hasSigma", False) and src is not None:
        sig = read_with_retry(
            lambda: _sigma_frame(src, local_idx, raw.shape),
            f"Sigma frame (index {local_idx}) from {src.describe()}")
        var_img = correct_sigma_frame(
            sig, NrPixels=p.NrPixels, NrPixelsY=p.NrPixelsY, NrPixelsZ=p.NrPixelsZ,
            transform_options=p.TransOpt, flood=flood, good_coords=good_coords,
            bc=p.bc, mask=mask,
        )
    img_corr = apply_threshold(corrected, good_coords)
    regions_all = find_regions(img_corr, good_coords)
    regions = filter_regions_by_size(regions_all, p.minNrPx, p.maxNrPx)
    min_peak_snr = float(getattr(p, "MinPeakSNR", 0.0))
    snr_bins = _state.get("bg_bins") or _state.get("snr_bins")
    if min_peak_snr > 0.0 and snr_bins is not None:
        from midas_peakfit.background import filter_regions_by_snr

        regions, _ = filter_regions_by_snr(
            regions, corrected, snr_bins, min_peak_snr)
    seeded_list: List[SeededRegion] = []
    sat_list = []
    for reg in regions:
        sr = seed_region(
            reg, img_corr, _state["mask_touch"],
            Ycen=p.Ycen, Zcen=p.Zcen,
            int_sat=p.IntSat, max_n_peaks=p.maxNPeaks,
            panels=panels,
            compute_moments=compute_moments,
        )
        if sr is not None:
            attach_pixel_variance(sr, var_img)
            seeded_list.append(sr)
        else:
            # Saturation is the only None case: record it, don't drop it.
            # mask_touch, not mask: correct_frame zeroed the masked pixels, so a
            # region can only touch the mask's one-pixel rim (maskTouched).
            sat_list.append(saturated_region(
                reg, img_corr, _state["mask_touch"], Ycen=p.Ycen, Zcen=p.Zcen,
                panels=panels))
    return local_idx, 0.0, len(regions_all), seeded_list, len(sat_list), sat_list


__all__ = ["init_worker", "process_frame_in_worker"]
