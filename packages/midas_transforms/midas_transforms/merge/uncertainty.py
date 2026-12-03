"""Input-uncertainty propagation through the cross-frame merge.

``merge_overlapping_peaks`` combines the per-frame peaks of one reflection
into a merged spot by integrated-intensity weighting::

    S = sum_k I_k,   Y = sum_k I_k Y_k / S,   Z = ...,   omega = sum_k I_k w_k / S

(``core._accumulate_match`` / ``core._finalise_row``). When peakfit wrote a
per-peak input-sigma sidecar (``AllPeaks_PS_cov.bin``; see
``midas_peakfit.uncertainty.N_COV_COLS``), this module propagates it to
every merged spot by the delta method, using ``MergeMap.csv`` to find each
spot's constituents:

    dY/dY_k = I_k / S,     dY/dI_k = (Y_k - Y) / S    (same for Z, omega)

so, with the per-frame omega_k exact (frame centres) and constituents
independent,

    Cov(Y, Z, omega) = sum_k (I_k/S)^2 blockdiag(C_k, 0) + sum_k var(I_k) a_k a_k^T,
    a_k = (Y_k - Y, Z_k - Z, omega_k - omega) / S,

where C_k is the constituent's (YCen, ZCen) covariance from its fitted
(R, Eta) covariance. The per-peak cross-covariance between I_k and the
centre is not stored by peakfit and is taken as 0. Omega's quantisation by
the frame step is NOT included in the propagated sigma (it is a model
error, not input noise); it is reported separately as ``step/sqrt(12)``.

Output ``MergedSpotsSigma.csv`` (one row per merged spot, keyed by the
merged SpotID = ``Radius_*.csv`` SpotID = ``OrigSpotID`` downstream):

    SpotID sigmaY_px sigmaZ_px rhoYZ sigmaOme_deg rhoYOme rhoZOme
    sigmaIntInt nFrames minMargin covMode omeQuant_deg

``covMode`` is the worst constituent mode (0 full < 1 shape-fixed < 3 mc
< 2 singular); a spot with any singular constituent gets NaN sigmas.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple, Union

import numpy as np

N_COV_COLS = 9                     # midas_peakfit.uncertainty.N_COV_COLS
COV_MODE_SINGULAR = 2
_MODE_RANK = {0: 0, 1: 1, 3: 2, 2: 3}   # worst-of ordering
_DEG2RAD = np.pi / 180.0

SIGMA_COLUMNS = ("SpotID", "sigmaY_px", "sigmaZ_px", "rhoYZ", "sigmaOme_deg",
                 "rhoYOme", "rhoZOme", "sigmaIntInt", "nFrames", "minMargin",
                 "covMode", "omeQuant_deg")
SIGMA_FILE = "MergedSpotsSigma.csv"

# AllPeaks_PS.bin columns used here
_PS_SPOTID, _PS_II, _PS_OME, _PS_Y, _PS_Z, _PS_R, _PS_ETA = 0, 1, 2, 3, 4, 6, 7


def read_peak_sidecar(path: Union[str, Path], ncols: int) -> List[np.ndarray]:
    """Read an ``AllPeaks_PS``-layout file (header + per-frame float64 rows)."""
    b = Path(path).read_bytes()
    n = int(np.frombuffer(b, np.int32, 1, 0)[0])
    npk = np.frombuffer(b, np.int32, n, 4)
    offs = np.frombuffer(b, np.int64, n, 4 + 4 * n)
    return [np.frombuffer(b, np.float64, int(npk[f]) * ncols, int(offs[f]))
            .reshape(-1, ncols).copy() if npk[f] else np.zeros((0, ncols))
            for f in range(n)]


def read_merge_map(path: Union[str, Path]) -> np.ndarray:
    """``MergeMap.csv`` -> int64 array (n, 3): merged id, frame nr, peak id."""
    return np.loadtxt(path, skiprows=1, dtype=np.int64, ndmin=2)


def peak_yz_cov(R: np.ndarray, Eta: np.ndarray, sR: np.ndarray, sE: np.ndarray,
                rho: np.ndarray) -> np.ndarray:
    """(R [px], Eta [deg]) covariance -> (YCen, ZCen) [px] covariance, (n, 2, 2).

    YCen = R sin(Eta) + Ycen, ZCen = R cos(Eta) + Zcen (midas_peakfit.postfit).
    """
    e = Eta * _DEG2RAD
    J = np.empty((R.size, 2, 2))
    J[:, 0, 0] = np.sin(e)
    J[:, 0, 1] = R * np.cos(e) * _DEG2RAD
    J[:, 1, 0] = np.cos(e)
    J[:, 1, 1] = -R * np.sin(e) * _DEG2RAD
    C = np.empty((R.size, 2, 2))
    C[:, 0, 0] = sR * sR
    C[:, 1, 1] = sE * sE
    C[:, 0, 1] = C[:, 1, 0] = rho * sR * sE
    return J @ C @ J.transpose(0, 2, 1)


def merged_spot_sigmas(
    ps_frames: Sequence[np.ndarray],
    cov_frames: Sequence[np.ndarray],
    merge_map: np.ndarray,
    *,
    omega_step: float,
    frame_offset: int = 1,
    return_check: bool = False,
):
    """Propagate per-peak input sigma to merged spots.

    ``merge_map`` rows are ``(merged_id, frame_nr, peak_id)`` with
    ``frame_nr = frame_index + frame_offset`` and ``peak_id`` the peak's
    ``SpotID`` in that frame of ``AllPeaks_PS.bin``. Returns an array with
    ``SIGMA_COLUMNS``; with ``return_check`` also the re-derived merged
    (Omega, YCen, ZCen, IntegratedIntensity) for verification against
    ``Result_*.csv``.
    """
    # per-frame SpotID -> row lookup
    lookup: Dict[Tuple[int, int], int] = {}
    for f, fr in enumerate(ps_frames):
        for r, sid in enumerate(fr[:, _PS_SPOTID].astype(np.int64)):
            lookup[(f, int(sid))] = r

    order = np.argsort(merge_map[:, 0], kind="stable")
    mm = merge_map[order]
    ids, starts = np.unique(mm[:, 0], return_index=True)
    ends = np.r_[starts[1:], len(mm)]
    out = np.full((ids.size, len(SIGMA_COLUMNS)), np.nan)
    check = np.full((ids.size, 4), np.nan)
    quant = abs(omega_step) / np.sqrt(12.0)
    for s, (mid, a, b) in enumerate(zip(ids, starts, ends)):
        out[s, 0] = mid
        out[s, 11] = quant
        rows = []
        for _, fnr, pid in mm[a:b]:
            f = int(fnr) - frame_offset
            r = lookup.get((f, int(pid)))
            if r is None:
                rows = None
                break
            rows.append((f, r))
        if not rows:
            continue
        P = np.array([ps_frames[f][r] for f, r in rows])
        C = np.array([cov_frames[f][r] for f, r in rows])
        I = P[:, _PS_II]
        S = I.sum()
        out[s, 8] = len(rows)
        out[s, 9] = np.nanmin(C[:, 7])
        out[s, 10] = max((int(m) for m in C[:, 8]), key=lambda m: _MODE_RANK.get(m, 3))
        if not S > 0:
            continue
        x = np.c_[P[:, _PS_Y], P[:, _PS_Z], P[:, _PS_OME]]
        xm = (I[:, None] * x).sum(0) / S
        check[s] = [xm[2], xm[0], xm[1], S]
        if out[s, 10] == COV_MODE_SINGULAR or not np.all(np.isfinite(C[:, [0, 1, 2, 4]])):
            continue
        Cyz = peak_yz_cov(P[:, _PS_R], P[:, _PS_ETA], C[:, 0], C[:, 1], C[:, 2])
        w = I / S
        cov = np.zeros((3, 3))
        cov[:2, :2] = (w[:, None, None] ** 2 * Cyz).sum(0)
        A = (x - xm) / S
        cov += (C[:, 4][:, None, None] ** 2 * A[:, :, None] * A[:, None, :]).sum(0)
        d = np.sqrt(np.clip(np.diag(cov), 0, None))
        out[s, 1], out[s, 2], out[s, 4] = d
        out[s, 3] = cov[0, 1] / (d[0] * d[1]) if d[0] * d[1] > 0 else 0.0
        out[s, 5] = cov[0, 2] / (d[0] * d[2]) if d[0] * d[2] > 0 else 0.0
        out[s, 6] = cov[1, 2] / (d[1] * d[2]) if d[1] * d[2] > 0 else 0.0
        out[s, 7] = np.sqrt((C[:, 4] ** 2).sum())
    return (out, check) if return_check else out


def write_merged_sigma_csv(path: Union[str, Path], arr: np.ndarray) -> None:
    fmt = ["%d"] + ["%.10g"] * 7 + ["%d", "%.6g", "%d", "%.6g"]
    a = arr.copy()
    a[:, 8] = np.nan_to_num(a[:, 8], nan=0)
    a[:, 10] = np.nan_to_num(a[:, 10], nan=COV_MODE_SINGULAR)
    np.savetxt(path, a, fmt=fmt, header=" ".join(SIGMA_COLUMNS), comments="")


def read_merged_sigma_csv(path: Union[str, Path]) -> np.ndarray:
    return np.loadtxt(path, skiprows=1, ndmin=2)


def omega_step_from_frames(ps_frames: Sequence[np.ndarray]) -> float:
    """Frame omega step from the per-frame peak omegas (0 if undeterminable)."""
    idx = [f for f, fr in enumerate(ps_frames) if len(fr)]
    if len(idx) < 2:
        return 0.0
    om = np.array([ps_frames[f][0, _PS_OME] for f in idx])
    steps = np.diff(om) / np.diff(idx)
    steps = steps[np.abs(steps) < 180.0]          # drop the +-180 wrap
    return float(np.median(steps)) if steps.size else 0.0


def write_merged_sigmas_if_available(
    temp_dir: Union[str, Path], out_dir: Union[str, Path],
    omega_step: float | None = None,
) -> Path | None:
    """Write ``MergedSpotsSigma.csv`` when peakfit left a cov sidecar.

    Expects ``temp_dir/AllPeaks_PS.bin``, ``temp_dir/AllPeaks_PS_cov.bin``
    and ``out_dir/MergeMap.csv``. Returns the written path, or ``None``.
    Without the cov sidecar, a ``MergedSpotsSigma.csv`` (and the
    ``SpotsSigma.csv`` derived from it) left by an earlier run into the same
    folder is removed, so it can never be paired with these spots.
    """
    temp_dir, out_dir = Path(temp_dir), Path(out_dir)
    cov_p = temp_dir / "AllPeaks_PS_cov.bin"
    mm_p = out_dir / "MergeMap.csv"
    if not cov_p.exists() or not mm_p.exists():
        from ..fit_setup.uncertainty import SPOT_SIGMA_FILE
        for stale in (out_dir / SIGMA_FILE, out_dir / SPOT_SIGMA_FILE):
            if stale.exists():
                stale.unlink()
                print(f"[merge] removed {stale} left by an earlier run "
                      f"(no AllPeaks_PS_cov.bin: no input sigma this run)")
        return None
    ps = read_peak_sidecar(temp_dir / "AllPeaks_PS.bin", 29)
    cov = read_peak_sidecar(cov_p, N_COV_COLS)
    if [len(a) for a in ps] != [len(c) for c in cov]:
        raise ValueError("AllPeaks_PS_cov.bin does not match AllPeaks_PS.bin "
                         "peak counts; rerun peakfit")
    if omega_step is None:
        omega_step = omega_step_from_frames(ps)
    arr = merged_spot_sigmas(ps, cov, read_merge_map(mm_p), omega_step=omega_step)
    out = out_dir / SIGMA_FILE
    write_merged_sigma_csv(out, arr)
    return out


__all__ = [
    "SIGMA_COLUMNS", "SIGMA_FILE", "merged_spot_sigmas", "omega_step_from_frames",
    "peak_yz_cov",
    "read_merge_map", "read_merged_sigma_csv", "read_peak_sidecar",
    "write_merged_sigma_csv", "write_merged_sigmas_if_available",
]
