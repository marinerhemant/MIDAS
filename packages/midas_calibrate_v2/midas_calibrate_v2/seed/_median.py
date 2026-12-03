"""Exact square median filter, same output as ``scipy.ndimage.median_filter``.

``make_seed`` estimates the background with a 101 x 101 median, three passes.
On a frame whose short side is under 1024 px (an EIGER2 500k is 512 x 1028)
there is no downsampling, and scipy's selection per pixel took ~20 s per pass:
~60 s of a ~70 s calibration.

A median is an order statistic -- the ``size**2 // 2``-th smallest value of the
window, no arithmetic -- so any correct algorithm returns the same values. This
one rank-transforms the reflect-padded image (``np.unique``), then sweeps each
output row with a Fenwick tree over ranks: moving one column right removes one
window column and adds one, and the median is a k-th order query. Rows are
independent and run in parallel. Cost per pixel is O(size * log n_unique)
instead of O(size**2).

Only the cases where identity with scipy is certain are taken; anything else
(non-finite values, signed zeros, a window wider than the image, no numba,
or numba failing at compile or run time) returns None and the caller uses
scipy.
"""
from __future__ import annotations

import numpy as np

try:
    # Configures numba's threading layer for macOS before numba initialises it
    # (two OpenMP runtimes with torch segfault; see that module's header).
    import midas_integrate._mapper_numba  # noqa: F401
except Exception:                         # pragma: no cover
    pass

try:
    from numba import njit, prange
    _HAVE_NUMBA = True
except ImportError:                       # pragma: no cover
    _HAVE_NUMBA = False


#: Upper bound on the Fenwick trees alive at once (one per running thread).
_TREE_BUDGET_BYTES = 256 << 20


if _HAVE_NUMBA:
    @njit(cache=True, parallel=True)
    def _median_rows(ranks, n_unique, size, n_rows, n_cols, n_chunks):
        """Median rank of every size x size window of ``ranks`` (padded by size//2)."""
        out = np.empty((n_rows, n_cols), dtype=np.int64)
        k = (size * size) // 2              # scipy: rank = filter_size // 2
        top = 1
        while top * 2 <= n_unique:
            top *= 2
        rows_per = (n_rows + n_chunks - 1) // n_chunks
        for c in prange(n_chunks):
            tree = np.zeros(n_unique + 1, dtype=np.int32)     # Fenwick, 1-based; counts <= size**2
            i0 = c * rows_per
            i1 = min(n_rows, i0 + rows_per)
            for i in range(i0, i1):
                # window rows i .. i+size-1 of the padded image
                for jj in range(size):
                    for ii in range(i, i + size):
                        p = ranks[ii, jj] + 1
                        while p <= n_unique:
                            tree[p] += 1
                            p += p & (-p)
                for j in range(n_cols):
                    if j > 0:
                        jo = j - 1                # column leaving
                        jn = j + size - 1         # column entering
                        for ii in range(i, i + size):
                            p = ranks[ii, jo] + 1
                            while p <= n_unique:
                                tree[p] -= 1
                                p += p & (-p)
                            p = ranks[ii, jn] + 1
                            while p <= n_unique:
                                tree[p] += 1
                                p += p & (-p)
                    # smallest rank r with count(<= r) > k
                    pos = 0
                    rem = k
                    step = top
                    while step > 0:
                        nxt = pos + step
                        if nxt <= n_unique and tree[nxt] <= rem:
                            pos = nxt
                            rem -= tree[nxt]
                        step >>= 1
                    out[i, j] = pos               # 0-based rank
                # empty the tree for the next row: remove the last window
                for jj in range(n_cols - 1, n_cols - 1 + size):
                    for ii in range(i, i + size):
                        p = ranks[ii, jj] + 1
                        while p <= n_unique:
                            tree[p] -= 1
                            p += p & (-p)
        return out


def median_filter_exact(img: np.ndarray, size: int):
    """``scipy.ndimage.median_filter(img, size=size)`` (mode 'reflect'), or None.

    Returns a float64 array identical to scipy's, or None when this path does
    not apply and the caller should use scipy.
    """
    if not _HAVE_NUMBA:
        return None
    a = np.asarray(img, dtype=np.float64)
    if a.ndim != 2 or size < 1 or size % 2 == 0:
        return None
    h = size // 2
    if min(a.shape) <= h:
        return None                       # multi-reflection padding: leave to scipy
    if not np.isfinite(a).all():
        return None
    if np.any((a == 0.0) & np.signbit(a)):
        return None                       # -0.0 and 0.0 would share one rank
    # scipy 'reflect' (d c b a | a b c d) is numpy 'symmetric'
    padded = np.pad(a, h, mode="symmetric")
    vals, inv = np.unique(padded, return_inverse=True)
    ranks = inv.reshape(padded.shape).astype(np.int64)
    if size * size >= 2 ** 31:
        return None                       # counts must fit the int32 tree
    import numba
    n_rows, n_cols = a.shape
    # One tree of n_unique int32 per chunk, and at most one live chunk per
    # thread; keep the live trees under ~256 MB on many-core machines.
    n_threads = max(1, int(numba.get_num_threads()))
    tree_bytes = 4 * (int(vals.size) + 1)
    n_live = max(1, min(n_threads, _TREE_BUDGET_BYTES // tree_bytes))
    n_chunks = max(1, min(n_live * 4, n_rows))
    try:
        if n_live < n_threads:
            prev = numba.get_num_threads()
            numba.set_num_threads(n_live)
            try:
                med = _median_rows(ranks, int(vals.size), int(size),
                                   n_rows, n_cols, n_chunks)
            finally:
                numba.set_num_threads(prev)
        else:
            med = _median_rows(ranks, int(vals.size), int(size),
                               n_rows, n_cols, n_chunks)
    except Exception:
        # A broken numba install, a compile failure or an unwritable cache must
        # not stop the seeder: scipy computes the same values, just slowly.
        return None
    return vals[med]
