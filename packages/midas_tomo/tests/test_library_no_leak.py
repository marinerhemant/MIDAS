"""The in-process library backend must not leak memory per call.

``createPlanFile()`` and the OpenMP workers in ``tomo_init.c`` allocate a
full per-thread buffer set (the gridrec tables, the padded sinogram and
reconstruction buffers, ``readStruct.norm_sino``) on every call. Before the
fix, only part of that set was released, so every ``run_tomo`` /
``run_tomo_from_sinos`` call through the library backend grew the process by
a few hundred MB at a 1024-wide padded detector and by several GB at 4096.
The subprocess backend never showed it because the OS reclaims everything at
process exit; an in-process caller that reconstructs many channels (midas-dt)
did.

The check is on the bytes the C allocator holds as allocated and not freed
(``malloc_zone_statistics`` on macOS, ``mallinfo2`` on Linux), which is what a
leak of this kind is. Process memory is not: macOS compresses, swaps and
re-uses freed blocks, so ``ps`` RSS jumped by tens of MB with nothing leaked
(this test then failed now and then on a busy machine), and both RSS and the
process footprint could read zero with 30 MB per call being leaked. On macOS
the fixed library reads under 1 MB per call, the unfixed one 143 to 236, and
injected leaks of about 14 MB per call and up were seen (macOS and Linux).
It covers ``malloc`` only: memory obtained with ``mmap`` is not counted, and
``tomo_init.c`` maps its sinogram files, so a missing ``munmap`` would pass.

Measured on a Linux host (pocketfft engine, 2 threads, 2 slices, 90 angles,
1000 detector columns padded to 1024), the unpatched library grows by about
129 MB per call in the single-shift path and 133 MB per call in the 3-shift
path; the fixed library grows by well under 1 MB per call. The bound below is 0.1 x the unpatched growth, so it
fails on a leak of that size, with about one order of margin over the noise
(clean readings within 1 MB per call).

Skipped when the library is not built. On a glibc without ``mallinfo2`` the
resident plus swapped size is read instead.
"""

from __future__ import annotations

import ctypes
import gc
import hashlib
import os
import sys

import numpy as np
import pytest

from midas_tomo import backend_lib, run_tomo_from_sinos

pytestmark = pytest.mark.needs_binary

if not backend_lib.available():
    pytest.skip(
        f"libmidastomo not loadable: {backend_lib.why_unavailable()}",
        allow_module_level=True,
    )

N_CALLS = 5
#: Per-call growth of the UNFIXED library, MB, for the cases below
#: (measured; see module docstring). The assertion allows 10% of this.
UNFIXED_GROWTH_MB = {"single_shift": 129.0, "multi_shift": 133.0}
ALLOWED_FRACTION = 0.1


class _MallocStatistics(ctypes.Structure):           # <malloc/malloc.h>
    _fields_ = [("blocks_in_use", ctypes.c_uint), ("size_in_use", ctypes.c_size_t),
                ("max_size_in_use", ctypes.c_size_t), ("size_allocated", ctypes.c_size_t)]


class _Mallinfo2(ctypes.Structure):                  # <malloc.h>, glibc >= 2.33
    _fields_ = [(n, ctypes.c_size_t) for n in (
        "arena", "ordblks", "smblks", "hblks", "hblkhd", "usmblks", "fsmblks",
        "uordblks", "fordblks", "keepcost")]


def _held_mb() -> float:
    """MB the C allocator holds as allocated, over all zones or arenas."""
    libc = ctypes.CDLL(None)
    if sys.platform == "darwin":
        libc.malloc_zone_statistics.argtypes = [ctypes.c_void_p,
                                                ctypes.POINTER(_MallocStatistics)]
        libc.malloc_zone_statistics.restype = None
        st = _MallocStatistics()
        libc.malloc_zone_statistics(None, ctypes.byref(st))      # NULL: every zone
        return st.size_in_use / 1048576.0
    if hasattr(libc, "mallinfo2"):
        libc.mallinfo2.restype = _Mallinfo2
        st = libc.mallinfo2()
        return (st.uordblks + st.hblkhd) / 1048576.0             # heap + mmapped
    try:
        total = 0
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith(("VmRSS:", "VmSwap:")):
                    total += int(line.split()[1])
        if total:
            return total / 1024.0
    except OSError:
        pass
    pytest.skip("cannot read the memory this process holds on this platform")


def _run_repeatedly(tmp_path, shifts):
    rng = np.random.default_rng(0)
    # 1000 columns pad to 1024; 2 slices; 90 angles. Small enough to be fast,
    # large enough that one leaked buffer set is visible.
    sino = rng.normal(size=(2, 90, 1000)).astype(np.float32)
    thetas = np.linspace(0.0, 180.0, 90, endpoint=False)
    # Keep only a digest per call: holding the cubes would itself grow the
    # reading by the size of the output each call and mask the quantity measured.
    rss, digests, shapes, finite = [], [], [], []
    for i in range(N_CALLS):
        cube = run_tomo_from_sinos(
            sino, tmp_path / f"wd{i}", thetas, shifts=shifts, n_cpus=2,
            do_log=False, do_cleanup=False, deterministic=True,
            backend="library",
        )
        digests.append(hashlib.sha256(np.ascontiguousarray(cube)).hexdigest())
        shapes.append(cube.shape)
        finite.append(bool(np.isfinite(cube).all()))
        del cube
        gc.collect()
        rss.append(_held_mb())
    return rss, digests, shapes, finite


@pytest.mark.parametrize(
    "case, shifts",
    [
        ("single_shift", 0.0),
        ("multi_shift", (-1.0, 1.0, 1.0)),
    ],
)
def test_library_calls_do_not_grow_the_process(tmp_path, case, shifts):
    rss, digests, shapes, finite = _run_repeatedly(tmp_path, shifts)
    # Calls 0 and 1 pay one-off costs (thread pools, lazily mapped pages, the
    # allocator's high-water mark: the fixed library still rises ~20 MB at
    # call 1 in the 3-shift case and is flat afterwards), so the growth is
    # measured from the end of call 1.
    per_call = (rss[-1] - rss[1]) / (N_CALLS - 2)
    bound = ALLOWED_FRACTION * UNFIXED_GROWTH_MB[case]
    assert per_call < bound, (
        f"{case}: memory grew {per_call:.1f} MB per call over {N_CALLS - 2} calls "
        f"(bound {bound:.1f} MB; the unfixed library leaks about "
        f"{UNFIXED_GROWTH_MB[case]:.0f} MB per call here). Held after each call, "
        f"MB: {[round(r, 1) for r in rss]}"
    )

    # The fix only releases memory; it must not change the answer, and a
    # repeated call on the same input must reproduce the first bit for bit.
    assert shapes[0] == shapes[-1]
    assert digests[0] == digests[-1]
    assert all(finite)


def test_the_memory_reading_sees_what_is_kept():
    """A positive control for the measure itself: what is kept must show, and
    what is freed must not."""
    before = _held_mb()
    kept = [np.random.default_rng(k).random(64 * 131072) for k in range(8)]   # 512 MB
    grown = _held_mb() - before
    del kept
    gc.collect()
    assert 460 < grown < 600, grown
    assert _held_mb() - before < 60
