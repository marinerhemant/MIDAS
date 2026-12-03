"""The seeder's fast median filter must return exactly scipy's values."""
from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage

pytest.importorskip("numba")
from midas_calibrate_v2.seed._median import median_filter_exact  # noqa: E402

RNG = np.random.default_rng(0)
CASES = [
    ("float", RNG.normal(size=(37, 53)), 5),
    ("ties", RNG.integers(0, 4, (64, 41)).astype(float), 7),
    ("counts", RNG.poisson(30, (90, 120)).astype(float), 21),
    ("k1", RNG.normal(size=(9, 9)), 1),
    ("thin", RNG.normal(size=(12, 200)), 11),
    ("negative", RNG.normal(size=(40, 40)) - 5, 9),
    ("big_kernel", RNG.poisson(5, (120, 260)).astype(float), 101),
]


@pytest.mark.parametrize("name,a,k", CASES, ids=[c[0] for c in CASES])
def test_identical_to_scipy(name, a, k):
    got = median_filter_exact(a, k)
    assert got is not None
    assert got.tobytes() == ndimage.median_filter(a, size=k).tobytes()


@pytest.mark.parametrize("a,k", [
    (np.array([[np.nan, 1.0], [1.0, 1.0]]), 1),   # non-finite
    (np.array([[-0.0, 1.0], [1.0, 1.0]]), 1),     # signed zero
    (RNG.normal(size=(20, 20)), 41),              # window wider than the image
    (RNG.normal(size=(20, 20)), 4),               # even size
])
def test_declines_when_identity_is_not_certain(a, k):
    assert median_filter_exact(a, k) is None


def test_background_uses_it_and_matches_scipy_path(monkeypatch):
    from midas_calibrate_v2.seed import auto_seed, _median
    img = RNG.poisson(50, (300, 700)).astype(float)       # short side < 1024: full-res path
    fast = auto_seed._median_background(img, kernel_size=31, n_iters=2)
    monkeypatch.setattr(_median, "median_filter_exact", lambda a, s: None)
    slow = auto_seed._median_background(img, kernel_size=31, n_iters=2)
    assert fast.tobytes() == slow.tobytes()


def test_numba_failure_falls_back_to_scipy(monkeypatch):
    from midas_calibrate_v2.seed import _median, auto_seed
    def boom(*a, **k):
        raise RuntimeError("simulated numba failure")
    monkeypatch.setattr(_median, "_median_rows", boom)
    a = RNG.poisson(9, (50, 60)).astype(float)
    assert _median.median_filter_exact(a, 7) is None
    assert auto_seed._median_filter(a, 7).tobytes() == ndimage.median_filter(a, size=7).tobytes()


def test_memory_cap_path_is_identical(monkeypatch):
    """Fewer live threads (the many-core memory cap) must not change values."""
    from midas_calibrate_v2.seed import _median
    a = RNG.normal(size=(80, 90))                       # all values distinct
    monkeypatch.setattr(_median, "_TREE_BUDGET_BYTES", 1)          # cap to 1 thread
    got = _median.median_filter_exact(a, 9)
    assert got.tobytes() == ndimage.median_filter(a, size=9).tobytes()
