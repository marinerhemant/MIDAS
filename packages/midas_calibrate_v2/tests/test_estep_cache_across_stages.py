"""calibrate() shares one E-step cache between its monolithic and panel stages.

The panel stage's first E-step runs at the geometry the monolithic stage ended
on, which that stage already measured. Reusing it must change nothing: every
field of the result is compared bit for bit against a run with no reuse at all.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
import torch

from midas_calibrate_v2.pipelines import single as single_mod

N, PX, LSD, WL, A = 384, 200.0, 300_000.0, 0.172973, 5.4116


def _frame():
    from midas_integrate.geometry import build_tilt_matrix, pixel_to_REta
    Yi, Zi = np.meshgrid(np.arange(N, dtype=float), np.arange(N, dtype=float),
                         indexing="xy")
    R, _ = pixel_to_REta(Yi, Zi, Ycen=N / 2.0 + 0.4, Zcen=N / 2.0 - 0.3,
                         TRs=build_tilt_matrix(0.0, 0.30, -0.45), Lsd=LSD,
                         RhoD=float(N) * PX, px=PX,
                         **{f"p{k}": 0.0 for k in range(15)}, parallax=False)
    img = np.full_like(R, 25.0)
    seen = set()
    for h in range(8):
        for k in range(8):
            for l in range(8):
                if h == k == l == 0 or not (h % 2 == k % 2 == l % 2):
                    continue
                s2 = h * h + k * k + l * l
                ratio = WL / (2.0 * (A / math.sqrt(s2)))
                if s2 in seen or ratio >= 1.0:
                    continue
                seen.add(s2)
                R0 = LSD * math.tan(2.0 * math.asin(ratio)) / PX
                if 25 < R0 < 0.70 * N:
                    img += 4000.0 * np.exp(-((R - R0) ** 2) / (2 * 1.6 ** 2))
    return np.random.default_rng(0).poisson(np.clip(img, 0, None)).astype(float)


def _same(a, b, path="r"):
    """Exact equality (NaN == NaN) over nested results; timings are ignored."""
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor) and a.shape == b.shape, path
        assert torch.equal(torch.nan_to_num(a, nan=1.25e301),
                           torch.nan_to_num(b, nan=1.25e301)), path
    elif isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray) and a.shape == b.shape, path
        assert np.array_equal(a, b, equal_nan=a.dtype.kind == "f"), path
    elif isinstance(a, float):
        assert isinstance(b, float) and (a == b or (a != a and b != b)), (path, a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for k in a:
            _same(a[k], b[k], f"{path}[{k!r}]")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{path}[{i}]")
    elif hasattr(a, "__dict__") and not isinstance(a, type):
        assert type(a) is type(b), path
        for k, v in vars(a).items():
            if k.endswith("_seconds") or k in ("elapsed", "timings"):
                continue
            _same(v, vars(b)[k], f"{path}.{k}")
    else:
        assert a == b, (path, a, b)


def _run(monkeypatch, img, memoize, panel_mode):
    from midas_calibrate_v2 import calibrate
    from midas_calibrate_v2.forward.panels import PanelLayout
    monkeypatch.setattr(single_mod, "_MEMOIZE_ESTEP", memoize)
    calls = []
    real = single_mod.run_estep_v1

    def counting(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(single_mod, "run_estep_v1", counting)
    lay = PanelLayout.regular(n_y=2, n_z=2, sy=N // 2, sz=N // 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = calibrate(img, wavelength=WL, pxY=PX, pxZ=PX, calibrant="CeO2",
                      BC_guess=(N / 2.0 + 1.5, N / 2.0 - 1.0),
                      initial_Lsd=LSD * 1.002, refine_tilts=True,
                      refine_distortion=False, build_residual_corr=True,
                      verbose=False, n_iter=3, panel_layout=lay,
                      panel_mode=panel_mode)
    monkeypatch.undo()
    return r, len(calls)


@pytest.mark.parametrize("panel_mode", ["shift", "radius"])
def test_cross_stage_reuse_is_bit_identical(monkeypatch, panel_mode):
    img = _frame()
    ref, n_ref = _run(monkeypatch, img, False, panel_mode)
    got, n_got = _run(monkeypatch, img, True, panel_mode)
    _same(ref, got)
    # Within-stage repeats plus the stage-2 start are skipped.
    assert n_got < n_ref, (n_got, n_ref)


def test_cache_key_tells_inputs_apart():
    """A shared cache must never serve one image's peaks for another image."""
    img = np.random.default_rng(1).random((40, 30))
    k1 = single_mod._array_digest(img)
    img2 = img.copy(); img2[5, 7] = np.nextafter(img2[5, 7], 2.0)   # one ulp
    assert single_mod._array_digest(img2) != k1
    assert single_mod._array_digest(img.T.copy()) != k1             # shape
    assert single_mod._array_digest(img.astype(np.float32)) != k1   # dtype
    assert single_mod._array_digest(img[:, ::2]) == single_mod._array_digest(
        np.ascontiguousarray(img[:, ::2]))                           # layout-free
    assert single_mod._array_digest(None) is None
