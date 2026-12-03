"""autocalibrate reuses an E-step only when it is a repeat of one already run.

Within ``autocalibrate`` the post-LM "honest" scoring E-step of iteration k runs
at the geometry iteration k+1's E-step starts from, and the final post-map
E-step runs at the adopted iterate -- so most E-steps are repeats.  The memo
must (a) skip them and (b) change nothing: same refined parameters, same
iteration history, same residual map, bit for bit.
"""
from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

from midas_calibrate_v2.pipelines import single as single_mod
from midas_calibrate_v2.pipelines.single import autocalibrate

from test_multiphase_e2e import _simulate, _truth


def _run(monkeypatch, image, memoize: bool):
    monkeypatch.setattr(single_mod, "_MEMOIZE_ESTEP", memoize)
    calls = []
    real = single_mod.run_estep_v1

    def counting(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(single_mod, "run_estep_v1", counting)
    v1 = _truth()
    v1.Lsd = 1_003_000.0            # start off-truth so every iteration moves
    v1.BC_y = 514.0
    res = autocalibrate(v1, image, n_iter=3, lm_max_iter=60, verbose=False,
                        build_residual_corr=True)
    return res, len(calls)


def test_memo_is_bit_identical_and_skips_repeats(monkeypatch):
    image = _simulate(_truth())
    ref, n_ref = _run(monkeypatch, image, memoize=False)
    got, n_got = _run(monkeypatch, image, memoize=True)

    # Un-memoised: one fit E-step + one scoring E-step per iteration, plus one
    # after the residual map.  Memoised: only distinct geometries are measured.
    n_iter = len(ref.history)
    assert n_ref == 2 * n_iter + (1 if ref.residual_corr_map is not None else 0)
    assert n_got <= n_iter + 1, (n_got, n_iter)

    for k in ref.unpacked:
        assert torch.equal(ref.unpacked[k], got.unpacked[k]), k
    assert len(ref.history) == len(got.history)
    for a, b in zip(ref.history, got.history):
        assert a == b
    assert ref.post_residual_strain_uE == got.post_residual_strain_uE
    if ref.residual_corr_map is None:
        assert got.residual_corr_map is None
    else:
        assert torch.equal(ref.residual_corr_map, got.residual_corr_map)
    for name in ("Y_pix", "Z_pix", "ring_idx", "weights"):
        assert torch.equal(getattr(ref.fits_final, name), getattr(got.fits_final, name))
