"""Sandwich grain covariance under per-spot input sigma (_sandwich_resid_weighted)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from midas_process_grains.compute.position_uncertainty import _sandwich_resid_weighted


def _res(J_unwhite, sigma_used, resid_unwhite, obs_idx):
    s = np.asarray(sigma_used, float)
    return SimpleNamespace(
        J_g=torch.from_numpy(J_unwhite / s[:, None]),
        sigma_flat=torch.from_numpy(s),
        residual_at_map=torch.from_numpy(resid_unwhite / s),
        obs_idx=torch.from_numpy(np.asarray(obs_idx)))


def test_reduces_to_sigma2_inverse_normal_matrix():
    rng = np.random.default_rng(0)
    M, n = 60, 12
    J = rng.standard_normal((3 * M, n))
    r = rng.standard_normal((M, 3)) * np.array([2.0, 2.0, 0.5])
    # robust scales of the residual set the weights; make them equal per coord
    r = r / (1.4826 * np.median(np.abs(r - np.median(r, 0)), 0))
    sig = np.full((M, 3), 0.3)
    sw, C = _sandwich_resid_weighted(
        _res(J, np.ones(3 * M), r.reshape(-1), np.arange(M)), sig)
    ref = 0.09 * np.linalg.inv(J.T @ J)
    np.testing.assert_allclose(C, ref, rtol=1e-6, atol=1e-12)


def test_heteroscedastic_matches_monte_carlo_of_weighted_ls():
    rng = np.random.default_rng(1)
    M, n = 80, 12
    J = rng.standard_normal((3 * M, n))
    r0 = rng.standard_normal((M, 3)) * np.array([1.5, 1.0, 0.3])
    sig = rng.uniform(0.05, 0.5, (M, 3))
    sig[: M // 2, 2] = 0.0                       # single-frame spots: exact omega
    sw, C = _sandwich_resid_weighted(
        _res(J, np.ones(3 * M), r0.reshape(-1), np.arange(M)), sig)
    mad = 1.4826 * np.median(np.abs(r0 - np.median(r0, 0)), 0)
    w = np.broadcast_to(1 / np.maximum(mad, [0.05, 0.05, 0.02]) ** 2, (M, 3)).reshape(-1)
    A = J.T @ (J * w[:, None])
    est = []
    for _ in range(4000):
        e = rng.standard_normal(3 * M) * sig.reshape(-1)
        est.append(np.linalg.solve(A, J.T @ (w * e)))
    emp = np.std(est, axis=0)
    np.testing.assert_allclose(sw, emp, rtol=0.06)


def test_obs_idx_selects_sigma_rows():
    rng = np.random.default_rng(2)
    M, n = 40, 12
    J = rng.standard_normal((3 * M, n))
    r = rng.standard_normal(3 * M)
    sig_all = np.zeros((M + 5, 3))
    idx = np.arange(5, M + 5)
    sig_all[idx] = 0.2
    a, _ = _sandwich_resid_weighted(_res(J, np.ones(3 * M), r, idx), sig_all)
    b, _ = _sandwich_resid_weighted(_res(J, np.ones(3 * M), r, np.arange(M)),
                                    np.full((M, 3), 0.2))
    np.testing.assert_allclose(a, b)
