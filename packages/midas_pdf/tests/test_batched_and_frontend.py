"""Batched normalisation / transform, the high-Q scale, and the front end."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from midas_integrate_v2.spec import IntegrationSpec
from midas_pdf import Composition, faber_ziman_S, fourier_sine_transform, high_q_scale
from midas_pdf.frontend import image_to_iq

LAM = 0.18


def _q(n=400):
    return torch.linspace(0.6, 20.0, n, dtype=torch.float64)


def test_batched_normalisation_equals_one_pattern_at_a_time():
    q = _q()
    comp = Composition({"Ce": 1, "O": 2})
    rng = np.random.default_rng(0)
    I = torch.as_tensor(rng.random((3, 5, q.numel())) + 2.0)
    sig = 0.1 * I
    scale = torch.as_tensor(rng.random((3, 5)) + 0.5)
    S, sS = faber_ziman_S(I, q, comp, wavelength_A=LAM, scale=scale, sigma_intensity=sig)
    r = torch.linspace(0.5, 8.0, 100, dtype=torch.float64)
    G, sG = fourier_sine_transform(q, S, r, sigma_S=sS)
    assert S.shape == I.shape and G.shape == (3, 5, 100)
    for i in range(3):
        for j in range(5):
            S1, s1 = faber_ziman_S(I[i, j], q, comp, wavelength_A=LAM,
                                   scale=scale[i, j], sigma_intensity=sig[i, j])
            G1, g1 = fourier_sine_transform(q, S1, r, sigma_S=s1)
            torch.testing.assert_close(S[i, j], S1)
            torch.testing.assert_close(G[i, j], G1)
            torch.testing.assert_close(sG[i, j], g1)


def test_uniform_grid_is_the_old_rectangle_sum():
    q = _q()
    S = 1.0 + torch.sin(2.5 * q) / q
    r = torch.linspace(0.5, 8.0, 100, dtype=torch.float64)
    G, _ = fourier_sine_transform(q, S, r, window="rect")
    dq = float(q[1] - q[0])
    want = (2 / np.pi) * dq * ((S - 1)[:, None] * q[:, None] * torch.sin(q[:, None] * r[None, :])).sum(0)
    torch.testing.assert_close(G, want)


def test_non_uniform_grid_gives_the_same_function():
    """An R-binned profile is non-uniform in Q.  Taking q[1]-q[0] for every
    point (up to 0.9.1) mis-scaled the integral."""
    f = lambda q: 1.0 + torch.sin(2.5 * q) * torch.exp(-0.01 * q * q) / q
    u = torch.linspace(0.6, 20.0, 4000, dtype=torch.float64)
    w = 0.6 + 19.4 * torch.linspace(0.0, 1.0, 4000, dtype=torch.float64) ** 1.4
    r = torch.linspace(1.0, 6.0, 200, dtype=torch.float64)
    Gu, _ = fourier_sine_transform(u, f(u), r, window="rect")
    Gw, _ = fourier_sine_transform(w, f(w), r, window="rect")
    assert float((Gu - Gw).abs().max()) < 0.01 * float(Gu.abs().max())
    with pytest.raises(ValueError, match="increasing"):
        fourier_sine_transform(torch.flip(u, [0]), f(u), r)


def test_high_q_scale_makes_the_tail_mean_one():
    q = _q()
    comp = Composition({"Ni": 1})
    I = torch.stack([k * (comp.form_factor_averages(q)[1] + comp.compton(q, wavelength_A=LAM))
                     for k in (0.2, 3.0)])
    s = high_q_scale(I, q, comp, wavelength_A=LAM, q_tail=(14.0, 20.0))
    torch.testing.assert_close(s, torch.tensor([5.0, 1 / 3.0], dtype=torch.float64))
    S, _ = faber_ziman_S(I, q, comp, wavelength_A=LAM, scale=s)
    sel = (q >= 14.0)
    torch.testing.assert_close(S[:, sel].mean(-1), torch.ones(2, dtype=torch.float64))
    assert torch.isnan(high_q_scale(-I[0], q, comp, wavelength_A=LAM, q_tail=(14.0, 20.0)))


def _spec(n=128, **kw):
    t = lambda v: torch.tensor(float(v), dtype=torch.float64)
    s = IntegrationSpec(NrPixelsY=n, NrPixelsZ=n, pxY=150.0, pxZ=150.0, Lsd=t(30000.0),
                        BC_y=t(n / 2), BC_z=t(n / 2), Wavelength=t(LAM), RhoD=1.0e4,
                        RMin=2.0, RMax=100.0, RBinSize=1.0, EtaBinSize=30.0, **kw)
    return s


@pytest.mark.parametrize("binning", ["hard", "polygon"])
def test_front_end_masks_and_marks_uncovered_radii(binning):
    img = np.full((128, 128), 7.0)
    img[:, 100:] = 1.0e6
    mask = np.zeros((128, 128), bool)
    mask[:, 100:] = True
    with pytest.warns(UserWarning, match="NOT applied"):
        Q, I, s = image_to_iq(img, _spec(), binning=binning, mask=mask)
    ok = torch.isfinite(I)
    assert bool((~ok).any()), "radii beyond the corner must be NaN, not zero"
    torch.testing.assert_close(I[ok], torch.full_like(I[ok], 7.0))


def test_front_end_is_silent_when_corrections_are_on(recwarn):
    image_to_iq(np.ones((128, 128)), _spec(SolidAngleCorrection=1, PolarizationCorrection=1),
                binning="hard")
    assert not [w for w in recwarn if "NOT applied" in str(w.message)]
