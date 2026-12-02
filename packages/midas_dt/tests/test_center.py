"""Rotation-axis estimation from the diffraction sinogram."""

from __future__ import annotations

import numpy as np
import pytest

from midas_dt.center import centre_of_mass_shift, find_centre
from midas_dt.channels import Channel
from midas_dt.conventions import (ScanKnownLimits, axis_pixel, axis_to_shift,
                                  centred_shift, shift_to_axis)
from midas_dt.recon import reconstruct
from midas_dt.sinogram import SinogramStack, assemble


def _stack_with_shift(shift_px=0.0, n_trans=64, n_omega=90, n_bins=2, seed=0):
    """Sinogram of an off-centre blob, with the rotation axis displaced.

    The sample sits well inside the field of view, so the centre-of-mass
    method's truncation assumption holds.
    """
    rng = np.random.default_rng(seed)
    x = np.arange(n_trans, dtype=np.float64)
    centre = (n_trans - 1) / 2.0 + shift_px
    omega = np.linspace(0.0, 180.0, n_omega, endpoint=False)
    inten = np.zeros((n_trans, n_omega, 1, n_bins))
    for b in range(n_bins):
        for i, th in enumerate(np.deg2rad(omega)):
            pos = centre + 6.0 * np.cos(th)          # off-axis feature
            prof = 100.0 * (b + 1) * np.exp(-((x - pos) / 4.0) ** 2)
            inten[:, i, 0, b] = prof + rng.normal(0, 0.4, n_trans)
    return assemble(inten, np.abs(inten), omega, Channel(105, 125), snake=False)


@pytest.mark.parametrize("offset", [0.0, 2.0, -3.5])
def test_com_recovers_a_known_axis(offset):
    """An axis *offset* columns from the middle is returned as the ENGINE shift."""
    res = centre_of_mass_shift(_stack_with_shift(offset))
    assert res.well_determined, res.detail
    column = 31.5 + offset
    assert res.detail["axis_column"] == pytest.approx(column, abs=0.4)
    assert res.shift == pytest.approx(axis_to_shift(column, 64), abs=0.4), (
        f"recovered {res.shift:+.3f}, expected {axis_to_shift(column, 64):+.3f}"
    )


# ------------------------------------------- against the engine itself
def _disc_stack(n, axis_column, discs, n_omega=None, sub=16):
    """Analytic chord sinogram with the rotation axis at *axis_column*."""
    n_omega = n_omega or 3 * n
    om = np.linspace(0.0, 180.0, n_omega, endpoint=False)
    col = (np.arange(n * sub) + 0.5) / sub - 0.5
    th = np.deg2rad(om)
    s = np.zeros((n_omega, n * sub))
    for x0, y0, r, v in discs:
        t0 = axis_column + x0 * np.sin(th) + y0 * np.cos(th)
        s += v * 2 * np.sqrt(np.clip(r * r - (col[None, :] - t0[:, None]) ** 2, 0, None))
    s = s.reshape(n_omega, n, sub).mean(axis=2)
    return SinogramStack(
        intensity=s[None], variance=np.zeros((1, n_omega, n)), omega_deg=om,
        channel=Channel(105, 125), bin_shape=(1, 1),
        limits=ScanKnownLimits(snake_corrected=False, omega_negated=False))


def _truth(size, shift, discs, sub=4):
    iy, ix = axis_pixel(0.0, size)
    ix = ix - shift                      # sub-pixel, see conventions
    g = (np.arange(size * sub) + 0.5) / sub - 0.5
    X, Y = np.meshgrid(g - ix, g - iy)
    out = np.zeros_like(X)
    for x0, y0, r, v in discs:
        out += v * (((X - x0) ** 2 + (Y - y0) ** 2) <= r * r)
    return out.reshape(size, sub, size, sub).mean(axis=(1, 3))


@pytest.mark.parametrize("n,axis_column", [(64, 31.5), (64, 27.2), (63, 33.2), (95, 43.6)])
def test_the_shift_found_reconstructs_the_object(n, axis_column):
    """find_centre -> reconstruct, against the analytic object.

    The value up to 0.9.0 (``axis - (n-1)/2``) gives a doubled image whenever
    the axis is off the middle."""
    pytest.importorskip("midas_tomo")
    discs = [(0.14 * n, -0.08 * n, 0.12 * n, 1.0), (-0.12 * n, 0.10 * n, 0.08 * n, 2.0)]
    st = _disc_stack(n, axis_column, discs)
    found = find_centre(st, method="com", cross_check=False)
    assert found.shift == pytest.approx(axis_to_shift(axis_column, n), abs=0.15)

    def error(shift):
        img = reconstruct(st, shift=shift, n_cpus=1).intensity[0]
        t = _truth(img.shape[0], shift, discs)
        return float(np.sqrt(np.mean((img - t) ** 2)))

    right = error(found.shift)
    old = error(axis_column - (n - 1) / 2.0)
    if abs(axis_column - (n - 1) / 2.0) > 1.0:
        assert right < 0.5 * old, (right, old)
    assert right < 0.08, right


def test_default_shift_means_the_axis_is_midway():
    assert centred_shift(64) == 0.5 and centred_shift(63) == 1.0
    assert shift_to_axis(centred_shift(64), 64) == 31.5
    pytest.importorskip("midas_tomo")
    discs = [(9.0, -5.0, 7.0, 1.0)]
    st = _disc_stack(64, 31.5, discs)
    np.testing.assert_array_equal(
        reconstruct(st, n_cpus=1).intensity,
        reconstruct(st, shift=0.5, n_cpus=1).intensity)


def test_find_centre_ignores_uncovered_bins():
    st = _stack_with_shift(1.0, n_bins=4)
    st.intensity[2:] = np.nan
    res = centre_of_mass_shift(st)
    assert res.shift == pytest.approx(axis_to_shift(32.5, 64), abs=0.4)


def test_com_fit_recovers_the_cosine_amplitude():
    """The fitted A should match the feature's off-axis radius (6 px)."""
    res = centre_of_mass_shift(_stack_with_shift(0.0))
    assert abs(res.detail["A"]) == pytest.approx(6.0, abs=1.0)


def test_com_flags_a_signal_free_sinogram():
    """Pure noise must be reported as poorly determined, not given a number."""
    rng = np.random.default_rng(1)
    inten = np.abs(rng.normal(0, 1, (32, 60, 1, 2)))
    st = assemble(inten, inten.copy(), np.linspace(0, 180, 60),
                  Channel(105, 125), snake=False)
    res = centre_of_mass_shift(st)
    assert not res.well_determined


def test_com_drops_empty_projections():
    st = _stack_with_shift(1.0)
    st.intensity[:, :10, :] = 0.0        # blank the first ten rotations
    res = centre_of_mass_shift(st, min_signal=1.0)
    assert res.detail["n_projections"] == st.n_omega - 10
    assert res.shift == pytest.approx(axis_to_shift(32.5, 64), abs=0.6)


def test_com_reports_too_few_usable_projections():
    st = _stack_with_shift(0.0)
    st.intensity[:] = 0.0
    res = centre_of_mass_shift(st, min_signal=1.0)
    assert not res.well_determined
    assert "too few projections" in res.detail["reason"]


def test_describe_marks_a_poor_result():
    st = _stack_with_shift(0.0)
    st.intensity[:] = 0.0
    res = centre_of_mass_shift(st, min_signal=1.0)
    assert "POORLY DETERMINED" in res.describe()


@pytest.mark.parametrize("shift", [-2.5, -0.5, -0.4999999, 0.0, 0.5, 2.5, -3.2, 4.8])
def test_axis_pixel_follows_the_engine_rounding(shift):
    """A compact object must be found where axis_pixel says, including at the
    half-integer shifts where C round() and floor(x + 0.5) disagree."""
    pytest.importorskip("midas_tomo")
    n = 64
    column = shift_to_axis(shift, n)
    x0, y0 = 7.0, -5.0
    om_stack = _disc_stack(n, column, [(x0, y0, 4.0, 1.0)], n_omega=4 * n)
    img = reconstruct(om_stack, shift=shift, n_cpus=1).intensity[0]
    w = np.where(img > 0.5, img, 0.0)
    iy, ix = np.indices(img.shape)
    row, col = axis_pixel(shift, img.shape[0])
    assert (w * iy).sum() / w.sum() - y0 == pytest.approx(row, abs=0.3)
    assert (w * ix).sum() / w.sum() - x0 == pytest.approx(col, abs=0.3)


def _chord_stack(n_t, axis_column, discs, n_omega=40, background=0.0, noise=0.0):
    """Exact chord sinogram of discs (x, y, radius) given relative to the axis."""
    from midas_dt.sinogram import SinogramStack

    sub = 16
    om = np.arange(n_omega) * 180.0 / n_omega
    th = np.deg2rad(om)
    col = (np.arange(n_t * sub) + 0.5) / sub - 0.5
    out = np.full((n_omega, n_t), float(background))
    for x0, y0, r in discs:
        t0 = axis_column + x0 * np.sin(th) + y0 * np.cos(th)
        chord = 2 * np.sqrt(np.clip(r * r - (col[None, :] - t0[:, None]) ** 2, 0, None))
        out = out + chord.reshape(n_omega, n_t, sub).mean(axis=2)
    out = out + noise * np.random.default_rng(0).standard_normal(out.shape)
    s = out[None]
    return SinogramStack(intensity=s, variance=np.zeros_like(s), omega_deg=om,
                         channel=None, bin_shape=(1, 1), limits=None)


@pytest.mark.parametrize("noise", [0.0, 0.05])
@pytest.mark.parametrize("axis_column", [12.8, 10.2, 11.5])
def test_a_sample_centred_on_the_axis_is_found(axis_column, noise):
    stack = _chord_stack(24, axis_column, [(0, 0, 8), (0, 0, 3)], noise=noise)
    res = centre_of_mass_shift(stack)
    assert res.well_determined
    assert res.detail["axis_column"] == pytest.approx(axis_column, abs=0.05)


@pytest.mark.parametrize("kwargs", [
    dict(axis_column=15.5, discs=[(0, 0, 14)]),                      # overhangs the scan
    dict(axis_column=11.5, discs=[], background=1.0, noise=0.01),    # background only
    dict(axis_column=11.5, discs=[], noise=1.0),                     # noise only
])
def test_a_flat_trace_is_not_trusted_without_an_object_inside_the_scan(kwargs):
    assert not centre_of_mass_shift(_chord_stack(24, **kwargs)).well_determined
