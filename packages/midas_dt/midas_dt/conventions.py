"""Every sign, index and ordering convention XRD-CT depends on, in one place.

These are the things that produce a plausible-looking but wrong answer when
they are got wrong, which is why they live here rather than being spelled out
at each call site. Each one records how it was established.

Sources are the 2022/2023 MPE U3O8 beamtime and the C it was processed with:

* ``DT/src/IntegratorPeakFitOMP.c`` and ``DT/src/PeakFit.c`` -- canonical
  fit-output ordering
* ``mpe_nov22_dt/recon_peak_all_mul.py`` -- the surviving pipeline script
* ``DTnewversion/ps_dt_u3o8_600A_fileNr_161_215_rad_105_525.txt`` -- geometry
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np

__all__ = [
    "FIT_OUTPUT_NAMES",
    "ADDITIVE_FIT_OUTPUTS",
    "RECON_SIGN",
    "U3O8_ENERGY_KEV",
    "aps_1id_omega",
    "fit_output_index",
    "is_additive",
    "recon_size",
    "unsnake",
    "axis_to_shift",
    "shift_to_axis",
    "centred_shift",
    "axis_pixel",
    "ETA_CONVENTIONS",
    "eta_to_horizontal",
]


# ---------------------------------------------------------------- rotation axis
#
# Every ``shift`` argument in midas_dt is the reconstruction engine's
# (``midas_tomo``) shift, NOT the offset of the axis from the middle of the
# scan.  Measured against analytic sinograms with the axis at known columns
# (``tests/test_center.py``):
#
#     shift = ceil(n_translations / 2) - axis_column
#
# so an axis in the middle of the translations, column ``(n - 1) / 2``, is
# ``shift = 0.5`` for an even number of translations and ``1.0`` for an odd one,
# not ``0``.  In the reconstructed image the axis sits at pixel
# ``(row, col) = (X/2 - 1, X/2 - 1 - round(shift))``.

def axis_to_shift(axis_column: float, n_translations: int) -> float:
    """Engine ``shift`` for a rotation axis at *axis_column* (0-based, translations)."""
    return (n_translations + n_translations % 2) / 2.0 - float(axis_column)


def shift_to_axis(shift: float, n_translations: int) -> float:
    """Rotation-axis column (0-based, translations) that an engine ``shift`` assumes."""
    return (n_translations + n_translations % 2) / 2.0 - float(shift)


def centred_shift(n_translations: int) -> float:
    """The ``shift`` that puts the axis midway through the translations."""
    return axis_to_shift((n_translations - 1) / 2.0, n_translations)


def axis_pixel(shift: float, size: int) -> tuple[int, int]:
    """``(row, col)`` of the rotation axis in a gridrec image of edge *size*.

    The engine translates the image by C ``round(shift)`` -- halves go AWAY FROM
    ZERO, so -2.5 becomes -3 -- applied to the value it reads back from its
    parameter file (six decimals, single precision).
    """
    import math

    import numpy as np

    seen = float(np.float32(float(f"{float(shift):f}")))
    rounded = int(math.copysign(math.floor(abs(seen) + 0.5), seen))
    half = size // 2 - 1
    return half, half - rounded


# ---------------------------------------------------------------- azimuth
#
# Two azimuth origins exist in this package.
#
# ``"midas"``       what midas_integrate_v2 bins (and therefore Channel and
#                   ReducedFrame): eta = 0 along +z (vertical, up), +90 deg
#                   along -y.  Also what texture_nodes assumes.
# ``"horizontal"``  what odf_uniaxial and tensor_strain are written in:
#                   q_lab = (-sin th, cos th cos eta, cos th sin eta), i.e.
#                   eta = 0 along +y and +90 deg along +z.
#
# eta_horizontal = eta_midas + 90.  Feeding integrator azimuths to a
# "horizontal" function exchanges the in-plane and rotation-axis directions and
# raises no error.

ETA_CONVENTIONS: Final[tuple[str, str]] = ("horizontal", "midas")


def eta_to_horizontal(eta_deg, eta_convention: str | None, *, caller: str):
    """Azimuths in the ``"horizontal"`` convention, whatever they came in.

    ``None`` keeps the historical behaviour (the input already is
    ``"horizontal"``) and warns, because the integrator's azimuths are not.
    """
    import warnings

    import numpy as np

    eta = np.asarray(eta_deg, dtype=np.float64)
    if eta_convention is None:
        warnings.warn(
            f"{caller}: eta_convention not given; azimuths are taken as measured "
            "from +y (horizontal). Azimuths from midas_integrate_v2 / Channel / "
            "ReducedFrame are measured from +z: pass eta_convention='midas' for "
            "those, or eta_convention='horizontal' to silence this.",
            UserWarning, stacklevel=3)
        return eta
    if eta_convention not in ETA_CONVENTIONS:
        raise ValueError(
            f"eta_convention must be one of {ETA_CONVENTIONS}, got {eta_convention!r}")
    return eta if eta_convention == "horizontal" else eta + 90.0


# ---------------------------------------------------------------- fit outputs
#: The 12 peak-fit outputs, in the order the C writes them.
#:
#: Canonical because two independent places in the C agree:
#: ``IntegratorPeakFitOMP.c`` (``valTypes[]``) and ``PeakFit.c`` (``Rfit[]``,
#: where ``Rfit[9] = CalcIntegratedIntensity(...)`` pins index 9).
#:
#: **Every legacy Python script gets this wrong.** Both ``DT/runDTrecon.py``
#: and ``recon_peak_all_mul.py`` omit ``MaxIntensityObs`` from slot 5, which
#: shifts every label from index 5 on. Files written by those scripts are
#: therefore mislabelled: a ``*_BGFit_*.bin`` actually holds
#: ``MaxIntensityObs``. Indices 0-4 are unaffected, which is why nobody
#: noticed -- ``RMEAN`` and ``MaxInt`` are what people looked at.
#:
#: When reading 2023 output, index by position and take the name from HERE.
FIT_OUTPUT_NAMES: Final[tuple[str, ...]] = (
    "RMEAN",                        # 0  peak centre, detector radius (px)
    "MixFactor",                    # 1  pseudo-Voigt mixing, 0 = pure Gaussian
    "SigmaG",                       # 2  Gaussian width
    "SigmaL",                       # 3  Lorentzian width -- see the note below
    "MaxInt",                       # 4  fitted peak amplitude
    "MaxIntensityObs",              # 5  observed maximum (NOT BGFit)
    "BGFit",                        # 6  fitted background
    "BGSimple",                     # 7  background from the window edges
    "MeanError",                    # 8  mean fit residual
    "FitIntegratedIntensity",       # 9  integral of the fitted profile
    "TotalIntensity",               # 10 raw sum over the window
    "TotalIntensityBackgroundCorr", # 11 raw sum minus background
)

#: Outputs that add along a ray, and so may be reconstructed directly.
#:
#: Radon inversion is linear. A quantity that is *not* additive (a peak
#: centre, a width, a mixing factor) has no meaning when back-projected: the
#: projection's fitted ``RMEAN`` is the intensity-weighted mean of the voxel
#: values along the ray, not their sum. Reconstruct those via the weighted
#: form -- ``recon(x * I) / recon(I)`` -- or fit after reconstructing.
ADDITIVE_FIT_OUTPUTS: Final[frozenset[str]] = frozenset({
    "TotalIntensity",
    "TotalIntensityBackgroundCorr",
    "FitIntegratedIntensity",
})

#: ``SigmaG`` and ``SigmaL`` are the SAME number in the legacy engine.
#: ``PeakFit.c`` sets both from ``x[2]``, so the "pseudo-Voigt" there is a
#: 5-parameter model with one shared width and the 12 outputs carry 11
#: distinct values. ``midas_peakfit`` fits independent widths; when comparing
#: against 2023 output, constrain them equal first, then relax and report the
#: difference rather than reading it as an improvement.
LEGACY_WIDTHS_ARE_SHARED: Final[bool] = True

#: Sign applied to the reconstruction before peak fitting. **+1 since
#: 2026-08-14, measured. It was -1, copied from the legacy script, and that
#: inverted every map.**
#:
#: ``recon_peak_all_mul.py`` (2023) does ``recons_reshape = -1 * transpose(...)``
#: and this constant was taken from it, with the rationale that "doLog=0 back-
#: projects diffracted intensity, so gridrec returns a negative-going image".
#: **That rationale is false for the current engine.** Measured against a known
#: truth disc projected with the package's own verified operator:
#:
#:     RECON_SIGN = -1   corr(recon, truth) = -0.87
#:     RECON_SIGN = +1   corr(recon, truth) = +0.87
#:
#: The consequence was not a cosmetic flip. ``run_recon_then_fit`` masks to the
#: 60th percentile of per-voxel total intensity, so an inverted reconstruction
#: made it fit the BACKGROUND: measured 0.000 of fitted voxels lay inside the
#: sample, against 0.344 by chance. Every map was of the wrong voxels.
#:
#: Why the test suite missed it: nothing compared a reconstruction against a
#: known spatial truth. The guard asserted only that some voxel in the centre
#: exceeded the global median, which a streaky inverted image passes trivially,
#: and the branch A/B comparison tests share the sign so they agreed with each
#: other while both were wrong. ``tests/test_recon.py`` now correlates against
#: a planted object instead.
#:
#: Reading of the legacy: if the 2022-era engine returned negative-going and the
#: script flipped it to positive, then +1 with the current engine REPRODUCES the
#: legacy's final answer rather than departing from it. Not verified against
#: 2023 output -- that regression still needs the haydn scan.
RECON_SIGN: Final[float] = 1.0

#: 0.136994 Å = 90.5 keV for the U3O8 beamtime. The parameter files comment
#: this as "55.618 keV (Ho-edge)", which is wrong -- 55.618 keV would be
#: 0.2230 Å. The wavelength is what the geometry was refined with and what
#: reproduces the 2023 output; the comment is stale. Confirmed 2026-08-13.
U3O8_ENERGY_KEV: Final[float] = 90.5


def fit_output_index(name: str) -> int:
    """Index of a fit output by name, using the canonical ordering."""
    try:
        return FIT_OUTPUT_NAMES.index(name)
    except ValueError:
        raise KeyError(
            f"{name!r} is not a fit output. Valid names: "
            f"{', '.join(FIT_OUTPUT_NAMES)}"
        ) from None


def is_additive(name: str) -> bool:
    """``True`` if *name* may be reconstructed directly (adds along a ray)."""
    fit_output_index(name)          # validates the name
    return name in ADDITIVE_FIT_OUTPUTS


# -------------------------------------------------------------------- omega
def aps_1id_omega(nominal_deg, *, negate: bool = True) -> np.ndarray:
    """Rotation angles in the sample frame, from the nominal motor values.

    The 1-ID aerotech stage turns the opposite way to the reconstruction
    convention, so every omega is negated. This is a standing site rule, not
    a per-dataset choice, and getting it wrong mirrors the reconstruction --
    which looks entirely reasonable until it is compared with anything else.

    Pass ``negate=False`` only for a beamline known not to need it, and record
    why at the call site.
    """
    ome = np.asarray(nominal_deg, dtype=np.float64)
    return -ome if negate else ome


# -------------------------------------------------------------------- snake
def unsnake(data: np.ndarray, *, axis: int = 0, frame_axis: int = 1) -> np.ndarray:
    """Reverse the frame order of every second entry along *axis*.

    A bidirectional ("snake") scan rotates alternate translations the opposite
    way, so their frames run backwards in omega. The 2022 scans set
    ``BadRotation 1`` for exactly this.

    Correcting a scan that did not need it -- or failing to correct one that
    did -- produces a reconstruction that looks fine and is wrong, so prefer
    :func:`~midas_dt.scan.detect_snake` over asserting it by hand.
    """
    out = np.array(data, copy=True)
    idx = [slice(None)] * out.ndim
    for i in range(1, out.shape[axis], 2):
        idx[axis] = i
        sl = tuple(idx)
        out[sl] = np.flip(out[sl], axis=frame_axis - (1 if frame_axis > axis else 0))
    return out


# ----------------------------------------------------------------- geometry
def recon_size(n_translations: int, *, extra_pad: bool = True) -> int:
    """Reconstruction edge length for a scan of *n_translations* columns.

    ``next_pow2(n)``, doubled when ``extra_pad`` -- matching
    ``ExtraPadForTomo`` in the legacy scripts. For the 2022 U3O8 scan
    (55 translations, ``ExtraPadForTomo 1``) this gives 128, which is the
    ``reconSize`` those runs used.
    """
    from midas_tomo.config import next_power_of_2

    if n_translations <= 0:
        raise ValueError(f"n_translations must be positive, got {n_translations}")
    n = next_power_of_2(n_translations)
    return 2 * n if extra_pad else n


@dataclass(frozen=True)
class ScanKnownLimits:
    """Limits that apply to a reduction, carried alongside its results.

    Attached to outputs so a map cannot be separated from the caveats that
    govern how far it can be trusted.
    """

    snake_corrected: bool
    omega_negated: bool
    self_absorption_corrected: bool = False
    texture_corrected: bool = False

    def warnings(self) -> list[str]:
        out = []
        if not self.self_absorption_corrected:
            out.append(
                "Self-absorption not corrected: phase fractions are biased "
                "towards the sample surface and are qualitative only."
            )
        if not self.texture_corrected:
            out.append(
                "Texture not corrected: the eta-integrated pattern is a powder "
                "pattern only if the voxel is randomly oriented."
            )
        if not self.omega_negated:
            out.append(
                "Omega was NOT negated. At 1-ID that mirrors the reconstruction."
            )
        return out
