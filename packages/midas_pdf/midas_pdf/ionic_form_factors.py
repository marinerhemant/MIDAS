"""Ionic atomic form factors.

``midas_hkls`` ships neutral-atom Cromer-Mann coefficients (IT94 Table 4.2.6.8,
5-parameter form). It silently maps ionic species strings ("Ni2+", "O2-",
"Ce4+") to the corresponding neutral atom, which is wrong at low Q where the
extra / missing electrons change f(Q) by 5–20 %.

This module provides ionic form factors as Gaussians plus a constant:

    f(Q) = c + Σ_i a_i exp(-b_i s²)     with   s = Q/4π   (Å⁻¹)

with four Gaussians (the IT92 / Cromer-Mann form) for every shipped ion except
Ce4+, which uses the five-Gaussian Waasmaier-Kirfel form (see below).

Coefficients are stored per ionic species in :data:`ION_COEFFICIENTS`.
Each entry must satisfy the electron-count sum rule
``Σ a_i + c ≈ Z − charge`` (the physical constraint that
f(Q=0) equals the number of electrons); every entry is regression-tested
against this rule to ~1% tolerance in ``tests/test_ionic_form_factors.py``.

New ions can be registered at runtime with :func:`register_ion`.

Sources
-------
Coefficients cross-checked against multiple canonical tabulations of
IT94 Vol C Table 4.2.6.8 / Cromer-Mann. The set shipped here covers
the most common ions in structural chemistry (halides, alkali metals,
alkaline earths, 3d transition metals, rare earths, common oxide anion).

**Ce4+** is the row of D. Waasmaier & A. Kirfel, Acta Cryst. A51 (1995) 416,
copied from the ``Waasmaier`` table of ``xraydb.sqlite`` in XrayDB 4.5.8
(sha256 ``fd58bcc4...``).  It replaces a four-Gaussian row that was wrong at
every Q (f(0) = 56.0 for 54 electrons; 9.9 electrons from the Waasmaier-Kirfel
curve at Q = 10 Å⁻¹).  ``midas_hkls`` holds four-Gaussian rows only, so Ce4+
is used by :func:`ionic_form_factor` and ``Composition`` here, while
``midas_hkls`` structure factors still fall back to neutral Ce (and warn).
The tabulation is valid for s <= 6 Å⁻¹ (Q <= 75 Å⁻¹).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence, Tuple

import numpy as np
import torch


@dataclass(frozen=True)
class CromerMannCoeff:
    """Gaussians + constant: 4 terms (Cromer-Mann) or 5 (Waasmaier-Kirfel)."""
    a: Tuple[float, ...]
    b: Tuple[float, ...]
    c: float
    z_effective: int          # electron count = Z - charge
    source: str = "IT94"

    def __post_init__(self) -> None:
        if len(self.a) != len(self.b):
            raise ValueError(
                f"a has {len(self.a)} terms but b has {len(self.b)}")

    def f_at_zero(self) -> float:
        return sum(self.a) + self.c


# Ionic form factor coefficients.  Keys are ionic species strings that
# match the parsing in ``ELEMENT_Z`` / xraylib. Values are Gaussian-sum
# coefficients that satisfy f(Q=0) ≈ Z_effective to ~1 %.
#
# ONLY entries that pass the f(0) sum-rule test (in tests/) are shipped
# by default; provisional entries with larger residuals are commented out
# pending verification against additional sources.
ION_COEFFICIENTS: Dict[str, CromerMannCoeff] = {

    # --- Halide anions ------------------------------------------------
    "F1-": CromerMannCoeff(
        a=(3.6322, 3.51057, 1.26064, 0.940706),
        b=(5.27756, 14.7353, 0.442258, 47.3437),
        c=0.653396, z_effective=10),
    "Cl1-": CromerMannCoeff(
        a=(18.2915, 7.2084, 6.5337, 2.3386),
        b=(0.0066, 1.1717, 19.5424, 60.4486),
        c=-16.378, z_effective=18),

    # --- Alkali cations -----------------------------------------------
    "Na1+": CromerMannCoeff(
        a=(3.2565, 3.9362, 1.3998, 1.0032),
        b=(2.6671, 6.1153, 0.2001, 14.039),
        c=0.404, z_effective=10),
    "K1+": CromerMannCoeff(
        a=(7.9578, 7.4917, 6.359, 1.1915),
        b=(12.6331, 0.7674, -0.002, 31.9128),
        c=-4.9978, z_effective=18),

    # --- Alkaline-earth cations ---------------------------------------
    "Mg2+": CromerMannCoeff(
        a=(3.4988, 3.8378, 1.3284, 0.8497),
        b=(2.1676, 4.7542, 0.185, 10.1411),
        c=0.4853, z_effective=10),
    "Ca2+": CromerMannCoeff(
        a=(15.6348, 7.9518, 8.4372, 0.8537),
        b=(-0.0074, 0.6089, 10.3116, 25.9905),
        c=-14.875, z_effective=18),

    # --- Common 3d transition-metal cations ---------------------------
    "Fe2+": CromerMannCoeff(
        a=(11.0424, 7.374, 4.1346, 0.4399),
        b=(4.6538, 0.3053, 12.0546, 31.2809),
        c=1.0097, z_effective=24),
    "Fe3+": CromerMannCoeff(
        a=(11.1764, 7.3863, 3.3948, 0.0724),
        b=(4.6147, 0.3005, 11.6729, 38.5566),
        c=0.9707, z_effective=23),
    "Cu2+": CromerMannCoeff(
        a=(11.8168, 7.11181, 5.78135, 1.14523),
        b=(3.37484, 0.244078, 7.9876, 19.897),
        c=1.14431, z_effective=27),
    "Zn2+": CromerMannCoeff(
        a=(11.9719, 7.3862, 6.4668, 1.394),
        b=(2.9946, 0.2031, 7.0826, 18.0995),
        c=0.7807, z_effective=28),

    # --- Lanthanide cations -------------------------------------------
    "Ce4+": CromerMannCoeff(                   # Waasmaier-Kirfel, 5 terms
        a=(17.457533, 25.659941, 11.691037, 19.695251, -16.994749),
        b=(0.311812, -0.003793, 16.568687, 2.886395, -0.008931),
        c=-3.515096, z_effective=54,
        source="Waasmaier-Kirfel 1995 (XrayDB 4.5.8)"),

    # NOTE deferred pending verified coefficients:
    #   Ni2+ (CM4 sum rule fails ~7.7%; recommend W-K 5-param)
    #   La3+ (CM4 sum rule fails ~7.4%)
    #   Ce3+ (CM4 sum rule fails ~9.2%)
    # Users may register these via register_ion() with verified data.
}


def register_ion(species: str, coeff: CromerMannCoeff, *,
                  verify_sum_rule: bool = True, tol: float = 0.05) -> None:
    """Register an ionic form factor.

    Parameters
    ----------
    species : e.g. ``"Y3+"``, ``"S2-"``.
    coeff : the 4-Gaussian coefficients.
    verify_sum_rule : if True (default), check ``|f(0) - z_effective| / z_effective < tol``
        and raise ``ValueError`` on failure.
    """
    if verify_sum_rule and coeff.z_effective > 0:
        f0 = coeff.f_at_zero()
        rel_err = abs(f0 - coeff.z_effective) / max(coeff.z_effective, 1)
        if rel_err > tol:
            raise ValueError(
                f"register_ion({species!r}): f(0)={f0:.3f} but "
                f"z_effective={coeff.z_effective}, relative error {rel_err:.3%} "
                f"exceeds tolerance {tol:.1%}. Check coefficients.")
    ION_COEFFICIENTS[species] = coeff


def is_ionic_species(species: str) -> bool:
    """True if ``species`` looks like an ion (has trailing charge suffix)."""
    if not species:
        return False
    return species.endswith("+") or species.endswith("-")


def ionic_form_factor(
    q: torch.Tensor | np.ndarray,
    species: str,
) -> torch.Tensor:
    """Return f(Q) for an ionic ``species`` (e.g. ``"Ni2+"``).

    Raises ``KeyError`` if the ion isn't registered.  Callers who want a
    silent fallback to the neutral atom should catch this and route to
    :func:`midas_hkls.form_factor_batch`.
    """
    if species not in ION_COEFFICIENTS:
        raise KeyError(
            f"ionic form factor for {species!r} not registered. "
            f"Available: {sorted(ION_COEFFICIENTS)}. "
            f"Register via midas_pdf.ionic_form_factors.register_ion(...).")
    coeff = ION_COEFFICIENTS[species]
    q_t = torch.as_tensor(q, dtype=torch.float64)
    s2 = (q_t / (4.0 * np.pi)) ** 2
    a = torch.as_tensor(coeff.a, dtype=q_t.dtype)
    b = torch.as_tensor(coeff.b, dtype=q_t.dtype)
    # f(Q) = c + Σ a_i exp(-b_i s²)
    # broadcast: s2 (Nq,) × (4,) → gaussians (Nq, 4) → sum along -1
    gaussians = a * torch.exp(-b * s2.unsqueeze(-1))       # (Nq, 4)
    return gaussians.sum(dim=-1) + float(coeff.c)


def available_ions() -> Sequence[str]:
    """List of ionic species with registered form factor coefficients."""
    return sorted(ION_COEFFICIENTS.keys())


def publish_to_midas_hkls() -> int:
    """Push these verified ions into ``midas_hkls``'s form-factor registry.

    ``midas_hkls`` is the canonical home for X-ray physics, but it ships only
    the IT92 **neutral-atom** table and silently folded every ion onto it. It
    cannot import this module — ``midas_pdf`` depends on ``midas_hkls``, not
    the reverse — so the data is pushed the other way at import time instead of
    being copied. One table, right direction, no duplication.

    Called on import of this module. Returns the number registered.
    Entries that are not four-Gaussian (Ce4+) cannot be stored there and are
    skipped.

    Note what this does *not* do: it registers the four-Gaussian species this
    package has verified against the f(0) electron-count sum rule, which is 10
    ions and does not include the 3d-oxide set (Ni2+, Mn4+, Co3+, Li1+, O2-)
    a layered cathode needs. Those still fold to neutral, and now say so.
    """
    try:
        from midas_hkls.form_factors import register_ion as _hkls_register
    except ImportError:  # pragma: no cover - midas_hkls is a hard dependency
        return 0
    n = 0
    rejected: list[str] = []
    for species, coeff in ION_COEFFICIENTS.items():
        if len(coeff.a) != 4:
            # midas_hkls stores four Gaussians; it keeps its neutral-atom
            # fallback for this species and warns when the species is used.
            continue
        try:
            _hkls_register(species, coeff.a, coeff.b, coeff.c,
                           source=coeff.source)
            n += 1
        except (ValueError, KeyError) as e:
            # A species midas_hkls cannot validate keeps folding to neutral
            # rather than being registered on trust. Report it: a silently
            # skipped ion is indistinguishable from one that was never shipped.
            rejected.append(f"{species} ({e})")
    if rejected:
        import warnings as _w
        _w.warn(
            "ionic_form_factors: midas_hkls refused "
            f"{len(rejected)} of {len(ION_COEFFICIENTS)} shipped ions; they "
            "will fall back to neutral-atom scattering. "
            + "; ".join(rejected),
            RuntimeWarning,
            stacklevel=2,
        )
    return n


publish_to_midas_hkls()


__all__ = [
    "CromerMannCoeff",
    "ION_COEFFICIENTS",
    "register_ion",
    "is_ionic_species",
    "ionic_form_factor",
    "available_ions",
    "publish_to_midas_hkls",
]
