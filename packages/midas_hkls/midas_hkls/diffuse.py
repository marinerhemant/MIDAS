"""First-order thermal diffuse scattering (TDS) from acoustic phonons: the elastic-continuum kernel.

Near a reciprocal-lattice node ``G`` the long-wavelength thermal displacements of a crystal with elastic constants ``C_ijkl``
scatter with the intensity (per reciprocal-space volume, in units of the node's own ``|F(G)|^2 e^{-2M}``)

    u(q) = k_B T  Q . Gamma^{-1}(q^) . Q / (q^2 (2 pi)^3),     Q = G + q,
    Gamma_ik(n) = C_ijkl n_j n_l      (the Christoffel matrix),

from equipartition of the elastic energy, ``<|U_q|^2> = k_B T Gamma^{-1} / (V q^2)``. So a reciprocal-space element ``dV_Q``
carries ``|F|^2 u dV_Q`` where the Bragg peak carries ``|F|^2`` (in the same normalisation, ``int S d^3Q = (V/V_c^2)(2 pi)^3
|F|^2``). In spherical coordinates the ``1/q^2`` cancels against ``q^2 dq``: drawing ``q`` uniformly in ``[0, q_cut]`` and the
direction uniformly on the sphere gives the smooth Monte-Carlo weight ``tds_amplitude * Q . Gamma^{-1} . Q``.

This module is the technique-independent part (elastic tensor, Christoffel inverse, Brillouin-zone cutoff, amplitude and the
Debye-Waller B the same constants imply). Mapping reciprocal points to detector pixels is the caller's job (laue-torch does it
for white-beam Laue; the same weights apply to monochromatic rotation data).

Limits: acoustic branches only, first order, isotropic cutoff sphere of the Brillouin-zone volume (the continuum model
overestimates near the zone boundary where real branches flatten), classical equipartition (no zero-point term, so low
temperatures are overestimated), ``Q`` taken with ``|F|`` at the node. Check against :func:`isotropic_b_from_elastic_A2`
versus the structure's own B before trusting the amplitude.

Units: elastic constants in GPa, lengths in nm, reciprocal vectors in rad/nm (``2 pi / d``), ``T`` in kelvin.
"""
from __future__ import annotations

import math

__all__ = [
    "christoffel_inverse",
    "debye_cutoff_per_nm",
    "elastic_matrix_gpa",
    "elastic_tensor",
    "isotropic_b_from_elastic_A2",
    "tds_amplitude",
]

#: Boltzmann constant in GPa nm^3 per kelvin (1.380649e-23 J/K, 1 GPa nm^3 = 1e-18 J).
KB_GPA_NM3_PER_K = 1.380649e-23 / 1e-18

_CUBIC = ("C11", "C12", "C44")
_HEX = ("C11", "C12", "C13", "C33", "C44")
_VOIGT = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]


def elastic_matrix_gpa(spec):
    """The 6x6 Voigt stiffness matrix (GPa) of ``spec``, validated.

    ``spec`` is a mapping with the cubic constants ``C11, C12, C44``, a mapping with the hexagonal ones
    ``C11, C12, C13, C33, C44`` (``C66 = (C11 - C12) / 2``; ``z`` along ``c``), or a full symmetric 6x6 matrix in Voigt order
    (1..6 = 11 22 33 23 13 12). Raises ``ValueError`` for anything else, a non-symmetric matrix, or a matrix that is not
    positive definite (a mechanically unstable crystal has no equipartition).
    """
    import numpy as np

    if isinstance(spec, dict):
        keys = set(spec)
        C = np.zeros((6, 6))
        if keys == set(_CUBIC):
            c11, c12, c44 = (float(spec[k]) for k in _CUBIC)
            C[:3, :3] = c12
            C[np.arange(3), np.arange(3)] = c11
            C[np.arange(3, 6), np.arange(3, 6)] = c44
        elif keys == set(_HEX):
            c11, c12, c13, c33, c44 = (float(spec[k]) for k in _HEX)
            C[0, 0] = C[1, 1] = c11
            C[0, 1] = C[1, 0] = c12
            C[0, 2] = C[2, 0] = C[1, 2] = C[2, 1] = c13
            C[2, 2] = c33
            C[3, 3] = C[4, 4] = c44
            C[5, 5] = 0.5 * (c11 - c12)
        else:
            raise ValueError(f"elastic constants as a mapping are cubic {list(_CUBIC)} or hexagonal {list(_HEX)}; "
                             f"for any other symmetry give the full 6x6 Voigt matrix")
    else:
        C = np.asarray(spec, dtype=np.float64)
        if C.shape != (6, 6):
            raise ValueError("elastic constants must be cubic/hexagonal constants or a 6x6 matrix")
    if not np.all(np.isfinite(C)):
        raise ValueError("elastic constants must be finite")
    if np.abs(C - C.T).max() > 1e-6 * max(1.0, np.abs(C).max()):
        raise ValueError("the elastic matrix is not symmetric")
    if np.linalg.eigvalsh(0.5 * (C + C.T)).min() <= 0:
        raise ValueError("the elastic matrix is not positive definite: the crystal would be mechanically unstable")
    return C


def elastic_tensor(C6):
    """``C_ijkl`` (3, 3, 3, 3) from the 6x6 Voigt matrix (engineering-shear Voigt: ``C_ijkl = C_IJ``)."""
    import numpy as np

    C6 = np.asarray(C6, dtype=np.float64)
    out = np.zeros((3, 3, 3, 3))
    for I, (i, j) in enumerate(_VOIGT):
        for K, (k, l) in enumerate(_VOIGT):
            for a, b in ((i, j), (j, i)):
                for c, d in ((k, l), (l, k)):
                    out[a, b, c, d] = C6[I, K]
    return out


def christoffel_inverse(C4, n):
    """``Gamma^{-1}`` (1/GPa) of the Christoffel matrix ``Gamma_ik = C_ijkl n_j n_l`` for unit directions ``n`` (..., 3).

    numpy in, numpy out; torch tensors in, torch out (``C4`` and ``n`` the same kind).
    """
    try:
        import torch
    except ImportError:                      # pragma: no cover
        torch = None
    if torch is not None and isinstance(n, torch.Tensor):
        return torch.linalg.inv(torch.einsum("ijkl,...j,...l->...ik", C4, n, n))
    import numpy as np

    return np.linalg.inv(np.einsum("ijkl,...j,...l->...ik", np.asarray(C4), np.asarray(n), np.asarray(n)))


def debye_cutoff_per_nm(unit_cell_volume_A3: float, n_lattice_points: int, cutoff: float = 1.0) -> float:
    """Radius (rad/nm) of the sphere with the volume of one Brillouin zone, times ``cutoff``.

    ``(6 pi^2 Z / V_c)^(1/3)`` with ``Z`` lattice points per (conventional) cell: 1 for P, 2 for I, A, B, C, 4 for F, 3 for an
    R lattice on hexagonal axes.
    """
    return float(cutoff) * (6.0 * math.pi ** 2 * int(n_lattice_points) / (float(unit_cell_volume_A3) * 1e-3)) ** (1.0 / 3.0)


def tds_amplitude(temperature_K: float, q_cut_per_nm: float, scale: float = 1.0) -> float:
    """``k_B T 4 pi q_cut / (2 pi)^3`` (GPa nm^2): the weight of one ``q`` draw is this times ``Q . Gamma^{-1} . Q``
    (``Q`` in rad/nm, ``Gamma^{-1}`` in 1/GPa), in units of the node's ``|F|^2``."""
    return KB_GPA_NM3_PER_K * float(temperature_K) * float(scale) * 4.0 * math.pi * float(q_cut_per_nm) / (2.0 * math.pi) ** 3


def isotropic_b_from_elastic_A2(C4, temperature_K: float, q_cut_per_nm: float, n_dir: int = 4000) -> float:
    """Isotropic Debye-Waller ``B = 8 pi^2 <u_x^2>`` (Angstrom^2) implied by the same constants, temperature and cutoff.

    ``<u_i u_k> = k_B T q_cut / (2 pi)^3 int dOmega Gamma^{-1}_{ik}``, averaged over directions on a Fibonacci sphere, with
    ``trace / 3`` for the one-dimensional mean square displacement. This is the B at which the TDS and the Bragg weight
    (``e^{-2M}``) are mutually consistent; compare it with the structure's ``B_iso``.
    """
    import numpy as np

    k = np.arange(n_dir) + 0.5
    z = 1.0 - 2.0 * k / n_dir
    phi = math.pi * (1.0 + math.sqrt(5.0)) * k
    r = np.sqrt(1.0 - z * z)
    n = np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)
    gi = christoffel_inverse(np.asarray(C4), n)
    trace3 = float(np.einsum("nii->n", gi).mean()) / 3.0
    u2_nm2 = KB_GPA_NM3_PER_K * float(temperature_K) * float(q_cut_per_nm) / (2 * math.pi) ** 3 * 4.0 * math.pi * trace3
    return 8.0 * math.pi ** 2 * u2_nm2 * 100.0
