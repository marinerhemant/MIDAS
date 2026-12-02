"""Primary extinction, refraction, and the kinematical-validity boundary.

Scalar corrections that bound where kinematical diffraction stops being valid.
Shared here because none of it is technique-specific: DFXM, DCT, topotomography,
pink-beam and any other near-perfect-crystal work face the same question, and it
is X-ray physics of ``|F|``, the unit cell, the wavelength and ``theta`` -- which
is what this package is for.

**This is not dynamical diffraction theory.** It is a set of scalar corrections
*to* a kinematical calculation. It does not model Pendelloesung fringes, Borrmann
anomalous transmission, the Laue/Bragg asymmetry, or the redistribution of
intensity within a reflection. Takagi-Taupin is the honest treatment for a
near-perfect crystal and is deliberately out of scope. Treat ``t/Lambda >~ 0.5``
as "kinematical results are quantitatively wrong here" (for a perfect slab the 10 % loss is already at
``t/Lambda = 0.1785``), not as "apply the factor and proceed".

What the three pieces are for
-----------------------------
* :func:`extinction_length_um` -- ``Lambda``, the length scale. A path much
  shorter than it is kinematical; much longer is dynamical.
* :func:`laue_extinction_factor` -- the EXACT angle-integrated factor of a perfect
  crystal slab, symmetric Laue, ``(1/2A) int_0^{2A} J0``, ``A = pi t / Lambda``;
  :func:`laue_kinematical_path_limit_um` is its validity bound (10 % at
  ``0.1785 Lambda``). Multiplies a kinematical intensity.
* :func:`primary_extinction_factor` -- ``y = tanh(x)/x`` with ``x = t/Lambda``.
  **Not** the perfect-crystal Laue factor: at the same ``t/Lambda`` it loses ``pi^2``
  less intensity for small ``t/Lambda`` (see its docstring). Kept for models that
  supply their own ``x``.
* :func:`refraction_shift_deg` -- the constant angular offset between the
  dynamical and kinematical Bragg conditions.

How these actually bite a field measurement (measured, midas-dfxm)
-------------------------------------------------------------------
A DFXM study decomposed the effect on a recovered deformation field, and the
result generalises to any centroid-based technique:

1. **Extinction is centroid-preserving.** It reshapes a rocking curve
   symmetrically about its centre, so even a spatially *varying* extinction
   strength leaves the recovered ``dQ`` -- and hence ``F`` -- unbiased. An
   attenuation is not a bias.
2. **Refraction is a gauge.** ``Delta_theta = |chi_0| / sin(2 theta)`` is constant
   for a fixed reflection and energy, so it shifts every voxel alike and is
   absorbed into the reference lattice. The *relative* field is unbiased.
3. **Only the spatially varying residual biases the field**, and it does so
   roughly 0.43:1 (a varying centroid shift of X is recovered as ~0.43 X of
   spurious strain). Bounding *that* needs Takagi-Taupin; bounding its
   consequence does not.

So for centroid/position observables the first two terms are benign, which is
worth knowing before anyone spends effort correcting them.

Units: micrometers for lengths, Angstrom for wavelength and cell dimensions,
degrees for angles. Torch is optional -- pass tensors and the torch path is used
(differentiable); pass floats and it stays in plain Python.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    import torch

__all__ = [
    "CLASSICAL_ELECTRON_RADIUS_A",
    "extinction_length_um",
    "kinematical_path_limit_um",
    "laue_extinction_factor",
    "laue_extinction_factor_closed_form",
    "laue_kinematical_path_limit_um",
    "mosaic_extinction_factor",
    "primary_extinction_factor",
    "refraction_shift_deg",
    "susceptibility_chi0",
    "white_beam_extinction_factor",
    "white_beam_extinction_factor_torch",
]

#: Classical electron radius in Angstrom (2.8179403262 fm).
CLASSICAL_ELECTRON_RADIUS_A = 2.8179403262e-5

_A_PER_UM = 1.0e4


def _is_torch(x) -> bool:
    try:
        import torch
        return isinstance(x, torch.Tensor)
    except ImportError:
        return False


def extinction_length_um(
    structure_factor_mag,
    *,
    unit_cell_volume_A3,
    wavelength_A,
    theta_deg,
    polarization_factor: float = 1.0,
):
    """Extinction (Pendelloesung) length ``Lambda``, in **micrometers**.

    ``Lambda = pi V cos(theta) / (r_e lambda |F| C)``

    ``|F|`` is the structure-factor modulus in electrons per unit cell -- the same
    quantity :func:`midas_hkls.structure_factors` returns (take ``abs``). ``V`` is
    the cell volume in Angstrom^3 (``Lattice.volume``), ``lambda`` in Angstrom.
    ``C`` is the polarization factor: 1 for sigma, ``cos(2 theta)`` for pi.

    Differentiable in every argument passed as a torch tensor.

    Raises
    ------
    ValueError
        If ``|F| = 0``. A forbidden reflection does not diffract, so it has no
        extinction length; returning ``inf`` would let a meaningless number flow
        downstream.
    """
    use_torch = any(_is_torch(v) for v in
                    (structure_factor_mag, unit_cell_volume_A3, wavelength_A,
                     theta_deg, polarization_factor))
    if use_torch:
        import torch
        F = structure_factor_mag if _is_torch(structure_factor_mag) else \
            torch.as_tensor(structure_factor_mag, dtype=torch.float64)
        if not torch.is_floating_point(F):
            F = F.to(torch.float64)
        kw = dict(dtype=F.dtype, device=F.device)
        V = torch.as_tensor(unit_cell_volume_A3, **kw)
        lam = torch.as_tensor(wavelength_A, **kw)
        th = torch.deg2rad(torch.as_tensor(theta_deg, **kw))
        C = torch.as_tensor(polarization_factor, **kw)
        denom = CLASSICAL_ELECTRON_RADIUS_A * lam * torch.abs(F) * C
        if bool((denom.detach() <= 0).any()):
            raise ValueError(
                "extinction length is undefined for |F| = 0: a forbidden "
                "reflection does not diffract, so it has no extinction length"
            )
        return (math.pi * V * torch.cos(th) / denom) / _A_PER_UM

    denom = (CLASSICAL_ELECTRON_RADIUS_A * float(wavelength_A)
             * abs(float(structure_factor_mag)) * float(polarization_factor))
    if denom <= 0.0:
        raise ValueError(
            "extinction length is undefined for |F| = 0: a forbidden reflection "
            "does not diffract, so it has no extinction length"
        )
    return (math.pi * float(unit_cell_volume_A3)
            * math.cos(math.radians(float(theta_deg))) / denom) / _A_PER_UM


def primary_extinction_factor(path_um, extinction_length_um):
    """Primary extinction factor ``y = tanh(x)/x`` with ``x = path / Lambda``.

    .. warning::
       With ``Lambda`` from :func:`extinction_length_um` (the Pendelloesung period) this is **not** the angle-integrated
       reflectivity of a perfect crystal slab in the Laue case. That is :func:`laue_extinction_factor`, with
       ``A = pi path / Lambda``. At the same ``path / Lambda`` the tanh form loses ``pi^2`` less intensity for small
       ``path / Lambda`` (0.84 % against 8.0 % at 0.159, 3.2 % against 28.7 % at 0.318; PREREGISTER A21 and
       ``midas_sx/validation/extinction_convention_check.py``). Use this function only for a model whose own ``x`` you
       supply (a Darwin mosaic block, where ``x`` is quadratic in ``|F|``), never as the perfect-crystal Laue factor.

    Multiplies a kinematical intensity. ``y -> 1`` as ``x -> 0`` (kinematical) and
    ``y -> 1/x`` for a thick perfect crystal (dynamical saturation: it cannot
    reflect more than the Darwin width allows).

    The ``x -> 0`` limit is evaluated by series, not as ``0/0``, so the value is
    exactly 1 and the gradient is finite at the origin.
    """
    if _is_torch(path_um) or _is_torch(extinction_length_um):
        import torch
        t = path_um if _is_torch(path_um) else torch.as_tensor(path_um, dtype=torch.float64)
        if not torch.is_floating_point(t):
            t = t.to(torch.float64)
        L = (extinction_length_um if _is_torch(extinction_length_um)
             else torch.as_tensor(extinction_length_um, dtype=t.dtype, device=t.device))
        L = L.to(dtype=t.dtype, device=t.device)
        x = t / L
        small = torch.abs(x) < 1e-6
        safe = torch.where(small, torch.ones_like(x), x)
        return torch.where(small, 1.0 - x ** 2 / 3.0, torch.tanh(safe) / safe)

    x = float(path_um) / float(extinction_length_um)
    if abs(x) < 1e-6:
        return 1.0 - x * x / 3.0
    return math.tanh(x) / x


def kinematical_path_limit_um(extinction_length_um, *, tolerance: float = 0.1):
    """Longest path for which the **tanh** model (:func:`primary_extinction_factor`) costs less than ``tolerance``.

    For a perfect crystal slab in the Laue case use :func:`laue_kinematical_path_limit_um`: its 10 % bound is
    ``0.1785 Lambda``, a factor 3.3 below the 0.5838 Lambda given here.

    Solves ``1 - y(x) = tolerance`` **exactly**, by bisection on the strictly
    decreasing ``y``, and returns ``x * Lambda``. For a 10% tolerance
    ``x = 0.5838``, i.e. a path of a bit over half an extinction length.

    The small-``x`` expansion ``y ~ 1 - x^2/3`` (giving ``x = sqrt(3 tol)``) is
    tempting but is 6% optimistic at ``tol = 0.1`` and 20% at ``tol = 0.2`` -- a
    validity boundary that is itself 20% wrong is not a validity boundary.
    """
    if not 0.0 < tolerance < 1.0:
        raise ValueError("tolerance must be in (0, 1)")
    target = 1.0 - tolerance
    lo, hi = 1e-12, 1.0e3
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if math.tanh(mid) / mid > target:
            lo = mid
        else:
            hi = mid
    x = 0.5 * (lo + hi)
    if _is_torch(extinction_length_um):
        return extinction_length_um * x
    return float(extinction_length_um) * x


_J0_FN = None


def _torch_j0():
    """``torch.special.bessel_j0`` is neither differentiable nor accurate (3.8e-7 near x = 5), so J0 goes through scipy with the
    analytic derivative -J1 (differentiable once, which is all the fits need)."""
    global _J0_FN
    if _J0_FN is not None:
        return _J0_FN
    import torch
    from scipy.special import j0, j1

    class _J0(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            ctx.save_for_backward(x)
            return torch.as_tensor(j0(x.detach().cpu().numpy()), dtype=x.dtype, device=x.device)

        @staticmethod
        def backward(ctx, g):
            (x,) = ctx.saved_tensors
            return g * torch.as_tensor(-j1(x.detach().cpu().numpy()), dtype=x.dtype, device=x.device)

    _J0_FN = _J0.apply
    return _J0_FN


def _gl_nodes(n_per_panel: int = 16):
    import numpy as np
    x, w = np.polynomial.legendre.leggauss(n_per_panel)
    return 0.5 * (x + 1.0), 0.5 * w                      # nodes / weights on [0, 1]


def laue_extinction_factor(path_um, extinction_length_um):
    """Exact angle-integrated primary-extinction factor of a perfect crystal slab, symmetric Laue, no absorption.

    ``R(A) = (1/2A) int_0^{2A} J0(u) du = int_0^1 J0(2 A s) ds`` with ``A = pi * path / Lambda`` and ``Lambda`` the
    Pendelloesung length of :func:`extinction_length_um`. It equals the integral over the deviation parameter ``y`` of the
    Takagi-Taupin intensity ``sin^2(A sqrt(1+y^2)) / (1+y^2)`` divided by its kinematic limit ``pi A`` (checked against that
    integral and against ``midas_dfxm.takagi_taupin`` in the tests and in ``midas_sx/validation``). Multiplies a kinematical
    integrated intensity. ``R -> 1 - A^2/3`` for small ``A`` and ``-> 1/(2A)`` (oscillating) for large ``A``.

    NOT the same function as :func:`primary_extinction_factor`: that one has ``tanh(x)/x`` with ``x = path/Lambda``, whose
    small-x loss is ``pi^2`` smaller than this one at the same ``path / Lambda``. Use this when ``Lambda`` is the Pendelloesung
    length and the crystal is a perfect block of thickness ``path``.

    Differentiable in both arguments for torch tensors (fixed Gauss-Legendre panels, 16 nodes per half period of the
    integrand). ``path_um = 0`` gives exactly 1 with a finite gradient. J0 comes from scipy in both paths
    (torch's own ``bessel_j0`` is not differentiable and is off by 4e-7 near x = 5), with -J1 as the backward.
    """
    import numpy as np
    n_per = 16
    s0, w0 = _gl_nodes(n_per)
    if _is_torch(path_um) or _is_torch(extinction_length_um):
        import torch
        t = path_um if _is_torch(path_um) else torch.as_tensor(path_um, dtype=torch.float64)
        if not torch.is_floating_point(t):
            t = t.to(torch.float64)
        L = (extinction_length_um if _is_torch(extinction_length_um)
             else torch.as_tensor(extinction_length_um, dtype=t.dtype, device=t.device))
        L = L.to(dtype=t.dtype, device=t.device)
        A = torch.broadcast_tensors(math.pi * t / L, t)[0]
        n_pan = max(1, int(math.ceil(float(torch.max(torch.abs(2.0 * A)).detach()) / math.pi))) if A.numel() else 1
        s = torch.as_tensor(np.concatenate([(k + s0) / n_pan for k in range(n_pan)]), dtype=A.dtype, device=A.device)
        w = torch.as_tensor(np.tile(w0 / n_pan, n_pan), dtype=A.dtype, device=A.device)
        flat = A.reshape(-1)
        chunk = max(1, (1 << 22) // len(s))                  # bound the (elements x nodes) intermediate to ~4M doubles
        out = [(_torch_j0()(2.0 * flat[i:i + chunk].unsqueeze(-1) * s) * w).sum(-1) for i in range(0, flat.numel(), chunk)]
        return (torch.cat(out) if out else flat.new_empty(0)).reshape(A.shape)
    from scipy.special import j0
    A = math.pi * np.asarray(path_um, float) / np.asarray(extinction_length_um, float)
    n_pan = max(1, int(math.ceil(float(np.max(np.abs(2.0 * A))) / math.pi)))
    s = np.concatenate([(k + s0) / n_pan for k in range(n_pan)])
    w = np.tile(w0 / n_pan, n_pan)
    out = (j0(2.0 * A[..., None] * s) * w).sum(-1)
    return float(out) if np.ndim(out) == 0 else out


def laue_kinematical_path_limit_um(extinction_length_um, *, tolerance: float = 0.1):
    """Longest path for which the exact Laue extinction (:func:`laue_extinction_factor`) costs less than ``tolerance``.

    Solves ``1 - R(pi t / Lambda) = tolerance`` on the first, monotonic branch of R by bisection. For 10 % this is
    ``t = 0.1785 Lambda`` (the tanh bound of :func:`kinematical_path_limit_um` is 0.5838 Lambda). ``R`` first reaches its
    smallest values only for ``A > 1``, so the first crossing is unique; tolerances above ~0.5 are refused.
    """
    if not 0.0 < tolerance <= 0.5:
        raise ValueError("tolerance must be in (0, 0.5]")
    lo, hi = 0.0, 1.0                                    # A in [0, 1]: R(1) = 0.7129 > 0.5, monotonic
    if 1.0 - float(laue_extinction_factor(hi / math.pi, 1.0)) < tolerance:
        hi = 2.0                                         # R(2) = 0.2562, still first crossing (R decreasing to 2.4)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if 1.0 - float(laue_extinction_factor(mid / math.pi, 1.0)) < tolerance:
            lo = mid
        else:
            hi = mid
    A = 0.5 * (lo + hi)
    t_over_L = A / math.pi
    if _is_torch(extinction_length_um):
        return extinction_length_um * t_over_L
    return float(extinction_length_um) * t_over_L


def susceptibility_chi0(crystal_t, wavelength_A, *, anomalous: bool = True):
    """Zeroth Fourier coefficient of the electric susceptibility, ``chi_0``.

    ``chi_0 = - r_e lambda^2 F(000) / (pi V)``, complex when ``anomalous=True``
    (``f'`` shifts the real part, ``f''`` the imaginary). Sets the refractive
    decrement and hence :func:`refraction_shift_deg`.

    ``crystal_t`` is a :class:`~midas_hkls.crystal_torch.CrystalTensor`
    (``Crystal.to_torch()``). Requires torch, since it goes through
    :func:`midas_hkls.structure_factors`.
    """
    import torch
    from .lattice_torch import cell_volume
    from .structure_factor import structure_factors

    F000 = structure_factors(crystal_t, [(0, 0, 0)], wavelength_A=wavelength_A,
                             anomalous=anomalous)[0]
    V = cell_volume(crystal_t.lattice_params)
    lam = (wavelength_A if _is_torch(wavelength_A)
           else torch.as_tensor(float(wavelength_A), dtype=V.dtype, device=V.device))
    return -CLASSICAL_ELECTRON_RADIUS_A * lam ** 2 * F000 / (math.pi * V)


def refraction_shift_deg(chi0, two_theta_deg):
    """Angular offset between the dynamical and kinematical Bragg conditions.

    ``Delta_theta = |chi_0| / sin(2 theta)``, in **degrees**. Typically 0.4-3.6
    mdeg for real DFXM/TT cases.

    It is **constant** for a fixed reflection and energy, so across a field it is
    a gauge: it shifts every voxel by the same amount and is absorbed into the
    reference lattice. The relative deformation field is unbiased by it. Only a
    *spatially varying* dynamical shift produces spurious strain (see the module
    docstring).
    """
    if _is_torch(chi0) or _is_torch(two_theta_deg):
        import torch
        c = chi0 if _is_torch(chi0) else torch.as_tensor(chi0)
        tt = (two_theta_deg if _is_torch(two_theta_deg)
              else torch.as_tensor(float(two_theta_deg), dtype=torch.float64))
        mag = torch.abs(c)
        return torch.rad2deg(mag / torch.sin(torch.deg2rad(tt)))
    return math.degrees(abs(chi0) / math.sin(math.radians(float(two_theta_deg))))


def laue_extinction_factor_closed_form(path_um, extinction_length_um):
    """:func:`laue_extinction_factor` in closed form, numpy only (no quadrature).

    ``R(A) = (1/2A) int_0^{2A} J0 = itj0y0(2A)[0] / (2A)`` with ``A = pi path / Lambda``
    (scipy's ``itj0y0`` is the integral of J0). Agrees with the quadrature function to 1e-12 (see the tests) and costs a
    few hundred ns per element however large ``A`` is, which is what a ray tracer with millions of rays needs. Not
    differentiable: use :func:`laue_extinction_factor` with torch tensors when a gradient is needed.
    """
    import numpy as np
    from scipy.special import itj0y0

    A = math.pi * np.asarray(path_um, dtype=np.float64) / np.asarray(extinction_length_um, dtype=np.float64)
    x = 2.0 * A
    out = np.ones(np.broadcast(x).shape, dtype=np.float64)
    big = np.abs(x) > 1e-8
    out[big] = itj0y0(x[big])[0] / x[big]
    return float(out) if out.ndim == 0 else out


_MOSAIC_TABLES: dict = {}
_MOSAIC_LOG10_MIN, _MOSAIC_LOG10_MAX, _MOSAIC_N = -9.0, 9.0, 4001


def _darwin_fraction(geometry: str, sigma_t):
    """Fraction of the beam diffracted by a mosaic slab, Darwin energy transfer, for ``sigma T``
    (reflectivity per unit path times path)."""
    import numpy as np

    if geometry == "laue":
        return -0.5 * np.expm1(-2.0 * sigma_t)
    return sigma_t / (1.0 + sigma_t)


def mosaic_extinction_factor(x, geometry: str = "laue"):
    """Secondary-extinction factor of a Gaussian mosaic crystal, ``y_s(x)``.

    A beam of fixed wavelength meets, at each deflection ``D`` from the Bragg condition, the blocks whose orientation puts them
    on it: reflectivity per unit path ``sigma(D) = Q W(D)`` with ``W`` the Gaussian of the block orientations (standard
    deviation ``eta``) and ``Q = r_e^2 lambda^3 |F|^2 C^2 / (V^2 sin 2 theta)`` (the kinematical integrated reflectivity per
    unit path). The Darwin energy-transfer equations over a path ``T`` give a diffracted fraction ``f(sigma T)``:
    ``(1 - exp(-2 sigma T)) / 2`` for a symmetric Laue slab, ``sigma T / (1 + sigma T)`` for a symmetric Bragg slab. The
    factor multiplying the kinematical integrated intensity is

        y_s(x) = (1 / (x sqrt(2 pi))) int du f(x exp(-u^2 / 2)),      x = Q T / (sqrt(2 pi) eta).

    ``y_s -> 1`` for ``x -> 0`` (loss ``x / sqrt(2)``) and ``-> 0`` for large ``x``. Integrating over the deflection at fixed
    wavelength is, for white radiation at fixed direction, the integral over wavelength with the Jacobian ``lambda cot theta``
    already in the kinematical white-beam intensity, so the same factor applies to a polychromatic ray (the ``Q`` here is
    for the ray's own wavelength). Limits: two-beam, symmetric geometry, Gaussian mosaic, one mean path, no absorption inside
    the equations (apply it separately), no multiple diffraction. Tabulated on a log grid (1e-9 to 1e9) and interpolated
    (relative error about 1e-5, tested against the ODEs to 2e-5); numpy only.
    """
    import numpy as np

    if geometry not in ("laue", "bragg"):
        raise ValueError("geometry must be 'laue' or 'bragg'")
    if geometry not in _MOSAIC_TABLES:
        trapz = getattr(np, "trapezoid", None) or np.trapz
        logx = np.linspace(_MOSAIC_LOG10_MIN, _MOSAIC_LOG10_MAX, _MOSAIC_N)
        u = np.arange(-14.0, 14.0 + 1e-9, 0.004)
        g = np.exp(-0.5 * u * u)
        y = np.empty_like(logx)
        for lo in range(0, len(logx), 200):
            xs = 10.0 ** logx[lo:lo + 200, None]
            y[lo:lo + 200] = trapz(_darwin_fraction(geometry, xs * g[None, :]), u, axis=1) / (
                xs[:, 0] * math.sqrt(2.0 * math.pi))
        _MOSAIC_TABLES[geometry] = (logx, y)
    logx, y = _MOSAIC_TABLES[geometry]
    xa = np.asarray(x, dtype=np.float64)
    out = np.empty(xa.shape, dtype=np.float64)
    small = xa < 10.0 ** _MOSAIC_LOG10_MIN
    out[small] = 1.0 - xa[small] / math.sqrt(2.0)
    big = ~small
    out[big] = np.interp(np.log10(np.minimum(xa[big], 10.0 ** _MOSAIC_LOG10_MAX)), logx, y)
    return float(out) if out.ndim == 0 else out


def white_beam_extinction_factor(
    structure_factor_sq,
    *,
    unit_cell_volume_A3,
    wavelength_A,
    theta_deg,
    sigma_share=0.5,
    pi_share=0.5,
    block_um=None,
    mosaic_sigma_rad=None,
    path_um=None,
    geometry: str = "laue",
):
    """Extinction factor of reflections in a crystal of perfect blocks and/or a mosaic (numpy arrays or scalars).

    Primary: blocks of thickness ``block_um`` give :func:`laue_extinction_factor_closed_form` with the Pendelloesung length
    of each reflection. Secondary: a Gaussian mosaic of standard deviation ``mosaic_sigma_rad`` and mean path ``path_um``
    gives :func:`mosaic_extinction_factor` with ``Q`` multiplied by the primary factor when blocks are also given
    (the Becker-Coppens construction). The two polarisation states are separate (``C = 1`` for sigma, ``|cos 2 theta|`` for
    pi) and averaged with the weights ``sigma_share`` and ``pi_share * cos^2(2 theta)``, the shares of the incident intensity
    scattered into each state (``sigma_share + pi_share = 1``; 0.5 each for an unpolarised beam).

    ``structure_factor_sq`` is ``|F|^2`` in electrons^2 per cell (anomalous terms and Debye-Waller factor included),
    ``wavelength_A`` in Angstrom, ``theta_deg`` the Bragg angle. Returns the multiplier of the kinematical intensity (1 = no
    loss). Needs at least one of ``block_um`` and ``mosaic_sigma_rad`` with ``path_um``.
    """
    import numpy as np

    if block_um is None and mosaic_sigma_rad is None:
        raise ValueError("give block_um (primary) and/or mosaic_sigma_rad with path_um (secondary)")
    if (mosaic_sigma_rad is None) != (path_um is None):
        raise ValueError("mosaic_sigma_rad and path_um go together")
    F2, lam, th = (np.asarray(v, dtype=np.float64) for v in (structure_factor_sq, wavelength_A, theta_deg))
    th_r = np.deg2rad(th)
    c2 = np.abs(np.cos(2.0 * th_r))
    F = np.sqrt(np.maximum(F2, 1e-24))
    V = float(unit_cell_volume_A3)

    def state(C):
        C = np.maximum(C, 1e-9)
        yp = np.ones(np.broadcast(F2, lam, th).shape)
        if block_um is not None:
            # the array form of extinction_length_um (which takes scalars or torch tensors)
            Lam = math.pi * V * np.cos(th_r) / (CLASSICAL_ELECTRON_RADIUS_A * lam * F * C) / _A_PER_UM
            yp = laue_extinction_factor_closed_form(float(block_um), Lam)
        y = yp
        if mosaic_sigma_rad is not None:
            q = (CLASSICAL_ELECTRON_RADIUS_A ** 2 * lam ** 3 * F2 * C ** 2
                 / (V ** 2 * np.maximum(np.sin(2.0 * th_r), 1e-9)))          # 1 / Angstrom
            x = q * yp * (float(path_um) * _A_PER_UM) / (math.sqrt(2.0 * math.pi) * float(mosaic_sigma_rad))
            y = yp * mosaic_extinction_factor(x, geometry)
        return y

    w_sig = np.asarray(sigma_share, dtype=np.float64)
    w_pi = np.asarray(pi_share, dtype=np.float64) * c2 ** 2
    tot = np.maximum(w_sig + w_pi, 1e-300)
    out = (w_sig * state(np.ones_like(c2)) + w_pi * state(c2)) / tot
    return float(out) if np.ndim(out) == 0 else out


_TORCH_TABLES: dict = {}
_BLOCK_A_MAX, _BLOCK_STEP = 400.0, 0.001


def _torch_tables(device):
    """``R(A)`` on a linear grid and ``y_s`` on the log grid, built once per device from the numpy functions."""
    import numpy as np
    import torch

    key = str(device)
    if key not in _TORCH_TABLES:
        A = np.arange(0.0, _BLOCK_A_MAX + _BLOCK_STEP, _BLOCK_STEP)
        R = laue_extinction_factor_closed_form(A / math.pi, 1.0)
        logx = np.linspace(_MOSAIC_LOG10_MIN, _MOSAIC_LOG10_MAX, _MOSAIC_N)
        ys = [mosaic_extinction_factor(10.0 ** logx, g) for g in ("laue", "bragg")]
        _TORCH_TABLES[key] = (torch.as_tensor(R, dtype=torch.float64, device=device),
                              torch.as_tensor(np.stack(ys), dtype=torch.float64, device=device))
    return _TORCH_TABLES[key]


def white_beam_extinction_factor_torch(structure_factor_sq, *, unit_cell_volume_A3, wavelength_A, theta_rad,
                                       sigma_share, pi_share, block_um, mosaic_sigma_rad, path_um, bragg):
    """:func:`white_beam_extinction_factor` for torch tensors, with every setting per element (for batched ray tracers).

    ``block_um`` and ``mosaic_sigma_rad`` are tensors (or scalars) where a value ``<= 0`` means "no primary" or "no
    secondary" extinction for that element; ``path_um`` is read only where there is a mosaic, ``bragg`` (bool) selects the
    slab geometry per element. The block factor comes from a table of :func:`laue_extinction_factor_closed_form` (step
    0.001 in ``A = pi t / Lambda`` up to 400, ``1/(2A)`` beyond, where the true value still oscillates by a few per cent
    around it); the mosaic factor from the table of :func:`mosaic_extinction_factor`. Agrees with the numpy function to
    1e-6 below ``A = 400`` (tested). Runs on the tensors' device.
    """
    import torch

    F2 = structure_factor_sq.to(torch.float64)
    dev = F2.device
    R_tab, y_tab = _torch_tables(dev)

    def ten(v, dtype=torch.float64):
        return torch.broadcast_to(torch.as_tensor(v, dtype=dtype, device=dev), F2.shape)

    lam, th = ten(wavelength_A), ten(theta_rad)
    block, eta, path = ten(block_um), ten(mosaic_sigma_rad), ten(path_um)
    kind = ten(bragg, torch.long)
    V = float(unit_cell_volume_A3)
    c2 = torch.cos(2.0 * th).abs()
    F = torch.sqrt(F2.clamp_min(1e-24))
    has_block, has_mosaic = block > 0, eta > 0

    def state(C):
        C = C.clamp_min(1e-9)
        Lam = math.pi * V * torch.cos(th) / (CLASSICAL_ELECTRON_RADIUS_A * lam * F * C) / _A_PER_UM
        A = math.pi * block.clamp_min(0.0) / Lam
        u = (A / _BLOCK_STEP).clamp(max=R_tab.numel() - 1.000001)
        i = u.floor().long()
        yp = R_tab[i] * (1 - (u - i)) + R_tab[i + 1] * (u - i)
        yp = torch.where(A > _BLOCK_A_MAX, 0.5 / A.clamp_min(1.0), yp)
        yp = torch.where(has_block, yp, torch.ones_like(yp))
        q = (CLASSICAL_ELECTRON_RADIUS_A ** 2 * lam ** 3 * F2 * C ** 2
             / (V ** 2 * torch.sin(2.0 * th).clamp_min(1e-9)))
        x = q * yp * path * _A_PER_UM / (math.sqrt(2.0 * math.pi) * eta.clamp_min(1e-30))
        x = torch.where(has_mosaic, x, torch.zeros_like(x))
        lx = torch.log10(x.clamp(10.0 ** _MOSAIC_LOG10_MIN, 10.0 ** _MOSAIC_LOG10_MAX))
        v = ((lx - _MOSAIC_LOG10_MIN) / (_MOSAIC_LOG10_MAX - _MOSAIC_LOG10_MIN) * (_MOSAIC_N - 1)).clamp(
            0.0, _MOSAIC_N - 1.000001)
        j = v.floor().long()
        ys = y_tab[kind, j] * (1 - (v - j)) + y_tab[kind, j + 1] * (v - j)
        ys = torch.where(x < 10.0 ** _MOSAIC_LOG10_MIN, 1.0 - x / math.sqrt(2.0), ys)
        return yp * torch.where(has_mosaic, ys, torch.ones_like(ys))

    w_sig = ten(sigma_share)
    w_pi = ten(pi_share) * c2 ** 2
    return (w_sig * state(torch.ones_like(c2)) + w_pi * state(c2)) / (w_sig + w_pi).clamp_min(1e-300)
