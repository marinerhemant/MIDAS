"""Detector / sample / beam geometry for midas_defect.

Owns:
  * `Geometry` — small dataclass that captures the subset of MIDAS paramstest
    fields needed for sparse-voxel reciprocal-space work.
  * `Geometry.from_paramstest(path)` — parser for FF paramstest /
    parameters_final.txt files.
  * `demk_default_geometry()` — factory pre-populated with the Demk Sep-2025
    calibration (Lsd=652.7 mm, BC=(698.42, 813.68), λ=0.172979 Å, px=172 µm).
  * `Geometry.as_hedm_geometry()` — convert to `midas_diffract.HEDMGeometry`
    for the q→pixel forward direction.
  * Differentiable forward transforms (built on the canonical MIDAS conventions):
      `pixel_to_qlab(rows, cols, geom, *, device, dtype)`     — pixel → lab q
      `qlab_to_qsample(qlab, omega_rad)`                       — R_z(-ω)
      `qsample_to_qlab(qsample, omega_rad)`                    — R_z(+ω)

Units:
  * Lsd, px  — micrometers (matches MIDAS C and `midas_diffract.HEDMGeometry`)
  * |q|      — 1/Å
  * ω        — radians inside the math, degrees on the dataclass for human-readability

Differentiability:
  * All transforms are torch ops on tensors; (Lsd, BCy, BCz, px, λ) are kept
    as torch scalars so geometry can be jointly refined with downstream
    parameters by P6/P7.
  * Tilt + wedge are torch-native too; we keep them off the default path
    (Demk calibration has tx=0, tz~0.5°, ty~-0.2°, Wedge=0) but the same
    code path supports nonzero tilts.

Convention (matches MIDAS FF, ImTransOpt=0):
  * Lab frame: X = beam direction (+downstream), Y = horizontal, Z = vertical (up).
  * Detector pixel (row=Z-pixel, col=Y-pixel). BCy is the horizontal beam
    centre (column), BCz the vertical (row).
  * Lab coordinates of a pixel (no tilt):
      x_lab = Lsd
      y_lab = -(col - BCy) * px
      z_lab =  (row - BCz) * px     # larger row index -> +z
    (Sign checked against the code 2026-09-10: a pixel 100 rows past BCz gives
    q_z > 0. This line used to read (BCz - row); rebuilding q from that moves
    the demk 9R ladder axis 47.9 deg off the grain-derived Sigma3 <111>.)
  * ω-rotation axis = lab +Z (vertical rotation stage); sample frame is the
    crystal-rest frame. q_sample = R_z(-ω) @ q_lab (matches MIDAS `_spot_to_gv`:
    z-component invariant, x/y mixed). The detector model (tilt + radial
    distortion) is reused from `midas_transforms.apply_tilt_distortion`.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np
import torch

from midas_transforms.device import resolve_device, resolve_dtype


__all__ = [
    "Geometry",
    "demk_default_geometry",
    "pixel_to_qlab",
    "qlab_to_qsample",
    "qsample_to_qlab",
    "detector_angle_maps",
]


# ---------------------------------------------------------------------------
# Geometry dataclass
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Geometry:
    """Subset of FF paramstest fields needed by midas_defect.

    All distances in micrometers, all angles in degrees. Convert to torch
    tensors on demand via the transform helpers below.
    """
    lsd_um: float                     # sample-detector distance, micrometers
    bcy_px: float                     # horizontal beam centre, pixels (column)
    bcz_px: float                     # vertical beam centre, pixels (row)
    px_um: float                      # pixel pitch, micrometers
    wavelength_A: float               # X-ray wavelength, Å
    n_pix_y: int                      # detector horizontal extent, pixels
    n_pix_z: int                      # detector vertical extent, pixels
    omega_first_deg: float            # ω of frame index 0, degrees
    omega_step_deg: float             # ω step between frames, degrees
    n_frames: int                     # frames per sweep
    tx_deg: float = 0.0               # detector tilt about lab X (deg)
    ty_deg: float = 0.0               # detector tilt about lab Y (deg)
    tz_deg: float = 0.0               # detector tilt about lab Z (deg)
    wedge_deg: float = 0.0            # ω-axis non-orthogonality (deg)
    # MIDAS lens-distortion model, p0..p14 (the full 15-coefficient set consumed
    # by `midas_transforms.apply_tilt_distortion` → `pixel_to_REta_torch`), and
    # the normalization radius RhoD (µm). All-zero p_coeffs ⇒ no distortion.
    # Older calibrations populate only p0..p3 and leave p4..p14 zero.
    p_coeffs: tuple = (0.0,) * 15
    rho_d_um: float = 200000.0
    label: str = ""                   # free-form label for logging

    # ------------------------- factories -----------------------------------
    @classmethod
    def from_paramstest(cls, path: Union[str, Path]) -> "Geometry":
        """Parse a MIDAS-format paramstest.txt or parameters_final.txt.

        Recognized keys (case-sensitive, MIDAS convention):
            Lsd, BC, ty, tz, tx, Wedge, Wavelength, px, NrPixelsY, NrPixelsZ,
            numPxY, numPxZ, OmegaFirstFile, OmegaStart, OmegaStep, NrFilesPerSweep,
            EndNr, StartNr, p0..p14, RhoD.
        Unknown keys are silently ignored. Missing required keys raise.

        The distortion model is read in full (p0..p14). Reading only p0..p3 —
        as this parser did before 2026-07-30 — silently drops the higher-order
        terms of any modern calibration, which shifts predicted spot positions
        without any error being raised.
        """
        path = Path(path)
        fields_: dict[str, list[str]] = {}
        for raw in path.read_text().splitlines():
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.split()
            key, vals = parts[0], parts[1:]
            fields_[key] = vals

        def _get(*names: str) -> Optional[list[str]]:
            for n in names:
                if n in fields_:
                    return fields_[n]
            return None

        def _f(name: str) -> float:
            vals = _get(name)
            if vals is None:
                raise ValueError(f"required key '{name}' missing in {path}")
            return float(vals[0])

        def _opt_f(name: str, default: float) -> float:
            vals = _get(name)
            return float(vals[0]) if vals else default

        bc = _get("BC")
        if bc is None or len(bc) < 2:
            raise ValueError(f"required 'BC <y> <z>' missing or malformed in {path}")
        bcy_px = float(bc[0])
        bcz_px = float(bc[1])

        # n-pixels: accept either MIDAS-old (numPxY/numPxZ) or NF (NrPixelsY/Z)
        npy_vals = _get("NrPixelsY", "numPxY")
        npz_vals = _get("NrPixelsZ", "numPxZ")
        if npy_vals is None or npz_vals is None:
            raise ValueError(
                f"detector pixel dims (NrPixelsY/Z or numPxY/Z) missing in {path}"
            )
        n_pix_y = int(npy_vals[0])
        n_pix_z = int(npz_vals[0])

        # ω fields are sometimes absent in pure-calibration files; default sensibly.
        om_first = _opt_f("OmegaFirstFile", _opt_f("OmegaStart", -180.0))
        om_step  = _opt_f("OmegaStep",  0.25)
        nfr_vals = _get("NrFilesPerSweep", "EndNr")
        n_frames = int(nfr_vals[0]) if nfr_vals else int(round(360.0 / abs(om_step)))

        # Lens distortion: the full MIDAS p0..p14 set (+ RhoD); absent ⇒ no
        # distortion. Older paramstest files carry only p0..p3, which parse to
        # the same tuple with p4..p14 = 0, so this is backwards-compatible.
        p_coeffs = tuple(_opt_f(f"p{i}", 0.0) for i in range(15))
        rho_d_um = _opt_f("RhoD", 200000.0)

        return cls(
            lsd_um=_f("Lsd"),
            bcy_px=bcy_px,
            bcz_px=bcz_px,
            px_um=_f("px"),
            wavelength_A=_f("Wavelength"),
            n_pix_y=n_pix_y,
            n_pix_z=n_pix_z,
            omega_first_deg=om_first,
            omega_step_deg=om_step,
            n_frames=n_frames,
            tx_deg=_opt_f("tx", 0.0),
            ty_deg=_opt_f("ty", 0.0),
            tz_deg=_opt_f("tz", 0.0),
            wedge_deg=_opt_f("Wedge", 0.0),
            p_coeffs=p_coeffs,
            rho_d_um=rho_d_um,
            label=str(path),
        )

    # ------------------------- interop -------------------------------------
    def as_hedm_geometry(self):
        """Return a `midas_diffract.HEDMGeometry` carrying the same fields.

        Use this when handing the geometry to the upstream HEDM forward
        model (e.g., for predicted-spot computations in P2/P6).
        """
        from midas_diffract.forward import HEDMGeometry
        return HEDMGeometry(
            Lsd=self.lsd_um,
            y_BC=self.bcy_px,
            z_BC=self.bcz_px,
            px=self.px_um,
            omega_start=self.omega_first_deg,
            omega_step=self.omega_step_deg,
            n_frames=self.n_frames,
            n_pixels_y=self.n_pix_y,
            n_pixels_z=self.n_pix_z,
            min_eta=6.0,                 # MIDAS default (tunable later)
            wavelength=self.wavelength_A,
            tx=self.tx_deg,
            ty=self.ty_deg,
            tz=self.tz_deg,
            wedge=self.wedge_deg,
        )

    def omega_of_frame(self, frame_idx: "int | torch.Tensor"):
        """Map a 0-based frame index to ω in degrees."""
        return self.omega_first_deg + frame_idx * self.omega_step_deg


def demk_default_geometry() -> Geometry:
    """Hard-coded Demk Sep-2025 calibration (from `parameters_final.txt`).

    Use this when the on-disk paramstest is not available (e.g., on the dev
    laptop). On copland prefer ``Geometry.from_paramstest(...)``.
    """
    return Geometry(
        lsd_um=652665.632540605729,
        bcy_px=698.420227947936,
        bcz_px=813.680034653341,
        px_um=172.0,
        wavelength_A=0.172979,
        n_pix_y=1475,
        n_pix_z=1679,
        # validated ω map: ω = 180 − 0.25·frame (start +180, step −0.25 CW)
        omega_first_deg=180.0,
        omega_step_deg=-0.25,
        n_frames=1440,
        tx_deg=0.095682,
        ty_deg=-0.196484201531,
        tz_deg=0.534276032234,
        wedge_deg=0.0,
        p_coeffs=(0.000230, 0.001234, 0.000211, 32.904494) + (0.0,) * 11,
        rho_d_um=219964.42,
        label="demk_default",
    )


# ---------------------------------------------------------------------------
# torch transforms
# ---------------------------------------------------------------------------

def _g_to_tensors(geom: Geometry, *, dtype: torch.dtype, device: torch.device
                  ) -> dict[str, torch.Tensor]:
    """Promote the differentiable geometry scalars to torch tensors."""
    kw = dict(dtype=dtype, device=device)
    return dict(
        lsd  = torch.as_tensor(geom.lsd_um,        **kw),
        bcy  = torch.as_tensor(geom.bcy_px,        **kw),
        bcz  = torch.as_tensor(geom.bcz_px,        **kw),
        px   = torch.as_tensor(geom.px_um,         **kw),
        lamb = torch.as_tensor(geom.wavelength_A,  **kw),
        tx   = torch.as_tensor(geom.tx_deg,        **kw),
        ty   = torch.as_tensor(geom.ty_deg,        **kw),
        tz   = torch.as_tensor(geom.tz_deg,        **kw),
    )


def _rot_x(angle_rad: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(angle_rad), torch.sin(angle_rad)
    zero = torch.zeros_like(angle_rad)
    one = torch.ones_like(angle_rad)
    return torch.stack([
        torch.stack([one,  zero, zero]),
        torch.stack([zero, c,   -s  ]),
        torch.stack([zero, s,    c  ]),
    ])


def _rot_y(angle_rad: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(angle_rad), torch.sin(angle_rad)
    zero = torch.zeros_like(angle_rad)
    one = torch.ones_like(angle_rad)
    return torch.stack([
        torch.stack([ c,  zero, s  ]),
        torch.stack([zero, one, zero]),
        torch.stack([-s,  zero, c  ]),
    ])


def _rot_z(angle_rad: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(angle_rad), torch.sin(angle_rad)
    zero = torch.zeros_like(angle_rad)
    one = torch.ones_like(angle_rad)
    return torch.stack([
        torch.stack([c,  -s,   zero]),
        torch.stack([s,   c,   zero]),
        torch.stack([zero, zero, one]),
    ])


def pixel_to_qlab(
    rows: "torch.Tensor | np.ndarray | Sequence[float]",
    cols: "torch.Tensor | np.ndarray | Sequence[float]",
    geom: Geometry,
    *,
    device: Optional[Union[str, torch.device]] = None,
    dtype: Optional[Union[str, torch.dtype]] = None,
) -> torch.Tensor:
    """Detector pixel (row, col) → lab-frame q-vector (1/Å).

    Returns
    -------
    Tensor of shape `(..., 3)` containing `(qlx, qly, qlz)`.

    Differentiable through every Geometry scalar field (Lsd, BCy, BCz, px,
    λ, tilts). Inputs `rows`/`cols` are NOT differentiable (they're pixel
    indices).
    """
    from midas_transforms.fit_setup.transform import apply_tilt_distortion

    device_ = resolve_device(device)
    dtype_  = resolve_dtype(device_, dtype)
    rows_t = torch.as_tensor(rows, dtype=dtype_, device=device_)   # Z_pix
    cols_t = torch.as_tensor(cols, dtype=dtype_, device=device_)   # Y_pix

    g = _g_to_tensors(geom, dtype=dtype_, device=device_)
    p_coeffs = torch.as_tensor(geom.p_coeffs, dtype=dtype_, device=device_)
    rho_d = torch.as_tensor(geom.rho_d_um, dtype=dtype_, device=device_)

    # MIDAS-canonical detector model: tilt (R_z R_y R_x) + radial distortion,
    # reused from midas_transforms (no re-ported geometry). Returns lab (Y, Z)
    # in microns at the nominal sample-detector distance Lsd.
    Yl, Zl = apply_tilt_distortion(
        cols_t, rows_t, Lsd=g["lsd"], BC_y=g["bcy"], BC_z=g["bcz"],
        tx=g["tx"], ty=g["ty"], tz=g["tz"], p_coeffs=p_coeffs, px=g["px"],
        rho_d=rho_d,
    )
    x_um = g["lsd"].expand_as(Yl) if Yl.ndim > 0 else g["lsd"]
    p_lab = torch.stack([x_um, Yl, Zl], dim=-1)

    # q = (2π/λ) (k_f - k_i), with k_i = +X
    norm = torch.linalg.vector_norm(p_lab, dim=-1, keepdim=True)
    k_f = p_lab / norm
    k_i = torch.zeros_like(k_f)
    k_i[..., 0] = 1.0
    k0 = 2.0 * math.pi / g["lamb"]
    return k0 * (k_f - k_i)


def qlab_to_pixel(
    qlab: "torch.Tensor | np.ndarray",
    geom: Geometry,
    *,
    max_iter: int = 25,
    tol_px: Optional[float] = None,
    device: Optional[Union[str, torch.device]] = None,
    dtype: Optional[Union[str, torch.dtype]] = None,
    on_nonconvergence: str = "raise",
):
    """Lab-frame q-vector (1/Å) → detector pixel ``(rows, cols)``. Inverse of
    :func:`pixel_to_qlab`.

    There is **no analytic inverse**: the forward map applies a tilt
    (``R_z R_y R_x``) and a 15-coefficient radial distortion, and the distortion
    polynomial is not invertible in closed form. This solves it by quasi-Newton
    iteration against the forward map itself, seeded with the exact flat-detector
    inverse and using the flat Jacobian (``dY/dcol = -px``, ``dZ/drow = +px``).

    **Do not substitute the flat inverse.** It is exact only at zero tilt and
    zero distortion. At a tilt of 0.15°/0.37° — an ordinary calibrated value —
    it is already wrong by **1.56 px**, which exceeds a typical indexing
    residual; at 1° it is wrong by 8.3 px.

    Returns ``(rows, cols)`` as tensors, with **NaN** wherever the diffracted ray
    does not go forward (``k_f·x̂ <= 0``) — those reflections cannot land on a
    downstream detector and must not be silently projected to a finite pixel.

    Raises ``RuntimeError`` if the iteration does not reach ``tol_px``. The
    convergence test is the worst residual over the WHOLE batch, so one ray
    that cannot converge (typically a reflection far off the detector, where
    the distortion polynomial is evaluated well outside its calibrated range
    and the iteration diverges) fails the batch.

    ``on_nonconvergence="nan"`` instead treats every ray on its own: each ray
    stops iterating at the first step its own residual is below ``tol_px``
    (later iterations run only on the rays still unconverged), and a ray that
    has not converged after ``max_iter`` steps, or whose residual has gone
    non-finite, comes back as NaN, the same outcome as a backward-going ray.
    Each ray therefore follows exactly the iteration a single-ray call would
    follow, and a batch costs one call instead of one call per ray or a
    bisection over failing sub-batches. The default ``"raise"`` path is
    unchanged.

    ``tol_px`` defaults to what the working dtype can actually deliver:
    ``max(1e-3, 8 * eps * max|coordinate|)``. The previous fixed default of
    1e-5 px was **below float32 resolution** for pixel coordinates of order
    1e3 (relative eps 1.2e-7 x 1000 = 1.2e-4 px), so the iteration plateaued at
    ~9e-5 px -- 0.015 nm, physically meaningless -- and the function raised on
    ordinary input. Pass an explicit value to override; going below the dtype
    floor will simply fail again.
    """
    from midas_transforms.fit_setup.transform import apply_tilt_distortion

    if on_nonconvergence not in ("raise", "nan"):
        raise ValueError(
            f"on_nonconvergence must be 'raise' or 'nan', got {on_nonconvergence!r}")
    device_ = resolve_device(device)
    dtype_ = resolve_dtype(device_, dtype)
    q = torch.as_tensor(qlab, dtype=dtype_, device=device_)
    if q.shape[-1] != 3:
        raise ValueError(f"qlab must have last dimension 3, got {tuple(q.shape)}")

    g = _g_to_tensors(geom, dtype=dtype_, device=device_)
    p_coeffs = torch.as_tensor(geom.p_coeffs, dtype=dtype_, device=device_)
    rho_d = torch.as_tensor(geom.rho_d_um, dtype=dtype_, device=device_)
    px = g["px"]

    if tol_px is None:
        eps = float(torch.finfo(dtype_).eps)
        scale = float(max(geom.n_pix_y, geom.n_pix_z))
        tol_px = max(1e-3, 8.0 * eps * scale)

    # q = k0 (k_f_hat - x_hat)  ->  k_f_hat = q/k0 + x_hat
    k0 = 2.0 * math.pi / g["lamb"]
    kf = q / k0
    kf = kf + torch.tensor([1.0, 0.0, 0.0], dtype=dtype_, device=device_)
    forward = kf[..., 0] > 0
    safe_x = torch.where(forward, kf[..., 0], torch.ones_like(kf[..., 0]))

    scale = g["lsd"] / safe_x
    Y_target = kf[..., 1] * scale
    Z_target = kf[..., 2] * scale

    # exact flat-detector inverse as the seed: Y = -(col-BCy)*px, Z = +(row-BCz)*px
    cols = g["bcy"] - Y_target / px
    rows = g["bcz"] + Z_target / px

    tol_um = tol_px * float(px)
    if on_nonconvergence == "nan":
        return _qlab_to_pixel_per_ray(
            rows, cols, Y_target, Z_target, forward, g, p_coeffs, rho_d, tol_um,
            int(max_iter), apply_tilt_distortion)
    for _ in range(int(max_iter)):
        Yg, Zg = apply_tilt_distortion(
            cols, rows, Lsd=g["lsd"], BC_y=g["bcy"], BC_z=g["bcz"],
            tx=g["tx"], ty=g["ty"], tz=g["tz"], p_coeffs=p_coeffs,
            px=px, rho_d=rho_d,
        )
        dY = Y_target - Yg
        dZ = Z_target - Zg
        worst = torch.maximum(dY.abs().max(), dZ.abs().max())
        if bool(worst < tol_um):
            break
        cols = cols - dY / px
        rows = rows + dZ / px
    else:
        raise RuntimeError(
            f"qlab_to_pixel did not converge to {tol_px} px in {max_iter} "
            f"iterations (worst residual {float(worst)/float(px):.4g} px). "
            "Check the distortion coefficients and rho_d.")

    nan = torch.full_like(rows, float("nan"))
    return torch.where(forward, rows, nan), torch.where(forward, cols, nan)


def _qlab_to_pixel_per_ray(rows0, cols0, Y_target, Z_target, forward, g, p_coeffs, rho_d,
                           tol_um, max_iter, apply_tilt_distortion):
    """:func:`qlab_to_pixel`'s ``on_nonconvergence="nan"`` iteration (see its docstring).

    The same update as the batch loop, but convergence is decided per ray and each step
    runs only on the rays still active. A ray's iterate is fixed once its own
    ``max(|dY|, |dZ|) < tol_um``; that is the single-ray stopping rule, so the returned pixel
    is the one a one-ray call returns. Updates are out of place (``index_put``), so the result
    stays differentiable.
    """
    shape = rows0.shape
    rows = rows0.reshape(-1)
    cols = cols0.reshape(-1)
    Yt = Y_target.reshape(-1)
    Zt = Z_target.reshape(-1)
    px = g["px"]
    converged = torch.zeros(rows.shape, dtype=torch.bool, device=rows.device)
    active = torch.arange(rows.numel(), device=rows.device)
    for _ in range(max_iter):
        if active.numel() == 0:
            break
        c_a, r_a = cols[active], rows[active]
        Yg, Zg = apply_tilt_distortion(
            c_a, r_a, Lsd=g["lsd"], BC_y=g["bcy"], BC_z=g["bcz"],
            tx=g["tx"], ty=g["ty"], tz=g["tz"], p_coeffs=p_coeffs,
            px=px, rho_d=rho_d,
        )
        dY = Yt[active] - Yg
        dZ = Zt[active] - Zg
        res = torch.maximum(dY.abs(), dZ.abs())
        done = res < tol_um
        converged = converged.index_put((active[done],), torch.ones_like(done[done]))
        # NaN/inf can never come back below tol: drop those rays now instead of iterating them
        # to max_iter. They stay unconverged and are returned as NaN.
        keep = ~done & torch.isfinite(res)
        idx = active[keep]
        cols = cols.index_put((idx,), c_a[keep] - dY[keep] / px)
        rows = rows.index_put((idx,), r_a[keep] + dZ[keep] / px)
        active = idx
    ok = (converged & forward.reshape(-1))
    nan = torch.full_like(rows, float("nan"))
    return (torch.where(ok, rows, nan).reshape(shape),
            torch.where(ok, cols, nan).reshape(shape))


def qlab_to_qsample(
    qlab: torch.Tensor,
    omega_rad: "torch.Tensor | float",
    wedge_rad: "torch.Tensor | float" = 0.0,
) -> torch.Tensor:
    """Rotate `qlab` (..., 3) into the sample (rotation-stage) frame.

    Convention (matches ``midas_diffract.forward``'s "Wedge convention", the
    map shared by FF, NF and PF, and by the FF C refiner): with ``W`` the
    Parameters-file ``Wedge``,

        q_lab(ω) = R_y(-W) @ R_z(ω) @ q_sample

    (the rotation axis in the lab is ``R_y(-W) e_z = (-sin W, 0, cos W)``, and
    ``q_sample`` is the crystal-fixed vector expressed in the rotation-stage
    frame, the frame that coincides with the lab at ω=0). Inverting that
    product (``(AB)^-1 = B^-1 A^-1``, and rotations invert by negating the
    angle) gives

        q_sample = R_z(-ω) @ R_y(W) @ q_lab.

    At ``wedge_rad=0`` this reduces to the original ``R_z(-ω)`` map (bit-
    identical to the pre-wedge code — the old ω-only formula was never wrong,
    just missing the ``W`` term every other MIDAS geometry consumer has had
    since 2026-09). Verified numerically against
    ``midas_diffract.forward.HEDMForwardModel._rotate_positions`` (the same
    map applied to positions/G by the eager forward model): round-trips
    ``qsample_to_qlab`` to machine precision and the forward map agrees with
    the model's own rotation to 1e-9 (see
    ``test_qsample_to_qlab_matches_midas_diffract_internal_rotation`` in this
    package's own ``tests/test_geometry.py``). Differentiable through ω and W.
    """
    omega_t = torch.as_tensor(omega_rad, dtype=qlab.dtype, device=qlab.device)
    wedge_t = torch.as_tensor(wedge_rad, dtype=qlab.dtype, device=qlab.device)
    cW = torch.cos(wedge_t)
    sW = torch.sin(wedge_t)
    # m = R_y(W) @ q_lab
    mx = cW * qlab[..., 0] + sW * qlab[..., 2]
    my = qlab[..., 1]
    mz = -sW * qlab[..., 0] + cW * qlab[..., 2]
    # q_sample = R_z(-ω) @ m
    c = torch.cos(-omega_t)
    s = torch.sin(-omega_t)
    qx = c * mx - s * my
    qy = s * mx + c * my
    qz = mz
    return torch.stack([qx, qy, qz], dim=-1)


def qsample_to_qlab(
    qsample: torch.Tensor,
    omega_rad: "torch.Tensor | float",
    wedge_rad: "torch.Tensor | float" = 0.0,
) -> torch.Tensor:
    """Inverse of `qlab_to_qsample`: ``q_lab = R_y(-W) @ R_z(ω) @ q_sample``.

    Same "Wedge convention" as ``midas_diffract.forward`` (module doc); see
    :func:`qlab_to_qsample` for the derivation and its numerical
    cross-check. At ``wedge_rad=0`` this is the original ``R_z(+ω)`` map,
    bit-identical to the pre-wedge code.
    """
    omega_t = torch.as_tensor(omega_rad, dtype=qsample.dtype, device=qsample.device)
    wedge_t = torch.as_tensor(wedge_rad, dtype=qsample.dtype, device=qsample.device)
    # m = R_z(ω) @ q_sample
    c = torch.cos(omega_t)
    s = torch.sin(omega_t)
    mx = c * qsample[..., 0] - s * qsample[..., 1]
    my = s * qsample[..., 0] + c * qsample[..., 1]
    mz = qsample[..., 2]
    # q_lab = R_y(-W) @ m
    cW = torch.cos(wedge_t)
    sW = torch.sin(wedge_t)
    qx = cW * mx - sW * mz
    qy = my
    qz = sW * mx + cW * mz
    return torch.stack([qx, qy, qz], dim=-1)


# ---------------------------------------------------------------------------
# Ewald-sphere crossing predictor (pure NumPy; convention matches the transforms
# above -- beam k_i = +X, rotation axis lab +Z, q_lab = R_z(+ω) @ q_sample).
# ---------------------------------------------------------------------------

def ewald_crossing_omegas(
    q_sample: "np.ndarray | Sequence[float]",
    wavelength_A: float,
    wedge_rad: float = 0.0,
) -> "np.ndarray":
    """The two ω (radians) at which a sample-fixed reflection crosses the Ewald sphere.

    A reciprocal-lattice vector fixed to the crystal (``q_sample``, 1/Å) is carried
    through the lab by ``q_lab(ω) = R_y(-W) @ R_z(ω) @ q_sample`` (see
    :func:`qsample_to_qlab`; ``W`` is the Parameters-file Wedge, ``wedge_rad``
    here). It diffracts when the elastic condition holds, which with the beam
    along +X and ``k0 = 2π/λ`` reduces to

        q_lab_x(ω) = -|q|^2 / (2 k0).

    Expanding ``q_lab_x`` through the wedge rotation, ``q_lab_x(ω) = cos(W) (qx
    cos ω - qy sin ω) - sin(W) qz``. Moving the ω-independent ``-sin(W) qz`` term
    to the right gives ``A cos ω + B sin ω = C`` with ``A = qx cos(W)``,
    ``B = -qy cos(W)``, ``C = -|q|^2/(2 k0) + sin(W) qz`` -- generally **two**
    solutions ω, the reflection's two Ewald crossings per 360° turn. Both carry
    the *same* ``q`` (hence the same ``|F|^2`` and, provably, the same
    Lorentz-polarization factor), so a kinematic intensity is equal at the two
    crossings. At ``wedge_rad=0`` this is exactly the original ``A=qx, B=-qy,
    C=-|q|^2/(2k0)`` formula (bit-identical).

    Returns a length-2 array of ω in radians in ``(-π, π]``, sorted ascending. If
    the reflection never satisfies the condition (``|C| > sqrt(A^2+B^2)`` -- it lies
    in the blind region for this |q|/λ), returns an empty array. The two values are
    identical (tangency) when ``|C| = sqrt(A^2+B^2)``.
    """
    q = np.asarray(q_sample, dtype=np.float64).reshape(3)
    qmag = float(np.linalg.norm(q))
    if qmag == 0.0:
        return np.empty(0, dtype=np.float64)
    k0 = 2.0 * math.pi / wavelength_A
    cW = math.cos(wedge_rad)
    sW = math.sin(wedge_rad)
    A = q[0] * cW
    B = -q[1] * cW
    C = -(qmag * qmag) / (2.0 * k0) + sW * q[2]
    R = math.hypot(A, B)
    if R == 0.0 or abs(C) > R * (1.0 + 1e-12):
        return np.empty(0, dtype=np.float64)
    phi = math.atan2(B, A)
    d = math.acos(max(-1.0, min(1.0, C / R)))
    sols = np.array([phi - d, phi + d], dtype=np.float64)
    sols = (sols + math.pi) % (2.0 * math.pi) - math.pi   # wrap to (-π, π]
    return np.sort(sols)


def ewald_crossings(
    q_sample: "np.ndarray | Sequence[float]",
    wavelength_A: float,
    wedge_rad: float = 0.0,
) -> list[dict]:
    """Both Ewald crossings of ``q_sample`` with their lab-frame q-vectors.

    Returns one dict per crossing with keys ``omega_rad``, ``omega_deg``, and
    ``q_lab`` (the ``(3,)`` diffracting lab vector
    ``R_y(-W) @ R_z(ω) @ q_sample``, see :func:`qsample_to_qlab`). Empty list
    if the reflection never diffracts. Useful for matching predicted crossing
    ω / detector side against observed satellite pairs (the two-crossing model that
    underlies the unified satellite indexing).
    """
    q = np.asarray(q_sample, dtype=np.float64).reshape(3)
    cW = math.cos(wedge_rad)
    sW = math.sin(wedge_rad)
    out = []
    for w in ewald_crossing_omegas(q, wavelength_A, wedge_rad):
        c, s = math.cos(w), math.sin(w)
        mx = c * q[0] - s * q[1]
        my = s * q[0] + c * q[1]
        mz = q[2]
        q_lab = np.array([cW * mx - sW * mz, my, sW * mx + cW * mz])
        out.append({
            "omega_rad": float(w),
            "omega_deg": float(math.degrees(w)),
            "q_lab": q_lab,
        })
    return out


def detector_angle_maps(
    geom: Geometry,
    *,
    device: Optional[Union[str, torch.device]] = None,
    dtype: Optional[Union[str, torch.dtype]] = None,
) -> "tuple[np.ndarray, np.ndarray]":
    """Per-pixel ``(2θ, η)`` maps in degrees, each of shape ``(n_pix_z, n_pix_y)``.

    These are the ``tth_deg`` / ``azimuth_deg`` arrays that
    :func:`midas_defect.ingest.subtract_background`, ``choose_sectors`` and
    ``detect_powder_rings`` consume. Until 2026-09-10 nothing in the package built
    them and every caller did it by hand -- one project's local helper had 94
    importers, and took η from UNTILTED pixel offsets while its 2θ came from the
    tilted :func:`pixel_to_qlab`.

    Both maps come from :func:`pixel_to_qlab`, so tilts and radial distortion in
    ``geom`` reach them exactly as they reach every spot's q. η is in the forward
    model's convention, the one :func:`midas_defect.indexing.observed_coords` uses;
    on a flat detector the two agree to rounding, which the tests pin.

    The η convention does not move the polar background: a convention differing by
    sign, or by a reflection about 45°, gives the same sector partition for every
    sector count ``choose_sectors`` tries.

    Built on the CPU in float64 unless ``device``/``dtype`` say otherwise. A map is a
    one-off; a float32 map carries ~2e-5 deg of rounding in η, and the default
    device resolver picks a GPU where one exists -- MPS has no float64 at all.
    """
    rr, cc = np.mgrid[0:geom.n_pix_z, 0:geom.n_pix_y]
    dev = "cpu" if device is None else device
    dt = dtype if dtype is not None else ("float64" if str(dev).startswith("cpu") else None)
    q = pixel_to_qlab(rr.ravel().astype(float), cc.ravel().astype(float), geom,
                      device=dev, dtype=dt).detach().cpu().numpy().astype(np.float64)
    s = np.clip(np.linalg.norm(q, axis=1) * geom.wavelength_A / (4.0 * math.pi), -1.0, 1.0)
    tth = np.degrees(2.0 * np.arcsin(s)).reshape(geom.n_pix_z, geom.n_pix_y)
    eta = np.degrees(np.arctan2(-1 * q[:, 1], 1 * q[:, 2])).reshape(geom.n_pix_z, geom.n_pix_y)
    return tth, eta
