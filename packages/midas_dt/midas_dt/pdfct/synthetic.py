"""A synthetic PDF-CT scan written as 1-ID-style HDF5 detector frames.

For trying the pipeline and for testing it from the frames onward.  A cylinder
of one phase holds a smaller cylinder of another.  Each frame is rendered from
the exact line integrals through the two discs, multiplied by the pixel
intensity factors the reduction is supposed to remove, scaled by a fluctuating
monitor, with air scatter and a dark added.

What it does NOT contain: absorption, multiple scattering, parallax, detector
efficiency, crystallite statistics or realistic detector noise.  Agreement on
it shows the processing chain is consistent, not that a measurement will work.
The pixel factors are the integrator's own, so it cannot test those either.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..conventions import axis_to_shift

__all__ = ["Demo", "make_demo", "PHASES"]

#: name -> (lattice parameter A, [(element, fractional position)], atoms/A^3)
PHASES = {
    "CeO2": (5.411, [("Ce", v) for v in ((0, 0, 0), (.5, .5, 0), (.5, 0, .5), (0, .5, .5))]
             + [("O", (x, y, z)) for x in (.25, .75) for y in (.25, .75) for z in (.25, .75)],
             12 / 5.411 ** 3),
    "Ni": (3.524, [("Ni", v) for v in ((0, 0, 0), (.5, .5, 0), (.5, 0, .5), (0, .5, .5))],
           4 / 3.524 ** 3),
}
COMPOSITIONS = {"CeO2": {"Ce": 1, "O": 2}, "Ni": {"Ni": 1}}


@dataclass
class Demo:
    directory: Path
    config_path: Path
    config: dict
    discs: dict                      # name -> (x, y, radius) in voxels from the axis
    q_fine: np.ndarray
    unit_intensity: dict             # name -> intensity per unit chord length on q_fine
    wavelength_a: float

    def truth_labels(self, size: int, margin: float = 1.5) -> dict:
        """Interior masks of each phase on a volume grid of edge *size*."""
        c = size // 2
        yy, xx = np.mgrid[0:size, 0:size] - c
        def inside(name, shrink):
            x0, y0, r = self.discs[name]
            return np.hypot(xx - x0, yy - y0) <= r - shrink
        x0, y0, r = self.discs["Ni"]
        return {"Ni": inside("Ni", margin),
                "CeO2": inside("CeO2", margin) & (np.hypot(xx - x0, yy - y0) >= r + margin)}


def _cluster(name: str, radius: float):
    a, basis, _ = PHASES[name]
    n = int(np.ceil(radius / a)) + 1
    cells = np.array(np.meshgrid(*[np.arange(-n, n + 1)] * 3)).reshape(3, -1).T
    pos, el = [], []
    for sym, frac in basis:
        p = (cells + np.asarray(frac)) * a
        p = p[np.linalg.norm(p, axis=1) <= radius]
        pos.append(p)
        el += [sym] * len(p)
    return el, np.concatenate(pos)


def _unit_intensity(name: str, q: np.ndarray, wavelength_a: float, radius: float) -> np.ndarray:
    """Scattered intensity per unit path: density x (coherent + Compton) per atom."""
    import torch
    from midas_pdf import Composition, debye_scattering_intensity

    el, pos = _cluster(name, radius)
    qt = torch.as_tensor(q)
    parts = [debye_scattering_intensity(qt[k:k + 100], el, torch.as_tensor(pos), thermal_B=0.5)
             for k in range(0, q.size, 100)]
    coh = torch.cat(parts) / len(el)
    cmp = Composition(COMPOSITIONS[name]).compton(qt, wavelength_A=wavelength_a)
    return PHASES[name][2] * (coh + cmp).numpy()


def _chords(disc, axis_column, n_t, omega, sub=8):
    x0, y0, r = disc
    col = (np.arange(n_t * sub) + 0.5) / sub - 0.5
    th = np.deg2rad(omega)
    t0 = axis_column + x0 * np.sin(th) + y0 * np.cos(th)
    length = 2 * np.sqrt(np.clip(r * r - (col[None, :] - t0[:, None]) ** 2, 0, None))
    return length.reshape(omega.size, n_t, sub).mean(axis=2)


def make_demo(
    directory: str | Path,
    *,
    n_translations: int = 24,
    n_omega: int = 40,
    n_pixels: int = 192,
    axis_offset: float = 1.3,
    snake: bool = True,
    noise: bool = False,
    seed: int = 0,
    cluster_radius: float = 7.0,
) -> Demo:
    """Write the scan, its calibration and a filled-in configuration."""
    import h5py
    import torch
    from midas_integrate_v2 import IntegrationSpec
    from midas_integrate_v2.binning.pixel_correction import pixel_divisor_from_spec

    rng = np.random.default_rng(seed)
    d = Path(directory)
    (d / "scan").mkdir(parents=True, exist_ok=True)
    wavelength, lsd, px = 0.1839, 150_000.0, 115_200.0 / n_pixels
    bc = (n_pixels - 1) / 2.0 + 0.3
    axis_column = (n_translations - 1) / 2.0 + axis_offset
    omega = np.arange(n_omega) * (180.0 / n_omega)
    discs = {"CeO2": (0.0, 0.0, 0.34 * n_translations),
             "Ni": (0.11 * n_translations, -0.08 * n_translations, 0.13 * n_translations)}
    if abs(axis_offset) + discs["CeO2"][2] > (n_translations - 1) / 2.0:
        raise ValueError("axis_offset pushes the sample out of the scanned range")

    yy, xx = np.mgrid[0:n_pixels, 0:n_pixels].astype(np.float64)
    q_pix = 4 * np.pi / wavelength * np.sin(
        0.5 * np.arctan(np.hypot(xx - bc, yy - bc) * px / lsd))
    q_fine = np.arange(0.05, float(q_pix.max()) + 0.1, 0.02)
    unit = {n: _unit_intensity(n, q_fine, wavelength, cluster_radius) for n in PHASES}
    # Strong on purpose, so that leaving it in is visible in a reconstruction.
    air = 40.0 / (1.0 + q_fine / 3.0)

    cal = {"NrPixelsY": n_pixels, "NrPixelsZ": n_pixels, "pxY_um": px, "pxZ_um": px,
           "Lsd_um": lsd, "BC_y_px": bc, "BC_z_px": bc, "tx_deg": 0.0, "ty_deg": 0.0,
           "tz_deg": 0.0, "wavelength_A": wavelength, "distortion": {},
           "RhoD_um": float(np.hypot(bc, bc) * px), "im_trans": []}
    (d / "calibration.json").write_text(json.dumps(cal, indent=2) + "\n")
    t = lambda v: torch.tensor(float(v), dtype=torch.float64)          # noqa: E731
    spec = IntegrationSpec(
        NrPixelsY=n_pixels, NrPixelsZ=n_pixels, pxY=px, pxZ=px, Lsd=t(lsd), BC_y=t(bc),
        BC_z=t(bc), Wavelength=t(wavelength), RhoD=cal["RhoD_um"], RMin=0.0, RMax=1.0,
        RBinSize=1.0, EtaBinSize=360.0, SolidAngleCorrection=1, PolarizationCorrection=1)
    factor = pixel_divisor_from_spec(spec).numpy().reshape(n_pixels, n_pixels)

    # each phase's unit intensity and the air at every pixel
    on_pix = {n: np.interp(q_pix, q_fine, v) * factor for n, v in unit.items()}
    air_pix = np.interp(q_pix, q_fine, air) * factor
    chords = {n: _chords(discs[n], axis_column, n_translations, omega) for n in discs}
    dark_level, counts, mon_dark = 120.0, 40.0, 900.0

    def write(path, frames, monitor):
        frames = np.asarray(frames, dtype=np.float32)
        dark = np.full((1, n_pixels, n_pixels), dark_level, np.float32)
        with h5py.File(path, "w") as fh:
            fh.create_dataset("exchange/data", data=frames)
            fh.create_dataset("exchange/data_dark", data=dark)
            fh["instrument/Scalers/C/IC1"] = np.concatenate([monitor + mon_dark, [mon_dark]])
            fh["misc/DetSaveDest"] = np.array(
                [b"/exchange/data"] * len(frames) + [b"/exchange/data_dark"])

    def render(signal, mon):
        img = signal * mon * counts / 1.0e4
        if noise:
            img = rng.poisson(img).astype(np.float64)
        return img + dark_level

    for j in range(n_translations):
        mon = 1.0e4 * rng.uniform(0.85, 1.15, n_omega)
        frames = [render((chords["CeO2"][i, j] - chords["Ni"][i, j]) * on_pix["CeO2"]
                         + chords["Ni"][i, j] * on_pix["Ni"] + air_pix, mon[i])
                  for i in range(n_omega)]
        if snake and j % 2 == 1:                 # rotated backwards: stored reversed
            frames, mon = frames[::-1], mon[::-1]
        write(d / "scan" / f"sample_{j:06d}.vrx.h5", frames, mon)
    mon = 1.0e4 * rng.uniform(0.95, 1.05, 4)
    write(d / "air_000000.vrx.h5", [render(air_pix, m) for m in mon], mon)
    refs = {}
    for name in PHASES:
        mon = 1.0e4 * rng.uniform(0.95, 1.05, 2)
        write(d / f"bulk_{name}.vrx.h5",
              [render(0.3 * n_translations * on_pix[name] + air_pix, m) for m in mon], mon)
        refs[name] = {"files": [f"bulk_{name}.vrx.h5"], "composition": COMPOSITIONS[name]}

    q_max = float(np.floor(4 * np.pi / wavelength * np.sin(0.5 * np.arctan(bc * px / lsd)) * 10) / 10)
    config = {
        "output_dir": "out",
        "geometry": {"calibration": "calibration.json"},
        "scan": {"files": "scan/sample_*.vrx.h5", "translation_step_um": 40.0,
                 "negate_omega": False, "omega_start": 0.0, "omega_step": 180.0 / n_omega,
                 "monitor_path": "instrument/Scalers/C/IC1", "snake": bool(snake)},
        "air": {"files": ["air_000000.vrx.h5"]},
        "reduce": {"q_min": 0.8, "q_max": q_max, "q_step": 0.2},
        "reconstruct": {"variance_samples": 8 if noise else 0},
        "segment": {"n_clusters": 2, "threshold": 0.3, "q_range": [1.5, 10.0]},
        "pdf": {"compositions": None, "q_range": [0.8, q_max],
                "q_tail": [round(q_max - 4.0, 1), q_max], "r_max": 10.0},
        "references": refs,
        "_note": ("synthetic data. Clusters are labelled by size: label 0 is the CeO2 "
                  "matrix, label 1 the Ni inclusion; check labels.png"),
    }
    config["pdf"]["compositions"] = {"0": COMPOSITIONS["CeO2"], "1": COMPOSITIONS["Ni"]}
    path = d / "config.json"
    path.write_text(json.dumps(config, indent=2) + "\n")
    (d / "truth.json").write_text(json.dumps(
        {"discs_voxels_from_axis": discs, "axis_column": axis_column,
         "shift": axis_to_shift(axis_column, n_translations)}, indent=2) + "\n")
    return Demo(directory=d, config_path=path, config=config, discs=discs, q_fine=q_fine,
                unit_intensity=unit, wavelength_a=wavelength)
