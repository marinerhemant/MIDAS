"""The JSON configuration of a PDF-CT run: every correction is a switch.

Unknown keys are an error (a misspelled switch must not be silently ignored),
and values that cannot be guessed safely are ``null`` in the template and
refused until set.
"""

from __future__ import annotations

import copy
import glob
import json
from pathlib import Path

__all__ = ["TEMPLATE", "load_config", "expand_files", "resolve_path"]

#: Defaults.  ``None`` under a key listed in _REQUIRED must be filled in.
TEMPLATE: dict = {
    "output_dir": "pdfct_out",
    "geometry": {
        "calibration": None,            # calibration.json from midas-calibrate-v2, or a paramstest
        "residual_corr_map": None,      # override; "" = apply none
        "mask": None,                   # .tif/.npy, non-zero = excluded, in raw frame orientation
        "polarization": True,
        "polarization_fraction": 0.99,
        "polarization_plane_eta_deg": 90.0,
        "solid_angle": True,
        "detector_efficiency": None,    # {"material": {...}, "thickness_um": .., "density_g_cm3": ..}
        "eta_range": [-180.0, 180.0],
    },
    "scan": {
        "files": None,                  # glob or list, one entry per translation, in translation order
        "translation_step_um": None,    # voxel size
        "negate_omega": None,           # true/false: must be stated
        "omega_start": None,
        "omega_step": None,
        "omega_path": None,
        "data_path": "exchange/data",
        "dark_path": "exchange/data_dark",
        "dark_file": None,
        "monitor_path": None,           # an UPSTREAM counter, e.g. "instrument/Scalers/C/IC1"
        "monitor_dark": None,
        "skip_frames": 0,
        "snake": False,
    },
    "air": {"files": None, "scale": 1.0},
    "reduce": {
        "q_min": 0.8, "q_max": 20.0, "q_step": 0.02,
        "variance": "azimuthal", "gain": 1.0, "read_noise": 0.0,
        "variance_offset": 0.0, "variance_scale": 1.0,
    },
    "reconstruct": {
        "shift": None, "method": "gridrec", "filter_nr": 2,
        "variance_samples": 16, "seed": 0, "n_cpus": 8, "sirt_iterations": 100,
    },
    # method "divide": fast, approximate.  "forward": inside an iterative
    # reconstruction (n_iter), no error estimate.  mu_per_cm null: not corrected.
    "absorption": {"mu_per_cm": None, "method": "divide", "n_two_theta": 8,
                   "threshold": 0.2, "n_iter": 200},
    "segment": {"n_clusters": 2, "threshold": 0.2, "q_range": [1.5, 10.0], "seed": 0},
    "pdf": {
        "compositions": None,           # {"0": {"Ni": 1}, "1": {"Ce": 1, "O": 2}} or {"all": {...}}
        "number_density": {},           # per label, atoms/A^3, for the low-r check
        "q_range": None,                # [lo, hi]; null = reduce.q_min..q_max
        "q_tail": None,                 # [lo, hi] high-Q window anchoring the scale
        "window": "lorch", "compton": True,
        "r_min": 0.5, "r_max": 20.0, "r_step": 0.02, "r_low": None,
    },
    "references": {},                   # name -> {"files": [...], "composition": {...}}
}


def _merge(base: dict, given: dict, where: str) -> dict:
    out = copy.deepcopy(base)
    for key, value in given.items():
        if key.startswith("_"):         # comments
            continue
        if key not in out:
            raise KeyError(f"unknown setting '{where}{key}'; known: {sorted(out)}")
        if isinstance(out[key], dict) and out[key] and isinstance(value, dict):
            out[key] = _merge(out[key], value, f"{where}{key}.")
        else:
            out[key] = value
    return out


def load_config(source) -> dict:
    """Read a JSON file (or take a dict), fill defaults, check required values.

    Relative paths in the configuration are relative to the file's folder.
    """
    base_dir = Path.cwd()
    if isinstance(source, (str, Path)):
        base_dir = Path(source).resolve().parent
        source = json.loads(Path(source).read_text())
    cfg = _merge(TEMPLATE, source, "")
    cfg["_base_dir"] = str(base_dir)
    problems = []
    if not cfg["geometry"]["calibration"]:
        problems.append("geometry.calibration")
    s = cfg["scan"]
    if not s["files"]:
        problems.append("scan.files")
    if s["negate_omega"] is None:
        problems.append("scan.negate_omega (true or false: the stage's rotation sense)")
    if s["omega_path"] is None and (s["omega_start"] is None or s["omega_step"] is None):
        problems.append("scan.omega_start and scan.omega_step (or scan.omega_path)")
    if not s["translation_step_um"]:
        problems.append("scan.translation_step_um")
    if problems:
        raise ValueError("set these in the configuration: " + "; ".join(problems))
    return cfg


def resolve_path(cfg: dict, value) -> Path:
    p = Path(value).expanduser()
    return p if p.is_absolute() else Path(cfg.get("_base_dir", ".")) / p


def expand_files(cfg: dict, value) -> list[Path]:
    """A glob (sorted by name) or an explicit list, as existing paths."""
    if isinstance(value, str):
        pattern = str(resolve_path(cfg, value))
        found = sorted(glob.glob(pattern))
        if not found:
            raise FileNotFoundError(f"nothing matches {pattern}")
        return [Path(f) for f in found]
    out = [resolve_path(cfg, v) for v in value]
    missing = [p for p in out if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"missing: {missing[0]}")
    return out
