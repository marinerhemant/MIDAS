"""The configured run, one step at a time, each writing what the next reads.

    reduce   frames          -> qsino.h5
    recon    qsino.h5        -> volume.h5 (+ absorption correction)
    segment  volume.h5       -> labels.npy, labels.png
    pdf      volume + labels -> pdf.h5, references.npz, report.json
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from ..h5scan import H5Scan
from .absorption import apply_absorption, reconstruct_with_absorption
from .config import expand_files, resolve_path
from .maps import reference_fit
from .reduce import QBinner, reduce_pattern
from .scan_reduce import QSinogram, reduce_scan
from .segment import cluster_voxels, sample_mask
from .volume import QVolume, reconstruct_volume
from .voxel_pdf import PDFVolume, pattern_pdf, volume_pdf

__all__ = ["build_spec", "build_binner", "build_scan", "step_reduce", "step_recon",
           "step_segment", "step_pdf", "run", "check"]

log = logging.getLogger(__name__)


def _out(cfg) -> Path:
    d = resolve_path(cfg, cfg["output_dir"])
    d.mkdir(parents=True, exist_ok=True)
    return d


def build_spec(cfg):
    """The calibrated geometry with the configured intensity corrections."""
    g = cfg["geometry"]
    path = resolve_path(cfg, g["calibration"])
    if not path.is_file():
        raise FileNotFoundError(f"no calibration file {path}")
    override = g["residual_corr_map"]
    if override:
        override = str(resolve_path(cfg, override))
    if path.suffix.lower() == ".json":
        from midas_calibrate_v2.compat.to_integrate import spec_from_calibration_json

        spec = spec_from_calibration_json(path, RBinSize=1.0, EtaBinSize=360.0,
                                          residual_corr_map=override)
    else:
        from midas_integrate_v2 import spec_from_v1_paramstest

        spec = spec_from_v1_paramstest(path, requires_grad=False)
        if override is not None:
            spec.ResidualCorrectionMap = override
    if spec.ResidualCorrectionMap and not Path(spec.ResidualCorrectionMap).is_file():
        raise FileNotFoundError(
            f"residual correction map {spec.ResidualCorrectionMap} not found; set "
            'geometry.residual_corr_map to its location, or to "" to apply none')
    spec.SolidAngleCorrection = int(bool(g["solid_angle"]))
    spec.PolarizationCorrection = int(bool(g["polarization"]))
    spec.PolarizationFraction = float(g["polarization_fraction"])
    spec.PolarizationPlaneEtaDeg = float(g["polarization_plane_eta_deg"])
    return spec


def _read_mask(cfg):
    m = cfg["geometry"]["mask"]
    if not m:
        return None
    p = resolve_path(cfg, m)
    if p.suffix.lower() == ".npy":
        return np.load(p)
    import tifffile

    return tifffile.imread(p)


def build_binner(cfg) -> QBinner:
    r, g = cfg["reduce"], cfg["geometry"]
    return QBinner(build_spec(cfg), q_min=r["q_min"], q_max=r["q_max"], q_step=r["q_step"],
                   mask=_read_mask(cfg), eta_range=tuple(g["eta_range"]),
                   detector_efficiency=g["detector_efficiency"], variance=r["variance"],
                   gain=r["gain"], read_noise=r["read_noise"],
                   variance_offset=r["variance_offset"])


def build_scan(cfg) -> H5Scan:
    s = cfg["scan"]
    files = s["files"]
    if isinstance(files, str):
        files = expand_files(cfg, files)
    else:
        files = [expand_files(cfg, f) if isinstance(f, list) else expand_files(cfg, [f])[0]
                 for f in files]
    return H5Scan.from_files(
        files, negate_omega=bool(s["negate_omega"]), omega_start=s["omega_start"],
        omega_step=s["omega_step"], omega_path=s["omega_path"], data_path=s["data_path"],
        dark_path=s["dark_path"],
        dark_file=resolve_path(cfg, s["dark_file"]) if s["dark_file"] else None,
        monitor_path=s["monitor_path"], monitor_dark=s["monitor_dark"],
        skip_frames=s["skip_frames"])


def _pattern(cfg, binner, files):
    s = cfg["scan"]
    return reduce_pattern(
        binner, files, data_path=s["data_path"], dark_path=s["dark_path"],
        dark_file=resolve_path(cfg, s["dark_file"]) if s["dark_file"] else None,
        monitor_path=s["monitor_path"], monitor_dark=s["monitor_dark"])


def _air(cfg, binner):
    if not cfg["air"]["files"]:
        log.warning("no air-scatter frames: anything not rotating with the sample "
                    "will reconstruct into the image")
        return None
    return _pattern(cfg, binner, expand_files(cfg, cfg["air"]["files"]))


def check(cfg) -> dict:
    """Open everything and report, before spending time on a reduction."""
    scan, binner = build_scan(cfg), build_binner(cfg)
    t = scan.n_translations // 2
    frame, dark = scan.frame(t, scan.n_frames // 2), scan.dark(t)
    inten, _ = binner.reduce(frame, dark=dark)
    cov = binner.q[binner.covered]
    rep = {"scan": scan.describe(), "binner": binner.describe(),
           "q_covered": [float(cov.min()), float(cov.max())],
           "empty_q_bins_inside": int((~binner.covered[(binner.q >= cov.min())
                                                       & (binner.q <= cov.max())]).sum()),
           "r_resolution_A": float(np.pi / cov.max()),
           "pixels_per_bin_at_q_max": float(binner.n_pixels[binner.covered][-1]),
           "middle_frame_mean_intensity": float(np.nanmean(inten))}
    if scan.monitor_path:
        mon = np.concatenate([scan.monitor(i) for i in range(scan.n_translations)])
        rep["monitor_min_median_max"] = [float(mon.min()), float(np.median(mon)), float(mon.max())]
    try:
        sl = binner.sliver_check(frame, dark=dark)
        rep["sliver_check_robust_std"] = sl["robust_std"]
        rep["suggested_variance_scale"] = sl["robust_std"] ** 2
    except ValueError as exc:
        rep["sliver_check"] = str(exc)
    n_t = scan.n_translations
    rep["nyquist_angles_for_180deg"] = int(np.ceil(np.pi / 2 * n_t))
    rep["angular_span_deg"] = float(np.ptp(scan.omega_deg))
    return rep


def step_reduce(cfg, progress=None) -> Path:
    scan, binner = build_scan(cfg), build_binner(cfg)
    qs = reduce_scan(scan, binner, air=_air(cfg, binner), air_scale=cfg["air"]["scale"],
                     snake=cfg["scan"]["snake"],
                     variance_scale=cfg["reduce"]["variance_scale"], progress=progress)
    qs.meta["config"] = cfg
    qs.meta["negate_omega"] = bool(cfg["scan"]["negate_omega"])
    return qs.save(_out(cfg) / "qsino.h5")


def step_recon(cfg, rois=None, progress=None) -> Path:
    qs = QSinogram.load(_out(cfg) / "qsino.h5")
    r = cfg["reconstruct"]
    vol = reconstruct_volume(
        qs, shift=r["shift"], method=r["method"], filter_nr=r["filter_nr"],
        variance_samples=r["variance_samples"], seed=r["seed"], n_cpus=r["n_cpus"],
        sirt_iterations=r["sirt_iterations"], rois=rois, progress=progress)
    a = cfg["absorption"]
    if a and a.get("mu_per_cm"):
        if a["method"] not in ("divide", "forward"):
            raise ValueError(f"absorption.method must be 'divide' or 'forward', got {a['method']!r}")
        mu_voxel = float(a["mu_per_cm"]) * float(cfg["scan"]["translation_step_um"]) * 1e-4
        mu = np.where(sample_mask(vol, threshold=a["threshold"]), mu_voxel, 0.0)
        etas = _eta_samples(cfg)
        if a["method"] == "divide":
            vol = apply_absorption(vol, mu, wavelength_A=_wavelength(cfg), eta_deg=etas,
                                   n_two_theta=a["n_two_theta"])
        else:
            if rois:
                log.warning("region means are not computed with absorption.method 'forward'")
            vol = reconstruct_with_absorption(
                qs, mu, wavelength_A=_wavelength(cfg), shift=vol.shift, eta_deg=etas,
                n_two_theta=a["n_two_theta"], n_iter=a["n_iter"])
    vol.meta["translation_step_um"] = cfg["scan"]["translation_step_um"]
    return vol.save(_out(cfg) / "volume.h5")


def _eta_samples(cfg):
    """Eight azimuths spread over the integrated range."""
    lo, hi = cfg["geometry"]["eta_range"]
    return lo + (np.arange(8) + 0.5) * (hi - lo) / 8.0


def _wavelength(cfg) -> float:
    return float(build_spec(cfg).Wavelength)


def step_segment(cfg) -> Path:
    vol = QVolume.load(_out(cfg) / "volume.h5")
    s = cfg["segment"]
    mask = sample_mask(vol, q_range=tuple(s["q_range"]), threshold=s["threshold"])
    labels, _ = cluster_voxels(vol, s["n_clusters"], mask=mask, q_range=tuple(s["q_range"]),
                               seed=s["seed"])
    path = _out(cfg) / "labels.npy"
    np.save(path, labels)
    _preview(vol, labels, tuple(s["q_range"]), _out(cfg) / "labels.png")
    return path


def _preview(vol, labels, q_range, path) -> None:
    # A bare Figure: choosing a pyplot backend here would change it for the
    # whole process and stop a notebook drawing inline.
    try:
        from matplotlib.figure import Figure
    except ImportError:                              # pragma: no cover
        log.info("matplotlib not installed: no preview image")
        return
    fig = Figure(figsize=(12, 3.8))
    ax = fig.subplots(1, 3)
    ax[0].imshow(vol.mean_image(q_range), cmap="gray", origin="lower")
    ax[0].set_title("mean intensity")
    ax[1].imshow(np.where(labels >= 0, labels, np.nan), cmap="tab10", vmin=0, vmax=9,
                 origin="lower", interpolation="nearest")
    ax[1].set_title("labels")
    for lab in range(int(labels.max()) + 1):
        m = labels == lab
        ax[2].plot(vol.q, vol.intensity[:, m].mean(axis=1), lw=0.7,
                   label=f"{lab}: {int(m.sum())} voxels")
    ax[2].set(xlabel="Q (1/A)", yscale="log", title="mean pattern")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def _compositions(cfg, labels):
    from midas_pdf import Composition

    given = cfg["pdf"]["compositions"]
    if not given:
        raise ValueError(
            "pdf.compositions is not set. Look at labels.png and give one entry per "
            'label, e.g. {"0": {"Ce": 1, "O": 2}, "1": {"Ni": 1}}, or {"all": {...}}')
    dens = cfg["pdf"]["number_density"] or {}
    out = {}
    for lab in (int(v) for v in np.unique(labels) if v >= 0):
        entry = given.get(str(lab), given.get("all"))
        if entry is None:
            raise KeyError(f"pdf.compositions has no entry for label {lab}")
        out[lab] = Composition(entry, number_density=dens.get(str(lab), dens.get("all")))
    return out


def _pdf_options(cfg):
    p, r = cfg["pdf"], cfg["reduce"]
    q_range = tuple(p["q_range"] or (r["q_min"], r["q_max"]))
    tail = tuple(p["q_tail"] or (q_range[1] - 0.2 * (q_range[1] - q_range[0]), q_range[1]))
    n = int(round((p["r_max"] - p["r_min"]) / p["r_step"])) + 1
    return dict(r=p["r_min"] + p["r_step"] * np.arange(n), q_range=q_range, q_tail=tail,
                window=p["window"], compton=p["compton"])


def step_pdf(cfg) -> Path:
    out = _out(cfg)
    vol = QVolume.load(out / "volume.h5")
    labels = np.load(out / "labels.npy")
    comps = _compositions(cfg, labels)
    opts = _pdf_options(cfg)
    lam = _wavelength(cfg)
    r_low = cfg["pdf"]["r_low"]
    if r_low is not None and any(c.number_density is None for c in comps.values()):
        raise ValueError("pdf.r_low needs pdf.number_density for every label")
    res = volume_pdf(vol, labels, comps, wavelength_A=lam, r_low=r_low, **opts)
    res.meta["config"] = cfg
    report = {"labels": {str(k): int((labels == k).sum()) for k in comps},
              "wavelength_A": lam, "q_range": list(opts["q_range"]),
              "q_tail": list(opts["q_tail"]), "absorption": vol.meta.get("absorption", "none"),
              "multiple_scattering": "not corrected"}
    if res.lowr_ratio is not None:
        report["lowr_ratio_median"] = {
            str(k): float(np.nanmedian(res.lowr_ratio[labels == k])) for k in comps}

    refs_cfg = cfg["references"] or {}
    if refs_cfg:
        from midas_pdf import Composition

        binner = build_binner(cfg)
        air = _air(cfg, binner)
        curves = {}
        for name, spec in refs_cfg.items():
            pat = _pattern(cfg, binner, expand_files(cfg, spec["files"]))
            inten, var = pat.intensity, pat.variance
            if air is not None:
                inten = inten - cfg["air"]["scale"] * air.intensity
                var = var + cfg["air"]["scale"] ** 2 * np.nan_to_num(air.variance)
            kw = {k: v for k, v in opts.items() if k != "r"}
            curves[name] = pattern_pdf(binner.q, inten, Composition(spec["composition"]),
                                       wavelength_A=lam, r=opts["r"], sigma=np.sqrt(var), **kw)
        coef, rw = reference_fit(res.r, res.G, {n: c.G for n, c in curves.items()},
                                 r_range=(1.5, float(res.r.max())))
        np.savez_compressed(out / "references.npz", r=res.r, rw=rw,
                            **{f"G_{n}": c.G for n, c in curves.items()},
                            **{f"coef_{n}": v for n, v in coef.items()})
        report["reference_fit_rw_median"] = float(np.nanmedian(rw))
    path = res.save(out / "pdf.h5")
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    return path


def run(cfg, progress=None) -> Path:
    """All four steps.  Needs ``pdf.compositions`` set (use "all" if unsure of labels)."""
    if not cfg["pdf"]["compositions"]:
        raise ValueError("run needs pdf.compositions; otherwise run reduce, recon, "
                         "segment, look at labels.png, then pdf")
    step_reduce(cfg, progress=progress)
    step_recon(cfg)
    step_segment(cfg)
    return step_pdf(cfg)
