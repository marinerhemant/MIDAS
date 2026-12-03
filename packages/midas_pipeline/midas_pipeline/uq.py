"""Per-grain uncertainty for a finished FF layer: ``GrainsUQ.csv``.

Two parts, combined in quadrature per grain and per parameter:

1. **Propagated** -- the per-pixel input uncertainty (``exchange/sigma`` in
   the archive, e.g. a lossy compressor's error bound) carried by
   midas-peakfit -> midas-transforms -> ``SpotsSigma.csv`` and turned into a
   per-grain covariance by midas-grain-qa's sandwich estimator (a
   production-like fit under the per-spot input covariance). Absent when the
   layer has no ``SpotsSigma.csv``.

2. **Floor** -- the reconstruction's discrete sensitivity. On integer,
   thresholded detector data many pixels sit exactly at the threshold and many
   local maxima are tied; any perturbation flips them, the change cascades
   through merge / indexing / refinement, and grains jump by an amount set by
   the pipeline rather than by the noise. It is measured, not modelled: the
   input archive is rerun ``N`` times with a negligible independent dither
   (``+-amp`` counts on non-zero pixels; ties broken, nothing else changed),
   each null run's grains are matched to this layer's, and the floor is the
   per-grain rms of the change. A grain matched in fewer than
   ``min_null_matches`` null runs gets the population median and is flagged.

Measured on a 550-grain FF layer (SZ3 ABS bounds 1-30 counts): the
combined sigma predicts the lossless->lossy grain changes with robust z
0.8-1.5 for position, orientation and lattice; the propagated part alone
under-predicts at low bounds (floor-dominated), the floor alone at high ones.

Parameters, in this order, with units:
    X Y Z (um) | rotX rotY rotZ (deg, sample-frame rotation vector) |
    a b c (A) | alpha beta gamma (deg) |
    eFab11 eFab22 eFab33 eFab12 eFab13 eFab23 epsHydro (microstrain, sample
    frame, the Fable-Beaudoin strain Grains.csv reports:
    OM eps_grain(latc; latc_ref) OM^T) |
    and, when elastic constants are given, sig11 sig22 sig33 sig12 sig13 sig23
    sigHydro (MPa, sample frame: OM [C : eps_grain] OM^T, C in the crystal
    frame, Mandel notation as in midas_stress).
The derived strain/stress sigmas use the same route for both parts: the
propagated part maps the [euler, latc] block of the sandwich covariance
through the numerical Jacobian; the floor part recomputes strain/stress for
every matched null-run grain.
"""
from __future__ import annotations

import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from ._logging import LOG

PARAMS = ("X", "Y", "Z", "rotX", "rotY", "rotZ", "a", "b", "c", "alpha", "beta", "gamma")
UNITS = ("um", "um", "um", "deg", "deg", "deg", "A", "A", "A", "deg", "deg", "deg")
STRAIN_NAMES = ("eFab11", "eFab22", "eFab33", "eFab12", "eFab13", "eFab23", "epsHydro")
STRESS_NAMES = ("sig11", "sig22", "sig33", "sig12", "sig13", "sig23", "sigHydro")
_IJ = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def derived_names(with_stress: bool):
    names = list(STRAIN_NAMES) + (list(STRESS_NAMES) if with_stress else [])
    units = ["ue"] * 7 + (["MPa"] * 7 if with_stress else [])
    return names, units


def derived_from_state(om: np.ndarray, latc: np.ndarray, latc_ref: np.ndarray,
                       stiffness: Optional[np.ndarray] = None) -> np.ndarray:
    """[eFab(6) ue, epsHydro ue, (stress(6) MPa, sigHydro MPa)] in the sample frame."""
    import torch

    from midas_stress.tensor import (lattice_params_to_strain, tensor_to_voigt,
                                     voigt_to_tensor)
    eg = lattice_params_to_strain(torch.as_tensor(np.asarray(latc, np.float64)),
                                  torch.as_tensor(np.asarray(latc_ref, np.float64)))
    eg = np.asarray(eg, dtype=np.float64).reshape(3, 3)
    es = om @ eg @ om.T
    out = [es[i, j] * 1e6 for i, j in _IJ] + [np.trace(es) / 3 * 1e6]
    if stiffness is not None:
        sg = voigt_to_tensor(np.asarray(stiffness) @ tensor_to_voigt(eg))   # GPa
        ss = om @ np.asarray(sg).reshape(3, 3) @ om.T
        out += [ss[i, j] * 1e3 for i, j in _IJ] + [np.trace(ss) / 3 * 1e3]
    return np.asarray(out)


def _om_from_euler(euler):
    from midas_stress.orientation import euler_to_orient_mat
    return np.asarray(euler_to_orient_mat(np.asarray(euler, np.float64))).reshape(3, 3)


def derived_jacobian(euler, latc, latc_ref, stiffness=None, *, h_e=1e-7, h_l=1e-7):
    """d derived / d [euler(3) rad, latc(6)] by central differences: (n_der, 9)."""
    x0 = np.r_[np.asarray(euler, float), np.asarray(latc, float)]
    f = lambda x: derived_from_state(_om_from_euler(x[:3]), x[3:], latc_ref, stiffness)
    cols = []
    for k in range(9):
        h = h_e if k < 3 else h_l * max(abs(x0[k]), 1.0)
        xp, xm = x0.copy(), x0.copy()
        xp[k] += h
        xm[k] -= h
        cols.append((f(xp) - f(xm)) / (2 * h))
    return np.stack(cols, axis=1)


def resolve_stiffness(material: Optional[str] = None, cij: Optional[Sequence[float]] = None):
    """Crystal-frame stiffness (GPa, Mandel) from a midas_stress library name or Cij.

    ``cij``: 3 values (cubic C11 C12 C44) or 5 (hexagonal C11 C12 C13 C33 C44).
    """
    from midas_stress import materials as m
    if material:
        return np.asarray(m.get_stiffness(material), dtype=np.float64)
    if cij:
        c = [float(v) for v in cij]
        if len(c) == 3:
            return np.asarray(m.cubic_stiffness(*c), dtype=np.float64)
        if len(c) == 5:
            return np.asarray(m.hexagonal_stiffness(*c), dtype=np.float64)
        raise ValueError("--cij takes 3 (cubic) or 5 (hexagonal) values")
    return None


def read_lattice_ref(layer: Path) -> Optional[np.ndarray]:
    """Reference lattice from the layer's paramstest (LatticeConstant/Parameter)."""
    for name in ("paramstest.txt", "paramstest_pg.txt"):
        p = Path(layer) / name
        if not p.exists():
            continue
        for line in open(p):
            t = line.replace(";", " ").split()
            if t and t[0] in ("LatticeConstant", "LatticeParameter") and len(t) >= 7:
                return np.array([float(v) for v in t[1:7]])
    return None
UQ_FILE = "GrainsUQ.csv"


# ─── null archives ──────────────────────────────────────────────────────────

def make_null_archive(src: Path, dst: Path, *, amp: float, seed: int) -> Path:
    """Copy ``src`` to ``dst`` with ``exchange/data += U(-amp, amp)`` on non-zero
    pixels (float32), every other array copied unchanged, ``exchange/sigma``
    dropped (null runs carry no input sigma, so they run at normal speed)."""
    import zarr
    from numcodecs import Blosc

    s = zarr.open_group(zarr.ZipStore(str(src), mode="r"), mode="r")
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    st = zarr.ZipStore(str(dst), mode="w")
    try:
        root = zarr.group(store=st)

        def _copy(grp, path=""):
            for k, v in grp.items():
                p = f"{path}/{k}" if path else k
                if isinstance(v, zarr.hierarchy.Group):
                    g2 = root.require_group(p)
                    g2.attrs.update(dict(v.attrs))
                    _copy(v, p)
                elif p in ("exchange/data", "exchange/sigma"):
                    continue
                else:
                    a = root.array(p, v[...], chunks=v.chunks, compressor=v.compressor)
                    a.attrs.update(dict(v.attrs))
        _copy(s)
        d = s["exchange/data"]
        out = root.create_dataset(
            "exchange/data", shape=d.shape, chunks=d.chunks, dtype="<f4",
            compressor=Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE))
        attrs = {k: v for k, v in dict(d.attrs).items()
                 if k not in ("abs_error_bound", "sigma_const", "uq_model")}
        attrs.update(uq_null_dither_amp=float(amp), uq_null_seed=int(seed))
        out.attrs.update(attrs)
        rng = np.random.default_rng(seed)
        for i in range(d.shape[0]):
            f = np.asarray(d[i], dtype=np.float32)
            nz = f != 0
            f[nz] += rng.uniform(-amp, amp, int(nz.sum())).astype(np.float32)
            out[i] = f
    finally:
        st.close()
    return dst


# ─── grain matching ─────────────────────────────────────────────────────────

def _read_grains(path: Path):
    hdr = [l for l in open(path) if l.startswith("%GrainID")][0][1:].split()
    g = np.loadtxt(path, comments="%", ndmin=2)
    d = {k: g[:, i] for i, k in enumerate(hdr) if i < g.shape[1]}
    sg = None
    for l in open(path):
        if "SpaceGroup:" in l:
            sg = int(float(l.split("SpaceGroup:")[1].split()[0]))
            break
    return d, g, sg


@dataclass
class GrainSet:
    gid: np.ndarray
    pos: np.ndarray        # (n, 3) um
    om: np.ndarray         # (n, 3, 3)
    lat: np.ndarray        # (n, 6)
    space_group: Optional[int] = None

    @classmethod
    def from_csv(cls, path) -> "GrainSet":
        d, g, sg = _read_grains(Path(path))
        return cls(gid=d["GrainID"].astype(np.int64),
                   pos=np.c_[d["X"], d["Y"], d["Z"]],
                   om=g[:, 1:10].reshape(-1, 3, 3),
                   lat=np.c_[d["a"], d["b"], d["c"], d["alpha"], d["beta"], d["gamma"]],
                   space_group=sg)


def symmetry_rotations(space_group: int):
    """Proper crystal symmetry operations as a scipy ``Rotation``."""
    from scipy.spatial.transform import Rotation

    from midas_stress.orientation import make_symmetries
    _, sym = make_symmetries(int(space_group))
    q = np.asarray(sym, dtype=np.float64)              # [w, x, y, z]
    return Rotation.from_quat(np.c_[q[:, 1:], q[:, :1]])


def match_grains(ref: GrainSet, other: GrainSet, sym, *, pos_tol_um: float = 60.0,
                 mis_tol_deg: float = 0.5) -> List[tuple]:
    """``[(i_ref, j_other, delta(12))]`` with delta = other - ref in PARAMS order.

    Orientation change is the sample-frame rotation vector of
    ``B S A^-1`` minimised over the crystal symmetry ``S`` (symmetry acts on
    the crystal side; MIDAS orientation matrices map crystal -> sample).
    """
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation

    RA = Rotation.from_matrix(ref.om)
    RB = Rotation.from_matrix(other.om)
    tree = cKDTree(other.pos)
    out = []
    for i, nb in enumerate(tree.query_ball_point(ref.pos, pos_tol_um)):
        best = None
        for j in nb:
            d = RB[j] * sym * RA[i].inv()                 # all symmetry variants
            ang = np.degrees(d.magnitude())
            k = int(np.argmin(ang))
            if ang[k] < mis_tol_deg and (best is None or ang[k] < best[0]):
                best = (ang[k], j, d[k].as_rotvec())
        if best is None:
            continue
        _, j, rv = best
        out.append((i, j, np.r_[other.pos[j] - ref.pos[i], np.degrees(rv),
                                other.lat[j] - ref.lat[i]]))
    return out


def floor_from_null_runs(ref: GrainSet, null_layers: Sequence[Path], *,
                         min_null_matches: int = 4, latc_ref=None, stiffness=None,
                         **match_kw):
    """Per-grain floor sigma (n, 12 [+ derived]): rms of the null-run changes.

    With ``latc_ref`` the sample-frame strain (and with ``stiffness`` the
    stress) is recomputed for both grains of every match and its change
    included. Returns ``(floor, n_matched, from_population)``.
    """
    sym = symmetry_rotations(ref.space_group or 225)
    n_der = 0
    if latc_ref is not None:
        n_der = len(derived_names(stiffness is not None)[0])
        der_ref = [derived_from_state(ref.om[i], ref.lat[i], latc_ref, stiffness)
                   for i in range(len(ref.gid))]
    D = np.full((len(null_layers), len(ref.gid), 12 + n_der), np.nan)
    for k, layer in enumerate(null_layers):
        oth = GrainSet.from_csv(Path(layer) / "Grains.csv")
        for i, j, dv in match_grains(ref, oth, sym, **match_kw):
            if n_der:
                dd = derived_from_state(oth.om[j], oth.lat[j], latc_ref, stiffness) - der_ref[i]
                dv = np.r_[dv, dd]
            D[k, i] = dv
    n = np.sum(np.isfinite(D[:, :, 0]), axis=0)
    with np.errstate(invalid="ignore"):
        floor = np.sqrt(np.nanmean(D ** 2, axis=0))
    ok = n >= min_null_matches
    pop = np.nanmedian(floor[ok], axis=0) if ok.any() else np.full(D.shape[2], np.nan)
    floor[~ok] = pop
    return floor, n, ~ok


# ─── propagated part ────────────────────────────────────────────────────────

def _euler_to_rotvec_jac_deg(euler):
    from scipy.spatial.transform import Rotation

    from midas_stress.orientation import euler_to_orient_mat
    R0 = Rotation.from_matrix(np.asarray(euler_to_orient_mat(euler)).reshape(3, 3))
    J = np.zeros((3, 3))
    h = 1e-7
    for k in range(3):
        e = np.array(euler, dtype=np.float64)
        e[k] += h
        Rp = Rotation.from_matrix(np.asarray(euler_to_orient_mat(e)).reshape(3, 3))
        J[:, k] = np.degrees((Rp * R0.inv()).as_rotvec()) / h
    return J


def propagated_sigma(layer: Path, ref: GrainSet, *, log=None, latc_ref=None,
                     stiffness=None):
    """Per-grain propagated sigma (n, 12 [+ derived]) from grain-QA's sandwich covariance.

    NaN rows where unavailable; ``None`` if the layer has no SpotsSigma.csv.
    """
    if not (Path(layer) / "SpotsSigma.csv").exists():
        return None, None
    from midas_process_grains import grain_qa
    from midas_stress.orientation import orient_mat_to_euler

    r = grain_qa.run_grain_qa(layer, skip=["d0", "twins", "attribution", "calibration"],
                              input_sigma="auto", log=log or (lambda *a, **k: None))
    s = r.sigma
    n_der = len(derived_names(stiffness is not None)[0]) if latc_ref is not None else 0
    out = np.full((len(ref.gid), 12 + n_der), np.nan)
    nsp = np.zeros(len(ref.gid), dtype=np.int64)
    if s is None or s.cov_sandwich is None:
        return out, nsp
    row = {int(g): k for k, g in enumerate(np.asarray(r.sigma_gid).astype(np.int64))}
    for i, gid in enumerate(ref.gid):
        k = row.get(int(gid))
        if k is None or not s.ok[k] or not np.all(np.isfinite(s.cov_sandwich[k])):
            continue
        eul = orient_mat_to_euler(ref.om[i].ravel())
        T = np.zeros((12 + n_der, 12))
        T[0:3, 9:12] = np.eye(3)                                  # pos
        T[3:6, 0:3] = _euler_to_rotvec_jac_deg(eul)
        T[6:12, 3:9] = np.eye(6)                                  # latc
        if n_der:
            T[12:, 0:9] = derived_jacobian(eul, ref.lat[i], latc_ref, stiffness)
        C = T @ s.cov_sandwich[k] @ T.T
        out[i] = np.sqrt(np.clip(np.diag(C), 0, None))
        nsp[i] = int(s.n_spots_matched[k])
    return out, nsp


# ─── orchestration ──────────────────────────────────────────────────────────

@dataclass
class UQConfig:
    params_file: Path
    result_dir: Path
    zarr: Path
    layer: int = 1
    null_runs: int = 8
    dither_amp: float = 0.01
    seed: int = 0
    device: str = "cpu"
    n_cpus: int = 8
    min_null_matches: int = 4
    keep_null_archives: bool = False
    material: Optional[str] = None
    cij: Optional[List[float]] = None
    lattice_ref: Optional[List[float]] = None
    run_args: List[str] = field(default_factory=list)


_UQ_FLAGS = ("--uq",)
_UQ_VALUE_FLAGS = ("--sigma-file", "--sigma-dataset", "--sigma-const",
                   "--abs-error-bound", "--input-sigma-mc", "--input-sigma-mc-max-iter")


def null_run_args(run_args: Sequence[str]) -> list:
    """The main run's extra options minus input-uncertainty ones.

    Null reruns measure the floor without sigma (their archives drop
    exchange/sigma), so a --uq copied from the main run must not reach them.
    """
    out, skip = [], False
    for a in run_args:
        if skip:
            skip = False
            continue
        if a in _UQ_FLAGS or any(a.startswith(f + "=") for f in _UQ_VALUE_FLAGS):
            continue
        if a in _UQ_VALUE_FLAGS:
            skip = True
            continue
        out.append(a)
    return out


def run_null_ensemble(cfg: UQConfig) -> List[Path]:
    """Run (or reuse) the null pipeline runs; returns their layer dirs."""
    base = Path(cfg.result_dir) / f"LayerNr_{cfg.layer}" / "uq_null"
    layers = []
    for k in range(cfg.null_runs):
        rdir = base / f"s{k + 1}"
        layer = rdir / f"LayerNr_{cfg.layer}"
        if (layer / "Grains.csv").exists():
            LOG.info("uq: null run %d reused (%s)", k + 1, layer)
            layers.append(layer)
            continue
        rdir.mkdir(parents=True, exist_ok=True)
        z = rdir / f"null_s{k + 1}.MIDAS.zip"
        t0 = time.time()
        make_null_archive(cfg.zarr, z, amp=cfg.dither_amp, seed=cfg.seed * 1000 + k + 1)
        cmd = [sys.executable, "-m", "midas_pipeline", "run",
               "--params", str(cfg.params_file), "--result", str(rdir),
               "--scan-mode", "ff", "--layers", f"{cfg.layer}-{cfg.layer}",
               "--zarr", str(z), "--device", cfg.device,
               "--n-cpus", str(cfg.n_cpus), *null_run_args(cfg.run_args)]
        LOG.info("uq: null run %d/%d ...", k + 1, cfg.null_runs)
        with open(rdir / "run.log", "w") as fh:
            rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                 cwd=str(rdir))
        if not cfg.keep_null_archives:
            z.unlink(missing_ok=True)
        if rc != 0 or not (layer / "Grains.csv").exists():
            raise RuntimeError(f"uq: null run {k + 1} failed (rc={rc}); see {rdir/'run.log'}")
        LOG.info("uq: null run %d done in %.0f s", k + 1, time.time() - t0)
        layers.append(layer)
    return layers


def write_grains_uq(path: Path, ref: GrainSet, prop, floor, n_null, from_pop,
                    n_spots, *, header: Sequence[str] = (), names=PARAMS,
                    units=UNITS) -> None:
    names, units = list(names), list(units)
    m = len(names)
    cols = ["GrainID", "X", "Y", "Z"]
    for p, u in zip(names, units):
        cols += [f"sig{p}_prop_{u}", f"sig{p}_floor_{u}", f"sig{p}_total_{u}"]
    cols += ["nNullMatched", "floorFromPopulation", "nSpotsProp", "propOK"]
    n = len(ref.gid)
    P = np.full((n, m), np.nan) if prop is None else prop
    tot = np.sqrt(np.nan_to_num(P) ** 2 + floor ** 2)
    tot[np.isnan(floor)] = np.nan
    arr = np.zeros((n, len(cols)))
    arr[:, 0] = ref.gid
    arr[:, 1:4] = ref.pos
    for k in range(m):
        arr[:, 4 + 3 * k] = P[:, k]
        arr[:, 5 + 3 * k] = floor[:, k]
        arr[:, 6 + 3 * k] = tot[:, k]
    arr[:, -4] = n_null
    arr[:, -3] = from_pop.astype(float)
    arr[:, -2] = 0 if n_spots is None else n_spots
    arr[:, -1] = np.all(np.isfinite(P[:, :12]), axis=1).astype(float)
    with open(path, "w") as fh:
        for h in header:
            fh.write(f"% {h}\n")
        fh.write("%" + "\t".join(cols) + "\n")
        fmt = ["%d", "%.6f", "%.6f", "%.6f"] + ["%.6g"] * (3 * m) + ["%d", "%d", "%d", "%d"]
        np.savetxt(fh, arr, fmt=fmt, delimiter="\t")


def _check_efab_consistency(gpath: Path, ref: GrainSet, latc_ref, tol_ue: float = 1.0):
    """Our strain route must reproduce the eFab columns of Grains.csv."""
    d, _, _ = _read_grains(gpath)
    if "eFab11" not in d:
        return
    keys = ("eFab11", "eFab22", "eFab33", "eFab12", "eFab13", "eFab23")
    n = min(len(ref.gid), 50)
    err = 0.0
    for i in range(n):
        ours = derived_from_state(ref.om[i], ref.lat[i], latc_ref)[:6]
        theirs = np.array([d[k][i] for k in keys])
        err = max(err, float(np.max(np.abs(ours - theirs))))
    if err > tol_ue:
        raise RuntimeError(
            f"uq: strain recomputed from (OM, lattice, reference "
            f"{list(latc_ref)}) differs from Grains.csv eFab by {err:.3g} ue; "
            f"wrong reference lattice? pass --lattice-ref")


def run_uq(cfg: UQConfig) -> Path:
    layer = Path(cfg.result_dir) / f"LayerNr_{cfg.layer}"
    gpath = layer / "Grains.csv"
    if not gpath.exists():
        raise FileNotFoundError(f"uq: {gpath} not found; run the pipeline first")
    ref = GrainSet.from_csv(gpath)
    if ref.space_group is None:
        LOG.warning("uq: no SpaceGroup in Grains.csv header; assuming 225")
    latc_ref = (np.asarray(cfg.lattice_ref, float) if cfg.lattice_ref
                else read_lattice_ref(layer))
    stiffness = resolve_stiffness(cfg.material, cfg.cij)
    if latc_ref is None:
        LOG.warning("uq: no reference lattice (paramstest LatticeConstant or "
                    "--lattice-ref); strain/stress columns omitted")
        stiffness = None
    elif stiffness is None:
        LOG.info("uq: no elastic constants (--material/--cij); stress columns omitted")
    names = list(PARAMS)
    units = list(UNITS)
    if latc_ref is not None:
        dn, du = derived_names(stiffness is not None)
        names += dn
        units += du
        # consistency: our strain must reproduce what Grains.csv reports
        _check_efab_consistency(gpath, ref, latc_ref)
    LOG.info("uq: %d grains; propagated part ...", len(ref.gid))
    prop, nsp = propagated_sigma(layer, ref, latc_ref=latc_ref, stiffness=stiffness)
    if prop is None:
        LOG.warning("uq: no SpotsSigma.csv in the layer -> floor only. To include the "
                    "propagated part, run the layer with `midas-pipeline run --uq` "
                    "(and a sigma source) first.")
    nulls = run_null_ensemble(cfg) if cfg.null_runs > 0 else []
    if nulls:
        floor, n_null, from_pop = floor_from_null_runs(
            ref, nulls, min_null_matches=cfg.min_null_matches,
            latc_ref=latc_ref, stiffness=stiffness)
    else:
        floor = np.zeros((len(ref.gid), len(names)))
        n_null = np.zeros(len(ref.gid), dtype=int)
        from_pop = np.zeros(len(ref.gid), dtype=bool)
    out = layer / UQ_FILE
    write_grains_uq(out, ref, prop, floor, n_null, from_pop, nsp, names=names,
                    units=units, header=[
        "MIDAS per-grain uncertainty: total = propagated (+) floor, per parameter",
        f"propagated: {'grain-QA sandwich under SpotsSigma.csv' if prop is not None else 'none (no input sigma)'}",
        f"floor: rms change over {len(nulls)} null reruns, dither +-{cfg.dither_amp:g} counts "
        f"on non-zero pixels; grains with < {cfg.min_null_matches} matches use the "
        f"population median (floorFromPopulation=1)",
        "rot*: sample-frame rotation vector components",
        f"strain: sample-frame Fable-Beaudoin vs reference lattice "
        f"{None if latc_ref is None else ' '.join(f'{v:g}' for v in latc_ref)}",
        f"stress: {('C from ' + (cfg.material or 'Cij ' + ' '.join(map(str, cfg.cij or [])))) if stiffness is not None else 'not computed (no elastic constants)'}",
    ])
    LOG.info("uq: wrote %s", out)
    return out


__all__ = ["PARAMS", "UNITS", "STRAIN_NAMES", "STRESS_NAMES", "UQ_FILE", "GrainSet",
           "UQConfig", "derived_from_state", "derived_jacobian", "derived_names",
           "floor_from_null_runs", "read_lattice_ref", "resolve_stiffness",
           "make_null_archive", "match_grains", "propagated_sigma", "run_null_ensemble",
           "run_uq", "symmetry_rotations", "write_grains_uq"]
