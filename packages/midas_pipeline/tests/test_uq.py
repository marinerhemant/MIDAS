"""midas_pipeline.uq: null archives, grain matching, floor, GrainsUQ.csv."""
from __future__ import annotations

import numpy as np
import pytest
import zarr
from scipy.spatial.transform import Rotation

from midas_pipeline.uq import (
    GrainSet,
    PARAMS,
    floor_from_null_runs,
    make_null_archive,
    match_grains,
    symmetry_rotations,
    write_grains_uq,
)

HDR = ("GrainID O11 O12 O13 O21 O22 O23 O31 O32 O33 X Y Z a b c alpha beta gamma").split()


def _write_grains(path, gid, om, pos, lat, sg=225):
    with open(path, "w") as fh:
        fh.write(f"%NumGrains {len(gid)}\n%\tSpaceGroup:{sg}\n")
        fh.write("%" + "\t".join(HDR) + "\n")
        for i in range(len(gid)):
            row = [gid[i], *om[i].ravel(), *pos[i], *lat[i]]
            fh.write("\t".join(f"{v:.9f}" for v in row) + "\n")


def _grains(n, rng):
    om = Rotation.random(n, random_state=rng.integers(1 << 31)).as_matrix()
    pos = rng.uniform(-500, 500, (n, 3))
    lat = np.tile([3.6, 3.6, 3.6, 90, 90, 90], (n, 1)) + rng.normal(0, 1e-3, (n, 6))
    return np.arange(1, n + 1), om, pos, lat


def test_null_archive_dithers_only_nonzero_and_drops_sigma(tmp_path):
    src = tmp_path / "a.MIDAS.zip"
    data = np.zeros((3, 16, 16), np.uint16)
    data[:, 4:8, 4:8] = 100
    with zarr.ZipStore(str(src), mode="w") as st:
        r = zarr.group(store=st)
        r.create_dataset("exchange/data", data=data, chunks=(1, 16, 16))
        r["exchange/data"].attrs["abs_error_bound"] = 5.0
        r.create_dataset("exchange/sigma", data=np.ones((3, 16, 16), np.float32))
        r.create_dataset("exchange/dark", data=np.full((1, 16, 16), 7, np.uint16))
        r.require_group("analysis/process/analysis_parameters").array("Lsd", [1e6])
    dst = make_null_archive(src, tmp_path / "n.MIDAS.zip", amp=0.01, seed=3)
    o = zarr.open_group(zarr.ZipStore(str(dst), mode="r"), mode="r")
    d = o["exchange/data"][...]
    assert d.dtype == np.float32
    assert np.all(d[data == 0] == 0)
    dif = d[data > 0] - 100
    assert np.all(np.abs(dif) <= 0.01) and np.std(dif) > 0
    assert "sigma" not in o["exchange"]
    assert "abs_error_bound" not in dict(o["exchange/data"].attrs)
    np.testing.assert_array_equal(o["exchange/dark"][...], 7)
    assert o["analysis/process/analysis_parameters/Lsd"][0] == 1e6


def test_symmetry_set_is_cubic_group():
    a = symmetry_rotations(225)
    b = Rotation.create_group("O")
    assert len(a) == 24
    d = [min((a[i] * b[j].inv()).magnitude() for j in range(24)) for i in range(24)]
    assert max(d) < 1e-12


def test_match_recovers_perturbation_through_symmetry():
    rng = np.random.default_rng(0)
    gid, om, pos, lat = _grains(30, rng)
    ref = GrainSet(gid, pos, om, lat, 225)
    sym = symmetry_rotations(225)
    rv = rng.normal(0, 1e-4, (30, 3))                       # rad, sample frame
    S = sym[rng.integers(0, 24, 30)]                        # relabel by symmetry
    om2 = (Rotation.from_rotvec(rv) * Rotation.from_matrix(om) * S).as_matrix()
    dpos = rng.normal(0, 2.0, (30, 3))
    dlat = rng.normal(0, 1e-4, (30, 6))
    oth = GrainSet(gid, pos + dpos, om2, lat + dlat, 225)
    pairs = match_grains(ref, oth, sym)
    assert len(pairs) == 30
    for i, j, dv in pairs:
        assert i == j
        np.testing.assert_allclose(dv[:3], dpos[i], atol=1e-9)
        np.testing.assert_allclose(dv[3:6], np.degrees(rv[i]), atol=1e-9)
        np.testing.assert_allclose(dv[6:], dlat[i], atol=1e-12)


def test_floor_rms_and_population_fallback(tmp_path):
    rng = np.random.default_rng(1)
    gid, om, pos, lat = _grains(20, rng)
    _write_grains(tmp_path / "ref.csv", gid, om, pos, lat)
    ref = GrainSet.from_csv(tmp_path / "ref.csv")
    layers = []
    shifts = []
    for k in range(6):
        d = tmp_path / f"n{k}"
        d.mkdir()
        sh = rng.normal(0, 1.5, (20, 3))
        keep = np.arange(20) if k < 3 else np.arange(19)  # grain 20 seen 3 times
        _write_grains(d / "Grains.csv", gid[keep], om[keep], pos[keep] + sh[keep], lat[keep])
        shifts.append(np.where(np.arange(20)[:, None] < len(keep), sh, np.nan))
        layers.append(d)
    floor, n, pop = floor_from_null_runs(ref, layers, min_null_matches=4)
    sh = np.array(shifts)
    exp = np.sqrt(np.nanmean(sh ** 2, axis=0))
    np.testing.assert_allclose(floor[:19, :3], exp[:19], rtol=1e-6)
    assert n[19] == 3 and pop[19] and not pop[:19].any()
    np.testing.assert_allclose(floor[19], np.median(floor[:19], axis=0))


def test_grains_uq_total_is_quadrature(tmp_path):
    rng = np.random.default_rng(2)
    gid, om, pos, lat = _grains(5, rng)
    ref = GrainSet(gid, pos, om, lat, 225)
    prop = rng.uniform(0.1, 1, (5, 12))
    prop[2] = np.nan
    floor = rng.uniform(0.1, 1, (5, 12))
    out = tmp_path / "GrainsUQ.csv"
    write_grains_uq(out, ref, prop, floor, np.full(5, 8), np.zeros(5, bool),
                    np.full(5, 100), header=["test"])
    a = np.loadtxt(out, comments="%")
    cols = [l for l in open(out) if l.startswith("%GrainID")][0][1:].split()
    for k, p in enumerate(PARAMS):
        t = a[:, cols.index([c for c in cols if c.startswith(f"sig{p}_total")][0])]
        exp = np.sqrt(np.nan_to_num(prop[:, k]) ** 2 + floor[:, k] ** 2)
        np.testing.assert_allclose(t, exp, rtol=1e-5)
    assert a[2, cols.index("propOK")] == 0 and a[0, cols.index("propOK")] == 1


def test_cli_parses_uq():
    from midas_pipeline.cli import _build_parser
    a = _build_parser().parse_args(["uq", "--params", "p", "--result", "r",
                                    "--zarr", "z", "--null-runs", "3",
                                    "--run-arg=--dtype", "--run-arg=float32"])
    assert a.cmd == "uq" and a.null_runs == 3 and a.run_arg == ["--dtype", "float32"]


# ── strain / stress columns ────────────────────────────────────────────────

def test_isotropic_stress_is_lame_in_sample_frame():
    from midas_pipeline.uq import derived_from_state, resolve_stiffness
    C11, C12 = 250.0, 150.0
    C = resolve_stiffness(cij=[C11, C12, (C11 - C12) / 2])       # isotropic cubic
    lam, mu = C12, (C11 - C12) / 2
    rng = np.random.default_rng(3)
    for _ in range(5):
        om = Rotation.random(random_state=rng.integers(1 << 31)).as_matrix()
        lat = np.array([3.6, 3.6, 3.6, 90, 90, 90]) * (1 + rng.normal(0, 1e-3, 6))
        d = derived_from_state(om, lat, [3.6, 3.6, 3.6, 90, 90, 90], C)
        e = np.zeros((3, 3))
        for k, (i, j) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))):
            e[i, j] = e[j, i] = d[k] * 1e-6
        s = (lam * np.trace(e) * np.eye(3) + 2 * mu * e) * 1e3        # MPa
        exp = [s[0, 0], s[1, 1], s[2, 2], s[0, 1], s[0, 2], s[1, 2], np.trace(s) / 3]
        np.testing.assert_allclose(d[7:], exp, rtol=1e-7, atol=1e-6)
        assert d[6] == pytest.approx(np.trace(e) / 3 * 1e6)


def test_derived_jacobian_and_propagation_is_linear():
    from midas_pipeline.uq import derived_from_state, derived_jacobian, resolve_stiffness
    from midas_stress.orientation import euler_to_orient_mat
    C = resolve_stiffness(material="Ni")
    eul = np.array([0.3, 1.1, -0.7])
    lat = np.array([3.52, 3.521, 3.519, 90.01, 89.99, 90.02])
    ref = np.array([3.52, 3.52, 3.52, 90, 90, 90])
    J = derived_jacobian(eul, lat, ref, C)
    assert J.shape == (14, 9)
    om = lambda e: np.asarray(euler_to_orient_mat(e)).reshape(3, 3)
    dx = np.r_[1e-5, -2e-5, 1.5e-5, 2e-5, -1e-5, 3e-5, 1e-3, -2e-3, 1e-3]
    lin = J @ dx
    fd = (derived_from_state(om(eul + dx[:3]), lat + dx[3:], ref, C)
          - derived_from_state(om(eul), lat, ref, C))
    np.testing.assert_allclose(lin, fd, rtol=1e-3, atol=1e-3)


def test_floor_includes_derived_strain(tmp_path):
    from midas_pipeline.uq import derived_from_state
    rng = np.random.default_rng(4)
    gid, om, pos, lat = _grains(10, rng)
    ref_lat = np.array([3.6, 3.6, 3.6, 90, 90, 90])
    _write_grains(tmp_path / "ref.csv", gid, om, pos, lat)
    ref = GrainSet.from_csv(tmp_path / "ref.csv")
    layers, dd = [], []
    for k in range(5):
        d = tmp_path / f"n{k}"
        d.mkdir()
        dl = rng.normal(0, 2e-4, (10, 6))
        _write_grains(d / "Grains.csv", gid, om, pos, lat + dl)
        g2 = GrainSet.from_csv(d / "Grains.csv")
        dd.append([derived_from_state(g2.om[i], g2.lat[i], ref_lat)
                   - derived_from_state(ref.om[i], ref.lat[i], ref_lat) for i in range(10)])
        layers.append(d)
    floor, n, pop = floor_from_null_runs(ref, layers, latc_ref=ref_lat)
    assert floor.shape == (10, 19)
    np.testing.assert_allclose(floor[:, 12:], np.sqrt(np.mean(np.array(dd) ** 2, axis=0)),
                               rtol=1e-9)


# ── `midas-pipeline run`: UQ is off unless --uq ──────────────────────────────

def _cfg(tmp_path, *extra):
    from midas_pipeline.cli import _build_parser, build_config
    pf = tmp_path / "Parameters.txt"
    pf.write_text("LatticeConstant 3.6 3.6 3.6 90 90 90\nSpaceGroup 225\n")
    args = _build_parser().parse_args(
        ["run", "--params", str(pf), "--result", str(tmp_path / "r"),
         "--scan-mode", "ff", "--skip-preflight", *extra])
    return build_config(args)


def test_run_defaults_to_legacy_no_uq(tmp_path):
    from midas_pipeline.stages.peakfit import _uq_kwargs
    from midas_pipeline.stages.zip_convert import _raw_sigma_loc
    cfg = _cfg(tmp_path)
    assert cfg.uq is False
    assert _uq_kwargs(cfg) == {}          # peakfit called exactly as before
    assert _raw_sigma_loc(cfg) is None    # converter called exactly as before


@pytest.mark.parametrize("flag", [["--sigma-file", "s.npy"], ["--sigma-dataset", "a/b"],
                                  ["--sigma-const", "2"], ["--abs-error-bound", "5"]])
def test_sigma_source_without_uq_is_refused(tmp_path, flag):
    with pytest.raises(ValueError, match="add --uq"):
        _cfg(tmp_path, *flag)


def test_uq_routes_sigma_sources(tmp_path):
    from midas_pipeline.stages.peakfit import _uq_kwargs
    from midas_pipeline.stages.zip_convert import _raw_sigma_loc
    cfg = _cfg(tmp_path, "--uq")
    kw = _uq_kwargs(cfg)
    assert kw["input_sigma"] == "on" and kw["sigma_file"] is None
    assert _raw_sigma_loc(cfg) == "exchange/sigma"       # same file as the raw data
    cfg = _cfg(tmp_path, "--uq", "--sigma-dataset", "entry/sig")
    assert _raw_sigma_loc(cfg) == "entry/sig"
    assert _uq_kwargs(cfg)["sigma_dataset"] is None      # copied in as exchange/sigma
    cfg = _cfg(tmp_path, "--uq", "--sigma-file", str(tmp_path / "s.h5"),
               "--sigma-dataset", "entry/sig")
    assert _raw_sigma_loc(cfg) is None
    kw = _uq_kwargs(cfg)
    assert kw["sigma_file"].endswith("s.h5") and kw["sigma_dataset"] == "entry/sig"
    cfg = _cfg(tmp_path, "--uq", "--abs-error-bound", "5")
    assert _raw_sigma_loc(cfg) is None and _uq_kwargs(cfg)["abs_error_bound"] == 5.0


def test_null_runs_drop_uq_options():
    from midas_pipeline.uq import null_run_args
    args = ["--n-cpus", "4", "--uq", "--sigma-file", "s.h5", "--sigma-dataset=a/b",
            "--abs-error-bound", "5", "--input-sigma-mc=8", "--device", "cpu"]
    assert null_run_args(args) == ["--n-cpus", "4", "--device", "cpu"]
