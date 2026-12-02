"""The mapper / CSR fast paths must reproduce the original arithmetic exactly.

Each test compares the optimised code with the straightforward original
formulation on awkward inputs (odd shapes, ties, tilts and distortion).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from midas_integrate import detector_mapper as dm
from midas_integrate.geometry import build_tilt_matrix, pixel_to_REta


def _reference_corners(NY, NZ, Ycen, Zcen, Lsd, RhoD, px, TRs, p, parallax):
    """The original whole-array formulation."""
    Yidx, Zidx = np.meshgrid(np.arange(NY, dtype=np.float64),
                             np.arange(NZ, dtype=np.float64), indexing="xy")
    R = np.empty((NZ, NY, 4)); E = np.empty((NZ, NY, 4))
    kw = dict(Ycen=Ycen, Zcen=Zcen, TRs=TRs, Lsd=Lsd, RhoD=RhoD, px=px,
              parallax=parallax, **{f"p{i}": p[i] for i in range(15)})
    for c, (dy, dz) in enumerate(dm.PIXEL_CORNER_OFFSETS):
        R[..., c], E[..., c] = pixel_to_REta(Yidx + dy, Zidx + dz, **kw)
    Rc, Ec = pixel_to_REta(Yidx, Zidx, **kw)
    return R, E, Rc, Ec


@pytest.mark.parametrize("NY,NZ,chunk", [(37, 53, 1 << 18), (211, 197, 500), (64, 64, 64), (301, 17, 1)])
@pytest.mark.parametrize("threads", ["1", "4"])
def test_corner_transform_matches_whole_array(monkeypatch, NY, NZ, chunk, threads):
    monkeypatch.setenv("MIDAS_MAP_THREADS", threads)
    monkeypatch.setattr(dm, "_CORNER_CHUNK_PIXELS", chunk)
    rng = np.random.default_rng(3)
    p = tuple(rng.normal(0, 2e-4, 15))
    TRs = build_tilt_matrix(0.1, 0.4, -0.3)
    kw = dict(Ycen=NY / 2 + 0.37, Zcen=NZ / 2 - 0.21, Lsd=650_000.0,
              RhoD=0.6 * max(NY, NZ) * 172.0, px=172.0, TRs=TRs, p=p, parallax=0.5)
    got = dm._per_pixel_corners_REta(NrPixelsY=NY, NrPixelsZ=NZ, **kw)
    ref = _reference_corners(NY, NZ, kw["Ycen"], kw["Zcen"], kw["Lsd"], kw["RhoD"],
                             kw["px"], TRs, p, kw["parallax"])
    for g, r in zip(got, ref):
        assert g.shape == r.shape and g.tobytes() == r.tobytes()


@pytest.mark.parametrize("n,hi", [(10, 100), (70_000, 100), (200_000, 1 << 16),
                                  (200_000, 1 << 20), (300_000, (1 << 32) - 1),
                                  (200_000, 1 << 33)])
def test_stable_argsort_is_the_stable_argsort(n, hi):
    keys = np.random.default_rng(1).integers(0, hi, n).astype(np.int64)
    keys[::7] = keys[3]            # force many ties
    assert np.array_equal(dm._stable_argsort_nonneg(keys),
                          np.argsort(keys, kind="stable"))


def test_stable_argsort_negative_falls_back():
    keys = np.array([3, -1, 3, 0] * 30000, dtype=np.int64)
    assert np.array_equal(dm._stable_argsort_nonneg(keys),
                          np.argsort(keys, kind="stable"))


# ─────────────────────────────────────────────────────────────────────────────
# map_kernel bisection, eta trig tables, pack_pxlist, bilinear CSR shortcut.
# Each fast path is compared with the code path it replaces, byte for byte.
# ─────────────────────────────────────────────────────────────────────────────
numba_mod = pytest.importorskip("numba")
from midas_integrate import kernels as K                       # noqa: E402
from midas_integrate import _mapper_numba as MN               # noqa: E402
from midas_integrate.bin_io import PixelMap, PXLIST_DTYPE     # noqa: E402
from midas_integrate.params import IntegrationParams          # noqa: E402


def _ip(**over):
    kw = dict(NrPixelsY=61, NrPixelsZ=47, pxY=172.0, pxZ=172.0, Lsd=400_000.0,
              BC_y=30.3, BC_z=22.7, ty=0.4, tz=-0.3, p0=3e-4, p2=2e-4, p3=17.0,
              RhoD=61 * 172.0, RMin=0.0, RMax=45.0, RBinSize=0.25,
              EtaMin=-180.0, EtaMax=180.0, EtaBinSize=5.0, SubPixelLevel=1)
    kw.update(over)
    return IntegrationParams(**kw)


MAP_CASES = {
    # beam centre on the detector: seam-crossing pixels and the BC pixel itself
    "bc_inside": dict(),
    # integer beam centre: a pixel centre sits exactly on the BC
    "bc_integer": dict(BC_y=30.0, BC_z=22.0),
    # beam centre off the detector, R window cuts through the frame
    "bc_outside": dict(BC_y=-25.0, BC_z=70.0, RMin=20.0, RMax=95.0),
    # partial eta range that does not start at -180
    "eta_partial": dict(EtaMin=-37.0, EtaMax=121.0, EtaBinSize=7.0),
    # coarse bins (many pixels per bin) and fine bins (many bins per pixel)
    "coarse": dict(RBinSize=3.0, EtaBinSize=30.0),
    "fine": dict(RBinSize=0.05, EtaBinSize=1.0, RMin=10.0, RMax=20.0),
    # 2-theta binning (non-uniform R edges)
    "tth": dict(TthMin=0.5, TthMax=3.5, TthBinSize=0.02, Wavelength=0.2),
}


def _map_bytes(res):
    return (res.pxList.tobytes(), np.asarray(res.counts).tobytes(),
            np.asarray(res.offsets).tobytes(),
            np.asarray(res.bin_mask_flag).tobytes())


@pytest.mark.parametrize("case", sorted(MAP_CASES))
@pytest.mark.parametrize("with_mask", [False, True])
def test_bisection_and_packer_match_scan_and_generic_path(monkeypatch, case, with_mask):
    ip = _ip(**MAP_CASES[case])
    mask = None
    if with_mask:
        mask = (np.random.default_rng(5).random((ip.NrPixelsZ, ip.NrPixelsY)) < 0.07
                ).astype(np.float64)
    fast = dm.build_map(ip, mask=mask, auto_load=False, use_numba=True)
    assert int(np.asarray(fast.counts).sum()) > 0
    # Original behaviour: scan every bin, flatten + stable argsort + cast.
    monkeypatch.setattr(dm, "_bin_edges_sorted", lambda *a: False)
    monkeypatch.setattr(dm, "_pack_numba_entries", lambda *a, **k: None)
    slow = dm.build_map(ip, mask=mask, auto_load=False, use_numba=True)
    assert _map_bytes(fast) == _map_bytes(slow)


def test_bin_edges_sorted_rejects_unsorted_and_nan():
    a = np.arange(5.0)
    assert MN.bin_edges_sorted(a, a + 1)
    assert not MN.bin_edges_sorted(a[::-1])
    b = a.copy(); b[2] = np.nan
    assert not MN.bin_edges_sorted(b)
    assert MN.bin_edges_sorted(np.array([1.0, 1.0, 2.0]))     # ties are fine


@numba_mod.njit(cache=False)
def _kernel_sin(x):
    return math.sin(x * MN.DEG2RAD)


@numba_mod.njit(cache=False)
def _kernel_cos(x):
    return math.cos(x * MN.DEG2RAD)


def test_eta_trig_tables_have_the_kernel_bits():
    """The tables replace math.sin/cos(eta * DEG2RAD) calls inside map_kernel."""
    edges = np.concatenate([np.arange(-180.0, 180.0 + 1e-9, 5.0),
                            np.arange(-37.0, 121.0, 7.0),
                            np.random.default_rng(2).uniform(-400, 400, 500)])
    s_lo, c_lo, s_hi, c_hi = MN.eta_trig_tables(edges, edges[::-1].copy())
    for k, e in enumerate(edges):
        assert s_lo[k] == _kernel_sin(e) and c_lo[k] == _kernel_cos(e)
        assert s_hi[k] == _kernel_sin(edges[::-1][k])
        assert c_hi[k] == _kernel_cos(edges[::-1][k])


def _pack_reference(out_arr, per_row_count, n_bins):
    rows = [out_arr[j, :per_row_count[j]] for j in range(out_arr.shape[0])]
    flat = np.concatenate(rows, axis=0)
    b = flat[:, 0].astype(np.int64)
    order = np.argsort(b, kind="stable")
    flat, b = flat[order], b[order]
    counts = np.bincount(b, minlength=n_bins).astype(np.int32)
    offsets = np.zeros(n_bins, dtype=np.int32)
    offsets[1:] = np.cumsum(counts[:-1], dtype=np.int32)
    px = np.empty(flat.shape[0], dtype=PXLIST_DTYPE)
    px["y"] = flat[:, 1].astype(np.float32)
    px["z"] = flat[:, 2].astype(np.float32)
    px["frac"] = flat[:, 3]
    px["deltaR"] = flat[:, 4].astype(np.float32)
    px["areaWeight"] = flat[:, 5].astype(np.float32)
    return px, counts, offsets


@pytest.mark.parametrize("n_chunks", [1, 2, 3, 7, 40])
def test_pack_pxlist_matches_stable_argsort(n_chunks):
    rng = np.random.default_rng(n_chunks)
    NZ, cap, n_bins = 29, 50, 37
    out = rng.normal(size=(NZ, cap, 6)) * 1e3
    out[..., 0] = rng.integers(0, n_bins, size=(NZ, cap))       # many ties
    prc = rng.integers(0, cap + 1, size=NZ).astype(np.int64)
    prc[3] = 0
    px = np.empty(int(prc.sum()), dtype=PXLIST_DTYPE)
    counts, offsets, ok = MN.pack_pxlist(out, prc, n_bins, n_chunks, px)
    assert ok
    ref_px, ref_c, ref_o = _pack_reference(out, prc, n_bins)
    assert px.tobytes() == ref_px.tobytes()
    assert counts.astype(np.int32).tobytes() == ref_c.tobytes()
    assert offsets.astype(np.int32).tobytes() == ref_o.tobytes()


@pytest.mark.parametrize("bad", [-1.0, 37.0, 2.5, np.nan])
def test_pack_pxlist_refuses_non_bin_values(bad):
    out = np.zeros((2, 3, 6)); out[0, 1, 0] = bad
    px = np.empty(6, dtype=PXLIST_DTYPE)
    _, _, ok = MN.pack_pxlist(out, np.array([3, 3]), 37, 2, px)
    assert not ok


def _csr_bytes(t):
    return (t.crow_indices().numpy().tobytes(), t.col_indices().numpy().tobytes(),
            t.values().numpy().tobytes(), tuple(t.shape))


def _bilinear(monkeypatch, shortcut, **kw):
    if not shortcut:
        monkeypatch.setattr(K, "_bilinear_csr_integer_samples", lambda **a: None)
    out = K._build_bilinear_csr(device="cpu", dtype=__import__("torch").float64, **kw)
    monkeypatch.undo()
    return out


def _entries(rng, n, NY, NZ, n_bins, integer=True):
    b = np.sort(rng.integers(0, n_bins, n)).astype(np.int64)
    y = rng.integers(-1, NY + 1, n).astype(np.float64)      # includes clamped edges
    z = rng.integers(-1, NZ + 1, n).astype(np.float64)
    if not integer:
        y = y + rng.uniform(0, 1, n)
    frac = rng.uniform(0.01, 1.0, n)
    return dict(bin_index=b, sample_y=y, sample_z=z, frac=frac, n_bins=n_bins,
                n_pixels_y=NY, n_pixels_z=NZ)


def test_bilinear_shortcut_matches_scipy_on_unique_cells(monkeypatch):
    NY, NZ, n_bins = 13, 11, 9
    # one entry per (bin, pixel): every pixel once per bin, edges clamped
    yy, zz = np.meshgrid(np.arange(NY, dtype=float), np.arange(NZ, dtype=float))
    n = yy.size
    b = np.repeat(np.arange(n_bins), n)
    kw = dict(bin_index=b, sample_y=np.tile(yy.ravel(), n_bins),
              sample_z=np.tile(zz.ravel(), n_bins),
              frac=np.random.default_rng(0).uniform(0.0, 1.0, b.size),
              n_bins=n_bins, n_pixels_y=NY, n_pixels_z=NZ)
    kw["frac"][::17] = 0.0                                     # explicit zeros drop
    assert K._bilinear_csr_integer_samples(
        bin_index=kw["bin_index"], iy=kw["sample_y"].astype(np.int64),
        iz=kw["sample_z"].astype(np.int64), fy=np.zeros(b.size), fz=np.zeros(b.size),
        frac=kw["frac"], n_bins=n_bins, n_pixels_y=NY, n_pixels_z=NZ) is not None
    assert _csr_bytes(_bilinear(monkeypatch, True, **kw)) == \
        _csr_bytes(_bilinear(monkeypatch, False, **kw))


@pytest.mark.parametrize("seed", range(6))
def test_bilinear_shortcut_matches_scipy_with_pairs_or_falls_back(monkeypatch, seed):
    rng = np.random.default_rng(seed)
    kw = _entries(rng, 400, 9, 7, 5)       # collisions (incl. via clamping) are common
    if seed == 0:                           # an exact cancellation inside a pair
        kw["bin_index"][:2] = 0; kw["sample_y"][:2] = 3; kw["sample_z"][:2] = 2
        kw["frac"][0], kw["frac"][1] = 0.375, -0.375
    assert _csr_bytes(_bilinear(monkeypatch, True, **kw)) == \
        _csr_bytes(_bilinear(monkeypatch, False, **kw))


def test_bilinear_shortcut_declines_when_not_provably_exact():
    rng = np.random.default_rng(1)
    def call(kw):
        y, z = kw["sample_y"], kw["sample_z"]
        iy, iz = np.floor(y).astype(np.int64), np.floor(z).astype(np.int64)
        return K._bilinear_csr_integer_samples(
            bin_index=kw["bin_index"], iy=iy, iz=iz, fy=y - iy, fz=z - iz,
            frac=kw["frac"], n_bins=kw["n_bins"], n_pixels_y=kw["n_pixels_y"],
            n_pixels_z=kw["n_pixels_z"])
    assert call(_entries(rng, 50, 9, 7, 5, integer=False)) is None   # sub-pixel
    kw = _entries(rng, 50, 9, 7, 5); kw["frac"][4] = np.nan
    assert call(kw) is None                                          # non-finite
    kw = _entries(rng, 50, 9, 7, 5)
    kw["bin_index"][:3] = 0; kw["sample_y"][:3] = 2; kw["sample_z"][:3] = 2
    kw["bin_index"] = np.sort(kw["bin_index"])
    assert call(kw) is None                                          # 3 terms, one cell
    kw = _entries(rng, 50, 1, 7, 5)
    assert call(kw) is None                                          # degenerate detector


def test_build_csr_with_gapped_offsets_still_gathers():
    """Non-contiguous offsets must still go through the gather."""
    px = np.zeros(6, dtype=PXLIST_DTYPE)
    px["y"] = [0, 1, 9, 2, 3, 9]; px["z"] = 0; px["frac"] = [1, 2, 99, 3, 4, 99]
    px["areaWeight"] = 1
    pm = PixelMap(pxList=px, counts=np.array([2, 2], np.int32),
                  offsets=np.array([0, 3], np.int32), map_header=None, nmap_header=None)
    import torch
    g = K.build_csr(pm, n_r=1, n_eta=2, n_pixels_y=4, n_pixels_z=2,
                    dtype=torch.float64, build_modes=("floor",))
    assert g.csr_floor.to_dense()[1, :4].tolist() == [0.0, 0.0, 3.0, 4.0]


@pytest.mark.parametrize("case", ["bc_inside", "bc_outside", "tth"])
@pytest.mark.parametrize("with_mask", [False, True])
def test_r_bin_subset_is_the_full_map_restricted(case, with_mask):
    ip = _ip(**MAP_CASES[case])
    mask = None
    if with_mask:
        mask = (np.random.default_rng(9).random((ip.NrPixelsZ, ip.NrPixelsY)) < 0.07
                ).astype(np.float64)
    full = dm.build_map(ip, mask=mask, auto_load=False, use_numba=True)
    n_r = full.counts.size // ip.n_eta_bins
    n_eta = ip.n_eta_bins
    sub = np.sort(np.random.default_rng(4).choice(n_r, size=max(1, n_r // 5), replace=False))
    part = dm.build_map(ip, mask=mask, auto_load=False, use_numba=True, r_bin_subset=sub)
    assert part.counts.size == sub.size * n_eta
    for k, kr in enumerate(sub):
        for e in range(n_eta):
            bf, bp = kr * n_eta + e, k * n_eta + e
            cf, cp = int(full.counts[bf]), int(part.counts[bp])
            assert cf == cp
            sf = full.pxList[full.offsets[bf]:full.offsets[bf] + cf]
            sp = part.pxList[part.offsets[bp]:part.offsets[bp] + cp]
            assert sf.tobytes() == sp.tobytes()
            assert full.bin_mask_flag[bf] == part.bin_mask_flag[bp]


def test_r_bin_subset_validates():
    ip = _ip()
    with pytest.raises(ValueError):
        dm.build_map(ip, auto_load=False, r_bin_subset=np.array([3, 2]))
    with pytest.raises(ValueError):
        dm.build_map(ip, auto_load=False, r_bin_subset=np.array([10 ** 9]))
