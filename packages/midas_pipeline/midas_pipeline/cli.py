"""midas-pipeline CLI.

Subcommands:
    run         end-to-end pipeline (ff or pf scan-mode)
    status      show resume state of a run directory
    resume      restart from a named stage
    reprocess   rerun consolidation / recon on a completed dir
    inspect     dump per-stage timings + grain count for one layer
    simulate    forward-simulate synthetic data for tests
    seed        run the merged-FF seeding sub-pipeline standalone

For the FF degenerate case, ``midas-pipeline run --scan-mode ff …`` is
equivalent to today's ``midas-ff-pipeline run`` invocation. The
``midas-ff-pipeline`` console-script (defined in the
``midas-ff-pipeline`` package) is a thin shim that injects
``--scan-mode ff`` and delegates here — see the back-compat note in the
README.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import List, Optional, Sequence

from . import __version__
from ._logging import LOG, configure_logging
from .config import (
    AlignMethod,
    Device,
    Dtype,
    EMConfig,
    FusionConfig,
    LayerSelection,
    MachineConfig,
    PipelineConfig,
    ProcessGrainsMode,
    ReconConfig,
    ReconMethod,
    RefineLoss,
    RefineMode,
    RefinePositionMode,
    RefineSolver,
    RefinementConfig,
    ResumeMode,
    ScanGeometry,
    GrainGeometryConfig,
    ScanMode,
    SeedingConfig,
    SeedingMode,
    SinoSource,
    SinoType,
    SoftAttributionConfig,
    VMapConfig,
    VoxelCleanupConfig,
    read_scan_geometry_from_paramfile,
    sniff_scan_mode_from_paramfile,
)
from .pipeline import Pipeline, all_stage_names
from .preflight import PreflightError
from .provenance import ProvenanceStore

# ── MIDAS preflight: richer argument errors when midas-params is installed ───
_MIDAS_DIST = "midas-pipeline"


def _midas_make_parser(*a, **kw):
    """ArgumentParser factory. Uses midas_params' subclass when available so
    argument errors carry the running version and a did-you-mean; falls back to
    stock argparse otherwise, so this stays an optional dependency."""
    try:
        from midas_params.preflight import MidasArgumentParser
    except Exception:
        return argparse.ArgumentParser(*a, **kw)
    return MidasArgumentParser(*a, package=_MIDAS_DIST, **kw)



# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = _midas_make_parser(
        prog="midas-pipeline",
        description="Unified MIDAS HEDM orchestrator (FF + PF, single source).",
    )
    p.add_argument("--version", action="version", version=f"midas-pipeline {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    # ----- run -----
    run = sub.add_parser("run", help="execute the pipeline end-to-end")
    run.add_argument("--params", required=True, help="path to Parameters.txt / paramstest.txt")
    run.add_argument("--result", required=True, help="result directory (LayerNr_N subdirs created here)")

    run.add_argument("--scan-mode", choices=["ff", "pf", "auto"], default="auto",
                     help="ff: single-scan / today's FF-HEDM. pf: multi-scan PF-HEDM. "
                          "auto: sniff from params (nScans>1 → pf).")

    # PF-mode scan geometry
    run.add_argument("--n-scans", type=int, default=None,
                     help="(pf) number of scan positions; required if scan-mode=pf")
    run.add_argument("--scan-step", type=float, default=None,
                     help="(pf) Y step between scans, micrometers")
    run.add_argument("--beam-size", type=float, default=0.0,
                     help="beam half-width along Y, micrometers")
    run.add_argument("--scan-pos-tol", type=float, default=0.0,
                     help="(pf) scan-position-filter tolerance (0 → beam_size/2)")
    run.add_argument("--scan-start-um", type=float, default=None,
                     help="PF: position of the FIRST scan relative to the "
                          "rotation axis (um). Default centres the scan on "
                          "the axis. Set it for a half scan, where the dty "
                          "range spans one side of the axis.")
    run.add_argument("--voxel-grid", choices=["positions", "symmetric"],
                     default="positions",
                     help="PF voxel grid. 'positions' (default) = positions x "
                          "positions. 'symmetric' = [-R, R] around the axis "
                          "at the scan step; needed for half scans.")
    run.add_argument("--coverage-aware-completeness", action="store_true",
                     help="PF: count a predicted spot toward completeness only "
                          "if a measured scan position lies within the beam "
                          "window of where the voxel is lit at its omega. "
                          "Needed for half scans.")
    run.add_argument("--friedel-symmetric-scan-filter", dest="friedel",
                     action="store_true",
                     help="(pf) enable OR-form scan filter: "
                          "(|s_proj − ypos| < tol) OR (|−s_proj − ypos| < tol). "
                          "Default is single-sided, which matches C and the "
                          "correct physics for 'voxel illuminated when spot "
                          "observed'. OR-form is an experimental opt-in.")
    # Kept for backwards-compat (no-op now since the default is already
    # single-sided), but allowed so old invocations don't fail.
    run.add_argument("--no-friedel-symmetric-scan-filter", dest="friedel",
                     action="store_false",
                     help=argparse.SUPPRESS)
    run.set_defaults(friedel=False)

    # Compute
    run.add_argument("--n-cpus", type=int, default=16)
    run.add_argument("--n-cpus-local", type=int, default=0,
                     help="processes for peakfit, the long pole of an FF run. "
                          "Default 0 = follow --n-cpus. Set it only to give "
                          "peakfit a different count from the rest of the "
                          "pipeline.")
    run.add_argument("--scan-workers", type=int, default=1,
                     help="PF: concurrent scans in peakfit/transforms "
                          "(claims prevent double-processing; peakfit "
                          "round-robins CUDA devices and splits "
                          "--n-cpus-local between workers). 1 = serial.")
    run.add_argument("--zip-workers", type=int, default=1,
                     help="PF: concurrent zip_convert subprocesses "
                          "(I/O-bound). 1 = serial.")
    run.add_argument("--binning-device", default="",
                     choices=["", "cpu", "cuda", "mps"],
                     help="device override for the binning stage only "
                          "(default: inherit --device). Binning's pair "
                          "expansion OOMs on GPU first at dense-PF scale.")
    run.add_argument("--scan-work-dir", default=None,
                     help="PF: writable per-scan work root (default: the "
                          "raw scan dirs). Required when RawFolder is "
                          "read-only collaborator data.")
    run.add_argument("--machine", default="local")
    run.add_argument("--n-nodes", type=int, default=1)
    run.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cuda")
    run.add_argument("--dtype", choices=["auto", "float32", "float64"],
                     default="auto",
                     help="'auto' = float32 on cuda/mps (production speed), "
                          "float64 on cpu (matches the fp64 parity gate).")

    # Resume / stage selection
    run.add_argument("--resume", choices=["none", "auto", "from"], default="auto")
    run.add_argument("--from", dest="resume_from_stage", default=None,
                     metavar="STAGE",
                     help=f"stage to resume from (requires --resume=from). "
                          f"valid stages: {', '.join(all_stage_names())}")
    run.add_argument("--only", action="append", default=[], metavar="STAGE",
                     help="run only these stages (repeatable)")
    run.add_argument("--skip", action="append", default=[], metavar="STAGE",
                     help="skip these stages (repeatable)")

    # Refinement
    #
    # NOTE: --pf-refine-mode / --refine-solver / --refine-loss / --refine-mode /
    # --use-bounds / --bound-* were REMOVED. Every one of them configured the
    # in-process PyTorch refiner, which is disabled (flaky, and it used to be
    # the silent default). The c-omp refiner has no configurable solver or
    # loss, so these flags advertised tuning that does not exist.

    # Indexer
    run.add_argument("--group-size", default="auto",
                     help="indexer seed group size. 'auto' picks based on the "
                          "smallest visible GPU's memory tier (≥70GB→8, ≥32GB→4, "
                          "≥16GB→2, <16GB→1), then down-scales for datasets "
                          "denser than the park22 baseline (8 rings, 720 frames). "
                          "An integer overrides the auto pick.")
    run.add_argument("--shard-gpus", default="auto",
                     help="comma-separated CUDA indices for multi-GPU indexing. "
                          "'auto' uses every visible CUDA device when --device=cuda; "
                          "'none' / empty disables sharding.")
    run.add_argument("--cpu-shards", default="auto",
                     help="how many CPU-only indexer shards to run in parallel. "
                          "'auto' picks max(1, n_cpus // 16) on CPU, 1 elsewhere.")
    # c-omp ONLY, both stages, both scan modes. Restricted to a single choice
    # so argparse rejects anything else outright; PipelineConfig re-checks so
    # a programmatic caller cannot bypass it either. '--refine-backend python'
    # used to be the DEFAULT, which made '--indexer-backend c-omp' read as "on
    # the C path" while refinement silently ran torch/CUDA.
    run.add_argument("--indexer-backend", choices=["c-omp"], default="c-omp",
                     help="indexing backend. 'c-omp' only (bundled unified C "
                          "binary; requires an OpenMP-built midas-index). "
                          "There is no supported GPU indexing path.")
    run.add_argument("--refine-backend", choices=["c-omp"], default="c-omp",
                     help="refinement backend. 'c-omp' only (bundled unified C "
                          "binary midas_fitgrain; FF refines position, PF fixes "
                          "it; requires an OpenMP-built midas-fit-grain). The "
                          "Python/torch refiner is disabled — it is broken and "
                          "was silently reached by default.")

    # Recon (PF)
    run.add_argument("--do-tomo", type=int, default=1, choices=[0, 1])
    run.add_argument("--recon-method",
                     choices=["fbp", "mlem", "osem", "voxelmap", "bayesian", "all"],
                     default="fbp",
                     help="all = fbp + mlem + voxelmap with Recons/ReconQuality.json (which is better "
                          "depends on the data)")
    run.add_argument("--sample-mask", default=None,
                     help="(n_scans, n_scans) .npy/.tif sample mask on the pf voxel grid (nonzero = sample); "
                          "reconstructions are zeroed outside it. Build from a tomogram with "
                          "python -m midas_pipeline.recon.sample_mask")
    run.add_argument("--mlem-iter", type=int, default=50)
    run.add_argument("--osem-subsets", type=int, default=4)
    run.add_argument("--sino-type",
                     choices=["raw", "norm", "abs", "normabs", "clean"],
                     default="raw")
    run.add_argument("--sino-source", choices=["tolerance", "indexing"],
                     default="tolerance")
    run.add_argument("--sino-conf-min", type=float, default=0.5)
    run.add_argument("--sino-scan-tol", type=float, default=1.5)
    run.add_argument("--sino-tol-ome", type=float, default=-1.0,
                     help="sinogram omega window (deg); <=0: 2 x |OmegaStep|")
    run.add_argument("--sino-tol-eta", type=float, default=-1.0,
                     help="sinogram eta window (deg); <=0: 2 x |OmegaStep|")
    run.add_argument("--no-candidate-brightness", action="store_true",
                     help="(pf) skip Output/CandidateBrightness.npz, the per-candidate "
                          "matched-spot brightness written before find_grains")
    run.add_argument("--brightness-tiebreak-margin", type=float, default=0.0,
                     help="(pf) opt-in: among candidates within this completeness of a "
                          "voxel's best, the brightest matched spots win; 0 = off")
    run.add_argument("--sino-conc-threshold", type=float, default=0.0,
                     help="(pf) drop sino rows with less than this fraction "
                          "of their intensity on the grain's own sinusoid, "
                          "into sinos_clean_*.bin; 0 disables. 0.35 is the "
                          "calibrated working value")
    run.add_argument("--sino-conc-min-band", type=float, default=4.0,
                     help="(pf) floor on the concentration acceptance band, um")
    run.add_argument("--out-of-field-occupancy", type=float, default=0.65,
                     help="(pf) warn when a grain's sino rows light up more "
                          "than this fraction of the scan line, i.e. it fills "
                          "the scanned field and its shape is unrecoverable. "
                          "Diagnostic only; 0 disables")
    run.add_argument("--cull-min-size", type=int, default=0)

    # Fusion (PF)
    run.add_argument("--cw-potts-lambda", type=float, default=0.0,
                     help="(pf) Potts ICM strength; 0 disables")
    run.add_argument("--max-ang-deg", type=float, default=1.0)
    run.add_argument("--sibling-merge-deg", type=float, default=0.0,
                     help="opt-in: merge find_grains unique grains whose representative orientations are within this many degrees "
                          "before the spot association (0 = off). process_spots drops any spot shared by two grains from BOTH, so "
                          "near-duplicate grains keep few sinogram rows; 1.0 = the clustering tolerance.")
    run.add_argument("--min-conf", type=float, default=0.5)

    # EM (PF)
    run.add_argument("--use-em", type=int, default=0, choices=[0, 1])
    run.add_argument("--em-iter", type=int, default=50)
    run.add_argument("--em-sigma-init", type=float, default=5.0)
    run.add_argument("--em-sigma-min", type=float, default=0.5)
    run.add_argument("--em-sigma-decay", type=float, default=0.95)
    run.add_argument("--em-refine-orientations", type=int, default=0, choices=[0, 1])
    run.add_argument("--em-opt-steps", type=int, default=50)
    run.add_argument("--em-lr", type=float, default=1e-3)

    # Seeding
    run.add_argument("--seeding-mode", choices=["unseeded", "ff", "merged-ff"],
                     default="unseeded")
    run.add_argument("--grains-file", default=None)
    run.add_argument("--mic-file", default=None)
    run.add_argument("--seed-augment-ff-layer", default=None,
                     help="(pf, --seeding-mode ff) merged-FF layer that produced --grains-file: add back orientations "
                          "the seed cut dropped that beat an omega-shuffled null run of it (seeding.augment)")
    run.add_argument("--seed-augment-null-runs", type=int, default=1,
                     help="number of omega-shuffled null runs for the augmentation gate")
    run.add_argument("--merged-align-method",
                     choices=["ring-center", "cross-correlation", "none"],
                     default="ring-center")
    run.add_argument("--merged-ref-scan", type=int, default=-1,
                     help="-1 ⇒ n_scans // 2")
    run.add_argument("--merged-min-nhkls", type=int, default=-1)
    run.add_argument("--merged-tol-px", type=float, default=-1.0)
    run.add_argument("--merged-tol-ome", type=float, default=-1.0)

    # V-map joint refinement (P8/P9 of the V-map plan)
    run.add_argument("--vmap-run", action="store_true",
                     help="enable calc_radius_v + refine_vmap V-map stages")
    run.add_argument("--vmap-crystal-cif", default=None,
                     help="path to CIF for theoretical I_ring computation")
    run.add_argument("--vmap-wavelength", type=float, default=0.0,
                     help="λ in Å for I_theory; 0 ⇒ read from paramstest.txt")
    run.add_argument("--vmap-refine-V", type=int, default=1, choices=[0, 1])
    run.add_argument("--vmap-refine-K", type=int, default=1, choices=[0, 1])
    run.add_argument("--vmap-refine-mu", type=int, default=0, choices=[0, 1])
    run.add_argument("--vmap-refine-beam", type=int, default=0, choices=[0, 1])
    run.add_argument("--vmap-use-absorption", action="store_true")
    run.add_argument("--vmap-element", default="",
                     help="single element for absorption μ via NIST table")
    run.add_argument("--vmap-max-iter", type=int, default=80)
    run.add_argument("--vmap-loss-kind", choices=["log_l2", "huber_log"],
                     default="log_l2")
    run.add_argument("--vmap-tolerance", type=float, default=1e-8)
    run.add_argument("--vmap-gauge-reg", type=float, default=1e-2,
                     help="Tikhonov penalty weight on log(V) to fix the V·K "
                          "scale degeneracy (mean V→1). 0 disables; ignored "
                          "when refine-K=0 since K then fixes the scale.")
    run.add_argument("--vmap-beam-geometry", choices=["center", "siddon"],
                     default="center",
                     help="Beam-voxel weight geometry: 'center' (original "
                          "voxel-centre box) or 'siddon' (exact rotated-square "
                          "trapezoidal footprint; reduces diagonal streaks).")
    run.add_argument("--vmap-soft-grain-attribution", action="store_true",
                     help="Blend each spot across the grains whose voxels "
                          "matched it (weight ∝ matched-voxel count) instead "
                          "of forcing it onto a single grain.")
    # --- grain-based tx/Wedge geometry refine (FF; OFF by default) ---------
    run.add_argument("--grain-geometry-run", action="store_true",
                     help="FF only: after process_grains, refine tx (powder is "
                          "blind to it) — and optionally Wedge — from the "
                          "recovered grain spots; writes a corrected paramstest "
                          "for a re-run from the transforms stage.")
    run.add_argument("--grain-geometry-refine", default="tx",
                     help="comma-separated grain-tx blocks to refine (default "
                          "'tx'). Wedge is measured from Friedel pairs instead; "
                          "see --grain-geometry-no-friedel-wedge.")
    run.add_argument("--grain-geometry-no-friedel-wedge", action="store_true",
                     help="skip the Friedel-pair Wedge/OmegaStep measurement "
                          "(midas-joint-ff-calibrate friedel-wedge) that runs "
                          "before grain-tx.")
    run.add_argument("--grain-geometry-write-omega-step", action="store_true",
                     help="also write the Friedel-fitted OmegaStep into the "
                          "corrected paramstest.")
    run.add_argument("--grain-geometry-kind", default="angular",
                     choices=["angular", "internal_angle"],
                     help="η-sensitive loss; 'pixel' is disabled (blind to tx).")
    run.add_argument("--grain-geometry-max-grains", type=int, default=50)
    run.add_argument("--grain-geometry-out", default="paramstest_graintx.txt",
                     help="corrected paramstest filename (under the layer dir).")

    # --- missing-spot directionality voxel cleanup (PF; OFF by default) ----
    run.add_argument("--voxel-cleanup", action="store_true",
                     help="Enable missing-spot directionality voxel cleanup "
                          "after find_grains (compact-grain regime). Removes/"
                          "reassigns voxels whose predicted spots are unmatched "
                          "in directions where the grain's sinogram is empty.")
    run.add_argument("--voxel-cleanup-threshold", type=float, default=0.30,
                     help="Min geometry-miss fraction to act on a voxel.")
    run.add_argument("--voxel-cleanup-max-neighbours", type=int, default=1,
                     help="Connectivity gate: only act on voxels with at most "
                          "this many same-grain neighbours. 1=isolated/jutting "
                          "(speckle mode); 4=disable gate (extent-clip mode).")
    run.add_argument("--voxel-cleanup-max-iters", type=int, default=8)
    run.add_argument("--voxel-cleanup-action", choices=["reassign", "remove"],
                     default="reassign",
                     help="reassign flagged voxels to majority neighbour grain, "
                          "or remove (set grain_id=-1).")
    run.add_argument("--vmap-emit-diagnostics", type=int, default=1, choices=[0, 1])
    run.add_argument("--vmap-diag-axes", default="0,1",
                     help="comma-pair (a,b) selecting lab axes for the 2-D "
                          "V-map image (default '0,1' = x–y)")

    # Soft beam attribution (P6/P7)
    run.add_argument("--soft-attribution", action="store_true",
                     help="enable continuous beam-weight in indexer + sinogen")
    run.add_argument("--soft-profile",
                     choices=["gaussian", "tophat", "tophat-ramp"],
                     default="gaussian")
    run.add_argument("--soft-fwhm-um", type=float, default=0.0,
                     help="beam FWHM in µm; 0 ⇒ defaults to scan.beam_size_um")
    run.add_argument("--soft-tophat-fall-off-um", type=float, default=0.0)
    run.add_argument("--soft-truncate-at-um", type=float, default=0.0)
    run.add_argument("--soft-omega-sigma-deg", type=float, default=0.0,
                     help="sino-soft ω-Gaussian σ; 0 ⇒ uniform sum-pool")

    # Process-grains (FF only)
    run.add_argument("--pg-mode",
                     choices=["legacy", "paper_claim", "c_parity"],
                     default="c_parity",
                     # Every literal percent must be doubled: argparse runs the help
                     # string through %-formatting, so a bare '%' raises and takes the
                     # WHOLE `--help` output down, not just this line. Four of the five
                     # here were bare, which is why `midas-pipeline run --help` crashed
                     # with "unsupported format character 'v'" and no option could be
                     # discovered from the CLI at all.
                     help="Grain-determination algorithm. Default 'c_parity' "
                          "replicates C ProcessGrains (datasetA Ni: 6150 "
                          "grains vs C's 6138; matched pairs agree to 0.0000 "
                          "deg and 0.000 um) and is the most accurate against "
                          "EBSD on shade_LSHR (precision 79.8%% vs spot_aware's "
                          "68.2%% at equal recall). 'spot_aware' is DISABLED: it "
                          "kept ~18%% more grains of which only 7.2%% were "
                          "EBSD-corroborated, and on 20-ID alumina it placed "
                          "4.1%% of them outside the physical sample. "
                          "NOTE: 'c_parity' writes processgrains_diagnostics.h5 "
                          "(the residual sidecar) as of midas-process-grains "
                          "0.9.2; below that the default mode produced none. "
                          "'physics' still produces none -- v4_pipeline does "
                          "not read FitBest.")

    # Layers
    run.add_argument("--layers", default="1-1",
                     help="layer range, e.g. '1-1' or '1-5'")

    # Ingestion
    run.add_argument("--num-frame-chunks", type=int, default=-1)
    run.add_argument("--preproc-thresh", type=int, default=-1)
    run.add_argument("--bliss-master", default=None,
                     help="(pf) ESRF Bliss master .h5: build each scan's .MIDAS.zip from its Lima files. Scan s of "
                          "the run is entry s of the master (acquisition order). dty must step by --scan-step.")
    run.add_argument("--bliss-omega-sign", type=int, choices=(-1, 1), default=None,
                     help="omega = sign*rot_center + offset. Never guessed: give this or --bliss-omega-ref-raw")
    run.add_argument("--bliss-omega-ref-raw", default=None,
                     help="dir of per-scan .MIDAS.zip from another layer of the same experiment; pins the omega "
                          "sign frame by frame (exactly one sign must match, offset ~0)")
    run.add_argument("--bliss-omega-offset", type=float, default=0.0)
    run.add_argument("--bliss-allow-offset", action="store_true",
                     help="accept a nonzero pinned omega offset (a snake that starts the other way pins the WRONG "
                          "sign with an offset, so this is off by default)")
    run.add_argument("--bliss-mask-from", default=None, help="a zip whose exchange/mask is copied into every scan")
    run.add_argument("--bliss-detector", default="eiger")
    run.add_argument("--no-convert", dest="convert_files", action="store_false")
    run.set_defaults(convert_files=True)
    run.add_argument("--no-refresh-params", dest="refresh_params",
                     action="store_false",
                     help="do NOT re-read Parameters.txt into an existing "
                          ".MIDAS.zip; downstream stages then use whatever "
                          "geometry the zarr was built with")
    run.set_defaults(refresh_params=True)
    run.add_argument("--force-param-refresh", action="store_true",
                     help="refresh parameters even when a changed key "
                          "invalidates a stage output that already exists "
                          "(those outputs are then stale -- delete them)")
    run.add_argument("--file-name", default=None)
    run.add_argument("--num-files-per-scan", type=int, default=1)
    run.add_argument("--normalize-intensities", type=int, default=2,
                     choices=[0, 1, 2, 3])
    run.add_argument("--do-peak-search", type=int, default=1, choices=[0, 1, -1])
    run.add_argument("--one-sol-per-vox", type=int, default=1, choices=[0, 1])
    run.add_argument("--peak-fit-gpu", action="store_true")

    # Input-uncertainty propagation (off unless --uq)
    uqg = run.add_argument_group(
        "input uncertainty (UQ)",
        "Off by default: without --uq the run is the legacy routine, whatever "
        "the archive holds. With --uq a per-pixel 1-sigma map is propagated "
        "through peakfit, merge and fit_setup (AllPeaks_PS_cov.bin, "
        "MergedSpotsSigma.csv, SpotsSigma.csv); then run `midas-pipeline uq` "
        "for GrainsUQ.csv. Default sigma source: exchange/sigma in the data "
        "file (the .MIDAS.zip, or the raw HDF5 it is built from), then an "
        "abs_error_bound / sigma_const attribute on exchange/data.")
    uqg.add_argument("--uq", action="store_true",
                     help="propagate the per-pixel input uncertainty")
    uqg.add_argument("--sigma-file", default=None, metavar="PATH",
                     help="sigma map in a separate file: HDF5 (.h5/.hdf5/.hdf/"
                          ".nxs/.nx5) or NumPy (.npy/.npz), shape (nFrames, "
                          "NrPixelsZ, NrPixelsY) exactly like exchange/data in "
                          "the .MIDAS.zip, raw layout, counts")
    uqg.add_argument("--sigma-dataset", default=None, metavar="NAME",
                     help="dataset holding the sigma map: in --sigma-file (HDF5 "
                          "default exchange/sigma; .npz default 'sigma' or its "
                          "only array), else in the data file")
    uqg.add_argument("--sigma-const", type=float, default=None, metavar="S",
                     help="uniform 1-sigma (counts) for every pixel")
    uqg.add_argument("--abs-error-bound", type=float, default=None, metavar="EB",
                     help="compressor absolute error bound; sigma = EB/sqrt(3)")
    uqg.add_argument("--input-sigma-mc", type=int, default=16, metavar="K",
                     help="noisy refits per small peak for its sigma (default 16)")
    uqg.add_argument("--input-sigma-mc-max-iter", type=int, default=30, metavar="N",
                     help="iteration cap for those refits (default 30)")

    # sr-midas
    run.add_argument("--run-sr", action="store_true")
    run.add_argument("--srfac", type=int, default=8)
    run.add_argument("--sr-config", default="auto")
    run.add_argument("--save-sr-patches", action="store_true")
    run.add_argument("--save-frame-good-coords", action="store_true")

    # Output
    run.add_argument("--generate-h5", action="store_true")

    # Detector discovery
    run.add_argument("--zarr", default=None,
                     help="single-detector .MIDAS.zip (overrides discovery)")
    run.add_argument("--detectors", default=None,
                     help="detectors.json for multi-detector run")
    run.add_argument("--seed-rings", default="auto",
                     help="multi-detector: which spots seed the indexer: 'auto' "
                          "(default; all rings), 'transforms' (the single ring "
                          "transforms chose), or comma-separated ring numbers")
    run.add_argument("--dedup-panels", action="store_true",
                     help="multi-detector: drop one record of each spot that two "
                          "overlapping panels both recorded (the overlap is always "
                          "measured and written to PanelOverlap.csv)")
    run.add_argument("--accept-zip-params", action="store_true",
                     help="multi-detector: run even when the parameter file sets "
                          "Wedge / OmegaStart / ... to a value a panel zip does "
                          "not hold. The zip value is what the stages use; this "
                          "only turns the stop into a warning")
    run.add_argument("--raw-dir", default=None)

    # Batch mode (FF; mirrors legacy ff_MIDAS.py -batchMode)
    run.add_argument("--batch", action="store_true",
                     help="(FF) auto-discover one raw file per layer in "
                          "RawFolder; iterate FileStem + per-layer seed "
                          "resolution across the layer range.")
    run.add_argument("--nf-result-dir", default=None,
                     help="(FF) directory containing GrainsLayer{N}.csv "
                          "seed files (NF→FF handoff).")
    run.add_argument("--ff-grains-file", default=None,
                     help="(FF) one GrainsFile applied to every layer; "
                          "alternative to --nf-result-dir.")

    # Validation
    run.add_argument("--skip-validation", action="store_true")
    run.add_argument("--strict-validation", action="store_true")
    run.add_argument(
        "--skip-preflight", action="store_true",
        help="skip the preflight input check. PipelineConfig.skip_preflight "
             "was already honoured by Pipeline.run but had no flag, so a "
             "resumed run could not get past it. Preflight validates the RAW "
             "data (RawFolder, FileStem, Dark); a run resumed at refinement or "
             "find_grains never reads a raw frame, and campaign drivers delete "
             "the staged raw once indexing is done, so for those runs the "
             "checks are inapplicable rather than merely inconvenient. Do NOT "
             "use it to push a from-scratch run past a genuine input problem.")

    # Logging
    run.add_argument("--log-level", default="INFO",
                     choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    # ----- status / resume / reprocess / inspect / simulate / seed -----
    st = sub.add_parser("status", help="show resume state of a run directory")
    st.add_argument("result_dir")
    st.add_argument("--layers", default=None)
    st.add_argument("--json", action="store_true")

    rs = sub.add_parser("resume", help="resume a run from a stage")
    rs.add_argument("result_dir")
    rs.add_argument("--params", default=None)
    rs.add_argument("--from", dest="resume_from_stage", required=True, metavar="STAGE")
    rs.add_argument("--layers", default=None)

    rp = sub.add_parser("reprocess",
                        help="rerun consolidation on a completed result dir")
    rp.add_argument("result_dir")
    rp.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cuda")
    rp.add_argument("--dtype", choices=["float32", "float64"], default="float64")
    rp.add_argument("--n-cpus", type=int, default=16)

    uq = sub.add_parser(
        "uq", help="per-grain uncertainty for a finished FF layer -> GrainsUQ.csv "
                   "(propagated input sigma (+) measured reconstruction floor)")
    uq.add_argument("--params", required=True)
    uq.add_argument("--result", required=True, help="the run's result directory")
    uq.add_argument("--zarr", required=True, help="the input archive the layer was run on")
    uq.add_argument("--layer", type=int, default=1)
    uq.add_argument("--null-runs", type=int, default=8,
                    help="null reruns for the floor (0 = propagated only)")
    uq.add_argument("--dither", type=float, default=0.01,
                    help="null-run dither amplitude, counts (breaks ties only)")
    uq.add_argument("--seed", type=int, default=0)
    uq.add_argument("--min-null-matches", type=int, default=4)
    uq.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    uq.add_argument("--n-cpus", type=int, default=8)
    uq.add_argument("--keep-null-archives", action="store_true")
    uq.add_argument("--material", default=None,
                    help="midas_stress stiffness library name (e.g. Ni, Fe, Cu, Ti) "
                         "for the stress columns")
    uq.add_argument("--cij", type=float, nargs="+", default=None,
                    help="elastic constants, GPa: C11 C12 C44 (cubic) or "
                         "C11 C12 C13 C33 C44 (hexagonal)")
    uq.add_argument("--lattice-ref", type=float, nargs=6, default=None,
                    help="strain-free lattice a b c alpha beta gamma (default: the "
                         "layer paramstest LatticeConstant)")
    uq.add_argument("--run-arg", action="append", default=[], metavar="ARG",
                    help="extra argument passed to each null 'midas-pipeline run' "
                         "(repeat; use the same options as the main run)")

    ins = sub.add_parser("inspect", help="dump per-stage timings + grain count")
    ins.add_argument("layer_dir")
    ins.add_argument("--json", action="store_true")

    sim = sub.add_parser("simulate", help="forward-simulate a synthetic dataset")
    sim.add_argument("--out", required=True)
    sim.add_argument("--params", required=True)
    sim.add_argument("--n-grains", type=int, default=5)
    sim.add_argument("--n-scans", type=int, default=15)
    sim.add_argument("--scan-range", type=float, default=70.0)
    sim.add_argument("--seed", type=int, default=42)
    sim.add_argument("--n-cpus", type=int, default=8)
    sim.add_argument("--n-detectors", type=int, default=1,
                     help="number of detectors. >1 → multi-det layout")
    sim.add_argument("--mode", default="ff_compressed",
                     choices=["ff_compressed", "diffract_pinwheel"],
                     help="forward-sim backend: 'ff_compressed' (legacy "
                          "ForwardSimulationCompressed, single-panel per call) "
                          "or 'diffract_pinwheel' (midas_diffract HEDMForwardModel "
                          "with multi_mode='panel'; required for true pinwheel).")
    sim.add_argument("--device", default="cuda",
                     help="GPU device for diffract_pinwheel (cuda / cuda:0 / cpu)")
    sim.add_argument("--no-hydra-geometry", action="store_true",
                     help="for diffract_pinwheel: use simplified pinwheel "
                          "(shared BC, no Lsd jitter) instead of hydra-real geometry")

    sd = sub.add_parser("seed",
                        help="run the merged-FF seeding sub-pipeline standalone")
    sd.add_argument("--params", required=True)
    sd.add_argument("--result", required=True)
    sd.add_argument("--output", default="UniqueOrientations.csv")

    return p


# ---------------------------------------------------------------------------
# Config builder
# ---------------------------------------------------------------------------


def _parse_layers(spec: str) -> LayerSelection:
    if "-" in spec:
        start, end = spec.split("-", 1)
        return LayerSelection(start=int(start), end=int(end))
    n = int(spec)
    return LayerSelection(start=n, end=n)


# ---------------------------------------------------------------------------
# Auto-resolution helpers (cluster + GPU + dataset density)
# ---------------------------------------------------------------------------


def _resolve_dtype(device: str, dtype_arg: str) -> str:
    """``auto`` → float32 on cuda/mps (production), float64 on cpu (parity).
    Explicit values pass through.
    """
    if dtype_arg != "auto":
        return dtype_arg
    return "float32" if device in ("cuda", "mps") else "float64"


def _resolve_shard_gpus(device: str, shard_arg: str | None) -> str | None:
    """``auto`` → all visible CUDA devices when device=cuda. ``none``/empty
    disables sharding. Explicit comma list (e.g. ``'0,1'``) passes through.
    """
    if shard_arg in ("none", "None", "", None):
        return None
    if shard_arg != "auto":
        return shard_arg
    if device != "cuda":
        return None
    try:
        import torch
        n = torch.cuda.device_count()
    except Exception:
        return None
    if n <= 1:
        return None
    return ",".join(str(i) for i in range(n))


def _resolve_cpu_shards(device: str, n_cpus: int, cpu_shards_arg: str) -> int:
    """``auto`` → ``max(1, n_cpus // 16)`` on CPU, 1 elsewhere."""
    if device != "cpu":
        return 1
    if cpu_shards_arg in ("auto", ""):
        return max(1, n_cpus // 16)
    try:
        return max(1, int(cpu_shards_arg))
    except ValueError:
        raise SystemExit(
            f"--cpu-shards must be 'auto' or an integer, got {cpu_shards_arg!r}"
        )


_BASELINE_N_RINGS = 8        # park22 FCC reference
_BASELINE_N_OMEGA = 720      # park22 reference scan length


def _count_dataset_density(params_file: str | None) -> tuple[int, int]:
    """Parse paramstest to return ``(n_rings, n_omega_steps)``. ``(0, 0)`` on
    any failure (caller treats as no density info).
    """
    if params_file is None:
        return 0, 0
    try:
        with open(params_file) as f:
            text = f.read()
    except OSError:
        return 0, 0
    ring_keys = {"RingNumbers", "RingThresh", "RingsToIndex", "RingsToUse"}
    rings_per_key: dict[str, int] = {}
    ostart = ostop = ostep = None
    for raw in text.splitlines():
        line = raw.strip().rstrip(";")
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        key = parts[0]
        if key in ring_keys:
            rings_per_key[key] = rings_per_key.get(key, 0) + 1
        elif key == "OmegaStart" and len(parts) >= 2:
            try: ostart = float(parts[1])
            except ValueError: pass
        elif key == "OmegaEnd" and len(parts) >= 2:
            try: ostop = float(parts[1])
            except ValueError: pass
        elif key == "OmegaStep" and len(parts) >= 2:
            try: ostep = float(parts[1])
            except ValueError: pass
    n_rings = max(rings_per_key.values()) if rings_per_key else 0
    if ostart is None or ostop is None or ostep is None or ostep == 0:
        n_omega = 0
    else:
        n_omega = int(abs(ostop - ostart) / abs(ostep))
    return n_rings, n_omega


def _resolve_group_size(device: str, shard_gpus: str | None,
                        group_size_arg: str,
                        *,
                        params_file: str | None = None) -> int:
    """``auto`` → memory-tier baseline (≥70GB→8, ≥32GB→4, ≥16GB→2, <16GB→1)
    down-scaled by dataset density (rings × ω-steps / park22 baseline).
    Falls back to 4 (the legacy default) if memory probing fails or
    device is non-cuda. Explicit integer passes through.
    """
    if group_size_arg != "auto":
        try:
            return int(group_size_arg)
        except ValueError:
            raise SystemExit(
                f"--group-size must be 'auto' or an integer, got {group_size_arg!r}"
            )
    if device != "cuda":
        return 4
    try:
        import torch
        if not torch.cuda.is_available():
            return 4
        if shard_gpus:
            indices = [int(x) for x in shard_gpus.split(",") if x.strip()]
        else:
            indices = list(range(torch.cuda.device_count()))
        if not indices:
            return 4
        min_mem_gb = min(
            torch.cuda.get_device_properties(i).total_memory / 1e9
            for i in indices
        )
    except Exception:
        return 4

    if min_mem_gb >= 70:
        baseline_gs = 8
    elif min_mem_gb >= 32:
        baseline_gs = 4
    elif min_mem_gb >= 16:
        baseline_gs = 2
    else:
        baseline_gs = 1

    n_rings, n_omega = _count_dataset_density(params_file)
    rings_factor = (n_rings / _BASELINE_N_RINGS) if n_rings > 0 else 1.0
    omega_factor = (n_omega / _BASELINE_N_OMEGA) if n_omega > 0 else 1.0
    if n_rings == 0 and n_omega == 0:
        return baseline_gs
    density = max(1.0, rings_factor * omega_factor)
    return max(1, int(baseline_gs / density))


def _parse_seed_rings(text):
    """``auto`` / ``transforms`` / ``1,2,3`` -> the config value."""
    t = (text or "auto").strip().lower()
    if t in ("auto", "transforms"):
        return t
    try:
        return [int(x) for x in t.split(",") if x.strip()]
    except ValueError:
        raise SystemExit(f"--seed-rings: expected auto, transforms or ring numbers, got {text!r}")


def build_config(args: argparse.Namespace) -> PipelineConfig:
    """Translate argparse Namespace → PipelineConfig.

    Sniffs scan-mode from the params file when ``--scan-mode auto``.
    """
    # Resolve scan mode
    scan_mode: ScanMode = args.scan_mode
    if scan_mode == "auto":
        scan_mode = sniff_scan_mode_from_paramfile(args.params)
        LOG.info("scan-mode=auto → sniffed '%s' from %s", scan_mode, args.params)

    # Build ScanGeometry
    if scan_mode == "ff":
        scan = ScanGeometry.ff(beam_size_um=args.beam_size or 0.0)
    else:
        # Fall back to the params file for nScans / ScanStep / BeamSize
        # when the CLI didn't provide them. CLI flags always override.
        sniffed = read_scan_geometry_from_paramfile(args.params) or {}
        n_scans = args.n_scans if args.n_scans is not None else sniffed.get("n_scans")
        scan_step = (args.scan_step if args.scan_step is not None
                     else sniffed.get("scan_step_um"))
        beam_size = args.beam_size if args.beam_size else sniffed.get("beam_size_um", 0.0)
        scan_pos_tol = (args.scan_pos_tol if args.scan_pos_tol
                        else sniffed.get("scan_pos_tol_um", 0.0))
        missing = []
        if n_scans is None:
            missing.append("--n-scans (or nScans in paramstest)")
        if scan_step is None:
            missing.append("--scan-step (or ScanStep/px in paramstest)")
        if missing:
            raise SystemExit(
                f"scan_mode=pf needs {', '.join(missing)}. "
                "Either pass on the CLI or include in the params file."
            )
        if args.n_scans is None and "n_scans" in sniffed:
            LOG.info("scan-mode=pf: using nScans=%d from %s",
                     sniffed["n_scans"], args.params)
        if args.scan_step is None and "scan_step_um" in sniffed:
            LOG.info("scan-mode=pf: using scan_step=%s µm from %s",
                     sniffed["scan_step_um"], args.params)
        scan = ScanGeometry.pf_uniform(
            n_scans=int(n_scans),
            scan_step_um=float(scan_step),
            beam_size_um=float(beam_size),
            start_um=args.scan_start_um,
            scan_pos_tol_um=float(scan_pos_tol),
            friedel_symmetric_scan_filter=args.friedel,
            voxel_grid=args.voxel_grid,
            coverage_aware_completeness=args.coverage_aware_completeness,
        )

    # Solver / loss / bounds are PYTHON-REFINER knobs only. The c-omp refiner
    # (the only backend) uses a vendored Nelder-Mead with no configurable loss,
    # and returns from _run_ff/_run_pf long before the FitConfig block that
    # reads these. Their CLI flags are removed rather than left as dead options
    # advertising a tunability that does not exist; the dataclass defaults are
    # inert on the c-omp path.
    refinement = RefinementConfig()
    recon = ReconConfig(
        do_tomo=bool(args.do_tomo),
        method=args.recon_method,
        mlem_iter=args.mlem_iter,
        osem_subsets=args.osem_subsets,
        sino_type=args.sino_type,
        sino_source=args.sino_source,
        sino_conf_min=args.sino_conf_min,
        sino_scan_tol_um=args.sino_scan_tol,
        sino_tol_ome_deg=args.sino_tol_ome,
        sino_tol_eta_deg=args.sino_tol_eta,
        sino_conc_threshold=args.sino_conc_threshold,
        candidate_brightness=not args.no_candidate_brightness,
        brightness_tiebreak_margin=args.brightness_tiebreak_margin,
        sino_conc_min_band_um=args.sino_conc_min_band,
        out_of_field_occupancy=args.out_of_field_occupancy,
        cull_min_size=args.cull_min_size,
        sample_mask=args.sample_mask,
    )
    fusion = FusionConfig(
        enable_bayesian=(args.recon_method == "bayesian"),
        max_ang_deg=args.max_ang_deg,
        sibling_merge_deg=args.sibling_merge_deg,
        min_conf=args.min_conf,
        cw_potts_lambda=args.cw_potts_lambda,
    )
    em = EMConfig(
        enable=bool(args.use_em),
        iter=args.em_iter,
        sigma_init=args.em_sigma_init,
        sigma_min=args.em_sigma_min,
        sigma_decay=args.em_sigma_decay,
        refine_orientations=bool(args.em_refine_orientations),
        opt_steps=args.em_opt_steps,
        lr=args.em_lr,
    )
    seeding = SeedingConfig(
        mode=args.seeding_mode,
        grains_file=args.grains_file,
        mic_file=args.mic_file,
        augment_ff_layer=args.seed_augment_ff_layer,
        augment_null_runs=args.seed_augment_null_runs,
        merged_align_method=args.merged_align_method,
        merged_ref_scan=args.merged_ref_scan,
        merged_min_nhkls=args.merged_min_nhkls,
        merged_tol_px=args.merged_tol_px,
        merged_tol_ome=args.merged_tol_ome,
    )

    diag_axes_parts = [int(x) for x in str(args.vmap_diag_axes).split(",")]
    if len(diag_axes_parts) != 2:
        raise ValueError(
            f"--vmap-diag-axes must be 'a,b' with two ints; got "
            f"{args.vmap_diag_axes!r}"
        )
    vmap = VMapConfig(
        run=bool(args.vmap_run),
        crystal_cif=args.vmap_crystal_cif,
        wavelength_A=float(args.vmap_wavelength),
        refine_V=bool(args.vmap_refine_V),
        refine_K=bool(args.vmap_refine_K),
        refine_mu=bool(args.vmap_refine_mu),
        refine_beam=bool(args.vmap_refine_beam),
        use_absorption=bool(args.vmap_use_absorption),
        element=args.vmap_element,
        max_iter=int(args.vmap_max_iter),
        loss_kind=args.vmap_loss_kind,
        tolerance=float(args.vmap_tolerance),
        v_gauge_reg=float(args.vmap_gauge_reg),
        beam_geometry=args.vmap_beam_geometry,
        soft_grain_attribution=bool(args.vmap_soft_grain_attribution),
        emit_diagnostics=bool(args.vmap_emit_diagnostics),
        diag_axes=tuple(diag_axes_parts),
    )
    grain_geometry = GrainGeometryConfig(
        run=bool(args.grain_geometry_run),
        refine_params=tuple(s.strip() for s in args.grain_geometry_refine.split(",")
                            if s.strip()),
        kind=args.grain_geometry_kind,
        max_grains=int(args.grain_geometry_max_grains),
        out_name=args.grain_geometry_out,
        friedel_wedge=not bool(args.grain_geometry_no_friedel_wedge),
        write_omega_step=bool(args.grain_geometry_write_omega_step),
    )
    soft_attribution = SoftAttributionConfig(
        enable=bool(args.soft_attribution),
        profile=args.soft_profile,
        fwhm_um=float(args.soft_fwhm_um),
        tophat_fall_off_um=float(args.soft_tophat_fall_off_um),
        truncate_at_um=float(args.soft_truncate_at_um),
        omega_sigma_deg=float(args.soft_omega_sigma_deg),
    )

    cfg = PipelineConfig(
        result_dir=args.result,
        params_file=args.params,
        scan=scan,
        zarr_path=args.zarr,
        detectors_json=args.detectors,
        dedup_panels=args.dedup_panels,
        accept_zip_params=getattr(args, "accept_zip_params", False),
        seed_rings=_parse_seed_rings(args.seed_rings),
        refinement=refinement,
        recon=recon,
        fusion=fusion,
        em=em,
        seeding=seeding,
        vmap=vmap,
        grain_geometry=grain_geometry,
        soft_attribution=soft_attribution,
        voxel_cleanup=VoxelCleanupConfig(
            run=bool(args.voxel_cleanup),
            score_threshold=float(args.voxel_cleanup_threshold),
            max_same_neighbours=int(args.voxel_cleanup_max_neighbours),
            max_iters=int(args.voxel_cleanup_max_iters),
            action=args.voxel_cleanup_action,
        ),
        layer_selection=_parse_layers(args.layers),
        machine=MachineConfig(name=args.machine, n_nodes=args.n_nodes),
        n_cpus=args.n_cpus,
        n_cpus_local=args.n_cpus_local,
        scan_workers=args.scan_workers,
        zip_workers=args.zip_workers,
        binning_device=args.binning_device,
        scan_work_dir=args.scan_work_dir,
        device=args.device,
        dtype=args.dtype,
        resume=args.resume,
        resume_from_stage=args.resume_from_stage,
        only_stages=list(args.only),
        skip_stages=list(args.skip),
        indexer_group_size=args.group_size,
        indexer_backend=args.indexer_backend,
        refine_backend=args.refine_backend,
        shard_gpus=args.shard_gpus,
        process_grains_mode=args.pg_mode,
        raw_dir=args.raw_dir,
        grains_file=args.ff_grains_file,
        nf_result_dir=args.nf_result_dir,
        num_frame_chunks=args.num_frame_chunks,
        preproc_thresh=args.preproc_thresh,
        convert_files=args.convert_files,
        bliss_master=args.bliss_master,
        bliss_omega_sign=args.bliss_omega_sign,
        bliss_omega_offset=args.bliss_omega_offset,
        bliss_omega_ref_raw=args.bliss_omega_ref_raw,
        bliss_allow_offset=args.bliss_allow_offset,
        bliss_mask_from=args.bliss_mask_from,
        bliss_detector=args.bliss_detector,
        refresh_params=getattr(args, "refresh_params", True),
        force_param_refresh=getattr(args, "force_param_refresh", False),
        file_name=args.file_name,
        num_files_per_scan=args.num_files_per_scan,
        normalize_intensities=args.normalize_intensities,
        do_peak_search=args.do_peak_search,
        one_sol_per_vox=bool(args.one_sol_per_vox),
        peak_fit_gpu=args.peak_fit_gpu,
        uq=getattr(args, "uq", False),
        sigma_file=getattr(args, "sigma_file", None),
        sigma_dataset=getattr(args, "sigma_dataset", None),
        sigma_const=getattr(args, "sigma_const", None),
        abs_error_bound=getattr(args, "abs_error_bound", None),
        input_sigma_mc=getattr(args, "input_sigma_mc", 16),
        input_sigma_mc_max_iter=getattr(args, "input_sigma_mc_max_iter", 30),
        run_sr=args.run_sr,
        srfac=args.srfac,
        sr_config_path=args.sr_config,
        save_sr_patches=args.save_sr_patches,
        save_frame_good_coords=args.save_frame_good_coords,
        generate_h5=args.generate_h5,
        skip_validation=args.skip_validation,
        strict_validation=args.strict_validation,
        skip_preflight=args.skip_preflight,
        log_level=args.log_level,
    )
    return cfg


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------


def _cmd_run(args: argparse.Namespace) -> int:
    configure_logging(level=getattr(logging, args.log_level))
    # Resolve "auto" knobs in-place so build_config sees concrete values.
    args.dtype = _resolve_dtype(args.device, args.dtype)
    args.shard_gpus = _resolve_shard_gpus(args.device, args.shard_gpus)
    args.group_size = _resolve_group_size(
        args.device, args.shard_gpus, args.group_size, params_file=args.params,
    )
    args.cpu_shards = _resolve_cpu_shards(args.device, args.n_cpus, args.cpu_shards)
    cfg = build_config(args)
    LOG.info("midas-pipeline run: scan_mode=%s, layers=%s, device=%s, "
             "dtype=%s, group_size=%d, shard_gpus=%s, cpu_shards=%d",
             cfg.scan.scan_mode, args.layers, cfg.device, cfg.dtype,
             cfg.indexer_group_size, cfg.shard_gpus, args.cpu_shards)
    pipeline = Pipeline(cfg)
    if getattr(args, "batch", False):
        if cfg.scan.scan_mode != "ff":
            raise ValueError("--batch is only valid for --scan-mode ff")
        from .discovery import run_batch
        run_batch(pipeline, args)
    else:
        results = pipeline.run()
        LOG.info("done. layers processed: %d", len(results))
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    configure_logging()
    rd = Path(args.result_dir)
    layer_dirs = sorted(rd.glob("LayerNr_*"))
    if not layer_dirs:
        # Possibly PF mode where state.h5 lives at the top level
        if (rd / "midas_state.h5").exists():
            layer_dirs = [rd]
    report = {}
    for ld in layer_dirs:
        store = ProvenanceStore(ld)
        report[ld.name] = store.all_stages()
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        import time as _t
        now = _t.time()
        for layer_name, stages in report.items():
            print(f"\n{layer_name}:")
            for sname, rec in stages.items():
                st = rec.get("status") or "?"
                if st == "running":
                    # Elapsed, not duration: duration_s is meaningless until the
                    # stage finishes, and "how long has it been in there" is the
                    # whole question on a multi-hour run.
                    el = now - float(rec.get("started_at") or now)
                    print(f"  {sname:<22} {'RUNNING':<10} {el:.1f}s elapsed"
                          f"  <-- in progress")
                else:
                    print(f"  {sname:<22} {st:<10} "
                          f"{float(rec.get('duration_s') or 0.0):.2f}s")
    return 0


def _cmd_resume(args: argparse.Namespace) -> int:
    print("resume: not yet implemented in P1 scaffold; "
          "use `run --resume=from --from <stage>` instead.", file=sys.stderr)
    return 2


def _cmd_reprocess(args: argparse.Namespace) -> int:
    from .reprocess import reprocess_dir
    reprocess_dir(
        Path(args.result_dir),
        n_cpus=args.n_cpus,
        device=args.device,
        dtype=args.dtype,
    )
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    configure_logging()
    store = ProvenanceStore(args.layer_dir)
    stages = store.all_stages()
    if args.json:
        print(json.dumps(stages, indent=2, default=str))
    else:
        print(f"{args.layer_dir}:")
        for sname, rec in stages.items():
            print(f"  {sname:<22} {rec.get('status'):<10} {rec.get('duration_s'):.2f}s")
    return 0


def _cmd_simulate(args: argparse.Namespace) -> int:
    """Forward-simulate a synthetic dataset.

    Single-detector: one ``.MIDAS.zip``. Multi-detector (n_detectors>1):
    one zip per detector + a ``detectors.json`` ready for ``run --detectors``.
    """
    if args.n_detectors > 1:
        if args.mode == "diffract_pinwheel":
            from .testing import generate_pinwheel_synthetic_dataset
            zips, dets_json = generate_pinwheel_synthetic_dataset(
                out_dir=Path(args.out),
                n_grains=args.n_grains,
                seed=args.seed,
                n_panels=args.n_detectors,
                use_hydra_geometry=not args.no_hydra_geometry,
                device=args.device,
            )
        else:
            from .testing import generate_multidet_synthetic_dataset
            zips, dets_json = generate_multidet_synthetic_dataset(
                out_dir=Path(args.out),
                params_template=Path(args.params),
                n_grains=args.n_grains,
                seed=args.seed,
                n_cpus=args.n_cpus,
                n_detectors=args.n_detectors,
            )
        for z in zips:
            print(f"  zip: {z}")
        print(f"detectors.json: {dets_json}")
        return 0

    from .testing import generate_synthetic_dataset
    out_zip = generate_synthetic_dataset(
        out_dir=Path(args.out),
        params_template=Path(args.params),
        n_grains=args.n_grains,
        seed=args.seed,
        n_cpus=args.n_cpus,
    )
    print(f"synthetic dataset: {out_zip}")
    return 0


def _cmd_uq(args: argparse.Namespace) -> int:
    from .uq import UQConfig, run_uq
    out = run_uq(UQConfig(
        params_file=Path(args.params).resolve(), result_dir=Path(args.result).resolve(),
        zarr=Path(args.zarr).resolve(), layer=args.layer, null_runs=args.null_runs,
        dither_amp=args.dither, seed=args.seed, device=args.device,
        n_cpus=args.n_cpus, min_null_matches=args.min_null_matches,
        keep_null_archives=args.keep_null_archives, run_args=list(args.run_arg),
        material=args.material, cij=args.cij, lattice_ref=args.lattice_ref))
    print(f"wrote {out}")
    return 0


def _cmd_seed(args: argparse.Namespace) -> int:
    print("seed: standalone merged-FF seeding sub-pipeline lands in P7.",
          file=sys.stderr)
    return 2


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


_DISPATCH = {
    "run": _cmd_run,
    "status": _cmd_status,
    "resume": _cmd_resume,
    "reprocess": _cmd_reprocess,
    "inspect": _cmd_inspect,
    "simulate": _cmd_simulate,
    "seed": _cmd_seed,
    "uq": _cmd_uq,
}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    handler = _DISPATCH[args.cmd]
    try:
        return handler(args)
    except PreflightError as e:
        # A user error, not a crash: print it plainly and exit non-zero so a
        # `nohup ... | tee` run is visibly a failure rather than a silent no-op.
        LOG.error("%s", e)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
