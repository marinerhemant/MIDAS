"""Pipeline configuration dataclasses — frozen interface contracts.

These dataclasses are the **single source of truth** for a midas-pipeline run.
They are the public ABI that downstream stages, parallel-stream developers,
and CLI bindings rely on. **Adding fields is fine; renaming or removing
fields breaks every parallel stream.** Coordinate before changing field
names.

Two scan modes — FF is structurally a single-scan PF:

- ``scan_mode="ff"``: ``n_scans=1``, ``scan_pos_tol_um=0``, kernel
  behavior identical to ``midas-ff-pipeline`` today.
- ``scan_mode="pf"``: ``n_scans>1``, ``scan_pos_tol_um>0`` (defaults to
  ``beam_size_um/2`` inside the kernel), scan-position filter applied
  per voxel.

Constructable explicitly from a notebook or via the CLI (see
``midas_pipeline.cli.build_config``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional, Sequence, Union

import numpy as np

# ---------------------------------------------------------------------------
# Literal types (single source of truth for the CLI's choice= lists)
# ---------------------------------------------------------------------------

ScanMode = Literal["ff", "pf"]
ResumeMode = Literal["none", "auto", "from"]
Device = Literal["cpu", "cuda", "mps"]
Dtype = Literal["float32", "float64"]
ReconMethod = Literal["fbp", "mlem", "osem", "voxelmap", "bayesian", "all"]
SinoType = Literal["raw", "norm", "abs", "normabs", "clean"]
SinoSource = Literal["tolerance", "indexing"]
SeedingMode = Literal["unseeded", "ff", "merged-ff"]
AlignMethod = Literal["ring-center", "cross-correlation", "none"]
RefinePositionMode = Literal["fixed", "voxel_bounded"]
RefineSolver = Literal["lbfgs", "lm", "nelder_mead", "adam", "lm_batched"]
RefineLoss = Literal["full3d", "angular", "internal_angle"]   # 2D 'pixel' disabled
RefineMode = Literal["", "iterative", "all_at_once", "c_recipe"]
ProcessGrainsMode = Literal["spot_aware", "legacy", "paper_claim", "c_parity"]

# "spot_aware" stays in the Literal so an old config or script fails with the
# explanation below rather than a bare type error — it is rejected in
# PipelineConfig.__post_init__, never run.
_SPOT_AWARE_DISABLED = (
    "process_grains mode 'spot_aware' is DISABLED — it produces a useless "
    "answer and must never run.\n"
    "Adjudicated against EBSD on shade_LSHR layer 1: of the 691 grains it adds "
    "over c_parity, only 7.2% have an EBSD partner (vs 80.4% for the shared "
    "population) and their DiffPos median is 387 um against 121. It buys "
    "+0.1 pp recall for -11.6 pp precision.\n"
    "Confirmed again on 20-ID alumina (1 mm rod, 100 um beam): spot_aware gave "
    "1652 grains against c_parity's 533, placed 4.1% of them OUTSIDE the "
    "physical sample (up to r = 1290 um in a 500 um-radius rod, vs 0.6%), and "
    "spread |Z| to a p90 of 286 um through a 50 um beam half-height (vs 57).\n"
    "Use process_grains_mode='c_parity' (the default)."
)

# Indexing and refinement run on the bundled c-omp binaries ONLY. There is no
# GPU path for either stage, in either scan mode.
_COMP_ONLY_BACKENDS = ("c-omp",)


def _backend_error(which: str, value: str) -> str:
    return (
        f"{which}_backend={value!r} is not allowed — midas-pipeline runs "
        f"indexing and refinement on the c-omp binaries ONLY.\n"
        "There is no supported GPU path for either stage, in FF or PF. The "
        "Python refiner is known-broken, and because it used to be the DEFAULT "
        "a run launched with '--indexer-backend c-omp' alone would silently "
        "refine on torch/CUDA.\n"
        f"Use {which}_backend='c-omp'."
    )


# ---------------------------------------------------------------------------
# ScanGeometry — the FF/PF distinction lives here
# ---------------------------------------------------------------------------


@dataclass
class ScanGeometry:
    """One-dimensional (Y-axis) scan geometry.

    PF-HEDM in the C codebase scans along Y only; the 2-D voxel grid is
    the Cartesian product of two sorted Y arrays (P0 audit §1a, evidence
    at SaveBinDataScanning.c:1667–1683).

    For FF mode use ``ScanGeometry.ff()`` (n_scans=1, single zero scan
    position, scan-position tolerance 0).

    Attributes
    ----------
    scan_mode : "ff" | "pf"
        Drives ``midas_pipeline.pipeline.STAGE_ORDER`` selection.
    n_scans : int
        Number of scan positions (== ``len(scan_positions)``).
    scan_positions : np.ndarray[float64], shape (n_scans,)
        1-D Y positions in micrometers.
    beam_size_um : float
        Beam half-width along Y in micrometers. Drives the default scan
        tolerance: when ``scan_pos_tol_um == 0`` the kernel uses
        ``beam_size_um / 2`` (matches C ``ScanPosTol > 0 ? ScanPosTol
        : BeamSize / 2`` precedent).
    scan_pos_tol_um : float
        Spot-to-voxel scan-position-consistency tolerance. ``0`` →
        defer to kernel default (``beam_size_um / 2``).
    friedel_symmetric_scan_filter : bool
        **Defaults to False (single-sided)** to match the C indexer's
        physics. The OR-form
        ``(|s_proj − ypos| < tol) OR (|−s_proj − ypos| < tol)`` was
        once the default but was wrong physics: it accepts spots that
        could be Friedel pairs of OTHER voxels' grains, which doesn't
        correspond to "is THIS voxel in the beam when THIS spot was
        observed." The OR-form is kept available as an opt-in for
        experimental modes (e.g. sinogram cell masking,
        ``pf_MIDAS.py:242``).
    voxel_grid : "positions" | "symmetric"
        ``"positions"`` (default) is the historical grid, sorted positions x
        sorted positions, so the grid IS the scanned square. ``"symmetric"``
        spans ``[-R, R]`` around the rotation axis at the scan step, with
        ``R = max |position|``. It is what a HALF scan needs (360 deg
        rotation, dty covering one side of the axis, the ESRF nanoscope
        layout), where no product of the measured positions covers the
        sample. Positions must then be measured FROM the rotation axis.
        The grid is written once per layer to ``VoxelGrid.txt`` and handed
        to the C indexer as ``VoxelGridFile``.
    coverage_aware_completeness : bool
        C indexer ``PFCoverageAwareCompleteness``: a predicted spot counts
        toward completeness only if a measured scan position lies within the
        beam window of where the voxel is lit at that spot's omega. Required
        for half scans (otherwise every off-axis voxel scores ~0.5 against
        reflections that were never recordable). Off by default: it also
        changes full-scan voxels outside the scanned disc.
    """

    scan_mode: ScanMode
    n_scans: int
    scan_positions: np.ndarray
    beam_size_um: float
    scan_pos_tol_um: float = 0.0
    friedel_symmetric_scan_filter: bool = False
    voxel_grid: str = "positions"
    coverage_aware_completeness: bool = False

    def __post_init__(self) -> None:
        self.scan_positions = np.asarray(self.scan_positions, dtype=np.float64).ravel()
        if self.scan_positions.shape[0] != self.n_scans:
            raise ValueError(
                f"ScanGeometry.scan_positions has {self.scan_positions.shape[0]} "
                f"entries but n_scans={self.n_scans}"
            )
        if self.scan_mode == "ff" and self.n_scans != 1:
            raise ValueError(
                f"ScanGeometry.scan_mode='ff' requires n_scans=1, got {self.n_scans}"
            )
        if self.scan_mode == "pf" and self.n_scans < 2:
            raise ValueError(
                f"ScanGeometry.scan_mode='pf' requires n_scans>=2, got {self.n_scans}"
            )
        if self.beam_size_um < 0:
            raise ValueError("ScanGeometry.beam_size_um must be >= 0")
        if self.scan_pos_tol_um < 0:
            raise ValueError("ScanGeometry.scan_pos_tol_um must be >= 0")
        if self.voxel_grid not in ("positions", "symmetric"):
            raise ValueError(
                f"ScanGeometry.voxel_grid must be 'positions' or 'symmetric', "
                f"got {self.voxel_grid!r}"
            )

    def voxel_grid_axis(self) -> np.ndarray:
        """1-D voxel-centre coordinates (um) along x and along y.

        ``"positions"``: the sorted scan positions (the historical grid).
        ``"symmetric"``: ``k * step`` for ``k = -n..n``, ``n = round(R/step)``,
        ``R = max |position|``, ``step`` = median spacing of the sorted
        positions. Centred on the rotation axis (position 0), so voxel
        centres need not coincide with scan positions.
        """
        pos = np.sort(self.scan_positions)
        if self.voxel_grid == "positions":
            return pos
        step = float(np.median(np.diff(pos)))
        if not step > 0:
            raise ValueError("symmetric voxel grid needs distinct scan positions")
        n = int(round(float(np.max(np.abs(pos))) / step))
        return np.arange(-n, n + 1, dtype=np.float64) * step

    def voxel_grid_xy(self) -> np.ndarray:
        """(nVoxels, 2) voxel centres in the C indexer's order:
        voxel ``v = i * n + j`` has ``x = axis[i]``, ``y = axis[j]``
        (IndexerUnified.c, positions x positions branch)."""
        ax = self.voxel_grid_axis()
        return np.stack(np.meshgrid(ax, ax, indexing="ij"), axis=-1).reshape(-1, 2)

    @property
    def n_grid(self) -> int:
        """Voxels per side of the (square) voxel grid. Equals ``n_scans`` for
        the historical ``"positions"`` grid; NOT in general for ``"symmetric"``."""
        return int(self.voxel_grid_axis().shape[0])

    @classmethod
    def ff(cls, *, beam_size_um: float = 0.0) -> "ScanGeometry":
        """The FF-HEDM degenerate case: 1 scan position at origin, tol 0."""
        return cls(
            scan_mode="ff",
            n_scans=1,
            scan_positions=np.zeros(1, dtype=np.float64),
            beam_size_um=beam_size_um,
            scan_pos_tol_um=0.0,
            friedel_symmetric_scan_filter=False,
        )

    @classmethod
    def pf_uniform(
        cls,
        *,
        n_scans: int,
        scan_step_um: float,
        beam_size_um: float,
        start_um: Optional[float] = None,
        scan_pos_tol_um: float = 0.0,
        friedel_symmetric_scan_filter: bool = False,
        voxel_grid: str = "positions",
        coverage_aware_completeness: bool = False,
    ) -> "ScanGeometry":
        """Construct a PF scan geometry from uniform step parameters.

        Default centers positions on 0: ``start_um = -(n_scans-1)*step/2``.
        """
        if start_um is None:
            start_um = -(n_scans - 1) * scan_step_um / 2.0
        positions = start_um + np.arange(n_scans, dtype=np.float64) * scan_step_um
        return cls(
            scan_mode="pf",
            n_scans=n_scans,
            scan_positions=positions,
            beam_size_um=beam_size_um,
            scan_pos_tol_um=scan_pos_tol_um,
            friedel_symmetric_scan_filter=friedel_symmetric_scan_filter,
            voxel_grid=voxel_grid,
            coverage_aware_completeness=coverage_aware_completeness,
        )

    @property
    def is_ff(self) -> bool:
        return self.scan_mode == "ff"

    @property
    def is_pf(self) -> bool:
        return self.scan_mode == "pf"


# ---------------------------------------------------------------------------
# Refinement, reconstruction, fusion, EM, seeding — per-stage knob bundles
# ---------------------------------------------------------------------------


@dataclass
class RefinementConfig:
    """Per-voxel refinement knobs.

    The PF refinement has two position modes, locked in P0 audit §1e:

    - ``"fixed"`` (default): voxel position is locked to the scan grid.
      Bit-or-tolerance parity gate vs C ``FitOrStrainsScanningOMP`` at
      P5.
    - ``"voxel_bounded"``: position is jointly optimized inside
      ``voxel_center ± beam_size/2``. New functionality, no C parity
      reference; tested against synthetic ground truth.

    Refinement runs ``midas_fit_grain.refine`` in ``mode="c_recipe"`` — the
    ported C staged recipe (per-grain-independent batched LM + IRLS). The old
    default ``all_at_once`` (one joint fit over orientation, position and
    strain, association frozen at entry) is kept only for reproducing a
    pre-0.8 run: it lands ~40 um from the c-omp refiner where c_recipe lands
    1.25 um, and on the datasetA Ni layer it left the median |dposition| at
    205.8 um against c_recipe's 11.6 um (null 11.0).
    """

    position_mode: RefinePositionMode = "fixed"
    solver: RefineSolver = "lbfgs"
    loss: RefineLoss = "full3d"      # full 3D loss (y,z,ω); 2D 'pixel' disabled
    mode: RefineMode = "c_recipe"

    # Precision for the FF refiner. Deliberately NOT inherited from the run's
    # global ``dtype``: ``cli._resolve_dtype`` maps ``--dtype auto`` to float32
    # on cuda/mps for throughput, which is fine for peak fitting.
    #
    # History, because the reason changed: fp32 refinement was found leaving
    # every grain on its seed position — median |Δposition| vs the C reference
    # `FitPosOrStrainsOMP` of 158.2 µm, against 13.4 µm for fp64, on the
    # 1-ID GE5 Au3 scan (2026-07-30). That was first read as a precision
    # limit. It is not: the root cause was PARAMETER SCALING. L-BFGS applies
    # one step length to the concatenated (position, orientation, lattice)
    # vector, and the fixed ``pos_scale = 100`` left the orientation gradient
    # ~1500× the position gradient, so position advanced ~1500× less per step
    # — resolvable in fp64, buried under fp32's ~1e-4 gradient rounding noise.
    # ``midas_fit_grain.refine_block`` now derives ``pos_scale`` from the
    # entry gradient so the blocks are balanced, after which fp32 recovers to
    # 0.003–0.005 µm on the synthetic fixture (from 154 / 68 / 30 µm).
    #
    # Since verified on the real dataset (1-ID GE5 Au3, 189 C-indexer seeds,
    # against the C reference `FitPosOrStrainsOMP`):
    #
    #   config                        median |Δposition| vs C   DiffPos median
    #   fp32, fixed pos_scale=100              158.24 µm            231.9
    #   fp64, fixed pos_scale=100               13.38 µm            199.07
    #   fp32, auto pos_scale                    13.65 µm            196.94
    #   fp64, auto pos_scale                    13.96 µm            199.11
    #                                        (C reference itself:   193.89)
    #
    # So with the equilibration fix fp32 is as good as fp64 — marginally
    # better on DiffPos — and 2-3x faster (5 s vs 11 s cpu; whole-pipeline
    # refinement 16.4 s at fp64, down from 51.9 s before the fix, since
    # balancing the blocks also speeds convergence).
    #
    # float64 is kept as the default because it is cheap at this scale and is
    # the conservative choice; the remaining |Δ| vs C is dominated by the
    # genuine position ambiguity (candidates spanning ~500 µm at completeness
    # 1.0), not by precision. Set "float32" for throughput on large runs —
    # that is now a supported trade, not a correctness risk.
    dtype: Dtype = "float64"
    # Sigmoid box-bound reparameterization (torch-native, autograd).
    # Bounds the optimizer around the seed so it cannot drift to
    # alternative minima; preserves device portability (no scipy).
    use_bounds: bool = False
    bound_euler_deg: float = 5.0
    bound_lat_abc_pct: float = 0.01
    bound_lat_angle_deg: float = 2.0


@dataclass
class ReconConfig:
    """Tomographic reconstruction knobs (PF-only)."""

    do_tomo: bool = True
    method: ReconMethod = "fbp"
    mlem_iter: int = 50
    osem_subsets: int = 4
    sino_type: SinoType = "raw"
    sino_source: SinoSource = "tolerance"
    sino_conf_min: float = 0.5            # MIDAS_PF_SINO_CONF_MIN
    sino_scan_tol_um: float = 1.5         # MIDAS_PF_SINO_SCAN_TOL
    # Tolerance-mode spot-to-sinogram window (deg). <= 0 => 2 x |OmegaStep| from
    # paramstest.txt (1.0 if OmegaStep is absent). The old fixed 1 deg admitted
    # unrelated same-ring spots: on ESRF ma5608 (OmegaStep 0.124) a grain's own
    # spots sit within |d_omega| p90 0.26 / |d_eta| p95 0.10 deg of its row, and
    # 0.25-0.35 deg cut out-of-support sinogram cells 0.49 -> 0.33.
    sino_tol_ome_deg: float = -1.0
    sino_tol_eta_deg: float = -1.0
    # Concentration filter: zero sino rows carrying less than this fraction
    # of their intensity on the grain's own fitted sinusoid, into an extra
    # ``sinos_clean_*.bin`` variant. 0.0 ⇒ off (no extra file emitted).
    # 0.35 is the calibrated working value (20-ID pf_nf709 set A).
    sino_conc_threshold: float = 0.0
    sino_conc_min_band_um: float = 4.0    # floor on the acceptance band
    # Warn when a grain's sinogram rows light up more than this fraction of
    # the scan line: it fills or exceeds the scanned field, so its shape is
    # not recoverable. Diagnostic only — the grain stays in the grain-ID
    # competition, because excluding it was measured to be far worse.
    # 0.0 disables the check.
    out_of_field_occupancy: float = 0.65
    cull_min_size: int = 0                # drop CCs smaller than this many voxels
    # Per-candidate matched-spot brightness (Output/CandidateBrightness.npz,
    # diagnostics/candidate_brightness.py). The indexer is intensity-blind, so
    # a dim orientation can tie with the grain that is there; this records how
    # bright each candidate's spots are. Needs the per-scan CSVs; skipped with
    # a warning if they are missing.
    candidate_brightness: bool = True
    # Opt-in: among candidates within this completeness margin of a voxel's
    # best, the one with the brightest matched spots wins. 0.0 = off (the
    # indexer's rule). Not validated on a phantom yet -- see LAB_NOTEBOOK.
    brightness_tiebreak_margin: float = 0.0
    # (n_scans, n_scans) .npy/.tif on the pf voxel grid, nonzero = sample (e.g. from a tomogram:
    # ``python -m midas_pipeline.recon.sample_mask``). Reconstructions are zeroed outside it, so vacuum
    # voxels get label -1, and the method="all" quality report is restricted to it. None = no mask.
    sample_mask: Optional[str] = None


@dataclass
class FusionConfig:
    """Bayesian fusion + Potts ICM smoothing (PF-only)."""

    enable_bayesian: bool = False
    max_ang_deg: float = 1.0
    # Opt-in, 0 = off (C parity). Merge find_grains unique grains whose representative orientations are
    # within this many degrees, so process_spots' unique-only filter does not starve near-duplicate
    # (sibling) grains; 1.0 removed every nr < 30 grain on 20-ID-E Fe9Cr (28 % of solved voxels).
    sibling_merge_deg: float = 0.0
    min_conf: float = 0.5
    cw_potts_lambda: float = 0.0          # 0 ⇒ disabled
    cw_potts_max_iter: int = 30
    cw_potts_conf_floor: float = 0.05


@dataclass
class EMConfig:
    """EM spot-ownership refinement (PF-only, optional)."""

    enable: bool = False
    iter: int = 50
    sigma_init: float = 5.0
    sigma_min: float = 0.5
    sigma_decay: float = 0.95
    refine_orientations: bool = False
    opt_steps: int = 50
    lr: float = 1e-3


@dataclass
class SoftAttributionConfig:
    """Soft beam attribution (P6/P7 of the V-map plan).

    When ``enable=True``, the indexer's binary scan-position filter is
    replaced by a continuous weight function and the sinogen stage also
    emits a sum-pooled ``sinos_softsum_*.bin`` variant.  Both default to
    off to preserve bit-exact C parity.
    """

    enable: bool = False
    profile: str = "gaussian"          # "tophat" | "gaussian" | "tophat-ramp"
    fwhm_um: float = 0.0               # 0 ⇒ default to scan.beam_size_um
    tophat_fall_off_um: float = 0.0    # smooth ramp added past beam half-width
    truncate_at_um: float = 0.0        # 0 ⇒ no truncation (Gaussian tails kept)
    omega_sigma_deg: float = 0.0       # 0 ⇒ sinogen uses uniform weights


@dataclass
class VoxelCleanupConfig:
    """Missing-spot directionality voxel-grid cleanup (PF only). OFF by default.

    Removes/reassigns mis-indexed voxels (lone juts, orphans, small fragments)
    after find_grains. Validated for small/compact/tightly-supported grains; a
    safe near no-op on large spread grains. See
    ``midas_pipeline.voxel_cleanup`` + dev/paper/MISSING_SPOT_DIRECTIONALITY_CLEANUP.md.
    """
    run: bool = False
    score_threshold: float = 0.30      # min geometry-miss fraction to act
    max_same_neighbours: int = 1       # connectivity gate (isolated/jutting only)
    max_iters: int = 8                 # iterate-to-fixed-point cap
    occ_min_count: int = 2             # sinogram-cell occupancy threshold (built-in LOO)
    action: str = "reassign"           # "reassign" (to majority neighbour) | "remove"


@dataclass
class VMapConfig:
    """V-map foundation knobs (P8 of the V-map plan).

    Drives the ``calc_radius`` and ``refine_vmap`` stages.  Defaults are
    chosen so existing pipelines that don't enable ``run`` skip the new
    work entirely.
    """

    run: bool = False
    crystal_cif: Optional[str] = None              # path to a CIF for I_theory
    wavelength_A: float = 0.0                       # 0 ⇒ read from scan
    polarization: float = 0.5
    two_theta_max_deg: float = 0.0                  # 0 ⇒ infer from rings
    two_theta_tol_deg: float = 0.05
    # Refinement
    refine_K: bool = True                           # default: closed-form init + LBFGS K
    refine_V: bool = True
    refine_mu: bool = False
    refine_beam: bool = False
    use_absorption: bool = False
    element: str = ""                               # for absorption (μ via NIST)
    max_iter: int = 80
    loss_kind: str = "log_l2"                       # "log_l2" | "huber_log"
    tolerance: float = 1e-8
    # Gauge/Tikhonov penalty on log(V). The forward model is exactly
    # invariant under V→cV, K→K/c, so joint V+K refinement has a flat loss
    # direction the optimizer drifts along (V→∞, K→0). This pins mean V→1 and
    # well-conditions under-constrained voxels. 0 disables (e.g. when refine_K
    # is False, K already fixes the scale so no gauge term is needed).
    v_gauge_reg: float = 1e-2
    # Beam–voxel weight geometry: "center" (voxel-centre projection + fixed
    # box footprint, the original model) or "siddon" (exact overlap with the
    # rotated-square trapezoidal footprint; reduces ω-dependent streaking).
    beam_geometry: str = "center"
    # Soft multi-grain attribution: most PF spots are matched by voxels of >1
    # grain. When True, a spot's intensity is blended across its candidate
    # grains (weight ∝ matched-voxel count) instead of forced onto one grain.
    soft_grain_attribution: bool = False
    # Diagnostics (P9) — figures + tables under ``<layer_dir>/diag/``.
    emit_diagnostics: bool = True
    diag_axes: tuple = (0, 1)                       # which lab axes for V-map 2-D image
    # Beam-voxel projection mode (P5): ``"pf"`` xy rotation, ``"z"`` FF height
    # scan, ``"none"`` FF compact (every grain voxel fully in beam).
    # ``"auto"`` (default) picks "pf" for ``scan_mode=='pf'`` and "none" for FF.
    scan_axis: str = "auto"


@dataclass
class GrainGeometryConfig:
    """Grain-based geometry refinement (FF only). OFF by default.

    Powder/calibrant calibration is structurally blind to ``tx`` (in-plane
    detector rotation about the beam) — symmetric rings are invariant under it.
    After a first FF reconstruction (run with ``tx=0``), this stage refines
    ``tx`` (and optionally ``Wedge``) from the recovered single-crystal grain
    spots via ``midas_joint_ff_calibrate.grain_refine`` and writes a corrected
    paramstest. The user (or a second pipeline pass) then re-runs from the
    ``transforms`` stage with the corrected geometry. See
    ``project_ff_tx_grain_calibration``.
    """
    run: bool = False
    refine_params: tuple = ("tx",)          # grain-tx blocks; Wedge comes from friedel_wedge
    # Measure the absolute rotation-axis Wedge (and the OmegaStep scale) from
    # Friedel pairs before refining tx; grain-tx then runs with that Wedge
    # pinned. grain-tx (Y,Z loss, frozen grain poses) recovers only part of a
    # wedge per pass; Friedel pairs measure it absolutely in one.
    friedel_wedge: bool = True
    write_omega_step: bool = False          # also write the Friedel OmegaStep
    kind: str = "angular"                   # eta-sensitive: "angular" | "internal_angle"
    max_grains: int = 50                    # highest-confidence grains to use
    max_iter: int = 50
    two_theta_max_deg: float = 20.0
    refine_strain: bool = True              # free per-grain lattice (absorbs strain)
    # Output paramstest for the re-run. Relative names resolve under layer_dir;
    # default keeps the original paramstest.txt intact.
    out_name: str = "paramstest_graintx.txt"


@dataclass
class SeedingConfig:
    """Indexer seeding mode.

    ``"merged-ff"`` runs four sub-stages (align → merge_all → ff_index →
    handoff) before the per-voxel indexing pass. See plan §9.
    """

    mode: SeedingMode = "unseeded"
    grains_file: Optional[str] = None
    mic_file: Optional[str] = None

    # merged-ff sub-args (ignored unless mode == "merged-ff")
    merged_align_method: AlignMethod = "ring-center"
    merged_ref_scan: int = -1             # -1 ⇒ n_scans // 2
    merged_min_nhkls: int = -1            # -1 ⇒ MinNHKLs // 2
    merged_tol_px: float = -1.0           # -1 ⇒ 2 * pixel_size
    merged_tol_ome: float = -1.0          # -1 ⇒ 2 * omega_step

    # Null-gated seed augmentation (mode "ff"): the merged-FF layer that made
    # grains_file. When set, the seeding stage builds augment_null_runs
    # omega-shuffled copies of it, indexes them identically, and adds back
    # merged-FF orientations the seed cut dropped whose completeness beats
    # every shuffled one (midas_pipeline.seeding.augment). None = off.
    augment_ff_layer: Optional[str] = None
    augment_null_runs: int = 1

    def __post_init__(self) -> None:
        if self.grains_file:
            self.grains_file = str(Path(self.grains_file).resolve())
        if self.mic_file:
            self.mic_file = str(Path(self.mic_file).resolve())
        if self.augment_ff_layer:
            self.augment_ff_layer = str(Path(self.augment_ff_layer).resolve())


@dataclass
class LayerSelection:
    """Inclusive layer range (FF-style multi-layer scans)."""

    start: int = 1
    end: int = 1

    def __post_init__(self) -> None:
        if self.start < 1:
            raise ValueError("LayerSelection.start must be >= 1")
        if self.end < self.start:
            raise ValueError("LayerSelection.end must be >= start")

    def layers(self) -> list[int]:
        return list(range(self.start, self.end + 1))


@dataclass
class MachineConfig:
    """Dispatch target (parsl cluster name + node count)."""

    name: str = "local"
    n_nodes: int = 1


# ---------------------------------------------------------------------------
# PipelineConfig — top-level frozen-by-convention dataclass
# ---------------------------------------------------------------------------


@dataclass
class PipelineConfig:
    """The single source of truth for a pipeline run.

    Constructable explicitly from a notebook or via the CLI. Field
    additions are safe; renaming or removing fields breaks parallel
    streams — coordinate before touching.
    """

    # Required
    result_dir: str
    params_file: str
    scan: ScanGeometry

    # Detector discovery
    zarr_path: Optional[str] = None
    detectors_json: Optional[str] = None
    # Multi-detector: panels that overlap record one reflection twice. The
    # overlap is always measured and written to PanelOverlap.csv; True also
    # drops one record of each duplicate pair (cross_det_merge).
    dedup_panels: bool = False
    # Multi-detector: each panel zip is read as built and never refreshed from
    # Parameters.txt. Preflight stops when the file sets a scan-level key
    # (Wedge, OmegaStart, ...) to a value a zip does not hold; True runs on the
    # zip values and only warns.
    accept_zip_params: bool = False
    # Multi-detector: which spots seed the indexer. "auto" (default) = every
    # spot of every ring inside the omega window; a list of ring numbers = those
    # rings; "transforms" = the single ring transforms chose (the old behaviour).
    # A panel layout shows only a few spots of any one ring per grain, and
    # process_grains drops a cluster with fewer than MinNrSpots seeds, so one
    # ring starves grains that are perfectly well measured (measured: 28 of 30
    # standoff grains and 37 of 40 hydra grains with one ring, 30 of 30 and 40
    # of 40 on every seed tried with all rings).
    seed_rings: Union[str, Sequence[int]] = "auto"

    # Sub-configs
    refinement: RefinementConfig = field(default_factory=RefinementConfig)
    recon: ReconConfig = field(default_factory=ReconConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    em: EMConfig = field(default_factory=EMConfig)
    seeding: SeedingConfig = field(default_factory=SeedingConfig)
    soft_attribution: SoftAttributionConfig = field(default_factory=SoftAttributionConfig)
    vmap: VMapConfig = field(default_factory=VMapConfig)
    grain_geometry: GrainGeometryConfig = field(default_factory=GrainGeometryConfig)
    voxel_cleanup: VoxelCleanupConfig = field(default_factory=VoxelCleanupConfig)
    layer_selection: LayerSelection = field(default_factory=LayerSelection)
    machine: MachineConfig = field(default_factory=MachineConfig)

    # Compute
    n_cpus: int = 16
    # peakfit's process count -- the ONLY consumer of this field. 0 means
    # "follow n_cpus", which is resolved in __post_init__. It used to default
    # to a hardcoded 4, so `--n-cpus 96` left the longest stage of an FF run on
    # 4 processes with nothing said in the log.
    n_cpus_local: int = 0
    device: Device = "cuda"
    dtype: Dtype = "float64"

    # Resume / staging
    resume: ResumeMode = "auto"
    resume_from_stage: Optional[str] = None
    only_stages: list[str] = field(default_factory=list)
    skip_stages: list[str] = field(default_factory=list)

    # Indexer
    indexer_group_size: int = 4
    shard_gpus: Optional[str] = None
    # Backend selector for the indexing stage (Phase 7 of the unified
    # midas_indexer rollout).
    #   "c-omp"   — default. Shell out to the bundled unified C binary
    #               (midas_indexer, built by scikit-build-core at pip-install
    #               time). Required: midas-index installed with a working
    #               OpenMP toolchain; otherwise backend_c.available()
    #               returns False and the stage raises.
    #
    # "python" (in-process Python+numba+torch) is NO LONGER SELECTABLE — see
    # _require_comp_backends. It is listed here only so this comment is not
    # read as an omission: there is no GPU indexing path, and the fp64 parity
    # gate that used to justify one is not a production mode.
    indexer_backend: str = "c-omp"

    # Refinement backend (FF + PF): "c-omp" ONLY — see _require_comp_backends.
    #   "c-omp"   — Bundled unified C binary `midas_fitgrain` (FitUnified):
    #               vendored Nelder-Mead, shared forward; FF refines position,
    #               PF fixes it. Requires midas-fit-grain installed with OpenMP.
    #
    # This defaulted to "python" (in-process PyTorch, GPU/MPS). That default
    # was a trap: `--indexer-backend c-omp` alone reads as "the run is on the
    # C path", while refinement silently went to torch/CUDA and failed in ways
    # that cost two ~90-minute re-indexes to notice. The Python refiner is also
    # known-broken. No GPU backend for indexing or refinement, in either scan
    # mode, ever.
    refine_backend: str = "c-omp"

    # Process-grains (FF mode only — see plan §3d)
    # c_parity, not spot_aware. Adjudicated against EBSD on shade_LSHR layer 1
    # (one refiner output, MinNrSpots 3 + Completeness 0.7, one-to-one matching
    # at 1 deg / 15 um against 4328 segmented EBSD grains):
    #
    #   C ProcessGrains  3491 grains  precision 79.8%  recall 64.3%
    #   c_parity         3492 grains  precision 79.8%  recall 64.4%
    #   spot_aware       4128 grains  precision 68.2%  recall 65.0%
    #
    # Of the 691 grains spot_aware adds over c_parity, 7.2% have an EBSD
    # partner against 80.4% for the shared population; their DiffPos median is
    # 387 um against 121. It buys +0.1 pp of recall for -11.6 pp of precision.
    process_grains_mode: ProcessGrainsMode = "c_parity"

    # Raw-data overrides
    raw_dir: Optional[str] = None

    # FF-mode seeding (NF→FF grain seed handoff and explicit GrainsFile).
    # Resolution order per layer N:
    #   1. ``nf_result_dir/GrainsLayer{N}.csv`` if it exists,
    #   2. ``grains_file`` (one file for all layers),
    #   3. no seed (full indexer search).
    grains_file: Optional[str] = None
    nf_result_dir: Optional[str] = None

    # N7: per-stage device override for binning ("" = inherit --device).
    # The pair expansion in binning OOMs on GPU long before anything else
    # at dense-PF scale (the Ni run moved the whole tail to CPU for this)
    # — binning is a natural CPU stage on big data.
    binning_device: str = ""

    # PF per-scan fan-out (N5/N6). 1 = serial (legacy behaviour; per-scan
    # claims are still taken so two independent runners never
    # double-process a scan). scan_workers parallelises peakfit +
    # transforms across scans (peakfit round-robins CUDA devices and
    # splits n_cpus_local between workers); zip_workers parallelises the
    # I/O-bound zip_convert subprocesses.
    scan_workers: int = 1
    zip_workers: int = 1

    # N11: separate "raw read dir" from "scan work dir". By default the
    # per-scan working dir (zip_convert mkdirs, Temp/, per-scan CSVs) is
    # the raw scan dir under RawFolder — which fails on read-only
    # collaborator data. When set, work dirs are created here instead
    # (symlink-farm-free equivalent of the Ni-run workaround).
    scan_work_dir: Optional[str] = None

    # Ingestion
    num_frame_chunks: int = -1
    preproc_thresh: int = -1
    convert_files: bool = True

    # ESRF Bliss raw data (pf): build the per-scan .MIDAS.zip from a Bliss
    # master + Lima files instead of from per-scan raw folders. The omega sign
    # is never guessed: give bliss_omega_sign, or bliss_omega_ref_raw (zips of
    # another layer of the same experiment) to pin it frame by frame. See
    # midas_pipeline.bliss_ingest.
    bliss_master: Optional[str] = None
    bliss_omega_sign: Optional[int] = None
    bliss_omega_offset: float = 0.0
    bliss_omega_ref_raw: Optional[str] = None
    bliss_allow_offset: bool = False
    bliss_mask_from: Optional[str] = None
    bliss_detector: str = "eiger"

    # zip_convert reuses any existing .MIDAS.zip, and every downstream stage
    # reads geometry from the ZARR rather than from Parameters.txt -- so
    # editing tx/Lsd/BC and re-running into the same result folder used to keep
    # the OLD value silently. When true, zip_convert re-reads the parameter
    # file and rewrites the analysis parameters that differ (never the ones the
    # stored frames depend on -- those raise). force_param_refresh proceeds
    # even when a changed key invalidates a stage output that already exists.
    refresh_params: bool = True
    force_param_refresh: bool = False

    file_name: Optional[str] = None
    num_files_per_scan: int = 1
    normalize_intensities: int = 2
    do_peak_search: int = 1
    one_sol_per_vox: bool = True
    peak_fit_gpu: bool = False             # midas-peakfit torch backend

    # Input-uncertainty propagation (UQ). OFF unless uq=True: a run without it
    # is the legacy routine, whatever the archive holds. With uq=True a
    # per-pixel 1-sigma map is carried through peakfit -> merge -> fit_setup
    # (AllPeaks_PS_cov.bin, MergedSpotsSigma.csv, SpotsSigma.csv); run
    # ``midas-pipeline uq`` afterwards for GrainsUQ.csv. Sigma source, in
    # order: sigma_const / abs_error_bound; sigma_file (HDF5 or .npy/.npz,
    # dataset sigma_dataset); the archive's sigma_dataset (default
    # exchange/sigma) -- copied in from the raw HDF5 when the archive is built
    # from raw HDF5 frames; an abs_error_bound / sigma_const attribute.
    uq: bool = False
    sigma_file: Optional[str] = None
    sigma_dataset: Optional[str] = None
    sigma_const: Optional[float] = None
    abs_error_bound: Optional[float] = None
    input_sigma_mc: int = 16
    input_sigma_mc_max_iter: int = 30

    # sr-midas
    run_sr: bool = False
    srfac: int = 8
    sr_config_path: str = "auto"
    save_sr_patches: bool = False
    save_frame_good_coords: bool = False

    # Consolidation
    generate_h5: bool = False

    # Validation
    skip_validation: bool = False
    strict_validation: bool = False
    # Skip the pre-run input-existence check (preflight). For synthetic
    # orchestration tests that drive the stage machinery with stub inputs;
    # NOT for real runs -- preflight is what stops a mistyped --params or a
    # wrong RawFolder from silently producing an empty result directory.
    skip_preflight: bool = False

    # Misc
    log_level: str = "INFO"

    def _require_comp_backends(self) -> None:
        """Indexing and refinement are c-omp only; anything else is fatal.

        Enforced here rather than only in the CLI so that a config built
        programmatically — a script, a notebook, a test — cannot reach a
        non-c-omp backend either.
        """
        if self.indexer_backend not in _COMP_ONLY_BACKENDS:
            raise ValueError(_backend_error("indexer", self.indexer_backend))
        if self.refine_backend not in _COMP_ONLY_BACKENDS:
            raise ValueError(_backend_error("refine", self.refine_backend))

    def __post_init__(self) -> None:
        self._require_comp_backends()
        self.result_dir = str(Path(self.result_dir).resolve())
        self.params_file = str(Path(self.params_file).resolve())
        if self.zarr_path:
            self.zarr_path = str(Path(self.zarr_path).resolve())
        if self.detectors_json:
            self.detectors_json = str(Path(self.detectors_json).resolve())
        if self.raw_dir:
            self.raw_dir = str(Path(self.raw_dir).resolve())
        if self.grains_file:
            self.grains_file = str(Path(self.grains_file).resolve())
        if self.nf_result_dir:
            self.nf_result_dir = str(Path(self.nf_result_dir).resolve())
        if self.resume == "from" and not self.resume_from_stage:
            raise ValueError("resume='from' requires resume_from_stage")
        if self.process_grains_mode == "spot_aware":
            raise ValueError(_SPOT_AWARE_DISABLED)
        if self.resume_from_stage and self.resume != "from":
            self.resume = "from"
        if self.layer_selection is None:
            self.layer_selection = LayerSelection()
        _sig_given = [n for n in ("sigma_file", "sigma_dataset", "sigma_const",
                                  "abs_error_bound") if getattr(self, n) is not None]
        if _sig_given and not self.uq:
            raise ValueError(
                f"{', '.join(_sig_given)} given but uq is off; add --uq to "
                f"propagate input uncertainty (without it the run is the "
                f"legacy routine and would silently ignore them)")
        if self.sigma_file:
            self.sigma_file = str(Path(self.sigma_file).resolve())
        # peakfit is the long pole of an FF run; make it honour n_cpus unless
        # the caller deliberately set a different local count.
        if self.n_cpus_local <= 0:
            self.n_cpus_local = max(1, self.n_cpus)
        # Cross-config sanity: PF-only sub-configs must not be enabled in FF mode.
        if self.scan.is_ff and self.recon.do_tomo:
            # Soft: tomography is meaningless in FF; disable silently.
            self.recon = ReconConfig(do_tomo=False, method=self.recon.method)
        # sr-midas: fail fast, not mid-pipeline after zip_convert/hkl already
        # ran. (The original ff_MIDAS.py-era shim had this check
        # (validate_sr_midas_flags); it was dropped when ported into this
        # package and midas_ff_pipeline — neither restored it.)
        if self.run_sr:
            try:
                import sr_midas  # noqa: F401
            except Exception as e:
                raise ValueError(
                    "run_sr=True but sr-midas is not installed/importable "
                    f"({e}). Install it (`pip install sr-midas`) or drop "
                    "--run-sr."
                ) from e

    # --- Convenience -------------------------------------------------

    @property
    def result_path(self) -> Path:
        return Path(self.result_dir)

    @property
    def is_ff(self) -> bool:
        return self.scan.is_ff

    @property
    def is_pf(self) -> bool:
        return self.scan.is_pf

    def layer_dir(self, layer_nr: int) -> Path:
        return self.result_path / f"LayerNr_{layer_nr}"

    def merged_ref_scan(self) -> int:
        """Resolve the -1 sentinel to n_scans // 2 at use-site."""
        ref = self.seeding.merged_ref_scan
        return ref if ref >= 0 else self.scan.n_scans // 2


# ---------------------------------------------------------------------------
# Scan-mode sniffing from a legacy MIDAS parameter file
# ---------------------------------------------------------------------------


def sniff_scan_mode_from_paramfile(path: str | Path) -> ScanMode:
    """Heuristic: ``nScans > 1`` or scanning keys present → 'pf', else 'ff'.

    Used by the CLI when ``--scan-mode`` is omitted. Not authoritative —
    if the caller knows otherwise they should pass ``--scan-mode``
    explicitly.
    """
    p = Path(path)
    if not p.exists():
        return "ff"
    n_scans = 1
    has_scanning_key = False
    for line in p.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        key = parts[0]
        if key == "nScans" and len(parts) >= 2:
            try:
                n_scans = int(parts[1])
            except ValueError:
                pass
        if key in {"BeamSize", "ScanPosTol", "px", "ScanStep"}:
            has_scanning_key = True
    if n_scans > 1:
        return "pf"
    if has_scanning_key and n_scans > 1:
        return "pf"
    return "ff"


def read_scan_geometry_from_paramfile(path: str | Path) -> Optional[dict]:
    """Extract scan-geometry knobs from a paramstest.txt for ScanGeometry.pf_uniform.

    Returns a dict with the keys ScanGeometry.pf_uniform takes, or None
    when the file is missing or contains no scanning keys. Used by the
    CLI to default ``--n-scans`` / ``--scan-step`` / ``--beam-size`` from
    the params file so the user doesn't have to repeat them on the command
    line. CLI flags override anything sniffed here.

    Keys recognised (matches the C / pf_MIDAS.py convention):
      nScans     → n_scans
      ScanStep   → scan_step_um (do NOT confuse with ``px`` — that's the
                   detector pixel pitch, a completely different number)
      BeamSize   → beam_size_um
      ScanPosTol → scan_pos_tol_um (0 ⇒ kernel defaults to BeamSize/2)
    """
    p = Path(path)
    if not p.exists():
        return None
    found = False
    out: dict = {}
    for raw in p.read_text().splitlines():
        parts = raw.split()
        if not parts:
            continue
        key = parts[0]
        if len(parts) < 2:
            continue
        token = parts[1].rstrip(";")
        try:
            if key == "nScans":
                out["n_scans"] = int(token); found = True
            elif key == "ScanStep":
                out["scan_step_um"] = float(token); found = True
            elif key == "BeamSize":
                out["beam_size_um"] = float(token); found = True
            elif key == "ScanPosTol":
                out["scan_pos_tol_um"] = float(token); found = True
        except ValueError:
            continue
    return out if found else None
