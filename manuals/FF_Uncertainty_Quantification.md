# FF-HEDM with Input Uncertainty (UQ)

**Packages:** `midas_pipeline` (`run --uq`, `uq`), `midas_peakfit`, `midas_transforms`, `midas_process_grains`, `midas_zipper`
**Applies to:** single-detector FF-HEDM layers whose pixels carry a known uncertainty (lossy compression error bound, denoiser / Gaussian-process posterior σ, known noise level)
**Units:** counts (pixel σ), micrometres, degrees, Ångströms, microstrain, MPa (MIDAS convention)

---

## 1. Introduction

A far-field reconstruction is a chain: peak fitting → merging across ω → detector-to-lab
transform → indexing → refinement. When the input pixels are uncertain, for example because
the frames went through a lossy compressor such as SZ3, every number downstream inherits that
uncertainty. UQ mode carries a **per-pixel 1-σ map** through the whole chain and reports an
error bar for every grain's position, orientation, lattice, strain and stress.

The error bar on each grain quantity has two parts:

```
σ_total = √( σ_prop² + σ_floor² )
```

* **Propagated part (σ_prop)** — computed stage by stage by linear error propagation
  (Jacobians and sandwich covariances, Monte Carlo refits for small peaks). It covers the
  smooth response: pixels change a little, fitted positions change a little.
* **Floor (σ_floor)** — measured by rerunning the reconstruction several times on inputs
  nudged by ±0.01 counts. It covers the discrete response the formulas cannot see: integer
  counts sitting exactly on the intensity threshold, or equal-valued neighbouring maxima,
  flip one way or the other, so a peak splits differently or a spot drops out. Any
  non-integer perturbation (a lossy compressor, a denoiser) triggers these flips.

Neither part is sufficient on its own; the sum is what matches the true change of the grains
(Section 9).

### Key Features
*   **Opt-in.** Without `--uq` the pipeline runs the legacy routine unchanged, even on an archive that carries a σ map.
*   **Flexible σ source.** The data file itself (default `exchange/sigma`), a separate HDF5 or NumPy file, a dataset with any name, or a single number (error bound or constant σ).
*   **Fitted values unchanged.** Peaks, spots and grains are identical with and without `--uq`; UQ only adds side files.
*   **Per-stage outputs.** Peak, merged-spot and lab-frame spot covariances are written next to the usual files, so each stage can be inspected.
*   **Per-grain table.** `GrainsUQ.csv` gives the propagated, floor and total σ for 26 grain quantities.

---

## 2. Prerequisites

1.  **MIDAS Python packages** in one environment: `midas-pipeline`, `midas-peakfit`, `midas-transforms`, `midas-process-grains`, `midas-propagate`, `midas-zipper`, `midas-stress` (stress columns), plus `h5py`.
2.  **A working FF reconstruction setup** for the layer (parameter file, calibrated geometry). UQ does not change how the layer is reconstructed; see [FF_Analysis.md](FF_Analysis.md).
3.  **A per-pixel uncertainty** from one of the sources in Section 4: a σ array with exactly the shape of the frames, or a single number.
4.  **For stress columns:** the material's elastic constants (`--material` from the `midas_stress` library, or `--cij`).

---

## 3. Workflow Overview

UQ mode is two commands. The first is the normal reconstruction with `--uq`; the second
measures the floor and writes the per-grain table.

```
           ┌──────────────── midas-pipeline run --uq ────────────────┐
 pixels ── │ peakfit ─► merge ─► fit_setup ─► index ─► refine ─► PG  │ ── Grains.csv
  + σ      │    │         │          │                                │
           │ AllPeaks_  Merged-    Spots-                              │
           │ PS_cov.bin SpotsSigma SpotsSigma.csv ──────┐              │
           └────────────────────────────────────────────┼──────────────┘
                                                        ▼
           ┌──────────────────── midas-pipeline uq ─────────────────────┐
           │ σ_prop : grain covariance from SpotsSigma.csv (sandwich)   │
           │ σ_floor: N reruns on ±0.01-count dithered copies, rms      │ ── GrainsUQ.csv
           │ σ_total = √(σ_prop² + σ_floor²); strain, stress derived    │
           └────────────────────────────────────────────────────────────┘
```

### Stage 1: Propagation through the reconstruction (`run --uq`)
Peak fitting reads the σ map frame by frame, puts it through the same flips, padding and
flood/mask scaling as the intensities, and computes a covariance for every fitted peak. The
merge carries it through the intensity-weighted average across ω; `fit_setup` carries it
through the detector geometry into lab coordinates. Indexing and refinement run exactly as
without UQ.

### Stage 2: Per-grain uncertainty (`uq`)
The propagated grain covariance is computed from each grain's spots and their lab-frame
covariances. The floor is measured from N null reruns (default 8) of the whole pipeline on
copies of the archive whose non-zero pixels are dithered by ±0.01 counts; each grain is matched
across the reruns with crystal symmetry and its rms change is the floor. Strain and stress σ are
derived from the orientation and lattice covariance.

---

## 4. Input Data: Where σ Comes From

UQ needs the **1-σ of every pixel, in raw counts**. With `--uq`, the first source found is used:

| Order | Source | Selected by | Typical use |
| :--- | :--- | :--- | :--- |
| 1 | One number for every pixel | `--abs-error-bound EB` (σ = EB/√3) or `--sigma-const S` | SZ3 absolute-error mode; one known noise level |
| 2 | A separate file: HDF5 (`.h5 .hdf5 .hdf .nxs .nx5`) or NumPy (`.npy .npz`) | `--sigma-file PATH` [`--sigma-dataset NAME`] | σ maps kept apart from the data |
| 3 | **The data file itself (default)** | dataset `exchange/sigma`, or `--sigma-dataset NAME` | σ stored next to the frames |
| 4 | An attribute on the archive's `exchange/data` | `abs_error_bound` or `sigma_const` | bound recorded when the archive was written |

If `--uq` is given and no source is found, the run stops with an error. Giving any σ option
without `--uq` is also an error, so a flag is never silently ignored.

### 4.1. The data file as the source (default)

| Data input | What happens |
| :--- | :--- |
| `.MIDAS.zip` (`--zarr`) | σ is read from `exchange/sigma` in the archive (or `--sigma-dataset`). |
| Raw HDF5 frames | While building the `.MIDAS.zip`, `zip_convert` copies the σ dataset (`exchange/sigma`, or `--sigma-dataset`) from the raw file into the archive's `exchange/sigma`, with the same file stacking and `SkipFrame` handling as the frames. |
| TIFF / GE / CBF frames | These formats cannot hold a σ map; use `--sigma-file` or a number. |

```
<name>.MIDAS.zip
├── exchange/
│   ├── data     (nFrames, NrPixelsZ, NrPixelsY)   ← frames
│   ├── sigma    (nFrames, NrPixelsZ, NrPixelsY)   ← default σ location (float32)
│   └── dark, flood, mask                          ← as usual
├── measurement/process/scan_parameters/
└── analysis/process/analysis_parameters/
```

### 4.2. Rules for any σ array

*   **Shape:** exactly the frames' 3D shape `(nFrames, NrPixelsZ, NrPixelsY)`; σ frame *i* belongs to frame *i* of the archive. Any other shape stops the run.
*   **Content:** the standard deviation σ, not the variance and not the error bound.
*   **Layout and units:** raw counts, before dark or flood correction, with no flips. MIDAS applies the frames' own transforms to it.
*   **Dataset names:** HDF5 default `exchange/sigma`; `.npz` uses the array `sigma`, or the only array in the file; a `.npy` file is the array itself. Any other name: `--sigma-dataset`.
*   **Lossy data:** store `exchange/data` as `float32` when it comes from a lossy compressor; the values are no longer integers.

### 4.3. From an error bound to σ

For a compressor with an absolute error bound `eb` (SZ3 ABS mode), the reconstruction error on
each pixel is spread evenly between −eb and +eb. The standard deviation of that uniform
distribution is

```
σ² = (1/2eb) ∫ x² dx  over [−eb, +eb]  = eb²/3      ⇒      σ = eb/√3 ≈ 0.577·eb
```

`eb` itself (the worst case) over-states σ by √3; `eb/3` (a Gaussian habit) under-states it by
√3. On thresholded detector data, SZ3 reproduces background zeros exactly, so a map with
`eb/√3` on non-zero pixels and `0` elsewhere is the faithful σ. Pixels outside peak regions
never enter a fit, so `--abs-error-bound` alone gives practically the same answer on
thresholded frames.

### 4.4. Writing a σ map into an archive

```python
import numpy as np, zarr

eb = 5.0                                    # compressor absolute error bound (counts)
# frames: float32 (nFrames, NrPixelsZ, NrPixelsY) after decompression
sigma = np.where(frames != 0, eb / np.sqrt(3), 0).astype("<f4")

root = zarr.open_group(zarr.ZipStore("sample_eb5.MIDAS.zip", mode="a"))
root["exchange"].create_dataset("sigma", data=sigma, chunks=(1,) + sigma.shape[1:])
root["exchange/sigma"].attrs["uq_model"] = "sz3_abs_uniform"   # provenance only
```

> [!NOTE]
> A zarr `ZipStore` cannot overwrite a key that already exists. To replace `exchange/data`
> with decompressed frames, build a new archive and copy the other groups across.

---

## 5. Technical Implementation Details

### 5.1. Peak fitting (`midas_peakfit`)
*   **Big peaks** (enough pixels for a well-conditioned fit): sandwich covariance at the converged fit,
    `Cov = (JᵀJ)⁻¹ JᵀΣJ (JᵀJ)⁻¹`, with the model Jacobian `J` from PyTorch forward-mode autograd
    and `Σ` the per-pixel variances. The sandwich describes the production fitter, which weights all
    pixels equally.
*   **Small peaks** (fewer than `1 + 8P + 3` pixels for `P` peaks): the linear formula is unreliable,
    so σ is the spread of K noisy refits (default 16) from the production starting point and bounds,
    capped at 30 iterations, with a small-sample (c₄) correction. The noise is seeded from the
    region's own pixels, so results are reproducible across thread and process producers.
*   **Integrated intensity:** the MIDAS integrated intensity switches background on a `peak > bg`
    test; its σ uses a smoothed step so the switch is not invisible to the propagation.
*   **Output:** `Temp/AllPeaks_PS_cov.bin`, same header as `AllPeaks_PS.bin`, 9 values per peak:
    σR [px], ση [deg], ρ(R,η), σImax, σIntegratedIntensity, σBG, χ²ν, detection margin, mode
    (0 formula, 1 shape-fixed, 2 singular, 3 Monte Carlo).

### 5.2. Merge across ω (`midas_transforms.merge`)
Delta-method propagation through the intensity-weighted average, using `MergeMap.csv`, gives a
3×3 covariance in (Y, Z, ω) per merged spot. The ω quantisation of single-frame spots
(step/√12) is reported in its own column and not mixed into the propagated σ.

### 5.3. Detector to lab (`midas_transforms.fit_setup`)
The tilt, distortion, wedge and ω-timing chain is re-evaluated in PyTorch at each spot's stored
inputs; its autograd Jacobian (the ω-timing partials are analytic) maps the merged-spot covariance
to lab coordinates. The re-evaluated positions must reproduce the stored ones to 0.001 µm, or the
stage refuses to propagate.

### 5.4. Indexing
Not propagated: the spot-to-grain assignment is a discrete choice with no derivative. Its
changes are part of the floor.

### 5.5. Grain covariance (`midas_process_grains`, used by `uq`)
Sandwich covariance of the 12 grain parameters, `(JᵀWJ)⁻¹ JᵀWΣWJ (JᵀWJ)⁻¹`, where `Σ` holds the
spots' lab covariances and `W` models the refiner's own weighting (each coordinate y, z, ω scaled
by the grain's robust residual). ω must be included: a rotation about the spin axis moves spots
only in ω. The Fisher form `(JᵀΣ⁻¹J)⁻¹` is not used; it describes an ideal σ-weighted estimator
and under-predicts the real change by 6–70×.

### 5.6. Floor (`midas_pipeline.uq`)
N copies of the archive with every non-zero pixel dithered uniformly by ±`--dither` counts
(default 0.01; `exchange/sigma` dropped so the reruns are fast) are reconstructed with the
same options. Grains are matched to the reference layer by position and misorientation with
the space-group symmetry applied on the crystal side. The floor of each quantity is the rms
change over the matched reruns; grains matched in fewer than `--min-null-matches` reruns get
the population median and are flagged. Measuring the floor on the archive actually analysed
matters: lossy data create their own near-ties, and the floor on SZ3 data was ~1.7× the
lossless floor.

### 5.7. Strain and stress
Sample-frame strain `eFab = OM · ε(latc; latc_ref) · OMᵀ` (µε, checked against `Grains.csv` to
1 µε) and stress `OM · (C : ε) · OMᵀ` (MPa, C in the crystal frame). Their propagated σ use a
central-difference Jacobian of the orientation–lattice covariance; their floor is computed
directly on every null-run grain.

---

## 6. Command-Line Arguments

### 6.1. `midas-pipeline run` — UQ arguments

All other `run` arguments are unchanged ([FF_Analysis.md](FF_Analysis.md)).

| Argument | Description | Default | Example |
| :--- | :--- | :--- | :--- |
| `--uq` | Turn input-uncertainty propagation on. Without it the run is the legacy routine. | off | `--uq` |
| `--sigma-file` | σ map in a separate HDF5 or `.npy`/`.npz` file, shape of the frames. | data file | `--sigma-file sigma.h5` |
| `--sigma-dataset` | Dataset (HDF5/zarr) or array (`.npz`) holding the σ map. | `exchange/sigma` | `--sigma-dataset entry/sigma` |
| `--abs-error-bound` | One σ = EB/√3 for every pixel. | – | `--abs-error-bound 5` |
| `--sigma-const` | One σ = S for every pixel. | – | `--sigma-const 2.9` |
| `--input-sigma-mc` | Monte Carlo refits per small peak (0 = analytic only, faster but under-predicts small-peak σ). | `16` | `--input-sigma-mc 32` |
| `--input-sigma-mc-max-iter` | Iteration cap for those refits (0 = production cap). | `30` | `--input-sigma-mc-max-iter 50` |

### 6.2. `midas-pipeline uq`

| Argument | Description | Required / Default | Example |
| :--- | :--- | :--- | :--- |
| `--params` | Parameter file of the run. | **Yes** | `--params Parameters.txt` |
| `--result` | Result directory of the `run --uq`. | **Yes** | `--result /path/to/analysis` |
| `--zarr` | The archive the layer was run on (dithered for the floor). | **Yes** | `--zarr sample.MIDAS.zip` |
| `--layer` | Layer number. | `1` | `--layer 2` |
| `--null-runs` | Null reruns for the floor (0 = propagated part only). | `8` | `--null-runs 16` |
| `--dither` | Null-run dither amplitude, counts (breaks ties only). | `0.01` | `--dither 0.01` |
| `--seed` | Seed for the dither. | `0` | `--seed 7` |
| `--min-null-matches` | Fewer matches → population-median floor, flagged. | `4` | `--min-null-matches 6` |
| `--material` | `midas_stress` stiffness library name for stress columns. | – | `--material Ni` |
| `--cij` | Elastic constants in GPa: `C11 C12 C44` (cubic) or `C11 C12 C13 C33 C44` (hexagonal). | – | `--cij 246.5 147.3 124.7` |
| `--lattice-ref` | Strain-free lattice `a b c α β γ`. | `paramstest` LatticeConstant | `--lattice-ref 3.52 3.52 3.52 90 90 90` |
| `--run-arg` | Extra argument for each null `run` (repeat; use the main run's options). UQ options (`--uq`, `--sigma-*`, `--abs-error-bound`, `--input-sigma-mc*`) are dropped automatically: null runs have no σ. | – | `--run-arg=--n-cpus --run-arg=16` |
| `--device`, `--n-cpus` | Resources for the null reruns. | `cpu`, `8` | `--n-cpus 32` |
| `--keep-null-archives` | Keep the dithered archives. | off | |

### 6.3. Stand-alone tools

| Tool | UQ arguments |
| :--- | :--- |
| `peakfit_torch` | `--input-sigma {off,on,auto}` (default `off`; `auto` = use σ if found), `--sigma-file`, `--sigma-dataset`, `--sigma-const`, `--abs-error-bound`, `--input-sigma-mc`, `--input-sigma-mc-max-iter` |
| `midas-grain-qa` | `--input-sigma {off,auto}` (default `off`; `auto` adds the sandwich σ when `SpotsSigma.csv` exists) |
| `python -m midas_zipper.ff_zip` | `-sigmaLoc NAME` (HDF5 input only): copy the σ dataset next to the frames into `exchange/sigma` |

---

## 7. Execution Examples

**σ map inside the archive (default source):**

```bash
midas-pipeline run --params Parameters.txt --result /path/to/analysis \
    --scan-mode ff --zarr /data/sample.MIDAS.zip --n-cpus 16 --uq

midas-pipeline uq --params Parameters.txt --result /path/to/analysis \
    --zarr /data/sample.MIDAS.zip --null-runs 8 --material Ni
```

**SZ3 absolute error bound given on the command line:**

```bash
midas-pipeline run ... --zarr /data/sample_eb5.MIDAS.zip --uq --abs-error-bound 5
```

**σ map in a separate HDF5 file under a custom name:**

```bash
midas-pipeline run ... --uq --sigma-file /data/sigma_maps.h5 --sigma-dataset entry/pixel_sigma
```

**Raw HDF5 frames whose file also holds the σ map:** the σ dataset is copied into the archive
when it is built.

```bash
midas-pipeline run --params Parameters.txt --result /path/to/analysis \
    --scan-mode ff --n-cpus 16 --uq --sigma-dataset measurement/sigma
```

**Without UQ** (unchanged; any σ in the data is ignored):

```bash
midas-pipeline run --params Parameters.txt --result /path/to/analysis \
    --scan-mode ff --zarr /data/sample.MIDAS.zip --n-cpus 16
```

---

## 8. Output Directory Structure

```
<result>/LayerNr_1/
├── Temp/
│   ├── AllPeaks_PS.bin            # fitted peaks (unchanged by --uq)
│   └── AllPeaks_PS_cov.bin        # [--uq] per-peak σ, 9 values per peak
├── MergedSpotsSigma.csv           # [--uq] per merged spot: σY, σZ (px), ρ, σω (deg), ...
├── SpotsSigma.csv                 # [--uq] per final SpotID: σY, σZ (µm), ρ, σω (deg), ...
├── Grains.csv                     # unchanged by --uq
├── GrainsUQ.csv                   # [uq] per-grain propagated / floor / total σ
└── uq_null/
    ├── s1/LayerNr_1/Grains.csv    # [uq] null reruns (reused on a rerun of `uq`)
    └── ...
```

### Key Output Files

*   **`GrainsUQ.csv`** — tab-separated, `%`-prefixed header lines record the floor settings, reference lattice and stiffness. One row per grain (`GrainID`, `X`, `Y`, `Z`), then for each quantity three columns `sig<q>_prop_<unit>`, `sig<q>_floor_<unit>`, `sig<q>_total_<unit>`:

    | Quantities | Unit |
    | :--- | :--- |
    | `X`, `Y`, `Z` | `um` |
    | `rotX`, `rotY`, `rotZ` (small sample-frame rotations) | `deg` |
    | `a`, `b`, `c` / `alpha`, `beta`, `gamma` | `A` / `deg` |
    | `eFab11 … eFab23`, `epsHydro` | `ue` |
    | `sig11 … sig23`, `sigHydro` (only with `--material`/`--cij`) | `MPa` |

    followed by `nNullMatched`, `floorFromPopulation` (1 = population median used),
    `nSpotsProp`, `propOK` (0 = no propagated part). **Quote the `total` column.**
    If `floor` ≫ `prop`, the grain is limited by threshold ties and a tighter compression bound
    will not help; if `prop` dominates, it will.
*   **`SpotsSigma.csv`** — `SpotID OrigSpotID sigmaYLab_um sigmaZLab_um rhoYZ sigmaOme_deg rhoYOme rhoZOme sigmaIntInt nFrames minMargin covMode omeQuant_deg`.
*   **`MergedSpotsSigma.csv`** — the same per merged spot in detector pixels.

---

## 9. Validated, and What Is Not

Validated on a 550-grain FF layer (1440 frames) compressed with SZ3 at absolute error bounds
1, 5, 10 and 30 counts, by comparing each predicted σ with the true lossless → lossy change
(robust z = robust spread of Δ/σ; 1 means calibrated):

| Level | Robust z |
| :--- | :--- |
| Peaks (R, η) | 0.89–1.31 |
| Merged spots (Y, Z / ω) | 0.96–1.13 / 1.05–1.46 |
| Grains, `uq` on the eb = 5 archive alone (floor measured on the lossy data) | position 0.95–1.00, orientation 0.98–1.14, lattice 0.76–1.09 |
| Strain / stress (eb = 5) | 0.68–1.22 |
| Grains, eb = 1–30, floor from 8 lossless reruns | 0.8–1.5 |

1–6 % of grains move by more than 3σ_total (0.3 % for a Gaussian): grains with a discrete change,
such as a lost spot, that the null reruns did not sample.

**Unchanged without `--uq`:** on the same layer, `Grains.csv` and every downstream file are
byte-identical to a reconstruction without the UQ code. `Temp/AllPeaks_PS.bin` and
`AllPeaks_PX.bin` hold the same values with rows sorted by SpotID within each frame.

**Not covered:** detector-calibration uncertainty, counting statistics of the raw data,
reference-lattice uncertainty. Not validated: multi-detector runs, PF-HEDM, other compressors
or σ models (they are supported by the input contract but untested).

---

## 10. Troubleshooting

*   **`input-uncertainty propagation is on but no sigma was found`:** `--uq` was given but the archive has no `exchange/sigma` and no attribute. Pass `--sigma-file`, `--sigma-dataset` or a number. If the archive was built in an earlier run without `--uq` from raw HDF5, its σ was not copied: point `--sigma-file` at the raw file, or rebuild the archive.
*   **`... given but uq is off; add --uq`:** a σ option was passed without `--uq`.
*   **`sigma map ... has shape ...; it must match exchange/data`:** the σ array must have exactly the frames' 3D shape in the archive. Check `SkipFrame` and multi-file stacking when σ comes from raw files.
*   **`unsupported format`:** only HDF5 and `.npy`/`.npz` σ files are read.
*   **`fit_setup sigma: re-evaluated lab coordinates differ`:** the geometry used by `fit_setup` could not be reproduced; the stage refuses to propagate rather than give a wrong σ. Report it with the parameter file.
*   **`uq: no SpotsSigma.csv in the layer -> floor only`:** the layer was run without `--uq`; `GrainsUQ.csv` then has the floor only (`propOK = 0`).
*   **Stale σ files:** a run without `--uq` into a folder used with `--uq` removes the old `AllPeaks_PS_cov.bin`, `MergedSpotsSigma.csv` and `SpotsSigma.csv`. Adding `--uq` to a folder fitted without it refits the peaks.
*   **Run time:** peak fitting with `--uq` takes about 4× the normal time on CPU (the small-peak Monte Carlo); `uq` adds N reruns without σ. Lower `--input-sigma-mc` to trade accuracy of the small-peak σ for speed.

> [!NOTE]
> `--uq` is far-field only, cannot be combined with `--run-sr`, and in a multi-detector run each
> panel's σ must be in its own archive (a single `--sigma-file` is refused).

---

## 11. See Also

- [FF_Analysis.md](FF_Analysis.md) — Standard FF-HEDM analysis (all other `run` options)
- [peakfit_torch.md](peakfit_torch.md) — The peak fitter that computes the per-peak σ
- [FF_Parameters_Reference.md](FF_Parameters_Reference.md) — Parameter file keys
- [FF_Calibration.md](FF_Calibration.md) — Geometry calibration (its uncertainty is not included here)
- [FF_Multi_Detector.md](FF_Multi_Detector.md) — Multi-panel runs
- [README.md](README.md) — High-level MIDAS overview and manual index

---
