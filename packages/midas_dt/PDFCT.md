# PDF computed tomography (`midas_dt.pdfct`)

A pair distribution function for every voxel: a pencil beam is translated and rotated through the sample, a
total-scattering frame is taken at each position, the intensity is reconstructed tomographically at every Q, and each
voxel is reduced to S(Q) and G(r).

> **Status: processing consistency only, provisional. Not validated on any measured tomography scan.** The
> single-position total-scattering reduction it builds on failed physical checks on real data in September 2026 (S(Q)
> at high Q, the low-r slope), and nothing here fixes that. Use it first for **relative** work: which phase is where,
> and how G(r) differs between regions measured and reduced the same way. See *What has been checked*.

## Install and try

```bash
pip install 'midas-dt[pdf]'
midas-dt-pdf demo ./try          # writes a synthetic scan and a filled-in configuration
midas-dt-pdf run ./try/config.json
```

`notebooks/03_pdf_ct.ipynb` walks through the same data and switches corrections on and off.

## What has been checked

| check | result | what it cannot see |
|---|---|---|
| Synthetic two-phase scans (4 noise-free geometries, 3 weak-noise repeats): G(r) of each region's **interior** (1.5 voxels in from the edges) against the same phase measured at one position | Rw ≤ 0.0025 matrix, ≤ 0.037 small inclusion, on those runs; other nearby sizes and offsets give slightly larger values | wrong distance, beam centre, wavelength or intensity corrections: they act on both sides. Also dark subtraction, and a rotation axis wrong by a quarter of a translation |
| Same runs including the edge voxels | small inclusion Rw 0.29 to 0.42 | |
| Single voxels | small inclusion up to Rw 0.14 | |
| Frame reduction against an earlier script on single-position frames from one 1-ID Varex: dark- and monitor-normalised I(Q), no background subtraction | I(Q) rms ≤ 1.9 % after one median scale (single bins up to 20 %); G(r) from both through the same Lorch-window transform, Rw ≤ 0.007 (two samples) | errors in the geometry, the Q map or the correction formulae, which the two share |

Not exercised by these comparisons: absorption correction, the iterative reconstruction, detector efficiency, the
error bars, the reference maps. None of it says the PDF is accurate.

## What to collect

| item | why |
|---|---|
| Continuous rings at your bin size | A spotty sample is scanning-3DXRD, not this. Look at frames first. |
| Detector close: Q_max of 20 Å⁻¹ or more | Resolution is about π / Q_max. At 67 keV a centred 43 cm panel needs about 300 mm or less. |
| Sample about 1 mm or smaller across | Parallax is not corrected. On a synthetic 1 mm sample at 300 mm it changed G(r) by about 0.1 % below 10 Å and 2 % at 20 to 30 Å; it grows with size over distance. |
| One HDF5 stack per translation (or one file per frame) | What the reader takes. |
| 360° if you can | First-order parallax and centring errors cancel better than over 180°. |
| Angles: at least about 1.6 × the number of translations per 180° | Fewer gives streaks. |
| A monitor **upstream** of the sample, recorded per frame | Flux normalisation. A counter behind the sample measures absorption too. |
| Air-scatter frames (sample removed, same settings) and darks | Subtraction. |
| A calibrant frame in the same geometry | `midas-calibrate-v2`; keep its output folder together. |
| Single-position patterns of the expected phases | References reduced by the same chain. |
| The sensor thickness, if you want an efficiency correction | Do not tune it to make S(Q) flat. |
| Transmission or a known μ, if the sample absorbs | See *Absorption*. |

## The steps

```bash
midas-dt-pdf template config.json   # then fill in geometry.calibration and scan.*
midas-dt-pdf check   config.json    # opens every file; Q coverage, monitor, error-bar test
midas-dt-pdf reduce  config.json    # -> out/qsino.h5      sinograms on a uniform Q grid
midas-dt-pdf recon   config.json    # -> out/volume.h5     I(Q) per voxel
midas-dt-pdf segment config.json    # -> out/labels.npy, labels.png
#   look at labels.png, then set pdf.compositions
midas-dt-pdf pdf     config.json    # -> out/pdf.h5, report.json, references.npz
```

Unknown settings are an error. `scan.negate_omega` has no default: the wrong value gives a mirrored map with no error.
`scan.skip_frames` defaults to 0; set it if your detector writes a throwaway first frame.

From Python: `QBinner`, `reduce_scan`, `reconstruct_volume`, `apply_absorption` or `reconstruct_with_absorption`,
`cluster_voxels`, `volume_pdf`, `roi_pdf`, `reference_fit`, `difference_pdf`.

## Order of operations

| before reconstruction (linear per pixel or ray) | after reconstruction (per voxel) |
|---|---|
| dark, mask | Compton |
| polarisation, solid angle, detector efficiency | Faber-Ziman normalisation; scale from the high-Q tail |
| monitor, air scatter | sine transform, reference fits, differences |
| | self-absorption |

Pixels are binned directly in Q, so Q bins are statistically independent. A sample container needs no scaled
subtraction: it reconstructs into its own voxels, apart from voxels that straddle its wall.

## Corrections: what is done and what is not

| effect | state |
|---|---|
| dark, polarisation, solid angle, flat-sensor efficiency, monitor, air | switchable |
| Compton, composition-weighted form factors | switchable, per-voxel composition is **your input** |
| self-absorption | optional, see below |
| multiple scattering, fluorescence | **not corrected** (they go into the fitted scale) |
| parallax | **not corrected** |
| container and environment attenuation outside the reconstructed field | **not corrected** |
| texture, coarse grains | assumed absent |
| detector oblique-incidence effects beyond the flat-sensor model | **not corrected** |

### Absorption

`absorption.mu_per_cm` (uniform over the sample mask) or your own μ map from Python. Both methods assume the sample
does not change along the rotation axis over the height a scattered ray climbs inside it.

On a synthetic uniform cylinder (24 translations, 72 angles over 360°, known μ), RMS intensity error in the interior:

| μ × diameter | uncorrected | `"divide"` | `"forward"` (300 iterations) |
|---|---|---|---|
| 0.16 | 16 % | 3.0 % | 2.0 % |
| 0.32 | 29 % | 5.2 % | 2.1 % |
| 0.64 | 49 % | 10 % | 2.4 % |
| 1.28 | 75 % | 23 % | 3.6 % |

The same reconstruction without any absorption has 1.3 % error.

* `"divide"`: divide each voxel by its attenuation averaged over rotation and azimuth. Fast and **approximate**; use it
  only for weakly absorbing samples.
* `"forward"`: an iterative (SIRT) reconstruction with the attenuation inside the operator. Slower, no error bars, and
  the number of iterations is a choice you have to check. The table uses a perfectly known μ.

### Error bars

`reconstruct.variance_samples` resamples the sinograms and reconstructs repeatedly; sigma is carried through the
transform. It covers the noise you give it and nothing else: not the scale, not any correction. Region means need
their own accumulation (`rois=`), because neighbouring voxels are correlated. The input variance is **not calibrated
for your detector** until `check`'s sliver test says so; put `suggested_variance_scale` into
`reduce.variance_scale` after looking at it. That test is blind to errors shared by a whole ring.

## Reading the results

* `references.npz` coefficients are **not phase fractions**. Include a reference you know to be absent and check that it
  comes back near zero.
* Voxels at a boundary mix two materials; a region mean over a small inclusion carries that mixing. Compare the interior.
* The rotation axis comes from the centre of mass of the sinograms unless `reconstruct.shift` is set. A sample centred
  on the axis is recognised only if little intensity reaches the first and last translation, so give air frames. If the
  log says the axis was *assumed midway*, look at the image and set `reconstruct.shift`.
* A uniform air pattern barely reaches the voxels of a filtered back-projection; it matters for the iterative methods.
* Absolute coordination numbers, densities and U values are not supported by anything tested here.
