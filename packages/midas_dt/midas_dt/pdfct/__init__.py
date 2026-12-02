"""PDF computed tomography: a pair distribution function for every voxel.

A pencil beam is translated and rotated through the sample, a total-scattering
frame is taken at every position, the intensity is reconstructed tomographically
at every Q, and each voxel is reduced to S(Q) and G(r).

    scan frames --reduce--> sinograms in Q --reconstruct--> I(Q) per voxel
                                         --segment--> regions
                                         --voxel_pdf--> G(r) per voxel

**The one rule.** Tomography inverts a sum along a ray, so only per-pixel and
per-ray LINEAR corrections go before the reconstruction (dark, mask,
polarisation, solid angle, detector efficiency, incident flux, air scatter).
Everything that depends on what a voxel contains goes after it (Compton,
normalisation, background, transform, fitting).

Physics is not re-implemented here: integration is ``midas_integrate_v2``,
reconstruction ``midas_dt`` / ``midas_tomo``, form factors, Compton,
normalisation and transforms ``midas_pdf``.

Status
------
Checked on synthetic data.  Not validated on a measured tomography scan.  Read
``PDFCT.md`` at the top of the package for what is and is not corrected.

Install: ``pip install 'midas-dt[pdf]'``.
"""

from __future__ import annotations


def _require() -> None:
    missing = []
    try:
        import midas_pdf
        if not hasattr(midas_pdf, "high_q_scale"):
            missing.append("midas-pdf newer than 0.4.0 (batched normalisation)")
    except ImportError:
        missing.append("midas-pdf")
    try:
        from midas_integrate_v2.binning import HardBinGeometry
        if not hasattr(HardBinGeometry, "from_spec_q"):
            missing.append("midas-integrate-v2 newer than 0.9.1 (Q binning)")
    except ImportError:
        missing.append("midas-integrate-v2")
    if missing:
        raise ImportError(
            "midas_dt.pdfct needs " + " and ".join(missing)
            + ".  pip install 'midas-dt[pdf]'")


_require()

from .absorption import apply_absorption, reconstruct_with_absorption  # noqa: E402
from .maps import difference_pdf, reference_fit               # noqa: E402
from .reduce import Pattern, QBinner, reduce_pattern          # noqa: E402
from .scan_reduce import QSinogram, reduce_scan               # noqa: E402
from .segment import cluster_voxels, sample_mask              # noqa: E402
from .volume import QVolume, reconstruct_volume               # noqa: E402
from .voxel_pdf import (PDFResult, PDFVolume, pattern_pdf,    # noqa: E402
                        roi_pdf, volume_pdf)

__all__ = [
    "Pattern", "QBinner", "reduce_pattern",
    "QSinogram", "reduce_scan",
    "QVolume", "reconstruct_volume",
    "apply_absorption", "reconstruct_with_absorption",
    "sample_mask", "cluster_voxels",
    "PDFResult", "PDFVolume", "pattern_pdf", "volume_pdf", "roi_pdf",
    "reference_fit", "difference_pdf",
]
