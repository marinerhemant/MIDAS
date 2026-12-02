"""Maps from voxel PDFs: reference fits and difference PDFs.

These compare voxels with patterns reduced the same way, which is where PDF
tomography is least exposed to the weaknesses of an absolute reduction: an
instrumental error common to a voxel and its reference affects both.  How far it
cancels has not been measured.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

__all__ = ["reference_fit", "difference_pdf"]


def reference_fit(r, G, references: Mapping[str, np.ndarray], *,
                  r_range: tuple[float, float], offset: bool = False):
    """Fit every G(r) as a non-negative sum of reference G(r).

    Parameters
    ----------
    r : (n_r,)
    G : (n_r, ...)
        One or many PDFs (e.g. ``PDFVolume.G``).
    references : name -> (n_r,)
        Reference PDFs on the same r grid.
    r_range : (lo, hi)
        Fit window.
    offset : bool
        Also fit a free linear term ``a*r`` (a density mismatch).

    Returns
    -------
    coefficients : name -> (...) array
    rw : (...) array
        ``sqrt(sum (G - fit)^2 / sum G^2)`` over the window.

    The coefficients are **not phase fractions**: each reference carries its own
    scale and scattering power, and a fit will use any reference offered to it.
    Include a phase you know to be absent, keeping its structure fixed, and see
    that it comes back near zero.
    """
    from scipy.optimize import nnls

    r = np.asarray(r, dtype=np.float64)
    G = np.asarray(G, dtype=np.float64)
    if G.shape[0] != r.size:
        raise ValueError(f"G must be (n_r, ...), got {G.shape} for n_r = {r.size}")
    if not references:
        raise ValueError("no reference PDFs")
    sel = (r >= r_range[0]) & (r <= r_range[1])
    if sel.sum() < 2 * len(references) + 2:
        raise ValueError(f"r_range {r_range} holds too few points")
    names = list(references)
    cols = []
    for n in names:
        ref = np.asarray(references[n], dtype=np.float64)
        if ref.shape != r.shape or not np.isfinite(ref[sel]).all():
            raise ValueError(f"reference {n!r} must be finite on the r grid")
        cols.append(ref[sel])
    if offset:
        cols += [r[sel], -r[sel]]
    A = np.stack(cols, axis=1)
    lead = G.shape[1:]
    flat = G.reshape(r.size, -1)[sel]
    coef = np.full((len(names), flat.shape[1]), np.nan)
    rw = np.full(flat.shape[1], np.nan)
    for j in range(flat.shape[1]):
        y = flat[:, j]
        if not np.isfinite(y).all() or not np.any(y):
            continue
        x, _ = nnls(A, y)
        coef[:, j] = x[:len(names)]
        rw[j] = np.sqrt(((y - A @ x) ** 2).sum() / (y ** 2).sum())
    return ({n: coef[k].reshape(lead) for k, n in enumerate(names)}, rw.reshape(lead))


def difference_pdf(G, reference, *, sigma=None, reference_sigma=None, n_sigma: float = 3.0):
    """``(delta, sigma_delta, significant)`` for ``G(r, ...) - reference(r)``.

    Statistics through :func:`midas_pdf.deltapdf.delta_pdf`.  "Significant" is
    only as good as the sigmas: calibrate them first
    (:meth:`~midas_dt.pdfct.reduce.QBinner.sliver_check`).  Neighbouring r
    points are correlated, so isolated points above threshold are expected.
    """
    import torch
    from midas_pdf.deltapdf import delta_pdf, significant_mask

    G = np.asarray(G, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    if ref.ndim != 1 or G.shape[0] != ref.size:
        raise ValueError("G must be (n_r, ...) and reference (n_r,)")
    shape = (ref.size,) + (1,) * (G.ndim - 1)
    full = np.broadcast_to(ref.reshape(shape), G.shape).copy()

    def broad(s):
        if s is None:
            return None
        s = np.asarray(s, dtype=np.float64)
        if s.ndim == 1:
            s = np.broadcast_to(s.reshape(shape), G.shape).copy()
        return torch.as_tensor(s)

    dG, sd = delta_pdf(torch.as_tensor(full), torch.as_tensor(G),
                       sigma_a=broad(reference_sigma), sigma_b=broad(sigma))
    return dG.numpy(), sd.numpy(), significant_mask(dG, sd, n_sigma=n_sigma).numpy()
