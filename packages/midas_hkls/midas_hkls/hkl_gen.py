"""Generate sorted, deduplicated, allowed HKL lists with multiplicities."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, sqrt
from typing import Iterable, List, Optional, Tuple

import numpy as np

from .lattice import Lattice
from .space_group import SpaceGroup
from .tables import STBF


@dataclass
class Reflection:
    h: int
    k: int
    l: int
    d_spacing: float
    two_theta_deg: float
    multiplicity: int
    ring_nr: int = 0
    # Optional intensity-aware fields populated by structure_factor / intensity helpers.
    F_real: float | None = None
    F_imag: float | None = None
    intensity: float | None = None


def _bragg_hkl_max(lattice: Lattice, d_min: float) -> Tuple[int, int, int]:
    """Find a coarse upper bound on |h|, |k|, |l| such that d_hkl ≥ d_min along
    each principal direction.  Conservative: uses reciprocal-lattice norms.
    """
    Gstar = lattice.reciprocal_metric_tensor()
    # d_min => |G| <= 1/d_min along each principal axis.
    bound = []
    for i in range(3):
        # |g*_i| projected gives upper bound on Miller index
        g_ii = Gstar[i, i]
        if g_ii <= 0:
            bound.append(20)  # fallback
        else:
            bound.append(int(np.ceil(1.0 / (np.sqrt(g_ii) * d_min))) + 1)
    return tuple(bound)  # type: ignore[return-value]


def generate_hkls(
    space_group: SpaceGroup,
    lattice: Lattice,
    *,
    wavelength_A: Optional[float] = None,
    d_min: Optional[float] = None,
    two_theta_max_deg: Optional[float] = None,
    d_max: Optional[float] = None,
) -> List[Reflection]:
    """Enumerate symmetry-unique reflections in a Bragg-allowed range, sorted by d-spacing descending.

    At least one of d_min / two_theta_max_deg must be given.  If `wavelength_A`
    is provided, two_theta is computed and `two_theta_max_deg` filters apply.
    """
    if d_min is None:
        if two_theta_max_deg is None or wavelength_A is None:
            raise ValueError("specify d_min OR (two_theta_max_deg + wavelength_A)")
        s = np.sin(np.deg2rad(two_theta_max_deg / 2.0))
        if s <= 0:
            raise ValueError("two_theta_max_deg must be positive")
        d_min = wavelength_A / (2.0 * s)
    if d_min <= 0:
        raise ValueError("d_min must be positive")

    H, K, L = _bragg_hkl_max(lattice, d_min)

    # Same result as the original triple Python loop, computed with array ops.
    #
    # Exactness argument (this function feeds every ring table, so it must not
    # drift): (1) the d-spacing cut is decided in float64 by an array
    # quadratic form, and only points within a 1e-9 relative band of a
    # threshold -- vastly wider than the ~1e-15 difference from the scalar
    # expression -- are re-decided with the ORIGINAL scalar code; (2) the
    # absence test and the Laue representative are pure integer arithmetic;
    # (3) the representative's d, 2theta and multiplicity are still computed by
    # the original scalar methods, on the first-visited member in the original
    # (h, k, l) raster order.  tests/test_hkl_gen_fastpath.py checks identity
    # against the original loop.
    Gstar = lattice.reciprocal_metric_tensor()

    def _d_exact(h: int, k: int, l: int) -> float:
        # Identical expression to Lattice.d_spacing (Gstar is the same value).
        v = np.array([h, k, l], dtype=float)
        inv_d2 = float(v @ Gstar @ v)
        if inv_d2 <= 0:
            return float("inf")
        return 1.0 / sqrt(inv_d2)

    def _passes_d(d: float) -> bool:
        if not isfinite(d) or d < d_min:
            return False
        if d_max is not None and d > d_max:
            return False
        return True

    ops = space_group.operations
    # An operation with t == 0 can never make a reflection absent.
    screw_ops = [op for op in ops if any(op.t)]
    Rmax = max((abs(x) for op in ops for x in op.R), default=1)
    B = 3 * Rmax * max(H, K, L) + 1
    M = 2 * B + 1
    G = np.asarray(Gstar, dtype=np.float64)
    band = 1e-9

    hs = np.arange(-H, H + 1, dtype=np.int64)
    ks = np.arange(-K, K + 1, dtype=np.int64)
    ls = np.arange(-L, L + 1, dtype=np.int64)
    plane = (2 * K + 1) * (2 * L + 1)
    slab = max(1, 2_000_000 // plane)

    cand_hkl: list = []
    cand_rep: list = []
    for h0 in range(0, hs.size, slab):
        hh = hs[h0:h0 + slab]
        grid = np.stack(np.meshgrid(hh, ks, ls, indexing="ij"), axis=-1).reshape(-1, 3)
        h_a, k_a, l_a = grid[:, 0], grid[:, 1], grid[:, 2]
        inv_d2 = (G[0, 0] * h_a * h_a + G[1, 1] * k_a * k_a + G[2, 2] * l_a * l_a
                  + 2.0 * (G[0, 1] * h_a * k_a + G[0, 2] * h_a * l_a
                           + G[1, 2] * k_a * l_a))
        with np.errstate(divide="ignore", invalid="ignore"):
            d_a = 1.0 / np.sqrt(inv_d2)
        nonzero = (h_a != 0) | (k_a != 0) | (l_a != 0)
        sure_in = (inv_d2 > 0) & (d_a >= d_min * (1.0 + band))
        sure_out = (inv_d2 > 0) & (d_a < d_min * (1.0 - band))
        if d_max is not None:
            sure_in &= d_a <= d_max * (1.0 - band)
            sure_out |= (inv_d2 > 0) & (d_a > d_max * (1.0 + band))
        keep = sure_in & nonzero
        unsure = np.flatnonzero(~sure_in & ~sure_out & nonzero)
        if unsure.size:
            for i in unsure:
                if _passes_d(_d_exact(int(h_a[i]), int(k_a[i]), int(l_a[i]))):
                    keep[i] = True
        grid = grid[keep]
        if grid.shape[0] == 0:
            continue
        h_a, k_a, l_a = grid[:, 0], grid[:, 1], grid[:, 2]

        # Systematic absences (integer arithmetic, same rule as
        # SpaceGroup.is_systematically_absent).
        absent = np.zeros(grid.shape[0], dtype=bool)
        for op in screw_ops:
            R = op.R
            same = ((R[0] * h_a + R[3] * k_a + R[6] * l_a == h_a)
                    & (R[1] * h_a + R[4] * k_a + R[7] * l_a == k_a)
                    & (R[2] * h_a + R[5] * k_a + R[8] * l_a == l_a))
            phase = (h_a * op.t[0] + k_a * op.t[1] + l_a * op.t[2]) % STBF
            absent |= same & (phase != 0)
        grid = grid[~absent]
        if grid.shape[0] == 0:
            continue
        h_a, k_a, l_a = grid[:, 0], grid[:, 1], grid[:, 2]

        # Laue representative = lexicographic max over R^T hkl and its Friedel
        # mate; the (h+B, k+B, l+B) base-M key is monotone in that ordering.
        best = np.full(grid.shape[0], -1, dtype=np.int64)
        for op in ops:
            R = op.R
            h2 = R[0] * h_a + R[3] * k_a + R[6] * l_a
            k2 = R[1] * h_a + R[4] * k_a + R[7] * l_a
            l2 = R[2] * h_a + R[5] * k_a + R[8] * l_a
            np.maximum(best, ((h2 + B) * M + (k2 + B)) * M + (l2 + B), out=best)
            np.maximum(best, ((B - h2) * M + (B - k2)) * M + (B - l2), out=best)
        cand_hkl.append(grid)
        cand_rep.append(best)

    out: List[Reflection] = []
    if cand_hkl:
        hkl_all = np.concatenate(cand_hkl, axis=0)
        rep_all = np.concatenate(cand_rep, axis=0)
        _, first = np.unique(rep_all, return_index=True)
        first.sort()                      # original first-visit order
        for i in first:
            key = int(rep_all[i])
            rep = (key // (M * M) - B, (key // M) % M - B, key % M - B)
            h, k, l = (int(x) for x in hkl_all[i])
            d = _d_exact(h, k, l)
            mult = space_group.multiplicity(*rep)
            tt = (
                lattice.two_theta_deg(*rep, wavelength_A) if wavelength_A else float("nan")
            )
            if (
                wavelength_A is not None
                and two_theta_max_deg is not None
                and isfinite(tt)
                and tt > two_theta_max_deg
            ):
                continue
            out.append(Reflection(rep[0], rep[1], rep[2], d, tt, mult))

    out.sort(key=lambda r: -r.d_spacing)
    for i, r in enumerate(out, 1):
        r.ring_nr = i
    return out


def reflections_to_dataframe(refs: Iterable[Reflection]):
    """Optional pandas helper. Keeps pandas a soft dependency."""
    import pandas as pd

    rows = [
        {
            "ring_nr": r.ring_nr,
            "h": r.h,
            "k": r.k,
            "l": r.l,
            "d_spacing": r.d_spacing,
            "two_theta_deg": r.two_theta_deg,
            "multiplicity": r.multiplicity,
        }
        for r in refs
    ]
    return pd.DataFrame(rows)
