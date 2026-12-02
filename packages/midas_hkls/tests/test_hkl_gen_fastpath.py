"""generate_hkls was vectorised; it must return EXACTLY what the original loop did.

``_generate_hkls_reference`` below is the original triple Python loop, kept
verbatim as the oracle.  Equality is dataclass equality, i.e. exact floats.
"""
from __future__ import annotations

from math import isfinite
from typing import List, Optional

import numpy as np
import pytest

from midas_hkls import Lattice, SpaceGroup, generate_hkls
from midas_hkls.hkl_gen import Reflection, _bragg_hkl_max


def _generate_hkls_reference(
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

    seen_asu: set[Tuple[int, int, int]] = set()
    out: List[Reflection] = []

    for h in range(-H, H + 1):
        for k in range(-K, K + 1):
            for l in range(-L, L + 1):
                if (h, k, l) == (0, 0, 0):
                    continue
                d = lattice.d_spacing(h, k, l)
                if not isfinite(d) or d < d_min:
                    continue
                if d_max is not None and d > d_max:
                    continue
                if space_group.is_systematically_absent(h, k, l):
                    continue

                rep = space_group.asu_representative(h, k, l)
                if rep in seen_asu:
                    continue
                seen_asu.add(rep)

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



def _same(a: List[Reflection], b: List[Reflection]) -> bool:
    """Exact equality, treating NaN == NaN (d_min-only calls have no 2theta)."""
    import dataclasses
    def key(r):
        return tuple("nan" if isinstance(v, float) and v != v else v
                     for v in dataclasses.astuple(r))
    return [key(r) for r in a] == [key(r) for r in b]


CASES = [
    # (sg, lattice, kwargs)
    (225, (5.4116, 5.4116, 5.4116, 90, 90, 90), dict(wavelength_A=0.184139, two_theta_max_deg=28.0)),
    (225, (5.4116, 5.4116, 5.4116, 90, 90, 90), dict(wavelength_A=0.0173, two_theta_max_deg=11.7)),
    (225, (5.4116, 5.4116, 5.4116, 90, 90, 90), dict(wavelength_A=0.0173, two_theta_max_deg=11.70001)),
    (221, (4.1569, 4.1569, 4.1569, 90, 90, 90), dict(wavelength_A=0.41, two_theta_max_deg=40.0)),
    (229, (3.1652, 3.1652, 3.1652, 90, 90, 90), dict(wavelength_A=0.5, two_theta_max_deg=60.0)),
    (227, (5.431, 5.431, 5.431, 90, 90, 90), dict(d_min=0.7)),
    (194, (2.95, 2.95, 4.68, 90, 90, 120), dict(wavelength_A=0.3, two_theta_max_deg=35.0)),
    (167, (4.7, 4.7, 13.0, 90, 90, 120), dict(d_min=1.0)),
    (139, (3.8, 3.8, 12.2, 90, 90, 90), dict(d_min=0.9)),
    (62, (5.75, 7.4, 5.3, 90, 90, 90), dict(wavelength_A=0.5, two_theta_max_deg=30.0)),
    (14, (6.1, 7.7, 8.3, 90, 101.3, 90), dict(d_min=1.1)),
    (2, (5.1, 6.2, 7.3, 81.0, 93.0, 104.0), dict(d_min=1.3)),
    (1, (5.1, 6.2, 7.3, 81.0, 93.0, 104.0), dict(d_min=1.5)),
    (166, (5.0, 5.0, 17.0, 90, 90, 120), dict(d_min=0.95)),
    (225, (5.4116, 5.4116, 5.4116, 90, 90, 90), dict(d_min=0.8, d_max=2.0)),
]


@pytest.mark.parametrize("sg,lat,kw", CASES)
def test_identical_to_reference(sg, lat, kw):
    sgo = SpaceGroup.from_number(sg)
    L = Lattice(*lat)
    new = generate_hkls(sgo, L, **kw)
    old = _generate_hkls_reference(sgo, L, **kw)
    assert len(new) > 0
    assert _same(new, old)


def test_identical_at_ring_boundary():
    """A 2theta cut landing exactly on a ring must keep/drop it like the original."""
    sgo = SpaceGroup.from_number(225)
    L = Lattice(5.4116, 5.4116, 5.4116, 90, 90, 90)
    refs = _generate_hkls_reference(sgo, L, wavelength_A=0.184139, two_theta_max_deg=28.0)
    for r in refs[:12]:
        for eps in (0.0, 1e-12, -1e-12, 1e-9, -1e-9):
            kw = dict(wavelength_A=0.184139, two_theta_max_deg=r.two_theta_deg + eps)
            assert _same(generate_hkls(sgo, L, **kw), _generate_hkls_reference(sgo, L, **kw))


def test_identical_random_cells():
    rng = np.random.default_rng(7)
    for _ in range(25):
        sg = int(rng.integers(1, 231))
        sgo = SpaceGroup.from_number(sg)
        sysname = sgo.crystal_system
        a, b, c = rng.uniform(3.0, 9.0, 3)
        if sysname == "cubic":
            lat = (a, a, a, 90, 90, 90)
        elif sysname == "tetragonal":
            lat = (a, a, c, 90, 90, 90)
        elif sysname in ("hexagonal", "trigonal"):
            lat = (a, a, c, 90, 90, 120)
        elif sysname == "orthorhombic":
            lat = (a, b, c, 90, 90, 90)
        elif sysname == "monoclinic":
            lat = (a, b, c, 90, float(rng.uniform(95, 120)), 90)
        else:
            lat = (a, b, c, *[float(x) for x in rng.uniform(75, 105, 3)])
        try:
            L = Lattice(*lat)
        except ValueError:
            continue
        kw = dict(d_min=float(rng.uniform(1.0, 2.0)))
        assert _same(generate_hkls(sgo, L, **kw), _generate_hkls_reference(sgo, L, **kw)), (sg, lat)
