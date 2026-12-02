"""Follow-ons from keeping real species names in RMC, Bayesian dtypes, ion warnings."""
from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch

from midas_pdf import Composition
from midas_pdf.rmc.gc_moves import (InsertMove, RemoveMove,
                                    grand_canonical_metropolis_step)
from midas_pdf.rmc.supercell import Supercell


def _cell(species):
    n = len(species)
    pos = torch.as_tensor(np.random.default_rng(0).random((n, 3)) * 8.0)
    return Supercell(species=list(species), positions=pos,
                     cell=torch.eye(3, dtype=torch.float64) * 8.0)


def test_insert_move_takes_the_only_species_and_asks_otherwise():
    assert InsertMove().propose(_cell(["Ni"] * 4))[0] == "Ni"
    assert InsertMove(species="O").propose(_cell(["Ce", "O"]))[0] == "O"
    with pytest.raises(ValueError, match="needs species="):
        InsertMove().propose(_cell(["Ce", "O", "O"]))


def test_removing_an_absent_species_is_not_silent():
    r = torch.linspace(1.0, 4.0, 30, dtype=torch.float64)
    with pytest.warns(RuntimeWarning, match="no atoms of species"):
        out = grand_canonical_metropolis_step(
            _cell(["Ni"] * 6), RemoveMove(species="X"), r, torch.zeros_like(r))
    assert not out["accepted"]


def test_overridden_ion_does_not_warn_about_a_neutral_substitute():
    q = torch.linspace(0.5, 15.0, 20, dtype=torch.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        f, _ = Composition({"Ce4+": 1}).form_factor_averages(q * 1.0)
    assert float(f[0]) < 55.0


def test_nuts_with_a_background_runs():
    pytest.importorskip("pyro")
    from midas_hkls import Atom, Crystal, Lattice, SpaceGroup
    from midas_pdf.bayesian_refine import bayesian_refine_nuts
    from midas_pdf.structure import build_pair_list, pdffit_gr

    ct = Crystal(lattice=Lattice(3.524, 3.524, 3.524, 90, 90, 90),
                 space_group=SpaceGroup.from_number(225),
                 atoms=[Atom(element="Ni", fract=(0, 0, 0))], name="Ni").to_torch()
    pairs = build_pair_list(ct, r_max=5.0)
    r = torch.linspace(1.5, 5.0, 60, dtype=torch.float64)
    G = pdffit_gr(ct, r, pairs, u_iso=0.006)
    out = bayesian_refine_nuts(ct, r, G, pairs, sigma_obs=torch.full_like(r, 0.1),
                               map_init={"a": 3.524, "u_iso": 0.006, "scale": 1.0},
                               bg_order=1, n_warmup=4, n_samples=8)
    assert out is not None
