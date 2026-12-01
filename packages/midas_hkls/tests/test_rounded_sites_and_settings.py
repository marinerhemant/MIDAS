"""Special positions written to four decimals, and CIF space-group settings."""

from __future__ import annotations

import pytest

from midas_hkls.crystal import Atom, Crystal
from midas_hkls.lattice import Lattice
from midas_hkls.space_group import SpaceGroup


@pytest.mark.parametrize(
    "sg, cell, atoms, n_expected",
    [
        (194, (2.95, 2.95, 4.682, 90, 90, 120),
         [("Ti", (0.3333, 0.6667, 0.25))], 2),
        (186, (3.25, 3.25, 5.207, 90, 90, 120),
         [("Zn", (0.3333, 0.6667, 0.0)), ("O", (0.3333, 0.6667, 0.3819))], 4),
        (164, (3.94, 3.94, 6.13, 90, 90, 120),
         [("La", (0.3333, 0.6667, 0.2459)), ("O", (0.0, 0.0, 0.0)),
          ("O", (0.3333, 0.6667, 0.6471))], 5),
    ],
)
def test_four_decimal_special_positions(sg, cell, atoms, n_expected):
    crystal = Crystal(Lattice(*cell), SpaceGroup.from_number(sg),
                      [Atom(el, xyz) for el, xyz in atoms])
    assert len(crystal.unit_cell_atoms()) == n_expected
    pytest.importorskip("torch")
    assert len(crystal.to_torch().elements) == n_expected


def test_general_position_keeps_all_images():
    crystal = Crystal(Lattice(5, 6, 7, 90, 90, 90), SpaceGroup.from_number(62),
                      [Atom("O", (0.1, 0.2, 0.3))])
    assert len(crystal.unit_cell_atoms()) == 8


class _Block(dict):
    pass


@pytest.mark.parametrize(
    "keys, hall_of",
    [
        ({"_space_group_IT_number": "62",
          "_space_group_name_H-M_alt": "P b n m"}, "P b n m"),
        ({"_symmetry_Int_Tables_number": "14",
          "_symmetry_space_group_name_H-M": "P 1 21/n 1"}, "P 1 21/n 1"),
        ({"_space_group_IT_number": "62"}, "P n m a"),
    ],
)
def test_pycifrw_resolution_prefers_the_declared_setting(keys, hall_of):
    from midas_hkls.io.cif import _resolve_spacegroup_pycifrw

    got = _resolve_spacegroup_pycifrw(_Block(keys))
    assert got.hall_symbol == SpaceGroup.from_hm(hall_of).hall_symbol


def test_pycifrw_resolution_rhombohedral_suffix():
    from midas_hkls.io.cif import _resolve_spacegroup_pycifrw

    got = _resolve_spacegroup_pycifrw(_Block(
        {"_space_group_IT_number": "167", "_space_group_name_H-M_alt": "R -3 c :R"}))
    assert got.extension == "R" and len(got.operations) == 12


# ── Hall symbols with an origin shift ─────────────────────────────────────

def _ops(sg):
    from midas_hkls.symops import STBF

    return frozenset((tuple(o.R), tuple(int(t) * 24 // STBF % 24 for t in o.t))
                     for o in sg.operations)


def test_every_table_setting_matches_gemmi():
    gemmi = pytest.importorskip("gemmi")
    import numpy as np

    from midas_hkls.space_group import _load_table

    known: dict[int, set] = {}
    for g in gemmi.spacegroup_table():
        known.setdefault(g.number, set()).add(frozenset(
            (tuple(int(v) for v in np.array(o.rot).ravel() // 24),
             tuple(int(t) % 24 for t in o.tran)) for o in g.operations()))
    wrong = [(e.sg_number, e.hall_symbol) for e in _load_table()
             if _ops(SpaceGroup._from_entry(e)) not in known[e.sg_number]]
    assert wrong == []


def test_beta_quartz_has_nine_atoms():
    quartz = Crystal(Lattice(4.9977, 4.9977, 5.4601, 90, 90, 120),
                     SpaceGroup.from_number(180),
                     [Atom("Si", (0.5, 0.0, 0.0)), Atom("O", (0.4157, 0.2078, 0.1667))])
    cell = quartz.unit_cell_atoms()
    assert sorted(a.element for a in cell).count("Si") == 3
    assert sorted(a.element for a in cell).count("O") == 6


def test_split_site_close_to_a_mirror_keeps_both_halves():
    crystal = Crystal(Lattice(10, 10, 10, 90, 90, 90), SpaceGroup.from_number(62),
                      [Atom("O", (0.1, 0.2504, 0.3), occupancy=0.5)])
    assert len(crystal.unit_cell_atoms()) == 8


def _cif(tmp_path, header, aniso=""):
    path = tmp_path / "c.cif"
    path.write_text(
        "data_x\n_cell_length_a 5.15\n_cell_length_b 5.21\n_cell_length_c 5.31\n"
        "_cell_angle_alpha 90\n_cell_angle_beta 99.2\n_cell_angle_gamma 90\n" + header +
        "loop_\n_atom_site_label\n_atom_site_type_symbol\n_atom_site_fract_x\n"
        "_atom_site_fract_y\n_atom_site_fract_z\nZr1 Zr 0.275 0.040 0.210\n" + aniso)
    return path


def test_cif_anisotropic_b_tensor_is_read(tmp_path):
    pytest.importorskip("gemmi")
    from midas_hkls.io.cif import read_cif

    aniso = ("loop_\n_atom_site_aniso_label\n_atom_site_aniso_B_11\n"
             "_atom_site_aniso_B_22\n_atom_site_aniso_B_33\n_atom_site_aniso_B_12\n"
             "_atom_site_aniso_B_13\n_atom_site_aniso_B_23\nZr1 0.5(2) 0.6 0.7 0 0.1 0\n")
    atom = read_cif(_cif(tmp_path, "_symmetry_space_group_name_H-M 'P 1 21/n 1'\n",
                         aniso)).atoms[0]
    import math

    assert atom.U_aniso == pytest.approx(
        [v / (8 * math.pi ** 2) for v in (0.5, 0.6, 0.7, 0.0, 0.1, 0.0)])


def test_cif_unreadable_symbol_warns(tmp_path):
    pytest.importorskip("gemmi")
    from midas_hkls.io.cif import read_cif

    path = _cif(tmp_path, "_symmetry_space_group_name_H-M 'P2(1)/n'\n"
                          "_symmetry_Int_Tables_number 14\n")
    with pytest.warns(UserWarning, match="not recognised"):
        read_cif(path)


def test_pycifrw_hall_outside_table_keeps_the_number():
    from midas_hkls.io.cif import _resolve_spacegroup_pycifrw

    got = _resolve_spacegroup_pycifrw(_Block(
        {"_space_group_IT_number": "9", "_space_group_name_Hall": "A -2yab"}))
    assert got.number == 9


@pytest.mark.parametrize("symbol, number, setting", [
    ("P n c b:2", 50, "2cab"), ("P n m m:1", 59, "1cab"), ("F d -3 m:2", 227, "2")])
def test_pycifrw_suffix_keeps_the_axes_of_the_symbol(symbol, number, setting):
    from midas_hkls.io.cif import _resolve_spacegroup_pycifrw

    got = _resolve_spacegroup_pycifrw(_Block(
        {"_space_group_IT_number": str(number), "_space_group_name_H-M_alt": symbol}))
    assert got.hall_symbol == SpaceGroup.from_number(number, setting).hall_symbol
