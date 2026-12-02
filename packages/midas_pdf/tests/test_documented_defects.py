"""Regression tests for the defects recorded in ``manuals/pdf/HARD_RULES.md``
(rules 2-18) and ``LAB_NOTEBOOK.md`` section 10."""
from __future__ import annotations

import json
import math
import textwrap
import warnings

import numpy as np
import pytest
import torch

from midas_hkls import Atom, Crystal, Lattice, SpaceGroup
from midas_pdf import multi_phase as mp
from midas_pdf import strain_pdf as sp
from midas_pdf.structure import build_pair_list, pdffit_gr, refine_structure


def _fcc(element, a):
    return Crystal(lattice=Lattice(a, a, a, 90, 90, 90),
                   space_group=SpaceGroup.from_number(225),
                   atoms=[Atom(element=element, fract=(0, 0, 0))],
                   name=element).to_torch()


@pytest.fixture(scope="module")
def two_phase():
    ni, cu = _fcc("Ni", 3.524), _fcc("Cu", 3.615)
    r = torch.linspace(1.5, 6.0, 60, dtype=torch.float64)
    pairs = [build_pair_list(ni, r_max=7.0), build_pair_list(cu, r_max=7.0)]
    return [ni, cu], r, pairs


def _noisy(G, sigma=0.02, seed=0):
    g = torch.Generator().manual_seed(seed)
    return G + sigma * torch.randn(G.shape, generator=g, dtype=torch.float64)


def _core_shell_data(two_phase):
    (ni, cu), r, (pn, pc) = two_phase
    G = mp.core_shell_pdf_gr(ni, cu, r, pn, pc, R_core_A=20.0,
                             shell_thickness_A=10.0, u_iso_core=0.006,
                             u_iso_shell=0.010)
    return ni, cu, r, G, pn, pc


# --------------------------------------------------------------- multi-phase

def test_multi_phase_reports_identifiable_amplitude_fraction(two_phase):
    cts, r, pairs = two_phase
    G = _noisy(mp.multi_phase_gr(cts, pairs, r, weights=[0.6, 0.4],
                                 u_isos=[0.006, 0.008]))
    sig = torch.full_like(G, 0.02)
    res = mp.refine_multi_phase(cts, r, G, pairs, sigma_obs=sig,
                                init_a=[3.52, 3.62], init_weights=[0.5, 0.5],
                                steps=150)
    f0 = res.fitted["amplitude_fraction_0"]
    s0 = res.uncertainty["amplitude_fraction_0"]
    assert math.isfinite(s0) and 0 < s0 < 0.05
    assert abs(f0 - 0.6) < 4 * s0
    assert res.amplitude_fractions[0] == f0
    assert res.amplitude_fraction_uncertainty[1] == pytest.approx(s0)
    assert f0 + res.fitted["amplitude_fraction_1"] == pytest.approx(1.0)
    assert res.fitted["amplitude_0"] == pytest.approx(
        res.fitted["weight_0"] * res.fitted["scale_0"])
    # weight and scale are not separately identifiable: no number for either
    for key in ("weight_0", "weight_1", "scale_0", "scale_1"):
        assert math.isnan(res.uncertainty[key]), key
        assert key in res.undetermined
    assert "a_0" not in res.undetermined
    assert res.hessian_positive_definite

    # Independent route: refit the covariance with the fraction itself as a
    # parameter, G = S [f G0 + (1 - f) G1].
    fit = res.fitted
    S = fit["amplitude_0"] + fit["amplitude_1"]
    phi = torch.tensor([fit["a_0"], fit["u_iso_0"], fit["a_1"],
                        fit["u_iso_1"], S, f0], dtype=torch.float64)

    def chi2(p):
        parts = []
        for i, ct in enumerate(cts):
            lp = torch.cat([p[2 * i].reshape(1).expand(3),
                            ct.lattice_params[3:]])
            parts.append(pdffit_gr(ct, r, pairs[i], u_iso=p[2 * i + 1],
                                   lattice_params=lp))
        model = p[4] * (p[5] * parts[0] + (1 - p[5]) * parts[1])
        return (((G - model) / sig) ** 2).sum()

    H = torch.autograd.functional.hessian(chi2, phi)
    direct = math.sqrt(float((2 * torch.linalg.inv(H))[5, 5]))
    assert s0 == pytest.approx(direct, rel=1e-3)


# ---------------------------------------------------------------- core-shell

def test_hessian_covariance_never_reports_zero():
    from midas_pdf.structure import _covariance_from_hessian
    good = torch.tensor([[4.0, 1.0], [1.0, 9.0]], dtype=torch.float64)
    sig, cov, pd = _covariance_from_hessian(good)
    assert pd
    assert torch.allclose(cov, 2 * torch.linalg.inv(good))
    # flat parameter, concave parameter, exactly degenerate pair
    H = torch.zeros(5, 5, dtype=torch.float64)
    H[0, 0] = 2.0
    H[1, 1] = -3.0
    H[2:4, 2:4] = 1.0
    sig, cov, pd = _covariance_from_hessian(H)
    assert not pd
    assert float(sig[0]) == pytest.approx(1.0)
    assert torch.isnan(sig[1:]).all()


def test_core_shell_degenerate_directions_are_nan_not_zero(two_phase):
    ni, cu, r, G, pn, pc = _core_shell_data(two_phase)
    res = mp.refine_core_shell(ni, cu, r, G, pn, pc, init_R_core_A=20.0,
                               init_shell_thickness_A=10.0,
                               init_u_iso_shell=25.0, steps=40)
    assert all(v != 0.0 for v in res.uncertainty.values()), res.uncertainty
    nan_keys = [k for k, v in res.uncertainty.items() if not math.isfinite(v)]
    assert nan_keys, "this fit is degenerate"
    assert res.undetermined == nan_keys
    assert not res.hessian_positive_definite


def test_core_shell_flat_parameter_leaves_the_others_finite(two_phase):
    ni, cu, r, G, pn, pc = _core_shell_data(two_phase)
    # u_iso < 0 is clamped inside the model: exactly zero gradient and curvature
    res = mp.refine_core_shell(ni, cu, r, _noisy(G), pn, pc,
                               init_R_core_A=20.0, init_shell_thickness_A=10.0,
                               init_u_iso_shell=-0.01, steps=0)
    assert "u_iso_shell" in res.undetermined
    assert math.isnan(res.uncertainty["u_iso_shell"])
    assert math.isfinite(res.uncertainty["u_iso_core"])


def test_core_shell_pin_geometry_api(two_phase):
    ni, cu, r, G, pn, pc = _core_shell_data(two_phase)
    kw = dict(init_R_core_A=17.0, init_shell_thickness_A=12.0, steps=30)
    free = mp.refine_core_shell(ni, cu, r, _noisy(G), pn, pc, **kw)
    pinned = mp.refine_core_shell(ni, cu, r, _noisy(G), pn, pc,
                                  pin_geometry=True, **kw)
    assert pinned.fitted["R_core_A"] == 17.0
    assert pinned.fitted["shell_thickness_A"] == 12.0
    assert free.fitted["R_core_A"] != 17.0
    assert pinned.fixed == ["R_core_A", "shell_thickness_A"]
    assert free.fixed == []
    for key in pinned.fixed:
        assert math.isnan(pinned.uncertainty[key])
        assert key not in pinned.undetermined
    assert math.isfinite(pinned.uncertainty["a_core"])
    assert pinned.volume_fractions[0] == pytest.approx(17.0 ** 3 / 29.0 ** 3)


def _cif_text(element, a, extra_keys=(), extra_values=""):
    head = textwrap.dedent(f"""\
        data_{element}
        _cell_length_a {a}
        _cell_length_b {a}
        _cell_length_c {a}
        _cell_angle_alpha 90
        _cell_angle_beta 90
        _cell_angle_gamma 90
        _symmetry_Int_Tables_number 225
        loop_
        _atom_site_label
        _atom_site_type_symbol
        _atom_site_fract_x
        _atom_site_fract_y
        _atom_site_fract_z
    """)
    keys = "".join(f"{k}\n" for k in extra_keys)
    return head + keys + f"{element}1 {element} 0 0 0 {extra_values}\n"


def test_coreshell_cli_pin_geometry(two_phase, tmp_path, capsys):
    from midas_pdf.cli.coreshell_cmd import main
    ni, cu, r, G, pn, pc = _core_shell_data(two_phase)
    (tmp_path / "ni.cif").write_text(_cif_text("Ni", 3.524))
    (tmp_path / "cu.cif").write_text(_cif_text("Cu", 3.615))
    gr = tmp_path / "cs.gr"
    np.savetxt(gr, np.c_[r.numpy(), _noisy(G).numpy(), np.full(len(r), 0.02)])
    argv = ["--core-cif", str(tmp_path / "ni.cif"),
            "--shell-cif", str(tmp_path / "cu.cif"), "--gr", str(gr),
            "--r-max", "6", "--r-core", "17", "--shell-thickness", "12",
            "--steps", "20"]
    assert main(argv + ["--pin-geometry"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["fitted"]["R_core_A"] == 17.0
    assert out["fitted"]["shell_thickness_A"] == 12.0
    assert out["fixed"] == ["R_core_A", "shell_thickness_A"]
    assert "undetermined" in out


# ----------------------------------------------------------------------- CIF

@pytest.mark.parametrize("keys,values,expected_B", [
    (("_atom_site_U_iso_or_equiv",), "0.0063(2)", 8 * math.pi ** 2 * 0.0063),
    (("_atom_site_B_iso_or_equiv", "_atom_site_U_iso_or_equiv"),
     "0.55 0.0063", 0.55),
    (("_atom_site_B_iso_or_equiv", "_atom_site_U_iso_or_equiv"),
     "? 0.0063", 8 * math.pi ** 2 * 0.0063),
    (("_atom_site_U_iso_or_equiv",), ".", 0.0),
])
def test_cif_reads_u_iso(tmp_path, keys, values, expected_B):
    from midas_pdf.cif import read_cif_to_crystal
    path = tmp_path / "u.cif"
    path.write_text(_cif_text("Ni", 3.524, keys, values))
    crystal = read_cif_to_crystal(path)
    assert crystal.atoms[0].B_iso == pytest.approx(expected_B)


# ------------------------------------------------------------------- RMC

def test_supercell_from_crystal_keeps_species():
    from midas_pdf.rmc import Supercell
    ceo2 = Crystal(
        lattice=Lattice(5.411, 5.411, 5.411, 90, 90, 90),
        space_group=SpaceGroup.from_number(225),
        atoms=[Atom(element="Ce", fract=(0, 0, 0)),
               Atom(element="O", fract=(0.25, 0.25, 0.25))]).to_torch()
    sc = Supercell.from_crystal(ceo2, size=(2, 1, 1))
    assert sc.species.count("Ce") == 8 and sc.species.count("O") == 16
    # Ce sits on the FCC sites: species stay paired with their positions
    frac = sc.positions @ torch.linalg.inv(sc.cell / torch.tensor([[2.], [1.], [1.]],
                                                                  dtype=torch.float64))
    for name, p in zip(sc.species, frac):
        quarter = bool(torch.all(torch.abs((p * 4) % 2 - 1) < 1e-6))
        assert quarter == (name == "O")


def test_supercell_without_symbols_warns():
    from midas_pdf.rmc import Supercell

    class Bare:
        lattice_params = torch.tensor([3., 3., 3., 90., 90., 90.])

        def unit_cell_view(self):
            return torch.zeros(1, 3, dtype=torch.float64), None, None, None

    with pytest.warns(RuntimeWarning, match="labelled 'X'"):
        sc = Supercell.from_crystal(Bare())
    assert sc.species == ["X"]


# ------------------------------------------------------------------ strain

@pytest.fixture(scope="module")
def one_detector():
    ct = _fcc("Ni", 3.524)
    pairs = build_pair_list(ct, r_max=8.0)
    r = torch.linspace(1.8, 7.5, 200, dtype=torch.float64)
    q = sp.probe_directions([45.0, 75.0, 105.0, 135.0])
    return ct, r, pairs, q


def test_one_detector_blind_strain_is_physical(one_detector):
    """The strain (1, -k, -k) with k = 1/(2m+2) leaves the slices unchanged, so
    e22 and e33 really are ambiguous against e11."""
    ct, r, pairs, q = one_detector
    k = 1.0 / 18.0
    kw = dict(kernel_m=8, n_quad=512, u_iso=0.005)
    zero = torch.zeros(6, dtype=torch.float64)

    def response(direction):
        d = torch.tensor(direction, dtype=torch.float64)
        return torch.func.jvp(
            lambda e: sp.sliced_gr_stack(ct, r, pairs, q, e, **kw),
            (zero,), (d,))[1].norm()

    blind = response([1.0, -k, -k, 0, 0, 0])
    e11_alone = response([1.0, 0, 0, 0, 0, 0])
    assert float(blind / e11_alone) < 0.02


def test_strain_crlb_one_detector(one_detector):
    ct, r, pairs, q = one_detector
    res = sp.strain_crlb(ct, r, pairs, q, sigma_G=0.02, n_quad=96,
                         u_iso=0.005)
    assert res["rank"] == 3
    ue = res["per_component_ue"]
    assert math.isfinite(float(ue[3])) and float(ue[3]) > 0        # e23
    assert torch.isinf(ue[[0, 1, 2, 4, 5]]).all()
    assert res["undetermined_components"] == ["e11", "e22", "e33", "e13", "e12"]
    k = 1.0 / 18.0
    assert float(res["null_projection"][1]) == pytest.approx(
        k * k / (1 + 2 * k * k), rel=1e-6)
    assert res["blind_directions"].shape == (6, 3)
    # opting in to the ambiguity reports e22/e33 as well
    loose = sp.strain_crlb(ct, r, pairs, q, sigma_G=0.02, n_quad=96,
                           u_iso=0.005, null_tol=5e-3)
    assert torch.isfinite(loose["per_component_ue"][1:4]).all()
    assert torch.isinf(loose["per_component_ue"][[0, 4, 5]]).all()


def test_recover_strain_flags_blind_components(one_detector):
    ct, r, pairs, q = one_detector
    kw = dict(kernel_m=8, n_quad=96, u_iso=0.005)
    truth = torch.tensor([0, 2e-4, -1e-4, 5e-5, 0, 0], dtype=torch.float64)
    y = sp.sliced_gr_stack(ct, r, pairs, q, truth, **kw)
    y = _noisy(y, 0.02, seed=1)
    with pytest.warns(RuntimeWarning, match="do not determine"):
        res = sp.recover_strain(ct, r, pairs, q, y, n_iter=3, **kw)
    assert res["rank"] == 3
    assert res["undetermined_components"] == ["e11", "e22", "e33", "e13", "e12"]
    assert torch.isfinite(res["strain"]).all()
    assert torch.isnan(res["strain_determined"][[0, 1, 2, 4, 5]]).all()
    assert res["strain_determined"][3] == res["strain"][3]
    # blind directions stay at the initial value (zero): no runaway
    assert float(res["strain"][[4, 5]].abs().max()) < 1e-12
    assert float((res["strain"] - truth).abs().max()) < 3e-5


# ---------------------------------------------------------------- Bayesian

def _bayes_setup():
    ni = _fcc("Ni", 3.524)
    r = torch.linspace(1.5, 6.0, 60, dtype=torch.float64)
    pairs = build_pair_list(ni, r_max=7.0)
    G = _noisy(pdffit_gr(ni, r, pairs, u_iso=0.006), 0.03)
    init = {"a": 3.524, "u_iso": 0.006, "scale": 1.0}
    return (ni, r, G, pairs), dict(sigma_obs=torch.full_like(G, 0.03),
                                   map_init=init)


def test_svi_is_reproducible_and_restores_rng():
    pytest.importorskip("pyro")
    from midas_pdf.bayesian_refine import bayesian_refine_svi
    args, kw = _bayes_setup()
    kw.update(n_steps=20, n_posterior_samples=10)
    torch.manual_seed(123)
    expected_next = torch.rand(3)
    torch.manual_seed(123)
    first = bayesian_refine_svi(*args, **kw)
    assert torch.equal(torch.rand(3), expected_next)
    second = bayesian_refine_svi(*args, **kw)          # RNG has moved on
    assert torch.equal(first.posterior_samples["a"],
                       second.posterior_samples["a"])
    assert first.diagnostic["seed"] == 0
    other = bayesian_refine_svi(*args, seed=7, **kw)
    assert not torch.equal(first.posterior_samples["a"],
                           other.posterior_samples["a"])


def test_nuts_is_reproducible():
    pytest.importorskip("pyro")
    from midas_pdf.bayesian_refine import bayesian_refine_nuts
    args, kw = _bayes_setup()
    kw.update(n_warmup=10, n_samples=10)
    first = bayesian_refine_nuts(*args, **kw)
    torch.rand(5)
    second = bayesian_refine_nuts(*args, **kw)
    assert torch.equal(first.posterior_samples["a"],
                       second.posterior_samples["a"])
    other = bayesian_refine_nuts(*args, seed=7, **kw)
    assert not torch.equal(first.posterior_samples["a"],
                           other.posterior_samples["a"])


# -------------------------------------------------------------- ionic f(Q)

def test_every_shipped_ion_counts_its_electrons():
    """f(0) = Z - charge, with Z and the charge taken from the species name
    (not from the entry's own ``z_effective``)."""
    from midas_hkls.form_factors import _parse_species, _table
    from midas_pdf.ionic_form_factors import ION_COEFFICIENTS, ionic_form_factor
    q0 = torch.zeros(1, dtype=torch.float64)
    for species, coeff in ION_COEFFICIENTS.items():
        element, charge = _parse_species(species)
        electrons = _table()[element]["Z"] - charge
        assert coeff.z_effective == electrons, species
        f0 = float(ionic_form_factor(q0, species)[0])
        assert f0 == pytest.approx(electrons, rel=1e-3), species


@pytest.mark.parametrize("species", [
    "F1-", "Cl1-", "Na1+", "K1+", "Mg2+", "Ca2+", "Fe2+", "Fe3+", "Cu2+",
    "Zn2+", "Ce4+"])
def test_ion_matches_neutral_atom_at_high_Q(species):
    """Ionisation moves outer electrons only, so ion and neutral atom must
    agree at high Q. The old Ce4+ row was ~10 electrons off at Q = 10."""
    from midas_hkls.form_factors import _parse_species, form_factor
    from midas_pdf.ionic_form_factors import ionic_form_factor
    q = torch.linspace(10.0, 20.0, 11, dtype=torch.float64)
    element, _ = _parse_species(species)
    neutral = form_factor((q / (4 * math.pi)) ** 2, element)
    assert float((ionic_form_factor(q, species) - neutral).abs().max()) < 0.2


def test_composition_ce4_has_54_electrons():
    from midas_pdf.composition import Composition
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        f_avg, _ = Composition({"Ce4+": 1}).form_factor_averages(
            torch.zeros(1, dtype=torch.float64))
    assert float(f_avg[0]) == pytest.approx(54.0, abs=0.05)


# --------------------------------------------------------- scaled sigmas

def test_refine_structure_scaled_uncertainty():
    ni = _fcc("Ni", 3.524)
    r = torch.linspace(1.5, 8.0, 400, dtype=torch.float64)
    pairs = build_pair_list(ni, r_max=9.0)
    G = _noisy(pdffit_gr(ni, r, pairs, u_iso=0.006), 0.05)
    sig = torch.full_like(G, 0.02)                    # deliberately too small
    plain = refine_structure(ni, r, G, pairs, sigma_obs=sig, init_a=3.52,
                             steps=60)
    res = refine_structure(ni, r, G, pairs, sigma_obs=sig, init_a=3.52,
                           steps=60, q_max=20.0)
    assert plain.uncertainty_scaled is None
    n_eff = (8.0 - 1.5) * 20.0 / math.pi
    factors = res.uncertainty_scale_factors
    assert factors["n_eff"] == pytest.approx(n_eff)
    assert factors["sqrt_n_over_neff"] == pytest.approx(math.sqrt(400 / n_eff))
    assert res.undetermined == []
    for k, raw in res.uncertainty.items():
        assert raw == pytest.approx(math.sqrt(float(res.cov.diagonal()[
            ["a", "u_iso", "scale"].index(k)])))       # meaning unchanged
        chi = raw * math.sqrt(res.chi2_reduced)
        assert res.uncertainty_chi2_scaled[k] == pytest.approx(chi)
        assert plain.uncertainty_chi2_scaled[k] == pytest.approx(chi)
        assert res.uncertainty_scaled[k] == pytest.approx(
            chi * math.sqrt(400 / n_eff))
    # a grid coarser than pi/Qmax is not deflated
    coarse = refine_structure(ni, r, G, pairs, sigma_obs=sig, init_a=3.52,
                              steps=5, q_max=1000.0)
    assert coarse.uncertainty_scale_factors["sqrt_n_over_neff"] == 1.0
    with pytest.raises(ValueError, match="q_max"):
        refine_structure(ni, r, G, pairs, q_max=0.0)
