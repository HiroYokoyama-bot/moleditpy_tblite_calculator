"""Core tests for the Tblite Calculator plugin (real tblite, no Qt)."""

import numpy as np
import pytest

from tblite_calculator import core

# Water at a reasonable geometry (Angstrom)
NUMBERS = [8, 1, 1]
POSITIONS = [[0.0, 0.0, 0.0], [0.0, 0.757, 0.586], [0.0, -0.757, 0.586]]


def test_singlepoint_matches_ase_interface():
    """The direct interface must agree with tblite's own ASE calculator."""
    from ase import Atoms
    from tblite.ase import TBLite

    atoms = Atoms(numbers=NUMBERS, positions=POSITIONS)
    atoms.calc = TBLite(method="GFN2-xTB", verbosity=0)
    expected_ev = atoms.get_potential_energy()

    result = core.run_singlepoint(NUMBERS, POSITIONS)
    # 1e-4 eV, not tighter: the ASE wrapper and the direct interface use
    # slightly different Kelvin->Hartree constants for the electronic
    # temperature, which moves the smeared energy at the 1e-6 eV level.
    assert result["energy_ev"] == pytest.approx(expected_ev, abs=1e-4)
    # Charges are Mulliken and must sum to the total charge
    assert sum(result["charges"]) == pytest.approx(0.0, abs=1e-4)
    assert result["charges"][0] < 0 < result["charges"][1]
    # GFN2's dipole for water is 2.27 D. Cross-check: tblite's ASE wrapper
    # reports 0.4726 for the same geometry, which is the value in e*Angstrom
    # -- 0.4726 * 4.8032 = 2.27 D, so the two interfaces agree and the ASE
    # wrapper's "Debye" label is the odd one out.
    assert result["dipole_magnitude_debye"] == pytest.approx(2.27, abs=0.1)
    assert result["homo_lumo_gap_ev"] > 0
    # O-H Wiberg bond orders close to 1, H...H essentially zero (filtered)
    orders = {(i, j): v for i, j, v in result["bond_orders"]}
    assert orders[(0, 1)] == pytest.approx(0.9, abs=0.25)
    assert (1, 2) not in orders


def test_gfn1_and_ipea1_methods_run():
    for method in ("GFN1-xTB", "IPEA1-xTB"):
        result = core.run_singlepoint(NUMBERS, POSITIONS, method=method)
        assert np.isfinite(result["energy_hartree"])


def test_alpb_solvation_stabilises_water():
    gas = core.run_singlepoint(NUMBERS, POSITIONS)
    solv = core.run_singlepoint(
        NUMBERS, POSITIONS, solvation=("alpb", "water")
    )
    assert solv["energy_hartree"] < gas["energy_hartree"]
    gbsa = core.run_singlepoint(
        NUMBERS, POSITIONS, solvation=("gbsa", "water")
    )
    assert gbsa["energy_hartree"] < gas["energy_hartree"]


def test_unknown_solvent_fails_loudly():
    with pytest.raises(Exception):
        core.run_singlepoint(
            NUMBERS, POSITIONS, solvation=("alpb", "not-a-solvent")
        )


def test_cation_charge_and_multiplicity():
    result = core.run_singlepoint(NUMBERS, POSITIONS, charge=1, multiplicity=2)
    assert sum(result["charges"]) == pytest.approx(1.0, abs=1e-4)


def test_ip_ea_water():
    result = core.run_ip_ea(NUMBERS, POSITIONS)
    # xtb's documented --vipea example for water: delta-SCC differences
    # minus the 4.8455 eV empirical shift give IP 13.79 / EA -2.03 eV.
    # This geometry is close to theirs, so the values must land nearby.
    assert result["vertical_ip_ev"] == pytest.approx(13.79, abs=0.3)
    assert result["vertical_ea_ev"] == pytest.approx(-2.03, abs=0.3)
    assert result["cation_energy_hartree"] > result["energy_hartree"]


def test_electric_field_changes_energy():
    base = core.run_singlepoint(NUMBERS, POSITIONS)
    field = core.run_singlepoint(
        NUMBERS, POSITIONS, electric_field=(0.0, 0.0, 0.01)
    )
    assert field["energy_hartree"] != pytest.approx(base["energy_hartree"])
