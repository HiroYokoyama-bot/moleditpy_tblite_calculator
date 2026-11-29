"""Core single-point calculations for the Tblite Calculator plugin.

This module is deliberately Qt-free (and RDKit-free) so it can be unit
tested headlessly: everything takes plain lists / numpy arrays and returns
plain dictionaries.

The xTB Optimizer plugin covers geometry optimisation with tblite's
gradients; this module covers the rest of what tblite exposes for a single
geometry -- energies, forces, Mulliken charges, dipole / quadrupole,
orbital energies, Wiberg bond orders, implicit solvation (ALPB / GBSA),
electric fields, spin polarisation, and vertical IP / EA from IPEA1-xTB.
"""

from __future__ import annotations

import numpy as np

# Unit conversions
BOHR_PER_ANGSTROM = 1.8897261254578281  # positions: Angstrom -> bohr
HARTREE_TO_EV = 27.211386245988
HARTREE_TO_KCAL_MOL = 627.5094740637137
HARTREE_BOHR_TO_EV_ANGSTROM = 51.42206747632595  # gradient: Eh/bohr -> eV/Angstrom
AU_DIPOLE_TO_DEBYE = 2.541746230034

# Empirical shift of the xtb --vipea protocol (0.178069 Eh), subtracted
# from both delta-SCC IP and EA.  Value as printed by xtb for water.
IPEA_SHIFT_EV = 4.8455

METHODS = ("GFN2-xTB", "GFN1-xTB", "IPEA1-xTB")
SOLVATION_MODELS = ("alpb", "gbsa")

# Solvents recognised by the ALPB / GBSA implementations in tblite.
# The GUI presents these in an editable combo box: any other name tblite
# knows can be typed in, and an unknown name fails loudly at run time.
SOLVENTS = (
    "water",
    "methanol",
    "ethanol",
    "acetonitrile",
    "acetone",
    "dmso",
    "dmf",
    "thf",
    "dichloromethane",
    "chloroform",
    "toluene",
    "benzene",
    "hexane",
    "octanol",
    "nitromethane",
    "ether",
    "ethylacetate",
    "dioxane",
    "cs2",
    "aniline",
)


def derive_charge_and_multiplicity(mol) -> tuple[int, int]:
    """Read total charge and spin multiplicity off an RDKit molecule.

    Mirrors the xTB Optimizer plugin's logic -- multiplicity from the
    explicit radical electrons, reconciled with the electron count so xTB
    is never handed an impossible combination -- with one correction:
    implicit hydrogens are included in the electron count (the Optimizer
    counts graph atoms only, which misfires on molecules without
    explicit Hs; through its GUI that path is unreachable because the
    missing-H guard fires first, and the same holds here).
    """
    from rdkit import Chem

    charge = Chem.GetFormalCharge(mol)
    unpaired = sum(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms())

    # Implicit hydrogens carry electrons too: count them, or the parity
    # reconciliation below misfires on molecules without explicit Hs
    # (a methyl radical would come out as a singlet).
    n_electrons = sum(
        atom.GetAtomicNum() + atom.GetTotalNumHs() for atom in mol.GetAtoms()
    ) - charge
    if (n_electrons - unpaired) % 2 != 0:
        unpaired = unpaired + 1 if unpaired == 0 else unpaired - 1

    return charge, unpaired + 1


def _make_calculator(numbers, positions_bohr, *, method, charge, multiplicity,
                     solvation=None, electric_field=None,
                     spin_polarization=None, accuracy=1.0,
                     electronic_temperature=300.0, max_iterations=250):
    """Build a tblite Calculator with all requested interactions attached."""
    from tblite.interface import Calculator

    calc = Calculator(
        method,
        np.asarray(numbers, dtype=int),
        np.asarray(positions_bohr, dtype=float),
        charge=charge,
        uhf=multiplicity - 1,
    )
    calc.set("verbosity", 0)
    calc.set("accuracy", accuracy)
    calc.set("max-iter", max_iterations)
    calc.set("temperature", electronic_temperature * 3.166808578545117e-6)

    if solvation is not None:
        model, solvent = solvation
        if model not in SOLVATION_MODELS:
            raise ValueError(f"Unsupported solvation model: {model!r}")
        calc.add(f"{model}-solvation", solvent)
    if electric_field is not None:
        calc.add("electric-field", [float(v) for v in electric_field])
    if spin_polarization is not None:
        calc.add("spin-polarization", float(spin_polarization))
    return calc


def _summarise(res, numbers) -> dict:
    """Turn a tblite single-point result into plain, unit-labelled data."""
    energy_eh = float(res.get("energy"))
    gradient = np.asarray(res.get("gradient"), dtype=float)  # Eh/bohr
    forces = -gradient * HARTREE_BOHR_TO_EV_ANGSTROM  # eV/Angstrom
    force_norms = np.sqrt((forces ** 2).sum(axis=1))

    dipole_au = np.asarray(res.get("dipole"), dtype=float)
    dipole_debye = dipole_au * AU_DIPOLE_TO_DEBYE

    orb_e = np.asarray(res.get("orbital-energies"), dtype=float)  # Eh
    orb_occ = np.asarray(res.get("orbital-occupations"), dtype=float)
    occupied = orb_occ > 0.5
    homo = lumo = gap = None
    if occupied.any() and (~occupied).any():
        homo = float(orb_e[occupied].max()) * HARTREE_TO_EV
        lumo = float(orb_e[~occupied].min()) * HARTREE_TO_EV
        gap = lumo - homo

    bond_orders_raw = np.asarray(res.get("bond-orders"), dtype=float)
    wiberg = bond_orders_raw[:, :, 0] if bond_orders_raw.ndim == 3 else bond_orders_raw
    bond_orders = [
        (i, j, float(wiberg[i, j]))
        for i in range(len(numbers))
        for j in range(i + 1, len(numbers))
        if abs(wiberg[i, j]) >= 0.05
    ]

    return {
        "energy_hartree": energy_eh,
        "energy_ev": energy_eh * HARTREE_TO_EV,
        "energy_kcal_mol": energy_eh * HARTREE_TO_KCAL_MOL,
        "atom_energies_ev": (
            np.asarray(res.get("energies"), dtype=float) * HARTREE_TO_EV
        ).tolist(),
        "forces_ev_per_angstrom": forces.tolist(),
        "max_force_ev_per_angstrom": float(force_norms.max()),
        "rms_force_ev_per_angstrom": float(np.sqrt((force_norms ** 2).mean())),
        "charges": np.asarray(res.get("charges"), dtype=float).tolist(),
        "dipole_debye": dipole_debye.tolist(),
        "dipole_magnitude_debye": float(np.linalg.norm(dipole_debye)),
        "quadrupole_au": np.asarray(res.get("quadrupole"), dtype=float).tolist(),
        "orbital_energies_ev": (orb_e * HARTREE_TO_EV).tolist(),
        "orbital_occupations": orb_occ.tolist(),
        "homo_ev": homo,
        "lumo_ev": lumo,
        "homo_lumo_gap_ev": gap,
        "bond_orders": bond_orders,
    }


def run_singlepoint(numbers, positions_angstrom, *, method="GFN2-xTB",
                    charge=0, multiplicity=1, solvation=None,
                    electric_field=None, spin_polarization=None,
                    accuracy=1.0, electronic_temperature=300.0,
                    max_iterations=250) -> dict:
    """Run one tblite single point and return the summarised properties.

    ``solvation`` is ``(model, solvent)`` with model ``"alpb"`` or
    ``"gbsa"``, or None for a gas-phase calculation.  CPCM / COSMO / PCM
    are not offered: they need a ddX-enabled tblite build, which the
    standard wheels do not ship (verified against tblite 0.8.0 -- the
    interactions raise ``TBLiteValueError: not supported``).
    """
    positions_bohr = np.asarray(positions_angstrom, dtype=float) * BOHR_PER_ANGSTROM
    calc = _make_calculator(
        numbers, positions_bohr, method=method, charge=charge,
        multiplicity=multiplicity, solvation=solvation,
        electric_field=electric_field, spin_polarization=spin_polarization,
        accuracy=accuracy, electronic_temperature=electronic_temperature,
        max_iterations=max_iterations,
    )
    result = _summarise(calc.singlepoint(), numbers)
    result.update({
        "mode": "singlepoint",
        "method": method,
        "charge": charge,
        "multiplicity": multiplicity,
        "solvation": solvation,
    })
    return result


def run_ip_ea(numbers, positions_angstrom, *, charge=0, multiplicity=1,
              solvation=None, accuracy=1.0, electronic_temperature=300.0,
              max_iterations=250) -> dict:
    """Vertical IP / EA with IPEA1-xTB at a fixed geometry.

    Follows the xtb program's --vipea protocol: a delta-SCC difference of
    IPEA1 total energies (reference vs. one electron removed / added at
    the same geometry), minus the empirical IPEA shift of 4.8455 eV
    (0.178069 Eh, ``global_ipeashift``).  Removing or adding an electron
    flips the electron-count parity, so both ion states take one more
    unpaired electron than the reference (closed shell -> doublet ions).

    Reference check (xtb documentation, water): raw differences of
    18.64 / 2.81 eV minus the shift give IP 13.79 eV / EA -2.03 eV.
    Note the IPEA1 HOMO energy (-12.61 eV for water) landing on the
    experimental IP is a coincidence of that one molecule; it is not
    the protocol.
    """
    positions_bohr = np.asarray(positions_angstrom, dtype=float) * BOHR_PER_ANGSTROM

    def energy(chg, mult):
        calc = _make_calculator(
            numbers, positions_bohr, method="IPEA1-xTB", charge=chg,
            multiplicity=mult, solvation=solvation, accuracy=accuracy,
            electronic_temperature=electronic_temperature,
            max_iterations=max_iterations,
        )
        return float(calc.singlepoint().get("energy"))

    e_ref = energy(charge, multiplicity)
    e_cation = energy(charge + 1, multiplicity + 1)
    e_anion = energy(charge - 1, multiplicity + 1)

    result = run_singlepoint(
        numbers, positions_angstrom, method="IPEA1-xTB", charge=charge,
        multiplicity=multiplicity, solvation=solvation, accuracy=accuracy,
        electronic_temperature=electronic_temperature,
        max_iterations=max_iterations,
    )
    result.update({
        "mode": "ip_ea",
        "cation_energy_hartree": e_cation,
        "anion_energy_hartree": e_anion,
        "ipea_shift_ev": IPEA_SHIFT_EV,
        "vertical_ip_ev": (e_cation - e_ref) * HARTREE_TO_EV - IPEA_SHIFT_EV,
        "vertical_ea_ev": (e_ref - e_anion) * HARTREE_TO_EV - IPEA_SHIFT_EV,
    })
    return result
