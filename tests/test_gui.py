"""GUI test: dialog end to end with a real (tiny) tblite calculation."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication
from rdkit import Chem
from rdkit.Chem import AllChem

from tblite_calculator.gui import TbliteCalculatorDialog


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


class FakeContext:
    def __init__(self, mol):
        self.current_mol = mol
        self._windows = {}
        self.status_messages = []

    def get_main_window(self):
        return None

    def get_window(self, name):
        return self._windows.get(name)

    def register_window(self, name, window):
        self._windows[name] = window

    def show_status_message(self, text, timeout=0):
        self.status_messages.append(text)


def _water_mol():
    mol = Chem.AddHs(Chem.MolFromSmiles("O"))
    AllChem.EmbedMolecule(mol, randomSeed=42)
    return mol


def test_dialog_singlepoint_end_to_end(app):
    ctx = FakeContext(_water_mol())
    dialog = TbliteCalculatorDialog(ctx)
    dialog._on_run()
    assert dialog._worker is not None
    dialog._worker.wait(30000)
    app.processEvents()
    assert "Energy:" in dialog.txt_summary.toPlainText()
    assert dialog.tbl_charges.rowCount() == 3
    assert dialog.tbl_orbitals.rowCount() > 0
    assert dialog.lbl_status.text() == "Done."
    dialog.done(0)


def test_dialog_ip_ea_mode(app):
    ctx = FakeContext(_water_mol())
    dialog = TbliteCalculatorDialog(ctx)
    dialog.combo_mode.setCurrentIndex(1)
    dialog._on_run()
    dialog._worker.wait(30000)
    app.processEvents()
    text = dialog.txt_summary.toPlainText()
    assert "Vertical IP:" in text and "Vertical EA:" in text
    dialog.done(0)
