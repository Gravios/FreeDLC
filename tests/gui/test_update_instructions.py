"""FreeDLC and napari-freedlc update from their git clones, never from PyPI (gui/utils.py)."""

import pytest

pytest.importorskip("PySide6")

from deeplabcut.gui import utils


def test_the_instructions_name_the_clones_and_never_pypi_packages(tmp_path, monkeypatch):
    fdlc = tmp_path / "FreeDLC"
    ndlc = tmp_path / "napari-freedlc"
    for clone, package in ((fdlc, "deeplabcut"), (ndlc, "src/napari_deeplabcut")):
        (clone / ".git").mkdir(parents=True)
        (clone / package).mkdir(parents=True)
    import napari_deeplabcut

    import deeplabcut
    monkeypatch.setattr(deeplabcut, "__file__", str(fdlc / "deeplabcut" / "__init__.py"))
    monkeypatch.setattr(napari_deeplabcut, "__file__", str(ndlc / "src/napari_deeplabcut" / "__init__.py"))
    monkeypatch.setattr(napari_deeplabcut, "__version__", "0.4.0+freedlc")

    text = utils.update_instructions()
    assert f"git -C {fdlc} pull" in text and f"git -C {ndlc} pull" in text
    assert f'pip install -e "{fdlc}" -e "{ndlc}"' in text
    assert "pip install -U" not in text and "not napari-freedlc" not in text


def test_the_pypi_plugin_is_pointed_at_the_fork(monkeypatch):
    import napari_deeplabcut

    monkeypatch.setattr(napari_deeplabcut, "__version__", "0.4.0")
    assert "is not napari-freedlc" in utils.update_instructions()


def test_without_a_clone_the_folder_names_stand_in(monkeypatch, tmp_path):
    import deeplabcut

    monkeypatch.setattr(deeplabcut, "__file__", str(tmp_path / "site-packages/deeplabcut/__init__.py"))
    assert "git -C FreeDLC pull" in utils.update_instructions()
