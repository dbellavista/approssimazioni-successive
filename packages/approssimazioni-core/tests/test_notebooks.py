import nbformat
import pytest

from approssimazioni.core.notebooks import build_notebook, load_cells
from approssimazioni.core.study import load_study

CELLS = [("md", "# Title"), ("code", "x = 1")]


def test_writes_then_skips_unchanged_sources(tmp_path):
    path = tmp_path / "nb" / "01_intro.ipynb"
    assert build_notebook(path, CELLS)
    notebook = nbformat.read(path, as_version=4)
    assert [c.cell_type for c in notebook.cells] == ["code", "markdown", "code"]
    notebook.cells[2].outputs = [nbformat.v4.new_output("stream", text="kept")]
    nbformat.write(notebook, path)
    assert not build_notebook(path, CELLS)
    assert nbformat.read(path, as_version=4).cells[2].outputs
    assert build_notebook(path, CELLS, force=True)
    assert not nbformat.read(path, as_version=4).cells[2].outputs


def test_rejects_unknown_cell_kind(tmp_path):
    with pytest.raises(ValueError, match="Unknown cell kind"):
        build_notebook(tmp_path / "x.ipynb", [("raw", "x")])


def test_loads_cell_package(tmp_path):
    root = tmp_path / "demo"
    (root / "notebook_cells").mkdir(parents=True)
    (root / "study.toml").write_text('name = "demo"\ntitle = "T"\ndescription = "Q"\n')
    (root / "notebook_cells" / "__init__.py").write_text(
        'NOTEBOOKS = {"01_intro": [("md", "# Hi")]}\n'
    )
    module = load_cells(load_study(root))
    assert module is not None
    assert module.NOTEBOOKS["01_intro"] == [("md", "# Hi")]


def test_study_without_cells_returns_none(tmp_path):
    root = tmp_path / "demo"
    root.mkdir()
    (root / "study.toml").write_text('name = "demo"\ntitle = "T"\ndescription = "Q"\n')
    assert load_cells(load_study(root)) is None
