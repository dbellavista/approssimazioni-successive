"""Generate study notebooks from cell modules so they stay reproducible and diff-able.

A study keeps its notebook sources in `studies/<name>/notebook_cells/__init__.py`, which
defines `NOTEBOOKS: dict[str, list[tuple[str, str]]]` (notebook name to `("md" | "code",
source)` cells) and optionally `SETUP`, the first code cell of every notebook.
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import nbformat

from approssimazioni.core.study import Study

DEFAULT_SETUP = """import os
from pathlib import Path

# Run from the repository root so data/ paths resolve (notebooks sit in studies/<name>/notebooks).
while not Path("pyproject.toml").exists() and Path.cwd() != Path.cwd().parent:
    os.chdir(Path.cwd().parent)
"""

Cell = tuple[str, str]


def load_cells(study: Study) -> ModuleType | None:
    """Import the study's cell package (it is not on the import path); None if absent."""
    init = study.cells / "__init__.py"
    if not init.is_file():
        return None
    name = f"notebook_cells_{study.name}"
    spec = importlib.util.spec_from_file_location(
        name, init, submodule_search_locations=[str(study.cells)]
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load notebook cells of {study.name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def build_notebook(
    path: Path, cells: list[Cell], setup: str = DEFAULT_SETUP, *, force: bool = False
) -> bool:
    """Write the notebook at `path`; return False, leaving the file untouched, when the
    cell sources equal the ones on disk, so executed outputs are never wiped."""
    notebook = nbformat.v4.new_notebook()
    notebook.cells = [nbformat.v4.new_code_cell(setup)]
    for kind, text in cells:
        if kind == "md":
            notebook.cells.append(nbformat.v4.new_markdown_cell(text))
        elif kind == "code":
            notebook.cells.append(nbformat.v4.new_code_cell(text))
        else:
            raise ValueError(f"Unknown cell kind {kind!r}: use 'md' or 'code'")
    notebook.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    if path.exists() and not force:
        old = nbformat.read(path, as_version=4)
        if [(c.cell_type, c.source) for c in old.cells] == [
            (c.cell_type, c.source) for c in notebook.cells
        ]:
            return False
    path.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, path)
    return True
