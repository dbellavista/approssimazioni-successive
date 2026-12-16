"""Notebook sources of this study: `inv notebooks.build --study <name>` writes them.

NOTEBOOKS maps a notebook name (numbered, e.g. "01_intro") to its cells, each a
("md" | "code", source) pair. Define SETUP to replace the default first cell.
"""

NOTEBOOKS: dict[str, list[tuple[str, str]]] = {}
