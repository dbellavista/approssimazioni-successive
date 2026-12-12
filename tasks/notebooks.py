"""Generate notebooks from their cell modules and execute them."""

from invoke import Context, task

from approssimazioni.core.notebooks import DEFAULT_SETUP, build_notebook, load_cells
from approssimazioni.core.study import load_studies
from tasks.common import ROOT


def _selected(study: str, names: list[str]) -> list[tuple[str, str]]:
    studies = load_studies(ROOT / "studies")
    if study and study not in studies:
        raise ValueError(f"Unknown study: {study}")
    pairs = []
    for current in studies.values():
        if study and current.name != study:
            continue
        module = load_cells(current)
        for name in getattr(module, "NOTEBOOKS", {}):
            if not names or name in names:
                pairs.append((current.name, name))
    if missing := set(names) - {name for _, name in pairs}:
        raise ValueError(f"Unknown notebooks: {', '.join(sorted(missing))}")
    return pairs


@task(
    iterable=["name"],
    help={"study": "limit to one study", "name": "notebook name (repeatable)"},
)
def build(
    c: Context, study: str = "", name: list[str] | None = None, force: bool = False
):
    """Write notebooks whose cell sources changed; executed outputs of unchanged
    notebooks are kept. Re-execute the ones reported as written."""
    studies = load_studies(ROOT / "studies")
    written = []
    for study_name, notebook in _selected(study, name or []):
        current = studies[study_name]
        module = load_cells(current)
        if module is None:  # _selected only yields studies with cells
            continue
        path = current.notebooks / f"{notebook}.ipynb"
        setup = getattr(module, "SETUP", DEFAULT_SETUP)
        if build_notebook(path, module.NOTEBOOKS[notebook], setup, force=force):
            written.append(f"{study_name}/{notebook}")
    print("written (re-execute):", ", ".join(written) or "none, all up to date")


@task(
    iterable=["name"],
    help={"study": "limit to one study", "name": "notebook name (repeatable)"},
)
def execute(c: Context, study: str = "", name: list[str] | None = None) -> None:
    """Execute notebooks in place with nbconvert (outputs are committed)."""
    studies = load_studies(ROOT / "studies")
    for study_name, notebook in _selected(study, name or []):
        path = studies[study_name].notebooks / f"{notebook}.ipynb"
        c.run(
            "uv run --no-sync jupyter nbconvert --to notebook --execute --inplace "
            f"{path.relative_to(ROOT)}",
            pty=True,
        )
