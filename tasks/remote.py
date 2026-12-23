"""Execute committed notebooks through SSH in an isolated workspace."""

import io
import os
import shlex
import subprocess
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

import nbformat
from invoke import Context, task

from approssimazioni.core.notebooks import DEFAULT_SETUP, build_notebook, load_cells
from approssimazioni.core.study import load_studies
from tasks.common import ROOT
from tasks.notebooks import _selected


def _remote_command(
    uv: str, revision: str, environment: str, study: str, names: list[str]
) -> str:
    selection = ["--study", study]
    for name in names:
        selection.extend(["--name", name])
    paths = [f"studies/{study}/notebooks/{name}.ipynb" for name in names]
    # Stdout carries only the output archive. Keep task logs on stderr, and give the
    # tasks no stdin: the rest of the input archive (tar padding) would reach them.
    uv_directory = Path(uv).parent
    commands = [
        "set -eu",
        "work=$(mktemp -d)",
        """trap 'rm -rf -- "$work"' EXIT""",
        'cd "$work"',
        "tar -xf -",
        shlex.join(
            [
                "export",
                f"STUDY_REVISION={revision}",
                f"STUDY_RUN_ENVIRONMENT={environment}",
            ]
        ),
        shlex.join([uv, "sync", "--locked", "--all-packages"]) + " >&2 </dev/null",
        shlex.join(
            [uv, "run", "--no-sync", "inv", "notebooks.build", *selection, "--force"]
        )
        + " >&2 </dev/null",
        shlex.join([uv, "run", "--no-sync", "inv", "notebooks.execute", *selection])
        + " >&2 </dev/null",
        shlex.join(["tar", "-cf", "-", "--", *paths]),
    ]
    if uv_directory.is_absolute():
        commands.insert(1, f'export PATH={shlex.quote(str(uv_directory))}:"$PATH"')
    return shlex.join(["sh", "-c", "\n".join(commands)])


@task(iterable=["name"])
def execute(
    c: Context,
    host: str,
    study: str,
    name: list[str] | None = None,
    uv: str = "uv",
    environment: str = "remote",
) -> None:
    """Sync and run named notebooks from HEAD on an SSH host, then retrieve them."""
    if not study or not name:
        raise ValueError("Specify a study and at least one notebook name")
    names = [notebook for _, notebook in _selected(study, name)]
    current = load_studies(ROOT / "studies")[study]
    source = load_cells(current)
    if source is None:
        raise ValueError(f"No notebook cells for study {study}")
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    snapshot = subprocess.check_output(["git", "archive", revision], cwd=ROOT)
    result = subprocess.run(
        [
            "ssh",
            "-T",
            "-o",
            "BatchMode=yes",
            "--",
            host,
            _remote_command(uv, revision, environment, study, names),
        ],
        input=snapshot,
        capture_output=True,
        check=False,
    )
    if result.stderr:
        print(result.stderr.decode(errors="replace"), end="")
    result.check_returncode()

    # Check all returned notebooks before replacing any local outputs.
    current.notebooks.mkdir(parents=True, exist_ok=True)
    with (
        tarfile.open(fileobj=io.BytesIO(result.stdout), mode="r:") as archive,
        TemporaryDirectory(dir=current.notebooks) as temp,
    ):
        staging = Path(temp)
        for notebook in names:
            filename = f"{notebook}.ipynb"
            destination = staging / filename
            build_notebook(
                destination,
                source.NOTEBOOKS[notebook],
                getattr(source, "SETUP", DEFAULT_SETUP),
            )
            before = nbformat.read(destination, as_version=4)
            member = archive.extractfile(f"studies/{study}/notebooks/{filename}")
            if member is None:
                raise ValueError(f"Missing executed notebook: {filename}")
            raw = member.read()
            after = nbformat.reads(raw.decode(), as_version=4)
            if [(cell.cell_type, cell.source) for cell in before.cells] != [
                (cell.cell_type, cell.source) for cell in after.cells
            ]:
                raise ValueError(
                    f"Returned notebook differs from local cells: {filename}"
                )
            if any(
                cell.execution_count is None
                for cell in after.cells
                if cell.cell_type == "code"
            ):
                raise ValueError(f"Returned notebook is not fully executed: {filename}")
            destination.write_bytes(raw)

        for notebook in names:
            filename = f"{notebook}.ipynb"
            os.replace(staging / filename, current.notebooks / filename)
