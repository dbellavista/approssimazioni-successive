"""Study scaffolding and registry."""

import re
import shutil

from invoke import Context, task

from approssimazioni.core.study import load_studies
from tasks.common import ROOT

STUDIES = ROOT / "studies"
NAME = re.compile(r"[a-z][a-z0-9_]*")


@task(name="list")
def list_studies(c: Context) -> None:
    """List the registered studies: name, status, visibility, title."""
    for study in load_studies(STUDIES).values():
        print(" | ".join((study.name, study.status, study.visibility, study.title)))


@task(
    help={
        "name": "folder and registry name (snake_case)",
        "title": "human title of the study",
        "question": "one sentence: what the study wants to understand",
        "private": "exclude the study from the public export",
    }
)
def new(
    c: Context, name: str, title: str, question: str, private: bool = False
) -> None:
    """Copy studies/_template into studies/NAME and fill in its study.toml."""
    if not NAME.fullmatch(name):
        raise ValueError(f"Study name must be snake_case: {name!r}")
    target = STUDIES / name
    if target.exists():
        raise FileExistsError(f"Study already exists: {target}")
    shutil.copytree(STUDIES / "_template", target)
    config = target / "study.toml"
    values = {
        "name": name,
        "title": title,
        "description": question,
        "visibility": "private" if private else "public",
    }
    text = config.read_text()
    for key, value in values.items():
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        text = re.sub(
            rf'^{key} = "[^"]*"',
            lambda _, k=key, v=escaped: f'{k} = "{v}"',
            text,
            flags=re.M,
        )
    config.write_text(text)
    print(f"created {target.relative_to(ROOT)}: fill in README.md, then add notebooks")
    if private:
        print("private study: add its folders to `exclude` in publish/manifest.toml")
