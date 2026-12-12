"""Registry of studies: every `studies/<name>/study.toml` describes one study."""

import tomllib
from dataclasses import dataclass
from pathlib import Path

STATUSES = ("draft", "active", "archived")
VISIBILITIES = ("public", "private")


@dataclass(frozen=True)
class Study:
    name: str
    title: str
    description: str
    status: str
    root: Path
    notebooks: Path
    cells: Path
    reports: Path
    publications: Path
    visibility: str = "public"
    member: str = ""

    @property
    def public(self) -> bool:
        return self.visibility == "public"


def load_study(folder: Path) -> Study:
    """Read `folder/study.toml`; the name must match the folder (except the template)."""
    cfg = tomllib.loads((folder / "study.toml").read_text())
    if cfg["name"] != folder.name and folder.name != "_template":
        raise ValueError(
            f"study.toml name {cfg['name']!r} differs from its folder {folder.name!r}"
        )
    status = cfg.get("status", "draft")
    visibility = cfg.get("visibility", "public")
    if status not in STATUSES:
        raise ValueError(f"{folder.name}: status must be one of {STATUSES}")
    if visibility not in VISIBILITIES:
        raise ValueError(f"{folder.name}: visibility must be one of {VISIBILITIES}")
    return Study(
        name=cfg["name"],
        title=cfg["title"],
        description=cfg["description"],
        status=status,
        root=folder,
        notebooks=(folder / cfg.get("notebooks", "notebooks")).resolve(),
        cells=(folder / cfg.get("cells", "notebook_cells")).resolve(),
        reports=(folder / cfg.get("reports", "reports")).resolve(),
        publications=(folder / cfg.get("publications", "publications")).resolve(),
        visibility=visibility,
        member=cfg.get("member", ""),
    )


def load_studies(base: Path) -> dict[str, Study]:
    """All studies under `base` by name; the `_template` skeleton is skipped."""
    return {
        study.name: study
        for study in (
            load_study(path.parent)
            for path in sorted(base.glob("*/study.toml"))
            if path.parent.name != "_template"
        )
    }
