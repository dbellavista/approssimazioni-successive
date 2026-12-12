from pathlib import Path

import pytest

from approssimazioni.core.study import load_studies, load_study

TOML = """name = "{name}"
title = "T"
description = "Q"
status = "{status}"
visibility = "{visibility}"
"""


def write(base: Path, name: str, status="draft", visibility="public", folder=None):
    root = base / (folder or name)
    root.mkdir(parents=True)
    (root / "study.toml").write_text(
        TOML.format(name=name, status=status, visibility=visibility)
    )
    return root


def test_loads_studies_and_skips_template(tmp_path):
    write(tmp_path, "world_models")
    write(tmp_path, "secret", visibility="private")
    write(tmp_path, "template", folder="_template")
    studies = load_studies(tmp_path)
    assert sorted(studies) == ["secret", "world_models"]
    assert studies["world_models"].public
    assert not studies["secret"].public
    assert studies["world_models"].cells == tmp_path / "world_models/notebook_cells"


def test_rejects_name_that_differs_from_folder(tmp_path):
    root = write(tmp_path, "other", folder="world_models")
    with pytest.raises(ValueError, match="differs from its folder"):
        load_study(root)


@pytest.mark.parametrize(
    ("status", "visibility", "message"),
    [("done", "public", "status"), ("draft", "hidden", "visibility")],
)
def test_rejects_unknown_values(tmp_path, status, visibility, message):
    root = write(tmp_path, "s", status=status, visibility=visibility)
    with pytest.raises(ValueError, match=message):
        load_study(root)
