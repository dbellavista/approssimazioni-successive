# Studies

Each folder is one study: a topic learnt by reading the literature, rebuilding the key ideas in code, and writing about them. A study is registered by its `study.toml` (`uv run inv study.list`).

| study | question | status |
|---|---|---|
| [World models](world_models/) | What can we learn by predicting in representation space? | active |
| [AI & Tech Briefing](ai_tech_briefing/) | What actually happened behind the latest AI and tech headlines? | active |
| [`_template/`](_template/) | skeleton copied by `inv study.new` | |

A study's content lives in `studies/<name>/` (`study.toml`, README, `notebook_cells/`, generated `notebooks/`, `reports/findings.md`); code that its notebooks reuse lives in a workspace member (`packages/approssimazioni-<name>`) with the study's own dependencies, so heavy libraries stay out of studies that do not need them. Shared tooling goes in `approssimazioni-core`, which never imports a study; studies do not import each other.

New study: `uv run inv study.new <name> "<Title>" "<question>" [--private]`.
