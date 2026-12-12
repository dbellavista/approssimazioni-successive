# Architecture

The virtual root shares one lockfile and environment across `packages/*` and `apps/*`.
Libraries own regular packages below the PEP 420 namespace `approssimazioni`.

- `approssimazioni-core`: the study registry (`approssimazioni.core.study`), notebook
  generation from cell modules (`approssimazioni.core.notebooks`), and Loguru
  configuration. It never imports a study.
- One member per study that needs reusable code, `packages/approssimazioni-<study>`
  (import `approssimazioni.<study>`), depending on core. It owns the study's runtime
  dependencies, so heavy libraries (e.g. torch) stay out of the other studies. Studies
  never import each other: promote a shared piece to core (or a new shared member) first.
- Study content (notebook sources, generated notebooks, findings, article drafts) lives
  in `studies/<name>/`, not in a package.

The root `notebooks` dependency group holds the notebook runtime (Jupyter kernel,
nbconvert, matplotlib) shared by every study; `dev` holds repository tooling.

See [the ownership ledger](workspace-ledger.toml). Update it when adding a member or
changing allowed internal dependencies; run `uv run inv workspace.check` afterward.
Applications own logging initialization; imports never reconfigure global sinks.
