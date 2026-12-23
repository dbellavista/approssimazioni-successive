# Successive Approximations: code and notebooks

Code and notebooks behind *Successive Approximations*, an English series on [Substack](https://danielebellavista.substack.com/) that learns technology and AI topics by rebuilding their key ideas in small experiments, one approximation at a time. It is a sister series of [Cifre significative](https://github.com/dbellavista/cifre-significative), which compares Italy with the rest of the European Union on public data.

The experiments are deliberately small. Each post says what a paper claims, what our reproduction shows and what is only the author's interpretation, and states the gap between a toy model and the paper's setting.

## The posts

One post per idea; every number in a post comes from an executed notebook in this repository or from a cited source.

| study | post | notebooks |
|---|---|---|
| World models | [What is a world model?](https://danielebellavista.substack.com/p/what-is-a-world-model) | none: the post discusses Ha and Schmidhuber (2018) and LeCun (2022) |
| World models | [Predict the pixels or predict what matters?](https://danielebellavista.substack.com/p/predict-the-pixels-or-predict-what) | [01_pixels_and_embeddings](studies/world_models/notebooks/01_pixels_and_embeddings.ipynb) |
| World models | [A perfect score that means nothing](https://danielebellavista.substack.com/p/a-perfect-score-that-means-nothing) | [02_representation_collapse](studies/world_models/notebooks/02_representation_collapse.ipynb) |

## What is here

| folder | content |
|---|---|
| `studies/world_models/` | the world models study: question and pitfalls (`README.md`), executed notebooks (`notebooks/`), their sources (`notebook_cells/`), results with numbers and limits (`reports/findings.md`) |
| `packages/approssimazioni-world-models/` | reusable code of that study (synthetic ring, predictors, probes) and its tests |
| `packages/approssimazioni-core/` | shared helpers: logging, notebook building, study metadata |
| `tasks/`, `scripts/` | repository automation (Invoke tasks) |
| `studies/_template/` | the skeleton of a new study |

## Reproduce

```bash
uv sync --all-packages
uv run inv study.list
uv run inv notebooks.build && uv run inv notebooks.execute
uv run inv check && uv run inv test.all
```

Notebooks are generated from `notebook_cells/`: edit those, not the `.ipynb` files. Each executed notebook records where it ran and how long it took. The current notebooks train small PyTorch models (a few thousand parameters, seconds of training) on Apple silicon (MPS); they also run on a CPU.

## Licenses

- **Code:** MIT (`LICENSE`).
- **Text, tables and figures** (`reports/`, notebooks' prose and plots): CC BY 4.0, crediting the author (`LICENSE-CC-BY-4.0.md`).
- Papers discussed in the posts and notebooks remain the work of their authors; they are cited, not redistributed.
