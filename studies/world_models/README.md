# World models: from the idea to JEPA

- **Question:** what is a world model, why does Yann LeCun propose learning one by predicting in a learned representation space (joint-embedding predictive architectures, JEPA) instead of generating pixels, and what do I-JEPA and V-JEPA actually learn? The study moves from theory to small reproductions and tests.
- **Sources:** collected, screened and reviewed in the research vault topic `world-models`; posts and notebooks cite papers directly (authors, title, year, link). No claim about a paper before its full text has been read.
- **Status:** active. The first two notebooks investigate [pixel and embedding prediction](notebooks/01_pixels_and_embeddings.ipynb) and [representation collapse](notebooks/02_representation_collapse.ipynb) on the same synthetic ring. The results are in [findings](reports/findings.md).
- **Where things are:** notebook sources `notebook_cells/` (generated into `notebooks/`, numbered from 01), findings `reports/findings.md`, reusable code `packages/approssimazioni-world-models` (`approssimazioni.world_models`, torch), tests in its `tests/`.
- **Compute:** notebooks that only explain or plot run on the laptop; small training runs on a home server; GPU runs (larger reproductions, pretrained video models) on a workstation with an NVIDIA GPU. Each notebook says where it was executed and how long it took.
- **Pitfalls specific to this study:**
  - A toy reproduction is not the paper's result: state model size, data and compute next to every comparison with published numbers.
  - "World model" is used for different things (control and reinforcement learning, self-supervised representations, video generators); say which meaning a sentence uses.
