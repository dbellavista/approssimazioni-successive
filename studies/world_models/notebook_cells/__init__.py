"""Cell sources for the motion prediction and collapse notebooks."""

from approssimazioni.core.notebooks import DEFAULT_SETUP

SETUP = (
    DEFAULT_SETUP
    + """
from collections import defaultdict
from statistics import mean, stdev
from time import perf_counter

import matplotlib.pyplot as plt
import torch

from approssimazioni.world_models.device import best_device
from approssimazioni.world_models.motion import run_prediction

started = perf_counter()
torch.set_num_threads(2)
device = best_device()
seeds = (11, 23, 37, 51, 79)
print(f"Runtime: {os.environ.get('STUDY_RUN_ENVIRONMENT', 'local')}, device: {device}")
print(f"Revision: {os.environ.get('STUDY_REVISION', 'unrecorded')}")
print(f"PyTorch: {torch.__version__}, seeds: {seeds}")
"""
)

NOTEBOOKS = {
    "01_pixels_and_embeddings": [
        (
            "md",
            """# Predicting pixels and embeddings on a ring

A point moves one cell per step around a 12-cell ring. The starting cell is uniform
and the direction is sampled independently. Each observation has independent
Gaussian noise. The first two frames are context and the next two are the target
window. The pixel predictor learns the last frame. The embedding predictor learns
the encoded target window, using variance and covariance penalties on the embeddings.

Both models see the same training examples and have the same encoder architecture.
The target signal and parameter counts differ. This is a deterministic pixel
regression baseline and a small joint-embedding predictor with a shared encoder.
Generative pixel models can predict a distribution over futures. The experiment
compares these two objectives under this particular corruption process.

We train a separate linear position probe on each predictor's output, using 1024
fresh labelled examples, then score it on a separate set of 2048 trajectories.
The models receive no position labels during training. Error is shortest distance
around the ring in cells. Persistence keeps the observed position from the last
context frame, estimated as its brightest cell. All splits use independent draws.
A training run takes 500 steps with batches of 128 sampled from 4096 trajectories.
""",
        ),
        (
            "code",
            """noise_levels = (0.0, 0.2, 0.45, 0.7)
results = defaultdict(list)
for seed in seeds:
    for noise in noise_levels:
        for objective in ("pixel", "embedding"):
            result = run_prediction(objective, noise, seed, device)
            results[objective, noise].append(result)

print("noise   objective     mean error   seed SD   parameters")
for noise in noise_levels:
    for objective in ("pixel", "embedding"):
        group = results[objective, noise]
        errors = [run.motion_error for run in group]
        print(f"{noise:4.2f}    {objective:11s}   {mean(errors):.4f}       "
              f"{stdev(errors):.4f}    {group[0].parameters}")
    errors = [run.persistence_error for run in results["pixel", noise]]
    print(f"{noise:4.2f}    persistence   {mean(errors):.4f}       {stdev(errors):.4f}")
""",
        ),
        (
            "code",
            """fig, ax = plt.subplots(figsize=(7, 4))
for objective, label in (("pixel", "Pixel prediction"), ("embedding", "Embedding prediction")):
    groups = [[run.motion_error for run in results[objective, noise]] for noise in noise_levels]
    ax.errorbar(noise_levels, [mean(group) for group in groups],
                yerr=[stdev(group) for group in groups], marker="o", capsize=3, label=label)
ax.plot(noise_levels, [mean(run.persistence_error for run in results["pixel", noise])
                       for noise in noise_levels], "k--", label="Last observation")
ax.set(xlabel="Observation noise (Gaussian standard deviation)",
       ylabel="Held-out position error (cells)", ylim=(0, None))
ax.legend()
plt.show()
print(f"Elapsed: {perf_counter() - started:.1f} s")
""",
        ),
    ],
    "02_representation_collapse": [
        (
            "md",
            """# When the prediction target can collapse

If the shared encoder always returns a constant and the predictor returns the
same constant, the embedding prediction error is exactly zero for any pair.
That is an exact solution of the unconstrained objective. This notebook also tests
what the optimizer actually does when initialized normally.

We reuse the ring, the data split sizes, the encoder, AdamW and the training budget
from notebook 01. With the noise fixed at 0.2, we change only whether both
encoder windows pay a VICReg-inspired variance floor and a covariance penalty.
VICReg matches embeddings of augmented views. Here a separate predictor connects
different times and the penalty acts on the shared encoder's windows.

We compare raw prediction MSE descriptively. The loss is sensitive to embedding
scale, so the two versions do not have a common error unit. To check for motion
information, we fit identical linear probes on the frozen context encoders and
measure the prediction of the same future position on held-out trajectories.
""",
        ),
        (
            "code",
            """noise = 0.2
groups = {
    label: [run_prediction("embedding", noise, seed, device, regularize=regularize,
                           probe_encoder=True) for seed in seeds]
    for label, regularize in (("prediction only", False), ("with spread penalty", True))
}
metrics = ("embedding_std", "prediction_loss", "motion_error")
for label, runs in groups.items():
    print(label)
    print(f"  parameters: {runs[0].parameters}")
    for metric in metrics:
        values = [getattr(run, metric) for run in runs]
        print(f"  {metric}: mean {mean(values):.6g}, seed SD {stdev(values):.6g}")
persistence = mean(run.persistence_error for run in groups["prediction only"])
print(f"Last-observation position error: {persistence:.4f} cells")
""",
        ),
        (
            "code",
            """fig, (spread_ax, motion_ax) = plt.subplots(1, 2, figsize=(8, 3.8))
labels = list(groups)
for ax, metric, ylabel in (
    (spread_ax, "embedding_std", "Mean embedding standard deviation"),
    (motion_ax, "motion_error", "Held-out position error (cells)"),
):
    for index, (label, runs) in enumerate(groups.items()):
        values = [getattr(run, metric) for run in runs]
        ax.scatter([index] * len(values), values, alpha=0.6)
        ax.scatter(index, mean(values), marker="_", color="black", s=180)
    ax.set_xticks(range(len(labels)), labels, rotation=15)
    ax.set(ylabel=ylabel, ylim=(0, None))
motion_ax.axhline(persistence, ls="--", color="black", label="Last observation")
motion_ax.legend()
fig.tight_layout()
plt.show()
print(f"Elapsed: {perf_counter() - started:.1f} s")
""",
        ),
    ],
}
