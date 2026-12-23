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
""",
        ),
        (
            "md",
            """## How readable is the input?

Both models must find the point in the two context frames before they can
predict it. We count how often the true cell is the brightest cell of a noisy
frame, for one frame and for both context frames, on 100000 fresh trajectories.
This uses no model. When the direction cannot be read, guessing that the point
did not move costs 2 cells, the same as the average of guessing either direction
from a correctly located point (0 or 4 cells).
""",
        ),
        (
            "code",
            """from approssimazioni.world_models.motion import trajectories

sample = trajectories(100_000, torch.Generator().manual_seed(0))
print("noise   brightest is the point: one frame   both context frames")
for noise in noise_levels:
    found = sample.frames(noise)[:, :2].argmax(dim=-1) == sample.positions[:, :2]
    print(f"{noise:4.2f}    {found[:, 1].float().mean():.3f}"
          f"                              {found.all(dim=1).float().mean():.3f}")
""",
        ),
        (
            "md",
            """## Penalty balance

The embedding loss above adds the prediction MSE to a variance floor with weight 10
and a covariance term with weight 1, on both windows. VICReg (Bardes, Ponce and
LeCun, 2022, section 4.2) weights its invariance and variance terms equally,
λ = μ = 25 with ν = 1, and reports unstable training for very different λ and μ
(appendix D.4). Its invariance term sums squared differences over the embedding
dimensions, while MSE averages them, so relative to the paper our variance term is
160 times heavier. We repeat the embedding runs with the paper's balance, rescaled
to MSE: prediction 16, variance 1, covariance 1/25. Everything else is unchanged.
""",
        ),
        (
            "code",
            """from approssimazioni.world_models.motion import VICREG_WEIGHTS

for seed in seeds:
    for noise in noise_levels:
        results["embedding, VICReg balance", noise].append(
            run_prediction("embedding", noise, seed, device, weights=VICREG_WEIGHTS))

print("noise   objective                   mean error   seed SD   embedding SD")
for noise in noise_levels:
    for objective in ("embedding", "embedding, VICReg balance"):
        group = results[objective, noise]
        errors = [run.motion_error for run in group]
        spread = mean(run.embedding_std for run in group)
        print(f"{noise:4.2f}    {objective:25s}   {mean(errors):.4f}       "
              f"{stdev(errors):.4f}    {spread:.3f}")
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
That is an exact solution of the unconstrained objective. This notebook asks four
questions on the ring of notebook 01, with the noise fixed at 0.2:

1. What does the optimizer actually do from a normal initialization, step by step?
2. Which part of the VICReg-inspired penalty of notebook 01 prevents which failure:
   all embeddings shrinking to a point, or spreading along only a few directions?
3. Do the other remedies in the literature work here without any penalty: a
   stop-gradient on the target (SimSiam), a target encoder that is a moving average
   of the trained one (BYOL), and in-batch negatives (a contrastive loss, as in SimCLR)?
4. Does any of them change notebook 01's comparison with pixel prediction at noise 0.45?

We reuse the ring, the data split sizes, the encoder, AdamW and the training budget
from notebook 01. Raw prediction MSE is reported descriptively: it depends on the
embedding scale, so variants do not share an error unit. The common measure is a
linear probe fitted on the frozen context encoder (1024 labelled trajectories) that
predicts the final position on 2048 held-out trajectories. An untrained encoder,
probed the same way, is the reference for what training adds or removes.
""",
        ),
        (
            "code",
            """from approssimazioni.world_models.motion import LossWeights


def summarize(groups, title):
    print(title)
    print("variant                       error (cells)   seed SD   embedding SD   "
          "directions for 90%   largest direction share   prediction MSE")
    for label, runs in groups.items():
        errors = [run.motion_error for run in runs]
        print(f"{label:28s}  {mean(errors):.3f}           {stdev(errors):.3f}     "
              f"{mean(run.embedding_std for run in runs):.4f}         "
              f"{mean(directions(run.spectrum) for run in runs):4.1f}                "
              f"{mean(run.spectrum[0] / sum(run.spectrum) for run in runs):.3f}"
              f"                     {mean(run.prediction_loss for run in runs):.3g}")


def directions(spectrum, share=0.9):
    \"\"\"How many eigen-directions of the embedding covariance hold this share of the spread.\"\"\"
    total, running = sum(spectrum), 0.0
    for count, value in enumerate(spectrum, start=1):
        running += value
        if running >= share * total:
            return count
    return len(spectrum)


noise = 0.2


def train(seed, **options):
    return run_prediction("embedding", noise, seed, device, probe_encoder=True, **options)


untrained = [train(seed, steps=0) for seed in seeds]
persistence = mean(run.persistence_error for run in untrained)
print(f"Untrained encoder: {mean(run.motion_error for run in untrained):.3f} cells "
      f"(seed SD {stdev(run.motion_error for run in untrained):.3f}), "
      f"embedding SD {mean(run.embedding_std for run in untrained):.4f}")
print(f"Last-observation position error: {persistence:.4f} cells")
print(f"Parameters: {untrained[0].parameters}")
""",
        ),
        (
            "md",
            """## 1. The loss falls, the representation dies

We train the predictor without any penalty, with the full penalty of notebook 01,
and with a stop-gradient on the target (question 3, shown here for its curve),
recording every 10 steps the prediction MSE on the test set, the mean standard
deviation of the context embeddings across trajectories, and the probe error.
""",
        ),
        (
            "code",
            """curves = {
    "prediction only": dict(regularize=False),
    "with spread penalty": dict(),
    "stop-gradient target": dict(regularize=False, target="stop_gradient"),
}
histories = {label: [train(seed, history_every=10, **options).history for seed in seeds]
             for label, options in curves.items()}
steps = [checkpoint.step for checkpoint in histories["prediction only"][0]]
print("step   " + "   ".join(f"{label:>36s}" for label in curves))
print("       " + "   ".join(f"{'MSE':>12s} {'SD':>8s} {'error':>8s}    " for _ in curves))
for index, step in enumerate(steps):
    if step % 50:
        continue
    cells = []
    for runs in histories.values():
        points = [run[index] for run in runs]
        cells.append(f"{mean(p.prediction_loss for p in points):12.3g} "
                     f"{mean(p.embedding_std for p in points):8.4f} "
                     f"{mean(p.motion_error for p in points):8.3f}    ")
    print(f"{step:4d}   " + "   ".join(cells))
""",
        ),
        (
            "code",
            """fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
for label, runs in histories.items():
    for ax, metric in zip(axes, ("prediction_loss", "embedding_std", "motion_error")):
        ax.plot(steps, [mean(getattr(run[i], metric) for run in runs)
                        for i in range(len(steps))], label=label)
axes[0].set(yscale="log", ylabel="Prediction MSE (test)")
axes[1].set(yscale="log", ylabel="Mean embedding standard deviation")
axes[2].set(ylabel="Probe position error (cells)", ylim=(0, None))
axes[2].axhline(persistence, ls="--", color="black", label="Last observation")
for ax in axes:
    ax.set_xlabel("Training step")
axes[2].legend(fontsize=8)
fig.tight_layout()
plt.show()
""",
        ),
        (
            "md",
            """## 2. Two kinds of collapse

The penalty has two terms. The variance term keeps the standard deviation of each
embedding coordinate across a batch above 1; the covariance term pushes the
correlations between coordinates towards zero. We train with each term alone.
Besides the mean standard deviation, we measure the shape of the spread: the
eigenvalues of the covariance of the context embeddings on the test set, the
share of the total held by the largest one, and how many directions are needed
for 90% of the total. A spread held by few directions is the partial failure
called dimensional collapse; with a near-zero total, those shares describe noise.
The probe's ridge penalty (0.1) could hide information kept at a tiny scale, so we
also fit it on standardized embeddings.
""",
        ),
        (
            "code",
            """penalties = {
    "prediction only": dict(regularize=False),
    "covariance term only": dict(weights=LossWeights(variance=0.0)),
    "variance term only": dict(weights=LossWeights(covariance=0.0)),
    "both terms": dict(),
}
penalty_runs = {label: [train(seed, **options) for seed in seeds]
                for label, options in penalties.items()}
summarize({"untrained encoder": untrained, **penalty_runs}, "Penalty terms, noise 0.2")
print("Probe on standardized embeddings (each coordinate divided by its SD):")
for label, runs in {"untrained encoder": untrained, **penalty_runs}.items():
    print(f"  {label:22s} {mean(run.standardized_error for run in runs):.3f} cells")
for label, runs in penalty_runs.items():
    shares = [value / sum(run.spectrum) for run in runs[:1] for value in run.spectrum]
    print(f"{label}, seed {seeds[0]}, eigenvalue shares: "
          + " ".join(f"{share:.3f}" for share in shares))
""",
        ),
        (
            "code",
            """fig, ax = plt.subplots(figsize=(6, 3.6))
for label in ("variance term only", "both terms"):
    shares = [[value / sum(run.spectrum) for value in run.spectrum]
              for run in penalty_runs[label]]
    ax.plot(range(1, 17), [mean(column) for column in zip(*shares)], marker="o", label=label)
ax.set(xlabel="Direction (largest first)", ylabel="Share of total variance", ylim=(0, None))
ax.legend()
plt.show()
""",
        ),
        (
            "md",
            """## 3. Three ways out without a penalty

- **Stop-gradient** (Chen and He, 2021): the target is the same encoder applied to
  frames 3 and 4, but treated as a constant, so the gradient only moves the context
  branch and the predictor.
- **Moving-average target** (Grill et al., 2020): the target comes from a copy of
  the encoder whose weights follow the trained ones slowly, updated after every
  step as average ← d · average + (1 − d) · trained. BYOL's base decay is 0.99 and
  its ablation spans 0.9 to 0.999; we try those three values.
- **Contrastive** (as in Chen et al., 2020): the prediction must pick its own target
  among the 128 targets of the batch, through a cross entropy on cosine
  similarities with temperature 0.1. The other trajectories are the negatives.

None of them uses the spread penalty. Everything else is unchanged. As a control for
the moving average we add a target that never moves (d = 1, the frozen random encoder):
with d = 0.999, the target still holds 0.999^500, about 61%, of its random initial
weights at the end of training.
""",
        ),
        (
            "code",
            """remedies = {
    "stop-gradient target": dict(regularize=False, target="stop_gradient"),
    "moving average, d = 0.9": dict(regularize=False, target="moving_average", ema_decay=0.9),
    "moving average, d = 0.99": dict(regularize=False, target="moving_average", ema_decay=0.99),
    "moving average, d = 0.999": dict(regularize=False, target="moving_average",
                                      ema_decay=0.999),
    "frozen random target": dict(regularize=False, target="moving_average", ema_decay=1.0),
    "contrastive": dict(regularize=False, contrastive=True),
}
remedy_runs = {label: [train(seed, **options) for seed in seeds]
               for label, options in remedies.items()}
summarize({"untrained encoder": untrained,
           "prediction only": penalty_runs["prediction only"],
           "spread penalty (both terms)": penalty_runs["both terms"],
           **remedy_runs}, "Remedies, noise 0.2")
""",
        ),
        (
            "code",
            """table = {"untrained encoder": untrained, **penalty_runs, **remedy_runs}
fig, ax = plt.subplots(figsize=(7, 4.4))
for index, (label, runs) in enumerate(table.items()):
    values = [run.motion_error for run in runs]
    ax.scatter(values, [index] * len(values), alpha=0.6)
    ax.scatter(mean(values), index, marker="|", color="black", s=200)
ax.axvline(persistence, ls="--", color="black", label="Last observation")
ax.set_yticks(range(len(table)), list(table))
ax.invert_yaxis()
ax.set(xlabel="Probe position error on the context encoder (cells)", xlim=(0, None))
ax.legend()
fig.tight_layout()
plt.show()
""",
        ),
        (
            "md",
            """### Encoder or predictor?

The tables above probe the context encoder. Notebook 01 probed the predictor's output.
A linear probe only finds what is linearly readable, and the predictor is a nonlinear
network after the encoder, so the two can disagree about the same trained model. Here
are both probes for every run, without any further training. The last column divides
the prediction MSE by the squared embedding SD: near 1, the prediction is no better
than a constant, however small the MSE. For the contrastive loss, which ignores the
scale of the embeddings, that ratio is not meaningful.
""",
        ),
        (
            "code",
            """print("probe error (cells), noise 0.2   encoder  seed SD   predictor  seed SD   MSE / SD^2")
for label, runs in table.items():
    encoder = [run.encoder_error for run in runs]
    predictor = [run.predictor_error for run in runs]
    ratio = mean(run.prediction_loss / run.embedding_std**2 for run in runs)
    print(f"{label:28s}     {mean(encoder):.3f}    {stdev(encoder):.3f}     "
          f"{mean(predictor):.4f}     {stdev(predictor):.4f}    {ratio:.2f}")
print("Single runs, encoder | predictor:")
for label, runs in table.items():
    print(f"  {label:28s}" + " ".join(f"{run.encoder_error:.3f}" for run in runs) + " | "
          + " ".join(f"{run.predictor_error:.3f}" for run in runs))
""",
        ),
        (
            "md",
            """## 4. Back to notebook 01 at noise 0.45

Notebook 01 probed the predictor's output, not the encoder, and found pixel
prediction ahead at noise 0.45. We repeat that measurement for the pixel model and
for the embedding predictor with each way out (moving average at d = 0.99), and add
the probe on the encoder.
""",
        ),
        (
            "code",
            """setups = {
    "pixel prediction": ("pixel", {}),
    "embedding, spread penalty": ("embedding", {}),
    "embedding, stop-gradient": ("embedding", dict(regularize=False, target="stop_gradient")),
    "embedding, moving average": ("embedding", dict(regularize=False, target="moving_average")),
    "embedding, contrastive": ("embedding", dict(regularize=False, contrastive=True)),
}
print("noise 0.45                                predictor   seed SD   encoder   seed SD")
for label, (objective, options) in setups.items():
    runs = [run_prediction(objective, 0.45, seed, device, **options) for seed in seeds]
    errors = [run.motion_error for run in runs]
    encoder = [run.encoder_error for run in runs]
    print(f"{label:40s}  {mean(errors):.4f}      {stdev(errors):.4f}    "
          f"{mean(encoder):.4f}    {stdev(encoder):.4f}")
print(f"Elapsed: {perf_counter() - started:.1f} s")
""",
        ),
    ],
}
