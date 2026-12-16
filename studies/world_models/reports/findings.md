# Findings

## Predicting pixels and embeddings on a synthetic ring

[Notebook 01](../notebooks/01_pixels_and_embeddings.ipynb) compares a deterministic
pixel regressor with a regularized joint-embedding predictor. Both see the same
two noisy context frames. Their training targets differ. The pixel regressor
predicts the final raw frame and the embedding model predicts an encoding of the
two future frames. Separately fitted linear probes recover the final position from
each model's predictions. The score is mean circular distance in cells on unseen
trajectories sampled from the same generator.

| Noise standard deviation | Pixel | Embedding | Last observed position |
|---:|---:|---:|---:|
| 0.00 | 0.0000 | 0.0000 | 2.0000 |
| 0.20 | 0.0149 | 0.0456 | 2.0053 |
| 0.45 | 1.1955 | 1.5665 | 2.3108 |
| 0.70 | 2.4146 | 2.6280 | 2.5897 |

Each result is a mean over five seeds. The notebook reports the dispersion across
seeds. The pixel predictor had lower mean error at every noisy setting. At the
highest noise level, the embedding predictor's mean error also exceeded
persistence. The pixel objective can average away zero-mean independent noise.
At high noise levels, both context frames are also harder to read. The experiment
compares two implementations on this synthetic distribution. The target windows,
output sizes and regularization differ, so it leaves the cause of the gap open.
The regularization is also weighted far more heavily than in VICReg: relative to
the paper's invariance term, the notebook's variance weight is 160 and its
covariance weight 16, against 1 and 0.04 in the paper (λ = μ = 25, ν = 1), whose
appendix D.4 reports unstable training with very different λ and μ.
Repeating the embedding runs with the paper's balance (prediction 16, variance 1,
covariance 1/25 against MSE) made them worse: 2.7907 cells at noise 0.45 and
1.4334 (seed SD 1.1814) without noise, while the context embeddings' mean standard
deviation fell from 1.068 to 0.107 at 0.45. On this ring the heavier penalty is
what keeps the embedding predictor from drifting towards collapse.

Input readability limits both models. On 100000 trajectories, the point is the
brightest cell of a noisy frame 71.0% of the time at noise 0.45 and 44.9% at 0.70,
and of both context frames 50.6% and 20.1%. When the direction is unreadable,
persistence costs the same 2 cells as guessing a direction from a located point,
so at 0.70 the comparison mostly measures readability.

## A low loss can come from nearly constant embeddings

[Notebook 02](../notebooks/02_representation_collapse.ipynb) compares the same
joint-embedding predictor with and without a spread penalty at noise 0.20.
It probes the frozen context encoder in both variants.

| Objective | Mean embedding standard deviation | Prediction MSE | Position error (cells) |
|---|---:|---:|---:|
| Prediction only | 0.00206 | 0.00000467 | 2.800 |
| With spread penalty | 1.063 | 0.454 | 0.398 |

Persistence gave 2.005 cells. The unconstrained encoder produced nearly constant
embeddings, which came with a small prediction loss and poor position recovery.
The penalty sustained spread and the probe recovered position much more accurately.
The raw embedding MSE depends on the scale of the learned coordinates. The position
probe has a common scale across both objectives. The probing targets in this
notebook differ from notebook 01, which probes the predictor output.

Notebook 01 last ran on the GPU workstation (CUDA, PyTorch 2.15.0+cu132) in 27.8 s;
its first table matched the earlier Apple silicon (MPS) run to four decimals.
Notebook 02 ran on an Apple silicon machine with the MPS backend and PyTorch 2.15.0
in 4.4 s. Each model
trained on 4096 synthetic trajectories with 4508 or 4768 parameters. The learned
models received no position labels. Position labels were used for the probes on
a separate 1024-trajectory dataset and to score a further 2048 trajectories.

## Sources and scope

- David Ha and Jürgen Schmidhuber, [*World Models* (2018)](https://arxiv.org/abs/1803.10122v4),
  sections 2–4, study action-conditioned latent dynamics for simulated control.
- Yann LeCun, [*A Path Towards Autonomous Machine Intelligence* (2022)](https://openreview.net/forum?id=BZ5a1r-kVsf),
  sections 4.4–4.8, proposes prediction in representation space and discusses collapse,
  uncertain futures and hierarchical planning.
- Adrien Bardes, Jean Ponce and Yann LeCun,
  [*VICReg* (2021 preprint, ICLR 2022)](https://arxiv.org/abs/2105.04906v3),
  sections 4–6, use an agreement term for augmented image views along with variance
  and covariance regularizers. Notebook 02 adapts the regularizers to a ring
  predictor. The paper uses an ImageNet-scale ResNet-50 and evaluates image
  classification. The notebook trains a small multilayer perceptron and evaluates
  future position.
