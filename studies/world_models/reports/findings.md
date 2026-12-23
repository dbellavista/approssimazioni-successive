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

[Notebook 02](../notebooks/02_representation_collapse.ipynb) trains the same
joint-embedding predictor at noise 0.20 and probes its frozen context encoder for
the final position (mean circular error in cells, five seeds). An untrained encoder
gives 0.799 cells and persistence 2.005.

| Objective | Probe error | Mean embedding SD | Directions for 90% of the variance |
|---|---:|---:|---:|
| Prediction only | 2.800 | 0.0021 | 12.0 (noise) |
| Covariance term only | 2.799 | 0.0021 | 12.0 (noise) |
| Variance term only | 0.524 | 1.089 | 2.6 |
| Both terms (notebook 01's penalty) | 0.398 | 1.063 | 13.0 |
| Stop-gradient target, no penalty | 0.182 | 0.584 | 9.2 |
| Moving-average target, d = 0.9 / 0.99 / 0.999 | 0.128 / 0.162 / 0.083 | 0.601 / 0.449 / 0.159 | 10.8 / 11.2 / 11.2 |
| Frozen random target (d = 1), no penalty | 0.127 | 0.149 | 10.6 |
| In-batch contrastive, no penalty | 0.085 | 0.155 | 10.6 |

Without a penalty, the test prediction MSE fell from 0.0165 to 4.67e-06 while the
probe error rose from 0.799 to 2.800 cells: training removed position information
that the random encoder carried. Refitting the probe on standardized embeddings
gave 2.532, against 3 for a uniform random guess, so the ridge penalty explains
little of the loss; the probe is linear and does not measure what a nonlinear
readout could still recover. The final MSE is about 1.1 times the squared embedding
SD: the prediction is no better than a constant. The covariance
term alone does not prevent collapse; the variance term alone prevents it but
leaves 75.1% of the variance on one direction (dimensional collapse). Stop-gradient,
a moving-average target and in-batch negatives all avoided collapse without any
penalty and gave lower encoder probe errors than the penalty. With stop-gradient, the
test prediction MSE rose during training (0.0165 to 0.0915) while the probe error fell;
relative to the squared embedding SD it fell from 5.27 to 0.27. The differences among
the remedies are within the variation between seeds.

The comparison with the penalty depends on where the probe sits. On the predictor
output of the same models, as in notebook 01, the errors at noise 0.20 are:

| Objective | Encoder | Predictor output |
|---|---:|---:|
| Prediction only | 2.800 | 2.961 |
| Variance term only | 0.524 | 0.682 |
| Both terms | 0.398 | 0.046 |
| Stop-gradient target | 0.182 | 0.088 |
| Moving-average target, d = 0.9 / 0.99 / 0.999 | 0.128 / 0.162 / 0.083 | 0.024 / 0.097 / 0.085 |
| Frozen random target | 0.127 | 0.116 |
| In-batch contrastive | 0.085 | 0.061 |

The penalized encoder therefore carries the position in a form that is not linearly
readable, and the nonlinear predictor recovers it. With d = 0.999 the target keeps
0.999^500, about 61%, of its random initial weights, and a frozen random target also
avoids collapse, so these runs do not show that the slow update is what helps.

At noise 0.45, probing the predictor output as notebook 01 does, the pixel model
scored 1.1955 cells, and the embedding model 1.5665 with the penalty, 1.6321 with
stop-gradient, 1.4681 with the moving-average target (d = 0.99) and 1.2331 with the
contrastive loss (seed SDs 0.027 to 0.075). On the encoder, stop-gradient beats the
penalty at this noise too (1.587 against 1.973). Nothing was tuned: one temperature
(0.1), three decay values and one penalty balance.

Notebook 01 last ran on the GPU workstation (CUDA, PyTorch 2.15.0+cu132) in 27.8 s;
its first table matched the earlier Apple silicon (MPS) run to four decimals.
Notebook 02 ran on an Apple silicon machine with the MPS backend and PyTorch 2.15.0
in 37.5 s (90 training runs). Each model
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
- Xinlei Chen and Kaiming He, [*Exploring Simple Siamese Representation Learning* (2020)](https://arxiv.org/abs/2011.10566v1),
  sections 1–5, report that a Siamese network with a predictor collapses on ImageNet
  without stop-gradient (0.1% against 67.7% linear accuracy) and leave the reason open.
- Jean-Bastien Grill et al., [*Bootstrap Your Own Latent* (2020)](https://arxiv.org/abs/2006.07733v3),
  sections 3 and 5, use a moving-average target network; their ablation (Table 5)
  collapses with an instantly updated target or without the predictor.
- Ting Chen, Simon Kornblith, Mohammad Norouzi and Geoffrey Hinton,
  [*A Simple Framework for Contrastive Learning of Visual Representations* (ICML 2020)](https://arxiv.org/abs/2002.05709v3),
  section 2, use the other examples of a batch as negatives. Notebook 02 adapts each
  idea to the ring predictor; the papers train ResNet-50 encoders on ImageNet.
