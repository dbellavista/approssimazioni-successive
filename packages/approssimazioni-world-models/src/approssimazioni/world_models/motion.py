"""Controlled next-frame and representation prediction on a synthetic ring."""

import copy
from dataclasses import dataclass
from time import perf_counter

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from approssimazioni.world_models.device import seed_everything

RING_SIZE = 12
EMBEDDING_SIZE = 16


@dataclass(frozen=True)
class Motion:
    clean: Tensor
    noise: Tensor
    positions: Tensor

    def frames(self, noise_level: float) -> Tensor:
        return self.clean + noise_level * self.noise


def trajectories(count: int, generator: torch.Generator) -> Motion:
    """Generate four frames with constant signed velocity and independent noise."""
    start = torch.randint(RING_SIZE, (count, 1), generator=generator)
    velocity = torch.randint(0, 2, (count, 1), generator=generator) * 2 - 1
    positions = (start + velocity * torch.arange(4)) % RING_SIZE
    clean = F.one_hot(positions, RING_SIZE).float()
    return Motion(clean, torch.randn(clean.shape, generator=generator), positions)


class Predictor(nn.Module):
    def __init__(self, output_size: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(2 * RING_SIZE, 64),
            nn.GELU(),
            nn.Linear(64, EMBEDDING_SIZE),
        )
        self.predictor = nn.Sequential(
            nn.Linear(EMBEDDING_SIZE, 64), nn.GELU(), nn.Linear(64, output_size)
        )

    def forward(self, context: Tensor) -> Tensor:
        return self.predictor(self.encoder(context))


@dataclass(frozen=True)
class LossWeights:
    """Weights of the joint-embedding loss: prediction error, variance floor and covariance."""

    prediction: float = 1.0
    variance: float = 10.0
    covariance: float = 1.0


# VICReg's lambda = mu = 25, nu = 1 (Bardes, Ponce and LeCun, 2022, section 4.2), divided by 25.
# The prediction weight is EMBEDDING_SIZE because F.mse_loss averages over the embedding
# dimensions that the paper's invariance term sums.
VICREG_WEIGHTS = LossWeights(prediction=EMBEDDING_SIZE, variance=1.0, covariance=1 / 25)


def spread_penalty(embedding: Tensor, weights: LossWeights = LossWeights()) -> Tensor:
    """Variance floor and off-diagonal covariance penalty inspired by VICReg."""
    centered = embedding - embedding.mean(dim=0)
    covariance = centered.T @ centered / (len(embedding) - 1)
    diagonal = covariance.diagonal()
    variance_loss = (1 - (diagonal + 1e-4).sqrt()).relu().mean()
    off_diagonal = covariance - diagonal.diag()
    covariance_loss = off_diagonal.square().sum() / embedding.shape[1]
    return weights.variance * variance_loss + weights.covariance * covariance_loss


def position_error(predicted: Tensor, actual: Tensor) -> float:
    distance = (predicted - actual).abs()
    return float(torch.minimum(distance, RING_SIZE - distance).float().mean())


def probe_error(
    features: Tensor,
    positions: Tensor,
    test_features: Tensor,
    test_positions: Tensor,
    *,
    standardize: bool = False,
) -> float:
    """Fit a ridge-regularized linear probe with an unpenalized intercept.

    With `standardize`, each feature is first divided by its standard deviation on
    the probe set, so that the ridge penalty cannot hide a signal of small scale.
    """
    features = features.cpu().double()
    test_features = test_features.cpu().double()
    if standardize:
        scale = features.std(dim=0).clamp(min=1e-12)
        features, test_features = features / scale, test_features / scale
    mean = features.mean(dim=0)
    features = features - mean
    labels = F.one_hot(positions.cpu(), RING_SIZE).double()
    weights = torch.linalg.solve(
        features.T @ features
        + 0.1 * torch.eye(features.shape[1], dtype=features.dtype),
        features.T @ labels,
    )
    scores = (test_features - mean) @ weights + labels.mean(dim=0)
    return position_error(scores.argmax(dim=1), test_positions.cpu())


TARGETS = ("shared", "stop_gradient", "moving_average")
"""How the embedding target is produced: the trained encoder with gradients flowing
through it, the same encoder treated as a constant (SimSiam's stop-gradient), or a
slowly moving average of the encoder's weights (BYOL's target network)."""


def contrastive_loss(prediction: Tensor, target: Tensor, temperature: float) -> Tensor:
    """Pick each prediction's own target among the batch's targets (in-batch negatives).

    Cosine similarities divided by a temperature feed a cross entropy whose correct
    class is the matching row, as in SimCLR's NT-Xent but from prediction to target.
    """
    logits = F.normalize(prediction, dim=1) @ F.normalize(target, dim=1).T
    labels = torch.arange(len(prediction), device=prediction.device)
    return F.cross_entropy(logits / temperature, labels)


def spectrum(embedding: Tensor) -> tuple[float, ...]:
    """Eigenvalues of the embedding covariance, largest first."""
    centered = embedding - embedding.mean(dim=0)
    covariance = centered.T @ centered / (len(embedding) - 1)
    values = torch.linalg.eigvalsh(covariance.cpu().double()).flip(0)
    return tuple(float(value) for value in values.clamp(min=0))


@dataclass(frozen=True)
class Checkpoint:
    """State of a run during training, measured on the held-out probe and test sets."""

    step: int
    prediction_loss: float
    embedding_std: float
    motion_error: float


@dataclass(frozen=True)
class Result:
    objective: str
    noise: float
    seed: int
    motion_error: float
    persistence_error: float
    embedding_std: float
    prediction_loss: float
    parameters: int
    seconds: float
    spectrum: tuple[float, ...] = ()
    history: tuple[Checkpoint, ...] = ()
    standardized_error: float = float("nan")
    encoder_error: float = float("nan")
    predictor_error: float = float("nan")


def run_prediction(
    objective: str,
    noise: float,
    seed: int,
    device: torch.device,
    *,
    steps: int = 500,
    regularize: bool = True,
    probe_encoder: bool = False,
    weights: LossWeights = LossWeights(),
    target: str = "shared",
    ema_decay: float = 0.99,
    contrastive: bool = False,
    temperature: float = 0.1,
    history_every: int = 0,
) -> Result:
    """Train without position labels, then evaluate on independent trajectories.

    For the embedding objective, `target` chooses how the future is encoded (see
    TARGETS), `contrastive` replaces the squared error with an in-batch contrastive
    loss, and `history_every` > 0 records a Checkpoint every that many steps.
    """
    if objective not in {"pixel", "embedding"}:
        raise ValueError(f"Unknown prediction objective: {objective}")
    if target not in TARGETS:
        raise ValueError(f"Unknown target encoder: {target}")
    generator = seed_everything(seed)
    train = trajectories(4096, generator)
    probe = trajectories(1024, generator)
    test = trajectories(2048, generator)
    train_frames = train.frames(noise).to(device)
    model = Predictor(RING_SIZE if objective == "pixel" else EMBEDDING_SIZE).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    average = copy.deepcopy(model.encoder).requires_grad_(False)
    test_frames = test.frames(noise).to(device)
    probe_frames = probe.frames(noise).to(device)
    history: list[Checkpoint] = []

    def encode_target(frames: Tensor) -> Tensor:
        if target == "moving_average":
            return average(frames)
        encoded = model.encoder(frames)
        return encoded.detach() if target == "stop_gradient" else encoded

    def evaluate(frames: Tensor) -> Tensor:
        context = model.encoder(frames[:, :2])
        return context if probe_encoder else model.predictor(context)

    def checkpoint(step: int) -> Checkpoint:
        with torch.no_grad():
            prediction = model(test_frames[:, :2])
            future = (
                test_frames[:, -1]
                if objective == "pixel"
                else encode_target(test_frames[:, 2:])
            )
            return Checkpoint(
                step,
                float(F.mse_loss(prediction, future)),
                float(model.encoder(test_frames[:, :2]).std(dim=0).mean()),
                probe_error(
                    evaluate(probe_frames),
                    probe.positions[:, -1],
                    evaluate(test_frames),
                    test.positions[:, -1],
                ),
            )

    start = perf_counter()
    model.train()
    for step in range(steps):
        if history_every and step % history_every == 0:
            history.append(checkpoint(step))
        indices = torch.randint(len(train_frames), (128,), generator=generator).to(
            device
        )
        batch = train_frames[indices]
        context = model.encoder(batch[:, :2])
        prediction = model.predictor(context)
        if objective == "pixel":
            loss = F.mse_loss(prediction, batch[:, -1])
        else:
            future = encode_target(batch[:, 2:])
            if contrastive:
                loss = contrastive_loss(prediction, future, temperature)
            else:
                loss = weights.prediction * F.mse_loss(prediction, future)
            if regularize:
                loss = loss + spread_penalty(context, weights)
                if future.requires_grad:
                    loss = loss + spread_penalty(future, weights)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if target == "moving_average":
            with torch.no_grad():
                for kept, online in zip(
                    average.parameters(), model.encoder.parameters(), strict=True
                ):
                    kept.lerp_(online, 1 - ema_decay)

    model.eval()
    final = checkpoint(steps)
    if history_every:
        history.append(final)
    with torch.no_grad():
        persistence = position_error(
            test_frames[:, 1].argmax(dim=1).cpu(), test.positions[:, -1]
        )
        embeddings = model.encoder(test_frames[:, :2])
        standardized = probe_error(
            evaluate(probe_frames),
            probe.positions[:, -1],
            evaluate(test_frames),
            test.positions[:, -1],
            standardize=True,
        )
        # The same probe on both stages of the model, whichever `probe_encoder` selects.
        probe_context = model.encoder(probe_frames[:, :2])
        encoder_error, predictor_error = (
            probe_error(
                stage(probe_context),
                probe.positions[:, -1],
                stage(embeddings),
                test.positions[:, -1],
            )
            for stage in (nn.Identity(), model.predictor)
        )

    return Result(
        objective,
        noise,
        seed,
        final.motion_error,
        persistence,
        final.embedding_std,
        final.prediction_loss,
        sum(parameter.numel() for parameter in model.parameters()),
        perf_counter() - start,
        spectrum(embeddings),
        tuple(history),
        standardized,
        encoder_error,
        predictor_error,
    )
