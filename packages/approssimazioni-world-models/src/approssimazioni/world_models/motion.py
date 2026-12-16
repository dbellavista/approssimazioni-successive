"""Controlled next-frame and representation prediction on a synthetic ring."""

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
    features: Tensor, positions: Tensor, test_features: Tensor, test_positions: Tensor
) -> float:
    """Fit a ridge-regularized linear probe with an unpenalized intercept."""
    features = features.cpu().double()
    test_features = test_features.cpu().double()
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
) -> Result:
    """Train without position labels, then evaluate on independent trajectories."""
    if objective not in {"pixel", "embedding"}:
        raise ValueError(f"Unknown prediction objective: {objective}")
    generator = seed_everything(seed)
    train = trajectories(4096, generator)
    probe = trajectories(1024, generator)
    test = trajectories(2048, generator)
    train_frames = train.frames(noise).to(device)
    model = Predictor(RING_SIZE if objective == "pixel" else EMBEDDING_SIZE).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    start = perf_counter()
    model.train()
    for _ in range(steps):
        indices = torch.randint(len(train_frames), (128,), generator=generator).to(
            device
        )
        batch = train_frames[indices]
        context = model.encoder(batch[:, :2])
        prediction = model.predictor(context)
        if objective == "pixel":
            loss = F.mse_loss(prediction, batch[:, -1])
        else:
            target = model.encoder(batch[:, 2:])
            loss = weights.prediction * F.mse_loss(prediction, target)
            if regularize:
                loss = (
                    loss
                    + spread_penalty(context, weights)
                    + spread_penalty(target, weights)
                )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        test_frames = test.frames(noise).to(device)
        probe_frames = probe.frames(noise).to(device)

        def evaluate(frames: Tensor) -> Tensor:
            context = model.encoder(frames[:, :2])
            return context if probe_encoder else model.predictor(context)

        prediction = model(test_frames[:, :2])
        target = (
            test_frames[:, -1]
            if objective == "pixel"
            else model.encoder(test_frames[:, 2:])
        )
        loss_value = float(F.mse_loss(prediction, target))
        motion_error = probe_error(
            evaluate(probe_frames),
            probe.positions[:, -1],
            evaluate(test_frames),
            test.positions[:, -1],
        )
        embedding_std = float(model.encoder(test_frames[:, :2]).std(dim=0).mean())
        persistence = position_error(
            test_frames[:, 1].argmax(dim=1).cpu(), test.positions[:, -1]
        )

    return Result(
        objective,
        noise,
        seed,
        motion_error,
        persistence,
        embedding_std,
        loss_value,
        sum(parameter.numel() for parameter in model.parameters()),
        perf_counter() - start,
    )
