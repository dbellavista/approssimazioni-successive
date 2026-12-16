import torch

from approssimazioni.world_models.motion import (
    RING_SIZE,
    VICREG_WEIGHTS,
    LossWeights,
    position_error,
    run_prediction,
    spread_penalty,
    trajectories,
)


def test_trajectory_wrap_and_clean_persistence() -> None:
    motion = trajectories(128, torch.Generator().manual_seed(7))
    offsets = (motion.positions[:, 1:] - motion.positions[:, :-1]) % RING_SIZE
    assert torch.all((offsets == 1) | (offsets == RING_SIZE - 1))
    assert torch.all(offsets == offsets[:, :1])
    torch.testing.assert_close(motion.frames(0).argmax(dim=-1), motion.positions)
    assert position_error(motion.positions[:, 1], motion.positions[:, 3]) == 2


def test_prediction_objectives_complete_on_cpu() -> None:
    for objective, regularize in [
        ("pixel", False),
        ("embedding", True),
        ("embedding", False),
    ]:
        result = run_prediction(
            objective, 0.2, 7, torch.device("cpu"), steps=1, regularize=regularize
        )
        assert 0 <= result.motion_error <= RING_SIZE / 2
        assert result.embedding_std > 0


def test_default_weights_keep_the_original_penalty() -> None:
    embedding = torch.randn(64, 16, generator=torch.Generator().manual_seed(3))
    centered = embedding - embedding.mean(dim=0)
    covariance = centered.T @ centered / 63
    diagonal = covariance.diagonal()
    variance = (1 - (diagonal + 1e-4).sqrt()).relu().mean()
    off_diagonal = (covariance - diagonal.diag()).square().sum() / 16
    torch.testing.assert_close(spread_penalty(embedding), 10 * variance + off_diagonal)
    scaled = spread_penalty(embedding, LossWeights(variance=2.0, covariance=3.0))
    torch.testing.assert_close(scaled, 2 * variance + 3 * off_diagonal)


def test_vicreg_weights_complete_on_cpu() -> None:
    result = run_prediction(
        "embedding", 0.2, 7, torch.device("cpu"), steps=1, weights=VICREG_WEIGHTS
    )
    assert 0 <= result.motion_error <= RING_SIZE / 2
