import pytest
import torch

from approssimazioni.world_models.motion import (
    RING_SIZE,
    VICREG_WEIGHTS,
    LossWeights,
    contrastive_loss,
    position_error,
    run_prediction,
    spectrum,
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


def test_collapse_remedies_complete_on_cpu() -> None:
    for target, contrastive in (
        ("stop_gradient", False),
        ("moving_average", False),
        ("shared", True),
    ):
        result = run_prediction(
            "embedding",
            0.2,
            7,
            torch.device("cpu"),
            steps=3,
            regularize=False,
            probe_encoder=True,
            history_every=2,
            target=target,
            ema_decay=0.9,
            contrastive=contrastive,
        )
        assert 0 <= result.motion_error <= RING_SIZE / 2
        assert [checkpoint.step for checkpoint in result.history] == [0, 2, 3]
        assert len(result.spectrum) == 16
        assert list(result.spectrum) == sorted(result.spectrum, reverse=True)


def test_result_reports_both_probes() -> None:
    encoder, predictor = (
        run_prediction(
            "embedding",
            0.2,
            7,
            torch.device("cpu"),
            steps=2,
            regularize=False,
            probe_encoder=probe,
        )
        for probe in (True, False)
    )
    assert encoder.motion_error == encoder.encoder_error == predictor.encoder_error
    assert (
        predictor.motion_error == predictor.predictor_error == encoder.predictor_error
    )


def test_untrained_run_and_unknown_target() -> None:
    result = run_prediction("embedding", 0.2, 7, torch.device("cpu"), steps=0)
    assert result.history == ()
    assert 0 <= result.standardized_error <= RING_SIZE / 2
    with pytest.raises(ValueError, match="target"):
        run_prediction("embedding", 0.2, 7, torch.device("cpu"), target="other")


def test_contrastive_loss_prefers_the_matching_target() -> None:
    target = torch.eye(4)
    matched = contrastive_loss(target * 3, target, temperature=0.1)
    shuffled = contrastive_loss(target.roll(1, dims=0), target, temperature=0.1)
    assert matched < shuffled


def test_spectrum_of_a_line_has_one_direction() -> None:
    points = torch.linspace(-1, 1, 50)[:, None] * torch.tensor([[1.0, 2.0, 0.0]])
    values = spectrum(points)
    assert values[0] > 0
    assert max(values[1:]) < 1e-9 * values[0]
