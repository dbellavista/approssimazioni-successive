import torch

from approssimazioni.world_models.motion import (
    RING_SIZE,
    position_error,
    run_prediction,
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
