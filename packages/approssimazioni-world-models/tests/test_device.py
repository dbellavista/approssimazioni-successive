import torch

from approssimazioni.world_models.device import best_device, seed_everything


def test_best_device_is_usable():
    device = best_device()
    assert torch.zeros(2, device=device).sum().item() == 0


def test_seed_everything_is_reproducible():
    first = torch.rand(3, generator=seed_everything(7))
    second = torch.rand(3, generator=seed_everything(7))
    assert torch.equal(first, second)
