"""Pick the torch device of the host a notebook or experiment runs on."""

import torch


def best_device() -> torch.device:
    """CUDA on the GPU workstation, MPS on Apple silicon, otherwise CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> torch.Generator:
    """Seed torch's global generators and return a dedicated CPU generator."""
    torch.manual_seed(seed)
    return torch.Generator().manual_seed(seed)
