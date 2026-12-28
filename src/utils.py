"""Fungsi pembantu: konfigurasi, seed, device, warna kelas."""
import os
import random
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent

# Warna visualisasi mask (RGB): background, floor, wall, door, window
CLASS_COLORS = np.array([
    [0, 0, 0],
    [60, 180, 75],
    [230, 25, 75],
    [0, 130, 200],
    [255, 225, 25],
], dtype=np.uint8)


def load_config(path=None) -> dict:
    path = Path(path) if path else ROOT / "config" / "config.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int = 42) -> None:
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    """CUDA -> Apple MPS -> CPU."""
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def colorize(mask: np.ndarray) -> np.ndarray:
    return CLASS_COLORS[mask]
