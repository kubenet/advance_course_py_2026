"""Генерация демонстрационных изображений для скриптов."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def ensure_sample_image() -> Path:
    """Создать демонстрационную картинку, если её ещё нет."""
    samples = ROOT / "data" / "samples"
    samples.mkdir(parents=True, exist_ok=True)

    path = samples / "lesson02_demo.png"
    if not path.exists():
        height, width = 240, 320
        x = np.linspace(0, 255, width)
        y = np.linspace(0, 255, height)
        grid_x, grid_y = np.meshgrid(x, y)
        red = grid_x.astype(np.uint8)
        green = grid_y.astype(np.uint8)
        blue = np.full_like(red, 128, dtype=np.uint8)
        Image.fromarray(np.dstack([red, green, blue]), mode="RGB").save(path)

    return path
