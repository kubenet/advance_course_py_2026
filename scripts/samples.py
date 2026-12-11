"""Генерация демонстрационных изображений и видео для скриптов."""

from __future__ import annotations

from pathlib import Path

import cv2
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


def ensure_demo_video() -> Path:
    """Создать короткий демо-ролик, если его ещё нет."""
    samples = ROOT / "data" / "samples"
    samples.mkdir(parents=True, exist_ok=True)

    path = samples / "media_demo.mp4"
    if path.exists():
        return path

    width, height, fps, frames = 320, 240, 10.0, 40
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise ValueError(f"Не удалось создать демо-видео: {path}")

    try:
        for index in range(frames):
            frame = np.full((height, width, 3), 40, dtype=np.uint8)
            x = 10 + index * 6
            cv2.rectangle(frame, (x, 80), (x + 60, 160), (0, 200, 255), -1)
            cv2.circle(frame, (x + 30, 120), 15, (0, 0, 255), -1)
            writer.write(frame)
    finally:
        writer.release()

    return path
