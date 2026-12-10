"""Детектор объектов — заготовка под ЛР2 (YOLO).

Пока настоящие веса не подключены, ``Detector`` возвращает детерминированную
имитацию детекций. Этого достаточно, чтобы отработать Strategy и конвейер;
на Занятии 4+ сюда придёт инференс YOLO из ЛР2 (letterbox, NMS, трекинг).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from app.patterns.adapter import ImageInput, adapt_image
from app.patterns.singleton import ModelRegistry


@dataclass(frozen=True)
class Detection:
    """Одно обнаружение: класс, уверенность и рамка (x1, y1, x2, y2)."""

    class_name: str
    confidence: float
    bbox: tuple[float, float, float, float]

    def as_dict(self) -> dict[str, Any]:
        x1, y1, x2, y2 = self.bbox
        return {
            "class_name": self.class_name,
            "confidence": self.confidence,
            "bbox": [x1, y1, x2, y2],
            "area": round(max(0.0, x2 - x1) * max(0.0, y2 - y1), 1),
        }


class Detector:
    """Имитация детектора объектов (до подключения YOLO из ЛР2)."""

    labels: tuple[str, ...] = ("car", "person", "truck", "bicycle")

    def __init__(self, model_type: str = "yolo11n") -> None:
        self.model_type = model_type
        # Singleton: веса каждого варианта модели загружаются один раз.
        self._weights = ModelRegistry().load(self.model_type, self._load_weights)

    def _load_weights(self) -> dict[str, Any]:
        """Заглушка загрузки весов.

        На занятии по ЛР2 здесь будет ``torch.hub.load`` / ``ultralytics.YOLO``.
        """
        return {"model_type": self.model_type, "simulated": True}

    def detect(
        self,
        image: Any,
        conf_threshold: float = 0.25,
    ) -> list[Detection]:
        """Вернуть детекции выше порога уверенности."""
        if not 0.0 <= conf_threshold <= 1.0:
            raise ValueError("conf_threshold должен быть в диапазоне [0, 1]")

        adapted: ImageInput = adapt_image(image)
        array = np.asarray(adapted.array, dtype=np.float64)
        height, width = array.shape[:2]

        # Детерминированная имитация: 2x2 сетки кандидатов.
        seed = (int(array.sum()) + 17) % (2**32 - 1)
        rng = np.random.default_rng(seed)

        detections: list[Detection] = []
        for row in range(2):
            for col in range(2):
                confidence = float(rng.random())
                if confidence < conf_threshold:
                    continue

                x1 = width * (col * 0.5 + 0.05)
                y1 = height * (row * 0.5 + 0.05)
                x2 = width * (col * 0.5 + 0.45)
                y2 = height * (row * 0.5 + 0.45)
                label = self.labels[(row * 2 + col) % len(self.labels)]
                detections.append(
                    Detection(
                        class_name=label,
                        confidence=round(confidence, 4),
                        bbox=(
                            round(x1, 1),
                            round(y1, 1),
                            round(x2, 1),
                            round(y2, 1),
                        ),
                    )
                )

        detections.sort(key=lambda detection: detection.confidence, reverse=True)
        return detections
