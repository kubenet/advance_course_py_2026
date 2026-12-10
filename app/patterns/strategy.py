"""Strategy: взаимозаменяемые режимы анализа (Занятие 4).

Сервис не знает, что именно происходит внутри стратегии: классификация,
детекция или (в будущем) распознавание действий. Добавление нового режима —
это новый класс-стратегия, а не правка конвейера.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

from app.patterns.adapter import adapt_image
from app.patterns.factory import ClassifierFactory


class AnalysisStrategy(ABC):
    """Контракт режима анализа изображения."""

    name: ClassVar[str] = "base"

    @abstractmethod
    def analyze(self, image: Any) -> dict[str, Any]:
        """Проанализировать изображение и вернуть данные для сохранения."""


class ClassificationStrategy(AnalysisStrategy):
    """Классификация изображения моделью из ЛР1."""

    name = "classification"

    def __init__(self, model_type: str = "mobilenet") -> None:
        self.model_type = model_type

    def analyze(self, image: Any) -> dict[str, Any]:
        adapted = adapt_image(image)
        classifier = ClassifierFactory.create(self.model_type)
        predictions = classifier.predict(adapted)
        return {
            "filename": adapted.source,
            "origin": adapted.origin,
            "analysis_type": self.name,
            "model": classifier.model_type,
            "predictions": predictions,
        }


class DetectionStrategy(AnalysisStrategy):
    """Детекция объектов (задел на ЛР2 / YOLO)."""

    name = "detection"

    def __init__(
        self,
        model_type: str = "yolo11n",
        conf_threshold: float = 0.25,
    ) -> None:
        self.model_type = model_type
        self.conf_threshold = conf_threshold

    def analyze(self, image: Any) -> dict[str, Any]:
        # Локальный импорт разрывает цикл patterns -> core -> patterns.
        from app.core.detector import Detector

        adapted = adapt_image(image)
        detector = Detector(model_type=self.model_type)
        detections = detector.detect(adapted, conf_threshold=self.conf_threshold)
        return {
            "filename": adapted.source,
            "origin": adapted.origin,
            "analysis_type": self.name,
            "model": detector.model_type,
            "detections": [detection.as_dict() for detection in detections],
            "total_objects": len(detections),
        }
