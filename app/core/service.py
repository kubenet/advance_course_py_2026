"""Сервис анализа: связывает Strategy и Repository (Занятие 4)."""

from __future__ import annotations

from typing import Any

from app.patterns.repository import InMemoryRepository, ResultRepository
from app.patterns.strategy import (
    AnalysisStrategy,
    ClassificationStrategy,
    DetectionStrategy,
)


class AnalysisService:
    """Выполняет выбранную стратегию и сохраняет результат."""

    def __init__(self, repository: ResultRepository | None = None) -> None:
        self._repository = (
            repository if repository is not None else InMemoryRepository()
        )

    @property
    def repository(self) -> ResultRepository:
        return self._repository

    def analyze(self, image: Any, strategy: AnalysisStrategy) -> dict[str, Any]:
        """Применить стратегию и сохранить её результат в репозитории."""
        record = strategy.analyze(image)
        record_id = self._repository.save(record)
        return {"id": record_id, **record}

    def classify(
        self,
        image: Any,
        model_type: str = "mobilenet",
    ) -> dict[str, Any]:
        return self.analyze(image, ClassificationStrategy(model_type))

    def detect(
        self,
        image: Any,
        model_type: str = "yolo11n",
        conf_threshold: float = 0.25,
    ) -> dict[str, Any]:
        return self.analyze(
            image,
            DetectionStrategy(model_type, conf_threshold),
        )
