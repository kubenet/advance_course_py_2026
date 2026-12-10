"""Конвейер классификации (Занятие 4).

Собирает вместе изученные паттерны:
Adapter (единый вход) -> Factory (выбор модели) -> Singleton (кэш весов)
-> Repository (сохранение результата).
"""

from __future__ import annotations

from typing import Any

from app.core.service import AnalysisService
from app.patterns.decorators import log_execution
from app.patterns.repository import InMemoryRepository

repository = InMemoryRepository()
service = AnalysisService(repository)


@log_execution
def classify_image(image: Any, model_type: str = "mobilenet") -> dict[str, Any]:
    """Классифицировать изображение и сохранить результат.

    ``image`` — путь к файлу, ``numpy.ndarray`` или готовый ``ImageInput``.
    """
    return service.classify(image, model_type)
