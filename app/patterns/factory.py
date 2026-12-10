"""Factory: создание классификатора по имени модели.

Из ЛР1: можно использовать MobileNetV3 или ResNet50. Обработчик запросов
не знает, какой класс создаётся, — он просто просит фабрику.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

import numpy as np

from app.patterns.adapter import ImageInput, adapt_image
from app.patterns.decorators import log_execution
from app.patterns.singleton import ModelRegistry


class BaseClassifier(ABC):
    """Базовый классификатор с единым интерфейсом ``predict()``."""

    model_type: ClassVar[str] = "base"
    display_name: ClassVar[str] = "Base classifier"
    labels: ClassVar[tuple[str, ...]] = ("object",)

    def __init__(self) -> None:
        # Singleton гарантирует: веса каждого типа модели загружаются один раз.
        self._weights = ModelRegistry().load(self.model_type, self._load_weights)

    def _load_weights(self) -> dict[str, Any]:
        """Заглушка загрузки весов.

        На Занятии 4 сюда придёт настоящая загрузка MobileNetV3 / ResNet50
        из ЛР1 (torch, transforms, top-5).
        """
        return {"model_type": self.model_type, "simulated": True}

    def predict(self, image: Any, top_k: int = 5) -> list[dict[str, Any]]:
        """Единый интерфейс: путь к файлу или ``numpy.ndarray``.

        Adapter приводит оба варианта к ``ImageInput``, поэтому подклассам
        не нужно ветвиться по типу входа.
        """
        if top_k < 1:
            raise ValueError("top_k должен быть >= 1")
        adapted = adapt_image(image)
        return self._predict(adapted, top_k)

    @abstractmethod
    def _predict(self, image: ImageInput, top_k: int) -> list[dict[str, Any]]:
        """Инференс по нормализованному входу (шаг Template Method)."""

    def _simulate(self, image: ImageInput, top_k: int) -> list[dict[str, Any]]:
        """Детерминированная имитация инференса.

        Пока веса из ЛР1 не подключены, вероятности считаются от содержимого
        изображения: одинаковый вход всегда даёт одинаковый ответ.
        На Занятии 4 этот шаг заменяется настоящим инференсом.
        """
        array = np.asarray(image.array, dtype=np.float64)
        seed = int(array.sum()) % (2**32 - 1)
        rng = np.random.default_rng(seed)

        scores = rng.random(len(self.labels))
        scores /= scores.sum()

        best = np.argsort(scores)[::-1][: min(top_k, len(self.labels))]
        return [
            {
                "class": self.labels[index],
                "probability": round(float(scores[index]), 4),
            }
            for index in best
        ]


class MobileNetClassifier(BaseClassifier):
    """Лёгкая модель классификации из ЛР1 (MobileNetV3)."""

    model_type = "mobilenet"
    display_name = "MobileNetV3"
    labels = ("bee", "ant", "butterfly", "ladybug", "moth")

    def _predict(self, image: ImageInput, top_k: int) -> list[dict[str, Any]]:
        return self._simulate(image, top_k)


class ResNetClassifier(BaseClassifier):
    """Более тяжёлая модель классификации (ResNet50)."""

    model_type = "resnet"
    display_name = "ResNet50"
    labels = ("car", "truck", "bicycle", "person", "traffic_light")

    def _predict(self, image: ImageInput, top_k: int) -> list[dict[str, Any]]:
        return self._simulate(image, top_k)


class ClassifierFactory:
    """Фабрика классификаторов по строковому имени модели."""

    _registry: ClassVar[dict[str, type[BaseClassifier]]] = {
        "mobilenet": MobileNetClassifier,
        "resnet": ResNetClassifier,
    }

    @classmethod
    @log_execution
    def create(cls, model_type: str) -> BaseClassifier:
        key = model_type.strip().lower()
        klass = cls._registry.get(key)
        if klass is None:
            available = ", ".join(sorted(cls._registry))
            raise ValueError(
                f"Неизвестная модель: {model_type}. Доступные: {available}"
            )
        return klass()

    @classmethod
    def register(
        cls,
        model_type: str,
        classifier_cls: type[BaseClassifier],
    ) -> None:
        """Добавить модель без правки существующего кода (принцип OCP)."""
        if not issubclass(classifier_cls, BaseClassifier):
            raise TypeError(
                "classifier_cls должен наследоваться от BaseClassifier"
            )
        cls._registry[model_type.strip().lower()] = classifier_cls

    @classmethod
    def available(cls) -> list[str]:
        return sorted(cls._registry)
