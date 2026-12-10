"""Singleton: реестр загруженных моделей.

Аналогия из ЛР1: MobileNetV3 весит ~10 МБ, а ResNet50 — заметно больше.
Загружать веса на каждый запрос расточительно, поэтому реестр создаётся
один раз на процесс и кэширует модели по имени.
"""

from __future__ import annotations

from typing import Any, Callable


class ModelRegistry:
    """Реестр моделей. Гарантированно один экземпляр на процесс."""

    _instance: "ModelRegistry | None" = None

    def __new__(cls) -> "ModelRegistry":
        if cls._instance is None:
            instance = super().__new__(cls)
            instance._models = {}
            cls._instance = instance
        return cls._instance

    def load(self, name: str, loader_fn: Callable[[], Any]) -> Any:
        """Вернуть модель из кэша или загрузить её через ``loader_fn``."""
        if name not in self._models:
            print(f"[ModelRegistry] Загрузка модели: {name}")
            self._models[name] = loader_fn()
        return self._models[name]

    def get(self, name: str) -> Any | None:
        """Вернуть модель из кэша или ``None``, если она не загружена."""
        return self._models.get(name)

    def is_loaded(self, name: str) -> bool:
        return name in self._models

    def loaded_models(self) -> list[str]:
        """Имена уже загруженных моделей в порядке загрузки."""
        return list(self._models)

    def clear(self) -> None:
        """Сбросить кэш моделей (перезагрузка конфигурации, тесты)."""
        self._models.clear()
