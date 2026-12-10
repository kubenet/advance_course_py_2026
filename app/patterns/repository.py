"""Repository: абстракция хранилища результатов анализа.

Сейчас данные хранятся в памяти. На Занятии 17 появится реализация поверх
SQLAlchemy, но код контроллеров и сервисов при этом не изменится — в этом
и состоит ценность паттерна.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

Record = dict[str, Any]


class ResultRepository(ABC):
    """Контракт хранилища результатов."""

    @abstractmethod
    def save(self, record: Record) -> int:
        """Сохранить запись и вернуть её автоинкрементный идентификатор."""

    @abstractmethod
    def get_by_id(self, record_id: int) -> Record | None:
        """Получить запись по идентификатору или ``None``."""

    @abstractmethod
    def list_all(self) -> list[Record]:
        """Вернуть все сохранённые записи."""


class InMemoryRepository(ResultRepository):
    """Хранилище в памяти процесса (до перехода на БД)."""

    def __init__(self) -> None:
        self._store: list[Record] = []
        self._counter = 0

    def save(self, record: Record) -> int:
        self._counter += 1
        # Храним копию, чтобы внешние изменения не портили состояние репозитория.
        self._store.append({**record, "id": self._counter})
        return self._counter

    def get_by_id(self, record_id: int) -> Record | None:
        for record in self._store:
            if record["id"] == record_id:
                return dict(record)
        return None

    def list_all(self) -> list[Record]:
        return [dict(record) for record in self._store]

    def count(self) -> int:
        return len(self._store)

    def clear(self) -> None:
        """Очистить хранилище (тесты, повторная демонстрация)."""
        self._store.clear()
        self._counter = 0
