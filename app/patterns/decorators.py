"""Decorator для логирования и замера времени вызовов (Занятие 3)."""

from __future__ import annotations

import time
from functools import wraps
from typing import Callable, ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")


def log_execution(func: Callable[P, R]) -> Callable[P, R]:
    """Вывести имя функции и время её выполнения.

    Время печатается и при исключении — это помогает искать медленные
    и падающие вызовы.
    """

    @wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        start = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            elapsed = time.perf_counter() - start
            print(f"[LOG] {func.__name__} выполнен за {elapsed:.4f} с")

    return wrapper
