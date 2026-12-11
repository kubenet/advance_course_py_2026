"""Общие утилиты CLI-скриптов."""

from __future__ import annotations

import json
import sys
from typing import Any


def configure_stdout() -> None:
    """Корректная кириллица при перенаправлении вывода (CI, захват логов)."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")


def print_json(data: Any) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2, default=str))
