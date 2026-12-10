"""Adapter: приведение разных входов к единому виду.

Задание Занятия 2: единый интерфейс ``predict()`` должен принимать как путь
к файлу, так и ``numpy.ndarray``. Адаптеры решают эту задачу, не раздувая
код классификаторов ветвлениями по типу входа.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

ALLOWED_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp"})


@dataclass(frozen=True)
class ImageInput:
    """Нормализованный вход классификатора."""

    array: np.ndarray
    source: str
    origin: str  # "file" | "array"


def load_image_file(path: str | Path) -> np.ndarray:
    """Прочитать изображение с диска в RGB-массив формы (H, W, 3)."""
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(path) as image:
            return np.asarray(image.convert("RGB"), dtype=np.uint8)
    except FileNotFoundError as exc:
        raise ValueError(f"Файл не найден: {path}") from exc
    except UnidentifiedImageError as exc:
        raise ValueError(f"Не удалось распознать изображение: {path}") from exc


def _validate_rgb_array(array: Any, source: str) -> None:
    if not isinstance(array, np.ndarray):
        raise TypeError(
            f"{source}: ожидается numpy.ndarray, получено {type(array).__name__}"
        )
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(
            f"{source}: ожидается RGB-изображение формы (H, W, 3), "
            f"получено {array.shape}"
        )
    if not np.issubdtype(array.dtype, np.number):
        raise ValueError(
            f"{source}: ожидается числовой массив, получен dtype={array.dtype}"
        )


class ImageInputAdapter(ABC):
    """Базовый адаптер: проверяет вход и приводит его к ``ImageInput``."""

    @abstractmethod
    def can_adapt(self, image: Any) -> bool:
        """Подходит ли адаптер для данного входа."""

    @abstractmethod
    def adapt(self, image: Any) -> ImageInput:
        """Преобразовать вход в ``ImageInput`` или бросить понятную ошибку."""


class FilePathAdapter(ImageInputAdapter):
    """``str``/``Path`` -> ``ImageInput`` (изображение читается с диска)."""

    def __init__(
        self,
        loader: Callable[[str | Path], np.ndarray] | None = None,
    ) -> None:
        # Загрузчик можно подменить (тесты, нестандартные форматы).
        self._loader = loader or load_image_file

    def can_adapt(self, image: Any) -> bool:
        return isinstance(image, (str, Path))

    def adapt(self, image: str | Path) -> ImageInput:
        path = Path(image)

        if path.suffix.lower() not in ALLOWED_EXTENSIONS:
            allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
            suffix = path.suffix or "<без расширения>"
            raise ValueError(
                f"Формат '{suffix}' не поддерживается. Разрешены: {allowed}"
            )

        if not path.is_file():
            raise ValueError(f"Файл не найден: {path}")

        array = self._loader(path)
        _validate_rgb_array(array, source=str(path))
        return ImageInput(array=array, source=str(path), origin="file")


class NumpyArrayAdapter(ImageInputAdapter):
    """``np.ndarray`` -> ``ImageInput`` (изображение уже в памяти)."""

    def can_adapt(self, image: Any) -> bool:
        return isinstance(image, np.ndarray)

    def adapt(self, image: np.ndarray) -> ImageInput:
        _validate_rgb_array(image, source="<ndarray>")
        return ImageInput(array=image, source="<ndarray>", origin="array")


class PreparedImageAdapter(ImageInputAdapter):
    """``ImageInput`` -> ``ImageInput`` (идемпотентное преобразование)."""

    def can_adapt(self, image: Any) -> bool:
        return isinstance(image, ImageInput)

    def adapt(self, image: ImageInput) -> ImageInput:
        return image


_DEFAULT_ADAPTERS: tuple[ImageInputAdapter, ...] = (
    PreparedImageAdapter(),
    FilePathAdapter(),
    NumpyArrayAdapter(),
)


def adapt_image(
    image: Any,
    adapters: Sequence[ImageInputAdapter] | None = None,
) -> ImageInput:
    """Привести вход к ``ImageInput``, подобрав подходящий адаптер."""
    candidates = adapters if adapters is not None else _DEFAULT_ADAPTERS
    for adapter in candidates:
        if adapter.can_adapt(image):
            return adapter.adapt(image)

    supported = ", ".join(type(adapter).__name__ for adapter in candidates)
    raise TypeError(
        f"Неподдерживаемый тип входа: {type(image).__name__}. "
        f"Доступные адаптеры: {supported}"
    )
