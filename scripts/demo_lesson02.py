"""Демонстрация результатов Занятия 2: Singleton, Factory, Adapter.

Запуск из корня проекта:
    python -m scripts.demo_lesson02
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

# Корректная кириллица при перенаправлении вывода (CI, захват логов).
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Позволяем запускать и как `python scripts/demo_lesson02.py`.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.patterns import ClassifierFactory, ModelRegistry  # noqa: E402


def ensure_sample_image() -> Path:
    """Создать демонстрационную картинку, если её ещё нет."""
    samples = ROOT / "data" / "samples"
    samples.mkdir(parents=True, exist_ok=True)

    path = samples / "lesson02_demo.png"
    if not path.exists():
        height, width = 240, 320
        x = np.linspace(0, 255, width)
        y = np.linspace(0, 255, height)
        grid_x, grid_y = np.meshgrid(x, y)
        red = grid_x.astype(np.uint8)
        green = grid_y.astype(np.uint8)
        blue = np.full_like(red, 128, dtype=np.uint8)
        Image.fromarray(np.dstack([red, green, blue]), mode="RGB").save(path)

    return path


def demo_singleton() -> None:
    print("1. Singleton — модель загружается один раз")

    registry = ModelRegistry()
    registry.clear()

    calls = 0

    def loader() -> dict[str, str]:
        nonlocal calls
        calls += 1
        return {"weights": "demo-weights"}

    registry.load("demo_model", loader)
    registry.load("demo_model", loader)

    print(f"   Загрузок модели: {calls} (ожидается 1)")
    print(f"   Один и тот же объект реестра: {registry is ModelRegistry()}")


def demo_factory() -> None:
    print("\n2. Factory — создание классификаторов по имени")

    for model_type in ClassifierFactory.available():
        classifier = ClassifierFactory.create(model_type)
        print(f"   {model_type:9s} -> {classifier.display_name}")

    try:
        ClassifierFactory.create("efficientnet")
    except ValueError as exc:
        print(f"   Неизвестная модель -> ValueError: {exc}")


def demo_adapter(sample_path: Path) -> None:
    print("\n3. Adapter — единый predict() для пути и ndarray")

    classifier = ClassifierFactory.create("mobilenet")

    from_path = classifier.predict(str(sample_path), top_k=3)
    print(f"   Вход: путь ({sample_path.name})")
    for item in from_path:
        print(f"      {item['class']:<10} {item['probability']:.2%}")

    array = np.asarray(Image.open(sample_path).convert("RGB"))
    from_array = classifier.predict(array, top_k=3)
    print(f"   Вход: ndarray {array.shape}")
    for item in from_array:
        print(f"      {item['class']:<10} {item['probability']:.2%}")

    print(f"   Результаты совпадают: {from_path == from_array}")

    try:
        classifier.predict(ROOT / "data" / "samples" / "missing.jpg")
    except ValueError as exc:
        print(f"   Нет файла -> ValueError: {exc}")

    try:
        classifier.predict(12345)
    except TypeError as exc:
        print(f"   Неподдерживаемый тип -> TypeError: {exc}")


def main() -> None:
    print("=== Занятие 2: паттерны Singleton, Factory, Adapter ===\n")

    demo_singleton()
    demo_factory()
    demo_adapter(ensure_sample_image())

    print(f"\nМодели в реестре после демо: {ModelRegistry().loaded_models()}")


if __name__ == "__main__":
    main()
