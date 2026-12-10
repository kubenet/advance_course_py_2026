"""Демонстрация Занятий 3–4: Repository, Decorator, Strategy, конвейер.

Запуск из корня проекта:
    python -m scripts.demo_lesson03
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

# Корректная кириллица при перенаправлении вывода (CI, захват логов).
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Позволяем запускать и как `python scripts/demo_lesson03.py`.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.classifier import classify_image, repository, service  # noqa: E402
from app.patterns import (  # noqa: E402
    BaseClassifier,
    ClassifierFactory,
    InMemoryRepository,
    ModelRegistry,
)
from app.patterns.adapter import ImageInput  # noqa: E402
from scripts.samples import ensure_sample_image  # noqa: E402


class SlowDemoClassifier(BaseClassifier):
    """Модель с искусственной задержкой загрузки весов (для замера)."""

    model_type = "demo-slow"
    display_name = "Slow demo model"
    labels = ("bee",)

    def _load_weights(self) -> dict:
        time.sleep(0.25)  # имитация чтения ~10 МБ весов из ЛР1
        return super()._load_weights()

    def _predict(self, image: ImageInput, top_k: int):
        return self._simulate(image, top_k)


def demo_repository() -> None:
    print("1. Repository — хранилище за интерфейсом")

    repo = InMemoryRepository()
    first_id = repo.save(
        {"filename": "bee_1.jpg", "analysis_type": "classification"}
    )
    second_id = repo.save(
        {"filename": "bee_2.jpg", "analysis_type": "classification"}
    )

    print(f"   Автоинкрементные id: {first_id}, {second_id}")
    print(f"   Запись #{first_id}: {repo.get_by_id(first_id)}")
    print(f"   Всего записей: {repo.count()}")
    print(f"   Несуществующий id -> {repo.get_by_id(99)}")


def demo_decorator() -> None:
    print("\n2. Decorator @log_execution — замер create()")

    ClassifierFactory.register("demo-slow", SlowDemoClassifier)
    ModelRegistry().clear()

    start = time.perf_counter()
    ClassifierFactory.create("demo-slow")
    first = time.perf_counter() - start

    start = time.perf_counter()
    ClassifierFactory.create("demo-slow")
    second = time.perf_counter() - start

    speedup = first / second if second else float("inf")
    print(f"   Первая загрузка: {first * 1000:.1f} мс (веса прочитаны)")
    print(f"   Повторная:       {second * 1000:.1f} мс (из кэша Singleton)")
    print(f"   Ускорение:       {speedup:.0f}x")
    print(f"   В реестре:       {ModelRegistry().loaded_models()}")


def demo_pipeline(sample_path: Path) -> None:
    print("\n3. Strategy + конвейер: классификация")

    classification = classify_image(str(sample_path), "mobilenet")
    top1 = classification["predictions"][0]
    print(
        f"   id={classification['id']}, model={classification['model']}, "
        f"top-1={top1['class']} ({top1['probability']:.2%})"
    )

    print("\n4. Strategy + конвейер: детекция")

    detection = service.detect(str(sample_path))
    print(
        f"   id={detection['id']}, model={detection['model']}, "
        f"объектов={detection['total_objects']}"
    )
    for item in detection["detections"]:
        print(
            f"      {item['class_name']:<8} conf={item['confidence']:.2f} "
            f"area={item['area']:.0f} bbox={item['bbox']}"
        )

    print("\n5. Repository накопил результаты обоих режимов")

    for record in repository.list_all():
        print(
            f"   #{record['id']}: {record['analysis_type']:<14} "
            f"{record['filename']}"
        )

    print("\n   Полный JSON записи детекции:")
    print(json.dumps(detection, ensure_ascii=False, indent=2))


def main() -> None:
    print("=== Занятия 3–4: практика паттернов ===\n")
    demo_repository()
    demo_decorator()
    demo_pipeline(ensure_sample_image())


if __name__ == "__main__":
    main()
