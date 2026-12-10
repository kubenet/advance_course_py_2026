# Image Analytics Service

Учебный сквозной проект курса «Продвинутый Python» (Занятия 2–22): микросервис
визуальной аналитики, который принимает изображение или видео, выполняет
классификацию → детекцию → расчёт метрик, сохраняет результат и строит отчёт.

Полное описание курса и план по занятиям — в [introduction.md](introduction.md).

## Текущий статус

✅ **Занятия 2–4 — блок паттернов проектирования**

| Паттерн | Реализация | Назначение |
|---------|-----------|------------|
| Singleton | `ModelRegistry` | веса моделей загружаются один раз на процесс |
| Factory | `ClassifierFactory` | выбор модели по строке конфигурации |
| Adapter | `FilePathAdapter`, `NumpyArrayAdapter`, `PreparedImageAdapter` | единый вход `predict()` для пути, `ndarray` и `ImageInput` |
| Repository | `ResultRepository`, `InMemoryRepository` | абстракция хранилища результатов |
| Decorator | `log_execution` | логирование и замер времени вызовов |
| Strategy | `ClassificationStrategy`, `DetectionStrategy` | взаимозаменяемые режимы анализа |

Дополнительно собран конвейер `classify_image()` (Занятие 4):
Adapter → Factory → Singleton → Repository, а `AnalysisService` связывает
любую стратегию с репозиторием.

## Требования

- Python 3.11+ (версия зафиксирована в `.python-version`);
- [uv](https://docs.astral.sh/uv/) 0.9+.

## Быстрый старт (uv)

```powershell
uv sync                              # создать .venv и установить зависимости
uv run python -m scripts.demo_lesson02
uv run python -m scripts.demo_lesson03
```

`uv sync` создаёт/обновляет `.venv` и `uv.lock` по данным `pyproject.toml`.
Активировать окружение вручную не нужно — `uv run` делает это сам.

Управление зависимостями:

```powershell
uv add httpx            # добавить зависимость
uv remove httpx         # удалить зависимость
uv lock --upgrade       # обновить lock-файл
```

> `requirements.txt` намеренно не используется: единственный источник
> зависимостей — `pyproject.toml`, воспроизводимость обеспечивает `uv.lock`.

## Структура проекта

```
app/
├── __init__.py
├── patterns/
│   ├── singleton.py     # ModelRegistry — Singleton
│   ├── factory.py       # BaseClassifier, MobileNet/ResNet, ClassifierFactory
│   ├── adapter.py       # ImageInput и адаптеры входа
│   ├── repository.py    # ResultRepository, InMemoryRepository
│   ├── decorators.py    # @log_execution
│   └── strategy.py      # AnalysisStrategy: классификация / детекция
└── core/
    ├── classifier.py    # classify_image(): конвейер + сохранение
    ├── service.py       # AnalysisService: Strategy + Repository
    └── detector.py      # Detector: заготовка детектора (ЛР2)
scripts/
├── demo_lesson02.py     # Singleton, Factory, Adapter
├── demo_lesson03.py     # Repository, Decorator, Strategy, конвейер
└── samples.py           # генерация демо-изображения
data/samples/            # демо-картинка (создаётся скриптами)
docs/
├── lesson02_patterns.md
└── lesson03_04_patterns_practice.md
introduction.md          # программа курса
pyproject.toml           # метаданные и зависимости проекта
uv.lock                  # зафиксированные версии зависимостей
.python-version          # требуемая версия Python
```

## Использование

### Конвейер классификации (Занятие 4)

```python
from app.core.classifier import classify_image

result = classify_image("data/samples/lesson02_demo.png", "mobilenet")
print(result["id"], result["predictions"][:3])
```

### Выбор стратегии анализа

```python
from app.core.classifier import service, repository

detection = service.detect("data/samples/lesson02_demo.png", conf_threshold=0.3)
print(detection["total_objects"], detection["detections"][:2])

print(repository.list_all())   # результаты обоих режимов
```

### Прямая работа с паттернами

```python
import numpy as np

from app.patterns import ClassifierFactory

classifier = ClassifierFactory.create("mobilenet")

top5 = classifier.predict("data/samples/lesson02_demo.png")   # путь
top3 = classifier.predict(np.zeros((240, 320, 3), dtype=np.uint8), top_k=3)
```

## Документация

- [docs/lesson02_patterns.md](docs/lesson02_patterns.md) — Singleton, Factory,
  Adapter (Занятие 2).
- [docs/lesson03_04_patterns_practice.md](docs/lesson03_04_patterns_practice.md) —
  Repository, Decorator, Strategy и конвейер (Занятия 3–4).

## Ограничения текущего этапа

- классификация — детерминированная заглушка (`_simulate`), настоящие веса
  MobileNetV3 / ResNet50 подключаются на Занятии 4+ (ЛР1);
- детектор — имитация без YOLO; реальный инференс ЛР2 будет добавлен позже;
- репозиторий хранит данные в памяти процесса; БД появится на Занятии 17;
- REST API на FastAPI — с Занятия 10;
- тесты на pytest — с Занятия 8.

## Дальше по плану

**Занятия 5–6:** углублённое изучение декораторов — `@cache_result`,
`@validate_image`, `@retry`, `@measure_latency`.
