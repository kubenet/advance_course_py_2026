# Image Analytics Service

Учебный сквозной проект курса «Продвинутый Python» (Занятия 2–22): микросервис
визуальной аналитики, который принимает изображение или видео, выполняет
классификацию → детекцию → расчёт метрик, сохраняет результат и строит отчёт.

Полное описание курса и план по занятиям — в [introduction.md](introduction.md).

## Текущий статус

✅ **Занятие 2 — «Знакомство с паттернами программирования»**

Реализовано:

- каркас пакета `app/` и модулей `app/patterns/`;
- **Singleton** — `ModelRegistry`: кэш загруженных моделей;
- **Factory** — `ClassifierFactory`: создание классификатора по имени модели;
- **Adapter** — единый `predict()` для пути к файлу и `numpy.ndarray`
  (задание занятия);
- демонстрационный скрипт `scripts/demo_lesson02.py`;
- документация: этот файл и [docs/lesson02_patterns.md](docs/lesson02_patterns.md).

## Требования

- Python 3.11+ (версия зафиксирована в `.python-version`);
- [uv](https://docs.astral.sh/uv/) 0.9+.

## Быстрый старт (uv)

```powershell
uv sync                              # создать .venv и установить зависимости
uv run python -m scripts.demo_lesson02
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
└── patterns/
    ├── __init__.py
    ├── singleton.py     # ModelRegistry — Singleton
    ├── factory.py       # BaseClassifier, MobileNet/ResNet, ClassifierFactory
    └── adapter.py       # ImageInput, FilePathAdapter, NumpyArrayAdapter
scripts/
└── demo_lesson02.py     # демонстрация всех трёх паттернов
data/samples/            # демо-изображение (создаётся скриптом при первом запуске)
docs/
└── lesson02_patterns.md # подробная документация по занятию
introduction.md          # программа курса
pyproject.toml           # метаданные и зависимости проекта
uv.lock                  # зафиксированные версии зависимостей
.python-version          # требуемая версия Python
```

## Использование

```python
import numpy as np

from app.patterns import ClassifierFactory

classifier = ClassifierFactory.create("mobilenet")

# 1) путь к файлу
top5 = classifier.predict("data/samples/lesson02_demo.png")

# 2) numpy-массив формы (H, W, 3)
array = np.zeros((240, 320, 3), dtype=np.uint8)
top3 = classifier.predict(array, top_k=3)
```

Оба вызова идут через один и тот же `predict()`: адаптер приводит вход
к `ImageInput`, а классификатор не ветвится по типу данных.

Пример ответа:

```python
[
    {"class": "butterfly", "probability": 0.4241},
    {"class": "ladybug", "probability": 0.307},
    {"class": "bee", "probability": 0.1664},
]
```

## Реализованные паттерны

| Паттерн | Класс | Зачем нужен |
|---------|-------|-------------|
| Singleton | `ModelRegistry` | Веса моделей загружаются ровно один раз на процесс |
| Factory | `ClassifierFactory` | Выбор модели по строке конфигурации без правки обработчика |
| Adapter | `FilePathAdapter`, `NumpyArrayAdapter` | Единый вход `predict()` для пути и `ndarray` |

Подробное описание, схема взаимодействия и ограничения —
в [docs/lesson02_patterns.md](docs/lesson02_patterns.md).

## Ограничения текущего этапа

- инференс — детерминированная заглушка (`_simulate`): настоящие веса
  MobileNetV3 / ResNet50 подключаются на Занятии 4 (ЛР1);
- хранение результатов появится на Занятии 3 (`Repository`), БД — на Занятии 17;
- REST API на FastAPI — с Занятия 10;
- тесты на pytest — с Занятия 8.

## Дальше по плану

**Занятие 3:** Repository (абстракция хранилища), Decorator (`@log_execution`),
Strategy (выбор режима анализа).
