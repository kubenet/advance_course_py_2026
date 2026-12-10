# 📋 Образовательный демо-проект (сквозной, Занятие 2 → 22)

## «Платформа визуального контроля: от изображения к отчёту»

---

## 1. Название, описание и связь с лабораторными работами

| Поле | Содержание |
|------|-----------|
| **Название** | Микросервис визуальной аналитики для контроля качества (Image Analytics Service) |
| **Домен** | Обработка изображений → детекция объектов → формирование отчётов |
| **Связь с ЛР1** | Классификация изображений предобученной моделью (MobileNetV3) |
| **Связь с ЛР2** | Детекция объектов YOLO (парковка / PCB / подсчёт) |
| **Связь с ЛР3** | Распознавание действий в видео (R3D, журнал событий) |
| **Формат** | Один проект, дорабатываемый на каждом занятии |

### Описание

Студенты разрабатывают **единый веб-сервис**, который принимает изображение или видео, выполняет его анализ (классификация → детекция → подсчёт метрик), сохраняет результаты в базу данных и формирует интерактивный отчёт. К концу курса сервис представляет собой полноценное приложение с паттернами проектирования, тестами, асинхронной обработкой, интеграцией с внешними API и визуализацией.

> **💡 Почему именно этот проект?**
> Каждый из трёх лабораторных блоков (ЛР1 — классификация, ЛР2 — детекция, ЛР3 — действия) становится **модулем** внутри одного сервиса. Студент видит, как разрозненные скрипты из ноутбуков превращаются в **архитектурно целостное** приложение. Это прямой путь от «запустил модель в Colab» к «развернул микросервис с тестами и CI».

---

## 2. Целевая архитектура (к концу курса)

```
image-analytics-service/
│
├── app/
│   ├── __init__.py
│   ├── main.py                    # FastAPI app, middleware, lifespan
│   ├── config.py                  # Pydantic Settings
│   │
│   ├── api/                       # Контроллеры (Занятие 10–12)
│   │   ├── routes.py              # REST-эндпоинты
│   │   ├── schemas.py             # Pydantic-модели (Занятие 15–16)
│   │   └── dependencies.py        # DI: сессии БД, сервисы
│   │
│   ├── core/                      # Бизнес-логика
│   │   ├── classifier.py          # Модуль классификации (ЛР1)
│   │   ├── detector.py            # Модуль детекции (ЛР2)
│   │   ├── action_recognizer.py   # Модуль действий (ЛР3)
│   │   └── report_builder.py      # Формирование отчётов
│   │
│   ├── patterns/                  # Паттерны (Занятие 2–4)
│   │   ├── singleton.py
│   │   ├── factory.py
│   │   ├── repository.py
│   │   ├── adapter.py
│   │   └── decorators.py         # Декораторы (Занятие 5–6)
│   │
│   ├── db/                        # SQLAlchemy (Занятие 17)
│   │   ├── models.py
│   │   ├── database.py
│   │   └── crud.py
│   │
│   ├── services/                  # Внешние интеграции (Занятие 20)
│   │   ├── external_api.py
│   │   └── notification.py
│   │
│   ├── analytics/                 # Pandas-обработка (Занятие 18–19)
│   │   ├── data_loader.py
│   │   └── statistics.py
│   │
│   ├── visualization/             # Plotly (Занятие 21–22)
│   │   ├── charts.py
│   │   └── dashboard.py
│   │
│   └── templates/                 # Jinja2 (Занятие 13–14)
│       ├── base.html
│       ├── index.html
│       ├── upload.html
│       ├── result.html
│       └── dashboard.html
│
├── static/
│   ├── css/style.css
│   └── js/charts.js
│
├── tests/                         # PyTest (Занятие 8–9)
│   ├── conftest.py
│   ├── test_patterns.py
│   ├── test_api.py
│   ├── test_core.py
│   ├── test_db.py
│   └── test_analytics.py
│
├── data/
│   ├── samples/
│   └── uploads/
│
├── workers/                       # Фоновые задачи (Занятие 7)
│   ├── background_tasks.py
│   └── parallel_processing.py
│
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── pytest.ini
└── README.md
```

---

## 3. Поэтапный план: Занятие 2 → 22

---

### 📘 Занятие 2. Знакомство с паттернами программирования

**Что добавляется в проект:** Каркас модулей, первые паттерны — Singleton, Factory, Adapter.

**Связь с ЛР:** Модель классификации из ЛР1 загружается один раз → Singleton. Выбор модели (MobileNetV3 / ResNet50) → Factory.

#### Код-пример:

```python
# app/patterns/singleton.py
"""
Singleton для управления моделью.
Аналогия из ЛР1: модель MobileNetV3 весит ~10 МБ.
Загружать её на каждый запрос — расточительно.
"""
class ModelRegistry:
    """Реестр загруженных моделей. Создаётся один раз."""
    _instance = None
    _models: dict = {}

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def load(self, name: str, loader_fn):
        if name not in self._models:
            print(f"[ModelRegistry] Загрузка модели: {name}")
            self._models[name] = loader_fn()
        return self._models[name]

    def get(self, name: str):
        return self._models.get(name)
```

```python
# app/patterns/factory.py
"""
Factory для создания классификатора по конфигурации.
Из ЛР1: можно использовать MobileNetV3 или ResNet50.
"""
from abc import ABC, abstractmethod

class BaseClassifier(ABC):
    @abstractmethod
    def predict(self, image) -> list[dict]:
        ...

class MobileNetClassifier(BaseClassifier):
    def predict(self, image):
        # Логика из ЛР1: загрузка, transforms, top-5
        ...

class ResNetClassifier(BaseClassifier):
    def predict(self, image):
        ...

class ClassifierFactory:
    _registry = {
        "mobilenet": MobileNetClassifier,
        "resnet": ResNetClassifier,
    }

    @classmethod
    def create(cls, model_type: str) -> BaseClassifier:
        klass = cls._registry.get(model_type)
        if klass is None:
            raise ValueError(f"Неизвестная модель: {model_type}")
        return klass()
```

**Задание студенту:** Реализовать паттерн Adapter, чтобы единый интерфейс `predict()` принимал как путь к файлу, так и `numpy.ndarray`.

> **🧪 Наводящий вопрос:** В ЛР2 вы переключали `yolo11n.pt` ↔ дообученную модель. Какой паттерн позволит сделать это без изменения кода обработчика запросов?

---

### 📘 Занятие 3. Практика применения паттернов программирования

**Что добавляется:** Repository для абстракции хранилища, Decorator для логирования, Strategy для выбора режима анализа.

**Связь с ЛР:** В ЛР2 результаты детекции сохраняются в CSV. Здесь — в абстрактное хранилище (пока — словарь в памяти, потом — БД).

```python
# app/patterns/repository.py
"""
Repository: абстракция хранилища результатов.
Сейчас — in-memory. На Занятии 17 заменим на SQLAlchemy.
Код контроллера НЕ изменится — в этом суть паттерна.
"""
from abc import ABC, abstractmethod

class ResultRepository(ABC):
    @abstractmethod
    def save(self, record: dict) -> int: ...
    @abstractmethod
    def get_by_id(self, id: int) -> dict | None: ...
    @abstractmethod
    def list_all(self) -> list[dict]: ...

class InMemoryRepository(ResultRepository):
    def __init__(self):
        self._store: list[dict] = []
        self._counter = 0

    def save(self, record: dict) -> int:
        self._counter += 1
        record["id"] = self._counter
        self._store.append(record)
        return self._counter

    def get_by_id(self, id: int):
        return next((r for r in self._store if r["id"] == id), None)

    def list_all(self):
        return list(self._store)
```

```python
# app/patterns/decorators.py
"""
Decorator для логирования вызовов.
Предвестник Занятия 5–6, где декораторы изучаются глубоко.
"""
import time
from functools import wraps

def log_execution(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        print(f"[LOG] {func.__name__} выполнен за {elapsed:.4f} с")
        return result
    return wrapper
```

**Задание:** Обернуть `ClassifierFactory.create()` декоратором `@log_execution`. Замерить время первой и повторной загрузки модели (первый раз — загрузка весов, второй — из кэша Singleton).

---

### 📘 Занятие 4. Практика: внедрение паттернов в проект

**Что добавляется:** Полная сборка конвейера: Factory создаёт классификатор, Singleton хранит модель, Repository сохраняет результат, Adapter приводит входные данные.

**Связь с ЛР:** Сквозной пример из ЛР2 — `detect()` → `Detection` → сохранение. Здесь то же самое для классификации.

```python
# app/core/classifier.py
"""
Сборка конвейера классификации с использованием паттернов.
"""
from app.patterns.singleton import ModelRegistry
from app.patterns.factory import ClassifierFactory
from app.patterns.repository import InMemoryRepository
from app.patterns.decorators import log_execution

# Инициализация (один раз при старте)
registry = ModelRegistry()
repository = InMemoryRepository()

@log_execution
def classify_image(image_path: str, model_type: str = "mobilenet") -> dict:
    """
    Полный конвейер:
    1. Factory создаёт классификатор
    2. Singleton обеспечивает модель
    3. Результат сохраняется в Repository
    """
    classifier = ClassifierFactory.create(model_type)
    results = classifier.predict(image_path)
    record = {
        "filename": image_path,
        "model": model_type,
        "predictions": results,
    }
    record_id = repository.save(record)
    return {"id": record_id, **record}
```

**Задание:** Провести рефакторинг — добавить Strategy для выбора между «классификация» и «детекция» (задел на ЛР2). Обсудить: что изменится, если завтра добавится «распознавание действий»?

---

### 📘 Занятие 5. Знакомство с декораторами в Python

**Что добавляется:** Понимание механизма декораторов. Создание простых декораторов для проекта.

**Связь с ЛР:** В ЛР2 `model.predict()` вызывается многократно. Декоратор `@cache_result` может кэшировать результат для одинаковых изображений.

```python
# Простой декоратор: повторные вызовы не выполняются
def cache_result(func):
    cache = {}
    def wrapper(*args):
        key = args  # упрощённо
        if key not in cache:
            cache[key] = func(*args)
        return cache[key]
    return wrapper

@cache_result
def expensive_classification(image_path: str) -> dict:
    """Имитация тяжёлого инференса."""
    import time; time.sleep(2)  # «модель думает»
    return {"class": "bee", "confidence": 0.95}
```

**Задание:** Написать декоратор `@validate_image`, который проверяет, что файл существует и имеет расширение `.jpg/.png`, до вызова функции. Если нет — бросает `ValueError` с понятным сообщением.

> **💡 Подсказка из практики:** В ЛР2 есть «правило: всегда визуализируй разметку до обучения». Декоратор `@validate_image` — это автоматизация того же принципа: «проверь вход до того, как скормишь модели».

---

### 📘 Занятие 6. Практика: декораторы в Python

**Что добавляется:** Декораторы с параметрами, декорирование классов, `@property`, `@staticmethod`, `@functools.wraps`.

```python
# Декоратор с параметром: ограничение числа повторных попыток
def retry(max_attempts: int = 3, delay: float = 1.0):
    """Полезен при загрузке модели из сети (ЛР1: скачивание весов)."""
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    print(f"Попытка {attempt}/{max_attempts} не удалась: {e}")
                    if attempt == max_attempts:
                        raise
                    time.sleep(delay)
        return wrapper
    return decorator

@retry(max_attempts=3, delay=2.0)
def download_model(url: str):
    """Скачивание весов модели (как в ЛР1)."""
    ...
```

```python
# Декорирование класса: логирование всех методов
def log_all_methods(cls):
    for name, method in vars(cls).items():
        if callable(method) and not name.startswith('_'):
            setattr(cls, name, log_execution(method))
    return cls

@log_all_methods
class DetectionService:
    def detect(self, image): ...
    def count_objects(self, detections): ...
```

**Задание:** Реализовать декоратор `@measure_latency`, который записывает время выполнения в список, а затем вычисляет `mean` и `p95` (как в ЛР2: «инференс: mean 163.3 ms | p95 315.3 ms»).

---

### 📘 Занятие 7. Многозадачность в Python

**Что добавляется:** Фоновая обработка изображений через `threading`, параллельный инференс через `multiprocessing`, асинхронные вызовы через `asyncio`.

**Связь с ЛР:** В ЛР2 видео обрабатывается покадрово. Параллельная обработка кадров — естественное ускорение.

```python
# workers/background_tasks.py
"""
Фоновая обработка: пока основной поток отвечает пользователю,
фоновый поток выполняет инференс.
"""
import threading
from app.core.classifier import classify_image

class BackgroundProcessor:
    def __init__(self):
        self._results: dict[int, dict] = {}
        self._lock = threading.Lock()

    def submit(self, task_id: int, image_path: str):
        t = threading.Thread(
            target=self._run,
            args=(task_id, image_path),
            daemon=True,
        )
        t.start()
        return task_id

    def _run(self, task_id: int, image_path: str):
        result = classify_image(image_path)
        with self._lock:
            self._results[task_id] = result

    def get_result(self, task_id: int) -> dict | None:
        with self._lock:
            return self._results.get(task_id)
```

```python
# asyncio: асинхронная загрузка нескольких изображений
import asyncio
import aiofiles

async def process_batch(paths: list[str]) -> list[dict]:
    """Параллельная обработка пакета изображений."""
    tasks = [classify_image_async(p) for p in paths]
    return await asyncio.gather(*tasks)
```

**Задание:** Сравнить время обработки 10 изображений последовательно и через `ThreadPoolExecutor`. Построить таблицу. Объяснить, почему для CPU- bound задач (инференс) `threading` не даёт ускорения из-за GIL, а `multiprocessing` — даёт.

> **🔍 Связь с ЛР2:** В ноутбуке ЛР2 инференс видео на CPU даёт ~6 FPS. Если бы мы обрабатывали кадры в 4 процессах, теоретически получили бы ~24 FPS. Почему «теоретически»? Что ещё ограничивает?

---

### 📘 Занятие 8. Знакомство с тестированием: PyTest и UnitTest

**Что добавляется:** Первые модульные тесты для паттернов и бизнес-логики.

**Связь с ЛР:** В ЛР2 §7.4 уже есть автотесты для `iou_matrix`, `nms`, `letterbox`. Здесь — те же принципы для наших модулей.

```python
# tests/test_patterns.py
import pytest
from app.patterns.singleton import ModelRegistry
from app.patterns.factory import ClassifierFactory

class TestSingleton:
    def test_same_instance(self):
        """Singleton всегда возвращает один объект."""
        r1 = ModelRegistry()
        r2 = ModelRegistry()
        assert r1 is r2

    def test_model_cached(self):
        """Модель загружается один раз."""
        reg = ModelRegistry()
        call_count = 0
        def loader():
            nonlocal call_count
            call_count += 1
            return "model_weights"
        reg.load("test_model", loader)
        reg.load("test_model", loader)
        assert call_count == 1  # загрузка только один раз

class TestFactory:
    def test_create_mobilenet(self):
        clf = ClassifierFactory.create("mobilenet")
        assert clf is not None

    def test_unknown_model_raises(self):
        with pytest.raises(ValueError, match="Неизвестная модель"):
            ClassifierFactory.create("nonexistent")
```

**Задание:** Написать тест для `InMemoryRepository`: `save` → `get_by_id` → `list_all`. Проверить, что `id` автоинкрементный.

---

### 📘 Занятие 9. Практика тестирования: фикстуры и параметризация

**Что добавляется:** Фикстуры (`@pytest.fixture`), параметризация (`@pytest.mark.parametrize`), тестовая БД.

```python
# tests/conftest.py
import pytest
from app.patterns.repository import InMemoryRepository

@pytest.fixture
def repository():
    """Свежий репозиторий для каждого теста."""
    return InMemoryRepository()

@pytest.fixture
def sample_record():
    return {
        "filename": "test.jpg",
        "model": "mobilenet",
        "predictions": [{"class": "bee", "prob": 0.95}],
    }
```

```python
# tests/test_repository.py
import pytest

class TestRepository:
    def test_save_and_get(self, repository, sample_record):
        id_ = repository.save(sample_record)
        found = repository.get_by_id(id_)
        assert found["filename"] == "test.jpg"

    def test_list_all(self, repository, sample_record):
        repository.save(sample_record)
        repository.save(sample_record)
        assert len(repository.list_all()) == 2

    @pytest.mark.parametrize("model_type", [
        "mobilenet", "resnet", "efficientnet"
    ])
    def test_factory_creates_all_types(self, model_type):
        """Параметризация: проверяем все зарегистрированные модели."""
        clf = ClassifierFactory.create(model_type)
        assert clf is not None
```

**Задание:** Написать параметризованный тест для декоратора `@retry`: имитировать 1, 2, 3 сбоя и проверить, что функция в итоге выполняется или бросает исключение.

> **💡 Из ЛР2:** Тесты `test_iou_identical_boxes_is_one`, `test_letterbox_roundtrip` — образцы «одна функция → один тест». Следуем тому же принципу.

---

### 📘 Занятие 10. Введение в FastAPI: базовый веб-сервис

**Что добавляется:** Первый REST API. Эндпоинты `/health`, `/classify`.

**Связь с ЛР:** Вместо «запустил скрипт в Colab» — «отправил POST-запрос и получил JSON».

```python
# app/main.py
from fastapi import FastAPI
from app.core.classifier import classify_image

app = FastAPI(
    title="Image Analytics Service",
    description="Сервис визуального контроля: классификация → детекция → отчёт",
    version="0.1.0",
)

@app.get("/health")
def health_check():
    return {"status": "ok", "version": "0.1.0"}

@app.post("/classify")
def classify(image_path: str, model: str = "mobilenet"):
    """Классификация изображения (ЛР1)."""
    result = classify_image(image_path, model_type=model)
    return result
```

**Задание:** Запустить `uvicorn app.main:app --reload`, открыть Swagger UI (`/docs`), выполнить запрос. Сделать скриншот.

---

### 📘 Занятие 11. Погружение в FastAPI: маршрутизация

**Что добавляется:** Параметры пути, query-параметры, различные типы ответов.

```python
# app/api/routes.py
from fastapi import APIRouter, HTTPException

router = APIRouter(prefix="/api/v1", tags=["analytics"])

@router.get("/results/{result_id}")
def get_result(result_id: int):
    """Получить результат по ID (параметр пути)."""
    record = repository.get_by_id(result_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Результат не найден")
    return record

@router.get("/results")
def list_results(model: str | None = None, limit: int = 50):
    """Список результатов с фильтрацией (query-параметры)."""
    all_records = repository.list_all()
    if model:
        all_records = [r for r in all_records if r["model"] == model]
    return all_records[:limit]
```

**Задание:** Добавить эндпоинт `GET /api/v1/results/{result_id}/predictions`, который возвращает только предсказания (без метаданных). Обработать случай `result_id` не найден.

---

### 📘 Занятие 12. FastAPI: файлы, формы, middleware

**Что добавляется:** Загрузка файлов (`UploadFile`), middleware для логирования, асинхронные обработчики.

**Связь с ЛР:** В ЛР2 студент загружает изображение через `cv2.imread(path)`. Здесь — через HTTP.

```python
# app/api/routes.py (продолжение)
from fastapi import UploadFile, File
import shutil

@router.post("/upload")
async def upload_image(file: UploadFile = File(...)):
    """Приём изображения от пользователя."""
    # Валидация расширения
    allowed = {".jpg", ".jpeg", ".png", ".bmp"}
    ext = Path(file.filename).suffix.lower()
    if ext not in allowed:
        raise HTTPException(400, f"Формат {ext} не поддерживается")

    # Сохранение на диск
    save_path = f"data/uploads/{file.filename}"
    with open(save_path, "wb") as f:
        content = await file.read()
        f.write(content)

    # Запуск классификации
    result = classify_image(save_path)
    return {"filename": file.filename, **result}
```

```python
# Middleware для замера времени запросов
import time

@app.middleware("http")
async def timing_middleware(request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = time.perf_counter() - start
    response.headers["X-Process-Time"] = f"{elapsed:.4f}"
    return response
```

**Задание:** Реализовать загрузку видео-файла (`.mp4`) с валидацией размера (не более 100 МБ). Вернуть `413`, если файл слишком большой.

---

### 📘 Занятие 13. Шаблоны Jinja2: базовые

**Что добавляется:** Простые HTML-страницы для загрузки и просмотра результатов.

```html
<!-- app/templates/index.html -->
<!DOCTYPE html>
<html>
<head><title>Image Analytics</title></head>
<body>
    <h1>Сервис визуального контроля</h1>
    <form action="/upload" method="post" enctype="multipart/form-data">
        <input type="file" name="file" accept=".jpg,.png,.bmp">
        <select name="model">
            <option value="mobilenet">MobileNetV3</option>
            <option value="resnet">ResNet50</option>
        </select>
        <button type="submit">Анализировать</button>
    </form>
</body>
</html>
```

```python
# app/main.py
from fastapi.templating import Jinja2Templates
from fastapi import Request

templates = Jinja2Templates(directory="app/templates")

@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})
```

**Задание:** Создать шаблон `result.html`, который отображает топ-5 предсказаний в виде таблицы.

---

### 📘 Занятие 14. Jinja2: наследование, фильтры, макросы

**Что добавляется:** Базовый шаблон `base.html`, наследование, пользовательские фильтры.

```html
<!-- app/templates/base.html -->
<!DOCTYPE html>
<html>
<head>
    <title>{% block title %}Image Analytics{% endblock %}</title>
    <link rel="stylesheet" href="/static/css/style.css">
</head>
<body>
    <nav>
        <a href="/">Главная</a>
        <a href="/results">История</a>
        <a href="/dashboard">Дашборд</a>
    </nav>
    <main>{% block content %}{% endblock %}</main>
</body>
</html>
```

```html
<!-- app/templates/result.html -->
{% extends "base.html" %}
{% block title %}Результат #{{ result.id }}{% endblock %}
{% block content %}
<h2>Классификация: {{ result.filename }}</h2>
<table>
    {% for pred in result.predictions %}
    <tr>
        <td>{{ pred.class }}</td>
        <td>{{ "%.2f"|format(pred.prob * 100) }}%</td>
    </tr>
    {% endfor %}
</table>
{% endblock %}
```

**Задание:** Добавить макрос `prediction_bar(prob)` — визуальную полосу вероятности. Использовать его в таблице.

---

### 📘 Занятие 15. Валидация данных с Pydantic: основы

**Что добавляется:** Pydantic-модели для запросов и ответов. Валидация входных данных.

```python
# app/api/schemas.py
from pydantic import BaseModel, Field, field_validator

class ClassificationRequest(BaseModel):
    image_path: str = Field(..., min_length=1)
    model: str = Field(default="mobilenet")

    @field_validator("model")
    @classmethod
    def validate_model(cls, v: str) -> str:
        allowed = {"mobilenet", "resnet", "efficientnet"}
        if v not in allowed:
            raise ValueError(f"Модель '{v}' не поддерживается")
        return v

class PredictionItem(BaseModel):
    class_name: str
    probability: float = Field(ge=0.0, le=1.0)

class ClassificationResponse(BaseModel):
    id: int
    filename: str
    model: str
    predictions: list[PredictionItem]
```

**Задание:** Добавить валидацию загружаемого файла: проверка расширения, размера. Написать тест, который отправляет невалидный запрос и ожидает `422`.

---

### 📘 Занятие 16. Pydantic: вложенные модели, сериализация

**Что добавляется:** Сложные вложенные структуры, кастомные сериализаторы.

```python
# Вложенная модель: результат детекции (из ЛР2)
class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def area(self) -> float:
        return max(0, self.x2 - self.x1) * max(0, self.y2 - self.y1)

class DetectionResult(BaseModel):
    bbox: BoundingBox
    class_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    track_id: int = -1  # из ЛР2: трекинг

class InspectionReport(BaseModel):
    """Полный отчёт по инспекции (связь с ЛР2)."""
    inspection_id: int
    filename: str
    detections: list[DetectionResult]
    total_objects: int
    business_metric: dict  # например, {"free_spots": 3, "occupied": 12}
```

**Задание:** Реализовать сериализацию `InspectionReport` в JSON и в CSV (через `.model_dump()`). Сравнить форматы.

---

### 📘 Занятие 17. SQLAlchemy: база данных + CRUD

**Что добавляется:** Переход от `InMemoryRepository` к полноценной БД. Миграция без изменения контроллера (благодаря паттерну Repository из Занятия 3).

```python
# app/db/models.py
from sqlalchemy import Column, Integer, String, Float, DateTime, ForeignKey
from sqlalchemy.orm import relationship
from app.db.database import Base

class Inspection(Base):
    __tablename__ = "inspections"
    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String, nullable=False)
    model_type = Column(String, default="mobilenet")
    created_at = Column(DateTime, default=datetime.utcnow)
    detections = relationship("Detection", back_populates="inspection")

class Detection(Base):
    __tablename__ = "detections"
    id = Column(Integer, primary_key=True)
    inspection_id = Column(Integer, ForeignKey("inspections.id"))
    class_name = Column(String)
    confidence = Column(Float)
    x1 = Column(Float); y1 = Column(Float)
    x2 = Column(Float); y2 = Column(Float)
    inspection = relationship("Inspection", back_populates="detections")
```

```python
# app/db/crud.py — реализация Repository через SQLAlchemy
class SqlAlchemyRepository(ResultRepository):
    """Замена InMemoryRepository. Код контроллера НЕ меняется."""
    def __init__(self, session):
        self._session = session

    def save(self, record: dict) -> int:
        obj = Inspection(**record)
        self._session.add(obj)
        self._session.commit()
        return obj.id
```

**Задание:** Написать тесты для CRUD-операций с тестовой БД `test_analytics.db`. После каждого теста — очистка (как в ЛР2: «тестовая БД пересоздаётся»).

> **🔑 Ключевой момент:** Студент видит, что замена `InMemoryRepository` → `SqlAlchemyRepository` **не потребовала** изменения ни одной строки в `routes.py`. Это и есть ценность паттерна Repository.

---

### 📘 Занятие 18. Обработка данных с Pandas: основы

**Что добавляется:** Загрузка результатов из БД в DataFrame, первичный анализ.

**Связь с ЛР:** В ЛР2 результаты детекции сохраняются в `runs/detections.csv` и анализируются через `pd.DataFrame`. Здесь — то же самое, но из БД.

```python
# app/analytics/data_loader.py
import pandas as pd
from app.db.database import SessionLocal

def load_inspections_to_df() -> pd.DataFrame:
    """Загрузка всех инспекций из БД в DataFrame."""
    session = SessionLocal()
    query = "SELECT id, filename, model_type, created_at FROM inspections"
    df = pd.read_sql(query, session.bind)
    session.close()
    return df

def load_detections_to_df(inspection_id: int) -> pd.DataFrame:
    """Детекции конкретной инспекции."""
    session = SessionLocal()
    query = f"""
        SELECT class_name, confidence, (x2-x1)*(y2-y1) as area
        FROM detections WHERE inspection_id = {inspection_id}
    """
    df = pd.read_sql(query, session.bind)
    session.close()
    return df
```

**Задание:** Загрузить данные, вывести `df.info()`, `df.describe()`, `df.value_counts("class_name")`. Объяснить, что означает каждое поле.

---

### 📘 Занятие 19. Практика с Pandas: предобработка и фильтрация

**Что добавляется:** Очистка данных, обработка пропусков, агрегация.

```python
# app/analytics/statistics.py
import pandas as pd
import numpy as np

def preprocess_detections(df: pd.DataFrame) -> pd.DataFrame:
    """Очистка данных детекций (аналог предобработки из ЛР2)."""
    # Удаление дубликатов
    df = df.drop_duplicates()
    # Фильтрация по порогу уверенности (как в ЛР2: conf=0.25)
    df = df[df["confidence"] >= 0.25]
    # Обработка пропусков
    df["area"] = df["area"].fillna(0)
    return df

def compute_statistics(df: pd.DataFrame) -> dict:
    """Бизнес-метрики (из ЛР2: 'сколько машин / сколько мест')."""
    return {
        "total_detections": len(df),
        "unique_classes": df["class_name"].nunique(),
        "mean_confidence": round(df["confidence"].mean(), 3),
        "class_distribution": df["class_name"].value_counts().to_dict(),
    }
```

**Задание:** Реализовать фильтрацию: показать только детекции с `confidence > 0.8` и `area > 1000 px²`. Построить сводную таблицу `class_name × mean_confidence`.

> **💡 Связь с ЛР2:** В ЛР2 есть `df.groupby("name").agg(n=("conf","size"), conf_mean=("conf","mean"))`. Здесь — та же операция, но на данных из БД.

---

### 📘 Занятие 20. Взаимодействие со сторонними сервисами

**Что добавляется:** Отправка результатов во внешний API (например, уведомление в Telegram / запись в Google Sheets / запрос к сервису хранения изображений).

```python
# app/services/external_api.py
import httpx
from fastapi import HTTPException

class ExternalAPIClient:
    """Асинхронный клиент для внешних сервисов."""

    def __init__(self, base_url: str, api_key: str):
        self.base_url = base_url
        self.api_key = api_key

    async def send_report(self, report: dict) -> dict:
        """Отправка отчёта во внешний сервис."""
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{self.base_url}/reports",
                json=report,
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=10.0,
            )
            if response.status_code == 201:
                return response.json()
            elif response.status_code == 429:
                raise HTTPException(429, "Превышен лимит запросов")
            else:
                raise HTTPException(response.status_code, "Ошибка внешнего API")

    async def get_weather(self, lat: float, lon: float) -> dict:
        """
        Пример: запрос к OpenWeatherMap.
        Зачем? Для ЛР2 (парковка) — корреляция заполненности с погодой.
        """
        async with httpx.AsyncClient() as client:
            resp = await client.get(
                "https://api.openweathermap.org/data/2.5/weather",
                params={"lat": lat, "lon": lon, "appid": self.api_key},
            )
            return resp.json()
```

**Задание:** Реализовать эндпоинт `POST /api/v1/inspections/{id}/export`, который отправляет отчёт во внешний сервис. Обработать ошибки сети, таймауты, коды 4xx/5xx. Написать тест с `httpx.MockTransport`.

---

### 📘 Занятие 21. Визуализация с Plotly: лекция

**Что добавляется:** Понимание типов графиков. Линейные графики, гистограммы, диаграммы рассеяния.

**Связь с ЛР:** В ЛР2 строится график `counts.png` (число объектов по кадрам). В ЛР3 — таймлайн вероятностей. Здесь — интерактивные версии.

```python
# app/visualization/charts.py
import plotly.graph_objects as go
import pandas as pd

def plot_class_distribution(df: pd.DataFrame) -> go.Figure:
    """Гистограмма распределения классов."""
    counts = df["class_name"].value_counts()
    fig = go.Figure(go.Bar(
        x=counts.index,
        y=counts.values,
        marker_color="steelblue",
    ))
    fig.update_layout(
        title="Распределение классов детекций",
        xaxis_title="Класс",
        yaxis_title="Количество",
    )
    return fig

def plot_confidence_timeline(df: pd.DataFrame) -> go.Figure:
    """Линейный график: уверенность по времени (аналог таймлайна ЛР3)."""
    fig = go.Figure()
    for cls in df["class_name"].unique():
        subset = df[df["class_name"] == cls]
        fig.add_trace(go.Scatter(
            x=subset["created_at"],
            y=subset["confidence"],
            name=cls,
            mode="lines+markers",
        ))
    fig.update_layout(title="Уверенность детекций во времени")
    return fig
```

**Задание:** Построить линейный график изменения средней уверенности по дням. Интерпретировать: есть ли тренд? С чем может быть связано падение?

---

### 📘 Занятие 22. Визуализация с Plotly: практика

**Что добавляется:** Коробчатые диаграммы, тепловые карты, дашборд.

```python
# app/visualization/dashboard.py
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def build_dashboard(df_detections: pd.DataFrame) -> go.Figure:
    """Комплексный дашборд: 4 графика на одной странице."""
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            "Распределение классов",
            "Уверенность по классам (box)",
            "Площадь детекций (гистограмма)",
            "Тепловая карта: класс × день недели",
        ),
        specs=[[{"type": "bar"}, {"type": "box"}],
               [{"type": "histogram"}, {"type": "heatmap"}]],
    )

    # 1. Bar chart
    counts = df_detections["class_name"].value_counts()
    fig.add_trace(go.Bar(x=counts.index, y=counts.values), row=1, col=1)

    # 2. Box plot
    fig.add_trace(go.Box(
        y=df_detections["confidence"],
        x=df_detections["class_name"],
    ), row=1, col=2)

    # 3. Гистограмма площадей
    fig.add_trace(go.Histogram(
        x=df_detections["area"], nbinsx=30
    ), row=2, col=1)

    # 4. Тепловая карта
    pivot = df_detections.pivot_table(
        values="confidence", index="class_name",
        columns="day_of_week", aggfunc="mean"
    )
    fig.add_trace(go.Heatmap(z=pivot.values, x=pivot.columns,
                             y=pivot.index), row=2, col=2)

    fig.update_layout(height=800, showlegend=False,
                      title_text="Дашборд визуального контроля")
    return fig
```

**Задание:** Интегрировать дашборд в Jinja2-шаблон `dashboard.html` через `fig.to_html()`. Добавить фильтр по дате.

> **🔍 Связь с ЛР2:** В ЛР2 студент строит `counts.png` через matplotlib. Здесь — интерактивная версия, которую можно вращать, зумить, экспортировать. Обсудить: когда статичный график лучше интерактивного?

---

## 4. Сводная таблица: что добавляется на каждом занятии

| Занятие | Тема | Что добавляется в проект | Связь с ЛР |
|---------|------|--------------------------|------------|
| **2** | Паттерны: Singleton, Factory, Adapter | Каркас модулей, загрузка модели | ЛР1: модель |
| **3** | Паттерны: Repository, Decorator | Хранилище результатов, логирование | ЛР2: CSV → абстракция |
| **4** | Паттерны: внедрение в проект | Полный конвейер classify_image | ЛР1 + ЛР2 |
| **5** | Декораторы: основы | @cache_result, @validate_image | ЛР2: кэш инференса |
| **6** | Декораторы: практика | @retry, @measure_latency, @log_all | ЛР2: latency-замеры |
| **7** | Многозадачность | threading, multiprocessing, asyncio | ЛР2: обработка видео |
| **8** | Тестирование: основы | Первые тесты для паттернов | ЛР2 §7.4: автотесты |
| **9** | Тестирование: практика | Фикстуры, параметризация | ЛР2: тесты геометрии |
| **10** | FastAPI: базовый сервис | /health, /classify | — |
| **11** | FastAPI: маршрутизация | Параметры пути, query, фильтрация | — |
| **12** | FastAPI: файлы, middleware | UploadFile, timing middleware | ЛР2: загрузка кадра |
| **13** | Jinja2: базовые шаблоны | index.html, result.html | — |
| **14** | Jinja2: наследование | base.html, фильтры, макросы | — |
| **15** | Pydantic: основы | Модели запросов/ответов | ЛР2: Detection dataclass |
| **16** | Pydantic: вложенные модели | BoundingBox, InspectionReport | ЛР2: структура детекций |
| **17** | SQLAlchemy + CRUD | БД, миграция с InMemory | ЛР2: хранение результатов |
| **18** | Pandas: основы | Загрузка из БД в DataFrame | ЛР2: detections.csv |
| **19** | Pandas: предобработка | Очистка, агрегация, фильтрация | ЛР2: groupby, пороги |
| **20** | Внешние API | httpx, асинхронные запросы | — |
| **21** | Plotly: лекция | Линейные графики, гистограммы | ЛР2: counts.png |
| **22** | Plotly: практика | Дашборд, тепловые карты, box | ЛР2+ЛР3: таймлайны |

---

## 5. Итоговый результат (к Занятию 22)

К концу курса студент имеет **полноценный веб-сервис**, который:

1. ✅ Принимает изображения через REST API (FastAPI + UploadFile)
2. ✅ Классифицирует / детектирует объекты (паттерны + модели из ЛР1/ЛР2)
3. ✅ Сохраняет результаты в БД (SQLAlchemy + Repository)
4. ✅ Обрабатывает данные аналитически (Pandas)
5. ✅ Визуализирует результаты (Plotly-дашборд в Jinja2)
6. ✅ Интегрируется с внешними сервисами (httpx + asyncio)
7. ✅ Покрыт модульными тестами (pytest + фикстуры)
8. ✅ Использует декораторы для логирования, кэширования, повторных попыток
9. ✅ Поддерживает фоновую обработку (threading/asyncio)
10. ✅ Архитектурно расширяем: добавление нового модуля (ЛР3 — действия) не ломает существующий код

> **📌 Финальная мысль для студента:**
> В ЛР1 вы запустили модель в ноутбуке. В ЛР2 — построили конвейер детекции. В ЛР3 — превратили вероятности в журнал событий. А в **этом проекте** вы собрали всё в единую систему, где каждый слой — от паттерна до дашборда — решает свою задачу. Это и есть путь от «скрипта» к «продукту».

---

## 6. Тестовые проверочные задания (по этапам)

### 🟢 Занятие 2–4 (паттерны)

**Вопрос:** Какой паттерн гарантирует, что модель загружается в память ровно один раз?
- а) Factory
- б) Singleton ✅
- в) Adapter
- г) Decorator

**Задание:** Приведите пример из ЛР2, где неприменимость паттерна Strategy привела бы к дублированию кода.

### 🟡 Занятие 8–9 (тестирование)

**Задание:** Напишите тест, который проверяет, что `InMemoryRepository.save()` возвращает автоинкрементный `id`. Используйте фикстуру.

### 🔴 Занятие 17 (БД)

**Задание:** Объясните, почему замена `InMemoryRepository` на `SqlAlchemyRepository` не потребовала изменения кода в `routes.py`. Какой принцип ООП здесь задействован? (Ответ: инверсия зависимостей / DIP, паттерн Repository.)

---

Данный проект полностью покрывает все 21 занятие (Занятие 2–22), последовательно наращивая сложность и связывая теоретический материал с практическими лабораторными работами по компьютерному зрению.