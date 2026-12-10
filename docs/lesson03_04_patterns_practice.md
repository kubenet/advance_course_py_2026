# Занятия 3–4. Практика паттернов: Repository, Decorator, Strategy

Документация к практическому блоку по паттернам
(см. [introduction.md](../introduction.md), разделы «Занятие 3» и «Занятие 4»).

## 1. Что входит в блок

| Занятие | Тема | Результат |
|---------|------|-----------|
| 3 | Практика применения паттернов | Repository, Decorator `@log_execution`, замер загрузки модели |
| 4 | Внедрение паттернов в проект | Strategy (классификация/детекция) и полный конвейер с сохранением |

## 2. Что сделано

| Файл | Содержимое |
|------|-----------|
| `app/patterns/repository.py` | `ResultRepository` (ABC), `InMemoryRepository` |
| `app/patterns/decorators.py` | `@log_execution` — имя функции и время выполнения |
| `app/patterns/strategy.py` | `AnalysisStrategy`, `ClassificationStrategy`, `DetectionStrategy` |
| `app/patterns/factory.py` | `ClassifierFactory.create()` обёрнут `@log_execution` (задание Занятия 3) |
| `app/patterns/adapter.py` | `PreparedImageAdapter`: `predict()` принимает готовый `ImageInput` |
| `app/core/service.py` | `AnalysisService`: Strategy + Repository |
| `app/core/classifier.py` | `classify_image()` — конвейер Занятия 4 |
| `app/core/detector.py` | `Detector` и `Detection` — заготовка детектора под ЛР2 |
| `scripts/demo_lesson03.py` | Демонстрация всех результатов блока |
| `scripts/samples.py` | Общий генератор демо-изображения |

## 3. Repository (Занятие 3)

### Контракт

```python
class ResultRepository(ABC):
    @abstractmethod
    def save(self, record: dict) -> int: ...
    @abstractmethod
    def get_by_id(self, record_id: int) -> dict | None: ...
    @abstractmethod
    def list_all(self) -> list[dict]: ...
```

`InMemoryRepository`:

- хранит записи в списке и выдаёт автоинкрементные `id`;
- возвращает **копии** записей, чтобы внешний код не менял состояние хранилища;
- имеет сервисные методы `count()` и `clear()`.

```python
repo = InMemoryRepository()
id_ = repo.save({"filename": "bee_1.jpg", "analysis_type": "classification"})
repo.get_by_id(id_)      # {'filename': 'bee_1.jpg', ..., 'id': 1}
repo.list_all()          # список всех записей
```

**Почему это важно:** на Занятии 17 появится `SqlAlchemyRepository` с тем же
контрактом. `AnalysisService` и контроллеры при этом не изменятся — они зависят
от абстракции `ResultRepository`, а не от конкретной реализации.

## 4. Decorator (Занятие 3)

```python
def log_execution(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            elapsed = time.perf_counter() - start
            print(f"[LOG] {func.__name__} выполнен за {elapsed:.4f} с")
    return wrapper
```

Особенности реализации:

- используется `functools.wraps`, поэтому сохраняются имя и docstring функции;
- время печатается в `finally`, то есть лог появится и при исключении.

### Выполнение задания: замер `ClassifierFactory.create()`

Фабрика декорирована:

```python
class ClassifierFactory:
    @classmethod
    @log_execution
    def create(cls, model_type: str) -> BaseClassifier:
        ...
```

Порядок декораторов важен: `@log_execution` применяется к функции, а затем
`@classmethod` оборачивает результат. Демо сравнивает первый и повторный вызов
на модели `demo-slow`, у которой загрузка весов искусственно занимает 250 мс:

| Вызов | Время | Что происходит |
|-------|-------|----------------|
| Первый `create("demo-slow")` | ~250.7 мс | чтение весов, запись в `ModelRegistry` |
| Повторный `create("demo-slow")` | < 0.1 мс | модель берётся из кэша Singleton |
| Ускорение | ~16 000× | — |

В реальности выигрыш меньше, но того же порядка: MobileNetV3 (~10 МБ) читается
с диска секунды, а из кэша — микросекунды. Задержка в демо нужна только для
наглядности: настоящие модели из ЛР1 пока не подключены.

## 5. Strategy (Занятие 4)

### Контракт и реализации

```python
class AnalysisStrategy(ABC):
    name: ClassVar[str] = "base"

    @abstractmethod
    def analyze(self, image) -> dict: ...

class ClassificationStrategy(AnalysisStrategy):
    def analyze(self, image):
        adapted = adapt_image(image)
        classifier = ClassifierFactory.create(self.model_type)
        return {
            "filename": adapted.source,
            "origin": adapted.origin,
            "analysis_type": "classification",
            "model": classifier.model_type,
            "predictions": classifier.predict(adapted),
        }

class DetectionStrategy(AnalysisStrategy):
    def analyze(self, image):
        adapted = adapt_image(image)
        detector = Detector(self.model_type)
        detections = detector.detect(adapted, self.conf_threshold)
        return {
            "filename": adapted.source,
            "origin": adapted.origin,
            "analysis_type": "detection",
            "model": detector.model_type,
            "detections": [d.as_dict() for d in detections],
            "total_objects": len(detections),
        }
```

Стратегия отвечает только за анализ. Сохранение результата — задача сервиса:

```python
class AnalysisService:
    def analyze(self, image, strategy: AnalysisStrategy) -> dict:
        record = strategy.analyze(image)
        record_id = self._repository.save(record)
        return {"id": record_id, **record}

    def classify(self, image, model_type="mobilenet"): ...
    def detect(self, image, model_type="yolo11n", conf_threshold=0.25): ...
```

### Ответ на вопрос Занятия 4

> Что изменится, если завтра добавится «распознавание действий» (ЛР3)?

Добавится один новый класс, например:

```python
class ActionRecognitionStrategy(AnalysisStrategy):
    name = "action_recognition"

    def analyze(self, image):
        ...
```

`AnalysisService`, `classify_image()`, репозиторий и (в будущем) REST-контроллеры
останутся без изменений. Это принцип открытости/закрытости (OCP): система
открыта для расширения новыми стратегиями и закрыта для изменения существующего
кода.

## 6. Конвейер Занятия 4

```
classify_image(image, "mobilenet")
        │  @log_execution
        ▼
AnalysisService.classify()
        │  ClassificationStrategy("mobilenet")
        ▼
adapt_image(image) ──► ImageInput (адаптер: путь / ndarray / ImageInput)
        │
        ▼
ClassifierFactory.create("mobilenet") ──► Singleton: веса из ModelRegistry
        │
        ▼
classifier.predict(ImageInput)
        │
        ▼
ResultRepository.save(record) ──► {"id": ..., "analysis_type": ..., ...}
```

Использование:

```python
from app.core.classifier import classify_image, service, repository

classification = classify_image("data/samples/lesson02_demo.png")
detection = service.detect("data/samples/lesson02_demo.png")

repository.list_all()   # обе записи: classification и detection
```

## 7. Запуск и проверка

```powershell
uv sync
uv run python -m scripts.demo_lesson03
```

Фактический вывод (сокращён):

```
=== Занятия 3–4: практика паттернов ===

1. Repository — хранилище за интерфейсом
   Автоинкрементные id: 1, 2
   Запись #1: {'filename': 'bee_1.jpg', 'analysis_type': 'classification', 'id': 1}
   Всего записей: 2
   Несуществующий id -> None

2. Decorator @log_execution — замер create()
[ModelRegistry] Загрузка модели: demo-slow
[LOG] create выполнен за 0.2507 с
[LOG] create выполнен за 0.0000 с
   Первая загрузка: 250.7 мс (веса прочитаны)
   Повторная:       0.0 мс (из кэша Singleton)
   Ускорение:       16174x
   В реестре:       ['demo-slow']

3. Strategy + конвейер: классификация
[ModelRegistry] Загрузка модели: mobilenet
[LOG] create выполнен за 0.0000 с
[LOG] classify_image выполнен за 0.0093 с
   id=1, model=mobilenet, top-1=butterfly (42.41%)

4. Strategy + конвейер: детекция
[ModelRegistry] Загрузка модели: yolo11n
   id=2, model=yolo11n, объектов=3
      truck    conf=0.66 area=12288 bbox=[16.0, 132.0, 144.0, 228.0]
      bicycle  conf=0.55 area=12288 bbox=[176.0, 132.0, 304.0, 228.0]
      car      conf=0.32 area=12288 bbox=[16.0, 12.0, 144.0, 108.0]

5. Repository накопил результаты обоих режимов
   #1: classification ...\data\samples\lesson02_demo.png
   #2: detection      ...\data\samples\lesson02_demo.png
```

Числа времени на вашей машине будут другими — важен порядок величин.

## 8. Ограничения и следующий шаг

- `Detector` — детерминированная имитация: 2×2 сетка кандидатов вместо YOLO;
  реальный инференс ЛР2 (letterbox, NMS, confidence) появится позже.
- `_simulate()` классификатора всё ещё заменяет настоящие веса MobileNetV3 /
  ResNet50 из ЛР1.
- `InMemoryRepository` не потокобезопасен и не переживает перезапуск процесса.
- `AnalysisService` пока не кэширует результаты повторных запросов — это тема
  декоратора `@cache_result` на Занятии 5.
- Тесты появятся на Занятиях 8–9: сначала для паттернов, затем с фикстурами и
  параметризацией.

**Дальше:** Занятия 5–6 — декораторы `@cache_result`, `@validate_image`,
`@retry`, `@measure_latency`.
