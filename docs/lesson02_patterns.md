# Занятие 2. Паттерны Singleton, Factory, Adapter

Документация к первому практическому заданию сквозного проекта
(см. [introduction.md](../introduction.md), раздел «Занятие 2»).

## 1. Цель занятия

Создать каркас модулей сервиса и применить первые паттерны проектирования:

- **Singleton** — модель классификации из ЛР1 загружается один раз;
- **Factory** — выбор модели (MobileNetV3 / ResNet50) по конфигурации;
- **Adapter** — единый интерфейс `predict()` принимает как путь к файлу,
  так и `numpy.ndarray` (задание студенту).

## 2. Что сделано

| Файл | Содержимое |
|------|-----------|
| `app/patterns/singleton.py` | `ModelRegistry` — реестр-одиночка с кэшем моделей |
| `app/patterns/factory.py` | `BaseClassifier`, `MobileNetClassifier`, `ResNetClassifier`, `ClassifierFactory` |
| `app/patterns/adapter.py` | `ImageInput`, `ImageInputAdapter`, `FilePathAdapter`, `NumpyArrayAdapter`, `adapt_image()` |
| `app/patterns/__init__.py` | Публичный интерфейс пакета паттернов |
| `scripts/demo_lesson02.py` | Скрипт-демонстрация: Singleton, Factory, Adapter и обработка ошибок |
| `pyproject.toml`, `uv.lock`, `.python-version` | Управление проектом и зависимостями через **uv** |
| `README.md` | Краткое описание проекта и быстрый старт |

## 3. Выполнение задания: Adapter

### Требование

> Реализовать паттерн Adapter, чтобы единый интерфейс `predict()` принимал
> как путь к файлу, так и `numpy.ndarray`.

### Решение

Входные данные нормализуются в неизменяемый объект `ImageInput`:

```python
@dataclass(frozen=True)
class ImageInput:
    array: np.ndarray   # пиксели RGB, форма (H, W, 3)
    source: str         # путь к файлу или "<ndarray>"
    origin: str         # "file" | "array"
```

Адаптеры реализуют общий интерфейс `ImageInputAdapter`:

| Адаптер | Вход | Что делает |
|---------|------|------------|
| `FilePathAdapter` | `str`, `pathlib.Path` | проверяет расширение и наличие файла, читает изображение через Pillow (RGB) |
| `NumpyArrayAdapter` | `np.ndarray` | проверяет форму `(H, W, 3)` и числовой dtype, передаёт массив как есть |
| `PreparedImageAdapter` | `ImageInput` | возвращает уже нормализованный вход без изменений (добавлен на Занятии 3) |

Функция `adapt_image(image)` перебирает адаптеры, вызывает первый подходящий
(`can_adapt`) и возвращает `ImageInput`. Если тип не поддержан — бросает
`TypeError` со списком доступных адаптеров.

Классификатор использует адаптер внутри единого метода:

```python
class BaseClassifier(ABC):
    def predict(self, image: Any, top_k: int = 5) -> list[dict[str, Any]]:
        if top_k < 1:
            raise ValueError("top_k должен быть >= 1")
        adapted = adapt_image(image)      # ← Adapter
        return self._predict(adapted, top_k)  # ← Template Method
```

Это одновременно **Adapter** (приведение входа к единому виду) и
**Template Method** (`predict()` фиксирует порядок шагов, `_predict()` —
точка расширения для подклассов). Поэтому в `MobileNetClassifier` и
`ResNetClassifier` нет ни одного `isinstance(...)`.

### Обработка ошибочных входов

| Вход | Результат |
|------|-----------|
| `.jpg/.jpeg/.png/.bmp`, файл существует | `ImageInput` |
| готовый `ImageInput` | возвращается без изменений |
| другое расширение | `ValueError: Формат '...' не поддерживается...` |
| файл не найден | `ValueError: Файл не найден: ...` |
| `ndarray` не формы `(H, W, 3)` | `ValueError: ожидается RGB-изображение формы (H, W, 3)...` |
| `ndarray` с нечисловым dtype | `ValueError: ожидается числовой массив...` |
| `int`, `list`, `bytes` и т. п. | `TypeError: Неподдерживаемый тип входа...` |

Расширение списка форматов — это правка одной константы
`ALLOWED_EXTENSIONS`; добавление нового источника (например, URL) — новый
адаптер без изменения классификаторов.

## 4. Singleton: `ModelRegistry`

```python
registry = ModelRegistry()
assert registry is ModelRegistry()   # один экземпляр на процесс
```

- Состояние (`_models`) создаётся в `__new__`, поэтому повторные вызовы
  `ModelRegistry()` не сбрасывают кэш.
- `load(name, loader_fn)` вызывает `loader_fn` только при первом обращении,
  затем возвращает закэшированный объект.
- `get`, `is_loaded`, `loaded_models`, `clear` — сервисные методы
  (последний нужен тестам и перезагрузке конфигурации).

Классификатор обращается к реестру в конструкторе:

```python
self._weights = ModelRegistry().load(self.model_type, self._load_weights)
```

Поэтому создание второго `MobileNetClassifier` не перезагружает веса.

## 5. Factory: `ClassifierFactory`

```python
classifier = ClassifierFactory.create("mobilenet")   # MobileNetV3
classifier = ClassifierFactory.create("RESNET")      # ResNet50, регистр не важен
ClassifierFactory.available()                        # ['mobilenet', 'resnet']
```

- Неизвестное имя → `ValueError` со списком доступных моделей.
- `register()` позволяет добавить модель без правки `create()` и кода
  обработчиков (принцип открытости/закрытости):

```python
class EfficientNetClassifier(BaseClassifier):
    model_type = "efficientnet"
    display_name = "EfficientNet-B0"
    labels = ("bee", "ant", "butterfly")

    def _predict(self, image: ImageInput, top_k: int):
        return self._simulate(image, top_k)

ClassifierFactory.register("efficientnet", EfficientNetClassifier)
ClassifierFactory.create("efficientnet")             # работает
```

## 6. Схема взаимодействия

```
Обработчик запроса
        │  ClassifierFactory.create("mobilenet")
        ▼
ClassifierFactory ──► MobileNetClassifier
        │                 │  веса: ModelRegistry().load(...)
        │                 ▼
        │            predict(image)
        │                 │
        │                 ├── adapt_image(image)
        │                 │     ├── FilePathAdapter   str/Path → Pillow → ndarray
        │                 │     └── NumpyArrayAdapter ndarray → проверка (H, W, 3)
        │                 │                 │
        │                 │                 ▼
        │                 │            ImageInput(array, source, origin)
        │                 │                 │
        │                 ▼                 ▼
        │            _predict(ImageInput) → _simulate() (заглушка до ЛР1)
        ▼
list[{"class": ..., "probability": ...}]
```

## 7. Запуск и проверка

Проект управляется через **uv**:

```powershell
uv sync
uv run python -m scripts.demo_lesson02
```

Ожидаемый вывод (фрагмент):

```
=== Занятие 2: паттерны Singleton, Factory, Adapter ===

1. Singleton — модель загружается один раз
[ModelRegistry] Загрузка модели: demo_model
   Загрузок модели: 1 (ожидается 1)
   Один и тот же объект реестра: True

2. Factory — создание классификаторов по имени
[ModelRegistry] Загрузка модели: mobilenet
[LOG] create выполнен за 0.0000 с
   mobilenet -> MobileNetV3
[ModelRegistry] Загрузка модели: resnet
[LOG] create выполнен за 0.0000 с
   resnet    -> ResNet50
[LOG] create выполнен за 0.0000 с
   Неизвестная модель -> ValueError: Неизвестная модель: efficientnet. Доступные: mobilenet, resnet

3. Adapter — единый predict() для пути и ndarray
[LOG] create выполнен за 0.0000 с
   Вход: путь (lesson02_demo.png)
      butterfly  42.41%
      ladybug    30.70%
      bee        16.64%
   Вход: ndarray (240, 320, 3)
      butterfly  42.41%
      ladybug    30.70%
      bee        16.64%
   Результаты совпадают: True
   Нет файла -> ValueError: Файл не найден: ...\missing.jpg
   Неподдерживаемый тип -> TypeError: Неподдерживаемый тип входа: int. Доступные адаптеры: PreparedImageAdapter, FilePathAdapter, NumpyArrayAdapter
```

> Строки `[LOG] create ...` появились на Занятии 3: фабрика обёрнута
> декоратором `@log_execution` (см.
> [lesson03_04_patterns_practice.md](lesson03_04_patterns_practice.md)).

Демо-картинка создаётся автоматически в `data/samples/lesson02_demo.png`.

## 8. Ответ на наводящий вопрос занятия

> В ЛР2 вы переключали `yolo11n.pt` ↔ дообученную модель. Какой паттерн
> позволит сделать это без изменения кода обработчика запросов?

**Factory** (в связке со Strategy): обработчик запрашивает у фабрики модель
по имени из конфигурации, а фабрика возвращает нужную реализацию с общим
интерфейсом. Код обработчика не знает о конкретных весах и не меняется при
переключении. Repository/Strategy появятся на Занятии 3.

## 9. Ограничения и следующий шаг

- `_simulate()` — детерминированная заглушка: вероятности зависят от суммы
  пикселей. Настоящий инференс MobileNetV3/ResNet50 (ЛР1) подключается
  на Занятии 4 переопределением `_predict()` и `_load_weights()`.
- `ModelRegistry` не потокобезопасен: блокировки появятся на Занятии 7
  вместе с фоновой обработкой.
- Результаты пока не сохраняются — на Занятии 3 добавляются
  `Repository` и декоратор `@log_execution`.
