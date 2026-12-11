# Веб-камера и видеофайлы

Документация к модулю `app/core/media.py`: получение кадра с веб-камеры и
покадровый анализ видео для задач классификации и детекции.

## 1. Идея

Конвейер анализа принимает изображение в виде RGB-массива `(H, W, 3)`
(через адаптеры). Поэтому и веб-камера, и видеофайл сводятся к одному
действию — получить numpy-кадр и передать его в `service.classify()`
или `service.detect()`.

```
веб-камера ─┐
            ├──► RGB-кадр (H, W, 3) ──► ClassificationStrategy / DetectionStrategy
видеофайл ──┘                              │
                                           ▼
                                   ResultRepository.save()
```

Для работы используется `opencv-python-headless`: пакет умеет захватывать
видео и читать файлы, но не открывает GUI-окна (удобно для серверов и CI).

## 2. Установка

Зависимость уже добавлена в проект:

```powershell
uv add opencv-python-headless
uv sync
```

## 3. Веб-камера

### CLI

```powershell
# классификация снимка
uv run python -m scripts.demo_webcam --task classify

# детекция объектов, другая камера, свой путь сохранения
uv run python -m scripts.demo_webcam --task detect --camera 0 --output data/uploads/snap.jpg
```

Параметры:

| Параметр | По умолчанию | Смысл |
|----------|--------------|-------|
| `--camera` | `0` | индекс камеры в системе |
| `--task` | `classify` | `classify` или `detect` |
| `--model` | `mobilenet` / `yolo11n` | имя модели |
| `--conf` | `0.25` | порог уверенности для детекции |
| `--output` | `data/uploads/webcam_snapshot.jpg` | куда сохранить снимок |

### Программно

```python
from app.core.classifier import service
from app.core.media import capture_webcam_frame

frame = capture_webcam_frame(0, output_path="data/uploads/snapshot.jpg")

print(service.classify(frame)["predictions"][:3])
print(service.detect(frame)["total_objects"])
```

`capture_webcam_frame()`:

- открывает `cv2.VideoCapture(camera_index)`;
- пропускает несколько кадров (`warmup_frames=5`), чтобы камера успела
  выставить экспозицию;
- возвращает **RGB**-кадр (OpenCV отдаёт BGR, выполняется конвертация);
- при `output_path` сохраняет снимок на диск (родительские папки создаются);
- при недоступной камере бросает `ValueError` с понятным сообщением.

## 4. Видеофайлы

Поддерживаются расширения: `.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`.

### CLI

```powershell
# без аргумента будет создан и проанализирован демо-ролик
uv run python -m scripts.demo_video

# свой файл, детекция, каждый 15-й кадр, не больше 10 кадров
uv run python -m scripts.demo_video video.mp4 --task detect --stride 15 --max-frames 10

# полный JSON результата
uv run python -m scripts.demo_video video.mp4 --task classify --json
```

Параметры:

| Параметр | По умолчанию | Смысл |
|----------|--------------|-------|
| `video` | демо-ролик | путь к видео |
| `--task` | `classify` | `classify` или `detect` |
| `--model` | `mobilenet` / `yolo11n` | имя модели |
| `--conf` | `0.25` | порог уверенности для детекции |
| `--stride` | `10` | анализировать каждый N-й кадр |
| `--max-frames` | `20` | максимум проанализированных кадров |
| `--json` | выключено | печать полного результата |

### Программно

```python
from app.core.media import analyze_video, get_video_info, iter_video_frames

info = get_video_info("data/samples/media_demo.mp4")
# {'frame_count': 40, 'fps': 10.0, 'width': 320, 'height': 240, 'duration_sec': 4.0, ...}

result = analyze_video(
    "data/samples/media_demo.mp4",
    task="detect",
    stride=10,
    max_frames=20,
)
print(result["summary"])

# Низкоуровневый доступ к кадрам
for index, timestamp, frame_rgb in iter_video_frames("video.mp4", stride=30):
    ...  # frame_rgb — numpy-массив (H, W, 3)
```

### Структура результата `analyze_video()`

```python
{
    "task": "detect",
    "video": {
        "path": "...",
        "frame_count": 40,
        "fps": 10.0,
        "width": 320,
        "height": 240,
        "duration_sec": 4.0,
    },
    "stride": 10,
    "max_frames": 20,
    "processed_frames": 3,
    "summary": {
        "frames": 3,
        "total_objects": 7,
        "average_objects_per_frame": 2.333,
        "class_distribution": {"bicycle": 2, "car": 2, "truck": 2, "person": 1},
    },
    "frames": [
        {
            "frame_index": 0,
            "timestamp_sec": 0.0,
            "id": 1,
            "analysis_type": "detection",
            "detections": [...],
            "total_objects": 2,
            ...
        },
        ...
    ],
}
```

Для `task="classify"` в `summary` будет `top1_distribution` —
распределение классов-лидеров по кадрам.

## 5. Фактический вывод демо

Классификация (`uv run python -m scripts.demo_video --max-frames 5 --stride 5`):

```
[ModelRegistry] Загрузка модели: mobilenet
...
[LOG] analyze_video выполнен за 0.0195 с
Видео: ...\data\samples\media_demo.mp4
  кадров: 40, fps: 10.0, 320x240, длительность: 4.0 с
Обработано кадров: 5 (stride=5, max_frames=5)
Режим: classify
Сводка: {'frames': 5, 'top1_distribution': {'butterfly': 2, 'ant': 1, 'ladybug': 1, 'moth': 1}}
  кадр    0 (t=0.00 с): ant (32.73%)
  кадр    5 (t=0.50 с): butterfly (25.66%)
  ...
```

Детекция (`--task detect --max-frames 3 --stride 10`):

```
Обработано кадров: 3 (stride=10, max_frames=3)
Режим: detect
Сводка: {'frames': 3, 'total_objects': 7, 'average_objects_per_frame': 2.333, ...}
  кадр    0 (t=0.00 с): объектов: 2
  кадр   10 (t=1.00 с): объектов: 3
  кадр   20 (t=2.00 с): объектов: 2
```

## 6. Важные детали

- **Цветовые пространства:** OpenCV читает BGR, наружу модуль отдаёт RGB.
  Конвертация выполняется в `iter_video_frames()` и `capture_webcam_frame()`,
  а `save_frame()` конвертирует RGB → BGR перед записью.
- **Шаг и лимит:** `stride` снижает нагрузку на длинных видео, `max_frames`
  ограничивает объём результатов в in-memory репозитории.
- **Валидация:** видео проверяется на существование и расширение; при ошибке
  бросается `ValueError` (CLI печатает сообщение и завершается с кодом 1).
- **Интеграция:** кадры проходят через те же адаптеры и стратегии, что и
  обычные изображения; отдельного кода анализа для видео нет.

## 7. Ограничения и следующий шаг

- трекинг объектов между кадрами не реализован (появится вместе с ЛР2/ЛР3);
- анализ последовательный; фоновая и параллельная обработка — Занятие 7;
- реальные модели YOLO/MobileNet ещё не подключены (сейчас — имитация);
- загрузка видео по HTTP (`UploadFile`) появится на Занятии 12 вместе с FastAPI;
- `opencv-python-headless` не умеет показывать окно с камерой — для превью
  нужен клиент (браузер) или установка `opencv-python` с GUI.
