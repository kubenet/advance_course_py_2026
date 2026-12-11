"""Работа с веб-камерой и видеофайлами.

Модуль даёт единый способ получать кадры из двух источников:
- веб-камера (снимок одного кадра);
- видеофайл (последовательность кадров с шагом/лимитом).

Кадры возвращаются как RGB-массивы ``numpy.ndarray`` формы (H, W, 3),
поэтому их можно напрямую передавать в ``classify_image()`` / ``service.detect()``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np

from app.patterns.decorators import log_execution

VIDEO_EXTENSIONS = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm"})


@dataclass(frozen=True)
class FrameResult:
    """Результат анализа одного кадра видео."""

    frame_index: int
    timestamp_sec: float
    result: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "frame_index": self.frame_index,
            "timestamp_sec": round(self.timestamp_sec, 3),
            **self.result,
        }


def _open_capture(source: str | int) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"Не удалось открыть источник видео: {source}")
    return capture


def _read_rgb_frame(capture: cv2.VideoCapture, source: str | int) -> np.ndarray:
    ok, frame_bgr = capture.read()
    if not ok or frame_bgr is None:
        raise ValueError(f"Не удалось прочитать кадр из источника: {source}")
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)


def capture_webcam_frame(
    camera_index: int = 0,
    output_path: str | Path | None = None,
    warmup_frames: int = 5,
) -> np.ndarray:
    """Сделать снимок с веб-камеры и вернуть RGB-кадр.

    Args:
        camera_index: индекс камеры в системе (обычно 0).
        output_path: если указан, кадр сохраняется на диск как изображение.
        warmup_frames: сколько кадров пропустить, чтобы камера успела
            выставить экспозицию/баланс белого.
    """
    if camera_index < 0:
        raise ValueError("camera_index должен быть >= 0")
    if warmup_frames < 0:
        raise ValueError("warmup_frames должен быть >= 0")

    capture = _open_capture(camera_index)
    try:
        for _ in range(warmup_frames):
            ok, _ = capture.read()
            if not ok:
                break
        frame = _read_rgb_frame(capture, camera_index)
    finally:
        capture.release()

    if output_path is not None:
        save_frame(frame, output_path)

    return frame


def save_frame(frame: np.ndarray, output_path: str | Path) -> Path:
    """Сохранить RGB-кадр на диск."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError(f"Не удалось сохранить изображение: {path}")
    return path


def validate_video_path(video_path: str | Path) -> Path:
    """Проверить, что видеофайл существует и имеет поддерживаемое расширение."""
    path = Path(video_path)
    if path.suffix.lower() not in VIDEO_EXTENSIONS:
        allowed = ", ".join(sorted(VIDEO_EXTENSIONS))
        suffix = path.suffix or "<без расширения>"
        raise ValueError(
            f"Формат видео '{suffix}' не поддерживается. Разрешены: {allowed}"
        )
    if not path.is_file():
        raise ValueError(f"Видеофайл не найден: {path}")
    return path


def iter_video_frames(
    video_path: str | Path,
    *,
    stride: int = 1,
    max_frames: int | None = None,
) -> Iterator[tuple[int, float, np.ndarray]]:
    """Итерировать кадры видео как ``(index, timestamp_sec, rgb_frame)``.

    Args:
        video_path: путь к видео.
        stride: брать каждый N-й кадр (1 = каждый кадр).
        max_frames: ограничение числа возвращаемых кадров.
    """
    if stride < 1:
        raise ValueError("stride должен быть >= 1")
    if max_frames is not None and max_frames < 1:
        raise ValueError("max_frames должен быть >= 1")

    path = validate_video_path(video_path)
    capture = _open_capture(str(path))
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_index = 0
        yielded = 0

        while True:
            ok, frame_bgr = capture.read()
            if not ok or frame_bgr is None:
                break

            if frame_index % stride == 0:
                timestamp = frame_index / fps if fps > 0 else 0.0
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                yield frame_index, timestamp, frame_rgb
                yielded += 1
                if max_frames is not None and yielded >= max_frames:
                    break

            frame_index += 1
    finally:
        capture.release()


def get_video_info(video_path: str | Path) -> dict[str, Any]:
    """Вернуть базовую информацию о видеофайле."""
    path = validate_video_path(video_path)
    capture = _open_capture(str(path))
    try:
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration = frame_count / fps if fps > 0 else 0.0
        return {
            "path": str(path),
            "frame_count": frame_count,
            "fps": round(fps, 3),
            "width": width,
            "height": height,
            "duration_sec": round(duration, 3),
        }
    finally:
        capture.release()


@log_execution
def analyze_video(
    video_path: str | Path,
    *,
    task: str = "classify",
    model_type: str | None = None,
    conf_threshold: float = 0.25,
    stride: int = 10,
    max_frames: int | None = 20,
) -> dict[str, Any]:
    """Проанализировать видео покадрово для классификации или детекции.

    Args:
        video_path: путь к локальному видеофайлу.
        task: ``"classify"`` или ``"detect"``.
        model_type: имя модели; по умолчанию mobilenet/yolo11n.
        conf_threshold: порог уверенности для детекции.
        stride: анализировать каждый N-й кадр.
        max_frames: максимум кадров для анализа.
    """
    from app.core.classifier import service

    normalized_task = task.strip().lower()
    if normalized_task not in {"classify", "detect"}:
        raise ValueError("task должен быть 'classify' или 'detect'")

    info = get_video_info(video_path)
    frame_results: list[dict[str, Any]] = []

    for frame_index, timestamp, frame in iter_video_frames(
        video_path,
        stride=stride,
        max_frames=max_frames,
    ):
        if normalized_task == "classify":
            result = service.classify(
                frame,
                model_type=model_type or "mobilenet",
            )
        else:
            result = service.detect(
                frame,
                model_type=model_type or "yolo11n",
                conf_threshold=conf_threshold,
            )

        frame_results.append(
            FrameResult(
                frame_index=frame_index,
                timestamp_sec=timestamp,
                result=result,
            ).as_dict()
        )

    summary = _summarize_video_results(normalized_task, frame_results)
    return {
        "task": normalized_task,
        "video": info,
        "stride": stride,
        "max_frames": max_frames,
        "processed_frames": len(frame_results),
        "summary": summary,
        "frames": frame_results,
    }


def _summarize_video_results(
    task: str,
    frame_results: list[dict[str, Any]],
) -> dict[str, Any]:
    if not frame_results:
        return {"frames": 0}

    if task == "classify":
        top1_counts: dict[str, int] = {}
        for frame in frame_results:
            predictions = frame.get("predictions") or []
            if not predictions:
                continue
            top_class = predictions[0]["class"]
            top1_counts[top_class] = top1_counts.get(top_class, 0) + 1
        return {
            "frames": len(frame_results),
            "top1_distribution": dict(
                sorted(top1_counts.items(), key=lambda item: (-item[1], item[0]))
            ),
        }

    total_objects = 0
    class_counts: dict[str, int] = {}
    for frame in frame_results:
        detections = frame.get("detections") or []
        total_objects += len(detections)
        for detection in detections:
            name = detection["class_name"]
            class_counts[name] = class_counts.get(name, 0) + 1

    return {
        "frames": len(frame_results),
        "total_objects": total_objects,
        "average_objects_per_frame": round(total_objects / len(frame_results), 3),
        "class_distribution": dict(
            sorted(class_counts.items(), key=lambda item: (-item[1], item[0]))
        ),
    }
