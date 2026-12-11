"""Покадровый анализ видео: классификация или детекция.

Запуск из корня проекта:
    python -m scripts.demo_video                      # сгенерирует демо-видео
    python -m scripts.demo_video path/to/video.mp4 --task detect --stride 15
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.media import analyze_video  # noqa: E402
from scripts._cli import configure_stdout, print_json  # noqa: E402
from scripts.samples import ensure_demo_video  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Покадровый анализ видеофайла",
    )
    parser.add_argument(
        "video",
        nargs="?",
        type=Path,
        default=None,
        help="путь к видео (по умолчанию демо-ролик)",
    )
    parser.add_argument(
        "--task",
        choices=("classify", "detect"),
        default="classify",
        help="режим анализа (по умолчанию classify)",
    )
    parser.add_argument("--model", default=None, help="имя модели")
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="порог уверенности для детекции",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=10,
        help="анализировать каждый N-й кадр",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=20,
        help="максимум анализируемых кадров",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="вывести полный результат в JSON",
    )
    return parser.parse_args()


def main() -> int:
    configure_stdout()
    args = parse_args()

    video_path = args.video or ensure_demo_video()

    try:
        result = analyze_video(
            video_path,
            task=args.task,
            model_type=args.model,
            conf_threshold=args.conf,
            stride=args.stride,
            max_frames=args.max_frames,
        )
    except ValueError as exc:
        print(f"Ошибка: {exc}")
        return 1

    if args.json:
        print_json(result)
        return 0

    info = result["video"]
    print(f"Видео: {info['path']}")
    print(
        f"  кадров: {info['frame_count']}, fps: {info['fps']}, "
        f"{info['width']}x{info['height']}, "
        f"длительность: {info['duration_sec']} с"
    )
    print(
        f"Обработано кадров: {result['processed_frames']} "
        f"(stride={result['stride']}, max_frames={result['max_frames']})"
    )
    print(f"Режим: {result['task']}")
    print(f"Сводка: {result['summary']}")

    for frame in result["frames"][:5]:
        if result["task"] == "classify":
            predictions = frame["predictions"]
            top1 = predictions[0] if predictions else None
            detail = (
                f"{top1['class']} ({top1['probability']:.2%})"
                if top1
                else "нет предсказаний"
            )
        else:
            detail = f"объектов: {len(frame['detections'])}"
        print(
            f"  кадр {frame['frame_index']:>4} "
            f"(t={frame['timestamp_sec']:.2f} с): {detail}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
