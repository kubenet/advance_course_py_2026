"""Снимок с веб-камеры и его классификация/детекция.

Запуск из корня проекта:
    python -m scripts.demo_webcam --task classify
    python -m scripts.demo_webcam --task detect --camera 0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.classifier import service  # noqa: E402
from app.core.media import capture_webcam_frame  # noqa: E402
from scripts._cli import configure_stdout, print_json  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Снимок с веб-камеры и анализ кадра",
    )
    parser.add_argument("--camera", type=int, default=0, help="индекс камеры")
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
        "--output",
        type=Path,
        default=ROOT / "data" / "uploads" / "webcam_snapshot.jpg",
        help="куда сохранить снимок",
    )
    return parser.parse_args()


def main() -> int:
    configure_stdout()
    args = parse_args()

    try:
        frame = capture_webcam_frame(args.camera, output_path=args.output)

        if args.task == "classify":
            result = service.classify(
                frame,
                model_type=args.model or "mobilenet",
            )
        else:
            result = service.detect(
                frame,
                model_type=args.model or "yolo11n",
                conf_threshold=args.conf,
            )
    except ValueError as exc:
        print(f"Ошибка: {exc}")
        return 1

    print_json(
        {
            "snapshot": str(args.output),
            "task": args.task,
            "result": result,
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
