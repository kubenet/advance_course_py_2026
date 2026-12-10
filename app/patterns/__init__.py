"""Паттерны проектирования, используемые в сервисе."""

from app.patterns.adapter import (
    ALLOWED_EXTENSIONS,
    FilePathAdapter,
    ImageInput,
    ImageInputAdapter,
    NumpyArrayAdapter,
    adapt_image,
    load_image_file,
)
from app.patterns.factory import (
    BaseClassifier,
    ClassifierFactory,
    MobileNetClassifier,
    ResNetClassifier,
)
from app.patterns.singleton import ModelRegistry

__all__ = [
    "ALLOWED_EXTENSIONS",
    "BaseClassifier",
    "ClassifierFactory",
    "FilePathAdapter",
    "ImageInput",
    "ImageInputAdapter",
    "MobileNetClassifier",
    "ModelRegistry",
    "NumpyArrayAdapter",
    "ResNetClassifier",
    "adapt_image",
    "load_image_file",
]
