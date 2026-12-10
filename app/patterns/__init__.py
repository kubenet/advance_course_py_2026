"""Паттерны проектирования, используемые в сервисе."""

from app.patterns.adapter import (
    ALLOWED_EXTENSIONS,
    FilePathAdapter,
    ImageInput,
    ImageInputAdapter,
    NumpyArrayAdapter,
    PreparedImageAdapter,
    adapt_image,
    load_image_file,
)
from app.patterns.decorators import log_execution
from app.patterns.factory import (
    BaseClassifier,
    ClassifierFactory,
    MobileNetClassifier,
    ResNetClassifier,
)
from app.patterns.repository import (
    InMemoryRepository,
    Record,
    ResultRepository,
)
from app.patterns.singleton import ModelRegistry
from app.patterns.strategy import (
    AnalysisStrategy,
    ClassificationStrategy,
    DetectionStrategy,
)

__all__ = [
    "ALLOWED_EXTENSIONS",
    "AnalysisStrategy",
    "BaseClassifier",
    "ClassificationStrategy",
    "ClassifierFactory",
    "DetectionStrategy",
    "FilePathAdapter",
    "ImageInput",
    "ImageInputAdapter",
    "InMemoryRepository",
    "MobileNetClassifier",
    "ModelRegistry",
    "NumpyArrayAdapter",
    "PreparedImageAdapter",
    "Record",
    "ResNetClassifier",
    "ResultRepository",
    "adapt_image",
    "load_image_file",
    "log_execution",
]
