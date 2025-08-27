"""EvaKit - Universal Model Evaluation Pipeline."""

from config import (
    EvalConfig,
    ModelMetadata,
    ModelType,
    PredictionType,
)
from validators import DataValidator

__version__ = "0.1.0"
__all__ = [
    "EvalConfig",
    "ModelMetadata", 
    "ModelType",
    "PredictionType",
    "DataValidator",
]