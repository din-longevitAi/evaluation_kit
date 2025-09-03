"""EvaKit: Universal Model Evaluation Pipeline for Binary Classification."""

__version__ = "0.1.0"
__author__ = "EvaKit Team"

# Core functionality
from .core.pipeline import EvaluationPipeline
from .core.metrics import MetricsCalculator
from .analysis.comparison import ComparisonPipeline

# Main entry points
from .cli.main import main

__all__ = [
    "EvaluationPipeline",
    "MetricsCalculator", 
    "ComparisonPipeline",
    "main",
]
