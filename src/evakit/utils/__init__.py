"""
Utility modules for EvaKit.

This package contains utility modules for memory management, 
streaming processing, and other helper functions.
"""

from .memory import memory_efficient_processing, MemoryMonitor
from .streaming import StreamingMetricsCalculator

__all__ = ["memory_efficient_processing", "MemoryMonitor", "StreamingMetricsCalculator"]
