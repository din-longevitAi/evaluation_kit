import pandas as pd
import numpy as np
import logging
import psutil
import gc
from typing import Optional, Tuple, Any
from contextlib import contextmanager

logger = logging.getLogger(__name__)

def optimize_memory_usage(df: pd.DataFrame, deep: bool = True) -> pd.DataFrame:
    """
    Iterate through all columns of a DataFrame and modify the data types
    to reduce memory usage.
    """
    start_mem = df.memory_usage(deep=deep).sum() / 1024**2
    logger.info(f"Initial memory usage: {start_mem:.2f} MB")

    for col in df.columns:
        col_type = df[col].dtype

        if col_type != object and not pd.api.types.is_categorical_dtype(col_type):
            c_min = df[col].min()
            c_max = df[col].max()
            if str(col_type)[:3] == 'int':
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
                elif c_min > np.iinfo(np.int64).min and c_max < np.iinfo(np.int64).max:
                    df[col] = df[col].astype(np.int64)
            else:
                if c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
                else:
                    df[col] = df[col].astype(np.float64)
        elif col_type == 'object':
            num_unique_values = len(df[col].unique())
            num_total_values = len(df[col])
            if num_unique_values / num_total_values < 0.5:
                df[col] = df[col].astype('category')

    end_mem = df.memory_usage(deep=deep).sum() / 1024**2
    logger.info(f"Final memory usage: {end_mem:.2f} MB")
    if start_mem > 0:
        logger.info(f"Reduced by {(start_mem - end_mem) / start_mem * 100:.1f}%")

    return df


class MemoryMonitor:
    """Memory monitoring and management utilities for large dataset processing."""
    
    def __init__(self, threshold_mb: float = 1000.0):
        """Initialize memory monitor with warning threshold."""
        self.threshold_mb = threshold_mb
        self.process = psutil.Process()
    
    def get_memory_usage(self) -> Tuple[float, float]:
        """Get current memory usage in MB (RSS, Virtual)."""
        memory_info = self.process.memory_info()
        return memory_info.rss / 1024**2, memory_info.vms / 1024**2
    
    def check_memory_threshold(self) -> bool:
        """Check if memory usage exceeds threshold."""
        rss_mb, _ = self.get_memory_usage()
        return rss_mb > self.threshold_mb
    
    def log_memory_usage(self, context: str = "") -> None:
        """Log current memory usage with context."""
        rss_mb, vms_mb = self.get_memory_usage()
        context_str = f" ({context})" if context else ""
        logger.info(f"Memory usage{context_str}: RSS={rss_mb:.1f}MB, VMS={vms_mb:.1f}MB")
    
    def force_gc(self) -> None:
        """Force garbage collection and log memory freed."""
        rss_before, _ = self.get_memory_usage()
        gc.collect()
        rss_after, _ = self.get_memory_usage()
        freed_mb = rss_before - rss_after
        if freed_mb > 1.0:
            logger.info(f"Garbage collection freed {freed_mb:.1f}MB")


@contextmanager
def memory_efficient_processing(context: str = "", threshold_mb: float = 1000.0):
    """Context manager for memory-efficient processing with automatic cleanup."""
    monitor = MemoryMonitor(threshold_mb)
    monitor.log_memory_usage(f"Start {context}")
    
    try:
        yield monitor
    finally:
        monitor.force_gc()
        monitor.log_memory_usage(f"End {context}")


def determine_dataset_size_strategy(n_samples: int) -> str:
    """Determine processing strategy based on dataset size."""
    if n_samples < 10000:
        return "small"  # Full interactive processing
    elif n_samples < 100000:
        return "medium"  # Some optimizations
    elif n_samples < 500000:
        return "large"  # Memory-efficient algorithms
    else:
        return "xlarge"  # Extreme memory optimization


def get_optimal_chunk_size(n_samples: int, available_memory_mb: float = None) -> int:
    """Calculate optimal chunk size for streaming processing."""
    if available_memory_mb is None:
        available_memory_mb = psutil.virtual_memory().available / 1024**2
    
    # Rough heuristic: use 10% of available memory per chunk
    # Assuming ~100 bytes per sample for processing overhead
    max_chunk_from_memory = int(available_memory_mb * 0.1 * 1024**2 / 100)
    
    # Size-based defaults
    if n_samples < 50000:
        return min(n_samples, 10000)
    elif n_samples < 200000:
        return min(max_chunk_from_memory, 20000)
    else:
        return min(max_chunk_from_memory, 50000)
