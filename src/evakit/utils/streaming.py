"""Memory-efficient streaming algorithms for large dataset evaluation.

This module provides streaming implementations of core metrics calculations
that process data in chunks to avoid memory overflow on large datasets (500k+ samples).

Key Design Principles:
- Streaming/chunked processing to minimize memory footprint
- Mathematically equivalent results to in-memory algorithms
- Graceful fallback to standard algorithms for small datasets
- Progress monitoring and memory usage tracking
"""

import logging
from typing import Dict, List, Optional, Tuple, Union, Iterator
import numpy as np
import pandas as pd
from pathlib import Path

from .memory import MemoryMonitor, memory_efficient_processing, get_optimal_chunk_size
from ..config import PredictionType, ThresholdMetrics
from ..core.metrics import MetricsCalculator

logger = logging.getLogger(__name__)


class StreamingMetricsCalculator:
    """Memory-efficient streaming calculator for threshold-based metrics."""
    
    def __init__(self, chunk_size: Optional[int] = None):
        """Initialize streaming calculator.
        
        Args:
            chunk_size: Size of data chunks for processing. If None, automatically determined.
        """
        self.chunk_size = chunk_size
        self.base_calculator = MetricsCalculator()
    
    def _get_data_chunks(self, y_true: np.ndarray, y_pred: np.ndarray, chunk_size: int) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """Generate data chunks for processing."""
        n_samples = len(y_true)
        for start_idx in range(0, n_samples, chunk_size):
            end_idx = min(start_idx + chunk_size, n_samples)
            yield y_true[start_idx:end_idx], y_pred[start_idx:end_idx]
    
    def compute_confusion_by_threshold_streaming(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        thresholds: np.ndarray,
        prediction_type: PredictionType = PredictionType.CONTINUOUS
    ) -> pd.DataFrame:
        """Compute confusion matrices across thresholds using streaming processing.
        
        This replaces the memory-intensive _compute_confusion_by_threshold method
        with a streaming approach that processes data in chunks.
        
        Args:
            y_true: True binary labels
            y_pred: Predicted probabilities or binary predictions
            thresholds: Array of thresholds to evaluate
            prediction_type: Type of predictions
            
        Returns:
            DataFrame with confusion matrix metrics for each threshold
        """
        n_samples = len(y_true)
        n_thresholds = len(thresholds)
        
        # Determine processing strategy
        with memory_efficient_processing("Confusion Matrix Streaming") as monitor:
            # Auto-determine chunk size if not provided
            chunk_size = self.chunk_size or get_optimal_chunk_size(n_samples)
            logger.info(f"Processing {n_samples} samples across {n_thresholds} thresholds with chunk size {chunk_size}")
            
            # Initialize accumulators for confusion matrix components
            # Shape: (n_thresholds,) for each confusion matrix element
            tp_totals = np.zeros(n_thresholds, dtype=np.int64)
            fp_totals = np.zeros(n_thresholds, dtype=np.int64)
            fn_totals = np.zeros(n_thresholds, dtype=np.int64)
            tn_totals = np.zeros(n_thresholds, dtype=np.int64)
            
            # Process data in chunks
            chunk_count = 0
            for y_true_chunk, y_pred_chunk in self._get_data_chunks(y_true, y_pred, chunk_size):
                chunk_count += 1
                
                if chunk_count % 10 == 0:  # Log progress every 10 chunks
                    monitor.log_memory_usage(f"Processing chunk {chunk_count}")
                
                # For each threshold, compute confusion matrix for this chunk
                for i, threshold in enumerate(thresholds):
                    # Apply threshold to get binary predictions
                    if prediction_type == PredictionType.BINARY:
                        y_pred_binary = y_pred_chunk.astype(int)
                    else:
                        y_pred_binary = (y_pred_chunk >= threshold).astype(int)
                    
                    # Compute confusion matrix elements for this chunk
                    tp = np.sum((y_true_chunk == 1) & (y_pred_binary == 1))
                    fp = np.sum((y_true_chunk == 0) & (y_pred_binary == 1))
                    fn = np.sum((y_true_chunk == 1) & (y_pred_binary == 0))
                    tn = np.sum((y_true_chunk == 0) & (y_pred_binary == 0))
                    
                    # Accumulate totals
                    tp_totals[i] += tp
                    fp_totals[i] += fp
                    fn_totals[i] += fn
                    tn_totals[i] += tn
            
            # Convert accumulated totals to metrics
            results = []
            for i, threshold in enumerate(thresholds):
                tp = int(tp_totals[i])
                fp = int(fp_totals[i])
                fn = int(fn_totals[i])
                tn = int(tn_totals[i])
                
                # Calculate derived metrics with zero-division protection
                sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
                ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
                
                results.append({
                    'label': '',
                    'threshold': float(threshold),
                    'tp': tp,
                    'fp': fp,
                    'fn': fn,
                    'tn': tn,
                    'sensitivity': sensitivity,
                    'specificity': specificity,
                    'ppv': ppv,
                    'npv': npv,
                })
            
            logger.info(f"Completed streaming confusion matrix calculation for {n_thresholds} thresholds")
            return pd.DataFrame(results)
    
    def calculate_decision_curve_streaming(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        thresholds: np.ndarray,
        prediction_type: PredictionType
    ) -> Dict[str, np.ndarray]:
        """Calculate decision curve using streaming processing for large datasets.
        
        This replaces the memory-intensive decision curve calculation with
        a streaming approach that processes thresholds in batches.
        
        Args:
            y_true: True binary labels
            y_pred: Predicted probabilities
            thresholds: Array of probability thresholds
            prediction_type: Type of predictions
            
        Returns:
            Dictionary with threshold and net_benefit arrays
        """
        n_samples = len(y_true)
        n_thresholds = len(thresholds)
        prevalence = np.mean(y_true)
        
        with memory_efficient_processing("Decision Curve Streaming") as monitor:
            # Auto-determine chunk size for thresholds (not samples)
            threshold_chunk_size = min(20, n_thresholds)  # Process 20 thresholds at a time
            
            logger.info(f"Streaming decision curve for {n_samples} samples across {n_thresholds} thresholds")
            
            net_benefit_model = np.zeros(n_thresholds)
            net_benefit_all = np.zeros(n_thresholds)
            net_benefit_none = np.zeros(n_thresholds)
            
            # Process thresholds in chunks to limit memory usage
            for start_idx in range(0, n_thresholds, threshold_chunk_size):
                end_idx = min(start_idx + threshold_chunk_size, n_thresholds)
                threshold_chunk = thresholds[start_idx:end_idx]
                
                if start_idx % (threshold_chunk_size * 5) == 0:  # Log every 5 chunks
                    monitor.log_memory_usage(f"Processing thresholds {start_idx}-{end_idx}")
                
                for i, threshold in enumerate(threshold_chunk):
                    abs_idx = start_idx + i
                    
                    # Handle extreme thresholds
                    if threshold <= 0:
                        net_benefit_model[abs_idx] = prevalence
                        net_benefit_all[abs_idx] = prevalence
                        net_benefit_none[abs_idx] = 0.0
                        continue
                    elif threshold >= 1:
                        net_benefit_model[abs_idx] = 0.0
                        net_benefit_all[abs_idx] = float('-inf')
                        net_benefit_none[abs_idx] = 0.0
                        continue
                    
                    # Calculate metrics using streaming approach for this threshold
                    # Process data in chunks to avoid memory issues
                    data_chunk_size = get_optimal_chunk_size(n_samples)
                    tp_total = fp_total = 0
                    
                    for y_true_chunk, y_pred_chunk in self._get_data_chunks(y_true, y_pred, data_chunk_size):
                        if prediction_type == PredictionType.BINARY:
                            y_pred_binary = y_pred_chunk.astype(int)
                        else:
                            y_pred_binary = (y_pred_chunk >= threshold).astype(int)
                        
                        tp_total += np.sum((y_true_chunk == 1) & (y_pred_binary == 1))
                        fp_total += np.sum((y_true_chunk == 0) & (y_pred_binary == 1))
                    
                    # Calculate net benefit
                    tp_rate = tp_total / n_samples
                    fp_rate = fp_total / n_samples
                    
                    odds = threshold / (1 - threshold)
                    nb_model = tp_rate - fp_rate * odds
                    nb_all = prevalence - (1 - prevalence) * odds
                    nb_none = 0.0
                    
                    net_benefit_model[abs_idx] = nb_model
                    net_benefit_all[abs_idx] = nb_all
                    net_benefit_none[abs_idx] = nb_none
            
            logger.info(f"Completed streaming decision curve calculation")
            
            return {
                "thresholds": thresholds,
                "net_benefit_model": net_benefit_model,
                "net_benefit_all": net_benefit_all,
                "net_benefit_none": net_benefit_none,
            }


class AdaptiveVisualizationStrategy:
    """Dataset-size-aware visualization strategy with static fallback for large datasets."""
    
    def __init__(self, interactive_threshold: int = 100000):
        """Initialize visualization strategy.
        
        Args:
            interactive_threshold: Sample count above which to use static plots
        """
        self.interactive_threshold = interactive_threshold
    
    def should_use_static_plots(self, n_samples: int) -> bool:
        """Determine if static plots should be used based on dataset size."""
        return n_samples > self.interactive_threshold
    
    def get_plot_strategy(self, n_samples: int) -> str:
        """Get appropriate plotting strategy for dataset size."""
        if n_samples < 10000:
            return "full_interactive"  # Full Plotly interactive with all features
        elif n_samples < 50000:
            return "interactive"  # Interactive but with some sampling
        elif n_samples < self.interactive_threshold:
            return "limited_interactive"  # Interactive with reduced resolution
        else:
            return "static"  # Static plots with matplotlib/seaborn
    
    def get_threshold_resolution(self, n_samples: int, base_resolution: int = 101) -> int:
        """Get appropriate threshold resolution based on dataset size."""
        if n_samples < 50000:
            return base_resolution  # Full resolution
        elif n_samples < 200000:
            return max(51, base_resolution // 2)  # Half resolution
        elif n_samples < 500000:
            return max(26, base_resolution // 4)  # Quarter resolution
        else:
            return max(21, base_resolution // 5)  # Minimal resolution
    
    def get_plot_sample_size(self, n_samples: int) -> Optional[int]:
        """Get sample size for plotting (None means use all data)."""
        strategy = self.get_plot_strategy(n_samples)
        
        if strategy == "full_interactive":
            return None  # Use all data
        elif strategy == "interactive":
            return min(n_samples, 25000)  # Sample down to 25k
        elif strategy == "limited_interactive":
            return min(n_samples, 50000)  # Sample down to 50k
        else:  # static
            return min(n_samples, 10000)  # Much smaller sample for static plots


def should_use_streaming_processing(n_samples: int, memory_threshold_mb: float = 1000.0) -> bool:
    """Determine if streaming processing should be used based on dataset size and available memory."""
    # Always use streaming for very large datasets
    if n_samples > 200000:
        return True
    
    # Check available memory
    try:
        import psutil
        available_mb = psutil.virtual_memory().available / 1024**2
        
        # Rough estimate: each sample needs ~1KB for threshold processing
        estimated_memory_mb = n_samples * 101 * 1e-3  # 101 thresholds
        
        return estimated_memory_mb > min(available_mb * 0.3, memory_threshold_mb)
    except ImportError:
        # Fallback: use streaming for medium+ datasets if psutil not available
        return n_samples > 50000
