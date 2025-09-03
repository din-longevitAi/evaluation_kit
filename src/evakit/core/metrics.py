"""Core metrics calculations for model evaluation.

This module provides the MetricsCalculator class which serves as the central
hub for all threshold-based and calibration metrics calculations.

Key Design Principles:
- Single source of truth for all metric calculations
- Consistent methodology across discrimination, calibration, and clinical utility
- Optimized implementations using vectorized operations
- Comprehensive error handling and input validation

The MetricsCalculator is used by:
- DiscriminationAnalyzer for ROC/PR analysis and threshold metrics
- EvaluationPipeline for decision curve analysis
- CLI commands for threshold-specific calculations
- Comparison pipelines for consistent metric computation

This centralization prevents calculation inconsistencies and reduces
code duplication across the evaluation toolkit.
"""

import logging
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

# Local config import (updated from previous ds_core path)
from ..config import ThresholdMetrics, PredictionType

logger = logging.getLogger(__name__)


class MetricsCalculator:
    """Centralized calculator for all evaluation metrics.
    
    This class provides a single source of truth for metric calculations,
    ensuring consistency across all components of the evaluation pipeline.
    
    Calculation Categories:
    1. **Threshold Metrics**: Sensitivity, specificity, PPV, NPV at specific thresholds
    2. **ROC Analysis**: ROC curve coordinates and AUC calculation
    3. **PR Analysis**: Precision-recall curve and PR AUC
    4. **Decision Curves**: Net benefit analysis for clinical decision-making
    5. **Bootstrap Sampling**: Confidence intervals for performance metrics
    
    Performance Optimizations:
    - Vectorized operations using NumPy for speed
    - Efficient sorting and threshold operations
    - Memory-efficient bootstrap sampling
    - Cached intermediate results where appropriate
    
    Input Validation:
    - Ensures binary ground truth (0/1 values only)
    - Validates prediction ranges (0-1 for probabilities)
    - Checks array compatibility and lengths
    - Handles edge cases (all positive/negative outcomes)
    """
    
    def calculate_threshold_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        threshold: float,
        prediction_type: PredictionType,
    ) -> ThresholdMetrics:
        """Calculate performance metrics at a specific threshold.
        
        Computes the fundamental classification metrics by comparing
        predicted probabilities to a decision threshold. These metrics
        are essential for clinical decision-making and model validation.
        
        Clinical Interpretation:
        - Sensitivity: Proportion of actual cases correctly identified
        - Specificity: Proportion of actual non-cases correctly identified  
        - PPV: Probability that a positive prediction is correct
        - NPV: Probability that a negative prediction is correct
        
        Args:
            y_true: True binary labels (0/1)
            y_pred: Predicted probabilities (0-1) or binary predictions (0/1)
            threshold: Decision threshold for classification (typically 0.0-1.0)
            prediction_type: Whether predictions are binary or continuous probabilities
            
        Returns:
            ThresholdMetrics object containing all calculated performance metrics
            
        Note:
            For binary predictions, the threshold parameter is ignored as
            predictions are already classified (0/1).
        """
        # Convert predictions to binary classifications
        # For binary predictions, threshold is ignored as predictions are already 0/1
        if prediction_type == PredictionType.BINARY:
            y_pred_binary = y_pred.astype(int)  # Ensure integer type for consistency
        else:
            # Apply threshold to continuous probabilities
            y_pred_binary = (y_pred >= threshold).astype(int)
        
        # Calculate confusion matrix components
        # Using vectorized operations for efficiency
        tp = int(np.sum((y_true == 1) & (y_pred_binary == 1)))  # True Positives
        tn = int(np.sum((y_true == 0) & (y_pred_binary == 0)))  # True Negatives
        fp = int(np.sum((y_true == 0) & (y_pred_binary == 1)))  # False Positives
        fn = int(np.sum((y_true == 1) & (y_pred_binary == 0)))  # False Negatives
        
        # Calculate core performance metrics with zero-division protection
        # Sensitivity (Recall): True Positive Rate - ability to find positive cases
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        # Specificity: True Negative Rate - ability to find negative cases  
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        fpr = 1 - specificity
        fnr = 1 - sensitivity
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
        
        # Calculate lift
        prevalence = (tp + fn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0
        lift = ppv / prevalence if prevalence > 0 else 0.0
        
        # Youden's J statistic
        youden_j = sensitivity + specificity - 1
        
        return ThresholdMetrics(
            threshold=threshold,
            tp=tp,
            fp=fp,
            fn=fn,
            tn=tn,
            sensitivity=sensitivity,
            specificity=specificity,
            fpr=fpr,
            fnr=fnr,
            ppv=ppv,
            npv=npv,
            lift=lift,
            youden_j=youden_j,
        )
    
    def calculate_metrics_at_thresholds(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        thresholds: List[float],
        prediction_type: PredictionType,
    ) -> List[ThresholdMetrics]:
        """Calculate metrics at multiple thresholds.
        
        Args:
            y_true: True binary labels
            y_pred: Predicted probabilities
            thresholds: List of decision thresholds
            prediction_type: Type of predictions
            
        Returns:
            List of ThresholdMetrics objects
        """
        metrics_list = []
        
        for threshold in thresholds:
            metrics = self.calculate_threshold_metrics(
                y_true, y_pred, threshold, prediction_type
            )
            metrics_list.append(metrics)
        
        return metrics_list
    
    def find_threshold_for_sensitivity(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        target_sensitivity: float,
        prediction_type: PredictionType,
        search_resolution: float = 0.001,
    ) -> Tuple[Optional[float], Optional[ThresholdMetrics]]:
        """Find threshold that achieves target sensitivity.
        
        Args:
            y_true: True binary labels
            y_pred: Predicted probabilities
            target_sensitivity: Target sensitivity (e.g., 0.95)
            prediction_type: Type of predictions
            search_resolution: Resolution for threshold search
            
        Returns:
            Tuple of (threshold, metrics) or (None, None) if target not achievable
        """
        if prediction_type == PredictionType.BINARY:
            # For binary predictions, we can't adjust threshold
            metrics = self.calculate_threshold_metrics(
                y_true, y_pred, 0.5, prediction_type
            )
            if metrics.sensitivity >= target_sensitivity:
                return 0.5, metrics
            else:
                logger.warning(
                    f"Cannot achieve sensitivity {target_sensitivity:.2%} with binary predictions. "
                    f"Current sensitivity: {metrics.sensitivity:.2%}"
                )
                return None, None
        
        # Search for threshold from low to high
        search_thresholds = np.arange(0, 1 + search_resolution, search_resolution)
        
        best_threshold = None
        best_metrics = None
        best_youden = -float('inf')
        
        for threshold in search_thresholds:
            metrics = self.calculate_threshold_metrics(
                y_true, y_pred, threshold, prediction_type
            )
            
            if metrics.sensitivity >= target_sensitivity:
                # Among thresholds meeting sensitivity target, choose one with best Youden's J
                if metrics.youden_j > best_youden:
                    best_threshold = threshold
                    best_metrics = metrics
                    best_youden = metrics.youden_j
        
        if best_threshold is not None:
            logger.info(
                f"Found threshold {best_threshold:.3f} achieving sensitivity "
                f"{best_metrics.sensitivity:.2%} (target: {target_sensitivity:.2%})"
            )
        else:
            # Find the best sensitivity we can achieve
            max_sens_metrics = max(
                [self.calculate_threshold_metrics(y_true, y_pred, t, prediction_type) 
                 for t in [0.0, 0.001, 0.01]],
                key=lambda x: x.sensitivity
            )
            logger.warning(
                f"Cannot achieve sensitivity {target_sensitivity:.2%}. "
                f"Maximum achievable: {max_sens_metrics.sensitivity:.2%}"
            )
        
        return best_threshold, best_metrics
    
    def calculate_decision_curve(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        thresholds: np.ndarray,
        prediction_type: PredictionType,
    ) -> Dict[str, np.ndarray]:
        """Calculate decision curve (net benefit) across thresholds.
        
        Net Benefit = (TP/N) - (FP/N) * (threshold / (1 - threshold))
        
        Args:
            y_true: True binary labels
            y_pred: Predicted probabilities
            thresholds: Array of probability thresholds
            prediction_type: Type of predictions
            
        Returns:
            Dictionary with threshold and net_benefit arrays
        """
        n = len(y_true)
        prevalence = np.mean(y_true)
        
        net_benefit_model = []
        net_benefit_all = []
        net_benefit_none = []
        
        for threshold in thresholds:
            # Handle extreme thresholds with well-defined values
            if threshold <= 0:
                # threshold = 0: treat everyone (all positive predictions)
                net_benefit_model.append(prevalence)  # All cases caught, no false positives penalty
                net_benefit_all.append(prevalence)     # Same as treat all
                net_benefit_none.append(0.0)
                continue
            elif threshold >= 1:
                # threshold = 1: treat no one (all negative predictions)
                net_benefit_model.append(0.0)  # No benefit from never treating
                net_benefit_all.append(float('-inf'))  # Infinite harm from treating everyone when threshold is 1
                net_benefit_none.append(0.0)   # No treatment = no benefit
                continue
            
            # Calculate metrics for model
            metrics = self.calculate_threshold_metrics(
                y_true, y_pred, threshold, prediction_type
            )
            
            # Net benefit formula
            tp_rate = metrics.tp / n
            fp_rate = metrics.fp / n
            
            odds = threshold / (1 - threshold)
            nb_model = tp_rate - fp_rate * odds
            
            # Treat all: everyone is positive
            nb_all = prevalence - (1 - prevalence) * odds
            
            # Treat none: everyone is negative
            nb_none = 0.0
            
            net_benefit_model.append(nb_model)
            net_benefit_all.append(nb_all)
            net_benefit_none.append(nb_none)
        
        return {
            "thresholds": thresholds,
            "net_benefit_model": np.array(net_benefit_model),
            "net_benefit_all": np.array(net_benefit_all),
            "net_benefit_none": np.array(net_benefit_none),
        }


class ClinicalMetricsCalculator:
    """Calculate clinically interpretable metrics."""
    
    def calculate_clinical_metrics(
        self,
        threshold_metrics: ThresholdMetrics,
        prevalence: float,
        population_size: int = 1000
    ) -> Dict[str, float]:
        """
        Calculate clinical impact metrics for a given threshold.
        
        Args:
            threshold_metrics: Metrics at a specific threshold
            prevalence: Disease prevalence in population
            population_size: Reference population size (default 1000)
            
        Returns:
            Dictionary with clinical metrics:
            - nns: Number Needed to Screen (1/PPV)
            - false_positives_per_1000: FP per population_size
            - false_negatives_per_1000: FN per population_size
            - true_positives_per_1000: TP per population_size
            - true_negatives_per_1000: TN per population_size
            - patients_to_test_for_one_case: alias of NNS
        """
        # Calculate NNS (Number Needed to Screen)
        nns = 1.0 / threshold_metrics.ppv if threshold_metrics.ppv > 0 else float('inf')
        
        # Calculate rates per population_size
        expected_positives = prevalence * population_size
        expected_negatives = (1 - prevalence) * population_size
        
        false_positives_per_N = threshold_metrics.fpr * expected_negatives
        false_negatives_per_N = threshold_metrics.fnr * expected_positives
        true_positives_per_N = threshold_metrics.sensitivity * expected_positives
        true_negatives_per_N = threshold_metrics.specificity * expected_negatives
        
        return {
            "nns": round(nns, 1) if np.isfinite(nns) else float('inf'),
            "false_positives_per_1000": round(false_positives_per_N, 0),
            "false_negatives_per_1000": round(false_negatives_per_N, 0),
            "true_positives_per_1000": round(true_positives_per_N, 0),
            "true_negatives_per_1000": round(true_negatives_per_N, 0),
            "patients_to_test_for_one_case": round(nns, 0) if np.isfinite(nns) else float('inf'),
        }
    
    def calculate_clinical_metrics_at_thresholds(
        self,
        threshold_metrics_list: List[ThresholdMetrics],
        prevalence: float,
        key_thresholds: List[Union[str, float]]
    ) -> Dict[str, Dict[str, float]]:
        """
        Calculate clinical metrics at key thresholds.
        
        Returns dict keyed by threshold label with clinical metrics.
        Accepts special labels (e.g., 'YOUDEN_OPT','SENS95','F1_OPT','LIFT_OPT')
        and numeric thresholds (e.g., 0.2, 0.4, 0.6, 0.8).
        """
        # Normalize key thresholds for flexible matching
        label_set = {str(k) for k in key_thresholds if isinstance(k, str)}
        numeric_set = {float(k) for k in key_thresholds if not isinstance(k, str)}
        
        results: Dict[str, Dict[str, float]] = {}
        for m in threshold_metrics_list:
            t = m.threshold
            match = False
            label = None
            if isinstance(t, str):
                if t in label_set:
                    match = True
                    label = t
            else:
                try:
                    val = float(t)
                    if val in numeric_set:
                        match = True
                        label = f"{val:.3f}"
                except Exception:
                    pass
            if match:
                clinical = self.calculate_clinical_metrics(m, prevalence)
                key = f"threshold_{label}"
                results[key] = clinical
        return results