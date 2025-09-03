"""Discrimination metrics for model evaluation.

Implements comprehensive discrimination analysis per requirements:
- ROC AUC (0.5 random, ~0.7 usable, ~0.8+ strong)  
- PR AUC with prevalence baseline interpretation
- Threshold analysis at [0.10, 0.15, 0.20, 0.40, 0.60, 0.80]
- Optimal thresholds: Lift-optimal, F1-optimal, Youden's J max, PPV=0.95
- Sensitivity target threshold (THRESH_SENS95) with FNR ≤ 0.05
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score, roc_curve

from ..config import DiscriminationResults, ThresholdMetrics, PredictionType
from ..core.metrics import MetricsCalculator


def _downsample_curve(x: np.ndarray, y: np.ndarray, thresholds: np.ndarray = None, max_points: int = 10000) -> tuple:
    """Downsample curve points to max_points at equal intervals while preserving key points.
    
    Args:
        x: X-axis values (e.g., FPR, recall)
        y: Y-axis values (e.g., TPR, precision)  
        thresholds: Corresponding threshold values (optional)
        max_points: Maximum number of points to keep
        
    Returns:
        Tuple of downsampled (x, y, thresholds) arrays
    """
    if len(x) <= max_points:
        return x, y, thresholds
    
    # Convert to numpy arrays for consistent indexing
    x = np.asarray(x)
    y = np.asarray(y)
    if thresholds is not None:
        thresholds = np.asarray(thresholds)
    
    n_points = len(x)
    
    # Always keep first and last points
    indices = [0]
    
    # Add equally spaced points in between
    if max_points > 2:
        step = (n_points - 1) / (max_points - 1)
        for i in range(1, max_points - 1):
            idx = int(i * step)
            indices.append(idx)
    
    # Always keep last point
    indices.append(n_points - 1)
    
    # Remove duplicates and sort
    indices = sorted(set(indices))
    
    x_sampled = x[indices]
    y_sampled = y[indices]
    
    # Handle thresholds array which may be shorter (common with precision_recall_curve)
    if thresholds is not None:
        # Adjust indices for potentially shorter thresholds array
        threshold_indices = [min(idx, len(thresholds) - 1) for idx in indices]
        thresholds_sampled = thresholds[threshold_indices]
    else:
        thresholds_sampled = None
    
    return x_sampled, y_sampled, thresholds_sampled

logger = logging.getLogger(__name__)


class DiscriminationAnalyzer:
    """Analyzes model discrimination ability per exact requirements."""
    
    def __init__(self):
        """Initialize the analyzer with a metrics calculator."""
        self.metrics_calculator = MetricsCalculator()
    
    def analyze(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        prediction_type: PredictionType,
        thresholds: Optional[List[float]] = None,
        sensitivity_target: float = 0.95,
        bootstrap_enabled: bool = False,
        n_bootstraps: int = 1000,
        bootstrap_confidence: float = 0.95,
        bootstrap_seed: int = 42,
    ) -> Tuple[DiscriminationResults, List[ThresholdMetrics], Dict[str, Optional[float]]]:
        """Perform comprehensive discrimination analysis.
        
        Args:
            y_true: True binary labels (0/1)
            y_pred: Predicted probabilities or binary predictions
            prediction_type: Type of predictions (binary or continuous)
            thresholds: List of thresholds to evaluate (default: [0.10, 0.15, 0.20, 0.40, 0.60, 0.80])
            sensitivity_target: Target sensitivity for threshold selection (default: 0.95)
            
        Returns:
            Tuple of (DiscriminationResults, threshold_metrics_list, optimal_thresholds_dict)
        """
        logger.info("Starting comprehensive discrimination analysis")
        
        if thresholds is None:
            thresholds = [0.10, 0.15, 0.20, 0.40, 0.60, 0.80]
            
        # Dense grid for threshold optimization
        dense_thresholds = np.arange(0.001, 1.0, 0.001)
        
        # For binary predictions, handle limited threshold analysis
        if prediction_type == PredictionType.BINARY:
            logger.info("Binary predictions detected - limited threshold analysis available")
            roc_auc_score_val = self._calculate_binary_auc(y_true, y_pred)
            
            # Simple ROC curve for binary predictions
            fpr = np.array([0.0, 1 - np.mean(y_pred[y_true == 0]), 1.0])
            tpr = np.array([0.0, np.mean(y_pred[y_true == 1]), 1.0])
            roc_thresholds = np.array([1.0, 0.5, 0.0])
            
            # Simple PR curve for binary predictions
            precision = np.array([np.mean(y_true[y_pred == 1]) if (y_pred == 1).any() else 0, np.mean(y_true)])
            recall = np.array([np.mean(y_pred[y_true == 1]) if (y_true == 1).any() else 0, 1.0])
            pr_thresholds = np.array([0.5])
            pr_auc_score = float(np.mean(precision))
            
        else:
            # Calculate ROC curve and AUC
            fpr, tpr, roc_thresholds = roc_curve(y_true, y_pred)
            roc_auc_score_val = float(auc(fpr, tpr))
            
            # Calculate PR curve and AUC
            precision, recall, pr_thresholds = precision_recall_curve(y_true, y_pred)
            pr_auc_score = float(auc(recall, precision))
            
            # Downsample curves to reduce storage overhead while maintaining smoothness
            logger.info(f"Downsampling ROC curve from {len(fpr)} to max 10,000 points")
            fpr, tpr, roc_thresholds = _downsample_curve(fpr, tpr, roc_thresholds, max_points=10000)
            
            logger.info(f"Downsampling PR curve from {len(precision)} to max 10,000 points")
            recall, precision, pr_thresholds = _downsample_curve(recall, precision, pr_thresholds, max_points=10000)

            # Optional bootstrap CIs for ROC/PR
            if bootstrap_enabled and n_bootstraps > 0:
                try:
                    rng = np.random.RandomState(bootstrap_seed)
                    n = len(y_true)
                    # ROC: interpolate TPR at base fpr
                    tpr_samples = []
                    # PR: interpolate precision at base recall
                    prec_samples = []
                    # Precompute base arrays for interpolation (use downsampled curves)
                    base_fpr = np.asarray(fpr)
                    base_recall = np.asarray(recall)
                    # Ensure monotonic increasing for recall for interpolation
                    order_recall = np.argsort(base_recall)
                    base_recall_sorted = base_recall[order_recall]
                    # Use 20k samples per bootstrap iteration, or dataset size if smaller
                    bootstrap_sample_size = min(20000, n)
                    for _ in range(int(n_bootstraps)):
                        idx = rng.randint(0, n, size=bootstrap_sample_size)
                        yt = y_true[idx]
                        yp = y_pred[idx]
                        # ROC for sample
                        fpr_i, tpr_i, _ = roc_curve(yt, yp)
                        # Interp TPR at base_fpr
                        tpr_interp = np.interp(base_fpr, fpr_i, tpr_i, left=tpr_i[0], right=tpr_i[-1])
                        tpr_samples.append(tpr_interp)
                        # PR for sample
                        prec_i, rec_i, _ = precision_recall_curve(yt, yp)
                        # Sort recall for interpolation
                        order_i = np.argsort(rec_i)
                        rec_i_sorted = rec_i[order_i]
                        prec_i_sorted = prec_i[order_i]
                        # Interp on sorted base recall to ensure monotonic domain
                        prec_interp_sorted = np.interp(base_recall_sorted, rec_i_sorted, prec_i_sorted, left=prec_i_sorted[0], right=prec_i_sorted[-1])
                        # Unsort to original base recall order
                        prec_interp = np.empty_like(prec_interp_sorted)
                        prec_interp[order_recall] = prec_interp_sorted
                        prec_samples.append(prec_interp)
                    if tpr_samples:
                        arr = np.vstack(tpr_samples)
                        # CRITICAL FIX: alpha is the confidence level, not the significance level
                        confidence = float(bootstrap_confidence)  # e.g., 0.95
                        significance = 1.0 - confidence  # e.g., 0.05
                        lo_q = (significance / 2.0) * 100.0  # e.g., 2.5%
                        hi_q = (1.0 - significance / 2.0) * 100.0  # e.g., 97.5%
                        tpr_lower = np.percentile(arr, lo_q, axis=0)
                        tpr_upper = np.percentile(arr, hi_q, axis=0)
                    else:
                        tpr_lower = None
                        tpr_upper = None
                    if prec_samples:
                        arrp = np.vstack(prec_samples)
                        # CRITICAL FIX: alpha is the confidence level, not the significance level
                        confidence = float(bootstrap_confidence)  # e.g., 0.95
                        significance = 1.0 - confidence  # e.g., 0.05
                        lo_q = (significance / 2.0) * 100.0  # e.g., 2.5%
                        hi_q = (1.0 - significance / 2.0) * 100.0  # e.g., 97.5%
                        precision_lower = np.percentile(arrp, lo_q, axis=0)
                        precision_upper = np.percentile(arrp, hi_q, axis=0)
                    else:
                        precision_lower = None
                        precision_upper = None
                except Exception as e:
                    logger.warning(f"Bootstrap CI computation failed: {e}")
                    tpr_lower = tpr_upper = precision_lower = precision_upper = None
            else:
                tpr_lower = tpr_upper = precision_lower = precision_upper = None
        
        logger.info(f"Discrimination metrics: ROC-AUC={roc_auc_score_val:.4f}, PR-AUC={pr_auc_score:.4f}")
        
        # Find optimal thresholds
        optimal_thresholds = self._find_optimal_thresholds(
            y_true, y_pred, dense_thresholds, sensitivity_target, prediction_type
        )
        
        # Calculate threshold metrics for specified thresholds
        threshold_metrics = self.metrics_calculator.calculate_metrics_at_thresholds(
            y_true, y_pred, thresholds, prediction_type
        )
        
        # Add optimal threshold metrics
        optimal_threshold_metrics = self._calculate_optimal_threshold_metrics(
            y_true, y_pred, optimal_thresholds, prediction_type
        )
        
        logger.info(f"Discrimination complete: ROC-AUC={roc_auc_score_val:.4f}, PR-AUC={pr_auc_score:.4f}")
        logger.info(f"Optimal thresholds found: {list(optimal_thresholds.keys())}")
        
        # Store curves for plotting
        roc_curve_data = {
            "fpr": fpr,
            "tpr": tpr,
            "thresholds": roc_thresholds,
            **({"tpr_lower": tpr_lower, "tpr_upper": tpr_upper} if 'tpr_lower' in locals() and tpr_lower is not None else {}),
        }
        
        pr_curve_data = {
            "precision": precision,
            "recall": recall,
            "thresholds": pr_thresholds,
            **({"precision_lower": precision_lower, "precision_upper": precision_upper} if 'precision_lower' in locals() and precision_lower is not None else {}),
        }
        
        discrimination_results = DiscriminationResults(
            roc_auc=roc_auc_score_val,
            pr_auc=pr_auc_score,
            roc_curve=roc_curve_data,
            pr_curve=pr_curve_data,
        )
        
        # Combine regular and optimal threshold metrics
        all_threshold_metrics = threshold_metrics + optimal_threshold_metrics
        
        return discrimination_results, all_threshold_metrics, optimal_thresholds
    
    def _calculate_binary_auc(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate AUC for binary predictions.
        
        For binary predictions, AUC represents the probability that a randomly chosen
        positive instance is ranked higher than a randomly chosen negative instance.
        This is calculated using the standard ROC AUC formula even for binary predictions.
        """
        try:
            # Use sklearn's standard AUC calculation even for binary predictions
            # This handles edge cases correctly and uses the proper AUC definition
            return float(roc_auc_score(y_true, y_pred))
        except ValueError as e:
            # Handle edge cases (e.g., all same class)
            logger.warning(f"Binary AUC calculation failed: {e}")
            
            # If only one class present, AUC is undefined (return 0.5)
            if len(np.unique(y_true)) < 2:
                logger.warning("Only one class present in labels, returning AUC = 0.5")
                return 0.5
            
            # Fallback: calculate manually using proper AUC definition
            # AUC is the probability that a randomly chosen positive instance
            # has a higher score than a randomly chosen negative instance
            # For binary predictions, we use the Wilcoxon-Mann-Whitney U statistic
            
            # Get positive and negative instances
            pos_scores = y_pred[y_true == 1]
            neg_scores = y_pred[y_true == 0]
            
            if len(pos_scores) == 0 or len(neg_scores) == 0:
                logger.warning("Cannot calculate AUC: missing positive or negative class")
                return 0.5
            
            # Calculate AUC using the definition: P(score_pos > score_neg)
            # For binary predictions (0/1), this becomes the fraction of 
            # positive predictions among true positives
            n_pos = len(pos_scores)
            n_neg = len(neg_scores)
            
            # Count concordant pairs (pos_score > neg_score)
            concordant = 0
            tied = 0
            for pos_score in pos_scores:
                for neg_score in neg_scores:
                    if pos_score > neg_score:
                        concordant += 1
                    elif pos_score == neg_score:
                        tied += 1
            
            # AUC = (concordant + 0.5 * tied) / (n_pos * n_neg)
            auc_score = (concordant + 0.5 * tied) / (n_pos * n_neg)
            return float(auc_score)
    
    def _find_optimal_thresholds(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        thresholds: np.ndarray,
        sensitivity_target: float,
        prediction_type: PredictionType
    ) -> Dict[str, Optional[float]]:
        """Find optimal thresholds for different criteria.
        
        Returns:
            Dictionary with optimal thresholds for:
            - lift_optimal: Maximum lift threshold
            - f1_optimal: Maximum F1 score threshold  
            - youden_optimal: Maximum Youden's J threshold
            - ppv_95: Threshold achieving PPV = 0.95
            - sens_95: Threshold achieving Sensitivity ≥ 0.95 (THRESH_SENS95)
        """
        if prediction_type == PredictionType.BINARY:
            logger.warning("Optimal threshold search limited for binary predictions")
            return {
                'lift_optimal': 0.5,
                'f1_optimal': 0.5,
                'youden_optimal': 0.5,
                'ppv_95': None,
                'sens_95': None  # Will be determined in loop below
            }
        
        prevalence = float(np.mean(y_true))
        
        best_lift = -1
        best_f1 = -1
        best_youden = -1
        best_sens_95_youden = -1
        
        lift_optimal = None
        f1_optimal = None
        youden_optimal = None
        ppv_95 = None
        sens_95 = None
        
        for threshold in thresholds:
            # Use consolidated metrics calculator
            metrics = self.metrics_calculator.calculate_threshold_metrics(
                y_true, y_pred, threshold, prediction_type
            )
            
            # Skip if no positive predictions
            if metrics.tp + metrics.fp == 0:
                continue
            
            # Extract metrics for optimization
            sensitivity = metrics.sensitivity
            specificity = metrics.specificity
            ppv = metrics.ppv
            lift = metrics.lift
            youden_j = metrics.youden_j
            
            # F1 score calculation
            precision = ppv
            recall = sensitivity
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
            
            # Check for optimal thresholds
            if lift > best_lift:
                best_lift = lift
                lift_optimal = threshold
                
            if f1 > best_f1:
                best_f1 = f1
                f1_optimal = threshold
                
            if youden_j > best_youden:
                best_youden = youden_j
                youden_optimal = threshold
            
            # PPV = 0.95 threshold (find closest)
            if ppv_95 is None:
                if ppv >= 0.94:  # Allow small tolerance
                    ppv_95 = threshold
            else:
                # Compare current PPV to stored PPV_95 threshold
                current_ppv_metrics = self.metrics_calculator.calculate_threshold_metrics(
                    y_true, y_pred, ppv_95, prediction_type
                )
                if ppv >= 0.94 and abs(ppv - 0.95) < abs(current_ppv_metrics.ppv - 0.95):
                    ppv_95 = threshold
            
            # Sensitivity ≥ 0.95 threshold (minimal threshold with max Youden's J)
            if sensitivity >= sensitivity_target:
                if sens_95 is None or youden_j > best_sens_95_youden:
                    best_sens_95_youden = youden_j
                    sens_95 = threshold
        
        # Log results
        if sens_95 is None:
            logger.warning(f"Target sensitivity {sensitivity_target:.2f} not achievable")
            # Find best achievable sensitivity
            best_sensitivity = 0.0
            for threshold in thresholds:
                metrics = self.metrics_calculator.calculate_threshold_metrics(
                    y_true, y_pred, threshold, prediction_type
                )
                best_sensitivity = max(best_sensitivity, metrics.sensitivity)
            logger.warning(f"Best achievable sensitivity: {best_sensitivity:.3f}")
        
        if ppv_95 is None:
            logger.warning("PPV = 0.95 threshold not achievable")
        
        return {
            'lift_optimal': lift_optimal,
            'f1_optimal': f1_optimal, 
            'youden_optimal': youden_optimal,
            'ppv_95': ppv_95,
            'sens_95': sens_95
        }
    
    
    def _calculate_optimal_threshold_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        optimal_thresholds: Dict[str, Optional[float]],
        prediction_type: PredictionType
    ) -> List[ThresholdMetrics]:
        """Calculate metrics at optimal thresholds with special labels."""
        optimal_metrics = []
        
        # Map threshold names to labels for output
        threshold_labels = {
            'lift_optimal': 'LIFT_OPT',
            'f1_optimal': 'F1_OPT', 
            'youden_optimal': 'YOUDEN_OPT',
            'ppv_95': 'PPV95',
            'sens_95': 'SENS95'  # This is THRESH_SENS95 from requirements
        }
        
        for name, threshold in optimal_thresholds.items():
            if threshold is not None:
                metrics = [self.metrics_calculator.calculate_threshold_metrics(
                    y_true, y_pred, threshold, prediction_type
                )]
                if metrics:
                    # Update the threshold label for identification
                    metric = metrics[0]
                    metric.threshold = threshold_labels.get(name, name)
                    optimal_metrics.append(metric)
        
        return optimal_metrics