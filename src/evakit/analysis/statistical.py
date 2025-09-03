"""Statistical comparison analysis for model evaluation.

This module provides comprehensive statistical tests for comparing two binary 
classification models, including:
- DeLong test for ROC AUC comparison
- McNemar test for binary prediction comparison
- Bootstrap confidence intervals for metric differences
- Calibration parameter comparison tests
- Net benefit comparison for decision curve analysis
"""

import logging
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.utils import resample
from numpy.linalg import LinAlgError

from ..config import StatisticalTestResult, EvaluationResults, CalibrationResults

logger = logging.getLogger(__name__)


class StatisticalComparisonAnalyzer:
    """Comprehensive statistical comparison between two binary classification models."""
    
    def __init__(self, alpha: float = 0.05, random_state: int = 42):
        """Initialize the statistical comparison analyzer.
        
        Args:
            alpha: Significance level for statistical tests (default: 0.05)
            random_state: Random seed for reproducible bootstrap sampling
        """
        self.alpha = alpha
        self.random_state = random_state
        self.rng = np.random.RandomState(random_state)
    
    def delong_test(
        self,
        y_true: np.ndarray,
        y_pred1: np.ndarray,
        y_pred2: np.ndarray
    ) -> StatisticalTestResult:
        """Perform DeLong test for comparing two ROC AUCs.
        
        The DeLong test (1988) provides a non-parametric approach to compare
        the areas under two correlated ROC curves derived from the same cases.
        
        Args:
            y_true: True binary labels (0, 1)
            y_pred1: Predicted probabilities from model 1
            y_pred2: Predicted probabilities from model 2
            
        Returns:
            StatisticalTestResult with DeLong test results
            
        References:
            DeLong, E. R., DeLong, D. M., & Clarke-Pearson, D. L. (1988).
            Comparing the areas under two or more correlated receiver operating 
            characteristic curves: a nonparametric approach. Biometrics, 44(3), 837-845.
        """
        try:
            # Calculate AUCs
            auc1 = roc_auc_score(y_true, y_pred1)
            auc2 = roc_auc_score(y_true, y_pred2)
            auc_diff = auc2 - auc1
            
            # Compute DeLong test statistic
            z_score, p_value, se_diff = self._delong_test_statistic(y_true, y_pred1, y_pred2)
            
            # Calculate confidence interval for AUC difference
            ci_lower = auc_diff - 1.96 * se_diff
            ci_upper = auc_diff + 1.96 * se_diff
            
            # Determine statistical significance
            is_significant = p_value < self.alpha
            
            # Generate interpretation
            direction = "higher" if auc_diff > 0 else "lower"
            if is_significant:
                interpretation = f"Model 2 has significantly {direction} ROC AUC than Model 1 (p={p_value:.4f})"
            else:
                interpretation = f"No significant difference in ROC AUC between models (p={p_value:.4f})"
            
            return StatisticalTestResult(
                test_name="DeLong Test for ROC AUC Comparison",
                test_statistic=z_score,
                p_value=p_value,
                effect_size=abs(auc_diff),
                confidence_interval={"lower": ci_lower, "upper": ci_upper},
                interpretation=interpretation,
                is_significant=is_significant
            )
            
        except Exception as e:
            logger.error(f"DeLong test failed: {e}")
            return StatisticalTestResult(
                test_name="DeLong Test for ROC AUC Comparison",
                interpretation=f"Test failed: {str(e)}",
                is_significant=False
            )
    
    def mcnemar_test(
        self,
        y_true: np.ndarray,
        y_pred1: np.ndarray,
        y_pred2: np.ndarray,
        threshold: float = 0.5
    ) -> StatisticalTestResult:
        """Perform McNemar test for comparing binary predictions.
        
        McNemar's test is used to determine if there are differences between
        paired binary outcomes. It's particularly useful for comparing the
        performance of two models on the same dataset.
        
        Args:
            y_true: True binary labels (0, 1)
            y_pred1: Predicted probabilities from model 1
            y_pred2: Predicted probabilities from model 2
            threshold: Threshold for converting probabilities to binary predictions
            
        Returns:
            StatisticalTestResult with McNemar test results
        """
        try:
            # Convert probabilities to binary predictions
            y_pred1_binary = (y_pred1 >= threshold).astype(int)
            y_pred2_binary = (y_pred2 >= threshold).astype(int)
            
            # Create contingency table for disagreements
            # Format: [[model1_wrong_model2_right, model1_right_model2_wrong]]
            model1_correct = (y_pred1_binary == y_true).astype(int)
            model2_correct = (y_pred2_binary == y_true).astype(int)
            
            # McNemar focuses on disagreements
            model1_wrong_model2_right = np.sum((model1_correct == 0) & (model2_correct == 1))
            model1_right_model2_wrong = np.sum((model1_correct == 1) & (model2_correct == 0))
            
            # Calculate McNemar statistic with continuity correction
            n_disagreements = model1_wrong_model2_right + model1_right_model2_wrong
            
            if n_disagreements == 0:
                # No disagreements - models perform identically
                return StatisticalTestResult(
                    test_name=f"McNemar Test (threshold={threshold})",
                    test_statistic=0.0,
                    p_value=1.0,
                    effect_size=0.0,
                    interpretation="Models have identical performance - no disagreements",
                    is_significant=False
                )
            
            # McNemar test statistic with continuity correction
            mcnemar_stat = (abs(model1_wrong_model2_right - model1_right_model2_wrong) - 1)**2 / n_disagreements
            p_value = 1 - stats.chi2.cdf(mcnemar_stat, df=1)
            
            # Calculate effect size (odds ratio)
            if model1_right_model2_wrong == 0:
                odds_ratio = float('inf') if model1_wrong_model2_right > 0 else 1.0
            else:
                odds_ratio = model1_wrong_model2_right / model1_right_model2_wrong
            
            # Determine significance
            is_significant = p_value < self.alpha
            
            # Generate interpretation
            model1_acc = np.mean(model1_correct)
            model2_acc = np.mean(model2_correct)
            
            if is_significant:
                better_model = "Model 2" if model2_acc > model1_acc else "Model 1"
                interpretation = f"{better_model} performs significantly better (p={p_value:.4f}, OR={odds_ratio:.2f})"
            else:
                interpretation = f"No significant difference in classification performance (p={p_value:.4f})"
            
            return StatisticalTestResult(
                test_name=f"McNemar Test (threshold={threshold})",
                test_statistic=mcnemar_stat,
                p_value=p_value,
                effect_size=abs(model2_acc - model1_acc),
                confidence_interval=None,  # Could add confidence interval for accuracy difference
                interpretation=interpretation,
                is_significant=is_significant
            )
            
        except Exception as e:
            logger.error(f"McNemar test failed: {e}")
            return StatisticalTestResult(
                test_name=f"McNemar Test (threshold={threshold})",
                interpretation=f"Test failed: {str(e)}",
                is_significant=False
            )
    
    def bootstrap_comparison_ci(
        self,
        y_true: np.ndarray,
        y_pred1: np.ndarray,
        y_pred2: np.ndarray,
        metric: str = "auc",
        n_bootstrap: int = 1000,
        confidence_level: float = 0.95
    ) -> StatisticalTestResult:
        """Calculate bootstrap confidence intervals for metric differences.
        
        Uses bootstrap resampling to estimate the distribution of metric
        differences between two models, providing robust confidence intervals.
        
        Args:
            y_true: True binary labels
            y_pred1: Predictions from model 1
            y_pred2: Predictions from model 2
            metric: Metric to compare ("auc", "brier", "accuracy")
            n_bootstrap: Number of bootstrap samples
            confidence_level: Confidence level for intervals (e.g., 0.95 for 95% CI)
            
        Returns:
            StatisticalTestResult with bootstrap confidence intervals
        """
        try:
            # Calculate observed metric difference
            observed_diff = self._calculate_metric_difference(y_true, y_pred1, y_pred2, metric)
            
            # Bootstrap sampling with fixed sample size
            bootstrap_diffs = []
            n_samples = len(y_true)
            # Use 20k samples per bootstrap iteration, or dataset size if smaller
            bootstrap_sample_size = min(20000, n_samples)
            
            for _ in range(n_bootstrap):
                # Resample with replacement using fixed sample size
                indices = self.rng.choice(n_samples, size=bootstrap_sample_size, replace=True)
                y_boot = y_true[indices]
                y_pred1_boot = y_pred1[indices]
                y_pred2_boot = y_pred2[indices]
                
                # Calculate metric difference for bootstrap sample
                try:
                    boot_diff = self._calculate_metric_difference(y_boot, y_pred1_boot, y_pred2_boot, metric)
                    bootstrap_diffs.append(boot_diff)
                except:
                    # Skip bootstrap samples that cause calculation errors
                    continue
            
            if len(bootstrap_diffs) < n_bootstrap * 0.8:  # Less than 80% successful
                raise ValueError(f"Too many failed bootstrap samples for {metric}")
            
            bootstrap_diffs = np.array(bootstrap_diffs)
            
            # Calculate confidence intervals
            alpha = 1 - confidence_level
            ci_lower = np.percentile(bootstrap_diffs, 100 * alpha / 2)
            ci_upper = np.percentile(bootstrap_diffs, 100 * (1 - alpha / 2))
            
            # Calculate p-value (proportion of bootstrap samples with opposite sign)
            if observed_diff == 0:
                p_value = 1.0
            else:
                opposite_sign_count = np.sum(np.sign(bootstrap_diffs) != np.sign(observed_diff))
                p_value = 2 * opposite_sign_count / len(bootstrap_diffs)  # Two-tailed test
                p_value = min(p_value, 1.0)  # Cap at 1.0
            
            # Determine significance
            is_significant = 0 not in [np.sign(ci_lower), np.sign(ci_upper)] and p_value < self.alpha
            
            # Generate interpretation
            direction = "higher" if observed_diff > 0 else "lower"
            metric_name = metric.upper() if metric == "auc" else metric.title()
            
            if is_significant:
                interpretation = f"Model 2 has significantly {direction} {metric_name} (bootstrap p={p_value:.4f})"
            else:
                interpretation = f"No significant difference in {metric_name} (bootstrap p={p_value:.4f})"
            
            return StatisticalTestResult(
                test_name=f"Bootstrap Test for {metric_name} Difference",
                test_statistic=None,  # Bootstrap doesn't have a single test statistic
                p_value=p_value,
                effect_size=abs(observed_diff),
                confidence_interval={"lower": ci_lower, "upper": ci_upper},
                interpretation=interpretation,
                is_significant=is_significant
            )
            
        except Exception as e:
            logger.error(f"Bootstrap comparison failed for {metric}: {e}")
            return StatisticalTestResult(
                test_name=f"Bootstrap Test for {metric.upper() if metric == 'auc' else metric.title()} Difference",
                interpretation=f"Test failed: {str(e)}",
                is_significant=False
            )
    
    def net_benefit_comparison(
        self,
        dc_results1: Dict[str, np.ndarray],
        dc_results2: Dict[str, np.ndarray]
    ) -> StatisticalTestResult:
        """Compare decision curve analysis results between two models.
        
        This method compares the net benefit curves of two models to determine
        if there are significant differences in clinical utility across the
        decision threshold range.
        
        Args:
            dc_results1: Decision curve results from model 1
                        Expected keys: 'thresholds', 'net_benefit' (pipeline format)
                        or 'thresholds', 'net_benefit_model' (test format)
            dc_results2: Decision curve results from model 2
                        Expected keys: 'thresholds', 'net_benefit' (pipeline format)
                        or 'thresholds', 'net_benefit_model' (test format)
                        
        Returns:
            StatisticalTestResult with net benefit comparison results
            
        References:
            Vickers, A. J., & Elkin, E. B. (2006). Decision curve analysis: 
            a novel method for evaluating prediction models. Medical Decision Making, 26(6), 565-574.
        """
        try:
            # Validate input data - support both formats (pipeline vs test format)
            required_keys_pipeline = {'thresholds', 'net_benefit'}
            required_keys_test = {'thresholds', 'net_benefit_model'}
            
            # Check if pipeline format (actual EvaKit output)
            if all(key in dc_results1 for key in required_keys_pipeline):
                nb1_key = 'net_benefit'
            elif all(key in dc_results1 for key in required_keys_test):
                nb1_key = 'net_benefit_model'
            else:
                raise ValueError(f"Model 1 decision curve missing required keys: {required_keys_pipeline} or {required_keys_test}")
            
            if all(key in dc_results2 for key in required_keys_pipeline):
                nb2_key = 'net_benefit'
            elif all(key in dc_results2 for key in required_keys_test):
                nb2_key = 'net_benefit_model'
            else:
                raise ValueError(f"Model 2 decision curve missing required keys: {required_keys_pipeline} or {required_keys_test}")
            
            # Extract net benefit data
            thresholds1 = dc_results1['thresholds']
            nb_model1 = dc_results1[nb1_key]
            thresholds2 = dc_results2['thresholds']
            nb_model2 = dc_results2[nb2_key]
            
            # Find common threshold range for fair comparison
            min_threshold = max(np.min(thresholds1), np.min(thresholds2))
            max_threshold = min(np.max(thresholds1), np.max(thresholds2))
            
            # Create a standardized threshold grid for comparison
            common_thresholds = np.linspace(max(min_threshold, 0.01), min(max_threshold, 0.99), 100)
            
            # Interpolate both models' net benefits on the common grid
            # Remove NaN values for interpolation
            valid1 = ~np.isnan(nb_model1)
            valid2 = ~np.isnan(nb_model2)
            
            if np.sum(valid1) < 3 or np.sum(valid2) < 3:
                raise ValueError("Insufficient valid net benefit data points for comparison")
            
            nb1_interp = np.interp(common_thresholds, thresholds1[valid1], nb_model1[valid1])
            nb2_interp = np.interp(common_thresholds, thresholds2[valid2], nb_model2[valid2])
            
            # Calculate integrated net benefit difference (area between curves)
            nb_differences = nb2_interp - nb1_interp
            integrated_difference = float(np.trapz(nb_differences, common_thresholds))
            
            # Calculate standardized net benefit difference (mean difference)
            mean_difference = float(np.mean(nb_differences))
            std_difference = float(np.std(nb_differences))
            
            # Simple significance test: is the mean difference substantially non-zero?
            # Using a threshold-based approach since formal statistical tests for 
            # decision curves are complex and not standardized
            abs_mean_diff = abs(mean_difference)
            threshold_for_significance = 0.01  # 1% net benefit difference threshold
            
            is_significant = abs_mean_diff > threshold_for_significance
            
            # Calculate the range where Model 2 is superior
            model2_superior_mask = nb_differences > 0
            if np.any(model2_superior_mask):
                superior_range_start = float(common_thresholds[model2_superior_mask][0])
                superior_range_end = float(common_thresholds[model2_superior_mask][-1])
            else:
                superior_range_start = 0.0
                superior_range_end = 0.0
            
            # Determine clinical significance based on magnitude
            if abs_mean_diff < 0.005:
                clinical_significance = "Negligible"
            elif abs_mean_diff < 0.01:
                clinical_significance = "Small" 
            elif abs_mean_diff < 0.02:
                clinical_significance = "Moderate"
            else:
                clinical_significance = "Large"
            
            # Generate interpretation
            direction = "higher" if mean_difference > 0 else "lower"
            if is_significant:
                interpretation = f"Model 2 has {clinical_significance.lower()} {direction} clinical utility (mean net benefit difference: {mean_difference:+.4f})"
                if superior_range_start > 0:
                    interpretation += f". Model 2 superior in threshold range: {superior_range_start:.3f}-{superior_range_end:.3f}"
            else:
                interpretation = f"No substantial difference in clinical utility (mean difference: {mean_difference:+.4f})"
            
            return StatisticalTestResult(
                test_name="Net Benefit Comparison (Clinical Threshold)",
                test_statistic=integrated_difference,
                p_value=None,  # Clinical threshold-based test, not formal statistical test
                effect_size=abs_mean_diff,
                confidence_interval={
                    "mean_difference": mean_difference,
                    "integrated_difference": integrated_difference,
                    "superior_range_start": superior_range_start,
                    "superior_range_end": superior_range_end
                },
                interpretation=interpretation,
                is_significant=is_significant
            )
            
        except Exception as e:
            logger.error(f"Net benefit comparison failed: {e}")
            return StatisticalTestResult(
                test_name="Net Benefit Comparison (Decision Curve Analysis)",
                interpretation=f"Test failed: {str(e)}",
                is_significant=False
            )
    
    def calibration_comparison_test(
        self,
        cal_results1: CalibrationResults,
        cal_results2: CalibrationResults
    ) -> StatisticalTestResult:
        """Compare calibration parameters between two models.
        
        Tests whether the calibration intercepts and slopes are significantly
        different between two models using their standard errors.
        
        Args:
            cal_results1: Calibration results from model 1
            cal_results2: Calibration results from model 2
            
        Returns:
            StatisticalTestResult for calibration comparison
        """
        try:
            # Extract calibration parameters
            intercept1 = cal_results1.calibration_intercept
            slope1 = cal_results1.calibration_slope
            intercept2 = cal_results2.calibration_intercept
            slope2 = cal_results2.calibration_slope
            
            # Calculate differences
            intercept_diff = intercept2 - intercept1
            slope_diff = slope2 - slope1
            
            # For this implementation, we'll use a simple approach
            # In practice, you might want to calculate proper standard errors
            # from the logistic regression that generated these parameters
            
            # Combine both parameters into a single test
            # Using a simple heuristic for "substantial difference"
            intercept_substantial = abs(intercept_diff) > 0.1  # Substantial if > 0.1
            slope_substantial = abs(slope_diff) > 0.2  # Substantial if > 0.2
            
            is_significant = intercept_substantial or slope_substantial
            
            # Calculate effect size as Euclidean distance in parameter space
            effect_size = np.sqrt(intercept_diff**2 + slope_diff**2)
            
            # Generate interpretation
            if is_significant:
                differences = []
                if intercept_substantial:
                    direction = "higher" if intercept_diff > 0 else "lower"
                    differences.append(f"Model 2 has {direction} calibration intercept ({intercept_diff:+.3f})")
                if slope_substantial:
                    direction = "steeper" if slope_diff > 0 else "flatter"
                    differences.append(f"Model 2 has {direction} calibration slope ({slope_diff:+.3f})")
                interpretation = "Substantial calibration differences: " + "; ".join(differences)
            else:
                interpretation = "No substantial differences in calibration parameters"
            
            return StatisticalTestResult(
                test_name="Calibration Parameter Comparison (Clinical Threshold)",
                test_statistic=effect_size,
                p_value=None,  # Clinical threshold-based test, not formal statistical test
                effect_size=effect_size,
                confidence_interval={
                    "intercept_diff": intercept_diff,
                    "slope_diff": slope_diff
                },
                interpretation=interpretation,
                is_significant=is_significant
            )
            
        except Exception as e:
            logger.error(f"Calibration comparison failed: {e}")
            return StatisticalTestResult(
                test_name="Calibration Parameter Comparison",
                interpretation=f"Test failed: {str(e)}",
                is_significant=False
            )
    
    def comprehensive_comparison(
        self,
        y_true: np.ndarray,
        y_pred1: np.ndarray,
        y_pred2: np.ndarray,
        results1: EvaluationResults,
        results2: EvaluationResults,
        include_bootstrap: bool = True,
        bootstrap_samples: int = 1000
    ) -> Dict[str, StatisticalTestResult]:
        """Perform comprehensive statistical comparison between two models.
        
        Args:
            y_true: True binary labels
            y_pred1: Predictions from model 1
            y_pred2: Predictions from model 2
            results1: Complete evaluation results from model 1
            results2: Complete evaluation results from model 2
            include_bootstrap: Whether to include bootstrap tests
            bootstrap_samples: Number of bootstrap samples
            
        Returns:
            Dictionary of statistical test results
        """
        statistical_tests = {}
        
        logger.info("Running comprehensive statistical comparison...")
        
        # DeLong test for ROC AUC
        logger.info("Running DeLong test for ROC AUC comparison...")
        statistical_tests['delong_test'] = self.delong_test(y_true, y_pred1, y_pred2)
        
        # McNemar test at optimal thresholds
        logger.info("Running McNemar test...")
        statistical_tests['mcnemar_test'] = self.mcnemar_test(y_true, y_pred1, y_pred2, threshold=0.5)
        
        # Bootstrap confidence intervals
        if include_bootstrap:
            logger.info("Running bootstrap confidence intervals...")
            statistical_tests['bootstrap_auc'] = self.bootstrap_comparison_ci(
                y_true, y_pred1, y_pred2, metric="auc", n_bootstrap=bootstrap_samples
            )
            statistical_tests['bootstrap_brier'] = self.bootstrap_comparison_ci(
                y_true, y_pred1, y_pred2, metric="brier", n_bootstrap=bootstrap_samples
            )
        
        # Calibration comparison
        logger.info("Running calibration comparison...")
        statistical_tests['calibration_comparison'] = self.calibration_comparison_test(
            results1.calibration, results2.calibration
        )
        
        # Net benefit comparison (decision curve analysis)
        logger.info("Running net benefit comparison...")
        statistical_tests['net_benefit_comparison'] = self.net_benefit_comparison(
            results1.decision_curve, results2.decision_curve
        )
        
        logger.info(f"Completed {len(statistical_tests)} statistical tests")
        return statistical_tests
    
    # Private helper methods
    
    def _delong_test_statistic(
        self,
        y_true: np.ndarray,
        y_pred1: np.ndarray,
        y_pred2: np.ndarray
    ) -> Tuple[float, float, float]:
        """Calculate DeLong test statistic.
        
        Implementation of the DeLong et al. (1988) algorithm for comparing
        correlated ROC curves.
        
        Returns:
            Tuple of (z_score, p_value, standard_error)
        """
        # Separate positive and negative samples
        pos_mask = y_true == 1
        neg_mask = y_true == 0
        
        y_pred1_pos = y_pred1[pos_mask]
        y_pred1_neg = y_pred1[neg_mask]
        y_pred2_pos = y_pred2[pos_mask]
        y_pred2_neg = y_pred2[neg_mask]
        
        n_pos = len(y_pred1_pos)
        n_neg = len(y_pred1_neg)
        
        if n_pos == 0 or n_neg == 0:
            raise ValueError("Need both positive and negative samples for DeLong test")
        
        # Calculate structural components for both models
        V1 = self._structural_components(y_pred1_pos, y_pred1_neg)
        V2 = self._structural_components(y_pred2_pos, y_pred2_neg)
        
        # Calculate difference in structural components
        V_diff = V1 - V2
        
        # Estimate variance of AUC difference
        S = np.cov(V_diff.T, ddof=1)
        
        # DeLong test statistic
        auc1 = roc_auc_score(y_true, y_pred1)
        auc2 = roc_auc_score(y_true, y_pred2)
        auc_diff = auc2 - auc1
        
        # Standard error of the difference with regularization for numerical stability
        try:
            # Check for potential numerical issues
            if S.shape == (2, 2):
                var_term = S[0, 0] / n_pos + S[1, 1] / n_neg
                # Add small regularization if variance is too small
                if var_term < 1e-16:
                    var_term = 1e-16
                se_diff = np.sqrt(var_term)
            else:
                # Fallback for edge cases
                se_diff = abs(auc_diff) / 1.96 if auc_diff != 0 else 1e-6
        except (LinAlgError, ValueError):
            # Handle singular covariance matrix
            logger.warning("DeLong test: Singular covariance matrix, using fallback SE")
            se_diff = abs(auc_diff) / 1.96 if auc_diff != 0 else 1e-6
        
        if se_diff == 0:
            # Perfect separation case
            z_score = 0.0
            p_value = 1.0
        else:
            z_score = auc_diff / se_diff
            p_value = 2 * (1 - stats.norm.cdf(abs(z_score)))  # Two-tailed test
        
        return z_score, p_value, se_diff
    
    def _structural_components(
        self,
        y_pred_pos: np.ndarray,
        y_pred_neg: np.ndarray
    ) -> np.ndarray:
        """Calculate structural components for DeLong test.
        
        Args:
            y_pred_pos: Predictions for positive samples
            y_pred_neg: Predictions for negative samples
            
        Returns:
            Structural components matrix
        """
        n_pos = len(y_pred_pos)
        n_neg = len(y_pred_neg)
        
        # Structural components
        V = np.zeros((n_pos + n_neg, 2))
        
        # For positive samples
        for i, pred_pos in enumerate(y_pred_pos):
            V[i, 0] = np.mean(y_pred_neg < pred_pos) + 0.5 * np.mean(y_pred_neg == pred_pos)
        
        # For negative samples  
        for j, pred_neg in enumerate(y_pred_neg):
            V[n_pos + j, 1] = np.mean(y_pred_pos > pred_neg) + 0.5 * np.mean(y_pred_pos == pred_neg)
        
        return V
    
    def _calculate_metric_difference(
        self,
        y_true: np.ndarray,
        y_pred1: np.ndarray,
        y_pred2: np.ndarray,
        metric: str
    ) -> float:
        """Calculate difference in specified metric between two models.
        
        Args:
            y_true: True labels
            y_pred1: Predictions from model 1
            y_pred2: Predictions from model 2
            metric: Metric name ("auc", "brier", "accuracy")
            
        Returns:
            Metric difference (model2 - model1)
        """
        if metric == "auc":
            return roc_auc_score(y_true, y_pred2) - roc_auc_score(y_true, y_pred1)
        elif metric == "brier":
            brier1 = np.mean((y_pred1 - y_true) ** 2)
            brier2 = np.mean((y_pred2 - y_true) ** 2)
            return brier2 - brier1
        elif metric == "accuracy":
            acc1 = np.mean((y_pred1 >= 0.5) == y_true)
            acc2 = np.mean((y_pred2 >= 0.5) == y_true)
            return acc2 - acc1
        else:
            raise ValueError(f"Unsupported metric: {metric}")
