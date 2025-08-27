"""Tests for comparison visualization module."""

import pytest
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock
import numpy as np
import pandas as pd

from comparison_visualization import (
    plot_roc_comparison, plot_pr_comparison, plot_decision_curve_comparison,
    create_performance_difference_heatmap, create_threshold_performance_matrix,
    create_statistical_tests_display
)
from config import (
    EvaluationResults, DiscriminationResults, CalibrationResults, 
    ModelMetadata, ModelType, DataValidationResult, PredictionType,
    ThresholdMetrics, StatisticalTestResult, PerformanceDifference
)


class TestComparisonVisualization:
    """Test comparison visualization functions."""
    
    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for test outputs."""
        temp_dir = Path(tempfile.mkdtemp())
        yield temp_dir
        shutil.rmtree(temp_dir)
    
    @pytest.fixture
    def mock_results(self):
        """Create mock evaluation results for testing."""
        def create_mock_results(name: str, roc_auc: float, pr_auc: float, prevalence: float = 0.2):
            # Create discrimination results
            discrimination = Mock(spec=DiscriminationResults)
            discrimination.roc_auc = roc_auc
            discrimination.pr_auc = pr_auc
            
            # Create ROC curve data
            fpr = np.linspace(0, 1, 101)
            tpr = np.power(fpr, 0.8) * roc_auc + fpr * (1 - roc_auc)  # Simulated ROC
            discrimination.roc_curve = {
                "fpr": fpr,
                "tpr": tpr,
                "thresholds": np.linspace(1, 0, 101)
            }
            
            # Create PR curve data
            recall = np.linspace(0, 1, 101)
            precision = prevalence + (1 - prevalence) * np.power(recall, 2) * pr_auc
            discrimination.pr_curve = {
                "recall": recall,
                "precision": precision,
                "thresholds": np.linspace(1, 0, 101)
            }
            
            # Create calibration results
            calibration = Mock(spec=CalibrationResults)
            calibration.brier_score = 0.15
            calibration.calibration_intercept = 0.1
            calibration.calibration_slope = 0.9
            
            # Create model metadata
            metadata = ModelMetadata(name=name, model_type=ModelType.RANDOM_FOREST)
            
            # Create validation result
            validation = DataValidationResult(
                is_valid=True,
                n_samples=1000,
                n_events=int(1000 * prevalence),
                n_non_events=int(1000 * (1 - prevalence)),
                prevalence=prevalence,
                prediction_type=PredictionType.CONTINUOUS,
                has_model_column=False
            )
            
            # Create threshold metrics
            threshold_metrics = [
                ThresholdMetrics(
                    threshold=0.5, tp=80, fp=100, fn=20, tn=800,
                    sensitivity=0.8, specificity=0.89, fpr=0.11, fnr=0.2,
                    ppv=0.44, npv=0.98, lift=2.2, youden_j=0.69
                ),
                ThresholdMetrics(
                    threshold=0.3, tp=90, fp=150, fn=10, tn=750,
                    sensitivity=0.9, specificity=0.83, fpr=0.17, fnr=0.1,
                    ppv=0.375, npv=0.987, lift=1.875, youden_j=0.73
                )
            ]
            
            # Create decision curve data
            thresholds = np.linspace(0.01, 0.99, 100)
            net_benefit = 0.1 * np.sin(thresholds * np.pi) - thresholds * 0.05
            treat_all = prevalence - (1 - prevalence) * thresholds / (1 - thresholds)
            decision_curve = {
                'thresholds': thresholds,
                'net_benefit': net_benefit,
                'treat_all': treat_all,
                'treat_none': np.zeros_like(thresholds)
            }
            
            # Create evaluation results
            results = EvaluationResults(
                metadata=metadata,
                validation=validation,
                discrimination=discrimination,
                calibration=calibration,
                threshold_metrics=threshold_metrics,
                sensitivity_threshold=0.3,
                decision_curve=decision_curve
            )
            
            return results
        
        model1 = create_mock_results("Random Forest", 0.75, 0.45, 0.2)
        model2 = create_mock_results("XGBoost", 0.82, 0.52, 0.2)
        
        return model1, model2
    
    @pytest.fixture
    def mock_statistical_tests(self):
        """Create mock statistical test results."""
        return {
            'delong_test': StatisticalTestResult(
                test_name="DeLong Test for ROC AUC Comparison",
                test_statistic=2.34,
                p_value=0.019,
                effect_size=0.07,
                confidence_interval={"lower": 0.01, "upper": 0.13},
                interpretation="Model 2 has significantly higher ROC AUC",
                is_significant=True
            ),
            'bootstrap_auc': StatisticalTestResult(
                test_name="Bootstrap Test for AUC Difference",
                test_statistic=None,
                p_value=0.023,
                effect_size=0.07,
                confidence_interval={"lower": 0.02, "upper": 0.12},
                interpretation="Model 2 has significantly higher AUC",
                is_significant=True
            ),
            'mcnemar_test': StatisticalTestResult(
                test_name="McNemar Test (threshold=0.5)",
                test_statistic=5.67,
                p_value=0.017,
                effect_size=0.05,
                confidence_interval=None,
                interpretation="Model 2 performs significantly better",
                is_significant=True
            ),
            'net_benefit_comparison': StatisticalTestResult(
                test_name="Net Benefit Comparison (Decision Curve Analysis)",
                test_statistic=0.025,
                p_value=None,
                effect_size=0.025,
                confidence_interval={
                    "mean_difference": 0.025,
                    "superior_range_start": 0.2,
                    "superior_range_end": 0.7
                },
                interpretation="Model 2 has moderate higher clinical utility",
                is_significant=True
            )
        }
    
    @pytest.fixture
    def mock_performance_differences(self):
        """Create mock performance differences."""
        return {
            'roc_auc': PerformanceDifference(
                metric_name='ROC AUC',
                model1_value=0.75,
                model2_value=0.82,
                absolute_difference=0.07,
                clinical_significance="Moderate improvement"
            ),
            'pr_auc': PerformanceDifference(
                metric_name='PR AUC',
                model1_value=0.45,
                model2_value=0.52,
                absolute_difference=0.07,
                clinical_significance="Meaningful gain"
            ),
            'brier_score': PerformanceDifference(
                metric_name='Brier Score',
                model1_value=0.18,
                model2_value=0.15,
                absolute_difference=-0.03,
                clinical_significance="Better calibration"
            )
        }
    
    def test_plot_roc_comparison(self, mock_results, mock_statistical_tests, temp_dir):
        """Test ROC comparison plot generation."""
        model1, model2 = mock_results
        delong_test = mock_statistical_tests['delong_test']
        
        # Test basic functionality
        path = plot_roc_comparison(
            model1, model2, delong_test, temp_dir, save_png=False
        )
        
        assert path.exists()
        assert path.name == "roc_comparison.html"
        assert path.parent == temp_dir
        
        # Verify file has content
        content = path.read_text()
        assert "Random Forest" in content
        assert "XGBoost" in content
        assert "ROC Comparison" in content
        assert "AUC=" in content
    
    def test_plot_roc_comparison_no_statistical_test(self, mock_results, temp_dir):
        """Test ROC comparison without statistical test."""
        model1, model2 = mock_results
        
        path = plot_roc_comparison(
            model1, model2, None, temp_dir, save_png=False
        )
        
        assert path.exists()
        content = path.read_text()
        assert "ROC Comparison" in content
    
    def test_plot_pr_comparison(self, mock_results, mock_statistical_tests, temp_dir):
        """Test PR comparison plot generation."""
        model1, model2 = mock_results
        bootstrap_test = mock_statistical_tests['bootstrap_auc']
        
        path = plot_pr_comparison(
            model1, model2, bootstrap_test, temp_dir, save_png=False
        )
        
        assert path.exists()
        assert path.name == "pr_comparison.html"
        
        content = path.read_text()
        assert "PR Comparison" in content
        assert "Baseline" in content
        assert str(model1.validation.prevalence) in content
    
    def test_plot_decision_curve_comparison(self, mock_results, mock_statistical_tests, temp_dir):
        """Test decision curve comparison plot generation."""
        model1, model2 = mock_results
        nb_test = mock_statistical_tests['net_benefit_comparison']
        
        path = plot_decision_curve_comparison(
            model1, model2, nb_test, temp_dir, save_png=False
        )
        
        assert path.exists()
        assert path.name == "decision_curve_comparison.html"
        
        content = path.read_text()
        assert "Decision Curve Comparison" in content
        assert "Treat All" in content
        assert "Treat None" in content
    
    def test_plot_decision_curve_comparison_with_superior_range(self, mock_results, mock_statistical_tests, temp_dir):
        """Test decision curve comparison with superior range annotation."""
        model1, model2 = mock_results
        nb_test = mock_statistical_tests['net_benefit_comparison']
        
        # Ensure the test result has superior range data
        assert 'superior_range_start' in nb_test.confidence_interval
        assert nb_test.confidence_interval['superior_range_start'] > 0
        
        path = plot_decision_curve_comparison(
            model1, model2, nb_test, temp_dir, save_png=False
        )
        
        assert path.exists()
        content = path.read_text()
        assert "Superior" in content
    
    def test_create_performance_difference_heatmap(self, mock_performance_differences, mock_statistical_tests, temp_dir):
        """Test performance difference heatmap creation."""
        path = create_performance_difference_heatmap(
            mock_performance_differences, mock_statistical_tests, temp_dir, save_png=False
        )
        
        assert path.exists()
        assert path.name == "performance_difference_heatmap.html"
        
        content = path.read_text()
        assert "Performance Comparison Matrix" in content
        assert "Model 1 Values" in content
        assert "Model 2 Values" in content
        assert "Differences" in content
    
    def test_create_threshold_performance_matrix(self, mock_results, temp_dir):
        """Test threshold performance matrix creation."""
        model1, model2 = mock_results
        key_thresholds = [0.3, 0.5]
        
        path = create_threshold_performance_matrix(
            model1, model2, key_thresholds, temp_dir, save_png=False
        )
        
        assert path.exists()
        assert path.name == "threshold_performance_matrix.html"
        
        content = path.read_text()
        assert "Threshold Performance Matrix" in content
        assert "Sensitivity" in content
        assert "Specificity" in content
        assert "0.30" in content
        assert "0.50" in content
    
    def test_create_statistical_tests_display(self, mock_statistical_tests, temp_dir):
        """Test statistical tests display creation."""
        path = create_statistical_tests_display(
            mock_statistical_tests, temp_dir, save_png=False
        )
        
        assert path.exists()
        assert path.name == "statistical_tests_display.html"
        
        content = path.read_text()
        assert "Statistical Significance Tests Results" in content
        assert "DeLong" in content
        assert "McNemar" in content
        assert "Bootstrap" in content
    
    def test_statistical_tests_display_formatting(self, mock_statistical_tests, temp_dir):
        """Test that statistical test names are properly formatted."""
        path = create_statistical_tests_display(
            mock_statistical_tests, temp_dir, save_png=False
        )
        
        content = path.read_text()
        # Check that the content contains formatted test names (they'll be in the Plotly data)
        assert "DeLong" in content or "Delong" in content
        assert "McNemar" in content or "Mcnemar" in content
        assert "Bootstrap" in content
    
    def test_error_handling_empty_data(self, temp_dir):
        """Test error handling with empty or invalid data."""
        # Test with minimal mock data that might cause issues
        minimal_results1 = Mock(spec=EvaluationResults)
        minimal_results1.metadata = ModelMetadata(name="Model1", model_type=ModelType.OTHER)
        minimal_results1.discrimination = Mock()
        minimal_results1.discrimination.roc_auc = 0.5
        minimal_results1.discrimination.pr_auc = 0.2
        minimal_results1.discrimination.roc_curve = {"fpr": [0, 1], "tpr": [0, 1]}
        minimal_results1.discrimination.pr_curve = {"recall": [0, 1], "precision": [0.2, 0.2]}
        minimal_results1.validation = Mock()
        minimal_results1.validation.prevalence = 0.2
        minimal_results1.decision_curve = {"thresholds": [0, 1], "net_benefit": [0, 0], "treat_all": [0.2, 0]}
        
        minimal_results2 = Mock(spec=EvaluationResults)
        minimal_results2.metadata = ModelMetadata(name="Model2", model_type=ModelType.OTHER)
        minimal_results2.discrimination = Mock()
        minimal_results2.discrimination.roc_auc = 0.6
        minimal_results2.discrimination.pr_auc = 0.25
        minimal_results2.discrimination.roc_curve = {"fpr": [0, 1], "tpr": [0, 1]}
        minimal_results2.discrimination.pr_curve = {"recall": [0, 1], "precision": [0.2, 0.2]}
        minimal_results2.validation = Mock()
        minimal_results2.validation.prevalence = 0.2
        minimal_results2.decision_curve = {"thresholds": [0, 1], "net_benefit": [0, 0], "treat_all": [0.2, 0]}
        
        # Should not raise errors
        roc_path = plot_roc_comparison(minimal_results1, minimal_results2, None, temp_dir, save_png=False)
        pr_path = plot_pr_comparison(minimal_results1, minimal_results2, None, temp_dir, save_png=False)
        dc_path = plot_decision_curve_comparison(minimal_results1, minimal_results2, None, temp_dir, save_png=False)
        
        assert roc_path.exists()
        assert pr_path.exists()
        assert dc_path.exists()
    
    def test_plot_with_confidence_intervals(self, mock_results, temp_dir):
        """Test plotting with bootstrap confidence intervals."""
        model1, model2 = mock_results
        
        # Add confidence intervals to ROC curves
        model1.discrimination.roc_curve["tpr_lower"] = model1.discrimination.roc_curve["tpr"] * 0.9
        model1.discrimination.roc_curve["tpr_upper"] = model1.discrimination.roc_curve["tpr"] * 1.1
        model2.discrimination.roc_curve["tpr_lower"] = model2.discrimination.roc_curve["tpr"] * 0.85
        model2.discrimination.roc_curve["tpr_upper"] = model2.discrimination.roc_curve["tpr"] * 1.15
        
        # Add confidence intervals to PR curves
        model1.discrimination.pr_curve["precision_lower"] = model1.discrimination.pr_curve["precision"] * 0.9
        model1.discrimination.pr_curve["precision_upper"] = model1.discrimination.pr_curve["precision"] * 1.1
        model2.discrimination.pr_curve["precision_lower"] = model2.discrimination.pr_curve["precision"] * 0.85
        model2.discrimination.pr_curve["precision_upper"] = model2.discrimination.pr_curve["precision"] * 1.15
        
        roc_path = plot_roc_comparison(model1, model2, None, temp_dir, save_png=False)
        pr_path = plot_pr_comparison(model1, model2, None, temp_dir, save_png=False)
        
        assert roc_path.exists()
        assert pr_path.exists()
        
        # Check that confidence intervals are mentioned in the plots
        roc_content = roc_path.read_text()
        pr_content = pr_path.read_text()
        
        assert "95% CI" in roc_content
        assert "95% CI" in pr_content


if __name__ == "__main__":
    pytest.main([__file__])
