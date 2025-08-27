"""Tests for statistical comparison analysis."""

import pytest
import numpy as np
import pandas as pd
from unittest.mock import Mock

from statistical_comparison import StatisticalComparisonAnalyzer
from config import StatisticalTestResult, CalibrationResults, EvaluationResults, DiscriminationResults


class TestStatisticalComparisonAnalyzer:
    """Test StatisticalComparisonAnalyzer functionality."""
    
    @pytest.fixture
    def analyzer(self):
        """Create StatisticalComparisonAnalyzer instance."""
        return StatisticalComparisonAnalyzer(alpha=0.05, random_state=42)
    
    @pytest.fixture
    def sample_data(self):
        """Create sample binary classification data."""
        np.random.seed(42)
        n_samples = 1000
        
        # Generate realistic binary classification scenario
        y_true = np.random.binomial(1, 0.3, n_samples)  # 30% prevalence
        
        # Model 1: Moderate performance
        y_pred1 = np.random.beta(2, 5, n_samples)
        y_pred1 = np.where(y_true == 1, y_pred1 * 0.7 + 0.3, y_pred1 * 0.3)
        y_pred1 = np.clip(y_pred1, 0, 1)
        
        # Model 2: Better performance
        y_pred2 = np.random.beta(3, 4, n_samples)
        y_pred2 = np.where(y_true == 1, y_pred2 * 0.6 + 0.4, y_pred2 * 0.25)
        y_pred2 = np.clip(y_pred2, 0, 1)
        
        return y_true, y_pred1, y_pred2
    
    @pytest.fixture
    def identical_data(self):
        """Create data where both models are identical."""
        np.random.seed(42)
        n_samples = 500
        
        y_true = np.random.binomial(1, 0.2, n_samples)
        y_pred = np.random.beta(2, 8, n_samples)
        
        return y_true, y_pred, y_pred  # Same predictions for both models
    
    @pytest.fixture
    def calibration_results(self):
        """Create sample calibration results."""
        cal1 = Mock(spec=CalibrationResults)
        cal1.calibration_intercept = 0.1
        cal1.calibration_slope = 0.9
        cal1.brier_score = 0.15
        
        cal2 = Mock(spec=CalibrationResults)
        cal2.calibration_intercept = 0.05
        cal2.calibration_slope = 1.1
        cal2.brier_score = 0.12
        
        return cal1, cal2
    
    def test_initialization(self):
        """Test StatisticalComparisonAnalyzer initialization."""
        analyzer = StatisticalComparisonAnalyzer(alpha=0.01, random_state=123)
        
        assert analyzer.alpha == 0.01
        assert analyzer.random_state == 123
        assert analyzer.rng.get_state()[1][0] == 123  # Check random state is set
    
    def test_delong_test_different_models(self, analyzer, sample_data):
        """Test DeLong test with different model performance."""
        y_true, y_pred1, y_pred2 = sample_data
        
        result = analyzer.delong_test(y_true, y_pred1, y_pred2)
        
        # Verify result structure
        assert isinstance(result, StatisticalTestResult)
        assert result.test_name == "DeLong Test for ROC AUC Comparison"
        assert result.test_statistic is not None
        assert result.p_value is not None
        assert 0 <= result.p_value <= 1
        assert result.effect_size is not None
        assert result.effect_size >= 0
        assert result.confidence_interval is not None
        assert "lower" in result.confidence_interval
        assert "upper" in result.confidence_interval
        assert isinstance(result.interpretation, str)
        assert isinstance(result.is_significant, bool)
    
    def test_delong_test_identical_models(self, analyzer, identical_data):
        """Test DeLong test with identical models."""
        y_true, y_pred1, y_pred2 = identical_data
        
        result = analyzer.delong_test(y_true, y_pred1, y_pred2)
        
        # Should show no significant difference
        assert result.effect_size == 0.0  # No difference in AUC
        assert result.p_value > 0.05  # Not significant
        assert not result.is_significant
        assert "No significant difference" in result.interpretation
    
    def test_delong_test_edge_cases(self, analyzer):
        """Test DeLong test with edge cases."""
        # Perfect separation case
        y_true = np.array([0, 0, 0, 1, 1, 1])
        y_pred1 = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
        y_pred2 = np.array([0.0, 0.1, 0.2, 0.8, 0.9, 1.0])
        
        result = analyzer.delong_test(y_true, y_pred1, y_pred2)
        
        # Should handle edge case gracefully
        assert isinstance(result, StatisticalTestResult)
        assert result.p_value is not None
        
        # All positive labels
        y_true_all_pos = np.ones(10)
        y_pred_1 = np.random.uniform(0, 1, 10)
        y_pred_2 = np.random.uniform(0, 1, 10)
        
        result_all_pos = analyzer.delong_test(y_true_all_pos, y_pred_1, y_pred_2)
        
        # Should handle gracefully (might fail, but shouldn't crash)
        assert isinstance(result_all_pos, StatisticalTestResult)
    
    def test_mcnemar_test_different_performance(self, analyzer, sample_data):
        """Test McNemar test with different model performance."""
        y_true, y_pred1, y_pred2 = sample_data
        
        result = analyzer.mcnemar_test(y_true, y_pred1, y_pred2, threshold=0.5)
        
        # Verify result structure
        assert isinstance(result, StatisticalTestResult)
        assert "McNemar Test" in result.test_name
        assert result.test_statistic is not None
        assert result.p_value is not None
        assert 0 <= result.p_value <= 1
        assert result.effect_size is not None
        assert isinstance(result.interpretation, str)
        assert isinstance(result.is_significant, bool)
    
    def test_mcnemar_test_identical_models(self, analyzer, identical_data):
        """Test McNemar test with identical models."""
        y_true, y_pred1, y_pred2 = identical_data
        
        result = analyzer.mcnemar_test(y_true, y_pred1, y_pred2, threshold=0.5)
        
        # Should show no disagreements
        assert result.test_statistic == 0.0
        assert result.p_value == 1.0
        assert not result.is_significant
        assert "identical performance" in result.interpretation
    
    def test_mcnemar_test_different_thresholds(self, analyzer, sample_data):
        """Test McNemar test with different thresholds."""
        y_true, y_pred1, y_pred2 = sample_data
        
        # Test different thresholds
        for threshold in [0.2, 0.4, 0.6, 0.8]:
            result = analyzer.mcnemar_test(y_true, y_pred1, y_pred2, threshold=threshold)
            
            assert isinstance(result, StatisticalTestResult)
            assert f"threshold={threshold}" in result.test_name
            assert result.p_value is not None
    
    def test_bootstrap_comparison_auc(self, analyzer, sample_data):
        """Test bootstrap comparison for AUC."""
        y_true, y_pred1, y_pred2 = sample_data
        
        result = analyzer.bootstrap_comparison_ci(
            y_true, y_pred1, y_pred2, metric="auc", n_bootstrap=100  # Reduced for speed
        )
        
        # Verify result structure
        assert isinstance(result, StatisticalTestResult)
        assert "Bootstrap Test for AUC" in result.test_name
        assert result.test_statistic is None  # Bootstrap doesn't have single statistic
        assert result.p_value is not None
        assert 0 <= result.p_value <= 1
        assert result.effect_size is not None
        assert result.confidence_interval is not None
        assert "lower" in result.confidence_interval
        assert "upper" in result.confidence_interval
        assert isinstance(result.interpretation, str)
    
    def test_bootstrap_comparison_brier(self, analyzer, sample_data):
        """Test bootstrap comparison for Brier score."""
        y_true, y_pred1, y_pred2 = sample_data
        
        result = analyzer.bootstrap_comparison_ci(
            y_true, y_pred1, y_pred2, metric="brier", n_bootstrap=100
        )
        
        assert isinstance(result, StatisticalTestResult)
        assert "Bootstrap Test for Brier" in result.test_name
        assert result.p_value is not None
        assert result.confidence_interval is not None
    
    def test_bootstrap_comparison_accuracy(self, analyzer, sample_data):
        """Test bootstrap comparison for accuracy."""
        y_true, y_pred1, y_pred2 = sample_data
        
        result = analyzer.bootstrap_comparison_ci(
            y_true, y_pred1, y_pred2, metric="accuracy", n_bootstrap=100
        )
        
        assert isinstance(result, StatisticalTestResult)
        assert "Bootstrap Test for Accuracy" in result.test_name
        assert result.p_value is not None
    
    def test_bootstrap_comparison_invalid_metric(self, analyzer, sample_data):
        """Test bootstrap comparison with invalid metric."""
        y_true, y_pred1, y_pred2 = sample_data
        
        result = analyzer.bootstrap_comparison_ci(
            y_true, y_pred1, y_pred2, metric="invalid_metric", n_bootstrap=100
        )
        
        # Should handle gracefully
        assert isinstance(result, StatisticalTestResult)
        assert not result.is_significant
        assert "failed" in result.interpretation.lower()
    
    def test_calibration_comparison_test(self, analyzer, calibration_results):
        """Test calibration parameter comparison."""
        cal1, cal2 = calibration_results
        
        result = analyzer.calibration_comparison_test(cal1, cal2)
        
        # Verify result structure
        assert isinstance(result, StatisticalTestResult)
        assert result.test_name == "Calibration Parameter Comparison"
        assert result.test_statistic is not None  # Effect size
        assert result.effect_size is not None
        assert result.confidence_interval is not None
        assert "intercept_diff" in result.confidence_interval
        assert "slope_diff" in result.confidence_interval
        assert isinstance(result.interpretation, str)
        assert isinstance(result.is_significant, bool)
    
    def test_calibration_comparison_identical(self, analyzer):
        """Test calibration comparison with identical parameters."""
        cal1 = Mock(spec=CalibrationResults)
        cal1.calibration_intercept = 0.1
        cal1.calibration_slope = 1.0
        
        cal2 = Mock(spec=CalibrationResults)
        cal2.calibration_intercept = 0.1
        cal2.calibration_slope = 1.0
        
        result = analyzer.calibration_comparison_test(cal1, cal2)
        
        # Should show no differences
        assert not result.is_significant
        assert "No substantial differences" in result.interpretation
    
    def test_net_benefit_comparison_different_models(self, analyzer):
        """Test net benefit comparison with different model performance."""
        # Create realistic decision curve data
        thresholds = np.linspace(0.01, 0.99, 50)
        
        # Model 1: Moderate performance
        nb_model1 = 0.1 * np.sin(thresholds * np.pi) - thresholds * 0.05
        dc_results1 = {
            'thresholds': thresholds,
            'net_benefit_model': nb_model1,
            'net_benefit_all': np.full_like(thresholds, 0.05),
            'net_benefit_none': np.zeros_like(thresholds)
        }
        
        # Model 2: Better performance
        nb_model2 = 0.15 * np.sin(thresholds * np.pi) - thresholds * 0.03
        dc_results2 = {
            'thresholds': thresholds,
            'net_benefit_model': nb_model2,
            'net_benefit_all': np.full_like(thresholds, 0.05),
            'net_benefit_none': np.zeros_like(thresholds)
        }
        
        result = analyzer.net_benefit_comparison(dc_results1, dc_results2)
        
        # Verify result structure
        assert isinstance(result, StatisticalTestResult)
        assert result.test_name == "Net Benefit Comparison (Decision Curve Analysis)"
        assert result.test_statistic is not None  # Integrated difference
        assert result.p_value is None  # No formal p-value
        assert result.effect_size is not None
        assert result.confidence_interval is not None
        assert "mean_difference" in result.confidence_interval
        assert "integrated_difference" in result.confidence_interval
        assert "superior_range_start" in result.confidence_interval
        assert "superior_range_end" in result.confidence_interval
        assert isinstance(result.interpretation, str)
        assert isinstance(result.is_significant, bool)
    
    def test_net_benefit_comparison_identical_models(self, analyzer):
        """Test net benefit comparison with identical models."""
        thresholds = np.linspace(0.01, 0.99, 30)
        nb_model = 0.1 * np.sin(thresholds * np.pi) - thresholds * 0.05
        
        dc_results = {
            'thresholds': thresholds,
            'net_benefit_model': nb_model,
            'net_benefit_all': np.full_like(thresholds, 0.05),
            'net_benefit_none': np.zeros_like(thresholds)
        }
        
        result = analyzer.net_benefit_comparison(dc_results, dc_results)
        
        # Should show no significant difference
        assert not result.is_significant
        assert result.effect_size == 0.0  # No difference
        assert "No substantial difference" in result.interpretation
        assert result.confidence_interval["superior_range_start"] == 0.0
    
    def test_net_benefit_comparison_edge_cases(self, analyzer):
        """Test net benefit comparison with edge cases."""
        # Test with missing keys
        incomplete_dc = {'thresholds': np.array([0.1, 0.5])}
        complete_dc = {
            'thresholds': np.array([0.1, 0.5]),
            'net_benefit_model': np.array([0.05, 0.03])
        }
        
        result_missing = analyzer.net_benefit_comparison(incomplete_dc, complete_dc)
        assert not result_missing.is_significant
        assert "failed" in result_missing.interpretation.lower()
        
        # Test with insufficient data points
        minimal_dc = {
            'thresholds': np.array([0.1, 0.5]),
            'net_benefit_model': np.array([np.nan, np.nan])  # All NaN
        }
        
        result_minimal = analyzer.net_benefit_comparison(minimal_dc, complete_dc)
        assert not result_minimal.is_significant
        assert "failed" in result_minimal.interpretation.lower()
        
        # Test with NaN values in net benefit
        dc_with_nans = {
            'thresholds': np.array([0.1, 0.2, 0.3, 0.4, 0.5]),
            'net_benefit_model': np.array([0.05, np.nan, 0.03, np.nan, 0.01])
        }
        
        # Should handle NaN values gracefully
        result_nans = analyzer.net_benefit_comparison(dc_with_nans, complete_dc)
        assert isinstance(result_nans, StatisticalTestResult)
    
    def test_net_benefit_comparison_clinical_significance_levels(self, analyzer):
        """Test different levels of clinical significance."""
        thresholds = np.linspace(0.01, 0.99, 20)
        base_nb = np.full_like(thresholds, 0.05)
        
        dc_base = {
            'thresholds': thresholds,
            'net_benefit_model': base_nb
        }
        
        # Test negligible difference (< 0.005)
        dc_negligible = {
            'thresholds': thresholds,
            'net_benefit_model': base_nb + 0.002
        }
        
        result_negligible = analyzer.net_benefit_comparison(dc_base, dc_negligible)
        assert not result_negligible.is_significant
        assert "no substantial difference" in result_negligible.interpretation.lower()
        
        # Test moderate difference (0.01-0.02)
        dc_moderate = {
            'thresholds': thresholds,
            'net_benefit_model': base_nb + 0.015
        }
        
        result_moderate = analyzer.net_benefit_comparison(dc_base, dc_moderate)
        assert result_moderate.is_significant
        assert "moderate" in result_moderate.interpretation.lower()
        
        # Test large difference (> 0.02)
        dc_large = {
            'thresholds': thresholds,
            'net_benefit_model': base_nb + 0.025
        }
        
        result_large = analyzer.net_benefit_comparison(dc_base, dc_large)
        assert result_large.is_significant
        assert "large" in result_large.interpretation.lower()
    
    def test_comprehensive_comparison(self, analyzer, sample_data, calibration_results):
        """Test comprehensive comparison functionality."""
        y_true, y_pred1, y_pred2 = sample_data
        cal1, cal2 = calibration_results
        
        # Create mock evaluation results
        results1 = Mock(spec=EvaluationResults)
        results1.calibration = cal1
        results1.decision_curve = {
            'thresholds': np.linspace(0.01, 0.99, 20),
            'net_benefit_model': np.full(20, 0.05),
            'net_benefit_all': np.full(20, 0.03),
            'net_benefit_none': np.zeros(20)
        }
        
        results2 = Mock(spec=EvaluationResults)
        results2.calibration = cal2
        results2.decision_curve = {
            'thresholds': np.linspace(0.01, 0.99, 20),
            'net_benefit_model': np.full(20, 0.06),  # Slightly better
            'net_benefit_all': np.full(20, 0.03),
            'net_benefit_none': np.zeros(20)
        }
        
        # Run comprehensive comparison (reduced bootstrap for speed)
        tests = analyzer.comprehensive_comparison(
            y_true, y_pred1, y_pred2, results1, results2,
            include_bootstrap=True, bootstrap_samples=50
        )
        
        # Verify all expected tests are present
        expected_tests = ['delong_test', 'mcnemar_test', 'bootstrap_auc', 'bootstrap_brier', 'calibration_comparison', 'net_benefit_comparison']
        
        assert isinstance(tests, dict)
        for test_name in expected_tests:
            assert test_name in tests
            assert isinstance(tests[test_name], StatisticalTestResult)
    
    def test_comprehensive_comparison_no_bootstrap(self, analyzer, sample_data, calibration_results):
        """Test comprehensive comparison without bootstrap."""
        y_true, y_pred1, y_pred2 = sample_data
        cal1, cal2 = calibration_results
        
        # Create mock evaluation results
        results1 = Mock(spec=EvaluationResults)
        results1.calibration = cal1
        results1.decision_curve = {
            'thresholds': np.linspace(0.01, 0.99, 20),
            'net_benefit_model': np.full(20, 0.05),
            'net_benefit_all': np.full(20, 0.03),
            'net_benefit_none': np.zeros(20)
        }
        
        results2 = Mock(spec=EvaluationResults)
        results2.calibration = cal2
        results2.decision_curve = {
            'thresholds': np.linspace(0.01, 0.99, 20),
            'net_benefit_model': np.full(20, 0.06),  # Slightly better
            'net_benefit_all': np.full(20, 0.03),
            'net_benefit_none': np.zeros(20)
        }
        
        # Run without bootstrap
        tests = analyzer.comprehensive_comparison(
            y_true, y_pred1, y_pred2, results1, results2,
            include_bootstrap=False
        )
        
        # Should not include bootstrap tests
        expected_tests = ['delong_test', 'mcnemar_test', 'calibration_comparison', 'net_benefit_comparison']
        bootstrap_tests = ['bootstrap_auc', 'bootstrap_brier']
        
        for test_name in expected_tests:
            assert test_name in tests
        
        for test_name in bootstrap_tests:
            assert test_name not in tests
    
    def test_structural_components(self, analyzer):
        """Test structural components calculation for DeLong test."""
        # Simple test case
        y_pred_pos = np.array([0.8, 0.9, 0.7])
        y_pred_neg = np.array([0.2, 0.3, 0.1])
        
        V = analyzer._structural_components(y_pred_pos, y_pred_neg)
        
        # Check structure
        assert V.shape == (6, 2)  # 3 pos + 3 neg samples, 2 components
        assert np.all((V >= 0) & (V <= 1))  # Components should be proportions
    
    def test_calculate_metric_difference(self, analyzer, sample_data):
        """Test metric difference calculation."""
        y_true, y_pred1, y_pred2 = sample_data
        
        # Test AUC difference
        auc_diff = analyzer._calculate_metric_difference(y_true, y_pred1, y_pred2, "auc")
        assert isinstance(auc_diff, float)
        
        # Test Brier difference
        brier_diff = analyzer._calculate_metric_difference(y_true, y_pred1, y_pred2, "brier")
        assert isinstance(brier_diff, float)
        
        # Test accuracy difference
        acc_diff = analyzer._calculate_metric_difference(y_true, y_pred1, y_pred2, "accuracy")
        assert isinstance(acc_diff, float)
        
        # Test invalid metric
        with pytest.raises(ValueError, match="Unsupported metric"):
            analyzer._calculate_metric_difference(y_true, y_pred1, y_pred2, "invalid")
    
    def test_error_handling(self, analyzer):
        """Test error handling in statistical tests."""
        # Empty arrays
        y_empty = np.array([])
        y_pred_empty = np.array([])
        
        # DeLong test with empty data
        result_delong = analyzer.delong_test(y_empty, y_pred_empty, y_pred_empty)
        assert not result_delong.is_significant
        assert "failed" in result_delong.interpretation.lower()
        
        # McNemar test with empty data  
        result_mcnemar = analyzer.mcnemar_test(y_empty, y_pred_empty, y_pred_empty)
        assert not result_mcnemar.is_significant
        # McNemar with empty data may return "identical performance" or "failed" - both are valid
        assert ("failed" in result_mcnemar.interpretation.lower() or 
                "identical performance" in result_mcnemar.interpretation.lower())
        
        # Bootstrap with empty data
        result_bootstrap = analyzer.bootstrap_comparison_ci(y_empty, y_pred_empty, y_pred_empty)
        assert not result_bootstrap.is_significant
        assert "failed" in result_bootstrap.interpretation.lower()


if __name__ == "__main__":
    pytest.main([__file__])
