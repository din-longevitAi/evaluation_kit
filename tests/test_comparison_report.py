"""Tests for comparison report generation."""

import pytest
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock
import numpy as np

from comparison_report import generate_comparison_report_simple
from config import (
    ComparisonResults, ComparisonSummary, ComparisonMetadata, ComparisonType, ComparisonPurpose,
    EvaluationResults, DiscriminationResults, CalibrationResults, 
    ModelMetadata, ModelType, DataValidationResult, PredictionType,
    PerformanceDifference, StatisticalTestResult
)


class TestComparisonReport:
    """Test comparison report generation."""
    
    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for test outputs."""
        temp_dir = Path(tempfile.mkdtemp())
        yield temp_dir
        shutil.rmtree(temp_dir)
    
    @pytest.fixture
    def mock_comparison_results(self):
        """Create mock comparison results for testing."""
        # Create mock evaluation results
        model1_results = Mock(spec=EvaluationResults)
        model1_results.metadata = ModelMetadata(name="Random Forest", model_type=ModelType.RANDOM_FOREST, version="1.0", n_features=25)
        
        model1_results.discrimination = Mock(spec=DiscriminationResults)
        model1_results.discrimination.roc_auc = 0.75
        model1_results.discrimination.pr_auc = 0.45
        
        model1_results.calibration = Mock(spec=CalibrationResults)
        model1_results.calibration.brier_score = 0.18
        
        model1_results.validation = Mock(spec=DataValidationResult)
        model1_results.validation.prevalence = 0.2
        
        model2_results = Mock(spec=EvaluationResults)
        model2_results.metadata = ModelMetadata(name="XGBoost", model_type=ModelType.XGBOOST, version="2.0", n_features=30)
        
        model2_results.discrimination = Mock(spec=DiscriminationResults)
        model2_results.discrimination.roc_auc = 0.82
        model2_results.discrimination.pr_auc = 0.52
        
        model2_results.calibration = Mock(spec=CalibrationResults)
        model2_results.calibration.brier_score = 0.15
        
        model2_results.validation = Mock(spec=DataValidationResult)
        model2_results.validation.prevalence = 0.2
        
        # Create comparison metadata
        comparison_metadata = ComparisonMetadata(
            comparison_type=ComparisonType.DUAL_FILE,
            comparison_purpose=ComparisonPurpose.MODEL_SELECTION,
            model1_name="Random Forest",
            model2_name="XGBoost",
            comparison_date="2024-01-15",
            analyst="Test User"
        )
        
        # Create performance differences
        performance_differences = {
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
        
        # Create statistical tests
        statistical_tests = {
            'delong_test': StatisticalTestResult(
                test_name="DeLong Test for ROC AUC Comparison",
                test_statistic=2.34,
                p_value=0.019,
                effect_size=0.07,
                confidence_interval={"lower": 0.01, "upper": 0.13},
                interpretation="XGBoost has significantly higher ROC AUC",
                is_significant=True
            ),
            'bootstrap_auc': StatisticalTestResult(
                test_name="Bootstrap Test for AUC Difference",
                test_statistic=None,
                p_value=0.023,
                effect_size=0.07,
                confidence_interval={"lower": 0.02, "upper": 0.12},
                interpretation="XGBoost has significantly higher AUC",
                is_significant=True
            )
        }
        
        # Create comparison summary
        comparison_summary = ComparisonSummary(
            recommended_model="XGBoost",
            recommendation_confidence="High",
            key_advantages=["Higher ROC AUC", "Better calibration", "Lower Brier score"],
            key_concerns=["May require more computational resources"],
            clinical_recommendation="XGBoost is recommended for clinical deployment due to superior performance",
            statistical_summary="XGBoost shows statistically significant improvements across key metrics"
        )
        
        # Create comparison results
        comparison_results = ComparisonResults(
            comparison_metadata=comparison_metadata,
            model1_results=model1_results,
            model2_results=model2_results,
            performance_differences=performance_differences,
            comparison_summary=comparison_summary,
            statistical_tests=statistical_tests
        )
        
        return comparison_results
    
    def test_generate_simple_comparison_report(self, mock_comparison_results, temp_dir):
        """Test simple comparison report generation."""
        output_path = temp_dir / "test_comparison_report.html"
        
        result_path = generate_comparison_report_simple(
            comparison_results=mock_comparison_results,
            output_path=output_path
        )
        
        assert result_path.exists()
        assert result_path == output_path
        
        # Check content contains expected elements
        content = result_path.read_text()
        assert "Model Comparison Report" in content
        assert "Random Forest" in content
        assert "XGBoost" in content
        assert "🏆 WINNER" in content or "winner" in content
        assert "ROC AUC" in content
        assert "Statistical Analysis" in content
    
    def test_report_contains_model_information(self, mock_comparison_results, temp_dir):
        """Test that report contains model-specific information."""
        output_path = temp_dir / "model_info_test.html"
        
        result_path = generate_comparison_report_simple(
            comparison_results=mock_comparison_results,
            output_path=output_path
        )
        
        content = result_path.read_text()
        
        # Check model 1 information
        assert "Random Forest" in content
        assert "0.750" in content or "0.75" in content  # ROC AUC
        assert "25" in content  # Features
        
        # Check model 2 information
        assert "XGBoost" in content
        assert "0.820" in content or "0.82" in content  # ROC AUC
        assert "30" in content  # Features
    
    def test_report_contains_statistical_tests(self, mock_comparison_results, temp_dir):
        """Test that report contains statistical test information."""
        output_path = temp_dir / "stats_test.html"
        
        result_path = generate_comparison_report_simple(
            comparison_results=mock_comparison_results,
            output_path=output_path
        )
        
        content = result_path.read_text()
        
        # Check statistical test information
        assert "DeLong Test" in content
        assert "Bootstrap Test" in content
        assert "Significant" in content
        assert "p=" in content or "p-value" in content
    
    def test_report_contains_performance_differences(self, mock_comparison_results, temp_dir):
        """Test that report contains performance difference information."""
        output_path = temp_dir / "perf_diff_test.html"
        
        result_path = generate_comparison_report_simple(
            comparison_results=mock_comparison_results,
            output_path=output_path
        )
        
        content = result_path.read_text()
        
        # Check performance differences
        assert "0.07" in content  # ROC AUC difference
        assert "0.07" in content  # PR AUC difference
        assert "Moderate improvement" in content
        assert "Better calibration" in content
    
    def test_report_responsive_design_elements(self, mock_comparison_results, temp_dir):
        """Test that report contains responsive design elements."""
        output_path = temp_dir / "responsive_test.html"
        
        result_path = generate_comparison_report_simple(
            comparison_results=mock_comparison_results,
            output_path=output_path
        )
        
        content = result_path.read_text()
        
        # Check responsive design elements
        assert "viewport" in content
        assert "@media" in content
        assert "grid-template-columns" in content
        assert "tab-button" in content
        assert "model-comparison-grid" in content
    
    def test_report_accessibility_features(self, mock_comparison_results, temp_dir):
        """Test that report contains accessibility features."""
        output_path = temp_dir / "accessibility_test.html"
        
        result_path = generate_comparison_report_simple(
            comparison_results=mock_comparison_results,
            output_path=output_path
        )
        
        content = result_path.read_text()
        
        # Check accessibility features
        assert 'role="tab"' in content
        assert 'aria-selected=' in content
        assert 'role="tablist"' in content
        assert 'lang="en"' in content
    
    def test_report_comparison_specific_styling(self, mock_comparison_results, temp_dir):
        """Test that report contains comparison-specific styling."""
        output_path = temp_dir / "styling_test.html"
        
        result_path = generate_comparison_report_simple(
            comparison_results=mock_comparison_results,
            output_path=output_path
        )
        
        content = result_path.read_text()
        
        # Check comparison-specific styling
        assert "--model1-primary" in content
        assert "--model2-primary" in content
        assert "--winner-gold" in content
        assert "--significance-purple" in content
        assert "comparison-hero" in content
        assert "model-badge" in content
    
    def test_error_handling_missing_directory(self, mock_comparison_results):
        """Test error handling when parent directory doesn't exist."""
        non_existent_path = Path("/tmp/non_existent_dir/report.html")
        
        # Should create parent directory automatically
        result_path = generate_comparison_report_simple(
            comparison_results=mock_comparison_results,
            output_path=non_existent_path
        )
        
        assert result_path.exists()
        assert result_path.parent.exists()
        
        # Cleanup
        result_path.unlink()
        result_path.parent.rmdir()


if __name__ == "__main__":
    pytest.main([__file__])
