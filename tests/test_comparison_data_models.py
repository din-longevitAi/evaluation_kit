"""Tests for model comparison data models."""

import pytest
from datetime import datetime
from typing import Dict, Any
import numpy as np
from pydantic import ValidationError

from config import (
    # Existing models
    ModelMetadata, ModelType, DataValidationResult, PredictionType,
    CalibrationResults, DiscriminationResults, ThresholdMetrics, EvaluationResults,
    # New comparison models
    ComparisonType, ComparisonPurpose, ComparisonMetadata, StatisticalTestResult,
    PerformanceDifference, ComparisonSummary, ComparisonResults
)


class TestComparisonEnums:
    """Test comparison enum classes."""
    
    def test_comparison_type_enum(self):
        """Test ComparisonType enum values."""
        assert ComparisonType.DUAL_FILE == "dual_file"
        assert ComparisonType.MULTI_MODEL == "multi_model"
        
        # Test all values are accessible
        all_types = list(ComparisonType)
        assert len(all_types) == 2
        assert ComparisonType.DUAL_FILE in all_types
        assert ComparisonType.MULTI_MODEL in all_types
    
    def test_comparison_purpose_enum(self):
        """Test ComparisonPurpose enum values."""
        assert ComparisonPurpose.MODEL_SELECTION == "model_selection"
        assert ComparisonPurpose.VALIDATION == "validation"
        assert ComparisonPurpose.PERFORMANCE_MONITORING == "performance_monitoring"
        assert ComparisonPurpose.RESEARCH == "research"
        assert ComparisonPurpose.REGULATORY == "regulatory"
        assert ComparisonPurpose.OTHER == "other"
        
        # Test all values are accessible
        all_purposes = list(ComparisonPurpose)
        assert len(all_purposes) == 6


class TestComparisonMetadata:
    """Test ComparisonMetadata class."""
    
    def test_basic_creation(self):
        """Test basic ComparisonMetadata creation."""
        metadata = ComparisonMetadata(
            model1_name="Random Forest",
            model2_name="XGBoost", 
            comparison_type=ComparisonType.DUAL_FILE
        )
        
        assert metadata.model1_name == "Random Forest"
        assert metadata.model2_name == "XGBoost"
        assert metadata.comparison_type == ComparisonType.DUAL_FILE
        assert metadata.comparison_purpose == ComparisonPurpose.MODEL_SELECTION  # Default
        assert metadata.statistical_tests_enabled is True  # Default
        assert metadata.bootstrap_enabled is False  # Default
        assert metadata.alpha_level == 0.05  # Default
        assert isinstance(metadata.comparison_date, datetime)
    
    def test_full_creation(self):
        """Test ComparisonMetadata with all fields."""
        comparison_date = datetime(2024, 1, 15, 10, 30, 0)
        
        metadata = ComparisonMetadata(
            model1_name="Model A v1.2",
            model2_name="Model B v2.0",
            comparison_date=comparison_date,
            comparison_type=ComparisonType.MULTI_MODEL,
            comparison_purpose=ComparisonPurpose.REGULATORY,
            analyst_name="Dr. Smith",
            organization="Hospital X",
            notes="Comparison for FDA submission",
            statistical_tests_enabled=True,
            bootstrap_enabled=True,
            alpha_level=0.01
        )
        
        assert metadata.model1_name == "Model A v1.2"
        assert metadata.model2_name == "Model B v2.0"
        assert metadata.comparison_date == comparison_date
        assert metadata.comparison_type == ComparisonType.MULTI_MODEL
        assert metadata.comparison_purpose == ComparisonPurpose.REGULATORY
        assert metadata.analyst_name == "Dr. Smith"
        assert metadata.organization == "Hospital X"
        assert metadata.notes == "Comparison for FDA submission"
        assert metadata.statistical_tests_enabled is True
        assert metadata.bootstrap_enabled is True
        assert metadata.alpha_level == 0.01
    
    def test_alpha_level_validation(self):
        """Test alpha level validation."""
        # Valid alpha levels
        valid_alphas = [0.001, 0.01, 0.05, 0.1]
        for alpha in valid_alphas:
            metadata = ComparisonMetadata(
                model1_name="A", 
                model2_name="B",
                comparison_type=ComparisonType.DUAL_FILE,
                alpha_level=alpha
            )
            assert metadata.alpha_level == alpha
        
        # Invalid alpha levels - expect either ValueError or ValidationError  
        invalid_alphas = [0.0005, 0.15, 0.5, 1.0, -0.05]
        for alpha in invalid_alphas:
            with pytest.raises((ValueError, ValidationError)):
                ComparisonMetadata(
                    model1_name="A",
                    model2_name="B", 
                    comparison_type=ComparisonType.DUAL_FILE,
                    alpha_level=alpha
                )


class TestStatisticalTestResult:
    """Test StatisticalTestResult class."""
    
    def test_basic_creation(self):
        """Test basic StatisticalTestResult creation."""
        result = StatisticalTestResult(
            test_name="DeLong Test",
            interpretation="Model B has significantly higher AUC",
            is_significant=True
        )
        
        assert result.test_name == "DeLong Test"
        assert result.interpretation == "Model B has significantly higher AUC"
        assert result.is_significant is True
        assert result.test_statistic is None
        assert result.p_value is None
        assert result.effect_size is None
        assert result.confidence_interval is None
    
    def test_full_creation(self):
        """Test StatisticalTestResult with all fields."""
        result = StatisticalTestResult(
            test_name="DeLong Test for AUC Comparison",
            test_statistic=2.45,
            p_value=0.014,
            effect_size=0.025,
            confidence_interval={"lower": 0.005, "upper": 0.045},
            interpretation="Model B has significantly higher AUC (p=0.014)",
            is_significant=True
        )
        
        assert result.test_name == "DeLong Test for AUC Comparison"
        assert result.test_statistic == 2.45
        assert result.p_value == 0.014
        assert result.effect_size == 0.025
        assert result.confidence_interval == {"lower": 0.005, "upper": 0.045}
        assert result.interpretation == "Model B has significantly higher AUC (p=0.014)"
        assert result.is_significant is True
    
    def test_p_value_validation(self):
        """Test p-value validation."""
        # Valid p-values
        valid_p_values = [0.0, 0.001, 0.05, 0.5, 0.999, 1.0]
        for p_val in valid_p_values:
            result = StatisticalTestResult(
                test_name="Test",
                p_value=p_val,
                interpretation="Test interpretation",
                is_significant=p_val < 0.05
            )
            assert result.p_value == p_val
        
        # Invalid p-values - expect either ValueError or ValidationError
        invalid_p_values = [-0.1, 1.1, 2.0, -1.0]
        for p_val in invalid_p_values:
            with pytest.raises((ValueError, ValidationError)):
                StatisticalTestResult(
                    test_name="Test",
                    p_value=p_val,
                    interpretation="Test interpretation",
                    is_significant=False
                )


class TestPerformanceDifference:
    """Test PerformanceDifference class."""
    
    def test_basic_creation(self):
        """Test basic PerformanceDifference creation."""
        diff = PerformanceDifference(
            metric_name="ROC AUC",
            model1_value=0.75,
            model2_value=0.78,
            absolute_difference=0.03
        )
        
        assert diff.metric_name == "ROC AUC"
        assert diff.model1_value == 0.75
        assert diff.model2_value == 0.78
        assert diff.absolute_difference == 0.03
        assert diff.relative_difference == 4.0  # Automatically calculated: (0.03/0.75)*100
        assert diff.confidence_interval is None
        assert diff.clinical_significance is None
    
    def test_model2_is_better_property(self):
        """Test model2_is_better property."""
        # Model 2 is better (higher is better)
        diff_better = PerformanceDifference(
            metric_name="ROC AUC",
            model1_value=0.75,
            model2_value=0.78,
            absolute_difference=0.03
        )
        assert diff_better.model2_is_better is True
        
        # Model 1 is better 
        diff_worse = PerformanceDifference(
            metric_name="ROC AUC",
            model1_value=0.78,
            model2_value=0.75,
            absolute_difference=-0.03
        )
        assert diff_worse.model2_is_better is False
        
        # Models are equal
        diff_equal = PerformanceDifference(
            metric_name="ROC AUC",
            model1_value=0.75,
            model2_value=0.75,
            absolute_difference=0.0
        )
        assert diff_equal.model2_is_better is False  # 0 is not > 0
    
    def test_full_creation(self):
        """Test PerformanceDifference with all fields."""
        diff = PerformanceDifference(
            metric_name="PR AUC",
            model1_value=0.25,
            model2_value=0.32,
            absolute_difference=0.07,
            relative_difference=28.0,
            confidence_interval={"lower": 0.02, "upper": 0.12},
            clinical_significance="Meaningful improvement in positive predictive value"
        )
        
        assert diff.metric_name == "PR AUC"
        assert diff.model1_value == 0.25
        assert diff.model2_value == 0.32
        assert diff.absolute_difference == 0.07
        assert diff.relative_difference == 28.0
        assert diff.confidence_interval == {"lower": 0.02, "upper": 0.12}
        assert diff.clinical_significance == "Meaningful improvement in positive predictive value"
        assert diff.model2_is_better is True


class TestComparisonSummary:
    """Test ComparisonSummary class."""
    
    def test_basic_creation(self):
        """Test basic ComparisonSummary creation."""
        summary = ComparisonSummary(
            recommended_model="XGBoost v2.0",
            recommendation_confidence="High", 
            clinical_recommendation="Deploy XGBoost model for production use",
            statistical_summary="Statistically significant improvements in AUC and calibration"
        )
        
        assert summary.recommended_model == "XGBoost v2.0"
        assert summary.recommendation_confidence == "High"
        assert summary.clinical_recommendation == "Deploy XGBoost model for production use"
        assert summary.statistical_summary == "Statistically significant improvements in AUC and calibration"
        assert summary.key_advantages == []  # Default empty list
        assert summary.key_concerns == []  # Default empty list
    
    def test_full_creation(self):
        """Test ComparisonSummary with all fields."""
        summary = ComparisonSummary(
            recommended_model="Random Forest v1.5",
            recommendation_confidence="Medium",
            key_advantages=[
                "Better calibration across all risk groups",
                "Lower false positive rate at clinical thresholds",
                "More stable performance across subgroups"
            ],
            key_concerns=[
                "Slightly lower overall AUC",
                "Requires more computational resources",
                "Limited improvement in high-risk patients"
            ],
            clinical_recommendation="Consider Random Forest for scenarios prioritizing calibration and specificity",
            statistical_summary="Mixed results: significant calibration improvement but non-significant AUC difference"
        )
        
        assert summary.recommended_model == "Random Forest v1.5"
        assert summary.recommendation_confidence == "Medium"
        assert len(summary.key_advantages) == 3
        assert "Better calibration across all risk groups" in summary.key_advantages
        assert len(summary.key_concerns) == 3
        assert "Slightly lower overall AUC" in summary.key_concerns
        assert "Consider Random Forest" in summary.clinical_recommendation
        assert "Mixed results" in summary.statistical_summary


class TestComparisonResults:
    """Test ComparisonResults class."""
    
    @pytest.fixture
    def sample_evaluation_results(self):
        """Create sample EvaluationResults for testing."""
        def create_results(model_name: str, auc_value: float) -> EvaluationResults:
            metadata = ModelMetadata(name=model_name, model_type=ModelType.RANDOM_FOREST)
            validation = DataValidationResult(
                is_valid=True,
                n_samples=1000,
                n_events=100,
                n_non_events=900,
                prevalence=0.1,
                prediction_type=PredictionType.CONTINUOUS,
                has_model_column=False
            )
            discrimination = DiscriminationResults(
                roc_auc=auc_value,
                pr_auc=auc_value * 0.3,  # Simplified relationship
                roc_curve={"fpr": np.array([0, 0.5, 1]), "tpr": np.array([0, 0.8, 1])},
                pr_curve={"recall": np.array([0, 0.5, 1]), "precision": np.array([0.1, 0.2, 0.3])}
            )
            calibration = CalibrationResults(
                brier_score=0.15,
                brier_baseline=0.09,
                calibration_intercept=0.1,
                calibration_slope=0.9,
                deciles={}
            )
            threshold_metrics = [
                ThresholdMetrics(
                    threshold=0.5, tp=50, fp=100, fn=50, tn=800,
                    sensitivity=0.5, specificity=0.89, fpr=0.11, fnr=0.5,
                    ppv=0.33, npv=0.94, lift=3.3, youden_j=0.39
                )
            ]
            
            return EvaluationResults(
                metadata=metadata,
                validation=validation,
                discrimination=discrimination, 
                calibration=calibration,
                threshold_metrics=threshold_metrics,
                sensitivity_threshold=0.3,
                decision_curve={"thresholds": np.array([0, 0.5, 1]), "net_benefit": np.array([0, 0.1, 0])}
            )
        
        return {
            "model1": create_results("Random Forest", 0.75),
            "model2": create_results("XGBoost", 0.78)
        }
    
    def test_basic_creation(self, sample_evaluation_results):
        """Test basic ComparisonResults creation."""
        metadata = ComparisonMetadata(
            model1_name="Random Forest",
            model2_name="XGBoost",
            comparison_type=ComparisonType.DUAL_FILE
        )
        
        summary = ComparisonSummary(
            recommended_model="XGBoost",
            recommendation_confidence="High",
            clinical_recommendation="Deploy XGBoost",
            statistical_summary="XGBoost shows superior performance"
        )
        
        results = ComparisonResults(
            model1_results=sample_evaluation_results["model1"],
            model2_results=sample_evaluation_results["model2"],
            comparison_metadata=metadata,
            comparison_summary=summary
        )
        
        assert results.model1_results.metadata.name == "Random Forest"
        assert results.model2_results.metadata.name == "XGBoost"
        assert results.comparison_metadata.model1_name == "Random Forest"
        assert results.comparison_summary.recommended_model == "XGBoost"
        assert results.statistical_tests == {}  # Default empty
        assert results.performance_differences == {}  # Default empty
        assert results.harmonized_thresholds == []  # Default empty
        assert results.sample_size_analysis is None  # Default None
    
    def test_with_performance_differences(self, sample_evaluation_results):
        """Test ComparisonResults with performance differences."""
        metadata = ComparisonMetadata(
            model1_name="Random Forest",
            model2_name="XGBoost",
            comparison_type=ComparisonType.DUAL_FILE
        )
        
        summary = ComparisonSummary(
            recommended_model="XGBoost",
            recommendation_confidence="High",
            clinical_recommendation="Deploy XGBoost",
            statistical_summary="XGBoost shows superior performance"
        )
        
        # Add performance differences
        perf_diffs = {
            "roc_auc": PerformanceDifference(
                metric_name="ROC AUC",
                model1_value=0.75,
                model2_value=0.78,
                absolute_difference=0.03
            ),
            "pr_auc": PerformanceDifference(
                metric_name="PR AUC", 
                model1_value=0.225,
                model2_value=0.234,
                absolute_difference=0.009
            )
        }
        
        results = ComparisonResults(
            model1_results=sample_evaluation_results["model1"],
            model2_results=sample_evaluation_results["model2"],
            comparison_metadata=metadata,
            comparison_summary=summary,
            performance_differences=perf_diffs
        )
        
        assert len(results.performance_differences) == 2
        assert "roc_auc" in results.performance_differences
        assert "pr_auc" in results.performance_differences
    
    def test_get_winner_method(self, sample_evaluation_results):
        """Test get_winner method."""
        metadata = ComparisonMetadata(
            model1_name="Random Forest",
            model2_name="XGBoost",
            comparison_type=ComparisonType.DUAL_FILE
        )
        
        summary = ComparisonSummary(
            recommended_model="XGBoost",
            recommendation_confidence="High",
            clinical_recommendation="Deploy XGBoost",
            statistical_summary="XGBoost shows superior performance"
        )
        
        perf_diffs = {
            "roc_auc": PerformanceDifference(
                metric_name="ROC AUC",
                model1_value=0.75,
                model2_value=0.78,
                absolute_difference=0.03  # Model 2 wins
            ),
            "brier_score": PerformanceDifference(
                metric_name="Brier Score",
                model1_value=0.15,
                model2_value=0.18,
                absolute_difference=0.03  # Model 2 wins (but for Brier, lower is better)
            )
        }
        
        results = ComparisonResults(
            model1_results=sample_evaluation_results["model1"],
            model2_results=sample_evaluation_results["model2"],
            comparison_metadata=metadata,
            comparison_summary=summary,
            performance_differences=perf_diffs
        )
        
        # Test existing metrics
        assert results.get_winner("roc_auc") == "XGBoost"  # Model 2 wins
        assert results.get_winner("brier_score") == "XGBoost"  # Model 2 "wins" (higher value)
        
        # Test non-existent metric
        with pytest.raises(ValueError, match="Metric 'nonexistent' not found"):
            results.get_winner("nonexistent")
    
    def test_is_significant_difference_method(self, sample_evaluation_results):
        """Test is_significant_difference method."""
        metadata = ComparisonMetadata(
            model1_name="Random Forest",
            model2_name="XGBoost",
            comparison_type=ComparisonType.DUAL_FILE
        )
        
        summary = ComparisonSummary(
            recommended_model="XGBoost",
            recommendation_confidence="High",
            clinical_recommendation="Deploy XGBoost",
            statistical_summary="XGBoost shows superior performance"
        )
        
        # Add statistical tests
        stat_tests = {
            "roc_auc_test": StatisticalTestResult(
                test_name="DeLong Test",
                p_value=0.023,
                interpretation="Significant difference",
                is_significant=True
            ),
            "pr_auc_test": StatisticalTestResult(
                test_name="Bootstrap Test",
                p_value=0.12,
                interpretation="Non-significant difference",
                is_significant=False
            )
        }
        
        results = ComparisonResults(
            model1_results=sample_evaluation_results["model1"],
            model2_results=sample_evaluation_results["model2"],
            comparison_metadata=metadata,
            comparison_summary=summary,
            statistical_tests=stat_tests
        )
        
        # Test existing tests
        assert results.is_significant_difference("roc_auc") is True
        assert results.is_significant_difference("pr_auc") is False
        
        # Test non-existent test
        assert results.is_significant_difference("nonexistent") is False
    
    def test_get_clinical_recommendation_method(self, sample_evaluation_results):
        """Test get_clinical_recommendation method."""
        metadata = ComparisonMetadata(
            model1_name="Random Forest",
            model2_name="XGBoost",
            comparison_type=ComparisonType.DUAL_FILE
        )
        
        clinical_rec = "Deploy XGBoost model for production use with careful monitoring of calibration"
        summary = ComparisonSummary(
            recommended_model="XGBoost",
            recommendation_confidence="High",
            clinical_recommendation=clinical_rec,
            statistical_summary="XGBoost shows superior performance"
        )
        
        results = ComparisonResults(
            model1_results=sample_evaluation_results["model1"],
            model2_results=sample_evaluation_results["model2"],
            comparison_metadata=metadata,
            comparison_summary=summary
        )
        
        assert results.get_clinical_recommendation() == clinical_rec


if __name__ == "__main__":
    pytest.main([__file__])
