"""Tests for ComparisonPipeline class."""

import pytest
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, patch
import pandas as pd
import numpy as np

from comparison_pipeline import ComparisonPipeline
from config import (
    EvalConfig, ModelMetadata, ModelType, ComparisonMetadata, ComparisonType,
    ComparisonPurpose, EvaluationResults, DataValidationResult, PredictionType,
    DiscriminationResults, CalibrationResults, ThresholdMetrics
)


class TestComparisonPipeline:
    """Test ComparisonPipeline functionality."""
    
    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for test outputs."""
        temp_dir = tempfile.mkdtemp()
        yield Path(temp_dir)
        shutil.rmtree(temp_dir)
    
    @pytest.fixture
    def sample_config(self):
        """Create sample evaluation configuration."""
        return EvalConfig(
            thresholds=[0.1, 0.2, 0.3, 0.4, 0.5],
            generate_plots=False,  # Skip plots for faster testing
            verbose=False
        )
    
    @pytest.fixture
    def sample_model_metadata(self):
        """Create sample model metadata."""
        return {
            "model1": ModelMetadata(
                name="Random Forest v1.0",
                model_type=ModelType.RANDOM_FOREST
            ),
            "model2": ModelMetadata(
                name="XGBoost v2.0",
                model_type=ModelType.XGBOOST
            )
        }
    
    @pytest.fixture
    def sample_prediction_data(self):
        """Create sample prediction data for testing."""
        np.random.seed(42)
        n_samples = 1000
        
        # Generate realistic prediction data
        actual = np.random.binomial(1, 0.15, n_samples)  # 15% prevalence
        
        # Model 1: Moderate performance
        model1_pred = np.random.beta(2, 5, n_samples)  # Conservative predictions
        model1_pred = np.where(actual == 1, 
                              model1_pred * 0.7 + 0.3,  # Higher predictions for positives
                              model1_pred * 0.3)        # Lower predictions for negatives
        model1_pred = np.clip(model1_pred, 0, 1)
        
        # Model 2: Better performance
        model2_pred = np.random.beta(3, 4, n_samples)  # More discriminative
        model2_pred = np.where(actual == 1,
                              model2_pred * 0.6 + 0.4,  # Higher predictions for positives
                              model2_pred * 0.25)       # Lower predictions for negatives 
        model2_pred = np.clip(model2_pred, 0, 1)
        
        # Create DataFrames
        model1_df = pd.DataFrame({
            'id': range(n_samples),
            'actual': actual,
            'predicted': model1_pred
        })
        
        model2_df = pd.DataFrame({
            'id': range(n_samples),
            'actual': actual,
            'predicted': model2_pred
        })
        
        # Multi-model format
        multi_model_df = pd.concat([
            model1_df.assign(model_name='model_a'),
            model2_df.assign(model_name='model_b')
        ], ignore_index=True)
        
        return {
            'model1': model1_df,
            'model2': model2_df,
            'multi_model': multi_model_df
        }
    
    @pytest.fixture
    def comparison_pipeline(self, sample_config):
        """Create ComparisonPipeline instance."""
        return ComparisonPipeline(sample_config)
    
    def test_initialization(self, sample_config):
        """Test ComparisonPipeline initialization."""
        pipeline = ComparisonPipeline(sample_config)
        
        assert pipeline.config == sample_config
        assert pipeline.individual_pipeline is not None
        assert pipeline.validator is not None
    
    def test_validate_comparison_compatibility_success(self, comparison_pipeline, sample_prediction_data, sample_model_metadata):
        """Test successful data compatibility validation."""
        # Should not raise any exceptions
        comparison_pipeline._validate_comparison_compatibility(
            sample_prediction_data['model1'],
            sample_prediction_data['model2'],
            sample_model_metadata['model1'],
            sample_model_metadata['model2']
        )
    
    def test_validate_comparison_compatibility_missing_columns(self, comparison_pipeline, sample_model_metadata):
        """Test validation failure with missing columns."""
        df1 = pd.DataFrame({'id': [1, 2, 3], 'actual': [0, 1, 0]})  # Missing 'predicted'
        df2 = pd.DataFrame({'id': [1, 2, 3], 'predicted': [0.1, 0.8, 0.2]})  # Missing 'actual'
        
        with pytest.raises(ValueError, match="missing required columns"):
            comparison_pipeline._validate_comparison_compatibility(
                df1, df2, sample_model_metadata['model1'], sample_model_metadata['model2']
            )
    
    def test_validate_comparison_compatibility_insufficient_data(self, comparison_pipeline, sample_model_metadata):
        """Test validation failure with insufficient data."""
        small_df1 = pd.DataFrame({
            'id': range(50),
            'actual': [0] * 50,
            'predicted': [0.1] * 50
        })
        small_df2 = pd.DataFrame({
            'id': range(50),
            'actual': [0] * 50,
            'predicted': [0.2] * 50
        })
        
        with pytest.raises(ValueError, match="insufficient data"):
            comparison_pipeline._validate_comparison_compatibility(
                small_df1, small_df2, sample_model_metadata['model1'], sample_model_metadata['model2']
            )
    
    def test_compute_performance_differences(self, comparison_pipeline):
        """Test performance difference computation."""
        # Create mock evaluation results with proper nested structure
        model1_results = Mock(spec=EvaluationResults)
        model1_results.discrimination = Mock()
        model1_results.discrimination.roc_auc = 0.75
        model1_results.discrimination.pr_auc = 0.25
        model1_results.calibration = Mock()
        model1_results.calibration.brier_score = 0.18
        model1_results.calibration.calibration_intercept = 0.1
        model1_results.calibration.calibration_slope = 0.9
        
        model2_results = Mock(spec=EvaluationResults)
        model2_results.discrimination = Mock()
        model2_results.discrimination.roc_auc = 0.80
        model2_results.discrimination.pr_auc = 0.30
        model2_results.calibration = Mock()
        model2_results.calibration.brier_score = 0.15
        model2_results.calibration.calibration_intercept = 0.05
        model2_results.calibration.calibration_slope = 0.95
        
        differences = comparison_pipeline._compute_performance_differences(model1_results, model2_results)
        
        # Check that all expected metrics are computed
        expected_metrics = ['roc_auc', 'pr_auc', 'brier_score', 'calibration_intercept', 'calibration_slope']
        assert set(differences.keys()) == set(expected_metrics)
        
        # Check specific calculations (using approximate equality for floating point)
        assert abs(differences['roc_auc'].absolute_difference - 0.05) < 1e-10  # 0.80 - 0.75
        assert differences['roc_auc'].model2_is_better is True
        assert abs(differences['pr_auc'].absolute_difference - 0.05) < 1e-10  # 0.30 - 0.25
        assert abs(differences['brier_score'].absolute_difference - (-0.03)) < 1e-10  # 0.15 - 0.18
        
        # Check clinical significance interpretations are present
        for diff in differences.values():
            assert diff.clinical_significance is not None
            assert isinstance(diff.clinical_significance, str)
    
    def test_generate_comparison_summary(self, comparison_pipeline, sample_model_metadata):
        """Test comparison summary generation."""
        # Create mock evaluation results with proper nested structure
        model1_results = Mock(spec=EvaluationResults)
        model1_results.metadata = sample_model_metadata['model1']
        model1_results.discrimination = Mock()
        model1_results.discrimination.roc_auc = 0.75
        model1_results.discrimination.pr_auc = 0.25
        model1_results.calibration = Mock()
        model1_results.calibration.brier_score = 0.18
        model1_results.calibration.calibration_intercept = 0.1
        model1_results.calibration.calibration_slope = 0.9
        
        model2_results = Mock(spec=EvaluationResults)
        model2_results.metadata = sample_model_metadata['model2']
        model2_results.discrimination = Mock()
        model2_results.discrimination.roc_auc = 0.80
        model2_results.discrimination.pr_auc = 0.30
        model2_results.calibration = Mock()
        model2_results.calibration.brier_score = 0.15
        model2_results.calibration.calibration_intercept = 0.05
        model2_results.calibration.calibration_slope = 0.95
        
        # Create mock performance differences
        performance_differences = comparison_pipeline._compute_performance_differences(model1_results, model2_results)
        
        comparison_metadata = ComparisonMetadata(
            model1_name=sample_model_metadata['model1'].name,
            model2_name=sample_model_metadata['model2'].name,
            comparison_type=ComparisonType.DUAL_FILE
        )
        
        summary = comparison_pipeline._generate_comparison_summary(
            model1_results, model2_results, performance_differences, comparison_metadata
        )
        
        # Check summary structure
        assert summary.recommended_model in [model1_results.metadata.name, model2_results.metadata.name]
        assert summary.recommendation_confidence in ['High', 'Medium', 'Low']
        assert isinstance(summary.key_advantages, list)
        assert isinstance(summary.key_concerns, list)
        assert isinstance(summary.clinical_recommendation, str)
        assert isinstance(summary.statistical_summary, str)
        
        # With the better model2 performance, it should be recommended
        assert summary.recommended_model == model2_results.metadata.name
    
    def test_clinical_interpretation_methods(self, comparison_pipeline):
        """Test clinical interpretation helper methods."""
        # Test AUC difference interpretation
        assert "Negligible" in comparison_pipeline._interpret_auc_difference(0.005)
        assert "Small" in comparison_pipeline._interpret_auc_difference(0.02)
        assert "Moderate" in comparison_pipeline._interpret_auc_difference(0.04)
        assert "Large" in comparison_pipeline._interpret_auc_difference(0.08)
        
        # Test Brier score interpretation
        assert "Negligible" in comparison_pipeline._interpret_brier_difference(0.002)
        assert "Small" in comparison_pipeline._interpret_brier_difference(0.008)
        assert "Moderate" in comparison_pipeline._interpret_brier_difference(0.015)
        assert "Large" in comparison_pipeline._interpret_brier_difference(0.03)
        
        # Test calibration interpretations
        assert "Similar" in comparison_pipeline._interpret_intercept_difference(0.03)
        assert "Small" in comparison_pipeline._interpret_intercept_difference(0.08)
        assert "Substantial" in comparison_pipeline._interpret_intercept_difference(0.15)
    
    def test_save_comparison_results(self, comparison_pipeline, temp_dir, sample_model_metadata):
        """Test saving comparison results."""
        # Create mock comparison results
        comparison_metadata = ComparisonMetadata(
            model1_name="Model 1",
            model2_name="Model 2",
            comparison_type=ComparisonType.DUAL_FILE
        )
        
        # Create mock performance differences
        from config import PerformanceDifference, ComparisonSummary, ComparisonResults
        
        perf_diff = PerformanceDifference(
            metric_name="ROC AUC",
            model1_value=0.75,
            model2_value=0.80,
            absolute_difference=0.05,
            clinical_significance="Moderate improvement"
        )
        
        summary = ComparisonSummary(
            recommended_model="Model 2",
            recommendation_confidence="High",
            clinical_recommendation="Deploy Model 2",
            statistical_summary="Model 2 shows superior performance"
        )
        
        # Create minimal mock results for the comparison results
        mock_model1_results = Mock(spec=EvaluationResults)
        mock_model2_results = Mock(spec=EvaluationResults)
        
        comparison_results = ComparisonResults(
            model1_results=mock_model1_results,
            model2_results=mock_model2_results,
            comparison_metadata=comparison_metadata,
            performance_differences={'roc_auc': perf_diff},
            comparison_summary=summary
        )
        
        # Save results
        comparison_dir = temp_dir / "comparison_test"
        comparison_dir.mkdir(parents=True, exist_ok=True)
        
        comparison_pipeline._save_comparison_results(comparison_results, comparison_dir)
        
        # Check that files were created
        assert (comparison_dir / 'performance_differences.csv').exists()
        assert (comparison_dir / 'comparison_metadata.json').exists()
        assert (comparison_dir / 'comparison_summary.json').exists()
        
        # Check CSV content
        perf_df = pd.read_csv(comparison_dir / 'performance_differences.csv')
        assert len(perf_df) == 1
        assert perf_df.iloc[0]['metric'] == 'ROC AUC'
        assert perf_df.iloc[0]['model1_value'] == 0.75
        assert perf_df.iloc[0]['model2_value'] == 0.80
        assert perf_df.iloc[0]['absolute_difference'] == 0.05
    
    def test_get_harmonized_thresholds(self, comparison_pipeline):
        """Test harmonized threshold extraction."""
        # Mock evaluation results (thresholds come from config)
        mock_model1_results = Mock(spec=EvaluationResults)
        mock_model2_results = Mock(spec=EvaluationResults)
        
        thresholds = comparison_pipeline._get_harmonized_thresholds(mock_model1_results, mock_model2_results)
        
        # Should return sorted config thresholds
        expected_thresholds = sorted(comparison_pipeline.config.thresholds)
        assert thresholds == expected_thresholds
    
    def test_dual_file_comparison_input_validation(self, comparison_pipeline, temp_dir, sample_model_metadata):
        """Test dual file comparison with invalid inputs."""
        # Test with non-existent files
        with pytest.raises(ValueError, match="Failed to load prediction files"):
            comparison_pipeline.run_dual_file_comparison(
                model1_file=temp_dir / "nonexistent1.csv",
                model1_metadata=sample_model_metadata['model1'],
                model2_file=temp_dir / "nonexistent2.csv", 
                model2_metadata=sample_model_metadata['model2'],
                output_dir=temp_dir / "output"
            )
    
    def test_multi_model_comparison_input_validation(self, comparison_pipeline, temp_dir, sample_model_metadata):
        """Test multi-model comparison with invalid inputs."""
        # Test with non-existent file
        with pytest.raises(ValueError, match="Failed to load multi-model file"):
            comparison_pipeline.run_multi_model_comparison(
                multi_model_file=temp_dir / "nonexistent.csv",
                model1_name="model_a",
                model1_metadata=sample_model_metadata['model1'],
                model2_name="model_b",
                model2_metadata=sample_model_metadata['model2'],
                output_dir=temp_dir / "output"
            )
        
        # Test with file missing model_name column
        bad_df = pd.DataFrame({
            'id': [1, 2, 3],
            'actual': [0, 1, 0],
            'predicted': [0.1, 0.8, 0.2]
        })
        bad_file = temp_dir / "bad_multi_model.csv"
        bad_df.to_csv(bad_file, index=False)
        
        with pytest.raises(ValueError, match="must contain 'model_name' column"):
            comparison_pipeline.run_multi_model_comparison(
                multi_model_file=bad_file,
                model1_name="model_a",
                model1_metadata=sample_model_metadata['model1'],
                model2_name="model_b", 
                model2_metadata=sample_model_metadata['model2'],
                output_dir=temp_dir / "output"
            )
    
    def test_multi_model_comparison_missing_models(self, comparison_pipeline, temp_dir, sample_prediction_data, sample_model_metadata):
        """Test multi-model comparison with missing model names."""
        # Create file with multi-model data
        multi_file = temp_dir / "multi_model.csv"
        sample_prediction_data['multi_model'].to_csv(multi_file, index=False)
        
        # Test with non-existent model name
        with pytest.raises(ValueError, match="No data found for model 'nonexistent'"):
            comparison_pipeline.run_multi_model_comparison(
                multi_model_file=multi_file,
                model1_name="nonexistent",
                model1_metadata=sample_model_metadata['model1'],
                model2_name="model_b",
                model2_metadata=sample_model_metadata['model2'],
                output_dir=temp_dir / "output"
            )


if __name__ == "__main__":
    pytest.main([__file__])
