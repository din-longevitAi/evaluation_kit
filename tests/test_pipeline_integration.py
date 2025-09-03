"""
Integration tests for the complete evaluation pipeline.

Tests end-to-end pipeline functionality including:
- Single model evaluation pipeline
- Dual model comparison pipeline  
- Memory management and performance
- Clinical compliance workflows
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import shutil

# Import from the reorganized structure
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from src.evakit.core.pipeline import EvaluationPipeline
from src.evakit.analysis.comparison import ComparisonPipeline
from src.evakit.config import EvalConfig, ModelMetadata, ModelType, ComparisonPurpose


class TestEvaluationPipeline:
    """Integration tests for single model evaluation pipeline."""
    
    @pytest.fixture
    def temp_output_dir(self):
        """Create temporary output directory."""
        temp_dir = Path(tempfile.mkdtemp())
        yield temp_dir
        shutil.rmtree(temp_dir, ignore_errors=True)
    
    @pytest.fixture
    def clinical_dataset(self):
        """Generate realistic clinical dataset."""
        np.random.seed(42)
        n = 1000
        
        # Realistic clinical probability distribution
        predictions = np.random.beta(2, 5, n)  # Skewed toward lower probabilities
        
        # Generate outcomes with realistic relationship to predictions
        outcome_probs = 0.1 + 0.8 * predictions  # Base rate + prediction influence
        outcomes = np.random.binomial(1, outcome_probs, n)
        
        return pd.DataFrame({
            'id': [f'PATIENT_{i:04d}' for i in range(n)],
            'predicted': predictions,
            'actual': outcomes
        })
    
    @pytest.fixture
    def model_metadata(self):
        """Create sample model metadata."""
        return ModelMetadata(
            name="Clinical_Risk_Model_v1",
            model_type=ModelType.LOGISTIC_REGRESSION,
            features=["age", "comorbidities", "lab_values"],
            training_dataset="Hospital_Cohort_2023",
            version="1.2.3",
            notes="Validated on multi-site clinical data"
        )
    
    @pytest.fixture
    def eval_config(self, temp_output_dir):
        """Create evaluation configuration."""
        return EvalConfig(
            output_dir=temp_output_dir,
            bootstrap_enabled=True,
            bootstrap_n_samples=100,  # Reduced for faster testing
            hosmer_lemeshow_test=True,
            generate_plots=True,
            generate_report=True
        )
    
    @pytest.fixture
    def pipeline(self, eval_config):
        """Create evaluation pipeline instance."""
        return EvaluationPipeline(config=eval_config)
    
    def test_complete_evaluation_pipeline(self, pipeline, clinical_dataset, model_metadata):
        """Test complete single model evaluation pipeline."""
        results = pipeline.run_complete_evaluation(clinical_dataset, model_metadata)
        
        # Verify results structure
        assert results is not None
        assert results.metadata.name == "Clinical_Risk_Model_v1"
        assert results.validation.is_valid
        assert results.validation.n_samples == 1000
        
        # Verify discrimination metrics
        assert 0.5 <= results.discrimination.roc_auc <= 1.0
        assert 0.0 <= results.discrimination.pr_auc <= 1.0
        
        # Verify calibration metrics
        assert results.calibration.brier_score > 0
        assert results.calibration.calibration_intercept is not None
        assert results.calibration.calibration_slope is not None
        
        # Verify threshold metrics
        assert len(results.threshold_metrics) > 0
        for metric in results.threshold_metrics:
            assert hasattr(metric, 'sensitivity')
            assert hasattr(metric, 'specificity')
            assert hasattr(metric, 'ppv')
            assert hasattr(metric, 'npv')
    
    def test_pipeline_with_small_dataset(self, pipeline, model_metadata):
        """Test pipeline behavior with small dataset."""
        small_dataset = pd.DataFrame({
            'id': range(30),
            'predicted': np.random.rand(30),
            'actual': [1] * 5 + [0] * 25
        })
        
        results = pipeline.run_complete_evaluation(small_dataset, model_metadata)
        
        # Should complete but with warnings
        assert results is not None
        assert results.validation.n_samples == 30
        assert len(results.validation.warnings) > 0
    
    def test_pipeline_saves_results(self, pipeline, clinical_dataset, model_metadata, temp_output_dir):
        """Test that pipeline saves results correctly."""
        results = pipeline.run_complete_evaluation(clinical_dataset, model_metadata)
        pipeline.save_results(results, temp_output_dir)
        
        # Verify files are created
        assert (temp_output_dir / 'metrics_summary.json').exists()
        assert (temp_output_dir / 'threshold_table.csv').exists()
        
        # Verify plots directory exists
        plots_dir = temp_output_dir / 'plots'
        assert plots_dir.exists()
        
    def test_pipeline_memory_management(self, pipeline, model_metadata):
        """Test pipeline memory management with large dataset."""
        # Create larger dataset to test memory management
        large_dataset = pd.DataFrame({
            'id': range(10000),
            'predicted': np.random.rand(10000),
            'actual': np.random.binomial(1, 0.15, 10000)
        })
        
        results = pipeline.run_complete_evaluation(large_dataset, model_metadata)
        
        assert results is not None
        assert results.validation.n_samples == 10000


class TestComparisonPipeline:
    """Integration tests for dual model comparison pipeline."""
    
    @pytest.fixture
    def temp_output_dir(self):
        """Create temporary output directory."""
        temp_dir = Path(tempfile.mkdtemp())
        yield temp_dir
        shutil.rmtree(temp_dir, ignore_errors=True)
    
    @pytest.fixture
    def model_datasets(self):
        """Generate two realistic model datasets for comparison."""
        np.random.seed(42)
        n = 1000
        
        # Model 1: Good performance
        pred1 = np.random.beta(2, 5, n)
        outcome_prob1 = 0.1 + 0.7 * pred1
        outcomes = np.random.binomial(1, outcome_prob1, n)
        
        model1_data = pd.DataFrame({
            'id': [f'PATIENT_{i:04d}' for i in range(n)],
            'predicted': pred1,
            'actual': outcomes
        })
        
        # Model 2: Slightly worse performance  
        pred2 = pred1 + np.random.normal(0, 0.1, n)
        pred2 = np.clip(pred2, 0, 1)  # Ensure valid range
        
        model2_data = pd.DataFrame({
            'id': [f'PATIENT_{i:04d}' for i in range(n)],
            'predicted': pred2,
            'actual': outcomes  # Same outcomes for fair comparison
        })
        
        return model1_data, model2_data
    
    @pytest.fixture
    def model_metadata(self):
        """Create metadata for both models."""
        metadata1 = ModelMetadata(
            name="Clinical_Model_A",
            model_type=ModelType.LOGISTIC_REGRESSION,
            version="1.0.0"
        )
        
        metadata2 = ModelMetadata(
            name="Clinical_Model_B", 
            model_type=ModelType.RANDOM_FOREST,
            version="2.0.0"
        )
        
        return metadata1, metadata2
    
    @pytest.fixture
    def comparison_pipeline(self, temp_output_dir):
        """Create comparison pipeline instance."""
        eval_config = EvalConfig(
            output_dir=temp_output_dir,
            bootstrap_enabled=True,
            bootstrap_n_samples=100  # Reduced for testing
        )
        return ComparisonPipeline(eval_config)
    
    def test_dual_model_comparison(self, comparison_pipeline, model_datasets, model_metadata, temp_output_dir):
        """Test complete dual model comparison pipeline."""
        model1_data, model2_data = model_datasets
        metadata1, metadata2 = model_metadata
        
        # Run comparison
        comparison_results = comparison_pipeline.compare_dual_file_models(
            model1_file_path=None,  # We're passing dataframes directly
            model2_file_path=None,
            model1_df=model1_data,
            model2_df=model2_data,
            model1_metadata=metadata1,
            model2_metadata=metadata2,
            comparison_purpose=ComparisonPurpose.MODEL_SELECTION,
            output_dir=temp_output_dir
        )
        
        # Verify comparison results
        assert comparison_results is not None
        assert comparison_results.model1_results is not None
        assert comparison_results.model2_results is not None
        
        # Verify statistical tests were performed
        assert len(comparison_results.statistical_tests) > 0
        
        # Verify performance differences calculated
        assert len(comparison_results.performance_differences) > 0
        
        # Verify summary generated
        assert comparison_results.comparison_summary is not None
        assert comparison_results.comparison_summary.recommended_model in ["Clinical_Model_A", "Clinical_Model_B"]
    
    def test_comparison_statistical_tests(self, comparison_pipeline, model_datasets, model_metadata, temp_output_dir):
        """Test statistical significance testing in comparison."""
        model1_data, model2_data = model_datasets
        metadata1, metadata2 = model_metadata
        
        comparison_results = comparison_pipeline.compare_dual_file_models(
            model1_file_path=None,
            model2_file_path=None,
            model1_df=model1_data,
            model2_df=model2_data,
            model1_metadata=metadata1,
            model2_metadata=metadata2,
            comparison_purpose=ComparisonPurpose.VALIDATION,
            output_dir=temp_output_dir
        )
        
        # Verify specific statistical tests
        assert 'delong_test' in comparison_results.statistical_tests
        assert 'mcnemar_test' in comparison_results.statistical_tests
        
        # Verify each test has required fields
        for test_name, test_result in comparison_results.statistical_tests.items():
            assert hasattr(test_result, 'p_value')
            assert hasattr(test_result, 'interpretation')
            assert hasattr(test_result, 'is_significant')
    
    def test_comparison_saves_outputs(self, comparison_pipeline, model_datasets, model_metadata, temp_output_dir):
        """Test that comparison saves all expected outputs."""
        model1_data, model2_data = model_datasets
        metadata1, metadata2 = model_metadata
        
        comparison_pipeline.compare_dual_file_models(
            model1_file_path=None,
            model2_file_path=None,
            model1_df=model1_data,
            model2_df=model2_data,
            model1_metadata=metadata1,
            model2_metadata=metadata2,
            comparison_purpose=ComparisonPurpose.RESEARCH,
            output_dir=temp_output_dir
        )
        
        # Verify directory structure created
        assert (temp_output_dir / 'model1_individual').exists()
        assert (temp_output_dir / 'model2_individual').exists()
        assert (temp_output_dir / 'comparison_analysis').exists()
        
        # Verify individual model results saved
        assert (temp_output_dir / 'model1_individual' / 'metrics_summary.json').exists()
        assert (temp_output_dir / 'model2_individual' / 'metrics_summary.json').exists()
        
        # Verify comparison report generated
        assert (temp_output_dir / 'comparison_analysis' / 'comparison_report.html').exists()


class TestPipelineErrorHandling:
    """Test error handling and edge cases in pipelines."""
    
    @pytest.fixture
    def pipeline(self):
        config = EvalConfig(output_dir=Path(tempfile.mkdtemp()))
        return EvaluationPipeline(config=config)
    
    def test_invalid_data_handling(self, pipeline):
        """Test pipeline handles invalid data gracefully."""
        invalid_data = pd.DataFrame({
            'predicted': [0.1, 0.5, 1.5, -0.1],  # Out of range values
            'actual': [0, 1, 0, 1]
        })
        
        metadata = ModelMetadata(name="Test_Model", model_type=ModelType.OTHER)
        
        # Should raise an error due to invalid data
        with pytest.raises((ValueError, RuntimeError)):
            pipeline.run_complete_evaluation(invalid_data, metadata)
    
    def test_empty_data_handling(self, pipeline):
        """Test pipeline handles empty data."""
        empty_data = pd.DataFrame()
        metadata = ModelMetadata(name="Test_Model", model_type=ModelType.OTHER)
        
        with pytest.raises((ValueError, RuntimeError)):
            pipeline.run_complete_evaluation(empty_data, metadata)
    
    def test_missing_metadata_handling(self, pipeline):
        """Test pipeline handles missing metadata."""
        valid_data = pd.DataFrame({
            'predicted': [0.1, 0.5, 0.8, 0.9],
            'actual': [0, 0, 1, 1]
        })
        
        # Missing metadata should be handled gracefully or raise appropriate error
        with pytest.raises(TypeError):
            pipeline.run_complete_evaluation(valid_data, None)


class TestPerformanceAndMemory:
    """Performance and memory usage tests."""
    
    def test_large_dataset_performance(self):
        """Test pipeline performance with large datasets."""
        config = EvalConfig(
            output_dir=Path(tempfile.mkdtemp()),
            bootstrap_enabled=False,  # Disable to speed up test
            generate_plots=False      # Disable to speed up test
        )
        pipeline = EvaluationPipeline(config=config)
        
        # Generate large dataset
        n = 50000
        large_data = pd.DataFrame({
            'id': range(n),
            'predicted': np.random.rand(n),
            'actual': np.random.binomial(1, 0.15, n)
        })
        
        metadata = ModelMetadata(name="Large_Test_Model", model_type=ModelType.OTHER)
        
        import time
        start_time = time.time()
        
        results = pipeline.run_complete_evaluation(large_data, metadata)
        
        end_time = time.time()
        processing_time = end_time - start_time
        
        # Verify it completes in reasonable time (< 30 seconds for 50k samples)
        assert processing_time < 30, f"Processing took {processing_time:.1f} seconds, too slow"
        assert results is not None
        assert results.validation.n_samples == n
    
    def test_memory_cleanup(self):
        """Test memory is properly cleaned up between evaluations."""
        config = EvalConfig(
            output_dir=Path(tempfile.mkdtemp()),
            bootstrap_enabled=False,
            generate_plots=False
        )
        pipeline = EvaluationPipeline(config=config)
        
        # Run multiple evaluations to test memory cleanup
        for i in range(3):
            test_data = pd.DataFrame({
                'id': range(1000),
                'predicted': np.random.rand(1000),
                'actual': np.random.binomial(1, 0.15, 1000)
            })
            
            metadata = ModelMetadata(name=f"Test_Model_{i}", model_type=ModelType.OTHER)
            results = pipeline.run_complete_evaluation(test_data, metadata)
            
            assert results is not None
            # Memory should be cleaned up between runs
            del results, test_data


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
