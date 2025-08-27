"""Integration tests for comparison pipeline with real data."""

import pytest
import tempfile
import shutil
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime

from comparison_pipeline import ComparisonPipeline
from config import EvalConfig, ModelMetadata, ModelType, ComparisonMetadata, ComparisonType, ComparisonPurpose


class TestComparisonIntegration:
    """Integration tests for the complete comparison pipeline."""
    
    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for test outputs."""
        temp_dir = Path(tempfile.mkdtemp())
        yield temp_dir
        shutil.rmtree(temp_dir)
    
    @pytest.fixture
    def sample_data(self):
        """Generate realistic sample data for two models."""
        np.random.seed(42)
        n_samples = 1000
        
        # Generate true labels with realistic prevalence
        y_true = np.random.binomial(1, 0.15, n_samples)
        
        # Model 1: Random Forest (good but not perfect)
        # Better calibration, slightly lower discrimination
        rf_scores = np.random.beta(2, 6, n_samples)
        rf_scores[y_true == 1] = np.random.beta(4, 3, sum(y_true == 1))
        rf_scores = np.clip(rf_scores, 0.001, 0.999)
        
        # Model 2: XGBoost (higher discrimination, slightly worse calibration)
        # Higher AUC but potentially overconfident
        xgb_raw = np.random.beta(1.5, 8, n_samples)
        xgb_raw[y_true == 1] = np.random.beta(5, 2, sum(y_true == 1))
        # Apply slight miscalibration (overconfidence)
        xgb_scores = np.power(xgb_raw, 0.8)
        xgb_scores = np.clip(xgb_scores, 0.001, 0.999)
        
        # Create DataFrames with correct column names
        model1_data = pd.DataFrame({
            'actual': y_true,
            'predicted': rf_scores
        })
        
        model2_data = pd.DataFrame({
            'actual': y_true,
            'predicted': xgb_scores
        })
        
        return model1_data, model2_data
    
    @pytest.fixture
    def sample_files(self, temp_dir, sample_data):
        """Create sample CSV files for testing."""
        model1_data, model2_data = sample_data
        
        model1_file = temp_dir / "random_forest_predictions.csv"
        model2_file = temp_dir / "xgboost_predictions.csv"
        
        model1_data.to_csv(model1_file, index=False)
        model2_data.to_csv(model2_file, index=False)
        
        return model1_file, model2_file
    
    def test_full_comparison_pipeline(self, temp_dir, sample_files):
        """Test the complete comparison pipeline end-to-end."""
        model1_file, model2_file = sample_files
        output_dir = temp_dir / "comparison_results"
        
        # Create configuration
        config = EvalConfig(
            thresholds=[0.05, 0.10, 0.15, 0.20, 0.25, 0.30],
            sensitivity_target=0.95,
            n_bins=10,
            bootstrap_enabled=True,
            bootstrap_n_samples=100,  # Reduced for faster testing
            generate_plots=True,
            save_plots_as_png=True
        )
        
        # Create metadata
        model1_metadata = ModelMetadata(
            name="RandomForest_v1.2",
            model_type=ModelType.RANDOM_FOREST,
            version="1.2.0",
            n_features=25,
            training_samples=10000,
            evaluation_date=datetime.now()
        )
        
        model2_metadata = ModelMetadata(
            name="XGBoost_v2.1",
            model_type=ModelType.XGBOOST,
            version="2.1.0",
            n_features=30,
            training_samples=12000,
            evaluation_date=datetime.now()
        )
        
        comparison_metadata = ComparisonMetadata(
            model1_name="RandomForest_v1.2",
            model2_name="XGBoost_v2.1",
            comparison_type=ComparisonType.DUAL_FILE,
            comparison_purpose=ComparisonPurpose.MODEL_SELECTION,
            analyst_name="Integration Test",
            notes="End-to-end integration test with synthetic data"
        )
        
        # Run comparison
        pipeline = ComparisonPipeline(config, enable_statistical_tests=True)
        
        results = pipeline.run_dual_file_comparison(
            model1_file=model1_file,
            model1_metadata=model1_metadata,
            model2_file=model2_file,
            model2_metadata=model2_metadata,
            output_dir=output_dir,
            comparison_metadata=comparison_metadata
        )
        
        # Verify results structure
        assert results is not None
        assert results.model1_results is not None
        assert results.model2_results is not None
        assert results.comparison_metadata is not None
        assert results.comparison_summary is not None
        assert len(results.performance_differences) > 0
        assert len(results.statistical_tests) > 0
        
        # Verify report was generated and path stored
        assert results.report_path is not None
        assert results.report_path.exists()
        assert results.report_path.suffix == ".html"
        
        # Verify output structure
        assert output_dir.exists()
        assert (output_dir / "comparison_report.html").exists()
        assert (output_dir / "comparison_metadata.json").exists()
        assert (output_dir / "comparison_summary.json").exists()
        assert (output_dir / "performance_differences.csv").exists()
        
        # Verify individual model results
        assert (output_dir / "model1").exists()
        assert (output_dir / "model2").exists()
        
        # Verify plots were generated
        plots_dir = output_dir / "plots"
        assert plots_dir.exists()
        expected_plots = [
            "roc_comparison.html",
            "pr_comparison.html", 
            "decision_curve_comparison.html",
            "performance_difference_heatmap.html",
            "threshold_performance_matrix.html",
            "statistical_tests_display.html"
        ]
        
        for plot_file in expected_plots:
            plot_path = plots_dir / plot_file
            assert plot_path.exists(), f"Missing plot: {plot_file}"
            
        # Verify statistical tests were performed
        expected_tests = ["delong_test", "mcnemar_test", "bootstrap_auc"]
        for test_name in expected_tests:
            assert test_name in results.statistical_tests
            
        # Verify performance differences
        expected_metrics = ["roc_auc", "pr_auc", "brier_score"]
        for metric in expected_metrics:
            assert metric in results.performance_differences
            diff = results.performance_differences[metric]
            assert diff.metric_name == metric
            assert isinstance(diff.absolute_difference, float)
            assert isinstance(diff.model2_is_better, bool)
            
        # Verify report content (basic HTML validation)
        report_content = results.report_path.read_text()
        assert "Model Comparison Report" in report_content
        assert "RandomForest_v1.2" in report_content
        assert "XGBoost_v2.1" in report_content
        assert "Statistical Significance Tests" in report_content
        assert "Clinical Implementation Recommendations" in report_content
        
        print(f"✅ Integration test completed successfully!")
        print(f"📊 Report generated: {results.report_path}")
        print(f"📈 {len(results.statistical_tests)} statistical tests performed")
        print(f"🎯 {len(results.performance_differences)} performance differences calculated")
        
    def test_responsive_design_elements(self, temp_dir, sample_files):
        """Test that responsive design elements are present in generated report."""
        model1_file, model2_file = sample_files
        output_dir = temp_dir / "responsive_test"
        
        # Quick comparison without bootstrap for speed
        config = EvalConfig(
            generate_plots=True,
            bootstrap_enabled=False
        )
        
        model1_metadata = ModelMetadata(name="Model1", model_type=ModelType.OTHER)
        model2_metadata = ModelMetadata(name="Model2", model_type=ModelType.OTHER)
        comparison_metadata = ComparisonMetadata(
            model1_name="Model1",
            model2_name="Model2", 
            comparison_type=ComparisonType.DUAL_FILE,
            comparison_purpose=ComparisonPurpose.MODEL_SELECTION
        )
        
        pipeline = ComparisonPipeline(config, enable_statistical_tests=False)
        results = pipeline.run_dual_file_comparison(
            model1_file=model1_file,
            model1_metadata=model1_metadata,
            model2_file=model2_file,
            model2_metadata=model2_metadata,
            output_dir=output_dir,
            comparison_metadata=comparison_metadata
        )
        
        # Check responsive design elements in HTML
        html_content = results.report_path.read_text()
        
        # Verify viewport meta tag
        assert 'name="viewport"' in html_content
        assert 'width=device-width' in html_content
        
        # Verify responsive CSS
        responsive_elements = [
            "@media (max-width: 1200px)",
            "@media (max-width: 768px)", 
            "@media (max-width: 480px)",
            "grid-template-columns: 1fr",  # Mobile single column
            ".side-by-side",  # Side-by-side comparison elements
            "--model1-primary",  # Color scheme variables
            "--model2-primary"
        ]
        
        for element in responsive_elements:
            assert element in html_content, f"Missing responsive element: {element}"
            
        # Verify print styles
        assert "@media print" in html_content
        
        print("✅ Responsive design validation completed!")
