"""Unit tests for improved visualization functions."""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import tempfile
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from visualization import (
    apply_standard_layout,
    ensure_plots_directory,
    plot_metrics_evolution,
    plot_risk_stratification_performance,
    plot_clinical_decision_impact,
    create_threshold_heatmap,
    _save_figure,
    PLOT_SIZES,
    COLORS
)


class TestApplyStandardLayout:
    """Test the improved apply_standard_layout function."""
    
    def test_regular_plot_layout(self):
        """Test layout application to regular plots."""
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[1, 2, 3], y=[1, 4, 2]))
        
        result = apply_standard_layout(fig, "Test Plot", "default")
        
        # Check that it returns the figure
        assert isinstance(result, go.Figure)
        
        # Check title was set
        assert result.layout.title.text == "Test Plot"
        
        # Check dimensions match plot type
        assert result.layout.width == PLOT_SIZES['default'][0]
        assert result.layout.height == PLOT_SIZES['default'][1]
        
        # Check axis styling was applied (for regular plots)
        assert result.layout.xaxis.gridcolor is not None
        assert result.layout.yaxis.gridcolor is not None
    
    def test_subplot_layout(self):
        """Test layout application to subplots."""
        fig = make_subplots(rows=2, cols=2)
        fig.add_trace(go.Scatter(x=[1, 2], y=[1, 2]), row=1, col=1)
        
        result = apply_standard_layout(fig, "Dashboard Test", "dashboard")
        
        # Check dimensions
        assert result.layout.width == PLOT_SIZES['dashboard'][0]
        assert result.layout.height == PLOT_SIZES['dashboard'][1]
        
        # Subplot should have different margins
        assert result.layout.margin.t == 100  # More space for subplot titles
    
    def test_heatmap_layout(self):
        """Test layout application to heatmaps."""
        fig = go.Figure()
        fig.add_trace(go.Heatmap(z=[[1, 2], [3, 4]]))
        
        result = apply_standard_layout(fig, "Heatmap Test", "heatmap")
        
        # Check heatmap-specific margins
        assert result.layout.margin.l == 120  # More space for y-axis labels
        
        # Check dimensions
        assert result.layout.width == PLOT_SIZES['heatmap'][0]
        assert result.layout.height == PLOT_SIZES['heatmap'][1]


class TestDirectoryManagement:
    """Test directory creation and file saving."""
    
    def test_ensure_plots_directory(self):
        """Test plots directory creation."""
        with tempfile.TemporaryDirectory() as tmpdir:
            test_dir = Path(tmpdir)
            plots_dir = ensure_plots_directory(test_dir)
            
            assert plots_dir.exists()
            assert plots_dir.is_dir()
            assert plots_dir.name == "plots"
            assert plots_dir.parent == test_dir
    
    def test_save_figure_creates_directories(self):
        """Test that _save_figure creates necessary directories."""
        with tempfile.TemporaryDirectory() as tmpdir:
            test_dir = Path(tmpdir)
            output_file = test_dir / "subdir" / "test_plot.html"
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[1, 2, 3], y=[1, 4, 2]))
            
            # Should not raise an error and should create directories
            _save_figure(fig, output_file, save_png=False)
            
            assert output_file.exists()
            assert output_file.parent.exists()
            
            # The plots directory creation logic is handled in the function
            # Let's just verify the main functionality works


class TestVisualizationFunctions:
    """Test new visualization functions."""
    
    def create_sample_confusion_df(self):
        """Create sample confusion matrix dataframe."""
        return pd.DataFrame({
            'threshold': [0.1, 0.2, 0.3, 0.4, 0.5],
            'sensitivity': [0.95, 0.90, 0.85, 0.80, 0.75],
            'specificity': [0.20, 0.40, 0.60, 0.70, 0.80],
            'ppv': [0.15, 0.20, 0.30, 0.40, 0.50],
            'npv': [0.96, 0.95, 0.94, 0.93, 0.92]
        })
    
    def test_plot_metrics_evolution(self):
        """Test metrics evolution plot generation."""
        with tempfile.TemporaryDirectory() as tmpdir:
            confusion_df = self.create_sample_confusion_df()
            anchors = {'SENS95': 0.1, 'YOUDEN_OPT': 0.3}
            
            result = plot_metrics_evolution(
                confusion_df, anchors, Path(tmpdir), save_png=False
            )
            
            assert result.exists()
            assert result.suffix == ".html"
            assert "metrics_evolution" in result.name
    
    def test_plot_risk_stratification_performance(self):
        """Test risk stratification plot generation."""
        with tempfile.TemporaryDirectory() as tmpdir:
            np.random.seed(42)
            y_true = np.random.binomial(1, 0.1, 1000)
            y_pred = np.random.uniform(0, 1, 1000)
            
            result = plot_risk_stratification_performance(
                y_true, y_pred, Path(tmpdir), save_png=False
            )
            
            assert result.exists()
            assert result.suffix == ".html"
            assert "risk_stratification" in result.name
    
    def test_plot_clinical_decision_impact(self):
        """Test clinical decision impact plot generation."""
        with tempfile.TemporaryDirectory() as tmpdir:
            confusion_df = self.create_sample_confusion_df()
            anchors = {'SENS95': 0.1}
            
            result = plot_clinical_decision_impact(
                confusion_df, 0.1, anchors, Path(tmpdir), save_png=False
            )
            
            assert result.exists()
            assert result.suffix == ".html"
            assert "clinical_decision_impact" in result.name
    
    def test_create_threshold_heatmap(self):
        """Test threshold heatmap creation."""
        threshold_df = pd.DataFrame({
            'threshold': ['SENS95', 'YOUDEN_OPT', 'F1_OPT'],
            'sensitivity': [0.95, 0.85, 0.80],
            'specificity': [0.20, 0.60, 0.70],
            'ppv': [0.15, 0.30, 0.40],
            'npv': [0.96, 0.94, 0.93],
            'f1_score': [0.25, 0.45, 0.53],
            'youden_j': [0.15, 0.45, 0.50],
            'nns': [6.7, 3.3, 2.5]
        })
        
        fig = create_threshold_heatmap(
            threshold_df, 
            highlight_rows=['SENS95', 'YOUDEN_OPT'],
            model_name="Test Model"
        )
        
        assert isinstance(fig, go.Figure)
        # Check that the title contains the model name
        assert "Test Model" in fig.layout.title.text


class TestErrorHandling:
    """Test error handling and edge cases."""
    
    def test_apply_standard_layout_with_invalid_plot_type(self):
        """Test layout application with invalid plot type."""
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[1, 2, 3], y=[1, 4, 2]))
        
        # Should use default size for unknown plot type
        result = apply_standard_layout(fig, "Test", "unknown_type")
        
        assert result.layout.width == PLOT_SIZES['default'][0]
        assert result.layout.height == PLOT_SIZES['default'][1]
    
    def test_ensure_plots_directory_with_existing_directory(self):
        """Test plots directory creation when directory already exists."""
        with tempfile.TemporaryDirectory() as tmpdir:
            test_dir = Path(tmpdir)
            plots_dir = test_dir / "plots"
            plots_dir.mkdir()  # Create it first
            
            # Should not raise an error
            result = ensure_plots_directory(test_dir)
            assert result == plots_dir
            assert result.exists()
    
    def test_metrics_evolution_with_missing_columns(self):
        """Test metrics evolution with missing columns."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # DataFrame missing some expected columns
            confusion_df = pd.DataFrame({
                'threshold': [0.1, 0.2, 0.3],
                'sensitivity': [0.95, 0.90, 0.85],
                'specificity': [0.20, 0.40, 0.60],
                # Missing ppv and npv columns
            })
            
            # Should handle gracefully and generate plot with available data
            result = plot_metrics_evolution(
                confusion_df, {}, Path(tmpdir), save_png=False
            )
            
            assert result.exists()


class TestIntegration:
    """Integration tests for visualization improvements."""
    
    def test_complete_plot_generation_pipeline(self):
        """Test complete plot generation with improved functions."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            
            # Ensure plots directory
            plots_dir = ensure_plots_directory(output_dir)
            
            # Create sample data
            np.random.seed(42)
            y_true = np.random.binomial(1, 0.1, 1000)
            y_pred = np.random.uniform(0, 1, 1000)
            
            confusion_df = pd.DataFrame({
                'threshold': np.linspace(0, 1, 11),
                'sensitivity': np.linspace(1, 0, 11),
                'specificity': np.linspace(0, 1, 11),
                'ppv': np.random.uniform(0.1, 0.9, 11),
                'npv': np.random.uniform(0.8, 1.0, 11)
            })
            
            anchors = {'SENS95': 0.1, 'YOUDEN_OPT': 0.4}
            
            # Generate all plots
            plots = []
            plots.append(plot_metrics_evolution(confusion_df, anchors, output_dir, False))
            plots.append(plot_risk_stratification_performance(y_true, y_pred, output_dir, False))
            plots.append(plot_clinical_decision_impact(confusion_df, 0.1, anchors, output_dir, False))
            
            # Verify all plots were created
            for plot_path in plots:
                assert plot_path.exists()
                assert plot_path.suffix == ".html"
            
            # Verify plots directory was used correctly
            assert plots_dir.exists()
            
            # Check that files in plots/ directory exist
            plots_files = list(plots_dir.glob("*.html"))
            assert len(plots_files) >= 3  # At least the 3 we created


if __name__ == "__main__":
    pytest.main([__file__])
