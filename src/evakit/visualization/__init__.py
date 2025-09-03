"""Visualization modules for model evaluation."""

from .plots import (
    plot_roc,
    plot_pr,
    plot_score_histograms,
    plot_reliability,
    plot_decision_curve,
    plot_confusion_matrix_slider,
    create_threshold_heatmap,
    create_clinical_impact_heatmap,
    plot_metrics_evolution,
    plot_risk_stratification_performance,
    plot_clinical_decision_impact,
    ensure_plots_directory,
)
from .static import StaticPlotGenerator
from .comparison import (
    plot_roc_comparison,
    plot_pr_comparison, 
    plot_decision_curve_comparison,
    create_performance_difference_heatmap,
    create_threshold_performance_matrix,
    create_statistical_tests_display,
)

__all__ = [
    "StaticPlotGenerator",
    "plot_roc", "plot_pr", "plot_score_histograms", "plot_reliability", "plot_decision_curve", 
    "plot_confusion_matrix_slider", "create_threshold_heatmap", "create_clinical_impact_heatmap", 
    "plot_metrics_evolution", "plot_risk_stratification_performance", "plot_clinical_decision_impact", 
    "ensure_plots_directory",
    "plot_roc_comparison", "plot_pr_comparison", "plot_decision_curve_comparison",
    "create_performance_difference_heatmap", "create_threshold_performance_matrix", 
    "create_statistical_tests_display",
]
