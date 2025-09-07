"""Comparison visualization helpers for EvaKit model comparison.

This module provides visualization functions specifically for comparing two models:
- Combined plots (ROC, PR, Decision Curves) showing both models
- Comparison-specific visualizations (performance difference heatmaps, threshold matrices)  
- Statistical results visualization (significance test displays)

All visualizations maintain consistency with the single-model visualization design system.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Import design system from existing visualization module
from .plots import (
    COLORS, PLOT_SIZES, PLOT_CONFIG, TRACE_STYLES, HEATMAP_COLORSCALES,
    apply_standard_layout, _save_figure, ensure_plots_directory
)
from ..config import EvaluationResults, StatisticalTestResult

logger = logging.getLogger(__name__)

# ============================================================================
# COMPARISON COLOR SCHEME
# ============================================================================

# Extend the existing color scheme for dual-model comparisons
COMPARISON_COLORS = {
    'model1': COLORS['primary'],       # Blue for Model 1
    'model2': COLORS['warning'],       # Orange for Model 2
    'model1_ci': 'rgba(0, 102, 204, 0.2)',   # Light blue for Model 1 CI
    'model2_ci': 'rgba(243, 156, 18, 0.2)',  # Light orange for Model 2 CI
    'difference_positive': COLORS['success'],  # Green for positive differences
    'difference_negative': COLORS['danger'],   # Red for negative differences
    'significance': '#8e44ad',         # Purple for significance indicators
    'neutral': COLORS['gray'],         # Gray for neutral/reference
}

# Plot size configurations for comparison plots
COMPARISON_PLOT_SIZES = {
    'comparison_roc': (800, 600),      # Wider for dual curves
    'comparison_pr': (800, 600),       # Wider for dual curves  
    'comparison_decision': (900, 600),  # Wider for dual curves + annotations
    'performance_heatmap': (1000, 700), # Large for detailed matrices
    'statistical_display': (800, 500),  # Medium for test result displays
    'side_by_side': (1200, 500),       # Wide for side-by-side plots
}

# Update plot sizes with comparison-specific sizes
PLOT_SIZES.update(COMPARISON_PLOT_SIZES)


# ============================================================================
# COMBINED PLOT FUNCTIONS
# ============================================================================

def plot_roc_comparison(
    results1: EvaluationResults,
    results2: EvaluationResults,
    statistical_test_result: Optional[StatisticalTestResult] = None,
    output_dir: Path = Path("."),
    save_png: bool = True,
    anchors1: Optional[Dict[str, float]] = None,
    anchors2: Optional[Dict[str, float]] = None,
) -> Path:
    """Generate comparative ROC curves with statistical annotations.
    
    Args:
        results1: Evaluation results from model 1
        results2: Evaluation results from model 2
        statistical_test_result: DeLong test result (optional)
        output_dir: Directory to save the plot
        save_png: Whether to save PNG version
        anchors1: Threshold anchors for model 1 (optional)
        anchors2: Threshold anchors for model 2 (optional)
        
    Returns:
        Path to the saved HTML file
    """
    fig = go.Figure()
    
    # Extract ROC data
    fpr1 = results1.discrimination.roc_curve["fpr"]
    tpr1 = results1.discrimination.roc_curve["tpr"]
    auc1 = results1.discrimination.roc_auc
    
    fpr2 = results2.discrimination.roc_curve["fpr"]
    tpr2 = results2.discrimination.roc_curve["tpr"]
    auc2 = results2.discrimination.roc_auc
    
    # Add bootstrap confidence intervals if available
    tpr1_lower = results1.discrimination.roc_curve.get("tpr_lower")
    tpr1_upper = results1.discrimination.roc_curve.get("tpr_upper")
    tpr2_lower = results2.discrimination.roc_curve.get("tpr_lower")
    tpr2_upper = results2.discrimination.roc_curve.get("tpr_upper")
    
    # Model 1 confidence band
    if tpr1_lower is not None and tpr1_upper is not None:
        try:
            fpr1_array = np.asarray(fpr1)
            tpr1_lower_array = np.asarray(tpr1_lower)
            tpr1_upper_array = np.asarray(tpr1_upper)
            
            if len(tpr1_lower_array) == len(fpr1_array):
                fig.add_trace(go.Scatter(
                    x=np.concatenate([fpr1_array, fpr1_array[::-1]]),
                    y=np.concatenate([tpr1_upper_array, tpr1_lower_array[::-1]]),
                    fill="toself",
                    fillcolor=COMPARISON_COLORS['model1_ci'],
                    line=dict(width=0),
                    name=f"{results1.metadata.name} 95% CI",
                    showlegend=True,
                    hoverinfo="skip",
                    legendgroup="model1"
                ))
        except Exception as e:
            logger.warning(f"Could not add Model 1 ROC confidence bands: {e}")
    
    # Model 2 confidence band
    if tpr2_lower is not None and tpr2_upper is not None:
        try:
            fpr2_array = np.asarray(fpr2)
            tpr2_lower_array = np.asarray(tpr2_lower)
            tpr2_upper_array = np.asarray(tpr2_upper)
            
            if len(tpr2_lower_array) == len(fpr2_array):
                fig.add_trace(go.Scatter(
                    x=np.concatenate([fpr2_array, fpr2_array[::-1]]),
                    y=np.concatenate([tpr2_upper_array, tpr2_lower_array[::-1]]),
                    fill="toself",
                    fillcolor=COMPARISON_COLORS['model2_ci'],
                    line=dict(width=0),
                    name=f"{results2.metadata.name} 95% CI",
                    showlegend=True,
                    hoverinfo="skip",
                    legendgroup="model2"
                ))
        except Exception as e:
            logger.warning(f"Could not add Model 2 ROC confidence bands: {e}")
    
    # Model 1 ROC curve
    fig.add_trace(go.Scatter(
        x=fpr1, 
        y=tpr1, 
        mode="lines",
        line=dict(color=COMPARISON_COLORS['model1'], width=3),
        name=f"{results1.metadata.name} (AUC={auc1:.3f})",
        hovertemplate="FPR: %{x:.3f}<br>TPR: %{y:.3f}<extra></extra>",
        legendgroup="model1"
    ))
    
    # Model 2 ROC curve
    fig.add_trace(go.Scatter(
        x=fpr2, 
        y=tpr2, 
        mode="lines",
        line=dict(color=COMPARISON_COLORS['model2'], width=3),
        name=f"{results2.metadata.name} (AUC={auc2:.3f})",
        hovertemplate="FPR: %{x:.3f}<br>TPR: %{y:.3f}<extra></extra>",
        legendgroup="model2"
    ))
    
    # Reference line (random classifier)
    fig.add_trace(go.Scatter(
        x=[0, 1], 
        y=[0, 1], 
        mode="lines",
        line=TRACE_STYLES['reference_line'],
        name="Random",
        hoverinfo="skip"
    ))
    
    # Add threshold anchors if provided
    _add_threshold_anchors(fig, anchors1, COMPARISON_COLORS['model1'], f"{results1.metadata.name}")
    _add_threshold_anchors(fig, anchors2, COMPARISON_COLORS['model2'], f"{results2.metadata.name}")
    
    # Create title with statistical test information
    auc_diff = auc2 - auc1
    title_parts = [f"ROC Comparison: {results1.metadata.name} vs {results2.metadata.name}"]
    title_parts.append(f"<br><sub>AUC Difference: {auc_diff:+.3f}")
    
    if statistical_test_result and statistical_test_result.p_value is not None:
        significance = "***" if statistical_test_result.p_value < 0.001 else "**" if statistical_test_result.p_value < 0.01 else "*" if statistical_test_result.p_value < 0.05 else "ns"
        title_parts.append(f" (p={statistical_test_result.p_value:.3f}{significance})")
    
    title_parts.append("</sub>")
    title = "".join(title_parts)
    
    apply_standard_layout(fig, title, "comparison_roc")
    fig.update_layout(
        xaxis=dict(title="False Positive Rate", range=[0, 1.05], tickformat=".2f", constrain="domain"), 
        yaxis=dict(title="True Positive Rate", range=[0, 1.05], tickformat=".2f", scaleanchor="x", scaleratio=1)
    )
    fig.update_layout(legend=dict(x=0.65, y=0.15, bgcolor="rgba(255,255,255,0.9)", bordercolor=COLORS['light_gray'], borderwidth=1))

    path = Path(output_dir) / "roc_comparison.html"
    _save_figure(fig, path, save_png)
    return path


def plot_pr_comparison(
    results1: EvaluationResults,
    results2: EvaluationResults,
    statistical_test_result: Optional[StatisticalTestResult] = None,
    output_dir: Path = Path("."),
    save_png: bool = True,
    anchors1: Optional[Dict[str, float]] = None,
    anchors2: Optional[Dict[str, float]] = None,
) -> Path:
    """Generate comparative Precision-Recall curves with statistical annotations.
    
    Args:
        results1: Evaluation results from model 1
        results2: Evaluation results from model 2
        statistical_test_result: Statistical test result for PR comparison (optional)
        output_dir: Directory to save the plot
        save_png: Whether to save PNG version
        anchors1: Threshold anchors for model 1 (optional)
        anchors2: Threshold anchors for model 2 (optional)
        
    Returns:
        Path to the saved HTML file
    """
    fig = go.Figure()
    
    # Extract PR data
    precision1 = results1.discrimination.pr_curve["precision"]
    recall1 = results1.discrimination.pr_curve["recall"]
    pr_auc1 = results1.discrimination.pr_auc
    
    precision2 = results2.discrimination.pr_curve["precision"]
    recall2 = results2.discrimination.pr_curve["recall"]
    pr_auc2 = results2.discrimination.pr_auc
    
    # Get prevalence (should be the same for both models in a fair comparison)
    prevalence = results1.validation.prevalence
    
    # Add bootstrap confidence intervals if available
    precision1_lower = results1.discrimination.pr_curve.get("precision_lower")
    precision1_upper = results1.discrimination.pr_curve.get("precision_upper")
    precision2_lower = results2.discrimination.pr_curve.get("precision_lower")
    precision2_upper = results2.discrimination.pr_curve.get("precision_upper")
    
    # Model 1 confidence band
    if precision1_lower is not None and precision1_upper is not None:
        try:
            recall1_array = np.asarray(recall1)
            precision1_lower_array = np.asarray(precision1_lower)
            precision1_upper_array = np.asarray(precision1_upper)
            
            if len(precision1_lower_array) == len(recall1_array):
                fig.add_trace(go.Scatter(
                    x=np.concatenate([recall1_array, recall1_array[::-1]]),
                    y=np.concatenate([precision1_upper_array, precision1_lower_array[::-1]]),
                    fill="toself",
                    fillcolor=COMPARISON_COLORS['model1_ci'],
                    line=dict(width=0),
                    name=f"{results1.metadata.name} 95% CI",
                    showlegend=True,
                    hoverinfo="skip",
                    legendgroup="model1"
                ))
        except Exception as e:
            logger.warning(f"Could not add Model 1 PR confidence bands: {e}")
    
    # Model 2 confidence band
    if precision2_lower is not None and precision2_upper is not None:
        try:
            recall2_array = np.asarray(recall2)
            precision2_lower_array = np.asarray(precision2_lower)
            precision2_upper_array = np.asarray(precision2_upper)
            
            if len(precision2_lower_array) == len(recall2_array):
                fig.add_trace(go.Scatter(
                    x=np.concatenate([recall2_array, recall2_array[::-1]]),
                    y=np.concatenate([precision2_upper_array, precision2_lower_array[::-1]]),
                    fill="toself",
                    fillcolor=COMPARISON_COLORS['model2_ci'],
                    line=dict(width=0),
                    name=f"{results2.metadata.name} 95% CI",
                    showlegend=True,
                    hoverinfo="skip",
                    legendgroup="model2"
                ))
        except Exception as e:
            logger.warning(f"Could not add Model 2 PR confidence bands: {e}")
    
    # Model 1 PR curve
    fig.add_trace(go.Scatter(
        x=recall1, 
        y=precision1, 
        mode="lines",
        line=dict(color=COMPARISON_COLORS['model1'], width=3),
        name=f"{results1.metadata.name} (AUC={pr_auc1:.3f})",
        hovertemplate="Recall: %{x:.3f}<br>Precision: %{y:.3f}<extra></extra>",
        legendgroup="model1"
    ))
    
    # Model 2 PR curve
    fig.add_trace(go.Scatter(
        x=recall2, 
        y=precision2, 
        mode="lines",
        line=dict(color=COMPARISON_COLORS['model2'], width=3),
        name=f"{results2.metadata.name} (AUC={pr_auc2:.3f})",
        hovertemplate="Recall: %{x:.3f}<br>Precision: %{y:.3f}<extra></extra>",
        legendgroup="model2"
    ))
    
    # Baseline (prevalence)
    fig.add_trace(go.Scatter(
        x=[0, 1], 
        y=[prevalence, prevalence], 
        mode="lines",
        line=TRACE_STYLES['reference_line'],
        name=f"Baseline ({prevalence:.3f})",
        hoverinfo="skip"
    ))
    
    # Create title with difference information
    pr_auc_diff = pr_auc2 - pr_auc1
    title_parts = [f"PR Comparison: {results1.metadata.name} vs {results2.metadata.name}"]
    title_parts.append(f"<br><sub>PR-AUC Difference: {pr_auc_diff:+.3f}")
    
    if statistical_test_result and statistical_test_result.p_value is not None:
        significance = "***" if statistical_test_result.p_value < 0.001 else "**" if statistical_test_result.p_value < 0.01 else "*" if statistical_test_result.p_value < 0.05 else "ns"
        title_parts.append(f" (p={statistical_test_result.p_value:.3f}{significance})")
    
    title_parts.append("</sub>")
    title = "".join(title_parts)

    apply_standard_layout(fig, title, "comparison_pr")
    fig.update_layout(
        xaxis=dict(title="Recall (Sensitivity)", range=[0, 1.05], tickformat=".2f"), 
        yaxis=dict(title="Precision (PPV)", range=[0, 1.05], tickformat=".2f")
    )
    fig.update_layout(legend=dict(x=0.02, y=0.98, bgcolor="rgba(255,255,255,0.9)", bordercolor=COLORS['light_gray'], borderwidth=1))

    path = Path(output_dir) / "pr_comparison.html"
    _save_figure(fig, path, save_png)
    return path


def plot_decision_curve_comparison(
    results1: EvaluationResults,
    results2: EvaluationResults,
    statistical_test_result: Optional[StatisticalTestResult] = None,
    output_dir: Path = Path("."),
    save_png: bool = True,
    anchors1: Optional[Dict[str, float]] = None,
    anchors2: Optional[Dict[str, float]] = None,
) -> Path:
    """Generate comparative decision curve analysis plot.
    
    Args:
        results1: Evaluation results from model 1
        results2: Evaluation results from model 2
        statistical_test_result: Net benefit comparison test result (optional)
        output_dir: Directory to save the plot
        save_png: Whether to save PNG version
        anchors1: Threshold anchors for model 1 (optional)
        anchors2: Threshold anchors for model 2 (optional)
        
    Returns:
        Path to the saved HTML file
    """
    fig = go.Figure()
    
    # Extract decision curve data (handle different column naming conventions)
    dc1 = results1.decision_curve
    dc2 = results2.decision_curve
    
    threshold_col = "threshold" if "threshold" in dc1 else "thresholds"
    net_benefit_col = "net_benefit_model" if "net_benefit_model" in dc1 else "net_benefit"
    treat_all_col = "net_benefit_all" if "net_benefit_all" in dc1 else "treat_all"
    
    # Model 1 net benefit
    fig.add_trace(go.Scatter(
        x=dc1[threshold_col],
        y=dc1[net_benefit_col],
        mode="lines",
        name=f"{results1.metadata.name}",
        line=dict(color=COMPARISON_COLORS['model1'], width=3),
        hovertemplate="Threshold: %{x:.3f}<br>Net Benefit: %{y:.3f}<extra></extra>",
        legendgroup="model1"
    ))
    
    # Model 2 net benefit
    fig.add_trace(go.Scatter(
        x=dc2[threshold_col],
        y=dc2[net_benefit_col],
        mode="lines",
        name=f"{results2.metadata.name}",
        line=dict(color=COMPARISON_COLORS['model2'], width=3),
        hovertemplate="Threshold: %{x:.3f}<br>Net Benefit: %{y:.3f}<extra></extra>",
        legendgroup="model2"
    ))
    
    # Treat all (use data from model 1, should be the same for both)
    fig.add_trace(go.Scatter(
        x=dc1[threshold_col],
        y=dc1[treat_all_col],
        mode="lines",
        name="Treat All",
        line=dict(color=COMPARISON_COLORS['neutral'], width=2, dash="dash"),
        hovertemplate="Threshold: %{x:.3f}<br>Net Benefit: %{y:.3f}<extra></extra>"
    ))
    
    # Treat none (always 0)
    fig.add_trace(go.Scatter(
        x=dc1[threshold_col],
        y=[0] * len(dc1[threshold_col]),
        mode="lines",
        name="Treat None",
        line=dict(color=COMPARISON_COLORS['neutral'], width=2, dash="dot"),
        hovertemplate="Threshold: %{x:.3f}<br>Net Benefit: %{y:.3f}<extra></extra>"
    ))

    # Add threshold anchors with smart positioning
    _add_decision_curve_anchors(fig, anchors1, COMPARISON_COLORS['model1'], 0.9)
    _add_decision_curve_anchors(fig, anchors2, COMPARISON_COLORS['model2'], 0.8)
    
    # Add superior range annotation if available from statistical test
    if (statistical_test_result and 
        statistical_test_result.confidence_interval and 
        'superior_range_start' in statistical_test_result.confidence_interval):
        
        range_start = statistical_test_result.confidence_interval['superior_range_start']
        range_end = statistical_test_result.confidence_interval['superior_range_end']
        
        if range_start > 0:  # Model 2 has superior range
            fig.add_vrect(
                x0=range_start, x1=range_end,
                fillcolor=COMPARISON_COLORS['model2_ci'],
                opacity=0.3,
                layer="below",
                line_width=0,
                annotation_text=f"{results2.metadata.name} Superior",
                annotation_position="top left"
            )
    
    # Create title with statistical test information
    title_parts = [f"Decision Curve Comparison: {results1.metadata.name} vs {results2.metadata.name}"]
    
    if statistical_test_result:
        effect_size = statistical_test_result.effect_size
        title_parts.append(f"<br><sub>Net Benefit Difference: {effect_size:+.4f}")
        
        if statistical_test_result.is_significant:
            title_parts.append(" (Significant)")
        else:
            title_parts.append(" (Not Significant)")
        
        title_parts.append("</sub>")
    
    title = "".join(title_parts)

    apply_standard_layout(fig, title, "comparison_decision")
    
    # Calculate intelligent y-axis range for comparison
    all_nb_values = np.concatenate([np.asarray(dc1[net_benefit_col]), np.asarray(dc2[net_benefit_col])])
    all_treat_all = np.asarray(dc1[treat_all_col])
    
    max_nb = all_nb_values.max()
    min_nb = all_nb_values.min()
    reasonable_treat_all = all_treat_all[all_treat_all > -0.5]
    min_treat_all = reasonable_treat_all.min() if len(reasonable_treat_all) > 0 else -0.1
    
    y_max = max(max_nb * 1.1, 0.1)
    y_min = min(min_nb * 1.1, min_treat_all * 1.1, -0.1)
    
    fig.update_layout(
        xaxis=dict(
            title="Threshold Probability", 
            range=[0, 1], 
            tickformat=".2f",
            tickmode="linear",
            dtick=0.1,
            showgrid=True,
            gridcolor=COLORS['light_gray']
        ), 
        yaxis=dict(
            title="Net Benefit", 
            range=[y_min, y_max],
            tickformat=".3f",
            showgrid=True,
            gridcolor=COLORS['light_gray']
        )
    )
    
    # Position legend to avoid annotation overlap
    fig.update_layout(legend=dict(
        x=0.98, 
        y=0.02, 
        xanchor="right",
        yanchor="bottom",
        bgcolor="rgba(255,255,255,0.9)", 
        bordercolor=COLORS['light_gray'], 
        borderwidth=1
    ))

    path = Path(output_dir) / "decision_curve_comparison.html"
    _save_figure(fig, path, save_png)
    return path


# ============================================================================
# COMPARISON-SPECIFIC VISUALIZATIONS
# ============================================================================

def plot_calibration_comparison(
    results1: EvaluationResults,
    results2: EvaluationResults,
    output_dir: Path = Path("."),
    save_png: bool = True,
) -> Path:
    """Generate unified calibration plot with both models on the same axes.
    
    Args:
        results1: Evaluation results from model 1
        results2: Evaluation results from model 2
        output_dir: Directory to save the plot
        save_png: Whether to save PNG version
        
    Returns:
        Path to the saved HTML file
    """
    fig = go.Figure()
    
    # Perfect calibration line (diagonal)
    fig.add_trace(go.Scatter(
        x=[0, 1], 
        y=[0, 1], 
        mode="lines",
        line=dict(color='gray', width=2, dash='dash'),
        name="Perfect Calibration",
        showlegend=True
    ))
    
    # Extract calibration data for both models
    deciles1 = results1.calibration.deciles
    deciles2 = results2.calibration.deciles
    
    if deciles1 and 'mean_predicted' in deciles1 and 'mean_observed' in deciles1:
        # Model 1 calibration curve
        fig.add_trace(go.Scatter(
            x=deciles1["mean_predicted"], 
            y=deciles1["mean_observed"],
            mode="markers+lines",
            name=results1.metadata.name,
            marker=dict(size=8, color=COMPARISON_COLORS['model1']),
            line=dict(color=COMPARISON_COLORS['model1'], width=3),
            customdata=deciles1["n"],
            hovertemplate=f"<b>{results1.metadata.name}</b><br>" +
                         "Mean Predicted: %{x:.3f}<br>" +
                         "Observed Rate: %{y:.3f}<br>" +
                         "N: %{customdata}<extra></extra>",
        ))
        
        # Model 1 confidence bands if available
        if 'lower_ci' in deciles1 and 'upper_ci' in deciles1:
            x_band = list(deciles1['mean_predicted']) + list(deciles1['mean_predicted'][::-1])
            y_band = list(deciles1['upper_ci']) + list(deciles1['lower_ci'][::-1])
            fig.add_trace(go.Scatter(
                x=x_band,
                y=y_band,
                fill='toself',
                fillcolor=COMPARISON_COLORS['model1_ci'],
                line=dict(width=0),
                name=f'{results1.metadata.name} 95% CI',
                showlegend=True,
                hoverinfo='skip'
            ))
    
    if deciles2 and 'mean_predicted' in deciles2 and 'mean_observed' in deciles2:
        # Model 2 calibration curve
        fig.add_trace(go.Scatter(
            x=deciles2["mean_predicted"], 
            y=deciles2["mean_observed"],
            mode="markers+lines",
            name=results2.metadata.name,
            marker=dict(size=8, color=COMPARISON_COLORS['model2']),
            line=dict(color=COMPARISON_COLORS['model2'], width=3),
            customdata=deciles2["n"],
            hovertemplate=f"<b>{results2.metadata.name}</b><br>" +
                         "Mean Predicted: %{x:.3f}<br>" +
                         "Observed Rate: %{y:.3f}<br>" +
                         "N: %{customdata}<extra></extra>",
        ))
        
        # Model 2 confidence bands if available
        if 'lower_ci' in deciles2 and 'upper_ci' in deciles2:
            x_band = list(deciles2['mean_predicted']) + list(deciles2['mean_predicted'][::-1])
            y_band = list(deciles2['upper_ci']) + list(deciles2['lower_ci'][::-1])
            fig.add_trace(go.Scatter(
                x=x_band,
                y=y_band,
                fill='toself',
                fillcolor=COMPARISON_COLORS['model2_ci'],
                line=dict(width=0),
                name=f'{results2.metadata.name} 95% CI',
                showlegend=True,
                hoverinfo='skip'
            ))
    
    # Layout configuration
    fig.update_layout(
        title={
            'text': f"Unified Calibration Plot Comparison<br><sub>{results1.metadata.name} vs {results2.metadata.name}</sub>",
            'x': 0.5,
            'font': {'size': 16, 'family': 'Arial, sans-serif'}
        },
        xaxis=dict(
            title="Mean Predicted Probability",
            range=[0, 1],
            constrain="domain"
        ),
        yaxis=dict(
            title="Observed Event Rate", 
            range=[0, 1],
            scaleanchor="x",
            scaleratio=1
        ),
        width=650,
        height=650,
        legend=dict(
            x=0.02,
            y=0.98,
            bgcolor='rgba(255,255,255,0.8)',
            bordercolor='rgba(0,0,0,0.1)',
            borderwidth=1
        ),


    )
    
    # Apply standard layout
    apply_standard_layout(fig)
    
    # Save plot
    ensure_plots_directory(output_dir)
    output_path = output_dir / "calibration_comparison.html"
    _save_figure(fig, output_path, save_png)
    
    logger.info(f"Unified calibration plot saved to {output_path}")
    return output_path


def create_performance_difference_heatmap(
    performance_differences: Dict[str, Any],
    statistical_tests: Dict[str, StatisticalTestResult],
    output_dir: Path = Path("."),
    save_png: bool = True,
) -> Path:
    """Create heatmap showing performance differences with significance indicators.
    
    Args:
        performance_differences: Dictionary of PerformanceDifference objects
        statistical_tests: Dictionary of StatisticalTestResult objects
        output_dir: Directory to save the plot
        save_png: Whether to save PNG version
        
    Returns:
        Path to the saved HTML file
    """
    # Extract data for the heatmap
    metrics = []
    model1_values = []
    model2_values = []
    differences = []
    significances = []
    interpretations = []
    
    for metric_name, perf_diff in performance_differences.items():
        # Find corresponding statistical test
        stat_test = None
        test_mapping = {
            'roc_auc': 'delong_test',
            'pr_auc': 'bootstrap_auc',
            'brier_score': 'bootstrap_brier',
            'calibration_intercept': 'calibration_comparison',
            'calibration_slope': 'calibration_comparison',
        }
        
        test_key = test_mapping.get(metric_name)
        if test_key and test_key in statistical_tests:
            stat_test = statistical_tests[test_key]
        
        # Ensure values are numeric (defensive programming)
        try:
            model1_val = float(perf_diff.model1_value) if perf_diff.model1_value is not None else 0.0
            model2_val = float(perf_diff.model2_value) if perf_diff.model2_value is not None else 0.0
            abs_diff = float(perf_diff.absolute_difference) if perf_diff.absolute_difference is not None else 0.0
        except (ValueError, TypeError) as e:
            logger.warning(f"Non-numeric value in {metric_name}: {e}. Skipping.")
            continue
        
        metrics.append(perf_diff.metric_name)
        model1_values.append(model1_val)
        model2_values.append(model2_val)
        differences.append(abs_diff)
        significances.append(stat_test.is_significant if stat_test else False)
        interpretations.append(perf_diff.clinical_significance or "No assessment")
    
    # Create the figure with subplots for different value types
    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=("Model 1 Values", "Model 2 Values", "Differences"),
        horizontal_spacing=0.15,
        column_widths=[0.3, 0.3, 0.4]
    )
    
    # Model 1 values heatmap
    fig.add_trace(
        go.Heatmap(
            z=np.array(model1_values).reshape(-1, 1),
            y=metrics,
            x=["Value"],
            text=[[f"{val:.3f}"] for val in model1_values],
            texttemplate='%{text}',
            colorscale=[[0, COMPARISON_COLORS['model1']], [1, COMPARISON_COLORS['model1']]],
            showscale=False,
            hovertemplate='<b>%{y}</b><br>Model 1: %{z:.3f}<extra></extra>'
        ),
        row=1, col=1
    )
    
    # Model 2 values heatmap
    fig.add_trace(
        go.Heatmap(
            z=np.array(model2_values).reshape(-1, 1),
            y=metrics,
            x=["Value"],
            text=[[f"{val:.3f}"] for val in model2_values],
            texttemplate='%{text}',
            colorscale=[[0, COMPARISON_COLORS['model2']], [1, COMPARISON_COLORS['model2']]],
            showscale=False,
            hovertemplate='<b>%{y}</b><br>Model 2: %{z:.3f}<extra></extra>'
        ),
        row=1, col=2
    )
    
    # Differences heatmap with significance and clinical interpretation
    diff_colors = []
    diff_texts = []
    for i, (diff, sig, interp) in enumerate(zip(differences, significances, interpretations)):
        # Color based on direction and significance
        if sig:
            color = COMPARISON_COLORS['difference_positive'] if diff > 0 else COMPARISON_COLORS['difference_negative']
        else:
            color = COMPARISON_COLORS['neutral']
        diff_colors.append(color)
        
        # Text with significance indicator
        sig_symbol = "***" if sig else ""
        diff_texts.append(f"{diff:+.3f}{sig_symbol}<br>{interp}")
    
    # Create custom colorscale for differences
    z_diff_normalized = []
    max_abs_diff = max(abs(d) for d in differences) if differences else 1
    for diff in differences:
        # Normalize to [-1, 1] range for colorscale
        z_diff_normalized.append(diff / max_abs_diff if max_abs_diff > 0 else 0)
    
    fig.add_trace(
        go.Heatmap(
            z=np.array(z_diff_normalized).reshape(-1, 1),
            y=metrics,
            x=["Difference"],
            text=[[text] for text in diff_texts],
            texttemplate='%{text}',
            colorscale=HEATMAP_COLORSCALES['diverging'],
            showscale=True,
            colorbar=dict(title="Difference", x=1.02),
            hovertemplate='<b>%{y}</b><br>Difference: %{text}<extra></extra>'
        ),
        row=1, col=3
    )

    apply_standard_layout(fig, "Performance Comparison Matrix", "performance_heatmap")
    
    # Update subplot titles and remove axis titles that aren't needed
    fig.update_xaxes(showticklabels=False, row=1, col=1)
    fig.update_xaxes(showticklabels=False, row=1, col=2)
    fig.update_xaxes(showticklabels=False, row=1, col=3)
    
    # Ensure y-axis labels only show on the leftmost plot
    fig.update_yaxes(showticklabels=True, row=1, col=1)
    fig.update_yaxes(showticklabels=False, row=1, col=2)
    fig.update_yaxes(showticklabels=False, row=1, col=3)

    path = Path(output_dir) / "performance_difference_heatmap.html"
    _save_figure(fig, path, save_png)
    return path




# ============================================================================
# STATISTICAL RESULTS VISUALIZATION
# ============================================================================



# ============================================================================
# HELPER FUNCTIONS
# ============================================================================


def _add_threshold_anchors(
    fig: go.Figure, 
    anchors: Optional[Dict[str, float]], 
    color: str, 
    model_name: str
) -> None:
    """Add threshold anchor points to ROC/PR curves."""
    if not anchors:
        return
    
    # This would require y_true and y_pred to calculate actual points
    # For now, we'll skip the implementation as it requires additional data
    # In a full implementation, this would calculate and add marker points
    pass


def _add_decision_curve_anchors(
    fig: go.Figure, 
    anchors: Optional[Dict[str, float]], 
    color: str, 
    y_position: float
) -> None:
    """Add threshold anchor lines to decision curves."""
    if not anchors:
        return
        
    for label, val in anchors.items():
        if val is not None and 0 <= val <= 1:
            clean_label = label.replace("_OPT", "").replace("_", " ").title()
            
            fig.add_vline(
                x=val,
                line=dict(color=color, width=1, dash="dash", opacity=0.7),
                annotation=dict(
                    text=clean_label,
                    textangle=-90,
                    x=val,
                    xref="x",
                    y=y_position,
                    yref="paper",
                    xanchor="right",
                    yanchor="bottom",
                    font=dict(size=9, color=color),
                    bgcolor="rgba(255,255,255,0.9)",
                    bordercolor=color,
                    borderwidth=1
                )
            )
