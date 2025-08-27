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
from visualization import (
    COLORS, PLOT_SIZES, PLOT_CONFIG, TRACE_STYLES, HEATMAP_COLORSCALES,
    apply_standard_layout, _save_figure, ensure_plots_directory
)
from config import EvaluationResults, StatisticalTestResult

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
    'threshold_matrix': (1100, 800),    # Extra large for comprehensive tables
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


def create_threshold_performance_matrix(
    results1: EvaluationResults,
    results2: EvaluationResults,
    key_thresholds: List[float],
    output_dir: Path = Path("."),
    save_png: bool = True,
) -> Path:
    """Create matrix comparing model performance across key thresholds.
    
    Args:
        results1: Evaluation results from model 1
        results2: Evaluation results from model 2
        key_thresholds: List of thresholds to compare
        output_dir: Directory to save the plot
        save_png: Whether to save PNG version
        
    Returns:
        Path to the saved HTML file
    """
    # Find threshold metrics for key thresholds
    def get_threshold_metrics(results: EvaluationResults, threshold: float) -> Optional[Dict]:
        """Get metrics for a specific threshold."""
        for tm in results.threshold_metrics:
            if abs(tm.threshold - threshold) < 0.01:  # Allow small tolerance
                # Calculate f1_score safely
                f1_score = getattr(tm, 'f1_score', None)
                if f1_score is None or not isinstance(f1_score, (int, float)):
                    # Calculate f1 from PPV and sensitivity if not available or invalid
                    try:
                        ppv_val = float(tm.ppv) if tm.ppv is not None else 0.0
                        sens_val = float(tm.sensitivity) if tm.sensitivity is not None else 0.0
                        if ppv_val + sens_val > 0:
                            f1_score = (2 * ppv_val * sens_val) / (ppv_val + sens_val)
                        else:
                            f1_score = 0.0
                    except (ValueError, TypeError):
                        f1_score = 0.0
                
                try:
                    return {
                        'sensitivity': float(tm.sensitivity) if tm.sensitivity is not None else 0.0,
                        'specificity': float(tm.specificity) if tm.specificity is not None else 0.0,
                        'ppv': float(tm.ppv) if tm.ppv is not None else 0.0,
                        'npv': float(tm.npv) if tm.npv is not None else 0.0,
                        'f1_score': float(f1_score) if f1_score is not None else 0.0
                    }
                except (ValueError, TypeError) as e:
                    logger.warning(f"Non-numeric threshold metrics at {threshold}: {e}")
                    return {
                        'sensitivity': 0.0,
                        'specificity': 0.0,
                        'ppv': 0.0,
                        'npv': 0.0,
                        'f1_score': 0.0
                    }
        return None
    
    # Prepare data
    metrics_names = ['Sensitivity', 'Specificity', 'PPV', 'NPV', 'F1 Score']
    threshold_labels = [f"{t:.2f}" for t in key_thresholds]
    
    # Create comparison matrix (difference: Model 2 - Model 1)
    comparison_matrix = []
    hover_text = []
    
    for metric_key in ['sensitivity', 'specificity', 'ppv', 'npv', 'f1_score']:
        metric_row = []
        hover_row = []
        
        for threshold in key_thresholds:
            metrics1 = get_threshold_metrics(results1, threshold)
            metrics2 = get_threshold_metrics(results2, threshold)
            
            if metrics1 and metrics2:
                try:
                    # Ensure we have numeric values
                    val1_raw = metrics1.get(metric_key, 0.0)
                    val2_raw = metrics2.get(metric_key, 0.0)
                    
                    # Convert to float, handling strings and None
                    if isinstance(val1_raw, str):
                        val1 = float(val1_raw) if val1_raw.replace('.', '').replace('-', '').isdigit() else 0.0
                    else:
                        val1 = float(val1_raw) if val1_raw is not None else 0.0
                        
                    if isinstance(val2_raw, str):
                        val2 = float(val2_raw) if val2_raw.replace('.', '').replace('-', '').isdigit() else 0.0
                    else:
                        val2 = float(val2_raw) if val2_raw is not None else 0.0
                    
                    difference = val2 - val1
                    metric_row.append(difference)
                    hover_row.append(f"Model 1: {val1:.3f}<br>Model 2: {val2:.3f}<br>Diff: {difference:+.3f}")
                except (ValueError, TypeError) as e:
                    logger.warning(f"Non-numeric value in threshold metrics for {metric_key}: {e}. Raw values: {metrics1.get(metric_key)}, {metrics2.get(metric_key)}")
                    metric_row.append(0)
                    hover_row.append("Invalid data")
            else:
                metric_row.append(0)
                hover_row.append("Data not available")
        
        comparison_matrix.append(metric_row)
        hover_text.append(hover_row)
    
    # Create heatmap
    fig = go.Figure(data=go.Heatmap(
        z=comparison_matrix,
        x=threshold_labels,
        y=metrics_names,
        text=hover_text,
        texttemplate='%{z:+.3f}',
        customdata=hover_text,
        hovertemplate='<b>%{y}</b> at threshold %{x}<br>%{customdata}<extra></extra>',
        colorscale=HEATMAP_COLORSCALES['diverging'],
        zmid=0,  # Center the colorscale at 0
        showscale=True,
        colorbar=dict(title="Difference<br>(Model 2 - Model 1)")
    ))
    
    # Add annotations for significant differences (simple threshold: |diff| > 0.05)
    annotations = []
    for i, metric_row in enumerate(comparison_matrix):
        for j, diff in enumerate(metric_row):
            if abs(diff) > 0.05:  # Significant difference threshold
                annotations.append(dict(
                    x=threshold_labels[j],
                    y=metrics_names[i],
                    text='◆',
                    showarrow=False,
                    font=dict(color='white', size=16),
                    bgcolor='rgba(0,0,0,0.3)',
                ))

    apply_standard_layout(fig, f"Threshold Performance Matrix: {results1.metadata.name} vs {results2.metadata.name}", "threshold_matrix")
    fig.update_layout(
        xaxis=dict(title="Threshold", side="bottom"), 
        yaxis=dict(title="Metric"),
        annotations=annotations
    )

    path = Path(output_dir) / "threshold_performance_matrix.html"
    _save_figure(fig, path, save_png)
    return path


# ============================================================================
# STATISTICAL RESULTS VISUALIZATION
# ============================================================================

def create_statistical_tests_display(
    statistical_tests: Dict[str, StatisticalTestResult],
    output_dir: Path = Path("."),
    save_png: bool = True,
) -> Path:
    """Create visual display of statistical test results.
    
    Args:
        statistical_tests: Dictionary of StatisticalTestResult objects
        output_dir: Directory to save the plot
        save_png: Whether to save PNG version
        
    Returns:
        Path to the saved HTML file
    """
    # Prepare data for visualization
    test_names = []
    p_values = []
    effect_sizes = []
    significances = []
    interpretations = []
    
    for test_name, result in statistical_tests.items():
        # Clean up test names for display
        display_name = test_name.replace('_', ' ').title()
        display_name = display_name.replace('Delong', 'DeLong').replace('Mcnemar', 'McNemar')
        
        test_names.append(display_name)
        p_values.append(result.p_value if result.p_value is not None else float('nan'))
        effect_sizes.append(result.effect_size if result.effect_size is not None else 0)
        significances.append(result.is_significant)
        interpretations.append(result.interpretation)
    
    # Create forest plot style visualization
    fig = go.Figure()
    
    # Color points by significance
    colors = [COMPARISON_COLORS['significance'] if sig else COMPARISON_COLORS['neutral'] for sig in significances]
    
    # Effect sizes as scatter plot
    fig.add_trace(go.Scatter(
        x=effect_sizes,
        y=test_names,
        mode='markers',
        marker=dict(
            size=12,
            color=colors,
            line=dict(width=2, color='white'),
            symbol='circle'
        ),
        text=[_format_test_hover_text(es, pv, interp) for es, pv, interp in zip(effect_sizes, p_values, interpretations)],
        hovertemplate='<b>%{y}</b><br>%{text}<extra></extra>',
        name='Effect Size'
    ))
    
    # Add vertical line at 0 (no effect)
    fig.add_vline(
        x=0,
        line=dict(color=COMPARISON_COLORS['neutral'], width=1, dash="dash"),
        annotation_text="No Effect"
    )
    
    # Add significance threshold indicators
    max_effect = max(abs(es) for es in effect_sizes) if effect_sizes else 1
    
    # Add p-value annotations
    for i, (name, pv, sig) in enumerate(zip(test_names, p_values, significances)):
        if pv is not None and not np.isnan(pv):
            significance_symbol = "***" if pv < 0.001 else "**" if pv < 0.01 else "*" if pv < 0.05 else "ns"
            fig.add_annotation(
                x=max_effect * 0.8,
                y=i,
                text=f"p={pv:.4f} {significance_symbol}",
                showarrow=False,
                font=dict(size=10, color=COMPARISON_COLORS['significance'] if sig else COMPARISON_COLORS['neutral']),
                bgcolor="rgba(255,255,255,0.8)",
                bordercolor=COLORS['light_gray'],
                borderwidth=1
            )

    apply_standard_layout(fig, "Statistical Significance Tests Results", "statistical_display")
    fig.update_layout(
        xaxis=dict(title="Effect Size", zeroline=True, zerolinecolor=COMPARISON_COLORS['neutral']),
        yaxis=dict(title="Statistical Test"),
        showlegend=False
    )

    path = Path(output_dir) / "statistical_tests_display.html"
    _save_figure(fig, path, save_png)
    return path


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def _format_test_hover_text(effect_size: float, p_value: Optional[float], interpretation: str) -> str:
    """Format hover text for statistical test displays."""
    if p_value is not None and not np.isnan(p_value):
        p_val_str = f"{p_value:.4f}"
    else:
        p_val_str = "N/A"
    
    return f"Effect Size: {effect_size:.4f}<br>P-value: {p_val_str}<br>{interpretation}"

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
