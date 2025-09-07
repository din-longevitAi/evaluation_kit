"""Plotly visualization helpers for EvaKit.

Generates interactive HTML figures (and optional PNG via kaleido):
- ROC curve (with diagonal reference)
- PR curve (with prevalence baseline)
- Score histograms by outcome
- Reliability (calibration) plot
- Decision curve with optional anchor highlights
- Confusion matrix slider
- Performance metrics evolution
- Risk stratification performance
- Clinical decision impact
- Performance dashboard
- Threshold heatmaps
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

logger = logging.getLogger(__name__)

# ============================================================================
# UNIFIED DESIGN SYSTEM
# ============================================================================

# Color palette
COLORS = {
    'primary': '#0066cc',       # Main blue
    'secondary': '#3498db',     # Light blue
    'success': '#27ae60',       # Green
    'warning': '#f39c12',       # Orange
    'danger': '#e74c3c',        # Red
    'info': '#5dade2',          # Light cyan
    'dark': '#2c3e50',          # Dark blue-gray
    'light': '#ecf0f1',         # Light gray
    'grid': '#e8e8e8',          # Grid lines
    'text': '#34495e',          # Text color
    'background': '#ffffff',    # White background
    'hover': '#eaf2f8',         # Hover state
    'gray': '#7f8c8d',          # Medium gray
    'light_gray': '#bdc3c7',    # Light gray for borders
}

# Standard sizes for embedded plots (optimized for report layout)
PLOT_HEIGHT = 380  # Reduced height for better fit in report
PLOT_WIDTH = 600   # Reduced width for better fit in 2-column layout
FONT_FAMILY = "Arial, sans-serif"
GRID_COLOR = COLORS['grid']
LINE_COLOR = COLORS['dark']

# Plot size configurations (optimized for report layout)
PLOT_SIZES = {
    'default': (600, 380),      # Standard plots for 2-column layout
    'square': (500, 500),       # Square plots
    'wide': (800, 350),         # Wide plots for full-width
    'tall': (500, 600),         # Tall plots when needed
    'dashboard': (900, 650),    # Dashboard - reduced from 1000x800
    'heatmap': (900, 600),      # Heatmaps - optimized for threshold displays
    'confusion': (800, 650),    # Confusion matrix - optimized for interactive controls
    'clinical_impact': (900, 550),  # Clinical decision impact plots
    'roc': (600, 500),          # ROC curves - slightly taller for better curve visibility
    'pr': (600, 500),           # PR curves - matching ROC
    'reliability': (600, 500),  # Calibration plots
    'histogram': (600, 400),    # Score distribution histograms
    'decision_curve': (800, 500),  # Decision curve analysis - wider for annotations
}

# Plot configuration for export
PLOT_CONFIG = {
    'displayModeBar': True,
    'displaylogo': False,
    'modeBarButtonsToRemove': ['pan2d', 'lasso2d', 'select2d', 'autoScale2d'],
    'responsive': True,  # Enable responsive behavior
    'toImageButtonOptions': {
        'format': 'png',
        'filename': 'plot',
        'height': 600,
        'width': 800,
        'scale': 2
    }
}

# Trace styles
TRACE_STYLES = {
    'primary_line': dict(color=COLORS['primary'], width=3),
    'secondary_line': dict(color=COLORS['secondary'], width=2),
    'reference_line': dict(color=COLORS['gray'], width=2, dash='dash'),
    'confidence_band': dict(fillcolor='rgba(0, 102, 204, 0.2)', line=dict(width=0)),
    'marker_highlight': dict(size=12, color=COLORS['dark'], symbol='x', line=dict(width=2))
}

# Heatmap colorscales
HEATMAP_COLORSCALES = {
    'performance': [[0, COLORS['danger']], [0.5, COLORS['warning']], [1, COLORS['success']]],
    'clinical': [[0, COLORS['success']], [0.5, COLORS['light']], [1, COLORS['danger']]],
    'diverging': [[0, COLORS['danger']], [0.5, COLORS['background']], [1, COLORS['primary']]]
}


def apply_standard_layout(fig, title="", plot_type="default"):
    """Apply consistent layout to all plots, handling both regular plots and subplots."""
    # Get size for plot type
    width, height = PLOT_SIZES.get(plot_type, PLOT_SIZES['default'])
    
    # Check if this is a subplot figure by examining the layout
    is_subplot = hasattr(fig.layout, '_subplotid') or hasattr(fig, '_grid_ref') or (
        hasattr(fig.layout, 'annotations') and 
        any(getattr(ann, 'showarrow', True) == False for ann in fig.layout.annotations or [])
    )
    
    # Alternative subplot detection: check for multiple xaxis/yaxis
    if not is_subplot:
        layout_dict = fig.to_dict().get('layout', {})
        subplot_axes = [key for key in layout_dict.keys() if key.startswith(('xaxis', 'yaxis')) and len(key) > 5]
        is_subplot = len(subplot_axes) > 0
    
    layout_updates = {
        'title': {
            'text': title,
            'font': {'size': 16 if is_subplot else 14, 'family': FONT_FAMILY, 'color': LINE_COLOR},
            'x': 0.5,
            'xanchor': 'center'
        },
        'font': {'family': FONT_FAMILY, 'size': 12, 'color': LINE_COLOR},
        'width': width,
        'height': height,
        'paper_bgcolor': 'white',
        'plot_bgcolor': 'white',
        'template': None,
        'autosize': True,  # Enable responsive sizing
        'uirevision': True  # Maintain zoom/pan state during resize
    }
    
    # Adjust margins based on plot type and subplot status
    if plot_type == 'heatmap':
        layout_updates['margin'] = {'l': 120, 'r': 40, 't': 80, 'b': 120}  # Space for axis labels
    elif plot_type == 'confusion':
        layout_updates['margin'] = {'l': 100, 'r': 150, 't': 80, 'b': 120}  # Extra space for controls
    elif plot_type == 'clinical_impact':
        layout_updates['margin'] = {'l': 80, 'r': 40, 't': 80, 'b': 100}  # Space for horizontal legend
    elif plot_type == 'decision_curve':
        layout_updates['margin'] = {'l': 80, 'r': 120, 't': 80, 'b': 80}  # Extra right space for annotations
    elif plot_type in ['roc', 'pr']:
        layout_updates['margin'] = {'l': 80, 'r': 40, 't': 80, 'b': 80}  # Standard for curves
    elif plot_type == 'reliability':
        layout_updates['margin'] = {'l': 80, 'r': 40, 't': 80, 'b': 100}  # Space for horizontal legend
    elif plot_type == 'histogram':
        layout_updates['margin'] = {'l': 80, 'r': 40, 't': 80, 'b': 80}  # Standard for distributions
    elif plot_type == 'dashboard':
        layout_updates['margin'] = {'l': 60, 'r': 30, 't': 100, 'b': 60}  # Compact for multi-panel
    elif is_subplot:
        layout_updates['margin'] = {'l': 60, 'r': 30, 't': 100, 'b': 60}  # More space for subplot titles
    else:
        layout_updates['margin'] = {'l': 80, 'r': 40, 't': 80, 'b': 80}
    
    # Set hover mode appropriately
    if is_subplot:
        layout_updates['hovermode'] = 'closest'
    else:
        layout_updates['hovermode'] = 'closest'
        layout_updates['hoverlabel'] = {
            'bgcolor': 'white',
            'font_size': 12,
            'font_family': FONT_FAMILY,
            'bordercolor': LINE_COLOR
        }
    
    # Apply layout updates
    fig.update_layout(**layout_updates)
    
    # Standard axis styling - only apply to non-subplot figures
    if not is_subplot and plot_type != 'dashboard':
        axis_style = {
            'gridcolor': GRID_COLOR,
            'gridwidth': 1,
            'zeroline': True,
            'zerolinecolor': COLORS['light_gray'],
            'zerolinewidth': 1,
            'showgrid': True,
            'showline': True,
            'linecolor': LINE_COLOR,
            'linewidth': 1,
            'tickfont': {'size': 11, 'family': FONT_FAMILY}
        }
        
        # Apply to single xaxis and yaxis
        fig.update_layout(xaxis=axis_style.copy(), yaxis=axis_style.copy())
    
    elif is_subplot:
        # For subplots, apply styling to all axes using update_xaxes/update_yaxes
        axis_style = {
            'gridcolor': GRID_COLOR,
            'gridwidth': 0.5,  # Thinner grid lines for subplots
            'zeroline': True,
            'zerolinecolor': COLORS['light_gray'],
            'zerolinewidth': 1,
            'showgrid': True,
            'showline': True,
            'linecolor': LINE_COLOR,
            'linewidth': 1,
            'tickfont': {'size': 10, 'family': FONT_FAMILY}  # Smaller font for subplots
        }
        
        try:
            fig.update_xaxes(**axis_style)
            fig.update_yaxes(**axis_style)
        except Exception as e:
            logger.warning(f"Could not apply axis styling to subplots: {e}")
    
    return fig


def ensure_plots_directory(output_dir: Path) -> Path:
    """Ensure plots directory exists and return its path."""
    plots_dir = Path(output_dir) / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)
    return plots_dir


def _save_figure(fig: go.Figure, output_html: Path, save_png: bool) -> None:
    """Save figure to HTML and optionally PNG, ensuring directories exist."""
    # Ensure all parent directories exist
    output_html.parent.mkdir(parents=True, exist_ok=True)
    
    # Also ensure plots subdirectory exists if this is a main output directory
    if output_html.parent.name != 'plots':
        plots_dir = output_html.parent / 'plots'
        plots_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        fig.write_html(str(output_html), config=PLOT_CONFIG)
        logger.debug(f"Saved plot to {output_html}")
    except Exception as e:
        logger.error(f"Failed to save HTML plot to {output_html}: {e}")
        raise
    
    if save_png:
        try:
            # Requires kaleido
            png_path = output_html.with_suffix(".png")
            fig.write_image(str(png_path), scale=2, engine="kaleido")
            logger.debug(f"Saved PNG to {png_path}")
        except Exception as e:
            logger.warning(f"PNG export skipped for {output_html.name}: {e}")


# ============================================================================
# DISCRIMINATION PLOTS
# ============================================================================

def plot_roc(
    discrimination: Any,
    output_dir: Path,
    save_png: bool = True,
    anchors: Optional[Dict[str, float]] = None,
    y_true: Optional[np.ndarray] = None,
    y_pred: Optional[np.ndarray] = None,
) -> Path:
    """Generate ROC curve with optional threshold markers and confidence bands."""
    fpr = discrimination.roc_curve["fpr"]
    tpr = discrimination.roc_curve["tpr"]
    roc_thresholds = discrimination.roc_curve.get("thresholds")
    auc_val = discrimination.roc_auc

    fig = go.Figure()
    
    # Attach thresholds as customdata if available for interactive mapping
    customdata = None
    try:
        if roc_thresholds is not None:
            cd = np.asarray(roc_thresholds)
            # Align length: pad with last value if needed
            if len(cd) < len(fpr):
                cd = np.pad(cd, (0, len(fpr) - len(cd)), mode='edge')
            customdata = cd
    except Exception:
        customdata = None
    
    # Add bootstrap confidence bands if available
    tpr_lower = discrimination.roc_curve.get("tpr_lower")
    tpr_upper = discrimination.roc_curve.get("tpr_upper")
    if tpr_lower is not None and tpr_upper is not None:
        try:
            tpr_lower = np.asarray(tpr_lower)
            tpr_upper = np.asarray(tpr_upper)
            fpr_array = np.asarray(fpr)
            
            if len(tpr_lower) == len(fpr_array) and len(tpr_upper) == len(fpr_array):
                # Create confidence band
                fig.add_trace(go.Scatter(
                    x=np.concatenate([fpr_array, fpr_array[::-1]]),
                    y=np.concatenate([tpr_upper, tpr_lower[::-1]]),
                    fill="toself",
                    fillcolor=TRACE_STYLES['confidence_band']['fillcolor'],
                    line=dict(width=0),
                    name="95% CI",
                    showlegend=True,
                    hoverinfo="skip",
                    legendgroup="CI"
                ))
                logger.debug("Added bootstrap CI bands to ROC curve")
        except Exception as e:
            logger.warning(f"Could not add ROC confidence bands: {e}")
    
    # Main ROC curve
    fig.add_trace(go.Scatter(
        x=fpr, 
        y=tpr, 
        mode="lines",
        line=TRACE_STYLES['primary_line'],
        name=f"Model (AUC={auc_val:.3f})",
        customdata=customdata,
        hovertemplate="FPR: %{x:.3f}<br>TPR: %{y:.3f}<extra></extra>",
    ))
    
    # Reference line
    fig.add_trace(go.Scatter(
        x=[0, 1], 
        y=[0, 1], 
        mode="lines",
        line=TRACE_STYLES['reference_line'],
        name="Random"
    ))

    # Optional threshold markers
    try:
        if anchors and y_true is not None and y_pred is not None:
            for label, th in anchors.items():
                if th is None:
                    continue
                val = float(th)
                if not (0.0 <= val <= 1.0):
                    continue
                yb = (np.asarray(y_pred) >= val).astype(int)
                yt = np.asarray(y_true)
                tp = np.sum((yt == 1) & (yb == 1))
                fn = np.sum((yt == 1) & (yb == 0))
                fp = np.sum((yt == 0) & (yb == 1))
                tn = np.sum((yt == 0) & (yb == 0))
                tpr_pt = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
                fpr_pt = (fp / (fp + tn)) if (fp + tn) > 0 else 0.0
                fig.add_trace(
                    go.Scatter(
                        x=[fpr_pt], y=[tpr_pt], 
                        mode="markers+text", 
                        name=str(label),
                        text=[str(label)], 
                        textposition="top center",
                        marker=TRACE_STYLES['marker_highlight'],
                        showlegend=False,
                    )
                )
    except Exception:
        pass

    apply_standard_layout(fig, f"ROC Curve (AUC = {auc_val:.3f})", "roc")
    fig.update_layout(xaxis=dict(title="False Positive Rate", range=[0, 1.05], tickformat=".2f", constrain="domain"), yaxis=dict(title="True Positive Rate", range=[0, 1.05], tickformat=".2f", scaleanchor="x", scaleratio=1))
    fig.update_layout(legend=dict(x=0.65, y=0.15, bgcolor="rgba(255,255,255,0.9)", bordercolor=COLORS['light_gray'], borderwidth=1))

    path = Path(output_dir) / "roc.html"
    _save_figure(fig, path, save_png)
    return path


def plot_pr(
    discrimination: Any,
    prevalence: float,
    output_dir: Path,
    save_png: bool = True,
    anchors: Optional[Dict[str, float]] = None,
    y_true: Optional[np.ndarray] = None,
    y_pred: Optional[np.ndarray] = None,
) -> Path:
    """Generate Precision-Recall curve with optional threshold markers and confidence bands."""
    precision = discrimination.pr_curve["precision"]
    recall = discrimination.pr_curve["recall"]
    pr_thresholds = discrimination.pr_curve.get("thresholds")
    pr_auc = discrimination.pr_auc

    fig = go.Figure()
    
    # Attach thresholds as customdata if available
    customdata = None
    try:
        if pr_thresholds is not None:
            cd = np.asarray(pr_thresholds)
            if len(cd) < len(recall):
                cd = np.pad(cd, (0, len(recall) - len(cd)), mode='edge')
            customdata = cd
    except Exception:
        customdata = None
    
    # Add bootstrap confidence bands if available
    precision_lower = discrimination.pr_curve.get("precision_lower")
    precision_upper = discrimination.pr_curve.get("precision_upper")
    if precision_lower is not None and precision_upper is not None:
        try:
            precision_lower = np.asarray(precision_lower)
            precision_upper = np.asarray(precision_upper)
            recall_array = np.asarray(recall)
            
            if len(precision_lower) == len(recall_array) and len(precision_upper) == len(recall_array):
                # Create confidence band
                fig.add_trace(go.Scatter(
                    x=np.concatenate([recall_array, recall_array[::-1]]),
                    y=np.concatenate([precision_upper, precision_lower[::-1]]),
                    fill="toself",
                    fillcolor=TRACE_STYLES['confidence_band']['fillcolor'],
                    line=dict(width=0),
                    name="95% CI",
                    showlegend=True,
                    hoverinfo="skip",
                    legendgroup="CI"
                ))
                logger.debug("Added bootstrap CI bands to PR curve")
        except Exception as e:
            logger.warning(f"Could not add PR confidence bands: {e}")
    
    # Main PR curve
    fig.add_trace(go.Scatter(
        x=recall, 
        y=precision, 
        mode="lines",
        line=TRACE_STYLES['primary_line'],
        name=f"Model (AUC={pr_auc:.3f})",
        customdata=customdata,
        hovertemplate="Recall: %{x:.3f}<br>Precision: %{y:.3f}<extra></extra>",
    ))
    
    # Baseline
    fig.add_trace(go.Scatter(
        x=[0, 1], 
        y=[prevalence, prevalence], 
        mode="lines",
        line=TRACE_STYLES['reference_line'],
        name=f"Baseline ({prevalence:.3f})"
    ))

    # Optional threshold markers
    try:
        if anchors and y_true is not None and y_pred is not None:
            for label, th in anchors.items():
                if th is None:
                    continue
                val = float(th)
                if not (0.0 <= val <= 1.0):
                    continue
                yb = (np.asarray(y_pred) >= val).astype(int)
                yt = np.asarray(y_true)
                tp = np.sum((yt == 1) & (yb == 1))
                fn = np.sum((yt == 1) & (yb == 0))
                fp = np.sum((yt == 0) & (yb == 1))
                prec_pt = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
                rec_pt = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
                fig.add_trace(
                    go.Scatter(
                        x=[rec_pt], y=[prec_pt], 
                        mode="markers+text", 
                        name=str(label),
                        text=[str(label)], 
                        textposition="top center",
                        marker=TRACE_STYLES['marker_highlight'],
                        showlegend=False,
                    )
                )
    except Exception:
        pass

    apply_standard_layout(fig, f"Precision-Recall Curve (AUC = {pr_auc:.3f})", "pr")
    fig.update_layout(xaxis=dict(title="Recall (Sensitivity)", range=[0, 1.05], tickformat=".2f"), yaxis=dict(title="Precision (PPV)", range=[0, 1.05], tickformat=".2f"))
    fig.update_layout(legend=dict(x=0.02, y=0.98, bgcolor="rgba(255,255,255,0.9)", bordercolor=COLORS['light_gray'], borderwidth=1))

    path = Path(output_dir) / "pr.html"
    _save_figure(fig, path, save_png)
    return path


def plot_score_histograms(y_true: np.ndarray, y_pred: np.ndarray, output_dir: Path, save_png: bool = True) -> Path:
    """Generate overlapping histograms of scores by outcome."""
    pos = y_pred[y_true == 1]
    neg = y_pred[y_true == 0]

    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=neg, 
        name="Non-events", 
        opacity=0.6, 
        nbinsx=50,
        marker_color=COLORS['secondary']
    ))
    fig.add_trace(go.Histogram(
        x=pos, 
        name="Events", 
        opacity=0.6, 
        nbinsx=50,
        marker_color=COLORS['danger']
    ))

    apply_standard_layout(fig, "Score Distribution by Outcome", "histogram")
    fig.update_layout(xaxis=dict(title="Predicted Probability", range=[0, 1], tickformat=".2f"), yaxis=dict(title="Frequency"))
    fig.update_layout(
        barmode="overlay",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )

    path = Path(output_dir) / "hist_scores.html"
    _save_figure(fig, path, save_png)
    return path


# ============================================================================
# CALIBRATION PLOTS
# ============================================================================

def plot_reliability(deciles: List[Dict[str, float]], output_dir: Path, save_png: bool = True, show_smoothed: bool = False) -> Path:
    """Generate reliability (calibration) plot."""
    df = pd.DataFrame(deciles)

    fig = go.Figure()
    
    # Perfect calibration line
    fig.add_trace(go.Scatter(
        x=[0, 1], 
        y=[0, 1], 
        mode="lines",
        line=TRACE_STYLES['reference_line'],
        name="Perfect"
    ))
    
    # Observed calibration with error bars
    fig.add_trace(go.Scatter(
        x=df["mean_predicted"], 
        y=df["mean_observed"],
        error_y=dict(
            type="data",
            array=df["ci_width"].values / 2 if "ci_width" in df.columns else [0] * len(df),
            visible=True,
        ),
        mode="markers+lines",
        name="Observed",
        marker=dict(size=10, color=COLORS['primary']),
        line=dict(color=COLORS['primary'], width=2),
        customdata=df["n"],
        hovertemplate="Mean Predicted: %{x:.3f}<br>Observed Rate: %{y:.3f}<br>N: %{customdata}<extra></extra>",
    ))
    
    # Add confidence bands if available
    if 'lower_ci' in df.columns and 'upper_ci' in df.columns:
        x_band = list(df['mean_predicted']) + list(df['mean_predicted'][::-1])
        y_band = list(df['upper_ci']) + list(df['lower_ci'][::-1])
        fig.add_trace(go.Scatter(
            x=x_band,
            y=y_band,
            fill='toself',
            fillcolor='rgba(0, 102, 204, 0.2)',
            line=dict(width=0),
            name='95% CI',
            showlegend=True,
            hoverinfo='skip'
        ))

    # Optional smoothed line
    if show_smoothed and len(df) > 3:
        try:
            import statsmodels.api as sm
            x_sorted = np.array(df["mean_predicted"])
            y_sorted = np.array(df["mean_observed"])
            lowess = sm.nonparametric.lowess(y_sorted, x_sorted, frac=0.6, return_sorted=True)
            fig.add_trace(go.Scatter(
                x=lowess[:, 0], 
                y=lowess[:, 1], 
                mode="lines",
                line=dict(color=COLORS['secondary'], width=2, dash='dash'),
                name="Smoothed"
            ))
        except Exception as e:
            logger.warning(f"Reliability smoothing skipped: {e}")

    apply_standard_layout(fig, "Calibration Plot", "reliability")
    fig.update_layout(
        xaxis=dict(title="Mean Predicted Probability", range=[0, 1.05], tickformat=".2f"), 
        yaxis=dict(title="Observed Event Rate", range=[0, 1.05], tickformat=".2f"),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.15,
            xanchor="center",
            x=0.5
        )
    )

    path = Path(output_dir) / "reliability.html"
    _save_figure(fig, path, save_png)
    return path


# ============================================================================
# CLINICAL UTILITY PLOTS
# ============================================================================

def plot_decision_curve(
    decision_curve: pd.DataFrame,
    anchors: Optional[Dict[str, float]],
    output_dir: Path,
    save_png: bool = True,
) -> Path:
    """Generate decision curve analysis plot."""
    fig = go.Figure()
    
    # Handle different column naming conventions
    threshold_col = "threshold" if "threshold" in decision_curve.columns else "thresholds"
    net_benefit_col = "net_benefit_model" if "net_benefit_model" in decision_curve.columns else "net_benefit"
    treat_all_col = "net_benefit_all" if "net_benefit_all" in decision_curve.columns else "treat_all"
    
    # Model net benefit
    fig.add_trace(go.Scatter(
        x=decision_curve[threshold_col],
        y=decision_curve[net_benefit_col],
        mode="lines",
        name="Model",
        line=dict(color=COLORS['primary'], width=3),
        hovertemplate="Threshold: %{x:.3f}<br>Net Benefit: %{y:.3f}<extra></extra>"
    ))
    
    # Treat all
    fig.add_trace(go.Scatter(
        x=decision_curve[threshold_col],
        y=decision_curve[treat_all_col],
        mode="lines",
        name="Treat All",
        line=dict(color=COLORS['danger'], width=2, dash="dash"),
        hovertemplate="Threshold: %{x:.3f}<br>Net Benefit: %{y:.3f}<extra></extra>"
    ))
    
    # Treat none (always 0)
    fig.add_trace(go.Scatter(
        x=decision_curve[threshold_col],
        y=[0] * len(decision_curve),
        mode="lines",
        name="Treat None",
        line=dict(color=COLORS['gray'], width=2, dash="dot"),
        hovertemplate="Threshold: %{x:.3f}<br>Net Benefit: %{y:.3f}<extra></extra>"
    ))

    # Add vertical lines for anchors with smart positioning
    if anchors:
        # Sort anchors by value for better annotation positioning
        sorted_anchors = sorted([(label, val) for label, val in anchors.items() if val is not None and 0 <= val <= 1], 
                               key=lambda x: x[1])
        
        # Define vertical positions to avoid overlap
        y_positions = [0.95, 0.85, 0.75, 0.65, 0.55]  # Top to bottom positions
        
        for i, (label, val) in enumerate(sorted_anchors):
            y_pos = y_positions[i % len(y_positions)]  # Cycle through positions if more anchors
            
            # Clean up label for better display
            clean_label = label.replace("_OPT", "").replace("_", " ").title()
            
            fig.add_vline(
                x=val,
                line=dict(color=COLORS['secondary'], width=1, dash="dash"),
                annotation=dict(
                    text=clean_label,
                    textangle=-90,
                    x=val,
                    xref="x",
                    y=y_pos,
                    yref="paper",
                    xanchor="right",
                    yanchor="bottom",
                    font=dict(size=10, color=COLORS['dark']),
                    bgcolor="rgba(255,255,255,0.8)",
                    bordercolor=COLORS['light_gray'],
                    borderwidth=1
                )
            )

    apply_standard_layout(fig, "Decision Curve Analysis", "decision_curve")
    
    # Calculate intelligent y-axis range
    # Focus on clinically relevant range where model might outperform alternatives
    model_values = decision_curve[net_benefit_col].values
    treat_all_values = decision_curve[treat_all_col].values
    
    # Find reasonable bounds
    max_model = model_values.max()
    min_model = model_values.min()
    
    # Only include treat_all values where they're reasonable (not extremely negative)
    reasonable_treat_all = treat_all_values[treat_all_values > -0.5]
    min_treat_all = reasonable_treat_all.min() if len(reasonable_treat_all) > 0 else -0.1
    
    # Set y-axis range to show clinically meaningful portion
    y_max = max(max_model * 1.1, 0.1)  # At least 0.1 to show positive benefit
    y_min = min(min_model * 1.1, min_treat_all * 1.1, -0.1)  # Don't go too negative
    
    # Enhanced axis formatting
    fig.update_layout(
        xaxis=dict(
            title="Threshold Probability", 
            range=[0, 1], 
            tickformat=".2f",
            tickmode="linear",
            dtick=0.1,
            showgrid=True,
            gridwidth=1,
            gridcolor=COLORS['light_gray']
        ), 
        yaxis=dict(
            title="Net Benefit", 
            range=[y_min, y_max],
            tickformat=".3f",
            showgrid=True,
            gridwidth=1,
            gridcolor=COLORS['light_gray']
        )
    )
    
    # Improved legend positioning - move to lower right to avoid annotation overlap
    fig.update_layout(legend=dict(
        x=0.98, 
        y=0.02, 
        xanchor="right",
        yanchor="bottom",
        bgcolor="rgba(255,255,255,0.9)", 
        bordercolor=COLORS['light_gray'], 
        borderwidth=1,
        font=dict(size=11)
    ))

    path = Path(output_dir) / "decision_curve.html"
    _save_figure(fig, path, save_png)
    return path


def plot_confusion_matrix_slider(
    confusion_df: pd.DataFrame,
    default_threshold: float = 0.5,
    quick_thresholds: Optional[Dict[str, float]] = None,
    output_dir: Path = Path("."),
    save_png: bool = True,
) -> Path:
    """Create interactive confusion matrix with threshold slider."""
    cdf = confusion_df.copy()
    cdf = cdf.sort_values('threshold').reset_index(drop=True)
    
    # Handle both uppercase and lowercase column names
    tp_col = 'TP' if 'TP' in cdf.columns else 'tp'
    fp_col = 'FP' if 'FP' in cdf.columns else 'fp'
    fn_col = 'FN' if 'FN' in cdf.columns else 'fn'
    tn_col = 'TN' if 'TN' in cdf.columns else 'tn'
    
    n = int(cdf[tp_col].iloc[0] + cdf[fp_col].iloc[0] + cdf[fn_col].iloc[0] + cdf[tn_col].iloc[0])
    
    # Create frames for animation
    frames = []
    
    # Find max values for color intensity scaling
    max_tp = cdf[tp_col].max()
    max_tn = cdf[tn_col].max()
    max_fp = cdf[fp_col].max()
    max_fn = cdf[fn_col].max()
    max_correct = max(max_tp, max_tn)  # For green intensity
    max_incorrect = max(max_fp, max_fn)  # For red intensity
    
    for idx, row in cdf.iterrows():
        # Create custom color matrix based on confusion matrix position
        # TN (top-left) and TP (bottom-right) = Green shades (good predictions)
        # FP (top-right) and FN (bottom-left) = Red shades (bad predictions)
        
        # Normalize values for color intensity (0-1 scale)
        tn_intensity = row[tn_col] / max_correct if max_correct > 0 else 0.5
        fp_intensity = row[fp_col] / max_incorrect if max_incorrect > 0 else 0.5
        fn_intensity = row[fn_col] / max_incorrect if max_incorrect > 0 else 0.5
        tp_intensity = row[tp_col] / max_correct if max_correct > 0 else 0.5
        
        # Create color matrix using RGBA values based on intensity
        # Green for TP/TN, Red for FP/FN with varying intensity
        green_tn = f"rgba(39, 174, 96, {0.3 + 0.7 * tn_intensity})"  # Light to dark green
        red_fp = f"rgba(231, 76, 60, {0.3 + 0.7 * fp_intensity})"   # Light to dark red
        red_fn = f"rgba(231, 76, 60, {0.3 + 0.7 * fn_intensity})"   # Light to dark red
        green_tp = f"rgba(39, 174, 96, {0.3 + 0.7 * tp_intensity})" # Light to dark green
        
        # Values for the heatmap
        cm = [[row[tn_col], row[fp_col]], [row[fn_col], row[tp_col]]]
        
        # Create custom colorscale for this frame
        colors = [[green_tn, red_fp], [red_fn, green_tp]]
        
        text = [[f"TN: {int(row[tn_col])}<br>({row[tn_col]/n*100:.1f}%)",
                 f"FP: {int(row[fp_col])}<br>({row[fp_col]/n*100:.1f}%)"],
                [f"FN: {int(row[fn_col])}<br>({row[fn_col]/n*100:.1f}%)",
                 f"TP: {int(row[tp_col])}<br>({row[tp_col]/n*100:.1f}%)"]]
        
        # Create annotations with background colors to simulate colored cells
        annotations = []
        cell_positions = [(0, 0), (0, 1), (1, 0), (1, 1)]  # (y, x) positions
        cell_colors = [green_tn, red_fp, red_fn, green_tp]
        cell_values = [row[tn_col], row[fp_col], row[fn_col], row[tp_col]]
        cell_labels = ['TN', 'FP', 'FN', 'TP']
        
        for (y, x), color, value, label in zip(cell_positions, cell_colors, cell_values, cell_labels):
            annotations.append(dict(
                x=x, y=y,
                text=f"<b>{label}: {int(value)}</b><br>({value/n*100:.1f}%)",
                showarrow=False,
                font=dict(size=14, color='white' if value > 0.5 * max(cell_values) else 'black'),
                bgcolor=color,
                bordercolor='white',
                borderwidth=2,
                width=150,
                height=80
            ))
        
        frame = go.Frame(
            data=[go.Heatmap(
                z=cm,
                text=text,
                texttemplate="",  # Don't show default text, we use annotations
                showscale=False,
                colorscale=[[0, '#f8f9fa'], [1, '#f8f9fa']],  # Light neutral background
                xgap=3,
                ygap=3,
                hovertemplate='%{text}<extra></extra>'
            )],
            layout=dict(annotations=annotations),
            name=f"{row['threshold']:.2f}"
        )
        frames.append(frame)
    
    # Initial frame
    default_idx = (cdf['threshold'] - default_threshold).abs().idxmin()
    default_row = cdf.loc[default_idx]
    
    # Create initial color scheme for default threshold
    tn_intensity_init = default_row[tn_col] / max_correct if max_correct > 0 else 0.5
    fp_intensity_init = default_row[fp_col] / max_incorrect if max_incorrect > 0 else 0.5
    fn_intensity_init = default_row[fn_col] / max_incorrect if max_incorrect > 0 else 0.5
    tp_intensity_init = default_row[tp_col] / max_correct if max_correct > 0 else 0.5
    
    green_tn_init = f"rgba(39, 174, 96, {0.3 + 0.7 * tn_intensity_init})"
    red_fp_init = f"rgba(231, 76, 60, {0.3 + 0.7 * fp_intensity_init})"
    red_fn_init = f"rgba(231, 76, 60, {0.3 + 0.7 * fn_intensity_init})"
    green_tp_init = f"rgba(39, 174, 96, {0.3 + 0.7 * tp_intensity_init})"
    
    cm_init = [[default_row[tn_col], default_row[fp_col]], 
               [default_row[fn_col], default_row[tp_col]]]
    text_init = [[f"TN: {int(default_row[tn_col])}<br>({default_row[tn_col]/n*100:.1f}%)",
                  f"FP: {int(default_row[fp_col])}<br>({default_row[fp_col]/n*100:.1f}%)"],
                 [f"FN: {int(default_row[fn_col])}<br>({default_row[fn_col]/n*100:.1f}%)",
                  f"TP: {int(default_row[tp_col])}<br>({default_row[tp_col]/n*100:.1f}%)"]]
    
    # Create initial annotations with colors
    init_annotations = []
    init_cell_positions = [(0, 0), (0, 1), (1, 0), (1, 1)]
    init_cell_colors = [green_tn_init, red_fp_init, red_fn_init, green_tp_init]
    init_cell_values = [default_row[tn_col], default_row[fp_col], default_row[fn_col], default_row[tp_col]]
    init_cell_labels = ['TN', 'FP', 'FN', 'TP']
    
    for (y, x), color, value, label in zip(init_cell_positions, init_cell_colors, init_cell_values, init_cell_labels):
        init_annotations.append(dict(
            x=x, y=y,
            text=f"<b>{label}: {int(value)}</b><br>({value/n*100:.1f}%)",
            showarrow=False,
            font=dict(size=14, color='white' if value > 0.5 * max(init_cell_values) else 'black'),
            bgcolor=color,
            bordercolor='white',
            borderwidth=2,
            width=150,
            height=80
        ))
    
    fig = go.Figure(data=[
        go.Heatmap(
            z=cm_init,
            text=text_init,
            texttemplate="",  # Don't show default text, we use annotations
            showscale=False,
            colorscale=[[0, '#f8f9fa'], [1, '#f8f9fa']],  # Light neutral background
            xgap=3,
            ygap=3,
            hovertemplate='%{text}<extra></extra>'
        )
    ])
    
    # Add enhanced quick jump buttons
    buttons = []
    if quick_thresholds:
        # Define order for buttons (important thresholds first)
        button_order = ['SENS95', 'YOUDEN_OPT', 'F1_OPT', 'PPV95']
        
        for threshold_key in button_order:
            if threshold_key in quick_thresholds and quick_thresholds[threshold_key] is not None:
                val = quick_thresholds[threshold_key]
                clean_label = threshold_key.replace('_OPT', '').replace('_', ' ')
                button_label = f"{clean_label}: {val:.3f}"
                
                buttons.append(dict(
                    label=button_label,
                    method="animate", 
                    args=[[f"{val:.2f}"], {"frame": {"duration": 0}, "mode": "immediate"}]
                ))
        
        # Add remaining thresholds not in the primary order
        for label, val in quick_thresholds.items():
            if label not in button_order and val is not None:
                clean_label = label.replace('_OPT', '').replace('_', ' ')
                button_label = f"{clean_label}: {val:.3f}"
                
                buttons.append(dict(
                    label=button_label,
                    method="animate",
                    args=[[f"{val:.2f}"], {"frame": {"duration": 0}, "mode": "immediate"}]
                ))
    
    # Apply standard layout for confusion matrix with enhanced title
    apply_standard_layout(fig, "Interactive Confusion Matrix", "confusion")
    fig.update_layout(
        title=dict(
            text="Interactive Confusion Matrix",
            x=0.5,
            font=dict(size=18)
        )
    )
    fig.update_layout(
        xaxis=dict(
            ticktext=['Predicted Negative', 'Predicted Positive'], 
            tickvals=[0, 1], 
            side='top',
            showgrid=False
        ),
        yaxis=dict(
            ticktext=['Actual Negative', 'Actual Positive'], 
            tickvals=[0, 1], 
            autorange='reversed',
            showgrid=False
        ),
        annotations=init_annotations  # Add initial annotations
    )
    
    # Create enhanced slider with special threshold labels
    slider_steps = []
    for _, row in cdf.iterrows():
        threshold_val = row['threshold']
        
        # Check if this threshold matches any special thresholds
        label = f"{threshold_val:.2f}"
        if quick_thresholds:
            for special_label, special_val in quick_thresholds.items():
                if special_val is not None and abs(float(threshold_val) - special_val) < 0.001:
                    clean_label = special_label.replace('_OPT', '').replace('_', ' ')
                    label = f"{clean_label} ({threshold_val:.3f})"
                    break
        
        slider_steps.append(dict(
            label=label,
            method="animate",
            args=[[f"{threshold_val:.2f}"], {"frame": {"duration": 0}, "mode": "immediate"}]
        ))
    
    sliders = [dict(
        steps=slider_steps,
        active=default_idx,
        y=0,  # Position at bottom
        len=0.9,  # Full width
        x=0.1,   # Centered
        xanchor="left",
        currentvalue=dict(
            font=dict(size=16),
            prefix="Threshold: ",
            visible=True,
            xanchor="center"
        ),
        transition=dict(duration=0),
    )]
    
    # Add frames to the figure
    fig.frames = frames
    
    fig.update_layout(
        sliders=sliders,
        updatemenus=[dict(
            buttons=buttons,
            direction="down",
            showactive=True,
            x=1.02,  # Position to the right of the plot
            xanchor="left",
            y=1.0,   # Position at the top
            yanchor="top"
        )] if buttons else None
    )
    
    path = output_dir / "confusion_matrix.html"
    _save_figure(fig, path, save_png)
    return path


# ============================================================================
# PERFORMANCE EVOLUTION PLOTS
# ============================================================================

def plot_metrics_evolution(
    confusion_df: pd.DataFrame,
    anchors: Dict[str, Optional[float]],
    output_dir: Path,
    save_png: bool = True,
) -> Path:
    """Plot how key metrics evolve across thresholds."""
    fig = go.Figure()
    
    # Define metrics to plot with their display names and colors
    metrics_config = [
        ('sensitivity', 'Sensitivity', COLORS['success']),
        ('specificity', 'Specificity', COLORS['primary']),
        ('ppv', 'PPV', COLORS['warning']),
        ('npv', 'NPV', COLORS['info']),
    ]
    
    # Only plot metrics that exist in the dataframe
    for metric_col, display_name, color in metrics_config:
        if metric_col in confusion_df.columns:
            fig.add_trace(go.Scatter(
                x=confusion_df['threshold'],
                y=confusion_df[metric_col],
                mode='lines',
                name=display_name,
                line=dict(color=color, width=2),
                hovertemplate=f'Threshold: %{{x:.3f}}<br>{display_name}: %{{y:.3f}}<extra></extra>'
            ))
    
    # Add vertical lines for key thresholds
    try:
        for label, val in anchors.items():
            if val is not None and 0 <= val <= 1:
                fig.add_vline(
                    x=val,
                    line_color=COLORS['gray'],
                    line_width=1,
                    line_dash="dash",
                    annotation_text=label,
                    annotation_position="top right",
                    annotation=dict(textangle=-45, font=dict(size=10))
                )
    except Exception:
        pass

    apply_standard_layout(fig, "Performance Metrics vs. Threshold", "default")
    fig.update_layout(xaxis=dict(title="Threshold", range=[0, 1], tickformat=".2f"), yaxis=dict(title="Metric Value", range=[0, 1.05], tickformat=".2f"))
    fig.update_layout(
        legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5),
        hovermode='x unified'
    )

    plots_dir = Path(output_dir) / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)
    path = plots_dir / 'metrics_evolution.html'
    _save_figure(fig, path, save_png)
    return path


def plot_risk_stratification_performance(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_dir: Path,
    save_png: bool = True,
    n_bins: int = 10,
) -> Path:
    """Visualize calibration performance by risk group.
    
    Args:
        y_true: True binary labels
        y_pred: Predicted probabilities  
        output_dir: Directory to save the plot
        save_png: Whether to save PNG version
        n_bins: Number of risk stratification bins (default: 10)
    """
    # Create dynamic risk groups based on n_bins
    if n_bins == 5:
        # Special case for 5 bins - use meaningful labels
        risk_bins = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
        risk_labels = ['Very Low\n(0-20%)', 'Low\n(20-40%)', 'Medium\n(40-60%)', 'High\n(60-80%)', 'Very High\n(80-100%)']
        risk_groups = pd.cut(y_pred, bins=risk_bins, labels=risk_labels, include_lowest=True)
    else:
        # Use quantile-based binning for other numbers of bins
        try:
            risk_groups = pd.qcut(y_pred, q=n_bins, duplicates='drop', precision=2)
            risk_labels = [str(interval) for interval in risk_groups.categories]
        except ValueError:
            # Fallback to equal-width bins if quantiles fail
            risk_groups = pd.cut(y_pred, bins=n_bins, include_lowest=True, precision=3)
            risk_labels = [str(interval) for interval in risk_groups.categories]
    
    # Calculate statistics per group
    results = []
    
    # Get unique groups from the actual data and sort them by their order
    if n_bins == 5:
        # For 5 bins, use predefined order
        unique_groups = risk_groups.dropna().unique()
        # Sort by the order they appear in risk_labels
        unique_groups = sorted(unique_groups, key=lambda x: risk_labels.index(str(x)))
    else:
        # For dynamic bins, get categories in proper order
        if hasattr(risk_groups, 'cat') and hasattr(risk_groups.cat, 'categories'):
            unique_groups = risk_groups.cat.categories
        else:
            # Fallback: get unique values and sort them
            unique_groups = sorted(risk_groups.dropna().unique(), key=lambda x: x.left if hasattr(x, 'left') else float(str(x).split(',')[0].strip('(')))
    
    for group in unique_groups:
        mask = risk_groups == group
        if mask.sum() > 0:
            pred_mean = y_pred[mask].mean()
            obs_mean = y_true[mask].mean()
            n = mask.sum()
            
            # Calculate standard error
            se = np.sqrt(obs_mean * (1 - obs_mean) / n) if n > 0 else 0
            
            # Create readable label for the group
            if n_bins == 5:
                group_label = str(group)  # Use the predefined labels
            else:
                # For dynamic bins, create percentage labels from intervals
                if hasattr(group, 'left') and hasattr(group, 'right'):
                    left_pct = group.left * 100
                    right_pct = group.right * 100
                    group_label = f"({left_pct:.0f}%, {right_pct:.0f}%]"
                else:
                    group_label = str(group)
            
            results.append({
                'group': group_label,
                'predicted': pred_mean,
                'observed': obs_mean,
                'se': se,
                'n': n,
                'sort_order': pred_mean  # Add sort key for ordering
            })
    
    # Sort results by predicted mean to ensure ascending risk order
    results.sort(key=lambda x: x['sort_order'])
    
    df = pd.DataFrame(results)
    
    # Create grouped bar chart
    fig = go.Figure()
    
    # Predicted rates
    fig.add_trace(go.Bar(
        name='Mean Predicted',
        x=df['group'],
        y=df['predicted'],
        marker_color=COLORS['secondary'],
        hovertemplate='Group: %{x}<br>Mean Predicted: %{y:.3f}<extra></extra>'
    ))
    
    # Observed rates with error bars
    fig.add_trace(go.Bar(
        name='Observed Rate',
        x=df['group'],
        y=df['observed'],
        error_y=dict(
            type='data',
            array=df['se'] * 1.96,  # 95% CI
            visible=True,
            color=COLORS['dark']
        ),
        marker_color=COLORS['primary'],
        hovertemplate='Group: %{x}<br>Mean Obs: %{y:.3f} ± SE<br>N: %{customdata}',
        customdata=df['n'],
    ))

    apply_standard_layout(fig, "Calibration by Risk Group", "reliability")
    fig.update_layout(
        xaxis=dict(title="Risk Group"), 
        yaxis=dict(title="Rate", range=[0, 0.6]),
        barmode='group',
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.15,
            xanchor="center",
            x=0.5
        )
    )

    plots_dir = Path(output_dir) / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)
    path = plots_dir / 'risk_stratification.html'
    _save_figure(fig, path, save_png)
    return path


def plot_clinical_decision_impact(
    confusion_df: pd.DataFrame,
    prevalence: float,
    anchors: Dict[str, Optional[float]],
    output_dir: Path,
    save_png: bool = True,
) -> Path:
    """Plot clinical decision impact using enhanced grouped bar chart visualization.
    
    Creates a comprehensive view of patient outcomes per 1000 patients showing:
    - True Positives (correctly identified cases) 
    - True Negatives (correctly identified non-cases)
    - False Positives (unnecessary interventions)
    - False Negatives (missed cases)
    """
    # Add debugging
    logger.info(f"plot_clinical_decision_impact called with confusion_df shape: {confusion_df.shape}")
    logger.info(f"confusion_df columns: {list(confusion_df.columns)}")
    logger.info(f"confusion_df head: {confusion_df.head()}")
    logger.info(f"prevalence: {prevalence}")
    
    # Check if we have the required data
    if confusion_df.empty:
        logger.warning("confusion_df is empty, cannot create clinical decision impact plot")
        return None
    
    required_columns = ['threshold', 'sensitivity', 'specificity']
    missing_columns = [col for col in required_columns if col not in confusion_df.columns]
    if missing_columns:
        logger.warning(f"Missing required columns: {missing_columns}")
        return None
    
    # Calculate outcomes per 1000 patients
    n_per_1000 = 1000
    
    tp_per_1000 = confusion_df['sensitivity'] * prevalence * n_per_1000
    fn_per_1000 = (1 - confusion_df['sensitivity']) * prevalence * n_per_1000
    fp_per_1000 = (1 - confusion_df['specificity']) * (1 - prevalence) * n_per_1000
    tn_per_1000 = confusion_df['specificity'] * (1 - prevalence) * n_per_1000
    
    # Select key thresholds for grouped bar chart (every 10th point + anchors)
    step = max(1, len(confusion_df) // 10)  # Show ~10 bars
    selected_indices = list(range(0, len(confusion_df), step))
    
    # Add anchor threshold indices
    anchor_indices = set()
    if anchors:
        for label, val in anchors.items():
            if val is not None and 0 <= val <= 1:
                # Find closest threshold
                closest_idx = (confusion_df['threshold'] - val).abs().idxmin()
                anchor_indices.add(closest_idx)
    
    # Combine and sort indices
    all_indices = sorted(set(selected_indices) | anchor_indices)
    
    # Extract data for selected thresholds
    selected_data = confusion_df.iloc[all_indices].copy()
    selected_tp = tp_per_1000.iloc[all_indices]
    selected_tn = tn_per_1000.iloc[all_indices]
    selected_fp = fp_per_1000.iloc[all_indices]
    selected_fn = fn_per_1000.iloc[all_indices]
    
    # Create threshold labels with anchor names
    threshold_labels = []
    for idx, row in selected_data.iterrows():
        threshold_val = row['threshold']
        label = f"{threshold_val:.2f}"
        
        # Check if this is an anchor threshold
        if anchors:
            for anchor_label, anchor_val in anchors.items():
                if anchor_val is not None and abs(threshold_val - anchor_val) < 0.01:
                    clean_anchor = anchor_label.replace('_OPT', '').replace('_', ' ')
                    label = f"{clean_anchor}<br>({threshold_val:.2f})"
                    break
        
        threshold_labels.append(label)
    
    # Create grouped bar chart
    fig = go.Figure()
    
    # Define enhanced color scheme
    colors = {
        'TP': '#27ae60',      # Dark green (good - caught cases)
        'TN': '#2ecc71',      # Light green (good - correctly ruled out)  
        'FP': '#e74c3c',      # Dark red (bad - unnecessary interventions)
        'FN': '#c0392b'       # Darker red (bad - missed cases)
    }
    
    # Add grouped bars
    x_pos = list(range(len(threshold_labels)))
    
    # True Positives (Correctly identified cases)
    fig.add_trace(go.Bar(
        x=x_pos,
        y=selected_tp,
        name='True Positives (Correctly Identified Cases)',
        marker_color=colors['TP'],
        hovertemplate='<b>True Positives</b><br>' +
                      'Threshold: %{x}<br>' +
                      'Correctly identified cases: %{y:.0f}/1000 patients<br>' +
                      f'Out of {prevalence*1000:.0f} total cases per 1000<extra></extra>',
        text=[f"{val:.0f}" if val > 50 else "" for val in selected_tp],
        textposition='inside',
        textfont=dict(color='white', size=9)
    ))
    
    # True Negatives (Correctly ruled out)
    fig.add_trace(go.Bar(
        x=x_pos,
        y=selected_tn,
        name='True Negatives (Correctly Ruled Out)',
        marker_color=colors['TN'],
        hovertemplate='<b>True Negatives</b><br>' +
                      'Threshold: %{x}<br>' +
                      'Correctly ruled out: %{y:.0f}/1000 patients<br>' +
                      f'Out of {(1-prevalence)*1000:.0f} total non-cases per 1000<extra></extra>',
        text=[f"{val:.0f}" if val > 50 else "" for val in selected_tn],
        textposition='inside',
        textfont=dict(color='white', size=9)
    ))
    
    # False Positives (Unnecessary interventions)
    fig.add_trace(go.Bar(
        x=x_pos,
        y=selected_fp,
        name='False Positives (Unnecessary Interventions)',
        marker_color=colors['FP'],
        hovertemplate='<b>False Positives</b><br>' +
                      'Threshold: %{x}<br>' +
                      'Unnecessary interventions: %{y:.0f}/1000 patients<br>' +
                      'Cost: unnecessary testing, patient anxiety, resource waste<extra></extra>',
        text=[f"{val:.0f}" if val > 50 else "" for val in selected_fp],
        textposition='inside',
        textfont=dict(color='white', size=9)
    ))
    
    # False Negatives (Missed cases)
    fig.add_trace(go.Bar(
        x=x_pos,
        y=selected_fn,
        name='False Negatives (Missed Cases)',
        marker_color=colors['FN'],
        hovertemplate='<b>False Negatives</b><br>' +
                      'Threshold: %{x}<br>' +
                      'Missed cases: %{y:.0f}/1000 patients<br>' +
                      'Risk: delayed treatment, worse outcomes<extra></extra>',
        text=[f"{val:.0f}" if val > 50 else "" for val in selected_fn],
        textposition='inside',
        textfont=dict(color='white', size=9)
    ))
    
    # Clean, simple title
    title_text = f"Clinical Decision Impact Analysis<br><sub>Patient outcomes per 1,000 population (Prevalence: {prevalence*100:.1f}%)</sub>"
    
    # Apply enhanced layout with extra bottom margin for legend
    apply_standard_layout(fig, title_text, "clinical_impact")
    
    # Add significant bottom margin to accommodate the legend far below
    fig.update_layout(
        margin=dict(l=80, r=80, t=100, b=180),  # Much larger bottom margin for legend
        height=650  # Increase height to accommodate the extra margin
    )
    
    fig.update_layout(
        xaxis=dict(
            title=dict(
                text="Decision Threshold",
                standoff=20  # Add extra space between title and axis
            ),
            ticktext=threshold_labels,
            tickvals=x_pos,
            tickangle=-45 if len(threshold_labels) > 6 else 0,
            showgrid=True,
            gridcolor=COLORS['light_gray']
        ),
        yaxis=dict(
            title="Patients per 1,000 Population",
            showgrid=True,
            gridcolor=COLORS['light_gray'],
            range=[0, max(selected_tp.max(), selected_tn.max(), selected_fp.max(), selected_fn.max()) * 1.1]
        ),
        barmode='group',
        bargap=0.1,
        bargroupgap=0.05,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.5,  # Move legend much further down to completely avoid overlap
            xanchor="center",
            x=0.5,
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor=COLORS['light_gray'],
            borderwidth=1
        ),
        hovermode='x unified'
    )

    plots_dir = Path(output_dir) / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)
    path = plots_dir / 'clinical_decision_impact.html'
    _save_figure(fig, path, save_png)
    return path


# ============================================================================
# DASHBOARD AND HEATMAPS
# ============================================================================

def create_performance_dashboard(
    roc_data: Dict[str, Any],
    pr_data: Dict[str, Any],
    calibration_data: Dict[str, Any],
    score_data: Dict[str, np.ndarray],
    model_name: str = "Model",
    key_metrics: Optional[Dict[str, Any]] = None,
) -> go.Figure:
    """Create a 4-panel dashboard (ROC, PR, Calibration, Score Distribution)."""
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            f"ROC Curve (AUC={roc_data.get('auc', roc_data.get('ROC_AUC', 0)):.3f})",
            f"PR Curve (AUC={pr_data.get('pr_auc', 0):.3f})",
            "Calibration Plot",
            "Score Distribution",
        ),
        specs=[[{"type": "scatter"}, {"type": "scatter"}],
               [{"type": "scatter"}, {"type": "histogram"}]],
        vertical_spacing=0.12,
        horizontal_spacing=0.12,
    )

    # ROC
    fig.add_trace(
        go.Scatter(
            x=roc_data["fpr"], 
            y=roc_data["tpr"], 
            mode="lines",
            line=dict(color=COLORS['primary'], width=2),
            name="ROC",
            showlegend=False
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1], 
            y=[0, 1], 
            mode="lines",
            line=dict(color=COLORS['gray'], width=1, dash="dash"),
            name="Random",
            showlegend=False
        ),
        row=1, col=1,
    )

    # PR
    fig.add_trace(
        go.Scatter(
            x=pr_data["recall"], 
            y=pr_data["precision"], 
            mode="lines",
            line=dict(color=COLORS['success'], width=2),
            name="PR",
            showlegend=False
        ),
        row=1, col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1], 
            y=[pr_data["prevalence"], pr_data["prevalence"]], 
            mode="lines",
            line=dict(color=COLORS['gray'], width=1, dash="dash"),
            name="Baseline",
            showlegend=False
        ),
        row=1, col=2,
    )

    # Calibration
    if isinstance(calibration_data, list):
        cal_df = pd.DataFrame(calibration_data)
    else:
        cal_df = calibration_data
    
    fig.add_trace(
        go.Scatter(
            x=[0, 1], 
            y=[0, 1], 
            mode="lines",
            line=dict(color=COLORS['gray'], width=1, dash="dash"),
            name="Perfect",
            showlegend=False
        ),
        row=2, col=1,
    )
    
    # Add confidence intervals if available
    if 'ci_width' in cal_df.columns:
        ci_array = cal_df["ci_width"].values if hasattr(cal_df["ci_width"], 'values') else cal_df["ci_width"]
        fig.add_trace(
            go.Scatter(
                x=cal_df["mean_predicted"],
                y=cal_df["mean_observed"],
            error_y=dict(
                type="data",
                    array=[c/2 for c in ci_array] if isinstance(ci_array, list) else ci_array / 2,
                    visible=True,
                    color=COLORS['primary'],
                ),
                mode="markers+lines",
                marker=dict(size=8, color=COLORS['primary']),
                line=dict(color=COLORS['primary'], width=2),
            name="Observed",
            showlegend=False,
        ),
        row=2, col=1,
    )
    else:
        fig.add_trace(
            go.Scatter(
                x=cal_df["mean_predicted"],
                y=cal_df["mean_observed"],
                mode="markers+lines",
                marker=dict(size=8, color=COLORS['primary']),
                line=dict(color=COLORS['primary'], width=2),
                name="Observed",
                showlegend=False,
            ),
        row=2, col=1,
    )

    # Score Distribution
    y_pred = score_data["y_pred"]
    y_true = score_data["y_true"]
    
    fig.add_trace(
        go.Histogram(
            x=y_pred[y_true == 0], 
            name="Negatives", 
            opacity=0.6,
            marker_color=COLORS['secondary'],
            showlegend=False
        ),
        row=2, col=2,
    )
    fig.add_trace(
        go.Histogram(
            x=y_pred[y_true == 1], 
            name="Positives", 
            opacity=0.6,
            marker_color=COLORS['danger'],
            showlegend=False
        ),
        row=2, col=2,
    )

    # Update axes
    fig.update_xaxes(title_text="FPR", row=1, col=1, range=[0, 1])
    fig.update_yaxes(title_text="TPR", row=1, col=1, range=[0, 1])
    fig.update_xaxes(title_text="Recall", row=1, col=2, range=[0, 1])
    fig.update_yaxes(title_text="Precision", row=1, col=2, range=[0, 1])
    fig.update_xaxes(title_text="Mean Predicted", row=2, col=1, range=[0, 1])
    fig.update_yaxes(title_text="Observed Rate", row=2, col=1, range=[0, 1])
    fig.update_xaxes(title_text="Predicted Score", row=2, col=2, range=[0, 1])
    fig.update_yaxes(title_text="Count", row=2, col=2)

    # Title with metrics
    title_text = f"<b>{model_name} - Performance Dashboard</b>"
    if key_metrics:
        suffix = []
        ece = key_metrics.get("ece")
        bss = key_metrics.get("brier_skill")
        if ece is not None:
            suffix.append(f"ECE: {ece:.3f}")
        if bss is not None:
            suffix.append(f"BSS: {bss:.3f}")
        if suffix:
            title_text += f"<br><sub>{' | '.join(suffix)}</sub>"

    apply_standard_layout(fig, title_text, "dashboard")
    fig.update_layout(showlegend=False)
    return fig


def create_threshold_heatmap(
    threshold_df: pd.DataFrame,
    highlight_rows: List[str] = ['SENS95', 'YOUDEN_OPT'],
    model_name: str = "Model",
) -> go.Figure:
    """Create heatmap of metrics across thresholds."""
    # Metrics to display
    available_metrics = []
    metric_display_names = {
        'sensitivity': 'Sensitivity',
        'specificity': 'Specificity',
        'ppv': 'PPV',
        'npv': 'NPV',
        'f1_score': 'F1 Score',
        'accuracy': 'Accuracy',
        'youden_j': "Youden's J",
        'nns': 'NNS',
    }
    
    for metric in metric_display_names:
        if metric in threshold_df.columns:
            available_metrics.append(metric)
    
    # Prepare data - select only highlight rows
    label_col = 'threshold' if 'threshold' in threshold_df.columns else threshold_df.columns[0]
    df_sel = threshold_df[threshold_df[label_col].astype(str).isin(highlight_rows)].copy()
    
    if df_sel.empty:
        # Fallback: use all rows
        df_sel = threshold_df.copy()
    
    # Create matrix
    z = []
    y_labels = []
    x_labels = list(df_sel[label_col])
    
    for metric in available_metrics:
        if metric in df_sel.columns:
            values = df_sel[metric].values
            z.append(values)
            y_labels.append(metric_display_names.get(metric, metric))
    
    z = np.array(z)
    
    # Normalize per metric (row) for color scale
    z_norm = np.zeros_like(z)
    for i in range(z.shape[0]):
        row_min = z[i].min()
        row_max = z[i].max()
        if row_max > row_min:
            z_norm[i] = (z[i] - row_min) / (row_max - row_min)
    else:
            z_norm[i] = 0.5
    
    # Create hover text with actual values
    hover_text = []
    for i, metric in enumerate(available_metrics):
        row_text = []
        for j, val in enumerate(z[i]):
            if metric == 'nns':
                text = f"{metric_display_names[metric]}: {val:.1f}"
        else:
            text = f"{metric_display_names[metric]}: {val:.3f}"
        row_text.append(text)
        hover_text.append(row_text)
    
    # Create heatmap
    fig = go.Figure(data=go.Heatmap(
        z=z_norm,
        text=z.round(3),
        texttemplate='%{text}',
        customdata=hover_text,
        hovertemplate='%{customdata}<br>Threshold: %{x}<extra></extra>',
        x=x_labels,
        y=y_labels,
        colorscale=HEATMAP_COLORSCALES['performance'],
        showscale=False,
    ))
    
    # Add stars for best values per metric
    annotations = []
    for i, metric in enumerate(available_metrics):
        if metric in ['sensitivity', 'specificity', 'ppv', 'npv', 'f1_score', 'accuracy', 'youden_j']:
            best_idx = np.argmax(z[i])
        else:  # NNS - lower is better
            best_idx = np.argmin(z[i])
        
        annotations.append(dict(
            x=x_labels[best_idx],
            y=y_labels[i],
            text='★',
            showarrow=False,
            font=dict(color='white', size=16),
            bgcolor='rgba(0,0,0,0.4)',
            borderpad=2,
        ))

    # Apply heatmap layout
    apply_standard_layout(fig, f"{model_name} - Performance by Threshold", "heatmap")
    fig.update_layout(xaxis=dict(title="Threshold", tickangle=-45, side="bottom"), yaxis=dict(title="Metric"))

    return fig


def create_clinical_impact_heatmap(
    clinical_metrics: Dict[str, Dict[str, float]],
    model_name: str = "Model",
) -> go.Figure:
    """Create heatmap showing clinical impact metrics across thresholds."""
    # Extract data
    thresholds = []
    nns_values = []
    fp_per_1000 = []
    fn_per_1000 = []
    
    for thresh_key, metrics in clinical_metrics.items():
        thresholds.append(thresh_key.replace('threshold_', ''))
        nns_values.append(metrics.get('nns', 0))
        fp_per_1000.append(metrics.get('false_positives_per_1000', 0))
        fn_per_1000.append(metrics.get('false_negatives_per_1000', 0))
    
    # Create matrix
    z = np.array([nns_values, fp_per_1000, fn_per_1000])
    y_labels = ['NNS', 'FP per 1000', 'FN per 1000']
    
    # Normalize for color (lower is better for all)
    z_norm = np.zeros_like(z)
    for i in range(z.shape[0]):
        row_min = z[i].min()
        row_max = z[i].max()
        if row_max > row_min:
            # Invert so lower values are green
            z_norm[i] = 1 - (z[i] - row_min) / (row_max - row_min)
        else:
            z_norm[i] = 0.5
    
    # Create heatmap
    colorscale = HEATMAP_COLORSCALES['clinical']

    fig = go.Figure(data=go.Heatmap(
        z=z_norm,
        text=z.round(1),
        texttemplate='%{text}',
        x=thresholds,
        y=y_labels,
        colorscale=colorscale,
        showscale=False,
        hovertemplate='<b>%{y}</b><br>Threshold: %{x}<br>Value: %{text}<extra></extra>'
    ))

    apply_standard_layout(fig, f"{model_name} - Clinical Impact", "heatmap")
    fig.update_layout(xaxis=dict(title="Threshold", side="bottom"), yaxis=dict(title="Clinical Metric"))

    return fig
