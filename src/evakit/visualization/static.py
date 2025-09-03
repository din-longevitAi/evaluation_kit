"""Static visualization fallback for large datasets.

This module provides matplotlib/seaborn-based static plots as fallbacks
when Plotly interactive plots would consume too much memory for large datasets.

The plots maintain the same visual design and information density as the
interactive versions but use static rendering to avoid DOM memory issues.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    import seaborn as sns
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    plt = None
    sns = None

logger = logging.getLogger(__name__)

# Static plot styling to match Plotly design
STATIC_STYLE = {
    'figure.figsize': (10, 6),
    'axes.linewidth': 1,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'font.size': 11,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
}

COLORS = {
    'primary': '#0066cc',
    'secondary': '#3498db', 
    'success': '#27ae60',
    'warning': '#f39c12',
    'danger': '#e74c3c',
    'gray': '#7f8c8d',
    'light_gray': '#bdc3c7',
}


class StaticPlotGenerator:
    """Generate static plots for large datasets using matplotlib/seaborn."""
    
    def __init__(self):
        """Initialize static plot generator."""
        if not HAS_MATPLOTLIB:
            logger.warning("Matplotlib not available. Static plots will be skipped.")
        else:
            # Apply consistent styling
            plt.style.use('default')
            plt.rcParams.update(STATIC_STYLE)
    
    def plot_roc_static(
        self,
        discrimination: Any,
        output_dir: Path,
        anchors: Optional[Dict[str, float]] = None,
        sample_size: Optional[int] = None
    ) -> Optional[Path]:
        """Generate static ROC curve."""
        if not HAS_MATPLOTLIB:
            return None
        
        fpr = np.asarray(discrimination.roc_curve["fpr"])
        tpr = np.asarray(discrimination.roc_curve["tpr"])
        auc_val = discrimination.roc_auc
        
        # Sample data if needed for plotting
        if sample_size and len(fpr) > sample_size:
            indices = np.linspace(0, len(fpr)-1, sample_size, dtype=int)
            fpr = fpr[indices]
            tpr = tpr[indices]
        
        fig, ax = plt.subplots(figsize=(8, 8))
        
        # Main ROC curve
        ax.plot(fpr, tpr, color=COLORS['primary'], linewidth=3, 
                label=f'Model (AUC={auc_val:.3f})')
        
        # Reference line
        ax.plot([0, 1], [0, 1], color=COLORS['gray'], linewidth=2, 
                linestyle='--', label='Random')
        
        # Add anchor points if provided
        if anchors:
            for i, (label, _) in enumerate(anchors.items()):
                if i < 5:  # Limit to 5 anchors to avoid clutter
                    # This would require the actual threshold calculation
                    # Simplified for now - would need full implementation
                    pass
        
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title(f'ROC Curve (AUC = {auc_val:.3f})')
        ax.legend(loc='lower right')
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        ax.set_aspect('equal')
        
        # Save plot
        output_path = Path(output_dir) / 'roc_static.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved static ROC plot to {output_path}")
        return output_path
    
    def plot_pr_static(
        self,
        discrimination: Any,
        prevalence: float,
        output_dir: Path,
        anchors: Optional[Dict[str, float]] = None,
        sample_size: Optional[int] = None
    ) -> Optional[Path]:
        """Generate static Precision-Recall curve."""
        if not HAS_MATPLOTLIB:
            return None
        
        precision = np.asarray(discrimination.pr_curve["precision"])
        recall = np.asarray(discrimination.pr_curve["recall"])
        pr_auc = discrimination.pr_auc
        
        # Sample data if needed
        if sample_size and len(precision) > sample_size:
            indices = np.linspace(0, len(precision)-1, sample_size, dtype=int)
            precision = precision[indices]
            recall = recall[indices]
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # Main PR curve
        ax.plot(recall, precision, color=COLORS['primary'], linewidth=3,
                label=f'Model (AUC={pr_auc:.3f})')
        
        # Baseline
        ax.axhline(y=prevalence, color=COLORS['gray'], linewidth=2,
                   linestyle='--', label=f'Baseline ({prevalence:.3f})')
        
        ax.set_xlabel('Recall (Sensitivity)')
        ax.set_ylabel('Precision (PPV)')
        ax.set_title(f'Precision-Recall Curve (AUC = {pr_auc:.3f})')
        ax.legend(loc='upper right')
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        
        output_path = Path(output_dir) / 'pr_static.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved static PR plot to {output_path}")
        return output_path
    
    def plot_calibration_static(
        self,
        deciles: List[Dict[str, float]],
        output_dir: Path
    ) -> Optional[Path]:
        """Generate static calibration plot."""
        if not HAS_MATPLOTLIB:
            return None
        
        df = pd.DataFrame(deciles)
        
        fig, ax = plt.subplots(figsize=(8, 8))
        
        # Perfect calibration line
        ax.plot([0, 1], [0, 1], color=COLORS['gray'], linewidth=2,
                linestyle='--', label='Perfect')
        
        # Observed calibration with error bars
        if 'ci_width' in df.columns:
            yerr = df['ci_width'].values / 2
        else:
            yerr = None
        
        ax.errorbar(df['mean_predicted'], df['mean_observed'], 
                   yerr=yerr, color=COLORS['primary'], linewidth=3,
                   marker='o', markersize=8, capsize=5, capthick=2,
                   label='Observed')
        
        ax.set_xlabel('Mean Predicted Probability')  
        ax.set_ylabel('Observed Event Rate')
        ax.set_title('Calibration Plot')
        ax.legend()
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        ax.set_aspect('equal')
        
        output_path = Path(output_dir) / 'calibration_static.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved static calibration plot to {output_path}")
        return output_path
    
    def plot_decision_curve_static(
        self,
        decision_curve: pd.DataFrame,
        anchors: Optional[Dict[str, float]],
        output_dir: Path,
        sample_size: Optional[int] = None
    ) -> Optional[Path]:
        """Generate static decision curve analysis plot."""
        if not HAS_MATPLOTLIB:
            return None
        
        # Handle different column naming conventions
        threshold_col = "threshold" if "threshold" in decision_curve.columns else "thresholds"
        net_benefit_col = "net_benefit_model" if "net_benefit_model" in decision_curve.columns else "net_benefit"
        treat_all_col = "net_benefit_all" if "net_benefit_all" in decision_curve.columns else "treat_all"
        
        df = decision_curve.copy()
        
        # Sample data if needed
        if sample_size and len(df) > sample_size:
            indices = np.linspace(0, len(df)-1, sample_size, dtype=int)
            df = df.iloc[indices]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Model net benefit
        ax.plot(df[threshold_col], df[net_benefit_col], 
                color=COLORS['primary'], linewidth=3, label='Model')
        
        # Treat all
        ax.plot(df[threshold_col], df[treat_all_col],
                color=COLORS['danger'], linewidth=2, linestyle='--', label='Treat All')
        
        # Treat none (always 0)
        ax.axhline(y=0, color=COLORS['gray'], linewidth=2, 
                   linestyle=':', label='Treat None')
        
        # Add vertical lines for anchors
        if anchors:
            for label, val in anchors.items():
                if val is not None and 0 <= val <= 1:
                    ax.axvline(x=val, color=COLORS['secondary'], 
                              linewidth=1, linestyle='-', alpha=0.7)
                    ax.text(val, ax.get_ylim()[1] * 0.9, 
                           label.replace('_OPT', '').replace('_', ' ').title(),
                           rotation=90, va='top', ha='right', fontsize=9)
        
        ax.set_xlabel('Threshold Probability')
        ax.set_ylabel('Net Benefit')
        ax.set_title('Decision Curve Analysis')
        ax.legend(loc='upper right')
        ax.set_xlim([0, 1])
        
        output_path = Path(output_dir) / 'decision_curve_static.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved static decision curve plot to {output_path}")
        return output_path
    
    def plot_threshold_heatmap_static(
        self,
        threshold_df: pd.DataFrame,
        model_name: str,
        output_dir: Path,
        highlight_rows: Optional[List[str]] = None
    ) -> Optional[Path]:
        """Generate static threshold performance heatmap."""
        if not HAS_MATPLOTLIB:
            return None
        
        # Select key metrics for heatmap
        metrics = ['sensitivity', 'specificity', 'ppv', 'npv']
        available_metrics = [m for m in metrics if m in threshold_df.columns]
        
        if not available_metrics:
            logger.warning("No suitable metrics found for heatmap")
            return None
        
        # Create heatmap data
        heatmap_data = threshold_df[['threshold'] + available_metrics].copy()
        
        # Handle special threshold labels
        heatmap_data['threshold_label'] = heatmap_data['threshold'].astype(str)
        
        # Set threshold labels as index
        heatmap_data = heatmap_data.set_index('threshold_label')[available_metrics]
        
        fig, ax = plt.subplots(figsize=(10, max(6, len(heatmap_data) * 0.4)))
        
        # Create heatmap
        sns.heatmap(heatmap_data, annot=True, fmt='.3f', cmap='RdYlGn',
                   center=0.5, ax=ax, cbar_kws={'label': 'Performance'})
        
        ax.set_title(f'Threshold Performance Heatmap - {model_name}')
        ax.set_xlabel('Metrics')
        ax.set_ylabel('Thresholds')
        
        # Highlight special rows if specified
        if highlight_rows:
            for i, label in enumerate(heatmap_data.index):
                if any(highlight in str(label) for highlight in highlight_rows):
                    # Add border to highlight
                    rect = patches.Rectangle((0, i), len(available_metrics), 1,
                                           linewidth=3, edgecolor='red', facecolor='none')
                    ax.add_patch(rect)
        
        plt.tight_layout()
        
        output_path = Path(output_dir) / 'threshold_heatmap_static.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved static threshold heatmap to {output_path}")
        return output_path


def create_static_plot_summary(
    results: Any,
    output_dir: Path,
    plot_generator: Optional[StaticPlotGenerator] = None
) -> Optional[Path]:
    """Create a summary document listing generated static plots."""
    if plot_generator is None:
        plot_generator = StaticPlotGenerator()
    
    if not HAS_MATPLOTLIB:
        return None
    
    summary_path = Path(output_dir) / 'static_plots_summary.html'
    
    # Generate basic HTML summary
    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Static Plots Summary - {results.metadata.name}</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 20px; }}
            .plot-container {{ margin: 20px 0; text-align: center; }}
            .plot-container img {{ max-width: 100%; height: auto; border: 1px solid #ddd; }}
            .plot-title {{ font-size: 18px; font-weight: bold; margin: 10px 0; }}
            .note {{ background: #f0f8ff; padding: 10px; border-left: 4px solid #0066cc; }}
        </style>
    </head>
    <body>
        <h1>Static Plots Summary</h1>
        <div class="note">
            <strong>Note:</strong> Static plots were generated due to large dataset size ({results.validation.n_samples:,} samples) 
            to optimize memory usage and performance.
        </div>
        
        <div class="plot-container">
            <div class="plot-title">ROC Curve</div>
            <img src="roc_static.png" alt="ROC Curve" />
        </div>
        
        <div class="plot-container">
            <div class="plot-title">Precision-Recall Curve</div>
            <img src="pr_static.png" alt="PR Curve" />
        </div>
        
        <div class="plot-container">
            <div class="plot-title">Calibration Plot</div>
            <img src="calibration_static.png" alt="Calibration Plot" />
        </div>
        
        <div class="plot-container">
            <div class="plot-title">Decision Curve Analysis</div>
            <img src="decision_curve_static.png" alt="Decision Curve" />
        </div>
        
        <div class="plot-container">
            <div class="plot-title">Threshold Performance Heatmap</div>
            <img src="threshold_heatmap_static.png" alt="Threshold Heatmap" />
        </div>
    </body>
    </html>
    """
    
    try:
        with open(summary_path, 'w') as f:
            f.write(html_content)
        logger.info(f"Created static plots summary at {summary_path}")
        return summary_path
    except Exception as e:
        logger.error(f"Failed to create static plots summary: {e}")
        return None
