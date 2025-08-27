"""Comparison report generation for EvaKit model comparison.

This module provides functions to generate comprehensive HTML reports
comparing two binary classification models.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime

from jinja2 import Environment, FileSystemLoader, select_autoescape
from config import ComparisonResults, EvaluationResults

logger = logging.getLogger(__name__)


def _create_jinja_env(template_dir: Path) -> Environment:
    """Create Jinja2 environment with custom filters."""
    env = Environment(
        loader=FileSystemLoader(template_dir),
        autoescape=select_autoescape(['html', 'xml']),
        trim_blocks=True,
        lstrip_blocks=True
    )
    
    # Add custom filters
    def number_format(value):
        """Format numbers with thousands separators."""
        if isinstance(value, (int, float)):
            return f"{value:,}"
        return value
    
    def round_filter(value, decimals=3):
        """Round numbers to specified decimal places."""
        if isinstance(value, (int, float)):
            return round(value, decimals)
        return value
    
    env.filters['number_format'] = number_format
    env.filters['round'] = round_filter
    
    return env


def _read_plot_file(file_path: Path) -> str:
    """Read plot HTML file content safely."""
    try:
        return file_path.read_text(encoding='utf-8') if file_path.exists() else ''
    except Exception as e:
        logger.warning(f"Could not read plot file {file_path}: {e}")
        return ''


def _make_iframe(src: str, title: str, height: int = 500) -> str:
    """Create iframe HTML for embedding plots."""
    return f'<iframe src="{src}" width="100%" height="{height}" frameborder="0" title="{title}"></iframe>'


def generate_comparison_report(
    comparison_results: ComparisonResults,
    output_dir: Path,
    plot_paths: Optional[Dict[str, Path]] = None,
    template_dir: Path = Path(__file__).parent / "templates",
    output_filename: str = "comparison_report.html"
) -> Path:
    """Generate comprehensive comparison report HTML.
    
    Args:
        comparison_results: Complete comparison results
        output_dir: Directory where the report will be saved
        plot_paths: Optional dictionary of plot paths from comparison pipeline
        template_dir: Directory containing Jinja2 templates
        output_filename: Name of the output HTML file
        
    Returns:
        Path to the generated report file
    """
    logger.info("Generating comprehensive comparison report...")
    
    # Ensure output directory exists
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup Jinja2 environment
    env = _create_jinja_env(template_dir)
    template = env.get_template('comparison_report.html.j2')
    
    # Individual model plots (from single-model evaluation subdirectories)
    # The individual model directories are at the parent level of output_dir
    base_dir = output_dir.parent if output_dir.name == 'comparison_analysis' else output_dir
    model1_plots = _load_individual_model_plots(base_dir, 'model1_individual')
    model2_plots = _load_individual_model_plots(base_dir, 'model2_individual')
    
    # Comparison plots (from comparison analysis plots directory)
    # The plots directory is also at the parent level
    comparison_plots = _load_comparison_plots(base_dir, plot_paths)
    
    # Build comprehensive template context
    context = {
        # Core comparison data
        'comparison_results': comparison_results,
        'comparison_metadata': comparison_results.comparison_metadata,
        'comparison_summary': comparison_results.comparison_summary,
        'model1_results': comparison_results.model1_results,
        'model2_results': comparison_results.model2_results,
        'performance_differences': comparison_results.performance_differences,
        'statistical_tests': comparison_results.statistical_tests or {},
        
        # Individual model plots
        'model1_plots': model1_plots,
        'model2_plots': model2_plots,
        
        # Comparison plots
        **comparison_plots,
        
        # Additional context
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M'),
        'generation_time': datetime.now().isoformat(),
    }
    
    # Render template
    try:
        html_content = template.render(**context)
        
        # Write report file
        output_path = output_dir / output_filename
        output_path.write_text(html_content, encoding='utf-8')
        
        logger.info(f"Comparison report generated successfully: {output_path}")
        logger.info(f"Report size: {len(html_content):,} characters")
        
        return output_path
        
    except Exception as e:
        logger.error(f"Failed to generate comparison report: {e}")
        raise


def _load_individual_model_plots(output_dir: Path, model_name: str) -> Dict[str, str]:
    """Load individual model plots from subdirectory.
    
    Args:
        output_dir: Base output directory
        model_name: Name of the model subdirectory (e.g., 'model1', 'model2')
        
    Returns:
        Dictionary of plot names to HTML content or iframes
    """
    plots = {}
    model_dir = output_dir / model_name
    
    if not model_dir.exists():
        logger.warning(f"Model directory not found: {model_dir}")
        return plots
    
    # Direct HTML files (embedded content)
    direct_files = {
        'fig_roc': 'roc.html',
        'fig_pr': 'pr.html', 
        'fig_hist': 'hist_scores.html',
        'fig_reliability': 'reliability.html',
        'fig_confusion': 'confusion_matrix.html',
        'fig_dca': 'decision_curve.html',
    }
    
    for plot_key, filename in direct_files.items():
        file_path = model_dir / filename
        plots[plot_key] = _read_plot_file(file_path)
    
    # Subplot files (direct HTML content - better than iframes for reliability) 
    plots_subdir = model_dir / 'plots'
    if plots_subdir.exists():
        subplot_files = {
            'fig_metrics_evolution': 'metrics_evolution.html',
            'fig_risk_strat': 'risk_stratification.html',
            'fig_clinical_decision_impact': 'clinical_decision_impact.html',
            'fig_threshold_heatmap': 'threshold_heatmap.html',
            'fig_clinical_heatmap': 'clinical_heatmap.html',
        }
        
        for plot_key, filename in subplot_files.items():
            file_path = plots_subdir / filename
            if file_path.exists():
                plots[plot_key] = _read_plot_file(file_path)
            else:
                plots[plot_key] = ''
    
    logger.info(f"Loaded {len([v for v in plots.values() if v])} plots for {model_name}")
    return plots


def _load_comparison_plots(output_dir: Path, plot_paths: Optional[Dict[str, Path]] = None) -> Dict[str, str]:
    """Load comparison plots generated by the comparison pipeline.
    
    Args:
        output_dir: Base output directory
        plot_paths: Optional dictionary of plot paths from pipeline
        
    Returns:
        Dictionary of comparison plot variables for template
    """
    plots_dir = output_dir / 'plots'
    comparison_plots = {}
    
    # Define comparison plot mappings
    plot_mappings = {
        'fig_roc_comparison': ('roc_comparison.html', 'ROC Comparison', 650),
        'fig_pr_comparison': ('pr_comparison.html', 'PR Comparison', 650),
        'fig_decision_curve_comparison': ('decision_curve_comparison.html', 'Decision Curve Comparison', 650),
        'fig_performance_heatmap': ('performance_difference_heatmap.html', 'Performance Difference Heatmap', 750),
        'fig_threshold_matrix': ('threshold_performance_matrix.html', 'Threshold Performance Matrix', 850),
        'fig_statistical_display': ('statistical_tests_display.html', 'Statistical Tests Display', 550),
    }
    
    for plot_key, (filename, title, height) in plot_mappings.items():
        file_path = plots_dir / filename
        
        # Use provided plot paths if available, otherwise check filesystem
        if plot_paths and filename in [p.name for p in plot_paths.values()]:
            # Plot was generated by pipeline - read content directly
            comparison_plots[plot_key] = _read_plot_file(file_path)
        elif file_path.exists():
            # Plot exists in expected location - read content directly
            comparison_plots[plot_key] = _read_plot_file(file_path)
        else:
            # No plot available
            comparison_plots[plot_key] = ''
    
    logger.info(f"Loaded {len([v for v in comparison_plots.values() if v])} comparison plots")
    return comparison_plots


def generate_comparison_report_simple(
    comparison_results: ComparisonResults,
    output_path: Path,
    template_dir: Path = Path(__file__).parent / "templates",
) -> Path:
    """Generate a simple comparison report for testing.
    
    Args:
        comparison_results: Complete comparison results
        output_path: Full path to the output HTML file
        template_dir: Directory containing Jinja2 templates
        
    Returns:
        Path to the generated report file
    """
    # Ensure parent directory exists
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Setup Jinja2 environment
    env = _create_jinja_env(template_dir)
    template = env.get_template('comparison_report.html.j2')
    
    # Minimal context for testing
    context = {
        'comparison_results': comparison_results,
        'comparison_metadata': comparison_results.comparison_metadata,
        'comparison_summary': comparison_results.comparison_summary,
        'model1_results': comparison_results.model1_results,
        'model2_results': comparison_results.model2_results,
        'performance_differences': comparison_results.performance_differences,
        'statistical_tests': comparison_results.statistical_tests or {},
        'model1_plots': {},
        'model2_plots': {},
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M'),
    }
    
    # Render and save
    html_content = template.render(**context)
    output_path.write_text(html_content, encoding='utf-8')
    
    logger.info(f"Simple comparison report generated: {output_path}")
    return output_path
