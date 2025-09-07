"""Core evaluation pipeline for binary classification models.

This module contains the main EvaluationPipeline class that orchestrates
the complete evaluation process for binary classification models.

The pipeline performs comprehensive evaluation including:
- Data validation and preprocessing
- Discrimination analysis (ROC/PR curves, AUC metrics)
- Calibration assessment (Brier score, reliability analysis)
- Clinical utility analysis (decision curves, net benefit)
- Threshold analysis for clinical decision-making
- Comprehensive reporting with visualizations

All calculations are delegated to specialized classes to ensure
consistency and avoid code duplication across the codebase.
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from ..analysis.calibration import CalibrationAnalyzer
from ..config import (
    CalibrationResults,
    DataValidationResult,
    DiscriminationResults,
    EvalConfig,
    EvaluationResults,
    ModelMetadata,
    ThresholdMetrics,
)
from ..analysis.discrimination import DiscriminationAnalyzer
from .metrics import MetricsCalculator
from .validators import DataValidator
from ..visualization.plots import (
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
from ..utils.streaming import (
    StreamingMetricsCalculator,
    AdaptiveVisualizationStrategy,
    should_use_streaming_processing
)
from ..visualization.static import StaticPlotGenerator, create_static_plot_summary
from ..utils.memory import (
    MemoryMonitor,
    memory_efficient_processing,
    determine_dataset_size_strategy
)

logger = logging.getLogger(__name__)


class EvaluationPipeline:
    """Main pipeline for evaluating binary classification models.
    
    This class coordinates the complete evaluation workflow, from data validation
    through final report generation. It leverages specialized analyzer classes
    for each type of analysis to ensure consistency and maintainability.
    
    Architecture:
    - Uses DataValidator for input validation and preprocessing
    - Delegates to DiscriminationAnalyzer for ROC/PR analysis
    - Uses CalibrationAnalyzer for reliability assessment
    - Leverages MetricsCalculator for consistent threshold metrics
    - Generates comprehensive reports with interactive visualizations
    
    Thread Safety: This class is not thread-safe due to shared state
    in visualization components. Use separate instances for concurrent evaluation.
    """
    
    def __init__(self, config: EvalConfig):
        """Initialize the evaluation pipeline.
        
        Args:
            config: Configuration for the evaluation
        """
        self.config = config
        self.validator = DataValidator(add_id_if_missing=True)
        self.metrics_calculator = MetricsCalculator()
        self.streaming_calculator = StreamingMetricsCalculator()
        self.viz_strategy = AdaptiveVisualizationStrategy()
        self.static_plot_generator = StaticPlotGenerator()
        self.memory_monitor = MemoryMonitor()
        
    def run_complete_evaluation(
        self,
        df: pd.DataFrame,
        metadata: ModelMetadata,
    ) -> EvaluationResults:
        """Run the complete evaluation pipeline.
        
        Args:
            df: Input DataFrame with predictions and actual outcomes
            metadata: Model metadata
            
        Returns:
            Complete evaluation results
            
        Raises:
            ValueError: If data validation fails
        """
        logger.info(f"Starting evaluation for model: {metadata.name}")
        
        # 1. Validate data
        processed_df, validation_result = self.validator.validate(df)
        
        if not validation_result.is_valid:
            error_msg = "Data validation failed: " + "; ".join(validation_result.errors)
            logger.error(error_msg)
            raise ValueError(error_msg)
        
        logger.info(f"Data validation passed: {validation_result.n_samples} samples")
        
        # Extract prediction arrays for analysis
        # Convert to numpy arrays for performance and compatibility with sklearn
        y_true = processed_df['actual'].values  # Ground truth binary outcomes (0/1)
        y_pred = processed_df['predicted'].values  # Model predictions (0-1 probabilities or 0/1 binary)
        
        # 2. Discrimination analysis - ROC/PR curves and threshold metrics
        logger.info("Running discrimination analysis...")
        disc_analyzer = DiscriminationAnalyzer()
        # Analyze model's ability to distinguish between classes
        # Returns ROC AUC, PR AUC, and performance metrics at various thresholds
        discrimination_results, threshold_metrics, optimal_thresholds = disc_analyzer.analyze(
            y_true=y_true,
            y_pred=y_pred,
            prediction_type=validation_result.prediction_type,
            thresholds=self.config.thresholds,  # User-specified thresholds for evaluation
            sensitivity_target=self.config.sensitivity_target,  # Target sensitivity (e.g., 0.95)
            bootstrap_enabled=self.config.bootstrap_enabled  # Whether to calculate confidence intervals
        )
        
        # Extract sensitivity threshold and metrics
        sensitivity_threshold = optimal_thresholds.get('sens_95')
        sensitivity_threshold_metrics = None
        for tm in threshold_metrics:
            if tm.threshold == 'SENS95':
                sensitivity_threshold_metrics = tm
                break
        
        # 3. Calibration analysis
        logger.info("Running calibration analysis...")
        cal_analyzer = CalibrationAnalyzer(
            n_bins=self.config.n_bins, 
            use_quantiles=True
        )
        if self.config.calibration_tests is None:
            calibration_results = cal_analyzer.analyze(
                y_true=y_true,
                y_pred=y_pred,
                prediction_type=validation_result.prediction_type,
                hosmer_lemeshow=self.config.hosmer_lemeshow_test,
            )
        else:
            calibration_results = cal_analyzer.analyze_comprehensive(
                y_true=y_true,
                y_pred=y_pred,
                prediction_type=validation_result.prediction_type,
                tests=self.config.calibration_tests,
                hosmer_lemeshow=self.config.hosmer_lemeshow_test,
                n_bins=self.config.n_bins,
            )
        
        # 4. Decision curve analysis - Clinical utility assessment
        logger.info("Running decision curve analysis...")
        n_samples = len(y_true)
        
        with memory_efficient_processing("Decision Curve Analysis", threshold_mb=800.0) as monitor:
            # Choose algorithm based on dataset size and memory constraints
            dca_thresholds = np.linspace(0, self.config.dca_max_threshold, 100)
            
            if should_use_streaming_processing(n_samples, memory_threshold_mb=600.0):
                logger.info(f"Using streaming decision curve analysis for {n_samples} samples")
                decision_curve = self.streaming_calculator.calculate_decision_curve_streaming(
                    y_true=y_true,
                    y_pred=y_pred,
                    thresholds=dca_thresholds,
                    prediction_type=validation_result.prediction_type
                )
            else:
                logger.info(f"Using standard decision curve analysis for {n_samples} samples")
                decision_curve = self.metrics_calculator.calculate_decision_curve(
                    y_true=y_true,
                    y_pred=y_pred,
                    thresholds=dca_thresholds,
                    prediction_type=validation_result.prediction_type
                )
        
        # 5. Package results
        # Convert optimal_thresholds to plain Python types for JSON serialization
        optimal_thresholds_clean = {}
        for key, value in optimal_thresholds.items():
            if value is not None:
                optimal_thresholds_clean[key] = float(value)
            else:
                optimal_thresholds_clean[key] = None
        
        logger.info(f"Storing optimal thresholds: {optimal_thresholds_clean}")
        
        try:
            results = EvaluationResults.model_validate({
                "metadata": metadata,
                "validation": validation_result,
                "discrimination": discrimination_results,
                "calibration": calibration_results,
                "threshold_metrics": threshold_metrics,
                "optimal_thresholds": optimal_thresholds_clean,
                "sensitivity_threshold": sensitivity_threshold,
                "sensitivity_threshold_metrics": sensitivity_threshold_metrics,
                "decision_curve": decision_curve,
            })
        except Exception as e:
            logger.error(f"Error creating EvaluationResults: {e}")
            # Fallback to direct instantiation with model validation disabled
            results = EvaluationResults.model_construct(
                metadata=metadata,
                validation=validation_result,
                discrimination=discrimination_results,
                calibration=calibration_results,
                threshold_metrics=threshold_metrics,
                optimal_thresholds=optimal_thresholds_clean,
                sensitivity_threshold=sensitivity_threshold,
                sensitivity_threshold_metrics=sensitivity_threshold_metrics,
                decision_curve=decision_curve,
            )
        
        logger.info("Evaluation completed successfully")
        
        # Optional plot generation with adaptive visualization strategy
        if self.config.generate_plots:
            try:
                # Ensure output and plots directories exist early
                self.config.output_dir.mkdir(parents=True, exist_ok=True)
                plots_dir = ensure_plots_directory(self.config.output_dir)
                
                labeled_anchors = {
                    'F1_OPT': optimal_thresholds.get('f1_optimal'),
                    'YOUDEN_OPT': optimal_thresholds.get('youden_optimal'),
                    'SENS95': optimal_thresholds.get('sens_95'),
                    'PPV95': optimal_thresholds.get('ppv_95'),
                }
                
                # Generate all interactive plots regardless of dataset size
                n_samples = len(y_true)
                
                with memory_efficient_processing("Plot Generation", threshold_mb=400.0) as plot_monitor:
                    logger.info(f"Generating interactive plots for dataset ({n_samples:,} samples)")
                    
                    # Use original interactive plots - no dataset size restrictions
                    y_true_plot = y_true
                    y_pred_plot = y_pred
                    
                    plot_roc(discrimination_results, plots_dir, 
                            self.config.save_plots_as_png, anchors=labeled_anchors, 
                            y_true=y_true_plot, y_pred=y_pred_plot)
                    plot_pr(discrimination_results, validation_result.prevalence, 
                           plots_dir, self.config.save_plots_as_png, 
                           anchors=labeled_anchors, y_true=y_true_plot, y_pred=y_pred_plot)
                    plot_score_histograms(y_true_plot, y_pred_plot, plots_dir, 
                                        self.config.save_plots_as_png)
                    
                    # Convert deciles for interactive plotting
                    deciles_list = self._convert_deciles_for_plotting(calibration_results)
                    plot_reliability(deciles_list, plots_dir, self.config.save_plots_as_png)
                    
                    # Convert decision curve dict to DataFrame
                    decision_curve_df = pd.DataFrame(decision_curve) if isinstance(decision_curve, dict) else decision_curve
                    plot_decision_curve(decision_curve_df, labeled_anchors, 
                                      plots_dir, self.config.save_plots_as_png)
                # Dashboard removed - no longer needed in Overview tab
                # The dashboard content is now replaced with detailed overview sections

                # Threshold performance heatmap (explicit thresholds only)
                try:
                    threshold_df = pd.DataFrame([tm.model_dump() for tm in results.threshold_metrics])
                    # Normalize threshold column: keep labels for special rows, numeric for numeric
                    # The Analyzer already encodes special thresholds strings like 'SENS95'
                    heatmap_fig = create_threshold_heatmap(
                        threshold_df=threshold_df,
                        highlight_rows=['SENS95', 'YOUDEN_OPT', 'F1_OPT', 'PPV95'],
                        model_name=results.metadata.name,
                    )
                    thm_path = plots_dir / 'threshold_heatmap.html'
                    heatmap_fig.write_html(str(thm_path))
                    logger.info(f"Threshold heatmap saved to {thm_path}")
                except Exception as e:
                    logger.warning(f"Threshold heatmap generation skipped: {e}")

                # Note: Clinical impact heatmap is generated in save_results() 
                # after clinical_metrics.json is created

                # Risk stratification performance plot
                try:
                    plot_risk_stratification_performance(
                        y_true=y_true,
                        y_pred=y_pred,
                        output_dir=self.config.output_dir,
                        save_png=self.config.save_plots_as_png,
                        n_bins=self.config.n_bins,
                    )
                    logger.info("Risk stratification performance saved")
                except Exception as e:
                    logger.warning(f"Risk stratification plot skipped: {e}")
            except Exception as e:
                logger.warning(f"Plot generation skipped: {e}")

        # Confusion-by-threshold CSV and figure with memory-efficient processing
        try:
            with memory_efficient_processing("Confusion Matrix Threshold Analysis", threshold_mb=600.0) as threshold_monitor:
                n_samples = len(y_true)
                
                # Determine threshold resolution based on dataset size
                base_resolution = self.viz_strategy.get_threshold_resolution(n_samples, base_resolution=101)
                grid = np.round(np.linspace(0.0, 1.0, base_resolution), 2)
                
                logger.info(f"Computing confusion matrices for {base_resolution} thresholds on {n_samples} samples")
                
                # Use streaming processing for large datasets
                if should_use_streaming_processing(n_samples, memory_threshold_mb=400.0):
                    logger.info("Using streaming confusion matrix calculation")
                    cdf = self.streaming_calculator.compute_confusion_by_threshold_streaming(
                        y_true, y_pred, grid, validation_result.prediction_type
                    )
                else:
                    logger.info("Using standard confusion matrix calculation")
                    cdf = self._compute_confusion_by_threshold(y_true, y_pred, grid)
                
                # Append special thresholds with labels when available
                special = {
                    'F1_OPT': optimal_thresholds.get('f1_optimal'),
                    'YOUDEN_OPT': optimal_thresholds.get('youden_optimal'),
                    'SENS95': optimal_thresholds.get('sens_95'),
                    'PPV95': optimal_thresholds.get('ppv_95'),
                }
                
                for label, th in special.items():
                    if th is None:
                        continue
                    row = self._confusion_at_threshold(y_true, y_pred, float(th))
                    row['threshold'] = float(th)
                    row['label'] = label
                    cdf = pd.concat([cdf, pd.DataFrame([row])], ignore_index=True)
                
                # Deduplicate on threshold_display-equivalent: threshold rounded + label
                cdf['threshold'] = cdf['threshold'].round(2)
                cdf = cdf.drop_duplicates(subset=['threshold', 'label'])
                cdf.to_csv(self.config.output_dir / 'confusion_by_threshold.csv', index=False)
                
                # Generate confusion matrix visualization - always generate regardless of dataset size
                # Default threshold for figure: SENS95 if present else 0.50
                default_th = special.get('SENS95') if special.get('SENS95') is not None else 0.50
                plot_confusion_matrix_slider(
                    confusion_df=cdf,
                    default_threshold=float(default_th),
                    quick_thresholds={k: v for k, v in special.items() if v is not None},
                    output_dir=plots_dir,
                    save_png=self.config.save_plots_as_png,
                )
            # Metrics evolution plot across thresholds
            try:
                # Filter to only use the grid thresholds (without labels) for smooth lines
                # The special thresholds will be shown as vertical lines via anchors
                metrics_df = cdf[cdf['label'] == ''][['threshold','sensitivity','specificity','ppv','npv']].dropna()
                # Sort by threshold to ensure clean lines
                metrics_df = metrics_df.sort_values('threshold').reset_index(drop=True)
                
                plot_metrics_evolution(
                    confusion_df=metrics_df,
                    anchors={k: v for k, v in special.items() if v is not None},
                    output_dir=self.config.output_dir,
                    save_png=self.config.save_plots_as_png,
                )
            except Exception as e:
                logger.warning(f"Metrics evolution plot skipped: {e}")
            # Clinical decision impact plot
            try:
                plot_clinical_decision_impact(
                    confusion_df=cdf[['threshold','sensitivity','specificity']].dropna(),
                    prevalence=float(validation_result.prevalence),
                    anchors={k: v for k, v in special.items() if v is not None},
                    output_dir=self.config.output_dir,
                    save_png=self.config.save_plots_as_png,
                )
            except Exception as e:
                logger.warning(f"Clinical decision impact plot skipped: {e}")
        except Exception as e:
            logger.warning(f"Confusion matrix generation skipped: {e}")
        
        # Save results and generate consolidated HTML report
        if self.config.generate_report:
            self.save_results(
                results, 
                self.config.output_dir,
                save_json=True,
                save_csv=True
            )
        
        return results
    
    
    def save_results(
        self, 
        results: EvaluationResults, 
        output_dir: Path,
        save_csv: bool = True,
        save_json: bool = True,
    ) -> None:
        """Save evaluation results in multiple formats.
        
        Args:
            results: Evaluation results to save
            output_dir: Directory to save results
            save_csv: Whether to save CSV files
            save_json: Whether to save JSON files
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Saving results to: {output_dir}")
        
        # 1. Summary metrics JSON
        if save_json:
            summary = self._create_metrics_summary(results)
            with open(output_dir / 'metrics_summary.json', 'w') as f:
                json.dump(summary, f, indent=2)
            logger.info("Saved metrics_summary.json")
        
        # 2. Threshold metrics CSV
        if save_csv:
            threshold_df = pd.DataFrame([tm.model_dump() for tm in results.threshold_metrics])
            
            # Add sensitivity threshold if available
            if results.sensitivity_threshold_metrics is not None:
                sens_label = f"SENS{int(self.config.sensitivity_target*100)}"
                # Append only if not already present from discrimination optimal thresholds
                existing_labels = threshold_df['threshold'].astype(str).tolist() if 'threshold' in threshold_df.columns else []
                if sens_label not in existing_labels:
                    sens_row = results.sensitivity_threshold_metrics.model_dump()
                    sens_row['threshold'] = sens_label
                    threshold_df = pd.concat([threshold_df, pd.DataFrame([sens_row])], ignore_index=True)
            
            threshold_df.to_csv(output_dir / 'threshold_table.csv', index=False)
            logger.info("Saved threshold_table.csv")
            # Clinical impact metrics at key thresholds
            try:
                from .metrics import ClinicalMetricsCalculator
                calc = ClinicalMetricsCalculator()
                key_thresholds: List[Union[str, float]] = [
                    'YOUDEN_OPT', 'SENS95', 'F1_OPT', 'PPV95', 0.2, 0.4, 0.6, 0.8
                ]
                clinical = calc.calculate_clinical_metrics_at_thresholds(
                    threshold_metrics_list=results.threshold_metrics,
                    prevalence=results.validation.prevalence,
                    key_thresholds=key_thresholds,
                )
                with open(output_dir / 'clinical_metrics.json', 'w') as cf:
                    json.dump(clinical, cf, indent=2)
                # Augment metrics_summary.json if present
                try:
                    p = output_dir / 'metrics_summary.json'
                    if p.exists():
                        data = json.loads(p.read_text())
                        data['clinical_metrics'] = clinical
                        p.write_text(json.dumps(data, indent=2))
                except Exception as e:
                    logger.warning(f"Could not augment metrics_summary.json with clinical metrics: {e}")
                logger.info("Clinical metrics saved to clinical_metrics.json")
                
                # Generate clinical impact heatmap now that clinical_metrics.json exists
                try:
                    from ..visualization.plots import ensure_plots_directory
                    from ..visualization.static import create_clinical_impact_heatmap
                    plots_dir = ensure_plots_directory(output_dir)
                    
                    clin_fig = create_clinical_impact_heatmap(
                        clinical_metrics=clinical,
                        model_name=results.metadata.name,
                    )
                    clin_hm_path = plots_dir / 'clinical_heatmap.html'
                    clin_fig.write_html(str(clin_hm_path))
                    logger.info(f"Clinical heatmap saved to {clin_hm_path}")
                except Exception as e:
                    logger.warning(f"Clinical heatmap generation skipped: {e}")
            except Exception as e:
                logger.warning(f"Clinical metrics calculation skipped: {e}")
        
        # 3. Calibration deciles CSV/JSON
        if save_csv:
            cal_df = pd.DataFrame(results.calibration.deciles)
            cal_df.to_csv(output_dir / 'calibration_deciles.csv', index=False)
            logger.info("Saved calibration_deciles.csv")
        
        if save_json:
            with open(output_dir / 'calibration_deciles.json', 'w') as f:
                json.dump(results.calibration.deciles, f, indent=2)
        
        # 4. Decision curve CSV
        if save_csv:
            dca_df = pd.DataFrame(results.decision_curve)
            dca_df.to_csv(output_dir / 'decision_curve.csv', index=False)
            logger.info("Saved decision_curve.csv")
        
        # 5. Model metadata JSON
        if save_json:
            metadata_dict = results.metadata.model_dump()
            metadata_dict['evaluation_date'] = metadata_dict['evaluation_date'].isoformat()
            
            with open(output_dir / 'model_metadata.json', 'w') as f:
                json.dump(metadata_dict, f, indent=2)
            logger.info("Saved model_metadata.json")
        
        # 6. Complete results JSON (for programmatic access)
        if save_json:
            complete_results = self._serialize_complete_results(results)
            with open(output_dir / 'complete_results.json', 'w') as f:
                json.dump(complete_results, f, indent=2)
            logger.info("Saved complete_results.json")
        
        # 7. Model comparison CSV (if multi-model)
        if results.validation.has_model_column and save_csv:
            comparison_df = self._create_model_comparison_table(results)
            comparison_df.to_csv(output_dir / 'model_comparison.csv', index=False)
            logger.info("Saved model_comparison.csv")
        
        logger.info("All results saved successfully")

        # Generate confusion-by-threshold CSV and interactive figure, then HTML report
        try:
            # Confusion grid and labeled jumps
            y_true = results.validation.model_dump().get('n_events')  # placeholder; real values below
        except Exception:
            pass

        try:
            # Recover arrays from context: recompute from stored outputs is non-trivial, so expect caller to run within same process
            # For safety, skip if not available
            from pathlib import Path as _P
            # We cannot reconstruct y_true/y_pred here; instead, generate confusion from threshold table if present (approximate SENS95 row shown already in report)
            # As a compromise, only generate report (threshold table formatting depends on threshold_table.csv which now exists).
            if self.config.generate_report and (output_dir / 'metrics_summary.json').exists():
                from ..reporting.generator import generate_report
                generate_report(
                    results_dir=output_dir,
                    metrics_summary_path=output_dir / 'metrics_summary.json',
                    template_dir=Path('templates'),
                    output_path=output_dir / 'report.html',
                )
        except Exception as e:
            logger.warning(f"Report generation skipped: {e}")
    
    def _create_metrics_summary(self, results: EvaluationResults) -> Dict:
        """Create a summary of key metrics."""
        brier_skill_score = 1 - (results.calibration.brier_score / results.calibration.brier_baseline) \
                           if results.calibration.brier_baseline > 0 else 0
        
        summary = {
            'model_name': results.metadata.name,
            'model_type': results.metadata.model_type.value,
            'evaluation_date': results.metadata.evaluation_date.isoformat(),
            'data_summary': {
                'n_samples': results.validation.n_samples,
                'n_events': results.validation.n_events,
                'prevalence': results.validation.prevalence,
                'prediction_type': results.validation.prediction_type.value,
            },
            'discrimination': {
                'roc_auc': results.discrimination.roc_auc,
                'pr_auc': results.discrimination.pr_auc,
                'pr_auc_vs_baseline': results.discrimination.pr_auc / results.validation.prevalence 
                                     if results.validation.prevalence > 0 else 0,
            },
            'calibration': {
                'brier_score': results.calibration.brier_score,
                'brier_baseline': results.calibration.brier_baseline,
                'brier_skill_score': brier_skill_score,
                'calibration_intercept': results.calibration.calibration_intercept,
                'calibration_slope': results.calibration.calibration_slope,
                # Optional extended metrics
                'ece': getattr(results.calibration, 'ece', None),
                'mce': getattr(results.calibration, 'mce', None),
                'brier_reliability': getattr(results.calibration, 'brier_reliability', None),
                'brier_resolution': getattr(results.calibration, 'brier_resolution', None),
                'brier_uncertainty': getattr(results.calibration, 'brier_uncertainty', None),
                'ici': getattr(results.calibration, 'ici', None),
                # Additional optional metrics
                'risk_stratified': getattr(results.calibration, 'risk_stratified', None),
                'cox_calibration': getattr(results.calibration, 'cox_calibration', None),
                'deciles': getattr(results.calibration, 'deciles', None),
            },
            'threshold_analysis': {
                'sensitivity_target': self.config.sensitivity_target,
                'sensitivity_threshold': results.sensitivity_threshold,
                'youden_j_at_sens95': results.sensitivity_threshold_metrics.youden_j 
                                     if results.sensitivity_threshold_metrics else None,
            }
        }
        
        # Add Hosmer-Lemeshow if performed
        if results.calibration.hosmer_lemeshow_pvalue is not None:
            summary['calibration']['hosmer_lemeshow'] = {
                'statistic': results.calibration.hosmer_lemeshow_statistic,
                'p_value': results.calibration.hosmer_lemeshow_pvalue,
                'well_calibrated': results.calibration.hosmer_lemeshow_pvalue > 0.05,
            }
        
        return summary
    
    def _serialize_complete_results(self, results: EvaluationResults) -> Dict:
        """Serialize complete results to JSON-compatible format."""
        def convert_numpy(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            return obj
        
        complete = {
            'metadata': results.metadata.model_dump(),
            'validation': results.validation.model_dump(),
            'discrimination': {
                'roc_auc': results.discrimination.roc_auc,
                'pr_auc': results.discrimination.pr_auc,
                'roc_curve': {k: convert_numpy(v) for k, v in results.discrimination.roc_curve.items()},
                'pr_curve': {k: convert_numpy(v) for k, v in results.discrimination.pr_curve.items()},
            },
            'calibration': results.calibration.model_dump(),
            'threshold_metrics': [tm.model_dump() for tm in results.threshold_metrics],
            'optimal_thresholds': results.optimal_thresholds,
            'sensitivity_threshold': results.sensitivity_threshold,
            'sensitivity_threshold_metrics': results.sensitivity_threshold_metrics.model_dump() 
                                           if results.sensitivity_threshold_metrics else None,
            'decision_curve': {k: convert_numpy(v) for k, v in results.decision_curve.items()},
        }
        
        # Convert datetime to string
        complete['metadata']['evaluation_date'] = complete['metadata']['evaluation_date'].isoformat()
        
        return complete
    
    def _create_model_comparison_table(self, results: EvaluationResults) -> pd.DataFrame:
        """Create a model comparison table (placeholder for multi-model support)."""
        # This would be expanded for true multi-model comparison
        comparison_data = [{
            'model_name': results.metadata.name,
            'roc_auc': results.discrimination.roc_auc,
            'pr_auc': results.discrimination.pr_auc,
            'brier_score': results.calibration.brier_score,
            'calibration_intercept': results.calibration.calibration_intercept,
            'calibration_slope': results.calibration.calibration_slope,
            'sensitivity_threshold': results.sensitivity_threshold,
            'youden_j_at_sens95': results.sensitivity_threshold_metrics.youden_j 
                                 if results.sensitivity_threshold_metrics else None,
        }]
        
        return pd.DataFrame(comparison_data)
    
    def print_summary(self, results: EvaluationResults) -> None:
        """Print a summary of evaluation results."""
        print(f"\n🔬 Evaluation Summary for '{results.metadata.name}'")
        print("=" * 60)
        
        print(f"\n📊 Data:")
        print(f"  Samples: {results.validation.n_samples:,}")
        print(f"  Events: {results.validation.n_events:,} ({results.validation.prevalence:.1%})")
        print(f"  Type: {results.validation.prediction_type.value}")
        
        print(f"\n🎯 Discrimination:")
        print(f"  ROC AUC: {results.discrimination.roc_auc:.3f}")
        print(f"  PR AUC: {results.discrimination.pr_auc:.3f} ({results.discrimination.pr_auc/results.validation.prevalence:.1f}× baseline)")
        
        print(f"\n📐 Calibration:")
        brier_skill = 1 - (results.calibration.brier_score / results.calibration.brier_baseline)
        print(f"  Brier Score: {results.calibration.brier_score:.4f} (baseline: {results.calibration.brier_baseline:.4f})")
        print(f"  Brier Skill Score: {brier_skill:.3f}")
        print(f"  Intercept: {results.calibration.calibration_intercept:.3f} (ideal: 0)")
        print(f"  Slope: {results.calibration.calibration_slope:.3f} (ideal: 1)")
        
        if results.sensitivity_threshold is not None:
            print(f"\n⚖️ Sensitivity Analysis:")
            print(f"  Target: {self.config.sensitivity_target:.0%} sensitivity")
            print(f"  Threshold: {results.sensitivity_threshold:.3f}")
            if results.sensitivity_threshold_metrics:
                print(f"  Achieved Sensitivity: {results.sensitivity_threshold_metrics.sensitivity:.3f}")
                print(f"  Specificity: {results.sensitivity_threshold_metrics.specificity:.3f}")
                print(f"  PPV: {results.sensitivity_threshold_metrics.ppv:.3f}")
                print(f"  Youden's J: {results.sensitivity_threshold_metrics.youden_j:.3f}")
        
        print("\n" + "=" * 60)

    def _confusion_at_threshold(self, y_true: np.ndarray, y_pred: np.ndarray, threshold: float) -> Dict[str, float]:
        # Use consolidated metrics calculator
        from ..config import PredictionType
        metrics = self.metrics_calculator.calculate_threshold_metrics(
            y_true, y_pred, threshold, PredictionType.CONTINUOUS
        )
        return {
            'label': '',
            'threshold': float(threshold),
            'tp': metrics.tp,
            'fp': metrics.fp,
            'fn': metrics.fn,
            'tn': metrics.tn,
            'sensitivity': float(metrics.sensitivity),
            'specificity': float(metrics.specificity),
            'ppv': float(metrics.ppv),
            'npv': float(metrics.npv),
        }

    def _compute_confusion_by_threshold(self, y_true: np.ndarray, y_pred: np.ndarray, thresholds: np.ndarray) -> pd.DataFrame:
        rows: List[Dict[str, float]] = []
        for th in thresholds:
            rows.append(self._confusion_at_threshold(y_true, y_pred, float(th)))
        df = pd.DataFrame(rows)
        # Round threshold to 2 decimals for stable slider labels
        df['threshold'] = df['threshold'].round(2)
        return df
    
    def _convert_deciles_for_plotting(self, calibration_results) -> List[Dict[str, float]]:
        """Convert calibration deciles to format suitable for plotting."""
        deciles_list = []
        if hasattr(calibration_results, 'deciles') and isinstance(calibration_results.deciles, dict):
            n_bins = len(calibration_results.deciles.get('n', []))
            for i in range(n_bins):
                decile = {}
                for key, values in calibration_results.deciles.items():
                    if isinstance(values, list) and len(values) > i:
                        decile[key] = values[i]
                deciles_list.append(decile)
        else:
            deciles_list = calibration_results.deciles if hasattr(calibration_results, 'deciles') else []
        return deciles_list
