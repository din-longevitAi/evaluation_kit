"""Model comparison pipeline for EvaKit.

This module provides the ComparisonPipeline class that orchestrates the comparison
of two binary classification models by leveraging the existing EvaluationPipeline.

Key Features:
- Statistical significance testing (DeLong test for AUC, McNemar for predictions)
- Performance difference quantification with confidence intervals
- Clinical significance assessment and interpretation
- Comprehensive comparison visualizations and reports
- Support for both dual-file and multi-model file formats

The pipeline ensures rigorous statistical comparison while reusing all existing
evaluation logic to maintain consistency and avoid code duplication.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from ..config import (
    ComparisonMetadata, ComparisonResults, ComparisonSummary, ComparisonType,
    EvalConfig, EvaluationResults, ModelMetadata, PerformanceDifference
)
from ..core.pipeline import EvaluationPipeline
from .statistical import StatisticalComparisonAnalyzer
from ..utils.memory import (
    MemoryMonitor, 
    memory_efficient_processing,
    determine_dataset_size_strategy
)
from ..utils.streaming import should_use_streaming_processing
from ..visualization.comparison import (
    plot_roc_comparison, plot_pr_comparison, plot_decision_curve_comparison,
    plot_calibration_comparison, create_performance_difference_heatmap
)
from ..reporting.comparison import generate_comparison_report
from ..core.validators import DataValidator

logger = logging.getLogger(__name__)


class ComparisonPipeline:
    """Pipeline for comparing two binary classification models.
    
    This class orchestrates the comparison of two models by:
    1. Running individual evaluations using the existing EvaluationPipeline
    2. Computing performance differences between models
    3. Running statistical significance tests (DeLong, McNemar)
    4. Generating comparison-specific visualizations and summaries
    5. Saving comprehensive comparison results
    
    Architecture Design:
    - Delegates individual evaluations to EvaluationPipeline for consistency
    - Uses StatisticalComparisonAnalyzer for rigorous significance testing
    - Generates specialized comparison visualizations (side-by-side, difference plots)
    - Creates comprehensive comparison reports with clinical interpretation
    
    Supported Formats:
    - Dual files: Two separate CSV files with same structure
    - Multi-model file: Single CSV with 'model_name' column identifying model source
    
    Statistical Methods:
    - DeLong test for comparing AUC values with proper correlation handling
    - McNemar test for comparing prediction agreement
    - Bootstrap confidence intervals for performance differences
    """
    
    def __init__(self, config: EvalConfig, enable_statistical_tests: bool = True):
        """Initialize the comparison pipeline.
        
        Sets up the pipeline with shared configuration and initializes
        the statistical comparison analyzer for significance testing.
        
        Args:
            config: Configuration for the evaluation (shared by both models)
                   Contains thresholds, bootstrap settings, calibration tests, etc.
            enable_statistical_tests: Whether to run statistical significance tests
                                    (DeLong, McNemar). Set to False for faster execution
                                    when only descriptive comparison is needed.
        """
        self.config = config
        self.enable_statistical_tests = enable_statistical_tests
        self.individual_pipeline = EvaluationPipeline(config)
        self.validator = DataValidator(add_id_if_missing=True)
        self.memory_monitor = MemoryMonitor()
        
        if enable_statistical_tests:
            self.statistical_analyzer = StatisticalComparisonAnalyzer(random_state=42)
    
    def run_dual_file_comparison(
        self,
        model1_file: Path,
        model1_metadata: ModelMetadata,
        model2_file: Path, 
        model2_metadata: ModelMetadata,
        output_dir: Path,
        comparison_metadata: Optional[ComparisonMetadata] = None
    ) -> ComparisonResults:
        """Compare two models using separate prediction files.
        
        This method handles the most common comparison scenario where each model's
        predictions are stored in separate CSV files. Both files must have the same
        structure and represent predictions on the same dataset for valid comparison.
        
        Args:
            model1_file: Path to first model's predictions CSV
            model1_metadata: Metadata for first model
            model2_file: Path to second model's predictions CSV
            model2_metadata: Metadata for second model
            output_dir: Directory to save comparison results
            comparison_metadata: Optional comparison metadata (will create default if None)
            
        Returns:
            Complete comparison results
            
        Raises:
            ValueError: If files cannot be read or have incompatible data
        """
        logger.info(f"Starting dual-file comparison: {model1_metadata.name} vs {model2_metadata.name}")
        
        # Create default comparison metadata if not provided
        if comparison_metadata is None:
            comparison_metadata = ComparisonMetadata(
                model1_name=model1_metadata.name,
                model2_name=model2_metadata.name,
                comparison_type=ComparisonType.DUAL_FILE
            )
        
        # Load and validate input files
        try:
            # Handle both CSV and Parquet formats
            if str(model1_file).lower().endswith('.parquet'):
                model1_df = pd.read_parquet(model1_file)
            else:
                model1_df = pd.read_csv(model1_file)
                
            if str(model2_file).lower().endswith('.parquet'):
                model2_df = pd.read_parquet(model2_file)
            else:
                model2_df = pd.read_csv(model2_file)
        except Exception as e:
            raise ValueError(f"Failed to load prediction files: {e}")
        
        # Validate data compatibility
        self._validate_comparison_compatibility(model1_df, model2_df, model1_metadata, model2_metadata)
        
        # Setup individual output directories
        output_dir = Path(output_dir)
        model1_dir = output_dir / "model1_individual"
        model2_dir = output_dir / "model2_individual"
        comparison_dir = output_dir / "comparison_analysis"
        
        # Create directories
        for dir_path in [model1_dir, model2_dir, comparison_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        # Run individual evaluations with memory-efficient sequential processing
        logger.info("Running individual model evaluations...")
        n_samples = len(model1_df)
        dataset_strategy = determine_dataset_size_strategy(n_samples)
        
        # Set output directories for individual evaluations
        original_output_dir = self.config.output_dir
        
        with memory_efficient_processing("Model Comparison - Sequential Evaluation") as monitor:
            try:
                # Phase 1: Evaluate Model 1 with memory monitoring
                logger.info(f"Evaluating Model 1 ({model1_metadata.name}) - {n_samples:,} samples")
                monitor.log_memory_usage("Before Model 1 evaluation")
                
                self.config.output_dir = model1_dir
                model1_results = self.individual_pipeline.run_complete_evaluation(model1_df, model1_metadata)
                
                # Save Model 1 results immediately and clear from memory
                self.individual_pipeline.save_results(model1_results, model1_dir)
                monitor.log_memory_usage("After Model 1 evaluation and save")
                
                # Force garbage collection and clear model1_df if large dataset
                if should_use_streaming_processing(n_samples):
                    del model1_df  # Free memory from model1 data
                    monitor.force_gc()
                    monitor.log_memory_usage("After Model 1 cleanup")
                
                # Phase 2: Evaluate Model 2 with memory monitoring
                logger.info(f"Evaluating Model 2 ({model2_metadata.name}) - {n_samples:,} samples")
                monitor.log_memory_usage("Before Model 2 evaluation")
                
                self.config.output_dir = model2_dir
                model2_results = self.individual_pipeline.run_complete_evaluation(model2_df, model2_metadata)
                
                # Save Model 2 results immediately
                self.individual_pipeline.save_results(model2_results, model2_dir)
                monitor.log_memory_usage("After Model 2 evaluation and save")
                
                # Clear model2_df for large datasets
                if should_use_streaming_processing(n_samples):
                    del model2_df
                    monitor.force_gc()
                    monitor.log_memory_usage("After Model 2 cleanup")
                
            finally:
                # Restore original output directory
                self.config.output_dir = original_output_dir
        
        monitor.log_memory_usage("End Model Comparison - Sequential Evaluation")
        logger.info("Individual evaluation results saved during sequential processing")
        
        # Run statistical tests before memory cleanup if enabled
        statistical_tests = None
        if self.enable_statistical_tests:
            logger.info("Running statistical significance tests...")
            # Reload data if it was cleaned up for large datasets
            if should_use_streaming_processing(n_samples):
                try:
                    # Reload minimal data needed for statistical tests
                    if str(model1_file).lower().endswith('.parquet'):
                        model1_df_stats = pd.read_parquet(model1_file)[['actual', 'predicted']]
                        model2_df_stats = pd.read_parquet(model2_file)[['actual', 'predicted']]
                    else:
                        model1_df_stats = pd.read_csv(model1_file)[['actual', 'predicted']]
                        model2_df_stats = pd.read_csv(model2_file)[['actual', 'predicted']]
                    
                    statistical_tests = self._run_statistical_tests(
                        model1_df_stats, model2_df_stats, model1_results, model2_results
                    )
                    
                    # Clean up stats dataframes
                    del model1_df_stats, model2_df_stats
                    monitor.force_gc()
                except Exception as e:
                    logger.warning(f"Statistical tests failed after memory cleanup: {e}")
                    statistical_tests = None
            else:
                # Use existing dataframes for smaller datasets
                statistical_tests = self._run_statistical_tests(
                    model1_df, model2_df, model1_results, model2_results
                )
        
        # Generate performance differences
        logger.info("Computing performance differences...")
        performance_differences = self._compute_performance_differences(model1_results, model2_results)
        
        # Generate comparison summary
        logger.info("Generating comparison summary...")
        comparison_summary = self._generate_comparison_summary(
            model1_results, model2_results, performance_differences, comparison_metadata, statistical_tests
        )
        
        # Generate comparison visualizations
        logger.info("Generating comparison visualizations...")
        plot_paths = self._generate_comparison_visualizations(
            model1_results, model2_results, statistical_tests, 
            performance_differences, output_dir
        )
        
        # Create comparison results
        comparison_results = ComparisonResults(
            model1_results=model1_results,
            model2_results=model2_results,
            comparison_metadata=comparison_metadata,
            statistical_tests=statistical_tests,
            performance_differences=performance_differences,
            comparison_summary=comparison_summary,
            harmonized_thresholds=self._get_harmonized_thresholds(model1_results, model2_results)
        )
        
        # Save comparison analysis
        logger.info("Saving comparison analysis...")
        self._save_comparison_results(comparison_results, comparison_dir, plot_paths)
        
        logger.info("Dual-file comparison completed successfully")
        return comparison_results
    
    def run_multi_model_comparison(
        self,
        multi_model_file: Path,
        model1_name: str,
        model1_metadata: ModelMetadata,
        model2_name: str,
        model2_metadata: ModelMetadata,
        output_dir: Path,
        comparison_metadata: Optional[ComparisonMetadata] = None
    ) -> ComparisonResults:
        """Compare two models using a single file with model_name column.
        
        This method handles comparison when both models' predictions are stored
        in a single CSV file, differentiated by a 'model_name' column. This format
        is common in model comparison studies and ensures predictions are on
        identical samples.
        
        Args:
            multi_model_file: Path to CSV with model_name column
            model1_name: Name identifier for first model in the file
            model1_metadata: Metadata for first model
            model2_name: Name identifier for second model in the file
            model2_metadata: Metadata for second model
            output_dir: Directory to save comparison results
            comparison_metadata: Optional comparison metadata
            
        Returns:
            Complete comparison results
            
        Raises:
            ValueError: If file cannot be read or models not found
        """
        logger.info(f"Starting multi-model comparison: {model1_name} vs {model2_name}")
        
        # Create default comparison metadata if not provided
        if comparison_metadata is None:
            comparison_metadata = ComparisonMetadata(
                model1_name=model1_name,
                model2_name=model2_name,
                comparison_type=ComparisonType.MULTI_MODEL
            )
        
        # Load and split multi-model file
        try:
            multi_df = pd.read_csv(multi_model_file)
        except Exception as e:
            raise ValueError(f"Failed to load multi-model file: {e}")
        
        # Validate multi-model format
        if 'model_name' not in multi_df.columns:
            raise ValueError("Multi-model file must contain 'model_name' column")
        
        # Split data by model
        model1_df = multi_df[multi_df['model_name'] == model1_name].copy()
        model2_df = multi_df[multi_df['model_name'] == model2_name].copy()
        
        # Validate model data exists
        if len(model1_df) == 0:
            raise ValueError(f"No data found for model '{model1_name}'")
        if len(model2_df) == 0:
            raise ValueError(f"No data found for model '{model2_name}'")
        
        # Remove model_name column for individual evaluation
        model1_df = model1_df.drop('model_name', axis=1)
        model2_df = model2_df.drop('model_name', axis=1)
        
        # Validate data compatibility
        self._validate_comparison_compatibility(model1_df, model2_df, model1_metadata, model2_metadata)
        
        # Setup output directories
        output_dir = Path(output_dir)
        model1_dir = output_dir / "model1_individual"
        model2_dir = output_dir / "model2_individual"
        comparison_dir = output_dir / "comparison_analysis"
        
        # Create directories
        for dir_path in [model1_dir, model2_dir, comparison_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        # Run individual evaluations with memory-efficient sequential processing  
        logger.info("Running individual model evaluations...")
        n_samples = len(model1_df)
        dataset_strategy = determine_dataset_size_strategy(n_samples)
        
        original_output_dir = self.config.output_dir
        
        with memory_efficient_processing("Multi-Model Comparison - Sequential Evaluation") as monitor:
            try:
                # Phase 1: Evaluate Model 1 with memory monitoring
                logger.info(f"Evaluating Model 1 ({model1_metadata.name}) - {n_samples:,} samples")
                monitor.log_memory_usage("Before Model 1 evaluation")
                
                self.config.output_dir = model1_dir
                model1_results = self.individual_pipeline.run_complete_evaluation(model1_df, model1_metadata)
                
                # Save Model 1 results immediately and clear from memory
                self.individual_pipeline.save_results(model1_results, model1_dir)
                monitor.log_memory_usage("After Model 1 evaluation and save")
                
                # Force garbage collection and clear model1_df for large datasets
                if should_use_streaming_processing(n_samples):
                    del model1_df  # Free memory from model1 data
                    monitor.force_gc()
                    monitor.log_memory_usage("After Model 1 cleanup")
                
                # Phase 2: Evaluate Model 2 with memory monitoring
                logger.info(f"Evaluating Model 2 ({model2_metadata.name}) - {n_samples:,} samples")
                monitor.log_memory_usage("Before Model 2 evaluation")
                
                self.config.output_dir = model2_dir
                model2_results = self.individual_pipeline.run_complete_evaluation(model2_df, model2_metadata)
                
                # Save Model 2 results immediately
                self.individual_pipeline.save_results(model2_results, model2_dir)
                monitor.log_memory_usage("After Model 2 evaluation and save")
                
                # Clear model2_df for large datasets
                if should_use_streaming_processing(n_samples):
                    del model2_df
                    monitor.force_gc()
                    monitor.log_memory_usage("After Model 2 cleanup")
                
            finally:
                # Restore original output directory
                self.config.output_dir = original_output_dir
        
        monitor.log_memory_usage("End Model Comparison - Sequential Evaluation")
        logger.info("Individual evaluation results saved during sequential processing")
        
        # Run statistical tests before memory cleanup if enabled
        statistical_tests = None
        if self.enable_statistical_tests:
            logger.info("Running statistical significance tests...")
            # Reload data if it was cleaned up for large datasets
            if should_use_streaming_processing(n_samples):
                try:
                    # Reload minimal data needed for statistical tests from original multi-model file
                    if str(multi_model_file).lower().endswith('.parquet'):
                        temp_df = pd.read_parquet(multi_model_file)
                    else:
                        temp_df = pd.read_csv(multi_model_file)
                    
                    model1_df_stats = temp_df[temp_df['model_name'] == model1_name][['actual', 'predicted']].copy()
                    model2_df_stats = temp_df[temp_df['model_name'] == model2_name][['actual', 'predicted']].copy()
                    del temp_df  # Clean up immediately
                    
                    statistical_tests = self._run_statistical_tests(
                        model1_df_stats, model2_df_stats, model1_results, model2_results
                    )
                    
                    # Clean up stats dataframes
                    del model1_df_stats, model2_df_stats
                except Exception as e:
                    logger.warning(f"Statistical tests failed after memory cleanup: {e}")
                    statistical_tests = None
            else:
                # Use existing dataframes for smaller datasets
                statistical_tests = self._run_statistical_tests(
                    model1_df, model2_df, model1_results, model2_results
                )
        
        # Generate performance differences
        logger.info("Computing performance differences...")
        performance_differences = self._compute_performance_differences(model1_results, model2_results)
        
        # Generate comparison summary
        logger.info("Generating comparison summary...")
        comparison_summary = self._generate_comparison_summary(
            model1_results, model2_results, performance_differences, comparison_metadata, statistical_tests
        )
        
        # Generate comparison visualizations
        logger.info("Generating comparison visualizations...")
        plot_paths = self._generate_comparison_visualizations(
            model1_results, model2_results, statistical_tests, 
            performance_differences, output_dir
        )
        
        # Create comparison results
        comparison_results = ComparisonResults(
            model1_results=model1_results,
            model2_results=model2_results,
            comparison_metadata=comparison_metadata,
            statistical_tests=statistical_tests,
            performance_differences=performance_differences,
            comparison_summary=comparison_summary,
            harmonized_thresholds=self._get_harmonized_thresholds(model1_results, model2_results)
        )
        
        # Save comparison analysis
        self._save_comparison_results(comparison_results, comparison_dir, plot_paths)
        
        logger.info("Multi-model comparison completed successfully")
        return comparison_results
    
    def _validate_comparison_compatibility(
        self,
        model1_df: pd.DataFrame,
        model2_df: pd.DataFrame,
        model1_metadata: ModelMetadata,
        model2_metadata: ModelMetadata
    ) -> None:
        """Validate that two datasets can be fairly compared.
        
        Args:
            model1_df: First model's prediction data
            model2_df: Second model's prediction data
            model1_metadata: First model's metadata
            model2_metadata: Second model's metadata
            
        Raises:
            ValueError: If models cannot be fairly compared
        """
        # Basic column validation
        required_columns = {'actual', 'predicted'}
        for df, model_name in [(model1_df, model1_metadata.name), (model2_df, model2_metadata.name)]:
            missing_cols = required_columns - set(df.columns)
            if missing_cols:
                raise ValueError(f"Model {model_name} missing required columns: {missing_cols}")
        
        # Validate both have sufficient data
        min_samples = 100  # Minimum for reliable comparison
        if len(model1_df) < min_samples:
            raise ValueError(f"Model {model1_metadata.name} has insufficient data: {len(model1_df)} < {min_samples}")
        if len(model2_df) < min_samples:
            raise ValueError(f"Model {model2_metadata.name} has insufficient data: {len(model2_df)} < {min_samples}")
        
        # Validate prediction ranges are reasonable
        for df, model_name in [(model1_df, model1_metadata.name), (model2_df, model2_metadata.name)]:
            pred_min, pred_max = df['predicted'].min(), df['predicted'].max()
            if pred_min < 0 or pred_max > 1:
                logger.warning(f"Model {model_name} predictions outside [0,1]: [{pred_min:.3f}, {pred_max:.3f}]")
        
        logger.info(f"Comparison compatibility validated: {len(model1_df)} vs {len(model2_df)} samples")
    
    def _compute_performance_differences(
        self,
        model1_results: EvaluationResults,
        model2_results: EvaluationResults
    ) -> Dict[str, PerformanceDifference]:
        """Compute performance differences between two models.
        
        Args:
            model1_results: Results from first model
            model2_results: Results from second model
            
        Returns:
            Dictionary of performance differences by metric name
        """
        differences = {}
        
        # Discrimination metrics
        differences['roc_auc'] = PerformanceDifference(
            metric_name='ROC AUC',
            model1_value=model1_results.discrimination.roc_auc,
            model2_value=model2_results.discrimination.roc_auc,
            absolute_difference=model2_results.discrimination.roc_auc - model1_results.discrimination.roc_auc,
            clinical_significance=self._interpret_auc_difference(
                model2_results.discrimination.roc_auc - model1_results.discrimination.roc_auc
            )
        )
        
        differences['pr_auc'] = PerformanceDifference(
            metric_name='PR AUC',
            model1_value=model1_results.discrimination.pr_auc,
            model2_value=model2_results.discrimination.pr_auc,
            absolute_difference=model2_results.discrimination.pr_auc - model1_results.discrimination.pr_auc,
            clinical_significance=self._interpret_pr_auc_difference(
                model2_results.discrimination.pr_auc - model1_results.discrimination.pr_auc
            )
        )
        
        # Calibration metrics  
        differences['brier_score'] = PerformanceDifference(
            metric_name='Brier Score',
            model1_value=model1_results.calibration.brier_score,
            model2_value=model2_results.calibration.brier_score,
            absolute_difference=model2_results.calibration.brier_score - model1_results.calibration.brier_score,
            clinical_significance=self._interpret_brier_difference(
                model2_results.calibration.brier_score - model1_results.calibration.brier_score
            )
        )
        
        differences['calibration_intercept'] = PerformanceDifference(
            metric_name='Calibration Intercept',
            model1_value=model1_results.calibration.calibration_intercept,
            model2_value=model2_results.calibration.calibration_intercept,
            absolute_difference=model2_results.calibration.calibration_intercept - model1_results.calibration.calibration_intercept,
            clinical_significance=self._interpret_intercept_difference(
                model2_results.calibration.calibration_intercept - model1_results.calibration.calibration_intercept
            )
        )
        
        differences['calibration_slope'] = PerformanceDifference(
            metric_name='Calibration Slope',
            model1_value=model1_results.calibration.calibration_slope,
            model2_value=model2_results.calibration.calibration_slope,
            absolute_difference=model2_results.calibration.calibration_slope - model1_results.calibration.calibration_slope,
            clinical_significance=self._interpret_slope_difference(
                model2_results.calibration.calibration_slope - model1_results.calibration.calibration_slope
            )
        )
        
        # Add ECE if available
        if (hasattr(model1_results.calibration, 'ece') and model1_results.calibration.ece is not None and
            hasattr(model2_results.calibration, 'ece') and model2_results.calibration.ece is not None):
            differences['ece'] = PerformanceDifference(
                metric_name='ECE (Expected Calibration Error)',
                model1_value=model1_results.calibration.ece,
                model2_value=model2_results.calibration.ece,
                absolute_difference=model2_results.calibration.ece - model1_results.calibration.ece,
                clinical_significance=self._interpret_ece_difference(
                    model2_results.calibration.ece - model1_results.calibration.ece
                )
            )
        
        # Add MCE if available
        if (hasattr(model1_results.calibration, 'mce') and model1_results.calibration.mce is not None and
            hasattr(model2_results.calibration, 'mce') and model2_results.calibration.mce is not None):
            differences['mce'] = PerformanceDifference(
                metric_name='MCE (Maximum Calibration Error)',
                model1_value=model1_results.calibration.mce,
                model2_value=model2_results.calibration.mce,
                absolute_difference=model2_results.calibration.mce - model1_results.calibration.mce,
                clinical_significance=self._interpret_mce_difference(
                    model2_results.calibration.mce - model1_results.calibration.mce
                )
            )
        
        # Add ICI if available
        if (hasattr(model1_results.calibration, 'ici') and model1_results.calibration.ici is not None and
            hasattr(model2_results.calibration, 'ici') and model2_results.calibration.ici is not None):
            differences['ici'] = PerformanceDifference(
                metric_name='ICI (Integrated Calibration Index)',
                model1_value=model1_results.calibration.ici,
                model2_value=model2_results.calibration.ici,
                absolute_difference=model2_results.calibration.ici - model1_results.calibration.ici,
                clinical_significance=self._interpret_ici_difference(
                    model2_results.calibration.ici - model1_results.calibration.ici
                )
            )
        
        # Add Hosmer-Lemeshow test p-value if available
        if (hasattr(model1_results.calibration, 'hosmer_lemeshow_pvalue') and model1_results.calibration.hosmer_lemeshow_pvalue is not None and
            hasattr(model2_results.calibration, 'hosmer_lemeshow_pvalue') and model2_results.calibration.hosmer_lemeshow_pvalue is not None):
            differences['hosmer_lemeshow_pvalue'] = PerformanceDifference(
                metric_name='Hosmer-Lemeshow p-value',
                model1_value=model1_results.calibration.hosmer_lemeshow_pvalue,
                model2_value=model2_results.calibration.hosmer_lemeshow_pvalue,
                absolute_difference=model2_results.calibration.hosmer_lemeshow_pvalue - model1_results.calibration.hosmer_lemeshow_pvalue,
                clinical_significance=self._interpret_hosmer_lemeshow_difference(
                    model1_results.calibration.hosmer_lemeshow_pvalue, 
                    model2_results.calibration.hosmer_lemeshow_pvalue
                )
            )
        
        return differences
    
    def _run_statistical_tests(
        self,
        model1_df: pd.DataFrame,
        model2_df: pd.DataFrame,
        model1_results: EvaluationResults,
        model2_results: EvaluationResults
    ) -> Dict:
        """Run statistical tests to compare model performance.
        
        Args:
            model1_df: DataFrame with model 1 predictions
            model2_df: DataFrame with model 2 predictions  
            model1_results: Complete evaluation results from model 1
            model2_results: Complete evaluation results from model 2
            
        Returns:
            Dictionary of statistical test results
        """
        # Extract predictions and true labels
        y_true = model1_df['actual'].values  # Same for both models
        y_pred1 = model1_df['predicted'].values
        y_pred2 = model2_df['predicted'].values
        
        # Run comprehensive statistical comparison
        # Fixed bootstrap iterations as per expert consultation
        bootstrap_samples = 1000
            
        return self.statistical_analyzer.comprehensive_comparison(
            y_true=y_true,
            y_pred1=y_pred1,
            y_pred2=y_pred2,
            results1=model1_results,
            results2=model2_results,
            include_bootstrap=True,
            bootstrap_samples=bootstrap_samples
        )
    
    def _generate_comparison_summary(
        self,
        model1_results: EvaluationResults,
        model2_results: EvaluationResults,
        performance_differences: Dict[str, PerformanceDifference],
        comparison_metadata: ComparisonMetadata,
        statistical_tests: Optional[Dict] = None
    ) -> ComparisonSummary:
        """Generate neutral comparison summary focusing on objective performance differences.
        
        Args:
            model1_results: Results from first model
            model2_results: Results from second model
            performance_differences: Computed performance differences
            comparison_metadata: Comparison metadata
            statistical_tests: Statistical test results
            
        Returns:
            Comparison summary without winner selection
        """
        # Extract key performance differences
        auc_diff = performance_differences['roc_auc'].absolute_difference
        brier_diff = performance_differences['brier_score'].absolute_difference
        
        # Generate objective performance observations
        key_advantages = []
        key_concerns = []
        
        # Identify meaningful differences (without declaring winners)
        if abs(auc_diff) > 0.01:
            if auc_diff > 0:
                key_advantages.append(f"{model2_results.metadata.name} shows higher discrimination (ROC AUC: +{auc_diff:.3f})")
            else:
                key_advantages.append(f"{model1_results.metadata.name} shows higher discrimination (ROC AUC: +{-auc_diff:.3f})")
        else:
            key_advantages.append("Both models show similar discrimination performance")
        
        if abs(brier_diff) > 0.005:
            if brier_diff < 0:  # Model 2 has lower (better) Brier score
                key_advantages.append(f"{model2_results.metadata.name} shows better calibration (Brier Score: {brier_diff:.3f})")
            else:
                key_advantages.append(f"{model1_results.metadata.name} shows better calibration (Brier Score: {-brier_diff:.3f})")
        else:
            key_advantages.append("Both models show similar calibration performance")
        
        # Generate clinical recommendation without bias
        clinical_rec = self._generate_neutral_clinical_recommendation(
            model1_results, model2_results, performance_differences, comparison_metadata
        )
        
        # Statistical summary
        if statistical_tests:
            significant_tests = [name for name, test in statistical_tests.items() if test.is_significant]
            if significant_tests:
                stat_summary = f"Based on {len(performance_differences)} metrics with {len(significant_tests)} statistically significant differences"
            else:
                stat_summary = f"Based on {len(performance_differences)} metrics with no statistically significant differences"
        else:
            stat_summary = f"Based on {len(performance_differences)} performance metrics comparison"
        
        return ComparisonSummary(
            recommended_model="",  # No winner selection
            recommendation_confidence="Neutral",
            key_advantages=key_advantages,
            key_concerns=key_concerns,
            clinical_recommendation=clinical_rec,
            statistical_summary=stat_summary
        )
    
    def _get_harmonized_thresholds(
        self,
        model1_results: EvaluationResults,
        model2_results: EvaluationResults
    ) -> List[float]:
        """Get harmonized threshold list for comparison.
        
        Args:
            model1_results: Results from first model
            model2_results: Results from second model
            
        Returns:
            List of thresholds used by both models
        """
        # Use the config thresholds since both models used the same config
        return sorted(self.config.thresholds)
    
    def _generate_comparison_visualizations(
        self,
        model1_results: EvaluationResults,
        model2_results: EvaluationResults,
        statistical_tests: Dict,
        performance_differences: Dict[str, PerformanceDifference],
        output_dir: Path
    ) -> Dict[str, Path]:
        """Generate all comparison visualizations.
        
        Args:
            model1_results: Evaluation results from model 1
            model2_results: Evaluation results from model 2
            statistical_tests: Dictionary of statistical test results
            performance_differences: Dictionary of performance differences
            output_dir: Directory to save plots
            
        Returns:
            Dictionary mapping plot names to file paths
        """
        if not self.config.generate_plots:
            logger.info("Plot generation disabled, skipping comparison visualizations")
            return {}
        
        logger.info("Generating comparison visualizations...")
        plot_paths = {}
        
        try:
            # Create plots directory
            plots_dir = output_dir / 'plots'
            plots_dir.mkdir(parents=True, exist_ok=True)
            
            # Combined plots (ROC, PR, Decision Curves)
            logger.info("Creating combined performance curves...")
            
            # ROC comparison with DeLong test
            delong_test = statistical_tests.get('delong_test')
            plot_paths['roc_comparison'] = plot_roc_comparison(
                model1_results, model2_results, delong_test, plots_dir, save_png=True
            )
            
            # PR comparison with bootstrap test
            bootstrap_auc_test = statistical_tests.get('bootstrap_auc')
            plot_paths['pr_comparison'] = plot_pr_comparison(
                model1_results, model2_results, bootstrap_auc_test, plots_dir, save_png=True
            )
            
            # Decision curve comparison with net benefit test
            net_benefit_test = statistical_tests.get('net_benefit_comparison')
            plot_paths['decision_curve_comparison'] = plot_decision_curve_comparison(
                model1_results, model2_results, net_benefit_test, plots_dir, save_png=True
            )
            
            # Unified calibration plot
            plot_paths['calibration_comparison'] = plot_calibration_comparison(
                model1_results, model2_results, plots_dir, save_png=True
            )
            
            # Comparison-specific visualizations
            logger.info("Creating comparison-specific visualizations...")
            
            # Performance difference heatmap
            try:
                logger.info("Creating performance difference heatmap...")
                plot_paths['performance_heatmap'] = create_performance_difference_heatmap(
                    performance_differences, statistical_tests, plots_dir, save_png=True
                )
                logger.info("Performance heatmap completed successfully")
            except Exception as e:
                logger.error(f"Failed to create performance heatmap: {e}")
            
            
            
            logger.info(f"Successfully generated {len([p for p in plot_paths.values() if p])} comparison visualizations")
            
        except Exception as e:
            logger.error(f"Error generating comparison visualizations: {e}")
            
        return plot_paths

    def _save_comparison_results(
        self,
        comparison_results: ComparisonResults,
        comparison_dir: Path,
        plot_paths: Optional[Dict[str, Path]] = None
    ) -> None:
        """Save comparison analysis results and generate report.
        
        Args:
            comparison_results: Complete comparison results
            comparison_dir: Directory to save comparison analysis
            plot_paths: Optional dictionary of plot paths from visualization generation
        """
        # Save performance differences as CSV
        perf_diff_data = []
        for metric_name, diff in comparison_results.performance_differences.items():
            perf_diff_data.append({
                'metric': diff.metric_name,
                'model1_value': diff.model1_value,
                'model2_value': diff.model2_value,
                'absolute_difference': diff.absolute_difference,
                'relative_difference': diff.relative_difference,
                'model2_is_better': diff.model2_is_better,
                'clinical_significance': diff.clinical_significance
            })
        
        perf_diff_df = pd.DataFrame(perf_diff_data)
        perf_diff_df.to_csv(comparison_dir / 'performance_differences.csv', index=False)
        
        # Save comparison metadata as JSON
        metadata_dict = comparison_results.comparison_metadata.model_dump()
        metadata_dict['comparison_date'] = metadata_dict['comparison_date'].isoformat()
        
        with open(comparison_dir / 'comparison_metadata.json', 'w') as f:
            json.dump(metadata_dict, f, indent=2)
        
        # Save comparison summary as JSON
        summary_dict = comparison_results.comparison_summary.model_dump()
        
        with open(comparison_dir / 'comparison_summary.json', 'w') as f:
            json.dump(summary_dict, f, indent=2)
        
        # Save statistical test results as JSON if available
        if comparison_results.statistical_tests:
            statistical_tests_dict = {}
            for test_name, test_result in comparison_results.statistical_tests.items():
                statistical_tests_dict[test_name] = test_result.model_dump()
            
            with open(comparison_dir / 'statistical_tests.json', 'w') as f:
                json.dump(statistical_tests_dict, f, indent=2)
        
        logger.info(f"Comparison analysis saved to {comparison_dir}")
        
        # Generate comprehensive comparison report and store path
        if self.config.generate_plots:
            try:
                logger.info("Generating comprehensive comparison report...")
                report_path = generate_comparison_report(
                    comparison_results=comparison_results,
                    output_dir=comparison_dir,
                    plot_paths=plot_paths
                )
                # Store report path in comparison results
                comparison_results.report_path = report_path
                logger.info(f"Comparison report generated: {report_path}")
                
            except Exception as e:
                logger.error(f"Failed to generate comparison report: {e}")
                # Continue execution - report generation failure shouldn't stop the pipeline
        else:
            logger.info("Plot generation disabled, skipping comparison report")
    
    # Clinical interpretation helper methods
    def _interpret_auc_difference(self, diff: float) -> str:
        """Interpret AUC difference clinically."""
        if abs(diff) < 0.01:
            return "Negligible difference in discrimination"
        elif abs(diff) < 0.03:
            return "Small difference in discrimination"
        elif abs(diff) < 0.05:
            return "Moderate difference in discrimination"
        else:
            return "Large difference in discrimination"
    
    def _interpret_pr_auc_difference(self, diff: float) -> str:
        """Interpret PR AUC difference clinically."""
        if abs(diff) < 0.005:
            return "Negligible difference in precision-recall performance"
        elif abs(diff) < 0.02:
            return "Small difference in precision-recall performance"
        elif abs(diff) < 0.05:
            return "Moderate difference in precision-recall performance"
        else:
            return "Large difference in precision-recall performance"
    
    def _interpret_brier_difference(self, diff: float) -> str:
        """Interpret Brier score difference clinically."""
        if abs(diff) < 0.005:
            return "Negligible difference in overall performance"
        elif abs(diff) < 0.01:
            return "Small difference in overall performance"
        elif abs(diff) < 0.02:
            return "Moderate difference in overall performance"
        else:
            return "Large difference in overall performance"
    
    def _interpret_intercept_difference(self, diff: float) -> str:
        """Interpret calibration intercept difference clinically."""
        if abs(diff) < 0.05:
            return "Similar calibration bias"
        elif abs(diff) < 0.1:
            return "Small difference in calibration bias"
        else:
            return "Substantial difference in calibration bias"
    
    def _interpret_slope_difference(self, diff: float) -> str:
        """Interpret calibration slope difference clinically."""
        if abs(diff) < 0.05:
            return "Similar calibration spread"
        elif abs(diff) < 0.1:
            return "Small difference in calibration spread"
        else:
            return "Substantial difference in calibration spread"
    
    def _interpret_ece_difference(self, diff: float) -> str:
        """Interpret ECE difference clinically."""
        if abs(diff) < 0.01:
            return "Similar calibration error"
        elif abs(diff) < 0.05:
            return "Small difference in calibration error"
        else:
            return "Substantial difference in calibration error"
    
    def _interpret_mce_difference(self, diff: float) -> str:
        """Interpret MCE difference clinically."""
        if abs(diff) < 0.02:
            return "Similar maximum calibration error"
        elif abs(diff) < 0.1:
            return "Moderate difference in worst-case calibration"
        else:
            return "Large difference in worst-case calibration"
    
    def _interpret_ici_difference(self, diff: float) -> str:
        """Interpret ICI difference clinically."""
        if abs(diff) < 0.01:
            return "Similar integrated calibration error"
        elif abs(diff) < 0.05:
            return "Small difference in overall calibration quality"
        else:
            return "Substantial difference in overall calibration quality"
    
    def _interpret_hosmer_lemeshow_difference(self, pvalue1: float, pvalue2: float) -> str:
        """Interpret Hosmer-Lemeshow test difference clinically."""
        if pvalue1 > 0.05 and pvalue2 > 0.05:
            return "Both models show good calibration fit"
        elif pvalue1 <= 0.05 and pvalue2 <= 0.05:
            return "Both models show poor calibration fit"
        elif pvalue1 > 0.05 and pvalue2 <= 0.05:
            return "Model 1 shows better calibration fit"
        else:
            return "Model 2 shows better calibration fit"
    
    def _generate_clinical_recommendation(
        self,
        recommended_model: str,
        confidence: str,
        performance_differences: Dict[str, PerformanceDifference],
        comparison_metadata: ComparisonMetadata
    ) -> str:
        """Generate clinical recommendation based on comparison results."""
        auc_diff = performance_differences['roc_auc'].absolute_difference
        brier_diff = performance_differences['brier_score'].absolute_difference
        
        if confidence == "High":
            if abs(auc_diff) > 0.02 and abs(brier_diff) > 0.01:
                return f"Strong recommendation to deploy {recommended_model} - shows superior performance across multiple metrics"
            else:
                return f"Recommend {recommended_model} for deployment with standard monitoring"
        elif confidence == "Medium":
            return f"Consider {recommended_model} for deployment with enhanced monitoring and validation"
        else:
            return f"Models show similar performance - consider other factors (complexity, interpretability, computational cost) for selection"

    def _generate_neutral_clinical_recommendation(
        self,
        model1_results: EvaluationResults,
        model2_results: EvaluationResults,
        performance_differences: Dict[str, PerformanceDifference],
        comparison_metadata: ComparisonMetadata
    ) -> str:
        """Generate neutral clinical recommendation focusing on objective differences."""
        auc_diff = performance_differences['roc_auc'].absolute_difference
        brier_diff = performance_differences['brier_score'].absolute_difference
        
        # Analyze objective performance differences
        significant_differences = []
        
        if abs(auc_diff) > 0.02:
            better_model = model2_results.metadata.name if auc_diff > 0 else model1_results.metadata.name
            significant_differences.append(f"discrimination ({better_model} +{abs(auc_diff):.3f} AUC)")
        
        if abs(brier_diff) > 0.01:
            better_model = model2_results.metadata.name if brier_diff < 0 else model1_results.metadata.name
            significant_differences.append(f"calibration ({better_model} {-abs(brier_diff) if brier_diff < 0 else abs(brier_diff):.3f} Brier)")
        
        if significant_differences:
            return f"Consider performance differences in {', '.join(significant_differences)} when selecting for deployment. Both models require validation in target population."
        else:
            return f"Models show comparable performance across key metrics. Selection should consider implementation factors: complexity, interpretability, computational requirements, and clinical workflow integration."
