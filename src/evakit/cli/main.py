#!/usr/bin/env python3
"""
EvaKit CLI for model evaluation and comparison.
Supports single model evaluation, dual-file comparison, and multi-model comparison from single file.
"""

import sys
import argparse
import logging
from pathlib import Path
from datetime import datetime

import pandas as pd

from ..core.pipeline import EvaluationPipeline
from ..analysis.comparison import ComparisonPipeline
from ..config import (
    EvalConfig, ModelMetadata, ModelType, ComparisonMetadata, 
    ComparisonType, ComparisonPurpose, CalibrationTestConfig
)
# Import generate_sample_data from scripts directory
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent.parent / 'scripts'))
from generate_sample_data import generate_realistic_sample_data
from ..core.validators import DataValidator
from ..utils.memory import optimize_memory_usage

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

def create_comprehensive_calibration_config(bootstrap_enabled: bool = True, n_samples: int = 20000) -> CalibrationTestConfig:
    """Create comprehensive calibration test configuration with all metrics enabled."""
    # Fixed bootstrap iterations as per expert consultation
    n_bootstraps = 1000 if bootstrap_enabled else 0
        
    return CalibrationTestConfig(
        # Essential tests
        brier_score=True,           # Brier score with baseline comparison
        reliability_plot=True,      # Observed vs predicted calibration plot
        calibration_slope=True,     # Logistic recalibration (intercept and slope)
        
        # Calibration error metrics
        ece=True,                   # Expected Calibration Error
        mce=True,                   # Maximum Calibration Error
        ici=True,                   # Integrated Calibration Index
        
        # Statistical tests
        hosmer_lemeshow=True,       # Hosmer-Lemeshow goodness of fit
        spiegelhalter=True,         # Spiegelhalter's Z test
        
        # Advanced calibration
        risk_stratified=True,        # Risk-stratified calibration analysis
        
        # Bootstrap settings
        n_bootstraps=n_bootstraps,
        bootstrap_confidence=0.95,
    )

def cmd_evaluate(args):
    """Run single model evaluation."""
    # Validate input file
    if not args.input_file.exists():
        print(f"❌ Error: Input file not found: {args.input_file}")
        sys.exit(1)
    
    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    # Parse thresholds and features
    try:
        threshold_list = [float(t.strip()) for t in args.thresholds.split(',') if t.strip()]
    except ValueError:
        print("❌ Error: Invalid threshold format. Use comma-separated numbers.")
        sys.exit(1)
    
    feature_list = None
    if args.features:
        feature_list = [f.strip() for f in args.features.split(',') if f.strip()]
    
    # Create configuration
    config = EvalConfig(
        thresholds=threshold_list,
        sensitivity_target=args.sensitivity_target,
        dca_max_threshold=args.dca_max,
        n_bins=args.bins,
        hosmer_lemeshow_test=args.hosmer_lemeshow,
        bootstrap_enabled=args.bootstrap,
        save_plots_as_png=args.save_png,
        verbose=args.verbose,
        output_dir=args.output_dir,
        generate_report=True,
        calibration_tests=create_comprehensive_calibration_config(args.bootstrap),
    )
    
    # Create model metadata
    metadata = ModelMetadata(
        name=args.model_name,
        model_type=ModelType(args.model_type),
        features=feature_list,
        training_dataset=args.training_dataset,
        version=args.model_version,
        evaluation_date=datetime.now(),
        notes=args.notes,
    )
    
    print("🔬 Starting Model Evaluation")
    print("=" * 50)
    print(f"📊 Model: {args.input_file}")
    print(f"📂 Output: {args.output_dir}")
    print()
    
    try:
        logger.info("Initializing evaluation pipeline")
        pipeline = EvaluationPipeline(config)
        
        # Read and validate input file
        logger.info(f"Loading data from {args.input_file}")
        try:
            if args.input_file.suffix.lower() == '.parquet':
                df = pd.read_parquet(args.input_file)
                logger.info(f"Successfully loaded Parquet file with {len(df)} rows")
            elif args.input_file.suffix.lower() == '.csv':
                df = pd.read_csv(args.input_file)
                logger.info(f"Successfully loaded CSV file with {len(df)} rows")
            else:
                raise ValueError(f"Unsupported file format: {args.input_file.suffix}. Use CSV or Parquet.")
            
            # Optimize memory usage
            df = optimize_memory_usage(df)
        except Exception as e:
            logger.error(f"Failed to load input file {args.input_file}: {e}")
            raise
            
        logger.info("Starting complete evaluation")
        results = pipeline.run_complete_evaluation(df, metadata)
        logger.info("Evaluation completed successfully")
        
        print("✅ Evaluation completed successfully!")
        print()
        print("📊 Key Results:")
        print(f"   • ROC AUC: {results.discrimination.roc_auc:.3f}")
        print(f"   • PR AUC: {results.discrimination.pr_auc:.3f}")
        print(f"   • Brier Score: {results.calibration.brier_score:.3f}")
        
        if results.calibration.ici is not None:
            print(f"   • ICI: {results.calibration.ici:.3f}")
            
        html_files = list(args.output_dir.glob("**/report.html"))
        if html_files:
            print(f"📄 HTML Report: {html_files[0]}")
            
        print(f"📁 All results saved to: {args.output_dir}")
        
    except Exception as e:
        print(f"❌ Evaluation failed: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

def cmd_compare_dual(args):
    """Run dual-file comparison."""
    # Validate input files
    if not args.model1_file.exists():
        print(f"❌ Error: Model 1 file not found: {args.model1_file}")
        sys.exit(1)
    
    if not args.model2_file.exists():
        print(f"❌ Error: Model 2 file not found: {args.model2_file}")
        sys.exit(1)
    
    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    # Parse thresholds
    try:
        threshold_list = [float(t.strip()) for t in args.thresholds.split(',') if t.strip()]
    except ValueError:
        print("❌ Error: Invalid threshold format. Use comma-separated numbers.")
        sys.exit(1)
    
    # Create configuration
    config = EvalConfig(
        thresholds=threshold_list,
        sensitivity_target=args.sensitivity_target,
        dca_max_threshold=args.dca_max,
        n_bins=args.bins,
        hosmer_lemeshow_test=args.hosmer_lemeshow,
        bootstrap_enabled=args.bootstrap,
        save_plots_as_png=args.save_png,
        verbose=args.verbose,
        output_dir=args.output_dir,
        generate_report=True,
        calibration_tests=create_comprehensive_calibration_config(args.bootstrap),
    )
    
    # Create model metadata
    model1_metadata = ModelMetadata(
        name=args.model1_name,
        model_type=ModelType(args.model1_type),
        evaluation_date=datetime.now(),
    )
    
    model2_metadata = ModelMetadata(
        name=args.model2_name,
        model_type=ModelType(args.model2_type),
        evaluation_date=datetime.now(),
    )
    
    # Create comparison metadata
    comparison_metadata = ComparisonMetadata(
        model1_name=args.model1_name,
        model2_name=args.model2_name,
        comparison_type=ComparisonType.DUAL_FILE,
        comparison_purpose=ComparisonPurpose(args.purpose),
        analyst_name=args.analyst,
        notes=args.notes
    )
    
    print("🔬 Starting Model Comparison")
    print("=" * 50)
    print(f"📊 Model 1: {args.model1_file}")
    print(f"📊 Model 2: {args.model2_file}")
    print(f"📂 Output: {args.output_dir}")
    print()
    
    try:
        logger.info("Initializing comparison pipeline")
        pipeline = ComparisonPipeline(config)
        
        # Load and validate input files
        logger.info(f"Loading model 1 data from {args.model1_file}")
        try:
            if args.model1_file.suffix.lower() == '.parquet':
                df1 = pd.read_parquet(args.model1_file)
                logger.info(f"Successfully loaded Model 1 Parquet file with {len(df1)} rows")
            else:
                df1 = pd.read_csv(args.model1_file)
                logger.info(f"Successfully loaded Model 1 CSV file with {len(df1)} rows")
            df1 = optimize_memory_usage(df1)
        except Exception as e:
            logger.error(f"Failed to load model 1 file {args.model1_file}: {e}")
            raise
            
        logger.info(f"Loading model 2 data from {args.model2_file}")
        try:
            if args.model2_file.suffix.lower() == '.parquet':
                df2 = pd.read_parquet(args.model2_file)
                logger.info(f"Successfully loaded Model 2 Parquet file with {len(df2)} rows")
            else:
                df2 = pd.read_csv(args.model2_file)
                logger.info(f"Successfully loaded Model 2 CSV file with {len(df2)} rows")
            df2 = optimize_memory_usage(df2)
        except Exception as e:
            logger.error(f"Failed to load model 2 file {args.model2_file}: {e}")
            raise
        
        logger.info("Starting dual-file comparison")
        results = pipeline.run_dual_file_comparison(
            model1_file=args.model1_file,
            model1_metadata=model1_metadata,
            model2_file=args.model2_file,
            model2_metadata=model2_metadata,
            output_dir=args.output_dir,
            comparison_metadata=comparison_metadata
        )
        
        print("✅ Comparison completed successfully!")
        print()
        print("📊 Key Results:")
        print(f"   • Model 1 ROC AUC: {results.model1_results.discrimination.roc_auc:.3f}")
        print(f"   • Model 2 ROC AUC: {results.model2_results.discrimination.roc_auc:.3f}")
        print(f"   • ROC AUC Difference: {results.model1_results.discrimination.roc_auc - results.model2_results.discrimination.roc_auc:+.3f}")
        print()
        print(f"   • Model 1 Brier Score: {results.model1_results.calibration.brier_score:.3f}")
        print(f"   • Model 2 Brier Score: {results.model2_results.calibration.brier_score:.3f}")
        print(f"   • Brier Score Difference: {results.model1_results.calibration.brier_score - results.model2_results.calibration.brier_score:+.3f}")
        print()
        
        if results.model1_results.calibration.ici is not None and results.model2_results.calibration.ici is not None:
            print(f"   • Model 1 ICI: {results.model1_results.calibration.ici:.3f}")
            print(f"   • Model 2 ICI: {results.model2_results.calibration.ici:.3f}")
            print(f"   • ICI Difference: {results.model1_results.calibration.ici - results.model2_results.calibration.ici:+.3f}")
            print()
        
        html_files = list(args.output_dir.glob("**/comparison_report.html"))
        if html_files:
            print(f"📄 HTML Report: {html_files[0]}")
            
        print(f"📁 All results saved to: {args.output_dir}")
        
    except Exception as e:
        print(f"❌ Comparison failed: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

def cmd_compare_multi(args):
    """Run multi-model comparison from single file."""
    # Validate input file
    if not args.input_file.exists():
        print(f"❌ Error: Input file not found: {args.input_file}")
        sys.exit(1)
    
    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    # Parse thresholds
    try:
        threshold_list = [float(t.strip()) for t in args.thresholds.split(',') if t.strip()]
    except ValueError:
        print("❌ Error: Invalid threshold format. Use comma-separated numbers.")
        sys.exit(1)
    
    # Create configuration
    config = EvalConfig(
        thresholds=threshold_list,
        sensitivity_target=args.sensitivity_target,
        dca_max_threshold=args.dca_max,
        n_bins=args.bins,
        hosmer_lemeshow_test=args.hosmer_lemeshow,
        bootstrap_enabled=args.bootstrap,
        save_plots_as_png=args.save_png,
        verbose=args.verbose,
        output_dir=args.output_dir,
        generate_report=True,
        calibration_tests=create_comprehensive_calibration_config(args.bootstrap),
    )
    
    # Create model metadata
    model1_metadata = ModelMetadata(
        name=args.model1_name,
        model_type=ModelType(args.model1_type),
        evaluation_date=datetime.now(),
    )
    
    model2_metadata = ModelMetadata(
        name=args.model2_name,
        model_type=ModelType(args.model2_type),
        evaluation_date=datetime.now(),
    )
    
    # Create comparison metadata  
    comparison_metadata = ComparisonMetadata(
        model1_name=args.model1_name,
        model2_name=args.model2_name,
        comparison_type=ComparisonType.MULTI_MODEL,
        comparison_purpose=ComparisonPurpose(args.purpose),
        analyst_name=args.analyst,
        notes=args.notes
    )
    
    print("🔬 Starting Multi-Model Comparison")
    print("=" * 50)
    print(f"📊 Input File: {args.input_file}")
    print(f"📊 Model 1 Name: {args.model1_name}")
    print(f"📊 Model 2 Name: {args.model2_name}")
    print(f"📂 Output: {args.output_dir}")
    print()
    
    try:
        logger.info("Initializing comparison pipeline")
        pipeline = ComparisonPipeline(config)
        
        # Load and validate input file
        logger.info(f"Loading multi-model data from {args.input_file}")
        try:
            if args.input_file.suffix.lower() == '.parquet':
                df = pd.read_parquet(args.input_file)
                logger.info(f"Successfully loaded multi-model Parquet file with {len(df)} rows")
            else:
                df = pd.read_csv(args.input_file)
                logger.info(f"Successfully loaded multi-model CSV file with {len(df)} rows")
            df = optimize_memory_usage(df)
        except Exception as e:
            logger.error(f"Failed to load input file {args.input_file}: {e}")
            raise
        
        logger.info("Starting multi-model comparison")
        results = pipeline.run_multi_model_comparison(
            multi_model_file=args.input_file,
            model1_name=args.model1_name,
            model1_metadata=model1_metadata,
            model2_name=args.model2_name,
            model2_metadata=model2_metadata,
            output_dir=args.output_dir,
            comparison_metadata=comparison_metadata
        )
        
        print("✅ Comparison completed successfully!")
        print()
        print("📊 Key Results:")
        print(f"   • Model 1 ROC AUC: {results.model1_results.discrimination.roc_auc:.3f}")
        print(f"   • Model 2 ROC AUC: {results.model2_results.discrimination.roc_auc:.3f}")
        print(f"   • ROC AUC Difference: {results.model1_results.discrimination.roc_auc - results.model2_results.discrimination.roc_auc:+.3f}")
        print()
        
        html_files = list(args.output_dir.glob("**/comparison_report.html"))
        if html_files:
            print(f"📄 HTML Report: {html_files[0]}")
            
        print(f"📁 All results saved to: {args.output_dir}")
        
    except Exception as e:
        print(f"❌ Comparison failed: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

def cmd_generate_sample(args):
    """Generate sample data for testing."""
    try:
        logger.info(f"Generating {args.samples} sample records")
        print(f"🎲 Generating {args.samples} samples...")
        print(f"📂 Output: {args.output_file}")
        
        logger.info(f"Sample generation parameters: samples={args.samples}, prevalence={args.prevalence}, target_auc={args.target_auc}")
        df = generate_realistic_sample_data(
            n_samples=args.samples,
            prevalence=args.prevalence,
            auc_target=args.target_auc,
            random_seed=args.seed,
            output_path=str(args.output_file)
        )
        logger.info(f"Successfully generated sample data and saved to {args.output_file}")
        
        print("✅ Sample data generated successfully!")
        
    except Exception as e:
        print(f"❌ Sample generation failed: {str(e)}")
        sys.exit(1)

def cmd_validate(args):
    """Validate input file format."""
    try:
        logger.info(f"Starting validation of file: {args.input_file}")
        print(f"🔍 Validating file: {args.input_file}")
        
        # Read file and validate
        logger.info(f"Loading file for validation: {args.input_file}")
        try:
            if args.input_file.suffix.lower() == '.parquet':
                df = pd.read_parquet(args.input_file)
                logger.info(f"Successfully loaded Parquet file for validation with {len(df)} rows")
            else:
                df = pd.read_csv(args.input_file)
                logger.info(f"Successfully loaded CSV file for validation with {len(df)} rows")
            df = optimize_memory_usage(df)
        except Exception as e:
            logger.error(f"Failed to load file for validation {args.input_file}: {e}")
            raise
        logger.info("Running data validation")
        validator = DataValidator()
        validated_df, validation_results = validator.validate(df)
        logger.info(f"Validation completed. Valid: {validation_results.is_valid}")
        
        if validation_results.is_valid:
            print("✅ File is valid!")
            if args.verbose:
                print("📊 File Info:")
                print(f"   • Rows: {len(df)}")
                print(f"   • Columns: {list(df.columns)}")
                print(f"   • Prediction Type: {validation_results.prediction_type}")
                print(f"   • Event Rate: {validation_results.prevalence:.3f}")
        else:
            print("❌ File validation failed!")
            for error in validation_results.errors:
                print(f"   • {error}")
            sys.exit(1)
            
    except Exception as e:
        print(f"❌ Validation failed: {str(e)}")
        sys.exit(1)

def main():
    """Main CLI entry point with subcommands."""
    parser = argparse.ArgumentParser(description="Model Evaluation & Comparison CLI", 
                                   formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Common arguments for all commands
    def add_common_args(subparser):
        subparser.add_argument("--thresholds", default="0.05,0.075,0.10,0.15,0.20", 
                             help="Comma-separated thresholds")
        subparser.add_argument("--sensitivity-target", type=float, default=0.95,
                             help="Target sensitivity for threshold selection")
        subparser.add_argument("--bins", type=int, default=10, help="Number of bins for calibration analysis")
        subparser.add_argument("--dca-max", type=float, default=1.0, 
                             help="Maximum threshold for decision curve analysis")
        subparser.add_argument("--hosmer-lemeshow", action="store_true", help="Perform Hosmer-Lemeshow test")
        subparser.add_argument("--bootstrap", action="store_true", help="Enable bootstrap confidence intervals")
        subparser.add_argument("--save-png", action="store_true", help="Save plots as PNG files")
        subparser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    
    # Evaluate command (single model)
    eval_parser = subparsers.add_parser('evaluate', help='Evaluate a single model')
    eval_parser.add_argument("input_file", type=Path, help="Input CSV or Parquet file with predictions")
    eval_parser.add_argument("--output-dir", "-o", type=Path, default=Path("./test_outputs/evaluation"), 
                           help="Output directory for results")
    eval_parser.add_argument("--model-name", default="Unnamed_Model", help="Model name")
    eval_parser.add_argument("--model-type", default="other", 
                           choices=["logistic_regression", "random_forest", "gradient_boosting", "neural_network", "xgboost", "lightgbm", "catboost", "other"],
                           help="Model type")
    eval_parser.add_argument("--features", help="Comma-separated list of model features")
    eval_parser.add_argument("--training-dataset", help="Description of training dataset")
    eval_parser.add_argument("--model-version", help="Model version identifier")
    eval_parser.add_argument("--notes", help="Additional model notes")
    add_common_args(eval_parser)
    eval_parser.set_defaults(func=cmd_evaluate)
    
    # Compare-dual command (two separate files)
    dual_parser = subparsers.add_parser('compare-dual', help='Compare two models from separate files')
    dual_parser.add_argument("model1_file", type=Path, help="First model's prediction CSV or Parquet file")
    dual_parser.add_argument("model2_file", type=Path, help="Second model's prediction CSV or Parquet file")
    dual_parser.add_argument("--output-dir", "-o", type=Path, default=Path("./test_outputs/comparison"), 
                           help="Output directory for comparison results")
    dual_parser.add_argument("--model1-name", default="Model_1", help="First model name")
    dual_parser.add_argument("--model1-type", default="other", 
                           choices=["logistic_regression", "random_forest", "gradient_boosting", "neural_network", "xgboost", "lightgbm", "catboost", "other"],
                           help="First model type")
    dual_parser.add_argument("--model2-name", default="Model_2", help="Second model name")
    dual_parser.add_argument("--model2-type", default="other",
                           choices=["logistic_regression", "random_forest", "gradient_boosting", "neural_network", "xgboost", "lightgbm", "catboost", "other"],
                           help="Second model type")
    dual_parser.add_argument("--purpose", default="model_selection",
                           choices=["model_selection", "validation", "performance_monitoring", "research", "regulatory", "other"],
                           help="Purpose of comparison")
    dual_parser.add_argument("--analyst", help="Analyst name")
    dual_parser.add_argument("--notes", help="Comparison notes")
    add_common_args(dual_parser)
    dual_parser.set_defaults(func=cmd_compare_dual)
    
    # Compare-multi command (single file with multiple models)
    multi_parser = subparsers.add_parser('compare-multi', help='Compare models from single file with model_name column')
    multi_parser.add_argument("input_file", type=Path, help="Multi-model prediction CSV or Parquet file")
    multi_parser.add_argument("model1_name", help="First model name in the file")
    multi_parser.add_argument("model2_name", help="Second model name in the file")
    multi_parser.add_argument("--output-dir", "-o", type=Path, default=Path("./test_outputs/comparison"), 
                           help="Output directory for comparison results")
    multi_parser.add_argument("--model1-type", default="other", 
                           choices=["logistic_regression", "random_forest", "gradient_boosting", "neural_network", "xgboost", "lightgbm", "catboost", "other"],
                           help="First model type")
    multi_parser.add_argument("--model2-type", default="other",
                           choices=["logistic_regression", "random_forest", "gradient_boosting", "neural_network", "xgboost", "lightgbm", "catboost", "other"],
                           help="Second model type")
    multi_parser.add_argument("--purpose", default="model_selection",
                           choices=["model_selection", "validation", "performance_monitoring", "research", "regulatory", "other"],
                           help="Purpose of comparison")
    multi_parser.add_argument("--analyst", help="Analyst name")
    multi_parser.add_argument("--notes", help="Comparison notes")
    add_common_args(multi_parser)
    multi_parser.set_defaults(func=cmd_compare_multi)
    
    # Generate-sample command
    sample_parser = subparsers.add_parser('generate-sample', help='Generate sample data for testing')
    sample_parser.add_argument("output_file", type=Path, help="Output file path for sample data")
    sample_parser.add_argument("--samples", "-n", type=int, default=10000, help="Number of samples")
    sample_parser.add_argument("--prevalence", "-p", type=float, default=0.20, help="Event prevalence (0-1)")
    sample_parser.add_argument("--target-auc", type=float, default=0.80, help="Target AUC (0.5-1.0)")
    sample_parser.add_argument("--sensitivity", "-s", type=float, default=0.80, help="Target sensitivity at high-risk threshold")
    sample_parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    sample_parser.set_defaults(func=cmd_generate_sample)
    
    # Validate command
    validate_parser = subparsers.add_parser('validate', help='Validate input file format')
    validate_parser.add_argument("input_file", type=Path, help="Input file to validate")
    validate_parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    validate_parser.set_defaults(func=cmd_validate)
    
    args = parser.parse_args()
    
    # Check if command was provided
    if not args.command:
        parser.print_help()
        print("\n❌ Error: No command specified. Use one of: evaluate, compare-dual, compare-multi, generate-sample, validate")
        sys.exit(1)
    
    # Execute the appropriate command function
    args.func(args)

if __name__ == "__main__":
    main()
