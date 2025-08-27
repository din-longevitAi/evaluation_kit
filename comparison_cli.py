#!/usr/bin/env python3
"""Simple CLI for EvaKit Model Comparison."""

import argparse
import sys
from pathlib import Path
from datetime import datetime
import logging

import pandas as pd

from comparison_pipeline import ComparisonPipeline
from config import EvalConfig, ModelMetadata, ModelType, ComparisonMetadata, ComparisonType, ComparisonPurpose


def main():
    """Simple command-line interface for EvaKit Model Comparison."""
    
    parser = argparse.ArgumentParser(
        description="🔄 EvaKit - Model Comparison Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Compare two separate files
  python comparison_cli.py dual model1.csv model2.csv --output comparison_results/
  python comparison_cli.py dual model1.csv model2.csv --model1-name "RandomForest" --model2-name "XGBoost"
  
  # Compare models from multi-model file  
  python comparison_cli.py multi models.csv model_a model_b --output comparison_results/
  python comparison_cli.py multi models.csv rf_v1 xgb_v2 --purpose validation --analyst "Dr. Smith"
        """
    )
    
    # Create subparsers
    subparsers = parser.add_subparsers(dest='command', help='Comparison modes')
    
    # Dual file comparison
    dual_parser = subparsers.add_parser(
        'dual',
        help='Compare two models using separate prediction files'
    )
    add_dual_arguments(dual_parser)
    
    # Multi-model file comparison
    multi_parser = subparsers.add_parser(
        'multi', 
        help='Compare two models from a single multi-model file'
    )
    add_multi_arguments(multi_parser)
    
    args = parser.parse_args()
    
    if args.command == 'dual':
        run_dual_comparison(args)
    elif args.command == 'multi':
        run_multi_comparison(args) 
    else:
        parser.print_help()
        sys.exit(1)


def add_dual_arguments(parser):
    """Add arguments for dual file comparison."""
    
    # Required arguments
    parser.add_argument('model1_file', type=Path, help='First model prediction file (CSV/Parquet)')
    parser.add_argument('model2_file', type=Path, help='Second model prediction file (CSV/Parquet)')
    
    # Model information
    parser.add_argument('--model1-name', default='Model_1', help='First model name')
    parser.add_argument('--model2-name', default='Model_2', help='Second model name')
    parser.add_argument('--model1-type', choices=[t.value for t in ModelType], default=ModelType.OTHER.value)
    parser.add_argument('--model2-type', choices=[t.value for t in ModelType], default=ModelType.OTHER.value)
    
    # Add common arguments
    add_common_arguments(parser)


def add_multi_arguments(parser):
    """Add arguments for multi-model file comparison."""
    
    # Required arguments
    parser.add_argument('input_file', type=Path, help='Multi-model prediction file (CSV/Parquet)')
    parser.add_argument('model1_name', help='First model name in the file')
    parser.add_argument('model2_name', help='Second model name in the file')
    
    # Model types
    parser.add_argument('--model1-type', choices=[t.value for t in ModelType], default=ModelType.OTHER.value)
    parser.add_argument('--model2-type', choices=[t.value for t in ModelType], default=ModelType.OTHER.value)
    
    # Add common arguments
    add_common_arguments(parser)


def add_common_arguments(parser):
    """Add common arguments for both comparison modes."""
    
    # Comparison metadata
    parser.add_argument('--purpose', choices=[p.value for p in ComparisonPurpose], 
                       default=ComparisonPurpose.MODEL_SELECTION.value, help='Purpose of comparison')
    parser.add_argument('--analyst', help='Analyst name')
    parser.add_argument('--notes', help='Comparison notes')
    
    # Output
    parser.add_argument('--output', '-o', type=Path, default=Path('comparison_results'),
                       help='Output directory (default: comparison_results)')
    
    # Evaluation parameters
    parser.add_argument('--thresholds', default='0.10,0.15,0.20,0.40,0.60,0.80',
                       help='Comma-separated thresholds (default: 0.10,0.15,0.20,0.40,0.60,0.80)')
    parser.add_argument('--sensitivity-target', type=float, default=0.95,
                       help='Target sensitivity (default: 0.95)')
    parser.add_argument('--bins', type=int, default=10,
                       help='Calibration bins (default: 10)')
    parser.add_argument('--dca-max', type=float, default=1.0,
                       help='Decision curve max threshold (default: 1.0)')
    parser.add_argument('--hosmer-lemeshow', action='store_true',
                       help='Perform Hosmer-Lemeshow test')
    parser.add_argument('--no-plots', action='store_true',
                       help='Skip plot generation')
    
    # Statistical testing options
    parser.add_argument('--no-statistical-tests', action='store_true',
                       help='Skip statistical significance tests')
    parser.add_argument('--bootstrap-samples', type=int, default=1000,
                       help='Number of bootstrap samples (default: 1000)')
    
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Verbose output')


def run_dual_comparison(args):
    """Run dual file comparison."""
    
    setup_logging(args.verbose)
    
    print("🔄 EvaKit - Model Comparison (Dual Files)")
    print("=" * 50)
    print(f"📊 Model 1: {args.model1_name} ({args.model1_file})")
    print(f"📊 Model 2: {args.model2_name} ({args.model2_file})")
    print(f"📂 Output: {args.output}")
    print()
    
    # Validate files
    for file_path, name in [(args.model1_file, args.model1_name), (args.model2_file, args.model2_name)]:
        if not file_path.exists():
            print(f"❌ Error: File not found: {file_path}")
            sys.exit(1)
    
    try:
        # Parse configuration
        config = create_config(args)
        
        # Create metadata
        model1_metadata = ModelMetadata(
            name=args.model1_name,
            model_type=ModelType(args.model1_type),
            evaluation_date=datetime.now()
        )
        
        model2_metadata = ModelMetadata(
            name=args.model2_name,
            model_type=ModelType(args.model2_type),
            evaluation_date=datetime.now()
        )
        
        comparison_metadata = ComparisonMetadata(
            model1_name=args.model1_name,
            model2_name=args.model2_name,
            comparison_type=ComparisonType.DUAL_FILE,
            comparison_purpose=ComparisonPurpose(args.purpose),
            analyst_name=args.analyst,
            notes=args.notes
        )
        
        # Run comparison
        print("🔬 Running comparison...")
        enable_stats = not args.no_statistical_tests
        pipeline = ComparisonPipeline(config, enable_statistical_tests=enable_stats)
        
        results = pipeline.run_dual_file_comparison(
            model1_file=args.model1_file,
            model1_metadata=model1_metadata,
            model2_file=args.model2_file,
            model2_metadata=model2_metadata,
            output_dir=args.output,
            comparison_metadata=comparison_metadata
        )
        
        print("✅ Comparison completed successfully!")
        print(f"📁 Results saved to: {args.output}")
        
        # Display summary
        display_summary(results)
        
    except Exception as e:
        print(f"❌ Error: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


def run_multi_comparison(args):
    """Run multi-model file comparison."""
    
    setup_logging(args.verbose)
    
    print("🔄 EvaKit - Model Comparison (Multi-Model File)")
    print("=" * 50)
    print(f"📁 Input: {args.input_file}")
    print(f"📊 Comparing: {args.model1_name} vs {args.model2_name}")
    print(f"📂 Output: {args.output}")
    print()
    
    # Validate file
    if not args.input_file.exists():
        print(f"❌ Error: File not found: {args.input_file}")
        sys.exit(1)
    
    try:
        # Parse configuration
        config = create_config(args)
        
        # Create metadata
        model1_metadata = ModelMetadata(
            name=args.model1_name,
            model_type=ModelType(args.model1_type),
            evaluation_date=datetime.now()
        )
        
        model2_metadata = ModelMetadata(
            name=args.model2_name,
            model_type=ModelType(args.model2_type),
            evaluation_date=datetime.now()
        )
        
        comparison_metadata = ComparisonMetadata(
            model1_name=args.model1_name,
            model2_name=args.model2_name,
            comparison_type=ComparisonType.MULTI_MODEL,
            comparison_purpose=ComparisonPurpose(args.purpose),
            analyst_name=args.analyst,
            notes=args.notes
        )
        
        # Run comparison
        print("🔬 Running comparison...")
        enable_stats = not args.no_statistical_tests
        pipeline = ComparisonPipeline(config, enable_statistical_tests=enable_stats)
        
        results = pipeline.run_multi_model_comparison(
            multi_model_file=args.input_file,
            model1_name=args.model1_name,
            model1_metadata=model1_metadata,
            model2_name=args.model2_name,
            model2_metadata=model2_metadata,
            output_dir=args.output,
            comparison_metadata=comparison_metadata
        )
        
        print("✅ Comparison completed successfully!")
        print(f"📁 Results saved to: {args.output}")
        
        # Display summary
        display_summary(results)
        
    except Exception as e:
        print(f"❌ Error: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


def create_config(args):
    """Create evaluation configuration from arguments."""
    
    # Parse thresholds
    try:
        thresholds = [float(t.strip()) for t in args.thresholds.split(',') if t.strip()]
    except ValueError:
        print("❌ Error: Invalid threshold format. Use comma-separated numbers.")
        sys.exit(1)
    
    return EvalConfig(
        thresholds=thresholds,
        sensitivity_target=args.sensitivity_target,
        dca_max_threshold=args.dca_max,
        n_bins=args.bins,
        hosmer_lemeshow_test=args.hosmer_lemeshow,
        output_dir=args.output,
        verbose=args.verbose,
        generate_plots=not args.no_plots,
    )


def setup_logging(verbose):
    """Setup logging configuration."""
    
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )


def display_summary(results):
    """Display comparison results summary."""
    
    print("\n🏆 COMPARISON SUMMARY")
    print("=" * 50)
    
    # Winner
    summary = results.comparison_summary
    print(f"🥇 Recommended Model: {summary.recommended_model}")
    print(f"🎯 Confidence: {summary.recommendation_confidence}")
    print(f"💡 Clinical Recommendation:")
    print(f"   {summary.clinical_recommendation}")
    
    # Performance differences
    print(f"\n📊 PERFORMANCE DIFFERENCES")
    print("-" * 50)
    
    for metric_key, diff in results.performance_differences.items():
        winner = "Model 2" if diff.model2_is_better else "Model 1" if diff.absolute_difference < 0 else "Similar"
        print(f"{diff.metric_name:20} | M1: {diff.model1_value:.3f} | M2: {diff.model2_value:.3f} | Diff: {diff.absolute_difference:+.3f} | Winner: {winner}")
    
    # Key points
    if summary.key_advantages:
        print(f"\n✅ KEY ADVANTAGES:")
        for advantage in summary.key_advantages:
            print(f"   • {advantage}")
    
    if summary.key_concerns:
        print(f"\n⚠️  KEY CONCERNS:")
        for concern in summary.key_concerns:
            print(f"   • {concern}")
    
    # Display statistical test results if available
    if results.statistical_tests:
        print(f"\n🧪 STATISTICAL SIGNIFICANCE TESTS")
        print("-" * 50)
        for test_name, test_result in results.statistical_tests.items():
            significance = "✅ Significant" if test_result.is_significant else "❌ Not significant"
            p_val_str = f"p={test_result.p_value:.4f}" if test_result.p_value is not None else "p=N/A"
            print(f"{test_result.test_name:30} | {p_val_str:10} | {significance}")
            if test_result.interpretation:
                print(f"   → {test_result.interpretation}")
    
    print(f"\n📁 Full results available in: {results.comparison_metadata.comparison_date.strftime('%Y-%m-%d %H:%M')}")


if __name__ == '__main__':
    main()
