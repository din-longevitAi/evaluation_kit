#!/usr/bin/env python3
"""Simple CLI for EvaKit without complex dependencies."""

import argparse
import sys
from pathlib import Path
from datetime import datetime

import pandas as pd

from comparison_pipeline import ComparisonPipeline
from config import EvalConfig, ModelMetadata, ModelType, ComparisonMetadata, ComparisonType, ComparisonPurpose
from evaluation_pipeline import EvaluationPipeline


def main():
    """Simple command-line interface for EvaKit."""
    
    parser = argparse.ArgumentParser(
        description="🔬 EvaKit - Universal Model Evaluation Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single model evaluation
  python simple_cli.py evaluate data.csv --model-name "CVD_Model_v2" --output results/
  python simple_cli.py evaluate data.csv --model-type logistic_regression --features "age,gender,bmi"
  
  # Model comparison (dual files)
  python simple_cli.py compare-dual model1.csv model2.csv --output comparison_results/
  python simple_cli.py compare-dual model1.csv model2.csv --model1-name "RF" --model2-name "XGB"
  
  # Model comparison (multi-model file)
  python simple_cli.py compare-multi models.csv model_a model_b --output comparison_results/
        """
    )
    
    # Create subparsers
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Single evaluation subcommand
    eval_parser = subparsers.add_parser(
        'evaluate', 
        help='Evaluate a single model',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    # Add evaluation arguments
    add_evaluation_arguments(eval_parser)
    
    # Dual file comparison subcommand
    dual_parser = subparsers.add_parser(
        'compare-dual',
        help='Compare two models using separate files',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    # Add dual comparison arguments
    add_dual_comparison_arguments(dual_parser)
    
    # Multi-model comparison subcommand
    multi_parser = subparsers.add_parser(
        'compare-multi',
        help='Compare two models from a single multi-model file',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    # Add multi-model comparison arguments
    add_multi_comparison_arguments(multi_parser)
    
    args = parser.parse_args()
    
    # Handle subcommands
    if args.command == 'evaluate':
        run_single_evaluation(args)
    elif args.command == 'compare-dual':
        run_dual_comparison(args)
    elif args.command == 'compare-multi':
        run_multi_comparison(args)
    else:
        parser.print_help()
        sys.exit(1)


def add_evaluation_arguments(parser):
    """Add arguments for single model evaluation."""
    
    # Required arguments
    parser.add_argument(
        'input_file',
        type=Path,
        help='Input CSV or Parquet file with predicted and actual columns'
    )
    
    # Column mapping
    parser.add_argument('--predicted-col', default='predicted', help='Name of the predicted probability column in the CSV')
    parser.add_argument('--actual-col', default='actual', help='Name of the ground-truth column (0/1) in the CSV')
    parser.add_argument('--id-col', help='Optional ID column name to use as unique identifier')

    # Model information
    parser.add_argument(
        '--model-name', '-n',
        default='Unnamed_Model',
        help='Model name (default: Unnamed_Model)'
    )
    
    parser.add_argument(
        '--model-type', '-t',
        choices=[t.value for t in ModelType],
        default=ModelType.OTHER.value,
        help='Type of machine learning model'
    )
    
    parser.add_argument(
        '--features', '-f',
        help='Comma-separated list of model features'
    )
    
    parser.add_argument(
        '--training-dataset',
        help='Description of training dataset'
    )
    
    parser.add_argument(
        '--model-version',
        help='Model version identifier'
    )
    
    parser.add_argument(
        '--notes',
        help='Additional model notes'
    )
    
    # Evaluation parameters
    parser.add_argument(
        '--output', '-o',
        type=Path,
        default=Path('evaluation_results'),
        help='Output directory for results (default: evaluation_results)'
    )
    
    parser.add_argument(
        '--thresholds',
        default='0.10,0.15,0.20,0.40,0.60,0.80',
        help='Comma-separated thresholds to evaluate (default: 0.10,0.15,0.20,0.40,0.60,0.80)'
    )
    
    parser.add_argument(
        '--sensitivity-target',
        type=float,
        default=0.95,
        help='Target sensitivity for threshold selection (default: 0.95)'
    )
    
    parser.add_argument(
        '--bins',
        type=int,
        default=10,
        help='Number of bins for calibration analysis (default: 10)'
    )
    
    parser.add_argument(
        '--dca-max',
        type=float,
        default=1.0,
        help='Maximum threshold for decision curve analysis (default: 1.00)'
    )
    
    parser.add_argument(
        '--hosmer-lemeshow',
        action='store_true',
        help='Perform Hosmer-Lemeshow test'
    )
    
    parser.add_argument(
        '--no-csv',
        action='store_true',
        help='Skip CSV output files'
    )
    
    parser.add_argument(
        '--no-json',
        action='store_true',
        help='Skip JSON output files'
    )
    
    parser.add_argument(
        '--no-plots',
        action='store_true',
        help='Skip Plotly figure generation'
    )
    
    parser.add_argument(
        '--no-report',
        action='store_true',
        help='Skip generating the final HTML report'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Verbose output'
    )
    
    parser.add_argument(
        '--calibration-tests',
        nargs='*',
        choices=[
            'ece', 'mce', 'brier_decomposition', 'spiegelhalter', 'cox', 'ici',
            'risk_stratified', 'calibration_belt', 'bootstrap_cis', 'recalibration',
            'subgroup', 'net_benefit_calibration', 'cross_validated', 'all'
        ],
        help='Optional calibration tests to run (space-separated). Use "all" to enable all.'
    )
    parser.add_argument('--n-bootstraps', type=int, default=1000, help='Number of bootstrap samples')
    parser.add_argument('--bootstrap-ci', type=float, default=0.95, help='Bootstrap confidence level')
    parser.add_argument('--bootstrap-seed', type=int, default=42, help='Bootstrap random seed')
    
    args = parser.parse_args()
    
    # Set up logging
    import logging
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    print("🔬 EvaKit - Universal Model Evaluation Pipeline")
    print("=" * 50)
    print(f"📊 Model: {args.model_name}")
    print(f"📁 Input: {args.input_file}")
    print(f"📂 Output: {args.output}")
    print()
    
    try:
        # Load data
        print("📥 Loading data...")
        if args.input_file.suffix.lower() == '.parquet':
            df = pd.read_parquet(args.input_file)
        elif args.input_file.suffix.lower() == '.csv':
            df = pd.read_csv(args.input_file)
        else:
            print("❌ Error: Unsupported file format. Use CSV or Parquet.")
            sys.exit(1)
        
        print(f"✅ Loaded {len(df):,} rows")

        # Column mapping and auto-detection for 2- or 3-column CSVs
        original_columns = df.columns.tolist()
        col_rename = {}
        # Explicit mapping first
        if args.predicted_col in df.columns and args.predicted_col != 'predicted':
            col_rename[args.predicted_col] = 'predicted'
        if args.actual_col in df.columns and args.actual_col != 'actual':
            col_rename[args.actual_col] = 'actual'
        if args.id_col and args.id_col in df.columns and args.id_col != 'id':
            col_rename[args.id_col] = 'id'
        if col_rename:
            df = df.rename(columns=col_rename)

        # If required columns still missing, attempt auto-detection for simple 2-3 column cases
        missing = set(['predicted', 'actual']) - set(df.columns)
        if missing:
            num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
            # Guess 'actual' as binary-like column
            if 'actual' in missing:
                candidate = None
                for c in num_cols:
                    vals = df[c].dropna().unique()
                    if len(vals) > 0 and set(pd.Series(vals).astype(float)).issubset({0.0, 1.0}):
                        candidate = c
                        break
                if candidate:
                    df = df.rename(columns={candidate: 'actual'})
                    missing.discard('actual')
            # Guess 'predicted' as continuous probability-like column in [0,1]
            if 'predicted' in missing:
                for c in num_cols:
                    if c == 'actual':
                        continue
                    s = pd.to_numeric(df[c], errors='coerce')
                    s = s.dropna()
                    if len(s) == 0:
                        continue
                    # avoid purely binary
                    if s.nunique() <= 2 and set(s.unique()).issubset({0.0, 1.0}):
                        continue
                    if (s.between(0.0, 1.0)).mean() > 0.99:
                        df = df.rename(columns={c: 'predicted'})
                        missing.discard('predicted')
                        break
        # Coerce types
        if 'actual' in df.columns:
            df['actual'] = pd.to_numeric(df['actual'], errors='coerce')
        if 'predicted' in df.columns:
            df['predicted'] = pd.to_numeric(df['predicted'], errors='coerce')

        # Final check
        missing_final = set(['predicted', 'actual']) - set(df.columns)
        if missing_final:
            print(f"❌ Error: Could not find required columns after mapping: {sorted(missing_final)}. "
                  f"Available columns: {original_columns}")
            sys.exit(1)

        # Informative printout
        print(f"🧭 Using columns -> actual: 'actual', predicted: 'predicted'" +
              (f", id: 'id'" if 'id' in df.columns else ""))

        
        # Parse configuration
        try:
            thresholds = [float(t.strip()) for t in args.thresholds.split(',') if t.strip()]
        except ValueError:
            print("❌ Error: Invalid threshold format. Use comma-separated numbers.")
            sys.exit(1)
        
        features = None
        if args.features:
            features = [f.strip() for f in args.features.split(',') if f.strip()]
        
        # Create metadata
        metadata = ModelMetadata(
            name=args.model_name,
            model_type=ModelType(args.model_type),
            features=features,
            training_dataset=args.training_dataset,
            version=args.model_version,
            notes=args.notes,
            evaluation_date=datetime.now(),
        )
        
        # Create configuration
        cal_tests = None
        if args.calibration_tests:
            flags = set(args.calibration_tests)
            enable_all = 'all' in flags
            from config import CalibrationTestConfig
            cal_tests = CalibrationTestConfig(
                ece=enable_all or ('ece' in flags),
                mce=enable_all or ('mce' in flags),
                brier_decomposition=enable_all or ('brier_decomposition' in flags),
                spiegelhalter=enable_all or ('spiegelhalter' in flags),
                cox_calibration=enable_all or ('cox' in flags),
                ici=enable_all or ('ici' in flags),
                risk_stratified=enable_all or ('risk_stratified' in flags),
                calibration_belt=enable_all or ('calibration_belt' in flags),
                bootstrap_cis=enable_all or ('bootstrap_cis' in flags),
                recalibration_assessment=enable_all or ('recalibration' in flags),
                subgroup_calibration=enable_all or ('subgroup' in flags),
                net_benefit_calibration=enable_all or ('net_benefit_calibration' in flags),
                cross_validated_calibration=enable_all or ('cross_validated' in flags),
                n_bootstraps=args.n_bootstraps,
                bootstrap_confidence=args.bootstrap_ci,
                bootstrap_seed=args.bootstrap_seed,
            )

        config = EvalConfig(
            thresholds=thresholds,
            sensitivity_target=args.sensitivity_target,
            dca_max_threshold=args.dca_max,
            n_bins=args.bins,
            hosmer_lemeshow_test=args.hosmer_lemeshow,
            output_dir=args.output,
            verbose=args.verbose,
            generate_plots=not args.no_plots,
            generate_report=not args.no_report,
            calibration_tests=cal_tests,
        )
        
        # Run evaluation
        print("🔬 Running evaluation...")
        pipeline = EvaluationPipeline(config)
        results = pipeline.run_complete_evaluation(df, metadata)
        
        # Save results
        print("💾 Saving results...")
        pipeline.save_results(
            results, 
            args.output,
            save_csv=not args.no_csv,
            save_json=not args.no_json
        )
        
        # Print summary
        pipeline.print_summary(results)
        
        print(f"\n✅ Evaluation completed successfully!")
        print(f"📁 Results saved to: {args.output}")
        
        # List output files
        output_files = list(args.output.glob('*'))
        if output_files:
            print(f"\n📄 Output files:")
            for file in sorted(output_files):
                print(f"  • {file.name}")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
