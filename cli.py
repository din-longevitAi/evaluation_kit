"""Command Line Interface for EvaKit - Universal Model Evaluation Pipeline.

This CLI provides a secure, local interface for comprehensive model evaluation
with support for binary and continuous predictions, multi-model comparison,
and comprehensive reporting.
"""

import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import pandas as pd
import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from calibration import CalibrationAnalyzer
from comparison_pipeline import ComparisonPipeline
from config import EvalConfig, ModelMetadata, ModelType, ComparisonMetadata, ComparisonType, ComparisonPurpose
from Discrimination import DiscriminationAnalyzer
from validators import DataValidator

# Set up rich console for beautiful output
console = Console()
app = typer.Typer(
    name="evakit",
    help="🔬 EvaKit - Universal Model Evaluation Pipeline",
    no_args_is_help=True,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@app.command()
def evaluate(
    input_file: Path = typer.Argument(..., help="Input CSV or Parquet file with predictions"),
    output_dir: Path = typer.Option(
        Path("evaluation_results"), "--output-dir", "-o", help="Output directory for results"
    ),
    model_name: str = typer.Option("Unnamed_Model", "--model-name", "-n", help="Model name"),
    model_type: ModelType = typer.Option(
        ModelType.OTHER, "--model-type", "-t", help="Type of machine learning model"
    ),
    features: Optional[str] = typer.Option(
        None, "--features", "-f", help="Comma-separated list of model features"
    ),
    training_dataset: Optional[str] = typer.Option(
        None, "--training-dataset", help="Description of training dataset"
    ),
    model_version: Optional[str] = typer.Option(
        None, "--model-version", help="Model version identifier"
    ),
    notes: Optional[str] = typer.Option(None, "--notes", help="Additional model notes"),
    thresholds: str = typer.Option(
        "0.05,0.075,0.10,0.15,0.20", "--thresholds", help="Comma-separated thresholds"
    ),
    sensitivity_target: float = typer.Option(
        0.95, "--sensitivity-target", help="Target sensitivity for threshold selection"
    ),
    n_bins: int = typer.Option(
        10, "--bins", help="Number of bins for calibration analysis"
    ),
    dca_max_threshold: float = typer.Option(
        0.30, "--dca-max", help="Maximum threshold for decision curve analysis"
    ),
    hosmer_lemeshow: bool = typer.Option(
        False, "--hosmer-lemeshow", help="Perform Hosmer-Lemeshow test"
    ),
    bootstrap: bool = typer.Option(
        False, "--bootstrap", help="Calculate bootstrap confidence intervals"
    ),
    save_png: bool = typer.Option(
        True, "--save-png/--no-png", help="Save plots as PNG files"
    ),
    verbose: bool = typer.Option(
        False, "--verbose", "-v", help="Verbose output"
    ),
) -> None:
    """🚀 Run comprehensive model evaluation."""
    
    if verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    console.print(f"\n🔬 [bold blue]EvaKit - Universal Model Evaluation Pipeline[/bold blue]")
    console.print(f"📊 Evaluating model: [bold]{model_name}[/bold]")
    console.print(f"📁 Input file: {input_file}")
    console.print(f"📂 Output directory: {output_dir}\n")
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Loading data...", total=None)
        
        try:
            if input_file.suffix.lower() == '.parquet':
                df = pd.read_parquet(input_file)
            elif input_file.suffix.lower() == '.csv':
                df = pd.read_csv(input_file)
            else:
                console.print("❌ [red]Error: Unsupported file format. Use CSV or Parquet.[/red]")
                raise typer.Exit(1)
            
            progress.update(task, description=f"Loaded {len(df):,} rows")
        except Exception as e:
            console.print(f"❌ [red]Error loading file: {e}[/red]")
            raise typer.Exit(1)
    
    # Validate data
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Validating data...", total=None)
        
        validator = DataValidator(add_id_if_missing=True)
        processed_df, validation_result = validator.validate(df)
        
        if not validation_result.is_valid:
            console.print("❌ [red]Data validation failed:[/red]")
            for error in validation_result.errors:
                console.print(f"  • {error}")
            raise typer.Exit(1)
        
        progress.update(task, description="Data validation passed")
    
    # Display data summary
    console.print("\n📊 [bold]Data Summary[/bold]")
    summary_table = Table(show_header=True, header_style="bold magenta")
    summary_table.add_column("Metric")
    summary_table.add_column("Value")
    
    summary_table.add_row("Total Samples", f"{validation_result.n_samples:,}")
    summary_table.add_row("Events", f"{validation_result.n_events:,}")
    summary_table.add_row("Prevalence", f"{validation_result.prevalence:.1%}")
    summary_table.add_row("Prediction Type", validation_result.prediction_type.value.title())
    
    if validation_result.has_model_column:
        summary_table.add_row("Models", f"{len(validation_result.unique_models)} ({', '.join(validation_result.unique_models)})")
    
    console.print(summary_table)
    
    # Show warnings if any
    if validation_result.warnings:
        console.print("\n⚠️  [yellow]Warnings:[/yellow]")
        for warning in validation_result.warnings:
            console.print(f"  • {warning}")
    
    # Create model metadata
    feature_list = None
    if features:
        feature_list = [f.strip() for f in features.split(',') if f.strip()]
    
    metadata = ModelMetadata(
        name=model_name,
        model_type=model_type,
        features=feature_list,
        training_dataset=training_dataset,
        version=model_version,
        notes=notes,
        evaluation_date=datetime.now(),
    )
    
    # Parse thresholds
    try:
        threshold_list = [float(t.strip()) for t in thresholds.split(',') if t.strip()]
    except ValueError:
        console.print("❌ [red]Error: Invalid threshold format. Use comma-separated numbers.[/red]")
        raise typer.Exit(1)
    
    # Create evaluation configuration
    config = EvalConfig(
        thresholds=threshold_list,
        sensitivity_target=sensitivity_target,
        dca_max_threshold=dca_max_threshold,
        n_bins=n_bins,
        hosmer_lemeshow_test=hosmer_lemeshow,
        bootstrap_enabled=bootstrap,
        save_plots_as_png=save_png,
        verbose=verbose,
        output_dir=output_dir,
    )
    
    # Run evaluation
    console.print(f"\n🔬 [bold]Starting Evaluation[/bold]")
    
    try:
        results = run_evaluation_pipeline(
            processed_df, metadata, config, validation_result
        )
        
        # Save results
        save_evaluation_results(results, config, output_dir)
        
        console.print(f"\n✅ [bold green]Evaluation completed successfully![/bold green]")
        console.print(f"📁 Results saved to: {output_dir}")
        
        # Display key metrics
        display_summary_metrics(results)
        
    except Exception as e:
        console.print(f"\n❌ [red]Evaluation failed: {e}[/red]")
        if verbose:
            import traceback
            console.print(traceback.format_exc())
        raise typer.Exit(1)


def run_evaluation_pipeline(df, metadata, config, validation_result):
    """Run the complete evaluation pipeline."""
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        
        # Extract data
        y_true = df['actual'].values
        y_pred = df['predicted'].values
        
        # Discrimination analysis
        task = progress.add_task("Running discrimination analysis...", total=None)
        disc_analyzer = DiscriminationAnalyzer()
        discrimination_results, threshold_metrics, sensitivity_threshold = disc_analyzer.analyze(
            y_true, y_pred, validation_result.prediction_type, config.thresholds, config.sensitivity_target
        )
        progress.update(task, description="Discrimination analysis completed")
        
        # Calibration analysis
        task = progress.add_task("Running calibration analysis...", total=None)
        cal_analyzer = CalibrationAnalyzer(n_bins=config.n_bins)
        calibration_results = cal_analyzer.analyze(
            y_true, y_pred, validation_result.prediction_type, config.hosmer_lemeshow_test
        )
        progress.update(task, description="Calibration analysis completed")
        
        # Package results
        results = {
            'metadata': metadata,
            'validation': validation_result,
            'discrimination': discrimination_results,
            'calibration': calibration_results,
            'threshold_metrics': threshold_metrics,
            'sensitivity_threshold': sensitivity_threshold,
            'config': config,
        }
        
        return results


def save_evaluation_results(results, config, output_dir):
    """Save evaluation results in multiple formats."""
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        
        task = progress.add_task("Saving results...", total=None)
        
        # 1. Summary JSON
        summary = {
            'model_name': results['metadata'].name,
            'evaluation_date': results['metadata'].evaluation_date.isoformat(),
            'n_samples': results['validation'].n_samples,
            'n_events': results['validation'].n_events,
            'prevalence': results['validation'].prevalence,
            'prediction_type': results['validation'].prediction_type.value,
            'roc_auc': results['discrimination'].roc_auc,
            'pr_auc': results['discrimination'].pr_auc,
            'brier_score': results['calibration'].brier_score,
            'brier_baseline': results['calibration'].brier_baseline,
            'calibration_intercept': results['calibration'].calibration_intercept,
            'calibration_slope': results['calibration'].calibration_slope,
            'sensitivity_threshold': results['sensitivity_threshold'],
        }
        
        with open(output_dir / 'metrics_summary.json', 'w') as f:
            json.dump(summary, f, indent=2)
        
        # 2. Threshold metrics CSV
        threshold_df = pd.DataFrame([tm.dict() for tm in results['threshold_metrics']])
        
        # Add sensitivity threshold metrics if available
        if results['sensitivity_threshold'] is not None:
            # Calculate metrics at sensitivity threshold
            sens_analyzer = DiscriminationAnalyzer()
            sens_metrics = sens_analyzer._calculate_threshold_metrics(
                results['validation'].n_events, 
                results['validation'].n_samples - results['validation'].n_events,
                [results['sensitivity_threshold']],
                results['validation'].prediction_type
            )
            sens_row = sens_metrics[0].dict()
            sens_row['threshold'] = f"SENS{int(config.sensitivity_target*100)}"
            threshold_df = pd.concat([threshold_df, pd.DataFrame([sens_row])], ignore_index=True)
        
        threshold_df.to_csv(output_dir / 'threshold_table.csv', index=False)
        
        # 3. Calibration deciles CSV
        cal_df = pd.DataFrame(results['calibration'].deciles)
        cal_df.to_csv(output_dir / 'calibration_deciles.csv', index=False)
        
        # 4. Model metadata JSON
        metadata_dict = results['metadata'].dict()
        metadata_dict['evaluation_date'] = metadata_dict['evaluation_date'].isoformat()
        
        with open(output_dir / 'model_metadata.json', 'w') as f:
            json.dump(metadata_dict, f, indent=2)
        
        progress.update(task, description="Results saved successfully")


def display_summary_metrics(results):
    """Display key evaluation metrics in a nice table."""
    
    console.print(f"\n🎯 [bold]Key Metrics Summary[/bold]")
    
    metrics_table = Table(show_header=True, header_style="bold magenta")
    metrics_table.add_column("Metric")
    metrics_table.add_column("Value")
    metrics_table.add_column("Interpretation")
    
    # Discrimination metrics
    roc_auc = results['discrimination'].roc_auc
    pr_auc = results['discrimination'].pr_auc
    
    if roc_auc >= 0.8:
        roc_interp = "Excellent"
    elif roc_auc >= 0.7:
        roc_interp = "Good"
    elif roc_auc >= 0.6:
        roc_interp = "Fair"
    else:
        roc_interp = "Poor"
    
    metrics_table.add_row("ROC AUC", f"{roc_auc:.3f}", roc_interp)
    
    baseline = results['validation'].prevalence
    pr_vs_baseline = pr_auc / baseline if baseline > 0 else 0
    metrics_table.add_row("PR AUC", f"{pr_auc:.3f}", f"{pr_vs_baseline:.1f}× baseline")
    
    # Calibration metrics
    brier = results['calibration'].brier_score
    brier_baseline = results['calibration'].brier_baseline
    brier_skill = 1 - (brier / brier_baseline) if brier_baseline > 0 else 0
    
    metrics_table.add_row("Brier Score", f"{brier:.4f}", f"Skill: {brier_skill:.3f}")
    
    intercept = results['calibration'].calibration_intercept
    slope = results['calibration'].calibration_slope
    
    if abs(intercept) < 0.05:
        cal_interp = "Well calibrated"
    elif intercept > 0:
        cal_interp = "Over-predicts"
    else:
        cal_interp = "Under-predicts"
    
    metrics_table.add_row("Calibration", f"Int: {intercept:.3f}, Slope: {slope:.3f}", cal_interp)
    
    # Sensitivity threshold
    if results['sensitivity_threshold'] is not None:
        sens_thresh = results['sensitivity_threshold']
        metrics_table.add_row(
            "Sensitivity Threshold", 
            f"{sens_thresh:.3f}", 
            f"Achieves {results['config'].sensitivity_target:.0%} sensitivity"
        )
    
    console.print(metrics_table)


@app.command()
def generate_sample(
    output_file: Path = typer.Argument(..., help="Output file path for sample data"),
    n_samples: int = typer.Option(10000, "--samples", "-n", help="Number of samples"),
    prevalence: float = typer.Option(0.1, "--prevalence", "-p", help="Event rate (0-1)"),
    auc_target: float = typer.Option(0.75, "--auc", "-a", help="Target AUC"),
    binary_predictions: bool = typer.Option(
        False, "--binary", help="Generate binary predictions instead of probabilities"
    ),
    include_models: bool = typer.Option(
        False, "--multi-model", help="Include model_name column for comparison"
    ),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
) -> None:
    """🎲 Generate synthetic sample data for testing."""
    
    console.print(f"\n🎲 [bold]Generating Sample Data[/bold]")
    console.print(f"📊 Samples: {n_samples:,}")
    console.print(f"📈 Prevalence: {prevalence:.1%}")
    
    # Import here to avoid circular imports
    from scripts.generate_sample_data import generate_realistic_sample_data, generate_binary_predictions_data
    
    try:
        if binary_predictions:
            df = generate_binary_predictions_data(
                n_samples=n_samples,
                random_seed=seed,
                output_path=str(output_file)
            )
        else:
            df = generate_realistic_sample_data(
                n_samples=n_samples,
                prevalence=prevalence,
                auc_target=auc_target,
                random_seed=seed,
                include_model_column=include_models,
                output_path=str(output_file)
            )
        
        console.print(f"\n✅ [bold green]Sample data generated successfully![/bold green]")
        console.print(f"📁 Saved to: {output_file}")
        
    except Exception as e:
        console.print(f"❌ [red]Error generating sample data: {e}[/red]")
        raise typer.Exit(1)


@app.command()
def validate(
    input_file: Path = typer.Argument(..., help="Input file to validate"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
) -> None:
    """✅ Validate input data without running evaluation."""
    
    if verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    console.print(f"\n✅ [bold]Data Validation[/bold]")
    console.print(f"📁 File: {input_file}")
    
    try:
        # Load data
        if input_file.suffix.lower() == '.parquet':
            df = pd.read_parquet(input_file)
        else:
            df = pd.read_csv(input_file)
        
        # Validate
        validator = DataValidator(add_id_if_missing=True)
        processed_df, validation_result = validator.validate(df)
        
        if validation_result.is_valid:
            console.print("\n✅ [bold green]Validation passed![/bold green]")
        else:
            console.print("\n❌ [bold red]Validation failed![/bold red]")
            for error in validation_result.errors:
                console.print(f"  • [red]{error}[/red]")
        
        if validation_result.warnings:
            console.print("\n⚠️  [yellow]Warnings:[/yellow]")
            for warning in validation_result.warnings:
                console.print(f"  • [yellow]{warning}[/yellow]")
        
        # Display summary
        console.print(f"\n📊 [bold]Summary[/bold]")
        console.print(f"  Samples: {validation_result.n_samples:,}")
        console.print(f"  Events: {validation_result.n_events:,} ({validation_result.prevalence:.1%})")
        console.print(f"  Type: {validation_result.prediction_type.value}")
        
        if validation_result.has_model_column:
            console.print(f"  Models: {len(validation_result.unique_models)} ({', '.join(validation_result.unique_models)})")
        
    except Exception as e:
        console.print(f"❌ [red]Error: {e}[/red]")
        raise typer.Exit(1)


@app.command("compare-dual")
def compare_dual_files(
    model1_file: Path = typer.Argument(..., help="First model's prediction CSV/Parquet file"),
    model2_file: Path = typer.Argument(..., help="Second model's prediction CSV/Parquet file"),
    output_dir: Path = typer.Option(
        Path("comparison_results"), "--output-dir", "-o", help="Output directory for comparison results"
    ),
    model1_name: str = typer.Option("Model_1", "--model1-name", help="First model name"),
    model1_type: ModelType = typer.Option(
        ModelType.OTHER, "--model1-type", help="First model type"
    ),
    model2_name: str = typer.Option("Model_2", "--model2-name", help="Second model name"),
    model2_type: ModelType = typer.Option(
        ModelType.OTHER, "--model2-type", help="Second model type"
    ),
    comparison_purpose: ComparisonPurpose = typer.Option(
        ComparisonPurpose.MODEL_SELECTION, "--purpose", help="Purpose of comparison"
    ),
    analyst_name: Optional[str] = typer.Option(None, "--analyst", help="Analyst name"),
    notes: Optional[str] = typer.Option(None, "--notes", help="Comparison notes"),
    thresholds: str = typer.Option(
        "0.05,0.075,0.10,0.15,0.20", "--thresholds", help="Comma-separated thresholds"
    ),
    sensitivity_target: float = typer.Option(
        0.95, "--sensitivity-target", help="Target sensitivity for threshold selection"
    ),
    n_bins: int = typer.Option(
        10, "--bins", help="Number of bins for calibration analysis"
    ),
    dca_max_threshold: float = typer.Option(
        0.30, "--dca-max", help="Maximum threshold for decision curve analysis"
    ),
    hosmer_lemeshow: bool = typer.Option(
        False, "--hosmer-lemeshow", help="Perform Hosmer-Lemeshow test"
    ),
    bootstrap: bool = typer.Option(
        False, "--bootstrap", help="Calculate bootstrap confidence intervals"
    ),
    save_png: bool = typer.Option(
        True, "--save-png/--no-png", help="Save plots as PNG files"
    ),
    verbose: bool = typer.Option(
        False, "--verbose", "-v", help="Verbose output"
    ),
) -> None:
    """🔄 Compare two models using separate prediction files."""
    
    if verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    console.print(f"\n🔄 [bold blue]EvaKit - Model Comparison (Dual Files)[/bold blue]")
    console.print(f"📊 Model 1: [bold]{model1_name}[/bold] ({model1_file})")
    console.print(f"📊 Model 2: [bold]{model2_name}[/bold] ({model2_file})")
    console.print(f"📂 Output directory: {output_dir}\n")
    
    # Validate files exist
    for file_path, model_name in [(model1_file, model1_name), (model2_file, model2_name)]:
        if not file_path.exists():
            console.print(f"❌ [red]Error: File not found: {file_path}[/red]")
            raise typer.Exit(1)
    
    # Parse thresholds
    try:
        threshold_list = [float(t.strip()) for t in thresholds.split(',') if t.strip()]
    except ValueError:
        console.print("❌ [red]Error: Invalid threshold format. Use comma-separated numbers.[/red]")
        raise typer.Exit(1)
    
    # Create configuration
    config = EvalConfig(
        thresholds=threshold_list,
        sensitivity_target=sensitivity_target,
        dca_max_threshold=dca_max_threshold,
        n_bins=n_bins,
        hosmer_lemeshow_test=hosmer_lemeshow,
        bootstrap_enabled=bootstrap,
        save_plots_as_png=save_png,
        verbose=verbose,
        output_dir=output_dir,
    )
    
    # Create model metadata
    model1_metadata = ModelMetadata(
        name=model1_name,
        model_type=model1_type,
        evaluation_date=datetime.now(),
    )
    
    model2_metadata = ModelMetadata(
        name=model2_name,
        model_type=model2_type,
        evaluation_date=datetime.now(),
    )
    
    # Create comparison metadata
    comparison_metadata = ComparisonMetadata(
        model1_name=model1_name,
        model2_name=model2_name,
        comparison_type=ComparisonType.DUAL_FILE,
        comparison_purpose=comparison_purpose,
        analyst_name=analyst_name,
        notes=notes
    )
    
    # Run comparison
    console.print(f"🔬 [bold]Starting Model Comparison[/bold]")
    
    try:
        pipeline = ComparisonPipeline(config)
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("Running comparison analysis...", total=None)
            
            results = pipeline.run_dual_file_comparison(
                model1_file=model1_file,
                model1_metadata=model1_metadata,
                model2_file=model2_file,
                model2_metadata=model2_metadata,
                output_dir=output_dir,
                comparison_metadata=comparison_metadata
            )
            
            progress.update(task, description="Comparison completed")
        
        console.print(f"\n✅ [bold green]Model comparison completed successfully![/bold green]")
        console.print(f"📁 Results saved to: {output_dir}")
        
        # Display comparison summary
        display_comparison_summary(results)
        
    except Exception as e:
        console.print(f"\n❌ [red]Comparison failed: {e}[/red]")
        if verbose:
            import traceback
            console.print(traceback.format_exc())
        raise typer.Exit(1)


@app.command("compare-multi")
def compare_multi_model(
    input_file: Path = typer.Argument(..., help="Multi-model prediction CSV/Parquet file"),
    model1_name: str = typer.Argument(..., help="First model name in the file"),
    model2_name: str = typer.Argument(..., help="Second model name in the file"),
    output_dir: Path = typer.Option(
        Path("comparison_results"), "--output-dir", "-o", help="Output directory for comparison results"
    ),
    model1_type: ModelType = typer.Option(
        ModelType.OTHER, "--model1-type", help="First model type"
    ),
    model2_type: ModelType = typer.Option(
        ModelType.OTHER, "--model2-type", help="Second model type"
    ),
    comparison_purpose: ComparisonPurpose = typer.Option(
        ComparisonPurpose.MODEL_SELECTION, "--purpose", help="Purpose of comparison"
    ),
    analyst_name: Optional[str] = typer.Option(None, "--analyst", help="Analyst name"),
    notes: Optional[str] = typer.Option(None, "--notes", help="Comparison notes"),
    thresholds: str = typer.Option(
        "0.05,0.075,0.10,0.15,0.20", "--thresholds", help="Comma-separated thresholds"
    ),
    sensitivity_target: float = typer.Option(
        0.95, "--sensitivity-target", help="Target sensitivity for threshold selection"
    ),
    n_bins: int = typer.Option(
        10, "--bins", help="Number of bins for calibration analysis"
    ),
    dca_max_threshold: float = typer.Option(
        0.30, "--dca-max", help="Maximum threshold for decision curve analysis"
    ),
    hosmer_lemeshow: bool = typer.Option(
        False, "--hosmer-lemeshow", help="Perform Hosmer-Lemeshow test"
    ),
    bootstrap: bool = typer.Option(
        False, "--bootstrap", help="Calculate bootstrap confidence intervals"
    ),
    save_png: bool = typer.Option(
        True, "--save-png/--no-png", help="Save plots as PNG files"
    ),
    verbose: bool = typer.Option(
        False, "--verbose", "-v", help="Verbose output"
    ),
) -> None:
    """🔄 Compare two models from a single multi-model file."""
    
    if verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    console.print(f"\n🔄 [bold blue]EvaKit - Model Comparison (Multi-Model File)[/bold blue]")
    console.print(f"📁 Input file: {input_file}")
    console.print(f"📊 Comparing: [bold]{model1_name}[/bold] vs [bold]{model2_name}[/bold]")
    console.print(f"📂 Output directory: {output_dir}\n")
    
    # Validate file exists
    if not input_file.exists():
        console.print(f"❌ [red]Error: File not found: {input_file}[/red]")
        raise typer.Exit(1)
    
    # Parse thresholds
    try:
        threshold_list = [float(t.strip()) for t in thresholds.split(',') if t.strip()]
    except ValueError:
        console.print("❌ [red]Error: Invalid threshold format. Use comma-separated numbers.[/red]")
        raise typer.Exit(1)
    
    # Create configuration
    config = EvalConfig(
        thresholds=threshold_list,
        sensitivity_target=sensitivity_target,
        dca_max_threshold=dca_max_threshold,
        n_bins=n_bins,
        hosmer_lemeshow_test=hosmer_lemeshow,
        bootstrap_enabled=bootstrap,
        save_plots_as_png=save_png,
        verbose=verbose,
        output_dir=output_dir,
    )
    
    # Create model metadata
    model1_metadata = ModelMetadata(
        name=model1_name,
        model_type=model1_type,
        evaluation_date=datetime.now(),
    )
    
    model2_metadata = ModelMetadata(
        name=model2_name,
        model_type=model2_type,
        evaluation_date=datetime.now(),
    )
    
    # Create comparison metadata
    comparison_metadata = ComparisonMetadata(
        model1_name=model1_name,
        model2_name=model2_name,
        comparison_type=ComparisonType.MULTI_MODEL,
        comparison_purpose=comparison_purpose,
        analyst_name=analyst_name,
        notes=notes
    )
    
    # Run comparison
    console.print(f"🔬 [bold]Starting Model Comparison[/bold]")
    
    try:
        pipeline = ComparisonPipeline(config)
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("Running comparison analysis...", total=None)
            
            results = pipeline.run_multi_model_comparison(
                multi_model_file=input_file,
                model1_name=model1_name,
                model1_metadata=model1_metadata,
                model2_name=model2_name,
                model2_metadata=model2_metadata,
                output_dir=output_dir,
                comparison_metadata=comparison_metadata
            )
            
            progress.update(task, description="Comparison completed")
        
        console.print(f"\n✅ [bold green]Model comparison completed successfully![/bold green]")
        console.print(f"📁 Results saved to: {output_dir}")
        
        # Display comparison summary
        display_comparison_summary(results)
        
    except Exception as e:
        console.print(f"\n❌ [red]Comparison failed: {e}[/red]")
        if verbose:
            import traceback
            console.print(traceback.format_exc())
        raise typer.Exit(1)


def display_comparison_summary(results):
    """Display comparison results summary in a beautiful table."""
    
    console.print(f"\n🏆 [bold]Comparison Summary[/bold]")
    
    # Recommendation table
    rec_table = Table(show_header=True, header_style="bold magenta")
    rec_table.add_column("Recommendation")
    rec_table.add_column("Model")
    rec_table.add_column("Confidence")
    
    rec_table.add_row(
        "Winner",
        f"[bold green]{results.comparison_summary.recommended_model}[/bold green]",
        results.comparison_summary.recommendation_confidence
    )
    
    console.print(rec_table)
    
    # Performance differences table
    console.print(f"\n📊 [bold]Performance Differences[/bold]")
    
    perf_table = Table(show_header=True, header_style="bold magenta")
    perf_table.add_column("Metric")
    perf_table.add_column("Model 1")
    perf_table.add_column("Model 2")
    perf_table.add_column("Difference")
    perf_table.add_column("Better Model")
    perf_table.add_column("Clinical Significance")
    
    for metric_key, diff in results.performance_differences.items():
        model1_val = f"{diff.model1_value:.3f}"
        model2_val = f"{diff.model2_value:.3f}"
        abs_diff = f"{diff.absolute_difference:+.3f}"
        
        if diff.model2_is_better:
            better = "[green]Model 2[/green]"
        elif diff.absolute_difference < 0:
            better = "[green]Model 1[/green]"
        else:
            better = "[yellow]Similar[/yellow]"
        
        perf_table.add_row(
            diff.metric_name,
            model1_val,
            model2_val,
            abs_diff,
            better,
            diff.clinical_significance
        )
    
    console.print(perf_table)
    
    # Clinical recommendations
    console.print(f"\n🔬 [bold]Clinical Recommendation[/bold]")
    console.print(f"💡 {results.comparison_summary.clinical_recommendation}")
    
    if results.comparison_summary.key_advantages:
        console.print(f"\n✅ [bold green]Key Advantages:[/bold green]")
        for advantage in results.comparison_summary.key_advantages:
            console.print(f"  • {advantage}")
    
    if results.comparison_summary.key_concerns:
        console.print(f"\n⚠️  [bold yellow]Key Concerns:[/bold yellow]")
        for concern in results.comparison_summary.key_concerns:
            console.print(f"  • {concern}")


def main():
    """Main entry point for the CLI."""
    app()


if __name__ == "__main__":
    main()


