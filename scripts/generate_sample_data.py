"""Generate synthetic sample data for testing the evaluation pipeline."""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional
import argparse


def generate_realistic_sample_data(
    n_samples: int = 10000,
    prevalence: float = 0.1,
    auc_target: float = 0.75,
    random_seed: int = 42,
    include_model_column: bool = False,
    output_path: Optional[str] = None
) -> pd.DataFrame:
    """Generate realistic synthetic evaluation data.
    
    Args:
        n_samples: Number of samples to generate
        prevalence: Event rate (proportion of positive cases)
        auc_target: Target AUC for the synthetic model
        random_seed: Random seed for reproducibility
        include_model_column: Whether to include a model_name column
        output_path: Path to save the CSV file (optional)
        
    Returns:
        DataFrame with id, predicted, actual, and optionally model_name columns
    """
    np.random.seed(random_seed)
    
    # Generate actual outcomes
    actual = np.random.binomial(1, prevalence, n_samples)
    
    # Generate predictions that achieve approximately the target AUC
    # Use different distributions for positive and negative cases
    predicted = np.zeros(n_samples)
    
    # For positive cases (actual=1), use higher mean
    pos_mask = actual == 1
    n_pos = pos_mask.sum()
    predicted[pos_mask] = np.random.beta(2, 3, n_pos)  # Skewed towards higher values
    
    # For negative cases (actual=0), use lower mean  
    neg_mask = actual == 0
    n_neg = neg_mask.sum()
    predicted[neg_mask] = np.random.beta(1.5, 4, n_neg)  # Skewed towards lower values
    
    # Add some noise and ensure [0,1] bounds
    predicted = np.clip(predicted + np.random.normal(0, 0.05, n_samples), 0, 1)
    
    # Create DataFrame
    df = pd.DataFrame({
        'id': range(n_samples),
        'predicted': predicted,
        'actual': actual
    })
    
    # Add model column if requested
    if include_model_column:
        # Create two models with slightly different performance
        model_1_mask = np.random.choice([True, False], n_samples, p=[0.6, 0.4])
        df['model_name'] = np.where(model_1_mask, 'model_a', 'model_b')
        
        # Make model_b slightly worse by adding noise to its predictions
        model_b_mask = df['model_name'] == 'model_b'
        noise = np.random.normal(0, 0.1, model_b_mask.sum())
        df.loc[model_b_mask, 'predicted'] = np.clip(
            df.loc[model_b_mask, 'predicted'] + noise, 0, 1
        )
    
    # Save to file if path provided
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"Sample data saved to: {output_path}")
        
        # Print summary statistics
        print(f"\nData Summary:")
        print(f"  Samples: {len(df):,}")
        print(f"  Events: {df['actual'].sum():,} ({df['actual'].mean():.1%})")
        print(f"  Predicted range: [{df['predicted'].min():.3f}, {df['predicted'].max():.3f}]")
        print(f"  Predicted mean: {df['predicted'].mean():.3f}")
        
        if include_model_column:
            for model in df['model_name'].unique():
                model_df = df[df['model_name'] == model]
                print(f"  {model}: {len(model_df):,} samples, "
                      f"{model_df['actual'].mean():.1%} prevalence")
    
    return df


def generate_binary_predictions_data(
    n_samples: int = 1000,
    random_seed: int = 42,
    output_path: Optional[str] = None
) -> pd.DataFrame:
    """Generate sample data with binary predictions (0/1) instead of probabilities.
    
    Args:
        n_samples: Number of samples to generate
        random_seed: Random seed for reproducibility
        output_path: Path to save the CSV file (optional)
        
    Returns:
        DataFrame with binary predictions for testing binary prediction path
    """
    np.random.seed(random_seed)
    
    # Generate actual outcomes
    actual = np.random.binomial(1, 0.15, n_samples)
    
    # Generate binary predictions with some correlation to actual
    # Make predictions correct about 70% of the time
    correct_mask = np.random.random(n_samples) < 0.7
    predicted = np.where(correct_mask, actual, 1 - actual)
    
    df = pd.DataFrame({
        'id': range(n_samples),
        'predicted': predicted,
        'actual': actual
    })
    
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"Binary prediction data saved to: {output_path}")
        
        # Calculate basic accuracy
        accuracy = (df['predicted'] == df['actual']).mean()
        print(f"  Accuracy: {accuracy:.1%}")
        
    return df


def main():
    """Command line interface for data generation."""
    parser = argparse.ArgumentParser(description="Generate synthetic evaluation data")
    parser.add_argument("--n-samples", type=int, default=10000, 
                       help="Number of samples to generate")
    parser.add_argument("--prevalence", type=float, default=0.1,
                       help="Event rate (0-1)")
    parser.add_argument("--auc-target", type=float, default=0.75,
                       help="Target AUC for synthetic model")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    parser.add_argument("--include-models", action="store_true",
                       help="Include model_name column for multi-model testing")
    parser.add_argument("--binary-predictions", action="store_true",
                       help="Generate binary predictions instead of probabilities")
    parser.add_argument("--output", type=str,
                       default="Outputs/generated_data/sample_data.csv",
                       help="Output file path")
    
    args = parser.parse_args()
    
    if args.binary_predictions:
        generate_binary_predictions_data(
            n_samples=args.n_samples,
            random_seed=args.seed,
            output_path=args.output
        )
    else:
        generate_realistic_sample_data(
            n_samples=args.n_samples,
            prevalence=args.prevalence,
            auc_target=args.auc_target,
            random_seed=args.seed,
            include_model_column=args.include_models,
            output_path=args.output
        )


if __name__ == "__main__":
    main()