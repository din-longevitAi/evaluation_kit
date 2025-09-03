"""Input validation and preprocessing for evaluation pipeline."""

import logging
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from ..config import DataValidationResult, PredictionType

logger = logging.getLogger(__name__)


class DataValidator:
    """Validates and preprocesses input data for evaluation."""

    REQUIRED_COLUMNS = ["predicted", "actual"]  # id is optional
    
    def __init__(self, add_id_if_missing: bool = True):
        """Initialize validator.
        
        Args:
            add_id_if_missing: Whether to add an ID column if not present
        """
        self.add_id_if_missing = add_id_if_missing

    def validate(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, DataValidationResult]:
        """Validate and preprocess input dataframe.
        
        This is a comprehensive validation that checks data quality, formats,
        and provides clear feedback on any issues that need to be addressed.
        
        Args:
            df: Input dataframe with predicted and actual columns
            
        Returns:
            Tuple of (processed_df, validation_result)
            
        Raises:
            ValueError: If data validation fails critically
        """
        logger.info(f"Validating input data with {len(df)} rows")
        
        warnings = []
        errors = []
        
        # Create a copy to avoid modifying the original
        df = df.copy()
        
        # Check for completely empty dataframe
        if len(df) == 0:
            errors.append("Input dataframe is empty")
            return df, DataValidationResult(
                is_valid=False,
                n_samples=0,
                n_events=0,
                n_non_events=0,
                prevalence=0.0,
                prediction_type=PredictionType.CONTINUOUS,
                has_model_column=False,
                errors=errors,
            )
        
        # Check for required columns
        missing_cols = set(self.REQUIRED_COLUMNS) - set(df.columns)
        if missing_cols:
            errors.append(f"Missing required columns: {missing_cols}")
            return df, DataValidationResult(
                is_valid=False,
                n_samples=0,
                n_events=0,
                n_non_events=0,
                prevalence=0.0,
                prediction_type=PredictionType.CONTINUOUS,
                has_model_column=False,
                errors=errors,
            )
        
        # Check for completely empty required columns
        for col in self.REQUIRED_COLUMNS:
            if df[col].isna().all():
                errors.append(f"Column '{col}' contains only missing values")
        
        # Add ID column if missing
        if "id" not in df.columns:
            if self.add_id_if_missing:
                df["id"] = range(len(df))
                logger.info("Added synthetic ID column")
                warnings.append("No ID column found; added synthetic IDs")
            else:
                errors.append("ID column is required")
        
        # Check for model_name column
        has_model_column = "model_name" in df.columns
        unique_models = None
        if has_model_column:
            unique_models = df["model_name"].dropna().unique().tolist()
            logger.info(f"Found {len(unique_models)} models: {unique_models}")
            
            # Check for missing model names
            if df["model_name"].isna().any():
                n_missing = df["model_name"].isna().sum()
                errors.append(f"Found {n_missing} rows with missing model_name values")
        
        # Validate ID uniqueness
        if has_model_column:
            # Check uniqueness within each model
            for model in unique_models:
                model_df = df[df["model_name"] == model]
                if model_df["id"].duplicated().any():
                    dup_count = model_df["id"].duplicated().sum()
                    errors.append(f"Found {dup_count} duplicate IDs for model '{model}'")
        else:
            if df["id"].duplicated().any():
                dup_count = df["id"].duplicated().sum()
                dup_ids = df[df["id"].duplicated()]["id"].unique()[:5]
                errors.append(f"Found {dup_count} duplicate IDs (examples: {dup_ids.tolist()})")
        
        # Validate actual column (ground truth)
        if not df["actual"].isna().all():  # Only check if not all missing
            unique_actual = df["actual"].dropna().unique()
            if not all(val in [0, 1] for val in unique_actual):
                invalid_values = [val for val in unique_actual if val not in [0, 1]]
                errors.append(f"'actual' column must contain only 0 and 1 values. Found: {invalid_values}")
            
            # Check for missing values in actual
            if df["actual"].isna().any():
                n_missing = df["actual"].isna().sum()
                errors.append(f"Found {n_missing} missing values in 'actual' column")
        
        # Check for missing values in predicted
        if df["predicted"].isna().any():
            n_missing = df["predicted"].isna().sum()
            errors.append(f"Found {n_missing} missing values in 'predicted' column")
        
        # Determine prediction type and validate predicted column
        prediction_type = self._determine_prediction_type(df["predicted"])
        logger.info(f"Detected prediction type: {prediction_type.value}")
        
        if prediction_type == PredictionType.BINARY:
            # Validate binary predictions
            non_missing_pred = df["predicted"].dropna()
            if not non_missing_pred.isin([0, 1]).all():
                invalid_mask = ~non_missing_pred.isin([0, 1])
                invalid_values = non_missing_pred[invalid_mask].unique()[:5]
                errors.append(f"Binary predictions must be 0 or 1. Found values: {invalid_values}")
        else:  # CONTINUOUS
            # Validate continuous predictions
            non_missing_pred = df["predicted"].dropna()
            
            # Check for non-finite values
            if not np.isfinite(non_missing_pred).all():
                n_inf = np.isinf(non_missing_pred).sum()
                n_nan = np.isnan(non_missing_pred).sum()
                errors.append(f"Found non-finite values in predicted column: {n_inf} infinite, {n_nan} NaN")
            
            # Check range [0, 1]
            finite_pred = non_missing_pred[np.isfinite(non_missing_pred)]
            if len(finite_pred) > 0:
                if not ((finite_pred >= 0) & (finite_pred <= 1)).all():
                    out_of_range = finite_pred[~((finite_pred >= 0) & (finite_pred <= 1))]
                    min_val, max_val = out_of_range.min(), out_of_range.max()
                    errors.append(
                        f"Predicted probabilities must be in [0, 1]. "
                        f"Found {len(out_of_range)} out-of-range values (range: [{min_val:.4f}, {max_val:.4f}])"
                    )
        
        # Calculate basic statistics (only if we have valid data)
        if not errors:
            valid_rows = df["actual"].notna() & df["predicted"].notna()
            valid_df = df[valid_rows]
            
            n_samples = len(valid_df)
            n_events = int((valid_df["actual"] == 1).sum())
            n_non_events = int((valid_df["actual"] == 0).sum())
            prevalence = float(valid_df["actual"].mean()) if n_samples > 0 else 0.0
            
            # Add warnings for data quality issues
            if n_samples < len(df):
                n_dropped = len(df) - n_samples
                warnings.append(f"Dropped {n_dropped} rows due to missing values")
            
            if n_samples < 100:
                warnings.append(f"Very small sample size (N={n_samples}); results may be unreliable")
            
            # Add warnings for extreme prevalence
            if prevalence < 0.01:
                warnings.append(f"Very low prevalence ({prevalence:.1%}); consider PR metrics over ROC")
            elif prevalence > 0.99:
                warnings.append(f"Very high prevalence ({prevalence:.1%}); results may be unstable")
            
            # Check predicted distribution for continuous predictions
            if prediction_type == PredictionType.CONTINUOUS and n_samples > 0:
                pred_std = valid_df["predicted"].std()
                if pred_std < 0.01:
                    warnings.append(
                        f"Very low variance in predictions (std={pred_std:.4f}); "
                        "model may not be discriminative"
                    )
                
                # Check for extreme predictions
                very_low = (valid_df["predicted"] < 0.001).mean()
                very_high = (valid_df["predicted"] > 0.999).mean()
                if very_low > 0.5:
                    warnings.append(f"{very_low:.1%} of predictions are < 0.001 (may indicate poor calibration)")
                if very_high > 0.5:
                    warnings.append(f"{very_high:.1%} of predictions are > 0.999 (may indicate poor calibration)")
                
                # Check for clipped predictions (many values at exactly 0 or 1)
                n_exactly_zero = (valid_df["predicted"] == 0.0).sum()
                n_exactly_one = (valid_df["predicted"] == 1.0).sum()
                total_extreme = n_exactly_zero + n_exactly_one
                
                if total_extreme > 0.1 * n_samples:
                    pct_extreme = total_extreme / n_samples
                    warnings.append(
                        f"{pct_extreme:.1%} of predictions are exactly 0 or 1 "
                        "(may indicate post-processing or clipping)"
                    )
        else:
            # Set default values when there are errors
            n_samples = 0
            n_events = 0
            n_non_events = 0
            prevalence = 0.0
        
        # Log summary statistics
        if n_samples > 0:
            logger.info(f"Data summary: N={n_samples}, events={n_events}, prevalence={prevalence:.1%}")
            logger.info(f"Prediction type: {prediction_type.value}")
        
        if warnings:
            for warning in warnings:
                logger.warning(warning)
        
        if errors:
            for error in errors:
                logger.error(error)
        
        is_valid = len(errors) == 0
        
        return df, DataValidationResult(
            is_valid=is_valid,
            n_samples=n_samples,
            n_events=n_events,
            n_non_events=n_non_events,
            prevalence=prevalence,
            prediction_type=prediction_type,
            has_model_column=has_model_column,
            unique_models=unique_models,
            warnings=warnings,
            errors=errors,
        )
    
    def _determine_prediction_type(self, predictions: pd.Series) -> PredictionType:
        """Determine if predictions are binary or continuous.
        
        Uses improved logic to distinguish between binary classifications 
        and continuous probability scores.
        
        Args:
            predictions: Series of predictions
            
        Returns:
            PredictionType enum value
        """
        # Remove missing values for analysis
        valid_predictions = predictions.dropna()
        
        if len(valid_predictions) == 0:
            # Default to continuous if no valid data
            return PredictionType.CONTINUOUS
        
        unique_values = valid_predictions.unique()
        
        # Check if all values are exactly 0 or 1 (and only these values)
        if len(unique_values) <= 2 and all(v in [0, 1] for v in unique_values):
            return PredictionType.BINARY
        
        # Additional check: if we have many discrete values that look like
        # they could be probabilities, but are all integers, still might be binary
        if all(v == int(v) for v in unique_values) and len(unique_values) <= 10:
            # Check if these integers make sense as class labels
            min_val, max_val = valid_predictions.min(), valid_predictions.max()
            if min_val >= 0 and max_val <= 10:  # Could be class labels
                return PredictionType.BINARY
        
        # Otherwise assume continuous probabilities
        return PredictionType.CONTINUOUS
        