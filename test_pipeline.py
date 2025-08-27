# test_pipeline.py
import pandas as pd
import numpy as np
from ds_core.evaluation_kit import (
    validators,
    calibration,
    Discrimination,
    metrics
)

# Create test data
np.random.seed(42)
df = pd.DataFrame({
    'predicted': np.random.beta(2, 5, 1000),
    'actual': np.random.binomial(1, 0.3, 1000)
})

# Validate
validator = validators.DataValidator()
df_valid, result = validator.validate(df)
print(f"Validation: {'✅ Passed' if result.is_valid else '❌ Failed'}")
print(f"Prevalence: {result.prevalence:.1%}")

# Calibration
cal = calibration.CalibrationAnalyzer()
cal_results = cal.analyze(
    df_valid['actual'].values,
    df_valid['predicted'].values,
    result.prediction_type
)
print(f"Brier Score: {cal_results.brier_score:.4f}")

# Discrimination  
disc = Discrimination.DiscriminationAnalyzer()
disc_results = disc.analyze(
    df_valid['actual'].values,
    df_valid['predicted'].values,
    result.prediction_type
)
print(f"ROC AUC: {disc_results.roc_auc:.4f}")
print(f"PR AUC: {disc_results.pr_auc:.4f}")