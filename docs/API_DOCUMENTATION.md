# EvaKit API Documentation

**Python API for clinical ML model evaluation**

---

## Core Classes

### EvaluationPipeline

The main class for single model evaluation with clinical ML compliance.

```python
from evakit.core.pipeline import EvaluationPipeline
from evakit.config import EvalConfig

class EvaluationPipeline:
    """Production-grade evaluation pipeline for clinical ML models."""
    
    def __init__(self, config: EvalConfig):
        """Initialize evaluation pipeline.
        
        Args:
            config: Evaluation configuration with clinical settings
        """
```

#### Key Methods

##### `run_complete_evaluation(df, metadata) -> EvaluationResults`

Run comprehensive clinical ML evaluation pipeline with regulatory compliance.

**Parameters:**
- `df` (pandas.DataFrame): Input data with 'predicted' and 'actual' columns
- `metadata` (ModelMetadata): Model metadata for audit trail

**Returns:**
- `EvaluationResults`: Complete evaluation results with all metrics

**Features:**
- Clinical data validation with audit logging
- Memory-optimized processing for large datasets
- Bootstrap confidence intervals for metrics
- Decision curve analysis with streaming processing
- Comprehensive threshold-based performance metrics

**Example:**
```python
config = EvalConfig(bootstrap_enabled=True, hosmer_lemeshow_test=True)
pipeline = EvaluationPipeline(config)

metadata = ModelMetadata(
    name="Clinical_Risk_Model_v1",
    model_type=ModelType.LOGISTIC_REGRESSION,
    version="1.2.0"
)

results = pipeline.run_complete_evaluation(df, metadata)
```

##### `save_results(results, output_dir, save_csv=True, save_json=True)`

Save evaluation results in multiple formats with professional reports.

**Parameters:**
- `results` (EvaluationResults): Results from evaluation
- `output_dir` (Path): Output directory for results
- `save_csv` (bool): Save CSV files for metrics and thresholds
- `save_json` (bool): Save JSON summary files

**Outputs Generated:**
- `metrics_summary.json`: Key performance metrics
- `threshold_table.csv`: Performance at each threshold
- `plots/`: Interactive and static visualizations
- `report.html`: Professional HTML report

---

### ComparisonPipeline

Statistical comparison between two clinical ML models.

```python
from evakit.analysis.comparison import ComparisonPipeline

class ComparisonPipeline:
    """Production-grade dual model comparison with statistical testing."""
```

#### Key Methods

##### `compare_dual_file_models(model1_file, model2_file, ...) -> ComparisonResults`

Compare two models with comprehensive statistical testing.

**Parameters:**
- `model1_file` (Path): Path to first model predictions
- `model2_file` (Path): Path to second model predictions  
- `model1_metadata` (ModelMetadata): First model metadata
- `model2_metadata` (ModelMetadata): Second model metadata
- `comparison_purpose` (ComparisonPurpose): Purpose of comparison
- `output_dir` (Path): Output directory

**Statistical Tests Performed:**
- DeLong test for ROC AUC comparison
- McNemar test for threshold-based metrics
- Bootstrap confidence intervals for differences
- Net benefit comparison for clinical utility

**Example:**
```python
comparison = ComparisonPipeline(config)

results = comparison.compare_dual_file_models(
    model1_file="baseline_model.csv",
    model2_file="new_model.csv",
    model1_metadata=baseline_metadata,
    model2_metadata=new_metadata,
    comparison_purpose=ComparisonPurpose.MODEL_SELECTION,
    output_dir=Path("comparison_results/")
)
```

---

### DataValidator

Production-grade data validation with clinical compliance.

```python
from evakit.core.validators import DataValidator

class DataValidator:
    """Clinical ML data validator with PHI detection and compliance checks."""
    
    def __init__(self, clinical_mode=True, phi_detection=True, strict_validation=False):
        """Initialize validator with clinical compliance features."""
```

#### Key Methods

##### `validate(df) -> Tuple[DataFrame, DataValidationResult]`

Comprehensive data validation with clinical compliance checks.

**Clinical Compliance Features:**
- Minimum sample size validation (50+ samples)
- Minimum event count validation (10+ positive cases)
- Prevalence range validation (0.5% - 95%)
- Statistical validity requirements

**PHI Detection Features:**
- Basic PHI pattern detection (SSN, email, etc.)
- Suspicious column name identification
- Long identifier warnings

**Example:**
```python
validator = DataValidator(clinical_mode=True, phi_detection=True)
processed_df, validation_result = validator.validate(df)

if not validation_result.is_valid:
    for error in validation_result.errors:
        print(f"Validation Error: {error}")
```

---

## Configuration Classes

### EvalConfig

Main configuration class for evaluation pipelines.

```python
from evakit.config import EvalConfig

config = EvalConfig(
    # Clinical thresholds (core feature - NOT placeholders)
    thresholds=[0.10, 0.15, 0.20, 0.40, 0.60, 0.80],  # Clinical decision points
    sensitivity_target=0.95,
    dca_max_threshold=1.0,
    
    # Clinical validation settings
    n_bins=10,
    hosmer_lemeshow_test=True,
    
    # Bootstrap settings
    bootstrap_enabled=True,
    bootstrap_n_samples=1000,
    bootstrap_confidence=0.95,
    
    # Output settings
    output_dir=Path("results/"),
    generate_plots=True,
    generate_report=True,
    save_plots_as_png=True,
    verbose=True
)
```

**Key Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `thresholds` | List[float] | [0.10, 0.15, 0.20, 0.40, 0.60, 0.80] | Clinical decision thresholds |
| `bootstrap_enabled` | bool | False | Enable bootstrap confidence intervals |
| `hosmer_lemeshow_test` | bool | False | Perform Hosmer-Lemeshow calibration test |
| `generate_plots` | bool | True | Generate interactive visualizations |
| `generate_report` | bool | True | Generate HTML report |

### ModelMetadata

Model metadata for audit trails and regulatory compliance.

```python
from evakit.config import ModelMetadata, ModelType

metadata = ModelMetadata(
    name="Clinical_Risk_Model_v2",
    model_type=ModelType.LOGISTIC_REGRESSION,
    features=["age", "comorbidity_score", "lab_values"],
    training_dataset="Multi_Site_Clinical_Cohort_2023",
    version="2.1.0",
    notes="Validated across 5 hospital systems"
)
```

---

## Result Objects

### EvaluationResults

Complete evaluation results with all metrics and analysis.

```python
class EvaluationResults:
    """Complete evaluation results from clinical ML pipeline."""
    
    metadata: ModelMetadata  # Model metadata
    validation: DataValidationResult  # Data validation results
    discrimination: DiscriminationResults  # ROC/PR analysis
    calibration: CalibrationResults  # Calibration analysis
    threshold_metrics: List[ThresholdMetrics]  # Performance at thresholds
    decision_curve: Dict[str, np.ndarray]  # Decision curve analysis
```

#### Key Metrics Access

```python
# Access discrimination metrics
roc_auc = results.discrimination.roc_auc
pr_auc = results.discrimination.pr_auc

# Access calibration metrics
brier_score = results.calibration.brier_score
calibration_slope = results.calibration.calibration_slope

# Access threshold-specific metrics
for threshold_metric in results.threshold_metrics:
    threshold = threshold_metric.threshold
    sensitivity = threshold_metric.sensitivity
    specificity = threshold_metric.specificity
    ppv = threshold_metric.ppv
    npv = threshold_metric.npv
```

### ComparisonResults

Statistical comparison results between two models.

```python
class ComparisonResults:
    """Complete model comparison results with statistical testing."""
    
    model1_results: EvaluationResults
    model2_results: EvaluationResults
    statistical_tests: Dict[str, StatisticalTestResult]
    performance_differences: Dict[str, PerformanceDifference]
    comparison_summary: ComparisonSummary
```

#### Accessing Comparison Results

```python
# Check which model performs better
winner = comparison_results.get_winner("roc_auc")
print(f"Better ROC AUC: {winner}")

# Check statistical significance
is_significant = comparison_results.is_significant_difference("roc_auc")
print(f"ROC AUC difference significant: {is_significant}")

# Get clinical recommendation
recommendation = comparison_results.get_clinical_recommendation()
print(f"Clinical recommendation: {recommendation}")
```

---

## Memory Management

### Memory-Optimized Processing

EvaKit implements advanced memory management for large datasets:

#### StreamingMetricsCalculator

For datasets > 10,000 samples, EvaKit automatically uses streaming processing:

```python
# Automatic streaming for large datasets
results = pipeline.run_complete_evaluation(large_df, metadata)  # 500k+ samples
```

#### Memory Monitoring

Built-in memory tracking and cleanup:

```python
from evakit.utils.memory import MemoryMonitor

with MemoryMonitor("evaluation_phase"):
    results = pipeline.run_complete_evaluation(df, metadata)
# Memory automatically cleaned up
```

#### Adaptive Visualization

Automatic fallback to static plots for large datasets:

- < 10k samples: Full interactive Plotly visualizations
- 10k-100k samples: Interactive with memory optimization  
- 100k+ samples: Static matplotlib/seaborn plots

---

## Error Handling

### Clinical Validation Errors

```python
from evakit.core.pipeline import EvaluationPipeline

try:
    results = pipeline.run_complete_evaluation(df, metadata)
except ValueError as e:
    # Data validation failed
    print(f"Data validation error: {e}")
except RuntimeError as e:
    # Pipeline execution error
    print(f"Evaluation pipeline error: {e}")
```

### Common Validation Issues

| Error Type | Cause | Solution |
|------------|-------|----------|
| `ValueError: Missing required columns` | Missing 'predicted' or 'actual' | Ensure required columns present |
| `ValueError: Out-of-range predictions` | Predictions outside [0,1] | Normalize or clip predictions |
| `RuntimeError: Clinical data validation failed` | Below minimum sample size | Increase dataset size or disable clinical mode |

---

## Advanced Usage

### Custom Threshold Analysis

```python
# Define custom clinical decision thresholds
custom_config = EvalConfig(
    thresholds=[0.05, 0.10, 0.15, 0.25, 0.50, 0.75, 0.90],
    sensitivity_target=0.90  # Target 90% sensitivity
)

pipeline = EvaluationPipeline(custom_config)
results = pipeline.run_complete_evaluation(df, metadata)

# Access custom threshold metrics
for metric in results.threshold_metrics:
    print(f"Threshold {metric.threshold}: Sens={metric.sensitivity:.3f}, Spec={metric.specificity:.3f}")
```

### Batch Processing

```python
# Process multiple models efficiently
models = [
    ("model1.csv", metadata1),
    ("model2.csv", metadata2), 
    ("model3.csv", metadata3)
]

results = []
for model_file, model_metadata in models:
    df = pd.read_csv(model_file)
    model_results = pipeline.run_complete_evaluation(df, model_metadata)
    results.append(model_results)
```

### Clinical Compliance Validation

```python
# Strict clinical validation (warnings become errors)
strict_validator = DataValidator(
    clinical_mode=True,
    strict_validation=True,
    phi_detection=True
)

try:
    processed_df, validation_result = strict_validator.validate(df)
except ValueError as e:
    print(f"Strict clinical validation failed: {e}")
```

---

## Type Hints

EvaKit uses comprehensive type hints for IDE support:

```python
from typing import Tuple, Optional
import pandas as pd
from pathlib import Path

def run_evaluation(
    data_file: Path,
    output_dir: Path,
    model_name: str,
    bootstrap: bool = True
) -> Tuple[EvaluationResults, Optional[str]]:
    """Type-hinted evaluation function."""
    pass
```

All public APIs include detailed type hints and docstrings for optimal development experience.
