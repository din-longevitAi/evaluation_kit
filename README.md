# EvaKit - Universal Model Evaluation Pipeline

**🔬 Comprehensive evaluation toolkit for binary classification models with clinical ML focus**

[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://python.org)
[![Poetry](https://img.shields.io/badge/dependency-poetry-blue.svg)](https://python-poetry.org)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

## Overview

EvaKit provides **privacy-preserving, local evaluation** of binary classification models with comprehensive calibration and discrimination analysis. Designed for **clinical machine learning** applications where statistical rigor, interpretability, and regulatory compliance are essential.

### Key Features

- **🎯 Discrimination Analysis**: ROC/PR AUC with bootstrap confidence intervals
- **📊 Calibration Assessment**: Brier score, reliability plots, ECE/MCE, Hosmer-Lemeshow
- **🔬 Clinical Utility**: Decision curve analysis, Number Needed to Screen (NNS)
- **📈 Interactive Reporting**: Professional HTML reports with Plotly visualizations
- **🔒 Privacy-First**: Complete local execution, no data upload required
- **🚀 Multiple Interfaces**: CLI, GUI, Web app, and programmatic API
- **📋 Model Comparison**: Statistical comparison between models with DeLong tests

## Quick Start

### Installation

```bash
# Clone repository
git clone <repository-url>
cd evaluation_kit

# Install with Poetry (recommended)
poetry install

# Or with pip
pip install -e .
```

### Basic Usage

#### Command Line Interface

```bash
# Evaluate a single model
python -m cli evaluate predictions.csv --model-name "My_Model" --output-dir results/

# Generate sample data for testing
python -m cli generate-sample sample_data.csv --samples 1000 --prevalence 0.15

# Compare two models
python -m cli compare-dual model1.csv model2.csv --output-dir comparison/

# Validate data format
python -m cli validate predictions.csv
```

#### Programmatic Interface

```python
from evaluation_pipeline import EvaluationPipeline
from config import EvalConfig, ModelMetadata
import pandas as pd

# Load your data
df = pd.read_csv('predictions.csv')  # Requires 'predicted', 'actual' columns

# Configure evaluation
config = EvalConfig(
    thresholds=[0.05, 0.10, 0.15, 0.20],
    sensitivity_target=0.95,
    bootstrap_enabled=True,
    output_dir="results/"
)

metadata = ModelMetadata(name="My_Model", model_type="xgboost")

# Run evaluation
pipeline = EvaluationPipeline(config)
results = pipeline.evaluate(df, metadata)
```

#### GUI Application

```bash
# Launch user-friendly GUI
python gui_app.py
```

## Data Format Requirements

### Required Columns
- `predicted`: Model predictions (probabilities 0-1 for continuous, 0/1 for binary)
- `actual`: Ground truth outcomes (0/1)

### Optional Columns  
- `id`: Unique identifiers (auto-generated if missing)
- `model_name`: For multi-model comparisons

### Example Data
```csv
id,predicted,actual
1,0.23,0
2,0.78,1
3,0.45,0
4,0.91,1
```

## Pipeline Workflows

EvaKit provides three main evaluation pipelines, each designed for different analysis scenarios:

### 1. Single Model Evaluation Pipeline

```mermaid
flowchart TD
    A[Input: CSV with predictions] --> B[Data Validation]
    B --> C{Valid Data?}
    C -->|No| D[Error: Show validation issues]
    C -->|Yes| E[Discrimination Analysis]
    E --> F[ROC/PR AUC Calculation]
    F --> G[Threshold Metrics Analysis]
    G --> H[Optimal Threshold Finding]
    H --> I[Calibration Analysis]
    I --> J[Brier Score & Calibration Slope]
    J --> K[Reliability Bins Analysis]
    K --> L[Decision Curve Analysis]
    L --> M[Net Benefit Calculation]
    M --> N[Generate Visualizations]
    N --> O[ROC/PR Curves, Calibration Plots]
    O --> P[Save Results]
    P --> Q[JSON/CSV outputs + HTML Report]
```

**Key Steps:**
- **Data Validation**: Checks required columns, data types, prediction ranges
- **Discrimination**: ROC/PR AUC with bootstrap confidence intervals
- **Calibration**: Brier score, logistic recalibration, reliability analysis
- **Clinical Utility**: Decision curve analysis for clinical decision-making
- **Output**: Interactive HTML report with all metrics and visualizations

### 2. Dual Model Comparison Pipeline

```mermaid
flowchart TD
    A[Input: Two CSV files] --> B[Load & Validate Both Models]
    B --> C{Compatible Data?}
    C -->|No| D[Error: Data incompatibility]
    C -->|Yes| E[Run Individual Evaluations]
    E --> F[Model 1 Complete Analysis]
    E --> G[Model 2 Complete Analysis]
    F --> H[Statistical Comparison Tests]
    G --> H
    H --> I[DeLong Test for AUC Difference]
    I --> J[McNemar Test for Prediction Agreement]
    J --> K[Bootstrap Confidence Intervals]
    K --> L[Net Benefit Comparison]
    L --> M[Generate Comparison Visualizations]
    M --> N[Side-by-side ROC/PR, Difference Heatmaps]
    N --> O[Clinical Significance Assessment]
    O --> P[Save Comparison Results]
    P --> Q[Individual reports + Comparison report]
```

**Key Features:**
- **Compatibility Check**: Ensures models evaluated on same dataset
- **Statistical Tests**: DeLong test for AUC, McNemar for predictions
- **Performance Differences**: Quantified with confidence intervals
- **Clinical Significance**: Translates statistical differences to clinical impact
- **Comprehensive Output**: Individual model reports plus comparison analysis

### 3. Multi-Model File Comparison Pipeline

```mermaid
flowchart TD
    A[Input: Single CSV with model_name column] --> B[Data Validation]
    B --> C{Valid Format?}
    C -->|No| D[Error: Missing model_name column]
    C -->|Yes| E[Split Data by Model Name]
    E --> F[Model 1 Data Extract]
    E --> G[Model 2 Data Extract]
    F --> H[Individual Evaluation Pipeline]
    G --> I[Individual Evaluation Pipeline]
    H --> J[Statistical Comparison Tests]
    I --> J
    J --> K[DeLong Test for AUC Difference]
    K --> L[McNemar Test for Prediction Agreement]
    L --> M[Generate Comparison Visualizations]
    M --> N[Save Comparison Results]
    N --> O[Individual reports + Comparison report]
```

**Current Limitation:**
- **Two Models Only**: Currently supports comparing exactly 2 models from a single file
- **Model Name Column**: Requires `model_name` column to identify which predictions belong to which model
- **Same Dataset**: Both models must be evaluated on identical samples for valid comparison

### Pipeline Selection Guide

| **Use Case** | **Pipeline** | **Input Format** | **Best For** |
|-------------|-------------|------------------|--------------|
| Model validation | Single Model | `predictions.csv` | Initial model assessment |
| A/B testing | Dual Comparison | Two separate CSVs | Comparing two specific models |
| Two-model comparison | Multi-Model File | One CSV with `model_name` column | Comparing 2 models on same dataset |

## Core Metrics & Analysis

### Discrimination Metrics
- **ROC AUC** with bootstrap 95% confidence intervals
- **PR AUC** with prevalence-aware interpretation
- **Threshold Analysis**: Sensitivity, Specificity, PPV, NPV at multiple thresholds
- **Optimal Thresholds**: Youden's J, F1-optimal, target sensitivity

### Calibration Analysis
- **Brier Score** with baseline comparison and skill score
- **Logistic Recalibration**: Calibration intercept and slope
- **Reliability Plots**: Observed vs predicted across deciles
- **Advanced Tests**: ECE/MCE, ICI, Hosmer-Lemeshow, Spiegelhalter's Z

### Clinical Utility
- **Decision Curve Analysis**: Net benefit across threshold range
- **Number Needed to Screen**: Population screening burden
- **Clinical Impact**: False positive/negative rates per 1000 patients

## Configuration Options

### Evaluation Configuration
```python
EvalConfig(
    thresholds=[0.05, 0.075, 0.10, 0.15, 0.20],     # Decision thresholds
    sensitivity_target=0.95,                         # Target sensitivity
    n_bins=10,                                       # Calibration bins
    dca_max_threshold=0.30,                         # Max threshold for DCA
    bootstrap_enabled=True,                          # Bootstrap CIs
    hosmer_lemeshow_test=True,                      # H-L goodness of fit
    save_plots_as_png=True,                         # Export static plots
    output_dir="evaluation_results/"                 # Output directory
)
```

### Model Metadata
```python
ModelMetadata(
    name="XGBoost_v2.1",
    model_type=ModelType.XGBOOST,
    features=["age", "biomarker_1", "history_x"],
    training_dataset="Training cohort 2024",
    version="2.1.0",
    notes="Optimized hyperparameters with CV"
)
```

## Output Artifacts

### Generated Files
- `metrics_summary.json`: Key performance metrics
- `threshold_table.csv`: Performance at all thresholds
- `calibration_deciles.csv`: Calibration analysis by deciles
- `model_metadata.json`: Model information and parameters
- `complete_results.json`: Full analysis results
- `evaluation_report.html`: Interactive HTML report (when available)

### Sample Metrics Summary
```json
{
  "model_name": "XGBoost_v2.1", 
  "roc_auc": 0.847,
  "pr_auc": 0.423,
  "brier_score": 0.142,
  "calibration_intercept": -0.054,
  "calibration_slope": 0.963,
  "sensitivity_threshold": 0.13
}
```

## Performance Considerations

### Dataset Size Recommendations
- **Small datasets** (<1K samples): All features enabled
- **Medium datasets** (1K-10K): Standard configuration
- **Large datasets** (>10K): Consider disabling bootstrap for performance

### Memory Requirements
- **Typical usage**: 50-200 MB RAM
- **Large datasets**: Up to 1-2 GB for bootstrap operations
- **Visualization**: Additional 100-500 MB for interactive plots

## Privacy & Security

### Local Execution
- **No data upload**: All processing occurs locally
- **No external APIs**: Self-contained analysis
- **No logging of PHI**: Only computational metadata logged

### Data Handling
- **Temporary files**: Cleaned up automatically
- **Export control**: Users control all data exports
- **Audit trail**: Git SHA and timestamp in all outputs

## Clinical & Regulatory Context

### Intended Use
- **Model validation** for clinical prediction models
- **Performance monitoring** in deployment
- **Regulatory submission** support (IVD/SaMD)
- **Comparative effectiveness** research

### Limitations
- **Not a medical device**: For research and validation only
- **Expert interpretation required**: Clinical context essential
- **External validation recommended**: Multiple sites/populations
- **Human oversight**: AI-assisted, not autonomous decision making

## Advanced Features

### Model Comparison
```bash
# Statistical comparison with DeLong test
python -m cli compare-dual model_a.csv model_b.csv \
  --bootstrap --output-dir comparison_results/
```

### Calibration Methods
- **Logistic recalibration**: Built-in slope/intercept correction
- **Isotonic regression**: Available via scikit-learn integration
- **Platt scaling**: Planned for future release

### Extensibility
- **Custom metrics**: Extend `MetricsCalculator` class
- **New visualizations**: Add to `visualization.py`
- **Additional tests**: Integrate with `CalibrationAnalyzer`

## Troubleshooting

### Common Issues

**"No module named 'config'"**
```bash
# Ensure you're in the correct directory and installed dependencies
cd evaluation_kit && poetry install
```

**"Threshold not achievable" warnings**
- Normal for extreme sensitivity/PPV targets
- Model may not achieve 95% sensitivity - consider lower targets

**Bootstrap performance slow**
```bash
# Disable bootstrap for large datasets
python -m cli evaluate data.csv --no-bootstrap
```

**Missing columns error**
- Ensure CSV has `predicted` and `actual` columns
- Use `--validate` to check data format

### Performance Optimization
```python
# For large datasets
config = EvalConfig(
    bootstrap_enabled=False,        # Disable bootstrap
    n_bins=5,                      # Fewer calibration bins  
    save_plots_as_png=False        # Skip PNG exports
)
```

## Contributing

### Development Setup
```bash
# Install dev dependencies
poetry install --group dev

# Run tests
pytest

# Code formatting
black .
ruff .

# Type checking  
mypy .
```

### Code Quality
- **Type hints**: Required for all public functions
- **Documentation**: Comprehensive docstrings
- **Testing**: pytest with coverage reporting
- **Linting**: black + ruff for consistent style

## Dependencies

### Core Requirements
- **pandas** ≥2.0.0: Data manipulation
- **numpy** ≥1.24.0: Numerical computing
- **scipy** ≥1.10.0: Statistical functions
- **scikit-learn** ≥1.3.0: ML metrics and utilities
- **plotly** ≥5.15.0: Interactive visualizations

### Interface Dependencies
- **typer** ≥0.9.0: CLI framework
- **rich** ≥13.0.0: Beautiful terminal output
- **streamlit** ≥1.25.0: Web interface
- **tkinter**: GUI (included with Python)

### Development Dependencies
- **pytest** ≥7.4.0: Testing framework
- **black** ≥23.7.0: Code formatting
- **ruff** ≥0.0.280: Linting
- **mypy** ≥1.5.0: Type checking

## License

MIT License - see [LICENSE](LICENSE) file for details.

## Citation

If you use EvaKit in your research, please cite:

```bibtex
@software{evakit2024,
  title={EvaKit: Universal Model Evaluation Pipeline for Clinical Machine Learning},
  author={EvaKit Development Team},
  year={2024},
  url={https://github.com/your-org/evaluation_kit}
}
```

## Support

- **Documentation**: See `/docs` directory
- **Issues**: GitHub Issues for bug reports
- **Discussions**: GitHub Discussions for questions
- **Email**: [support@evakit.org](mailto:support@evakit.org)

---

**Note**: EvaKit is designed for research and validation purposes. Always consult with clinical experts and follow local regulations for healthcare AI applications.
