# EvaKit - Production Clinical ML Evaluation Pipeline

**🔬 Production-ready evaluation toolkit for clinical machine learning models with regulatory compliance**

[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://python.org)
[![Poetry](https://img.shields.io/badge/dependency-poetry-blue.svg)](https://python-poetry.org)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-21%20passed-brightgreen.svg)](tests/)
[![Clinical ML](https://img.shields.io/badge/clinical--ML-compliant-blue.svg)](#clinical-compliance)
[![Memory Optimized](https://img.shields.io/badge/memory-500k%2B%20samples-orange.svg)](#performance)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Quick Start](#quick-start)
- [Data Requirements](#data-requirements)
- [Usage Guide](#usage-guide)
- [Core Metrics & Analysis](#core-metrics--analysis)
- [Configuration](#configuration)
- [Output & Results](#output--results)
- [Advanced Features](#advanced-features)
- [Dependencies](#dependencies)
- [Contributing](#contributing)
- [Support](#support)

---

## Overview

EvaKit is a **production-ready clinical ML evaluation pipeline** providing comprehensive, regulatory-compliant analysis of binary classification models. Built with memory optimization to handle 500k+ sample datasets, clinical compliance features, and robust security measures for healthcare environments.

**✅ Production Features:**
- Memory-optimized for large datasets (tested up to 500k+ samples)
- Clinical ML compliance with audit trails and regulatory features  
- Comprehensive test suite with 21+ unit and integration tests
- PHI detection and security validation capabilities
- Professional package structure with type hints and documentation

## Key Features

### 🎯 **Core Analysis Capabilities**
- **Discrimination Analysis**: ROC/PR AUC with bootstrap confidence intervals
- **Calibration Assessment**: Brier score, reliability plots, ECE/MCE, Hosmer-Lemeshow  
- **Clinical Utility**: Decision curve analysis with memory-optimized streaming processing
- **Threshold Analysis**: Performance metrics at 6 clinically relevant decision points [0.10, 0.15, 0.20, 0.40, 0.60, 0.80]
- **Statistical Comparison**: DeLong tests, McNemar tests, bootstrap confidence intervals

### 🔧 **Interfaces & Accessibility**  
- **CLI Interface**: Production-ready command line with comprehensive options
- **Programmatic API**: Type-hinted Python API with detailed documentation
- **Interactive Reporting**: Professional HTML reports with adaptive visualization strategy
- **Batch Processing**: Memory-efficient processing for large-scale evaluations

### 🔒 **Clinical ML Compliance & Security**
- **Regulatory Compliance**: Audit trails, structured logging, clinical sample size validation
- **PHI Protection**: Built-in PHI detection patterns and security warnings
- **Privacy-First**: Complete local execution, no data upload required
- **Clinical Thresholds**: Enforced minimum sample sizes (50+) and event counts (10+) for reliable results

---

## Quick Start

### 📦 Installation

```bash
# Clone repository
git clone <repository-url>
cd evaluation_kit

# Install dependencies using Poetry (recommended)
poetry install

# Or install with pip
pip install -e .
```

### 🚀 Basic Usage

#### 1. Generate Sample Data
```bash
# Generate 1000 clinical samples with 15% prevalence
python evakit_cli.py generate-sample sample_data.csv --samples 1000 --prevalence 0.15 --target-auc 0.75
```

#### 2. Validate Data
```bash  
# Validate data format and clinical compliance
python evakit_cli.py validate sample_data.csv --verbose
```

#### 3. Single Model Evaluation
```bash
# Complete evaluation with clinical compliance checks
python evakit_cli.py evaluate sample_data.csv \
  --output-dir results/ \
  --model-name "Clinical_Risk_Model" \
  --bootstrap \
  --hosmer-lemeshow \
  --verbose
```

#### 4. Dual Model Comparison
```bash
# Compare two models with statistical testing
python evakit_cli.py compare-dual model1.csv model2.csv \
  --output-dir comparison_results/ \
  --model1-name "Baseline_Model" \
  --model2-name "New_Model" \
  --bootstrap \
  --verbose
```

### 📊 Programmatic API

```python
from pathlib import Path
from evakit.core.pipeline import EvaluationPipeline
from evakit.config import EvalConfig, ModelMetadata, ModelType

# Configure evaluation
config = EvalConfig(
    output_dir=Path("results/"),
    bootstrap_enabled=True,
    hosmer_lemeshow_test=True,
    thresholds=[0.1, 0.2, 0.4, 0.6, 0.8]
)

# Create pipeline
pipeline = EvaluationPipeline(config)

# Define model metadata
metadata = ModelMetadata(
    name="Clinical_Model_v1",
    model_type=ModelType.LOGISTIC_REGRESSION,
    features=["age", "comorbidities", "lab_results"],
    version="1.0.0"
)

# Run complete evaluation
results = pipeline.run_complete_evaluation(df, metadata)

# Save results with plots and reports
pipeline.save_results(results, config.output_dir)
---

## Data Requirements

### Input Format
Your CSV or Parquet file must contain:

| Column | Required | Type | Description |
|--------|----------|------|-------------|
| `predicted` | ✅ | float | Model predictions (0-1 probabilities or 0/1 binary) |
| `actual` | ✅ | int | Ground truth labels (0 = negative, 1 = positive) |
| `id` | ⚠️ | str/int | Patient/sample identifier (auto-generated if missing) |
| `model_name` | ❌ | str | Model identifier (for multi-model files) |

### Clinical Compliance Requirements
- **Minimum Sample Size**: 50 samples (clinical mode)
- **Minimum Positive Cases**: 10 events for reliable metrics
- **Prevalence Range**: 0.5% - 95% for stable analysis
- **Missing Data**: < 5% missing values recommended

---

## Performance & Memory

### Memory Optimization
EvaKit implements advanced memory management for large datasets:

- **Streaming Processing**: Chunked threshold calculations for 500k+ samples
- **Adaptive Visualization**: Automatic fallback to static plots for large datasets  
- **Memory Monitoring**: Built-in memory tracking and cleanup
- **Sequential Comparison**: Avoids memory doubling in dual-model analysis

### Benchmarks
| Dataset Size | Memory Usage | Processing Time | Features |
|--------------|--------------|-----------------|----------|
| 1k samples | ~50MB | <5s | Full interactive |
| 50k samples | ~500MB | ~30s | Full interactive |
| 500k+ samples | ~1.5GB | ~3min | Static visualization |

---

## Clinical Compliance

### Regulatory Features
- **Audit Trails**: Structured logging with timestamps and model metadata
- **Statistical Validation**: Enforced clinical sample size requirements
- **PHI Protection**: Basic PHI detection patterns and security warnings
- **Error Handling**: Comprehensive validation with detailed error messages

### Clinical Thresholds
Default decision thresholds represent common clinical decision points:
```python
[0.10, 0.15, 0.20, 0.40, 0.60, 0.80]
```

These thresholds are used across:
- Threshold-specific metrics (sensitivity, specificity, PPV, NPV)
- Clinical decision impact analysis (outcomes per 1000 patients)
- Interactive confusion matrix visualizations
- Comparative performance heatmaps

---

## Advanced Configuration

### EvalConfig Parameters
```python
from evakit.config import EvalConfig

config = EvalConfig(
    # Threshold settings
    thresholds=[0.1, 0.2, 0.4, 0.6, 0.8],
    sensitivity_target=0.95,
    dca_max_threshold=1.0,
    
    # Clinical validation
    n_bins=10,
    hosmer_lemeshow_test=True,
    
    # Bootstrap analysis  
    bootstrap_enabled=True,
    bootstrap_n_samples=1000,
    bootstrap_confidence=0.95,
    
    # Output settings
    generate_plots=True,
    generate_report=True,
    save_plots_as_png=True,
    verbose=True
)
```

EvaKit provides a comprehensive CLI with multiple commands for different evaluation scenarios. All commands support both CSV and Parquet file formats.

##### 🔬 **Single Model Evaluation**

Evaluate a single model with comprehensive analysis including discrimination, calibration, and clinical utility metrics.

```bash
# Basic evaluation
evakit evaluate predictions.csv --model-name "My_Model"

# Full evaluation with all options
evakit evaluate predictions.csv \
  --model-name "XGBoost_v2.1" \
  --model-type "xgboost" \
  --output-dir "results/" \
  --features "age,biomarker_1,history_x" \
  --training-dataset "Training cohort 2024" \
  --model-version "2.1.0" \
  --notes "Optimized hyperparameters with CV" \
  --thresholds "0.05,0.10,0.15,0.20,0.30" \
  --sensitivity-target 0.95 \
  --bins 10 \
  --dca-max 0.50 \
  --hosmer-lemeshow \
  --bootstrap \
  --save-png \
  --verbose
```

**Key Options:**
- `--model-name, -n`: Model identifier (default: "Unnamed_Model")
- `--model-type, -t`: ML algorithm type (logistic_regression, xgboost, etc.)
- `--output-dir, -o`: Results directory (default: "evaluation_results")
- `--features, -f`: Comma-separated feature list
- `--thresholds`: Decision thresholds (default: "0.05,0.075,0.10,0.15,0.20")
- `--sensitivity-target`: Target sensitivity (default: 0.95)
- `--bins`: Calibration bins (default: 10)
- `--bootstrap`: Enable confidence intervals
- `--verbose, -v`: Detailed output

##### 🎲 **Sample Data Generation**

Generate synthetic data for testing and demonstration purposes.

```bash
# Basic sample generation
evakit generate-sample sample_data.csv

# Customized sample data
evakit generate-sample sample_data.csv \
  --samples 5000 \
  --prevalence 0.15 \
  --auc 0.80 \
  --seed 42 \
  --binary \
  --multi-model
```

**Options:**
- `--samples, -n`: Number of samples (default: 10000)
- `--prevalence, -p`: Event rate 0-1 (default: 0.1)
- `--auc, -a`: Target AUC (default: 0.75)
- `--binary`: Generate binary predictions instead of probabilities
- `--multi-model`: Include model_name column for comparison
- `--seed`: Random seed (default: 42)

##### ✅ **Data Validation**

Validate input data format without running full evaluation.

```bash
# Quick validation
evakit validate predictions.csv

# Verbose validation with detailed output
evakit validate predictions.csv --verbose
```

##### 🔄 **Model Comparison - Dual Files**

Compare two models using separate prediction files with statistical significance testing.

```bash
# Basic comparison
evakit compare-dual model1.csv model2.csv

# Full comparison with metadata
evakit compare-dual model1.csv model2.csv \
  --output-dir "comparison_results/" \
  --model1-name "XGBoost_v1" \
  --model1-type "xgboost" \
  --model2-name "RandomForest_v2" \
  --model2-type "random_forest" \
  --purpose "model_selection" \
  --analyst "Dr. Smith" \
  --notes "Comparing final candidate models" \
  --thresholds "0.10,0.15,0.20,0.25" \
  --sensitivity-target 0.90 \
  --bootstrap \
  --save-png \
  --verbose
```

**Comparison Options:**
- `--model1-name`, `--model2-name`: Model identifiers
- `--model1-type`, `--model2-type`: Model types
- `--purpose`: Comparison purpose (model_selection, validation, research, etc.)
- `--analyst`: Analyst name for metadata
- `--notes`: Additional comparison notes

##### 📊 **Model Comparison - Multi-Model File**

Compare two models from a single file containing a `model_name` column.

```bash
# Compare models from multi-model file
evakit compare-multi predictions.csv "Model_A" "Model_B" \
  --output-dir "comparison_results/" \
  --model1-type "xgboost" \
  --model2-type "lightgbm" \
  --purpose "validation" \
  --bootstrap \
  --verbose
```

##### 🔧 **Common Options Across Commands**

**Performance & Output:**
- `--bootstrap`: Enable bootstrap confidence intervals (slower but more robust)
- `--save-png` / `--no-png`: Save plots as PNG files
- `--verbose, -v`: Enable detailed logging and progress information

**Analysis Configuration:**
- `--thresholds`: Decision thresholds for evaluation (comma-separated)
- `--sensitivity-target`: Target sensitivity for optimal threshold finding
- `--bins`: Number of bins for calibration analysis
- `--dca-max`: Maximum threshold for decision curve analysis
- `--hosmer-lemeshow`: Perform Hosmer-Lemeshow goodness-of-fit test

**Examples for Different Use Cases:**

```bash
# Quick model validation
evakit evaluate model_predictions.csv --model-name "QuickTest"

# Production model evaluation with full analysis
evakit evaluate model_predictions.csv \
  --model-name "Production_Model_v3.2" \
  --model-type "xgboost" \
  --bootstrap \
  --hosmer-lemeshow \
  --output-dir "production_eval/"

# Clinical research comparison
evakit compare-dual baseline_model.csv new_model.csv \
  --model1-name "Baseline_Logistic" \
  --model2-name "Enhanced_XGBoost" \
  --purpose "research" \
  --analyst "Clinical Research Team" \
  --bootstrap \
  --sensitivity-target 0.95

# Generate test data for pipeline testing
evakit generate-sample test_data.csv \
  --samples 1000 \
  --prevalence 0.12 \
  --auc 0.78
```

#### Web Interface

```bash
# Launch modern web interface
streamlit run interfaces/web_app.py --server.port 8501
# Then open http://localhost:8501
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
results = pipeline.run_complete_evaluation(df, metadata)
```

#### GUI Application

```bash
# Launch desktop GUI application
python interfaces/gui_app.py
```

---

## Data Requirements

### 📊 Required Columns
| Column | Description | Type | Range |
|--------|-------------|------| ------|
| `predicted` | Model predictions | Float/Int | 0-1 (probabilities) or 0/1 (binary) |
| `actual` | Ground truth outcomes | Integer | 0/1 (binary outcomes) |

### 📋 Optional Columns  
| Column | Description | Usage |
|--------|-------------|-------|
| `id` | Unique identifiers | Auto-generated if missing |
| `model_name` | Model identifier | Required for multi-model comparisons |

### 💡 Example Data Format
```csv
id,predicted,actual
1,0.23,0
2,0.78,1
3,0.45,0
4,0.91,1
```

**Supported file formats**: CSV, Parquet

---

## Usage Guide

### 🔄 Pipeline Workflows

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

### 📋 Pipeline Selection Guide

| **Use Case** | **Pipeline** | **Input Format** | **Best For** |
|-------------|-------------|------------------|--------------|
| Model validation | Single Model | `predictions.csv` | Initial model assessment |
| A/B testing | Dual Comparison | Two separate CSVs | Comparing two specific models |
| Two-model comparison | Multi-Model File | One CSV with `model_name` column | Comparing 2 models on same dataset |

**Decision Thresholds**: EvaKit uses configurable decision thresholds (default: [0.10, 0.15, 0.20, 0.40, 0.60, 0.80]) as a core feature for threshold-based metrics, clinical impact analysis, and interactive visualizations.

---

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

---

## Configuration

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

---

## Output & Results

### 📁 Output Artifacts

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

### ⚡ Performance Considerations

| Dataset Size | Recommendations | Memory Usage |
|-------------|----------------|---------------|
| **Small** (<1K samples) | All features enabled | 50-200 MB |
| **Medium** (1K-10K) | Standard configuration | 200-500 MB |
| **Large** (>10K) | Disable bootstrap for speed | 500 MB - 2 GB |

### 🔒 Privacy & Security

**Local Execution**
- ✅ No data upload - all processing occurs locally
- ✅ No external APIs - self-contained analysis
- ✅ No PHI logging - only computational metadata

**Data Handling**
- ✅ Automatic cleanup of temporary files
- ✅ User-controlled exports
- ✅ Audit trail with Git SHA and timestamps

### 🏥 Clinical & Regulatory Context

**Intended Use**
- Model validation for clinical prediction models
- Performance monitoring in deployment
- Regulatory submission support (IVD/SaMD)
- Comparative effectiveness research

**Important Limitations**
- ⚠️ Not a medical device - for research and validation only
- ⚠️ Expert interpretation required - clinical context essential
- ⚠️ External validation recommended - multiple sites/populations
- ⚠️ Human oversight required - AI-assisted, not autonomous

---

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

### 🔧 Troubleshooting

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

---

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

---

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

---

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

---

## Support

| Resource | Description |
|----------|-------------|
| 📚 **Documentation** | See `/docs` directory for detailed guides |
| 🐛 **Bug Reports** | GitHub Issues for bug reports |
| 💬 **Questions** | GitHub Discussions for questions |
| 📧 **Email** | [support@evakit.org](mailto:support@evakit.org) |

---

> **⚠️ Important Notice**: EvaKit is designed for research and validation purposes. Always consult with clinical experts and follow local regulations for healthcare AI applications.
