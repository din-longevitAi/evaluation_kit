# EvaKit - Universal Model Evaluation Pipeline

A comprehensive, production-ready evaluation pipeline for binary classification models. EvaKit provides standardized metrics, visualizations, and reports with minimal configuration.

## Features

- 🔍 **Comprehensive Validation**: Automatic data quality checks and preprocessing
- 📊 **Rich Metrics**: ROC AUC, PR AUC, calibration, threshold analysis, decision curves
- 📈 **Interactive Visualizations**: Plotly-based charts with HTML and PNG export
- 🎯 **Threshold Optimization**: Find optimal thresholds based on sensitivity targets
- 🔄 **Multi-Model Comparison**: Compare multiple models on the same dataset
- 🌐 **Web Interface**: User-friendly Streamlit app with drag-and-drop file upload
- 📝 **Detailed Reports**: HTML reports with narratives and embedded visualizations

## Installation

### Using Poetry (recommended)

```bash
# Clone the repository
git clone https://github.com/yourusername/evakit.git
cd evakit

# Install with Poetry
poetry install

# Activate the virtual environment
poetry shell
```

### Using pip

```bash
pip install -e .
```

## Quick Start

### 1. Generate Sample Data

```bash
# Generate sample data with continuous predictions
python scripts/generate_sample_data.py --n-samples 10000 --output sample_data.csv

# Generate sample data with binary predictions
python scripts/generate_sample_data.py --prediction-type binary --output binary_data.csv

# Generate multi-model comparison data
python scripts/generate_sample_data.py --multi-model --n-models 3 --output multi_model.csv
```

### 2. Web Interface (Recommended)

```bash
# Launch the Streamlit web app
streamlit run src/evakit/web_app.py
```

Then:
1. Open your browser to http://localhost:8501
2. Fill in model information in the sidebar
3. Drag and drop your CSV/Parquet file
4. Review validation results
5. Click "Start Evaluation" to generate reports

### 3. Command Line Interface

```bash
# Basic evaluation
evakit evaluate --input sample_data.csv --output-dir results/

# With custom thresholds
evakit evaluate \
  --input sample_data.csv \
  --output-dir results/ \
  --thresholds 0.05,0.10,0.15,0.20 \
  --sens-target 0.95

# Multi-model comparison
evakit evaluate \
  --input multi_model.csv \
  --output-dir results/ \
  --model-column model_name
```

### 4. Python API

```python
import pandas as pd
from evakit.validators import DataValidator
from evakit.config import EvalConfig, ModelMetadata

# Load your data
df = pd.read_csv("predictions.csv")

# Validate data
validator = DataValidator()
validated_df, validation_result = validator.validate(df)

if validation_result.is_valid:
    print(f"✅ Data validated: {validation_result.n_samples} samples")
    print(f"Prevalence: {validation_result.prevalence:.1%}")
else:
    print("❌ Validation errors:")
    for error in validation_result.errors:
        print(f"  - {error}")
```

## Input Data Format

### Required Columns
- `predicted`: Predicted probabilities [0,1] or binary predictions {0,1}
- `actual`: True outcomes {0,1}

### Optional Columns
- `id`: Unique identifier (auto-generated if missing)
- `model_name`: Model identifier for multi-model comparison

### Example Data Structure

```csv
id,predicted,actual
1,0.234,0
2,0.678,1
3,0.456,0
```

## Output Files

The pipeline generates:

```
results/
├── metrics_summary.json       # All scalar metrics
├── threshold_table.csv        # Metrics at each threshold
├── calibration_deciles.csv    # Calibration by decile
├── decision_curve.csv         # Decision curve data
├── plots/
│   ├── roc.html / .png       # ROC curve
│   ├── pr.html / .png        # Precision-Recall curve
│   ├── calibration.html      # Calibration plot
│   ├── score_dist.html       # Score distributions
│   └── decision_curve.html   # Decision curve
└── report.html               # Complete evaluation report
```

## Metrics Explained

### Discrimination
- **ROC AUC**: Area under ROC curve (0.5 = random, 0.8+ = good)
- **PR AUC**: Area under Precision-Recall curve (compare to prevalence baseline)

### Calibration
- **Brier Score**: Mean squared difference between predicted and actual (lower is better)
- **Calibration Intercept**: Systematic over/under-prediction (ideal = 0)
- **Calibration Slope**: Spread of predictions (ideal = 1)

### Threshold Metrics
- **Sensitivity (Recall)**: True positive rate
- **Specificity**: True negative rate
- **PPV (Precision)**: Positive predictive value
- **NPV**: Negative predictive value
- **Youden's J**: Balance of sensitivity and specificity

### Decision Analysis
- **Net Benefit**: Clinical utility at different threshold probabilities
- **THRESH_SENS95**: Threshold achieving 95% sensitivity

## Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src/evakit --cov-report=html

# Run specific test file
pytest tests/test_validators.py -v
```

## Development

```bash
# Format code
black src/ tests/

# Lint code
ruff check src/ tests/

# Type checking
mypy src/
```

## Architecture

```
┌─────────────┐     ┌──────────────┐     ┌────────────┐
│   Web UI    │────▶│  Validator   │────▶│   Metrics  │
│ (Streamlit) │     │              │     │            │
└─────────────┘     └──────────────┘     └────────────┘
       │                                         │
       │                                         ▼
       │            ┌──────────────┐     ┌────────────┐
       └───────────▶│   Reports    │◀────│    Plots   │
                    │    (HTML)    │     │  (Plotly)  │
                    └──────────────┘     └────────────┘
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes with tests
4. Run the test suite
5. Submit a pull request

## License

MIT License - see LICENSE file for details

## Citation

If you use EvaKit in your research, please cite:

```bibtex
@software{evakit,
  title = {EvaKit: Universal Model Evaluation Pipeline},
  year = {2024},
  url = {https://github.com/yourusername/evakit}
}
```