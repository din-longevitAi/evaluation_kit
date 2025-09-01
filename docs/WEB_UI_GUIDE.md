# EvaKit Web UI Guide

## Overview

EvaKit includes a modern, user-friendly web interface built with Streamlit that provides all the functionality of the command-line interface through an intuitive drag-and-drop interface.

## Quick Start

### 1. Install Dependencies

```bash
# Navigate to project directory
cd /path/to/evaluation_kit

# Install with Poetry (recommended)
poetry install

# Or install with pip
pip install -e .
```

### 2. Run the Web Interface

**Local Development (No Password):**
```bash
# Using Poetry
poetry run streamlit run web_app.py --server.port 8501

# Or directly
streamlit run web_app.py --server.port 8501
```

**Production with Password Protection:**
```bash
# Create Streamlit secrets file
mkdir -p .streamlit
echo 'app_password = "your_secure_password_here"' > .streamlit/secrets.toml

# Run with password protection
poetry run streamlit run web_app.py --server.port 8501
```

### 3. Access the Interface

Open your browser and navigate to: `http://localhost:8501`

## Features

### 📁 File Upload
- **Drag and Drop**: Simply drag your CSV or Parquet file into the upload area
- **Browse Files**: Click to browse and select files from your computer
- **Supported Formats**: CSV and Parquet files
- **Required Columns**: `predicted` and `actual`
- **Optional Columns**: `id` (auto-generated if missing), `model_name` (for comparisons)

### 📋 Model Information
- **Model Name**: Unique identifier for your model
- **Model Type**: Select from various ML algorithm types
- **Version**: Track model versions
- **Training Dataset**: Description of training data
- **Features**: List of model features/variables
- **Notes**: Additional model information

### ⚙️ Evaluation Configuration
- **Decision Thresholds**: Customize thresholds for evaluation
- **Sensitivity Target**: Set target sensitivity (e.g., 95%)
- **Calibration Bins**: Number of bins for calibration analysis
- **Bootstrap Options**: Enable confidence intervals
- **Advanced Calibration Tests**: Optional statistical tests

### 🔍 Analysis Types

**Single Model Evaluation:**
- Comprehensive discrimination analysis (ROC/PR curves)
- Calibration assessment and reliability plots
- Clinical utility analysis with decision curves
- Threshold analysis for clinical decision-making
- Interactive visualizations and HTML report

**Model Comparison:**
- Automatic detection of multi-model files
- Statistical significance testing (DeLong test)
- Side-by-side performance comparison
- Difference visualization and clinical interpretation

### 📥 Results and Downloads
- **Interactive Metrics**: Real-time display of key performance metrics
- **JSON Downloads**: Complete results in structured format
- **File Management**: Organized output directories with timestamps
- **Report Generation**: Comprehensive HTML reports with visualizations

## Configuration Options

### Password Protection
To enable password protection for production deployments:

1. Create `.streamlit/secrets.toml`:
```toml
app_password = "your_secure_password"
```

2. Users will be prompted to enter the password before accessing the interface.

### Custom Port
To run on a different port:
```bash
streamlit run web_app.py --server.port 9999
```

### Network Access
To allow access from other devices on your network:
```bash
streamlit run web_app.py --server.address 0.0.0.0 --server.port 8501
```

## Sample Data

The web interface includes a built-in sample data generator:
1. Click "📥 Generate Sample Data" in the sidebar
2. Download the generated CSV file
3. Use it to test all EvaKit features

## Troubleshooting

### Common Issues

**Import Errors:**
- Ensure all dependencies are installed: `poetry install`
- Check that you're in the correct directory

**File Upload Issues:**
- Verify file format is CSV or Parquet
- Check that required columns (`predicted`, `actual`) are present
- Ensure data types are correct (numeric predictions, binary outcomes)

**Performance Issues:**
- Disable bootstrap confidence intervals for faster execution
- Reduce the number of calibration tests
- Use smaller datasets for initial testing

**Password Not Working:**
- Check `.streamlit/secrets.toml` file exists and has correct format
- Verify password is properly quoted in the secrets file
- Restart the Streamlit server after changing secrets

### Getting Help

1. Check the console output for detailed error messages
2. Review the data validation warnings in the UI
3. Consult the main README.md for additional documentation
4. Use the sample data generator to verify the system is working

## Security Notes

- All processing is done locally on your machine
- No data is transmitted to external servers
- Password protection is recommended for shared environments
- Results are saved locally in the `./results/` directory

## Integration with CLI

The web interface provides the same functionality as the CLI commands:
- `evakit evaluate` → Single Model Evaluation in Web UI
- `evakit compare-dual` → Model Comparison with separate files
- `evakit compare-multi` → Model Comparison with multi-model file

Results from both interfaces are compatible and use identical analysis methods.
