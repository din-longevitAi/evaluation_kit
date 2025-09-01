"""Streamlit web interface for the evaluation pipeline."""

import io
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional, List

import pandas as pd
import streamlit as st

from config import (
    EvalConfig, ModelMetadata, ModelType, PredictionType, 
    CalibrationTestConfig, ComparisonMetadata, ComparisonType
)
from validators import DataValidator
from evaluation_pipeline import EvaluationPipeline
from comparison_pipeline import ComparisonPipeline

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page config
st.set_page_config(
    page_title="EvaKit - Model Evaluation Pipeline",
    page_icon="📊",
    layout="wide",
)


def load_data(uploaded_file) -> Optional[pd.DataFrame]:
    """Load data from uploaded file."""
    try:
        if uploaded_file.name.endswith(".parquet"):
            df = pd.read_parquet(uploaded_file)
        elif uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            st.error("Unsupported file format. Please upload CSV or Parquet file.")
            return None
        return df
    except Exception as e:
        st.error(f"Error loading file: {str(e)}")
        return None


def create_model_metadata_form() -> Optional[ModelMetadata]:
    """Create a form for model metadata input."""
    st.subheader("📋 Model Information")
    
    # Initialize session state for model metadata
    if 'model_metadata' not in st.session_state:
        st.session_state.model_metadata = None
    if 'metadata_submitted' not in st.session_state:
        st.session_state.metadata_submitted = False
    
    # If already submitted, show summary and edit option
    if st.session_state.metadata_submitted and st.session_state.model_metadata:
        st.success(f"✅ Model information saved for '{st.session_state.model_metadata.name}'")
        
        with st.expander("📋 Model Information Summary", expanded=False):
            st.write(f"**Name:** {st.session_state.model_metadata.name}")
            st.write(f"**Type:** {st.session_state.model_metadata.model_type.value.replace('_', ' ').title()}")
            if st.session_state.model_metadata.version:
                st.write(f"**Version:** {st.session_state.model_metadata.version}")
            if st.session_state.model_metadata.training_dataset:
                st.write(f"**Training Dataset:** {st.session_state.model_metadata.training_dataset}")
            if st.session_state.model_metadata.features:
                st.write(f"**Features:** {', '.join(st.session_state.model_metadata.features[:5])}{'...' if len(st.session_state.model_metadata.features) > 5 else ''}")
        
        if st.button("✏️ Edit Model Information"):
            st.session_state.metadata_submitted = False
            st.rerun()
        
        return st.session_state.model_metadata
    
    # Show form for new input
    with st.form("model_metadata_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            model_name = st.text_input(
                "Model Name*", 
                placeholder="e.g., CVD_Risk_Model_v2.1",
                help="Unique identifier for this model"
            )
            
            model_type = st.selectbox(
                "Model Type",
                options=[t.value for t in ModelType],
                format_func=lambda x: x.replace('_', ' ').title(),
                help="Type of machine learning algorithm used"
            )
            
            version = st.text_input(
                "Model Version",
                placeholder="e.g., 2.1.0",
                help="Version number or identifier"
            )
        
        with col2:
            training_dataset = st.text_area(
                "Training Dataset",
                placeholder="e.g., UK Biobank 2019-2022, N=450k",
                help="Description of the dataset used to train the model",
                height=100
            )
            
            notes = st.text_area(
                "Additional Notes",
                placeholder="Any additional information about the model...",
                help="Optional notes about model characteristics, limitations, etc.",
                height=100
            )
        
        # Features section
        st.subheader("Features Used")
        features_input = st.text_area(
            "Model Features",
            placeholder="Enter features one per line or comma-separated:\nage\ngender\nsmoking_status\nsbp\ndbp\ntotal_cholesterol",
            help="List the features/variables used in the model",
            height=120
        )
        
        submitted = st.form_submit_button("💾 Save Model Information", use_container_width=True)
        
        if submitted:
            if not model_name:
                st.error("Model name is required!")
                return None
            
            # Process features
            features = None
            if features_input.strip():
                # Handle both comma-separated and line-separated input
                if ',' in features_input:
                    features = [f.strip() for f in features_input.split(',') if f.strip()]
                else:
                    features = [f.strip() for f in features_input.split('\n') if f.strip()]
            
            metadata = ModelMetadata(
                name=model_name,
                model_type=ModelType(model_type),
                features=features,
                training_dataset=training_dataset if training_dataset else None,
                version=version if version else None,
                notes=notes if notes else None,
                evaluation_date=datetime.now()
            )
            
            # Store in session state
            st.session_state.model_metadata = metadata
            st.session_state.metadata_submitted = True
            st.rerun()
    
    return None


def create_evaluation_config_form() -> Optional[EvalConfig]:
    """Create a form for evaluation configuration."""
    st.subheader("⚙️ Evaluation Configuration")
    
    # Initialize session state for config
    if 'eval_config' not in st.session_state:
        st.session_state.eval_config = None
    if 'config_submitted' not in st.session_state:
        st.session_state.config_submitted = False
    
    # If already submitted, show summary and edit option
    if st.session_state.config_submitted and st.session_state.eval_config:
        st.success("✅ Configuration saved!")
        
        with st.expander("⚙️ Configuration Summary", expanded=False):
            config = st.session_state.eval_config
            st.write(f"**Thresholds:** {', '.join(map(str, config.thresholds))}")
            st.write(f"**Sensitivity Target:** {config.sensitivity_target:.2f}")
            st.write(f"**Calibration Bins:** {config.n_bins}")
            st.write(f"**Bootstrap Enabled:** {config.bootstrap_enabled}")
        
        if st.button("✏️ Edit Configuration"):
            st.session_state.config_submitted = False
            st.rerun()
        
        return st.session_state.eval_config
    
    # Show configuration form
    with st.expander("📊 Threshold and Calibration Settings", expanded=True):
        col1, col2 = st.columns(2)
        
        with col1:
            # Custom thresholds
            threshold_input = st.text_input(
                "Decision Thresholds",
                value="0.05, 0.075, 0.10, 0.15, 0.20",
                help="Comma-separated list of thresholds to evaluate",
                key="threshold_input"
            )
            
            # Process thresholds
            try:
                thresholds = [float(t.strip()) for t in threshold_input.split(',')]
            except ValueError:
                st.error("Invalid threshold format. Use comma-separated decimals.")
                thresholds = [0.05, 0.075, 0.10, 0.15, 0.20]
            
            sensitivity_target = st.slider(
                "Sensitivity Target",
                min_value=0.80,
                max_value=0.99,
                value=0.95,
                step=0.01,
                format="%.2f",
                help="Target sensitivity for threshold selection (e.g., 0.95 = miss ≤5% of cases)",
                key="sensitivity_target"
            )
        
        with col2:
            n_bins = st.slider(
                "Number of Calibration Bins",
                min_value=5,
                max_value=20,
                value=10,
                help="Number of bins for calibration analysis (deciles = 10)",
                key="n_bins"
            )
            
            save_png = st.checkbox(
                "Save Plots as PNG",
                value=True,
                help="Save plots as PNG files in addition to interactive HTML",
                key="save_png"
            )
    
    # Information about comprehensive analysis
    with st.expander("📊 Comprehensive Analysis Included", expanded=False):
        st.info("""
        **All advanced calibration metrics are automatically included:**
        
        **Essential Metrics:**
        • Expected Calibration Error (ECE) & Maximum Calibration Error (MCE)
        • Brier Score Decomposition (Reliability, Resolution)
        • Spiegelhalter Statistical Test with p-values
        • Cox Calibration Test (Intercept & Slope Analysis)
        
        **Advanced Metrics:**
        • Integrated Calibration Index (ICI) - Overall consistency measure
        • Risk-Stratified Calibration - Performance across risk quartiles
        • Bootstrap Confidence Intervals (1000 samples)
        
        **Fixed Settings:** DCA Max Threshold = 1.0, Bootstrap Enabled, Verbose Output
        """)

    # Save configuration button
    if st.button("💾 Save Configuration", type="primary", use_container_width=True):
        # Create comprehensive calibration configuration with all advanced metrics enabled
        calibration_config = CalibrationTestConfig(
            # Essential tests
            ece=True,                    # Expected Calibration Error
            mce=True,                    # Maximum Calibration Error  
            brier_decomposition=True,    # Brier decomposition analysis
            spiegelhalter=True,          # Spiegelhalter statistical test
            cox_calibration=True,        # Cox Calibration test
            
            # Advanced tests  
            ici=True,                    # Integrated Calibration Index
            risk_stratified=True,        # Risk-stratified calibration analysis
            
            # Bootstrap settings
            bootstrap_cis=True,
            n_bootstraps=1000,
            bootstrap_confidence=0.95,
            bootstrap_seed=42,
        )
        
        config = EvalConfig(
            thresholds=thresholds,
            sensitivity_target=sensitivity_target,
            dca_max_threshold=1.0,  # Fixed to 1.0
            n_bins=n_bins,
            hosmer_lemeshow_test=True,  # Enable by default
            bootstrap_enabled=True,     # Enable by default
            save_plots_as_png=save_png,
            verbose=True,              # Enable by default
            generate_report=True,       # Enable HTML report generation
            calibration_tests=calibration_config,  # Comprehensive calibration metrics
        )
        
        # Store in session state
        st.session_state.eval_config = config
        st.session_state.config_submitted = True
        st.rerun()
    
    return None


def create_dual_model_metadata_forms() -> tuple[Optional[ModelMetadata], Optional[ModelMetadata], Optional[ComparisonMetadata]]:
    """Create detailed metadata forms for both models in dual comparison."""
    st.subheader("📊 Model Information")
    
    # Initialize session state
    for key in ['model1_metadata', 'model2_metadata', 'comparison_metadata', 'dual_metadata_submitted']:
        if key not in st.session_state:
            st.session_state[key] = None
    
    if st.session_state.get('dual_metadata_submitted', False):
        st.success("✅ All model information saved")
        
        # Show summary for both models
        col1, col2 = st.columns(2)
        with col1:
            with st.expander("📋 Model 1 Summary", expanded=False):
                meta1 = st.session_state.model1_metadata
                if meta1:
                    st.write(f"**Name:** {meta1.name}")
                    st.write(f"**Type:** {meta1.model_type.value}")
                    if meta1.training_dataset:
                        st.write(f"**Training Data:** {meta1.training_dataset}")
                        
        with col2:
            with st.expander("📋 Model 2 Summary", expanded=False):
                meta2 = st.session_state.model2_metadata
                if meta2:
                    st.write(f"**Name:** {meta2.name}")
                    st.write(f"**Type:** {meta2.model_type.value}")
                    if meta2.training_dataset:
                        st.write(f"**Training Data:** {meta2.training_dataset}")
        
        with st.expander("📊 Comparison Study Summary", expanded=False):
            comp = st.session_state.comparison_metadata
            if comp:
                st.write(f"**Study:** {comp.study_name}")
                st.write(f"**Description:** {comp.dataset_description}")
        
        if st.button("✏️ Edit Model Information"):
            st.session_state.dual_metadata_submitted = False
            st.rerun()
            
        return st.session_state.model1_metadata, st.session_state.model2_metadata, st.session_state.comparison_metadata
    
    # Create forms for both models
    with st.form("dual_model_metadata_form"):
        st.markdown("### Model Information")
        
        col1, col2 = st.columns(2)
        
        # Model 1 metadata
        with col1:
            st.markdown("#### 📊 Model 1")
            model1_name = st.text_input("Model 1 Name", value="Model A", key="m1_name")
            model1_type = st.selectbox("Model 1 Type", options=list(ModelType), key="m1_type")
            model1_features = st.text_area("Model 1 Features (one per line)", key="m1_features", help="List key features used by this model")
            model1_training = st.text_input("Model 1 Training Dataset", key="m1_training")
            model1_version = st.text_input("Model 1 Version", key="m1_version")
            model1_notes = st.text_area("Model 1 Notes", key="m1_notes")
        
        # Model 2 metadata  
        with col2:
            st.markdown("#### 📊 Model 2")
            model2_name = st.text_input("Model 2 Name", value="Model B", key="m2_name")
            model2_type = st.selectbox("Model 2 Type", options=list(ModelType), key="m2_type")
            model2_features = st.text_area("Model 2 Features (one per line)", key="m2_features", help="List key features used by this model")
            model2_training = st.text_input("Model 2 Training Dataset", key="m2_training")
            model2_version = st.text_input("Model 2 Version", key="m2_version")
            model2_notes = st.text_area("Model 2 Notes", key="m2_notes")
        
        # Comparison study information
        st.markdown("#### 📈 Comparison Study")
        study_name = st.text_input(
            "Study/Comparison Name",
            value=f"Comparison Study {datetime.now().strftime('%Y%m%d')}",
            help="Name for this comparison study"
        )
        
        dataset_description = st.text_area(
            "Dataset Description",
            value="Model comparison on evaluation dataset",
            help="Brief description of the datasets being compared"
        )
        
        submitted = st.form_submit_button("💾 Save All Model Information", use_container_width=True)
        
        if submitted:
            # Create Model 1 metadata
            model1_features_list = [f.strip() for f in model1_features.split('\n') if f.strip()] if model1_features else None
            model1_metadata = ModelMetadata(
                name=model1_name,
                model_type=model1_type,
                features=model1_features_list,
                training_dataset=model1_training if model1_training else None,
                version=model1_version if model1_version else None,
                notes=model1_notes if model1_notes else None
            )
            
            # Create Model 2 metadata
            model2_features_list = [f.strip() for f in model2_features.split('\n') if f.strip()] if model2_features else None
            model2_metadata = ModelMetadata(
                name=model2_name,
                model_type=model2_type,
                features=model2_features_list,
                training_dataset=model2_training if model2_training else None,
                version=model2_version if model2_version else None,
                notes=model2_notes if model2_notes else None
            )
            
            # Create comparison metadata
            comparison_metadata = ComparisonMetadata(
                comparison_type=ComparisonType.DUAL_FILE,
                model1_name=model1_name,
                model2_name=model2_name,
                study_name=study_name,
                dataset_description=dataset_description
            )
            
            # Store in session state
            st.session_state.model1_metadata = model1_metadata
            st.session_state.model2_metadata = model2_metadata
            st.session_state.comparison_metadata = comparison_metadata
            st.session_state.dual_metadata_submitted = True
            st.rerun()
    
    return None, None, None


def display_data_preview(df: pd.DataFrame, validation_result, show_header: bool = True):
    """Display data preview and validation results."""
    if show_header:
        st.subheader("📊 Data Preview")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.dataframe(df.head(10), use_container_width=True)
    
    with col2:
        # Summary statistics
        st.metric("Total Samples", f"{validation_result.n_samples:,}")
        st.metric("Events", f"{validation_result.n_events:,}")
        st.metric("Prevalence", f"{validation_result.prevalence:.1%}")
        
        if validation_result.prediction_type == PredictionType.BINARY:
            st.info("🔍 Detected **binary predictions** (0/1)")
        else:
            st.info("🔍 Detected **continuous predictions** (probabilities)")
        
        if validation_result.has_model_column:
            st.info(f"🏷️ **Multi-model data** detected: {validation_result.unique_models}")
    
    # Warnings and errors
    if validation_result.warnings:
        st.warning("⚠️ **Warnings:**")
        for warning in validation_result.warnings:
            st.write(f"• {warning}")
    
    if validation_result.errors:
        st.error("❌ **Errors:**")
        for error in validation_result.errors:
            st.write(f"• {error}")


def check_password():
    """Check if user has entered correct password."""
    def password_entered():
        """Check if password is correct."""
        try:
            # Try to get password from secrets, fall back to default
            app_password = st.secrets.get("app_password", "evakit2024")
        except Exception:
            # No secrets file configured, use default password
            app_password = "evakit2024"
            
        if st.session_state["password"] == app_password:
            st.session_state["password_correct"] = True
            del st.session_state["password"]  # Don't store password
        else:
            st.session_state["password_correct"] = False

    # Check if password protection is enabled
    try:
        # Try to access secrets to see if password protection is configured
        has_secrets = "app_password" in st.secrets
        password_required = True
    except Exception:
        # No secrets file - check if we want to require password anyway
        # For development, make password optional
        password_required = False
        
    if not password_required:
        # Skip password check for development
        return True

    if "password_correct" not in st.session_state:
        # First run, show input for password
        st.text_input(
            "🔐 Enter Password", 
            type="password", 
            on_change=password_entered, 
            key="password",
            placeholder="Enter access password (default: evakit2024)"
        )
        st.info("Please enter the password to access EvaKit.")
        return False
    elif not st.session_state["password_correct"]:
        # Password not correct, show input + error
        st.text_input(
            "🔐 Enter Password", 
            type="password", 
            on_change=password_entered, 
            key="password",
            placeholder="Enter access password (default: evakit2024)"
        )
        st.error("❌ Incorrect password. Please try again.")
        return False
    else:
        # Password correct
        return True


def main():
    """Main Streamlit app."""
    # Check password first
    if not check_password():
        return
    
    st.title("🔬 EvaKit - Universal Model Evaluation Pipeline")
    st.markdown(
        """
        Upload your model predictions and get comprehensive evaluation metrics, 
        visualizations, and insights. Supports both **binary** and **continuous** predictions.
        """
    )
    
    # Sidebar for navigation
    with st.sidebar:
        st.header("📋 Evaluation Steps")
        st.markdown("""
        1. **Upload Data** - CSV or Parquet file
        2. **Model Info** - Describe your model  
        3. **Configure** - Set evaluation parameters
        4. **Run Analysis** - Generate comprehensive report
        """)
        
        st.divider()
        
        # Sample data download
        st.subheader("🎯 Sample Data")
        if st.button("📥 Generate Sample Data", use_container_width=True):
            # Generate sample data for testing
            from scripts.generate_sample_data import generate_realistic_sample_data
            sample_df = generate_realistic_sample_data(n_samples=1000, random_seed=42)
            
            # Convert to CSV for download
            csv = sample_df.to_csv(index=False)
            st.download_button(
                label="📄 Download Sample CSV",
                data=csv,
                file_name="sample_evaluation_data.csv",
                mime="text/csv",
                use_container_width=True
            )
    
    # Main content area
    st.header("1️⃣ Analysis Mode")
    
    # Analysis mode selection
    analysis_mode = st.radio(
        "Choose analysis type:",
        ("🔍 Single Model Evaluation", "⚖️ Dual Model Comparison"),
        help="Single: Evaluate one model. Comparison: Compare two separate model files."
    )
    
    st.header("2️⃣ Data Upload")
    
    if analysis_mode == "🔍 Single Model Evaluation":
        uploaded_file = st.file_uploader(
            "📁 Choose your evaluation data file",
            type=["csv", "parquet"],
            help="Drag and drop or browse for a CSV or Parquet file with 'predicted' and 'actual' columns.",
            accept_multiple_files=False,
            key="single_file"
        )
        uploaded_file2 = None
    else:
        st.info("Upload two separate model prediction files for comparison")
        col1, col2 = st.columns(2)
        with col1:
            uploaded_file = st.file_uploader(
                "📁 Model 1 Data File",
                type=["csv", "parquet"],
                help="First model's predictions with 'predicted' and 'actual' columns.",
                accept_multiple_files=False,
                key="model1_file"
            )
        with col2:
            uploaded_file2 = st.file_uploader(
                "📁 Model 2 Data File", 
                type=["csv", "parquet"],
                help="Second model's predictions with 'predicted' and 'actual' columns.",
                accept_multiple_files=False,
                key="model2_file"
            )
    
    # Handle file uploads based on analysis mode
    if analysis_mode == "🔍 Single Model Evaluation" and uploaded_file is not None:
        # Single model evaluation
        with st.spinner("Loading data..."):
            df = load_data(uploaded_file)
        
        if df is not None:
            # Validate data
            validator = DataValidator(add_id_if_missing=True)
            processed_df, validation_result = validator.validate(df)
            
            # Display data preview and validation results
            display_data_preview(processed_df, validation_result)
            
            if validation_result.is_valid:
                st.success("✅ Data validation passed!")
                
                # Store processed data in session state
                st.session_state.processed_df = processed_df
                st.session_state.validation_result = validation_result
                
                # Step 2: Model metadata
                st.header("2️⃣ Model Information")
                metadata = create_model_metadata_form()
                
                # Step 3: Configuration (always show if metadata exists)
                if st.session_state.get('metadata_submitted', False):
                    st.header("3️⃣ Evaluation Configuration") 
                    config = create_evaluation_config_form()
                    
                    # Step 4: Run evaluation (show if both metadata and config exist)
                    if st.session_state.get('config_submitted', False):
                        st.header("4️⃣ Run Evaluation")
                        
                        # Check for multi-model capability
                        if validation_result.has_model_column:
                            st.info("🏷️ **Multi-model data detected!** You can compare two models from this file.")
                            
                            # Model comparison section
                            st.subheader("🔄 Model Comparison")
                            
                            unique_models = validation_result.unique_models
                            if len(unique_models) >= 2:
                                col1, col2 = st.columns(2)
                                with col1:
                                    model1_name = st.selectbox("First Model", unique_models, key="model1")
                                with col2:
                                    model2_name = st.selectbox("Second Model", 
                                        [m for m in unique_models if m != model1_name], key="model2")
                                
                                if st.button("🔄 Compare Models", type="primary", use_container_width=True):
                                    run_model_comparison(processed_df, model1_name, model2_name, 
                                                       st.session_state.model_metadata, st.session_state.eval_config)
                            else:
                                st.warning("Need at least 2 unique models for comparison.")
                        
                        if st.button("🚀 Start Single Model Evaluation", type="primary", use_container_width=True):
                            with st.spinner("Running comprehensive evaluation..."):
                                results, results_file, output_dir = run_single_evaluation(
                                    processed_df, st.session_state.model_metadata, 
                                    st.session_state.eval_config, validation_result
                                )
                                
                            if results:
                                display_evaluation_results(results, results_file, output_dir, st.session_state.model_metadata)
            else:
                st.error("❌ Data validation failed. Please fix the errors above before proceeding.")
    elif analysis_mode == "⚖️ Dual Model Comparison" and uploaded_file is not None and uploaded_file2 is not None:
        # Dual file comparison
        with st.spinner("Loading both model files..."):
            df1 = load_data(uploaded_file)
            df2 = load_data(uploaded_file2)
        
        if df1 is not None and df2 is not None:
            # Validate both datasets
            validator = DataValidator(add_id_if_missing=True)
            processed_df1, validation_result1 = validator.validate(df1)
            processed_df2, validation_result2 = validator.validate(df2)
            
            # Display validation results for both files
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("📊 Model 1 Data Preview")
                display_data_preview(processed_df1, validation_result1, show_header=False)
            with col2:
                st.subheader("📊 Model 2 Data Preview") 
                display_data_preview(processed_df2, validation_result2, show_header=False)
            
            # Only proceed if both validations passed
            if validation_result1.is_valid and validation_result2.is_valid:
                # Step 3: Detailed model metadata forms
                if not st.session_state.get('dual_metadata_submitted', False):
                    st.header("3️⃣ Model Information")
                    model1_meta, model2_meta, comparison_meta = create_dual_model_metadata_forms()
                else:
                    # Step 4: Configuration form
                    st.header("4️⃣ Evaluation Configuration")
                    config = create_evaluation_config_form()
                    
                    # Step 5: Run comparison
                    if st.session_state.get('config_submitted', False):
                        st.header("5️⃣ Run Comparison")
                        
                        if st.button("⚖️ Start Model Comparison", type="primary", use_container_width=True):
                            with st.spinner("Running comprehensive model comparison..."):
                                run_dual_file_comparison(processed_df1, processed_df2,
                                                       st.session_state.model1_metadata,
                                                       st.session_state.model2_metadata,
                                                       st.session_state.comparison_metadata,
                                                       st.session_state.eval_config)
            else:
                st.error("❌ One or both datasets failed validation. Please fix the errors above before proceeding.")
    
    elif analysis_mode == "⚖️ Dual Model Comparison":
        st.info("👆 Please upload both model files to proceed with comparison.")
    else:
        # Drag and drop instructions
        st.info("""
        **📁 Drag and drop your CSV or Parquet file here, or click to browse files.**
        
        **Required columns:**
        - `predicted`: Model predictions (0-1 probabilities OR binary 0/1)
        - `actual`: Ground truth outcomes (0/1)
        
        **Optional columns:**
        - `id`: Unique identifier (will be auto-generated if missing)
        - `model_name`: For comparing multiple models on same dataset
        """)
        
        # Show sample data format
        with st.expander("📖 Sample Data Format"):
            sample_data = pd.DataFrame({
                'id': ['ID_001', 'ID_002', 'ID_003', 'ID_004'],
                'predicted': [0.12, 0.89, 0.34, 0.67],
                'actual': [0, 1, 0, 1]
            })
            st.dataframe(sample_data, use_container_width=True)


@st.cache_data
def run_single_evaluation(df: pd.DataFrame, _metadata: ModelMetadata, _config: EvalConfig, _validation_result):
    """Run single model evaluation and display results."""
    try:
        # Create output directory
        output_dir = Path(f"./results/{_metadata.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Update config with proper output directory for report generation
        config_dict = _config.model_dump()
        config_dict['output_dir'] = output_dir
        config_dict['generate_report'] = True  # Ensure HTML report is generated
        config_with_output = EvalConfig(**config_dict)
        
        # Initialize and run evaluation pipeline
        pipeline = EvaluationPipeline(config_with_output)
        
        # Run complete evaluation with report generation
        results = pipeline.run_complete_evaluation(df, _metadata)
        
        # Save results JSON  
        results_file = output_dir / "evaluation_results.json"
        try:
            # Use model_dump with mode='json' for proper serialization
            results_dict = results.model_dump(mode='json')
            with open(results_file, 'w') as f:
                json.dump(results_dict, f, indent=2, default=str)
        except Exception as e:
            logger.warning(f"Could not save JSON results: {e}")
            # Save simplified results instead
            simplified_results = {
                "model_name": _metadata.name,
                "roc_auc": results.discrimination.roc_auc,
                "pr_auc": results.discrimination.pr_auc,
                "brier_score": results.calibration.brier_score,
                "ici": results.calibration.ici,
                "evaluation_completed": True
            }
            with open(results_file, 'w') as f:
                json.dump(simplified_results, f, indent=2)
        
        return results, results_file, output_dir
        
    except Exception as e:
        st.error(f"❌ Evaluation failed: {str(e)}")
        logger.error(f"Evaluation error: {e}")
        return None, None, None


def run_dual_file_comparison(df1: pd.DataFrame, df2: pd.DataFrame,
                            model1_metadata: ModelMetadata, model2_metadata: ModelMetadata,
                            comparison_metadata: ComparisonMetadata, config: EvalConfig):
    """Run dual-file model comparison and display results."""
    try:
        # Create output directory
        output_dir = Path(f"./results/comparison_{comparison_metadata.model1_name}_vs_{comparison_metadata.model2_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create temporary files for dual-file comparison
        file1_path = output_dir / "model1_temp.csv"
        file2_path = output_dir / "model2_temp.csv"
        
        df1.to_csv(file1_path, index=False)
        df2.to_csv(file2_path, index=False)
        
        # Update config for comparison
        config_dict = config.model_dump()
        config_dict['output_dir'] = output_dir
        config_dict['generate_report'] = True
        comparison_config = EvalConfig(**config_dict)
        
        # Initialize comparison pipeline
        pipeline = ComparisonPipeline(comparison_config)
        
        # Run dual-file comparison using the detailed metadata collected from forms
        with st.spinner("Running comprehensive model comparison..."):
            results = pipeline.run_dual_file_comparison(
                model1_file=file1_path,
                model1_metadata=model1_metadata,
                model2_file=file2_path,
                model2_metadata=model2_metadata,
                output_dir=output_dir,
                comparison_metadata=comparison_metadata
            )
        
        # Clean up temporary files
        file1_path.unlink()
        file2_path.unlink()
        
        # Display results
        st.success("✅ **Model comparison completed successfully!**")
        
        # Key metrics comparison
        st.subheader("📊 Performance Comparison")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                "ROC AUC Difference",
                f"{results.model1_results.discrimination.roc_auc - results.model2_results.discrimination.roc_auc:+.3f}",
                f"Model 1: {results.model1_results.discrimination.roc_auc:.3f} vs Model 2: {results.model2_results.discrimination.roc_auc:.3f}"
            )
        with col2:
            st.metric(
                "PR AUC Difference", 
                f"{results.model1_results.discrimination.pr_auc - results.model2_results.discrimination.pr_auc:+.3f}",
                f"Model 1: {results.model1_results.discrimination.pr_auc:.3f} vs Model 2: {results.model2_results.discrimination.pr_auc:.3f}"
            )
        with col3:
            st.metric(
                "Brier Score Difference",
                f"{results.model1_results.calibration.brier_score - results.model2_results.calibration.brier_score:+.3f}",
                f"Model 1: {results.model1_results.calibration.brier_score:.3f} vs Model 2: {results.model2_results.calibration.brier_score:.3f}"
            )
        with col4:
            if results.model1_results.calibration.ici is not None and results.model2_results.calibration.ici is not None:
                st.metric(
                    "ICI Difference",
                    f"{results.model1_results.calibration.ici - results.model2_results.calibration.ici:+.3f}",
                    f"Model 1: {results.model1_results.calibration.ici:.3f} vs Model 2: {results.model2_results.calibration.ici:.3f}"
                )
        
        # Check for HTML report and provide download
        html_files = list(output_dir.glob("*.html"))
        if html_files:
            report_path = html_files[0]
            st.subheader("📄 Comprehensive Comparison Report")
            
            with open(report_path, 'r', encoding='utf-8') as f:
                st.download_button(
                    "📊 Download HTML Comparison Report",
                    data=f.read(),
                    file_name=f"comparison_{comparison_metadata.model1_name}_vs_{comparison_metadata.model2_name}.html",
                    mime="text/html",
                    use_container_width=True
                )
        
        # Results summary
        st.subheader("✅ Analysis Summary")
        st.info(f"""
        **Comprehensive model comparison completed:**
        
        **📊 Models Compared:**
        • {comparison_metadata.model1_name} vs {comparison_metadata.model2_name}
        
        **📈 Calibration Metrics Included:**
        • ICI (Integrated Calibration Index)
        • Spiegelhalter Test Results
        • Cox Calibration Analysis  
        • Risk-Stratified Calibration
        • ECE & MCE Comparisons
        • Bootstrap Confidence Intervals
        """)
        
        st.success(f"📁 **All results saved to:** `{output_dir}`")
        
    except Exception as e:
        st.error(f"❌ Dual comparison failed: {str(e)}")
        logger.error(f"Dual comparison error: {e}")


def display_evaluation_results(results, results_file, output_dir, metadata):
    """Display evaluation results in the UI."""
    if results is None:
        return
        
    st.success("🎉 Comprehensive evaluation completed successfully!")
    
    # Display key results with comprehensive calibration metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("ROC AUC", f"{results.discrimination.roc_auc:.3f}")
    with col2:
        st.metric("PR AUC", f"{results.discrimination.pr_auc:.3f}")
    with col3:
        st.metric("Brier Score", f"{results.calibration.brier_score:.3f}")
    with col4:
        if results.calibration.ici is not None:
            st.metric("ICI", f"{results.calibration.ici:.3f}")
        else:
            st.metric("ECE", f"{results.calibration.ece:.3f}")
    
    # Show calibration results
    if results.calibration.cox_calibration:
        st.subheader("📊 Key Calibration Results")
        col1, col2, col3 = st.columns(3)
        with col1:
            spieg_result = "Pass" if results.calibration.deciles.get('spiegelhalter_pvalue', 0) > 0.05 else "Fail"
            st.metric("Spiegelhalter Test", spieg_result)
        with col2:
            cox_result = "Good" if (abs(results.calibration.cox_calibration.get('intercept', 0)) < 0.5 and 
                                  abs(results.calibration.cox_calibration.get('slope', 1) - 1) < 0.3) else "Needs Review"
            st.metric("Cox Calibration", cox_result)
        with col3:
            if results.calibration.risk_stratified:
                st.metric("Risk Stratified", "Calculated")
    
    # Show comprehensive results access
    st.subheader("📊 Comprehensive Reports & Downloads")
    
    # Check for HTML report
    html_report = output_dir / "evaluation_report.html"
    if html_report.exists():
        st.success("📈 **Comprehensive HTML Report Generated!**")
        
        # Provide link to open report
        if st.button("🔗 Open Comprehensive Report", type="primary"):
            # For local development, show the file path
            st.info(f"**Report Location:** `{html_report.absolute()}`")
            st.markdown("**To view the report:**")
            st.markdown(f"1. Open your file browser")
            st.markdown(f"2. Navigate to: `{html_report.absolute()}`")
            st.markdown(f"3. Double-click the HTML file to open in your browser")
        
        # Also try to read and provide download
        try:
            with open(html_report, 'r', encoding='utf-8') as f:
                html_content = f.read()
            st.download_button(
                "💾 Download HTML Report",
                data=html_content,
                file_name=f"{metadata.name}_comprehensive_report.html",
                mime="text/html"
            )
        except Exception as e:
            st.warning(f"Could not read HTML report for download: {e}")
    
    # JSON results download
    with open(results_file, 'r') as f:
        st.download_button(
            "📄 Download JSON Results",
            data=f.read(),
            file_name=f"{metadata.name}_evaluation_results.json",
            mime="application/json"
        )
    
    # Show comprehensive analysis summary
    st.subheader("✅ Analysis Summary")
    st.info(f"""
    **Comprehensive evaluation completed for {metadata.name}:**
    
    **📊 Generated Outputs:**
    • Interactive HTML report with all calibration metrics
    • Statistical visualizations and plots
    • Bootstrap confidence intervals (1000 samples)
    • Clinical decision impact analysis
    
    **📈 Calibration Metrics Included:**
    • ICI (Integrated Calibration Index): {results.calibration.ici:.3f if results.calibration.ici is not None else 'N/A'}
    • Spiegelhalter Test: {"Pass" if results.calibration.deciles.get('spiegelhalter_pvalue', 0) > 0.05 else "Fail"}
    • Cox Calibration: Intercept & Slope Analysis
    • Risk-Stratified Analysis: Performance across quartiles
    • ECE: {results.calibration.ece:.3f if results.calibration.ece is not None else 'N/A'}, MCE: {results.calibration.mce:.3f if results.calibration.mce is not None else 'N/A'}
    """)
    
    # Show file paths
    st.success(f"📁 **All results saved to:** `{output_dir}`")


def run_model_comparison(df: pd.DataFrame, model1_name: str, model2_name: str, 
                        metadata: ModelMetadata, config: EvalConfig):
    """Run model comparison and display results."""
    try:
        # Create output directory
        output_dir = Path(f"./results/comparison_{model1_name}_vs_{model2_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save multi-model data temporarily
        temp_file = output_dir / "temp_multi_model_data.csv"
        df.to_csv(temp_file, index=False)
        
        # Create metadata for both models
        model1_metadata = ModelMetadata(
            name=model1_name,
            model_type=metadata.model_type,
            features=metadata.features,
            training_dataset=metadata.training_dataset,
            version=metadata.version,
            notes=f"Model 1 from comparison: {metadata.notes}" if metadata.notes else None,
            evaluation_date=datetime.now()
        )
        
        model2_metadata = ModelMetadata(
            name=model2_name,
            model_type=metadata.model_type,
            features=metadata.features,
            training_dataset=metadata.training_dataset,
            version=metadata.version,
            notes=f"Model 2 from comparison: {metadata.notes}" if metadata.notes else None,
            evaluation_date=datetime.now()
        )
        
        # Initialize and run comparison pipeline
        comparison_pipeline = ComparisonPipeline(config)
        
        with st.spinner("Running model comparison..."):
            comparison_results = comparison_pipeline.run_multi_model_comparison(
                multi_model_file=temp_file,
                model1_name=model1_name,
                model1_metadata=model1_metadata,
                model2_name=model2_name,
                model2_metadata=model2_metadata,
                output_dir=output_dir
            )
        
        st.success("🎉 Model comparison completed successfully!")
        
        # Display comparison results
        st.subheader("📊 Comparison Results")
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric(f"{model1_name} ROC AUC", f"{comparison_results.model1_results.discrimination.roc_auc:.3f}")
            st.metric(f"{model1_name} Brier Score", f"{comparison_results.model1_results.calibration.brier_score:.3f}")
        with col2:
            st.metric(f"{model2_name} ROC AUC", f"{comparison_results.model2_results.discrimination.roc_auc:.3f}")
            st.metric(f"{model2_name} Brier Score", f"{comparison_results.model2_results.calibration.brier_score:.3f}")
        
        # Statistical significance
        if comparison_results.statistical_comparison:
            st.subheader("📈 Statistical Significance")
            stats = comparison_results.statistical_comparison
            
            if stats.delong_test:
                st.write(f"**DeLong Test (AUC difference):** p = {stats.delong_test.p_value:.4f}")
                if stats.delong_test.p_value < 0.05:
                    st.success("Statistically significant difference detected!")
                else:
                    st.info("No statistically significant difference in AUC.")
        
        # Cleanup temp file
        temp_file.unlink(missing_ok=True)
        
        st.success(f"📁 Comparison results saved to: `{output_dir}`")
        
    except Exception as e:
        st.error(f"❌ Comparison failed: {str(e)}")
        logger.error(f"Comparison error: {e}")


if __name__ == "__main__":
    main()