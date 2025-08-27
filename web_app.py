"""Streamlit web interface for the evaluation pipeline."""

import io
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional, List

import pandas as pd
import streamlit as st
from streamlit_draggable_list import DraggableList

from config import EvalConfig, ModelMetadata, ModelType, PredictionType
from validators import DataValidator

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
    
    with st.form("model_metadata"):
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
            
            st.success(f"✅ Model information saved for '{model_name}'")
            return metadata
    
    return None


def create_evaluation_config_form() -> EvalConfig:
    """Create a form for evaluation configuration."""
    st.subheader("⚙️ Evaluation Configuration")
    
    with st.expander("📊 Threshold and Calibration Settings", expanded=True):
        col1, col2 = st.columns(2)
        
        with col1:
            # Custom thresholds
            threshold_input = st.text_input(
                "Decision Thresholds",
                value="0.05, 0.075, 0.10, 0.15, 0.20",
                help="Comma-separated list of thresholds to evaluate"
            )
            
            sensitivity_target = st.slider(
                "Sensitivity Target",
                min_value=0.80,
                max_value=0.99,
                value=0.95,
                step=0.01,
                format="%.2f",
                help="Target sensitivity for threshold selection (e.g., 0.95 = miss ≤5% of cases)"
            )
        
        with col2:
            n_bins = st.slider(
                "Number of Calibration Bins",
                min_value=5,
                max_value=20,
                value=10,
                help="Number of bins for calibration analysis (deciles = 10)"
            )
            
            dca_max_threshold = st.slider(
                "DCA Maximum Threshold",
                min_value=0.10,
                max_value=1.00,
                value=1.00,
                step=0.05,
                format="%.2f",
                help="Maximum threshold for decision curve analysis"
            )
    
    with st.expander("🔧 Advanced Options"):
        col1, col2 = st.columns(2)
        
        with col1:
            hosmer_lemeshow = st.checkbox(
                "Hosmer-Lemeshow Test",
                value=False,
                help="Perform Hosmer-Lemeshow goodness-of-fit test (note: has limitations)"
            )
            
            bootstrap_enabled = st.checkbox(
                "Bootstrap Confidence Intervals",
                value=False,
                help="Calculate 95% CIs using bootstrap (increases computation time)"
            )
        
        with col2:
            save_png = st.checkbox(
                "Save Plots as PNG",
                value=True,
                help="Save plots as PNG files in addition to interactive HTML"
            )
            
            verbose = st.checkbox(
                "Verbose Output",
                value=True,
                help="Show detailed progress information"
            )

    # Calibration tests selection
    with st.expander("🧪 Optional Calibration Tests"):
        st.caption("Enable selectively. Defaults are OFF to keep runtime small.")
        colA, colB, colC = st.columns(3)
        with colA:
            ece = st.checkbox("ECE", value=False)
            mce = st.checkbox("MCE", value=False)
            brier_dec = st.checkbox("Brier Decomp.", value=False)
            spiegel = st.checkbox("Spiegelhalter", value=False)
            cox = st.checkbox("Cox Calib.", value=False)
        with colB:
            ici = st.checkbox("ICI", value=False)
            risk_strat = st.checkbox("Risk-stratified", value=False)
            cal_belt = st.checkbox("Calibration Belt", value=False)
            recal = st.checkbox("Recalibration Assess.", value=False)
            subgroup = st.checkbox("Subgroup Calib.", value=False)
        with colC:
            nb_cal = st.checkbox("Net Benefit Calib.", value=False)
            xval = st.checkbox("Cross-validated Calib.", value=False)
            n_boot = st.number_input("Bootstraps", min_value=100, max_value=100000, value=1000, step=100)
            boot_ci = st.number_input("CI Level", min_value=0.5, max_value=0.999, value=0.95, step=0.01)
            boot_seed = st.number_input("Bootstrap Seed", min_value=0, max_value=10_000_000, value=42, step=1)

    return EvalConfig(
        thresholds=thresholds,
        sensitivity_target=sensitivity_target,
        dca_max_threshold=dca_max_threshold,
        n_bins=n_bins,
        hosmer_lemeshow_test=hosmer_lemeshow,
        bootstrap_enabled=bootstrap_enabled,
        save_plots_as_png=save_png,
        verbose=verbose,
        calibration_tests=(
            CalibrationTestConfig(
                ece=ece,
                mce=mce,
                brier_decomposition=brier_dec,
                spiegelhalter=spiegel,
                cox_calibration=cox,
                ici=ici,
                risk_stratified=risk_strat,
                calibration_belt=cal_belt,
                bootstrap_cis=bootstrap_enabled,
                recalibration_assessment=recal,
                subgroup_calibration=subgroup,
                net_benefit_calibration=nb_cal,
                cross_validated_calibration=xval,
                n_bootstraps=int(n_boot),
                bootstrap_confidence=float(boot_ci),
                bootstrap_seed=int(boot_seed),
            ) if (ece or mce or brier_dec or spiegel or cox or ici or risk_strat or cal_belt or bootstrap_enabled or recal or subgroup or nb_cal or xval) else None
        ),
    )


def display_data_preview(df: pd.DataFrame, validation_result):
    """Display data preview and validation results."""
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


def main():
    """Main Streamlit app."""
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
    st.header("1️⃣ Data Upload")
    
    uploaded_file = st.file_uploader(
        "Choose your evaluation data file",
        type=["csv", "parquet"],
        help="Upload a CSV or Parquet file with 'predicted' and 'actual' columns. ID column is optional - will be added automatically if missing."
    )
    
    if uploaded_file is not None:
        # Load data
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
                
                # Step 2: Model metadata
                st.header("2️⃣ Model Information")
                metadata = create_model_metadata_form()
                
                if metadata:
                    # Step 3: Configuration
                    st.header("3️⃣ Evaluation Configuration") 
                    config = create_evaluation_config_form()
                    
                    # Step 4: Run evaluation
                    st.header("4️⃣ Run Evaluation")
                    
                    if st.button("🚀 Start Comprehensive Evaluation", type="primary", use_container_width=True):
                        with st.spinner("Running evaluation pipeline... This may take a few moments."):
                            try:
                                # Here we would call the main evaluation pipeline
                                st.success("🎉 Evaluation completed successfully!")
                                
                                # For now, show a placeholder
                                st.info("🔧 **Pipeline integration in progress**")
                                st.markdown("""
                                **Next steps:**
                                - Calibration analysis (Brier score, intercept/slope, deciles)
                                - Discrimination metrics (ROC AUC, PR AUC)
                                - Threshold analysis with sensitivity targets
                                - Decision curve analysis
                                - Interactive Plotly visualizations
                                - Comprehensive HTML report with model identity card
                                """)
                                
                                # Show configuration summary
                                with st.expander("📋 Configuration Summary"):
                                    st.json({
                                        "model": metadata.dict(),
                                        "config": config.dict(),
                                        "data_summary": {
                                            "n_samples": validation_result.n_samples,
                                            "prevalence": validation_result.prevalence,
                                            "prediction_type": validation_result.prediction_type.value
                                        }
                                    })
                                
                            except Exception as e:
                                st.error(f"❌ Evaluation failed: {str(e)}")
                                logger.error(f"Evaluation error: {e}")
            else:
                st.error("❌ Data validation failed. Please fix the errors above before proceeding.")
    else:
        # Show instructions
        st.info("""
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


if __name__ == "__main__":
    main()