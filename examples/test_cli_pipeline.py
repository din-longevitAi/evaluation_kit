#!/usr/bin/env python3
"""
Direct test of comparison pipeline functionality bypassing CLI issues.
Tests the core pipeline with the 50k sample data files.
"""

import pandas as pd
from pathlib import Path
from datetime import datetime

from comparison_pipeline import ComparisonPipeline
from config import (
    EvalConfig, ModelMetadata, ModelType, ComparisonMetadata, 
    ComparisonType, ComparisonPurpose, CalibrationTestConfig
)

def create_comprehensive_calibration_config(bootstrap_enabled: bool = True) -> CalibrationTestConfig:
    """Create comprehensive calibration test configuration with all metrics enabled."""
    return CalibrationTestConfig(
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
        n_bootstraps=1000 if bootstrap_enabled else 0,
        bootstrap_confidence=0.95,
    )

def test_comparison_pipeline():
    """Test comparison pipeline with 50k sample data."""
    
    print("🔬 Testing Comparison Pipeline with 50k Sample Data")
    print("=" * 60)
    
    # Define file paths
    model1_file = Path("/Users/dinbenami/evaluation_kit/Outputs/generated_data/sample_50k.csv")
    model2_file = Path("/Users/dinbenami/evaluation_kit/Outputs/generated_data/sample_50k_p20_auc90_s70.csv")
    output_dir = Path("./results/direct_pipeline_test_50k")
    
    # Verify files exist
    if not model1_file.exists():
        print(f"❌ Error: Model 1 file not found: {model1_file}")
        return False
        
    if not model2_file.exists():
        print(f"❌ Error: Model 2 file not found: {model2_file}")
        return False
    
    print(f"📊 Model 1 Data: {model1_file}")
    print(f"📊 Model 2 Data: {model2_file}")
    print(f"📂 Output Directory: {output_dir}")
    print()
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create comprehensive configuration
    config = EvalConfig(
        thresholds=[0.05, 0.075, 0.10, 0.15, 0.20, 0.25],
        sensitivity_target=0.95,
        dca_max_threshold=1.0,
        n_bins=10,
        hosmer_lemeshow_test=True,
        bootstrap_enabled=True,
        save_plots_as_png=True,
        verbose=True,
        output_dir=output_dir,
        generate_report=True,
        calibration_tests=create_comprehensive_calibration_config(True),
    )
    
    print("✅ Enabled Calibration Tests:")
    print(f"   • Expected Calibration Error (ECE)")
    print(f"   • Maximum Calibration Error (MCE)")
    print(f"   • Brier Score Decomposition")
    print(f"   • Spiegelhalter Statistical Test")
    print(f"   • Cox Calibration Test")
    print(f"   • Integrated Calibration Index (ICI)")
    print(f"   • Risk-Stratified Calibration Analysis")
    print(f"   • Bootstrap Confidence Intervals (n=1000)")
    print()
    
    # Create model metadata
    model1_metadata = ModelMetadata(
        name="Model_A_50k",
        model_type=ModelType.OTHER,
        evaluation_date=datetime.now(),
    )
    
    model2_metadata = ModelMetadata(
        name="Model_B_50k",
        model_type=ModelType.OTHER,
        evaluation_date=datetime.now(),
    )
    
    # Create comparison metadata
    comparison_metadata = ComparisonMetadata(
        model1_name="Model_A_50k",
        model2_name="Model_B_50k",
        comparison_type=ComparisonType.DUAL_FILE,
        comparison_purpose=ComparisonPurpose.MODEL_SELECTION,
        study_name="50k Sample Data Comparison Test",
        dataset_description="Testing comparison pipeline with generated 50k sample datasets"
    )
    
    # Run comparison
    print("🚀 Starting Model Comparison...")
    print()
    
    try:
        pipeline = ComparisonPipeline(config)
        
        results = pipeline.run_dual_file_comparison(
            model1_file=model1_file,
            model1_metadata=model1_metadata,
            model2_file=model2_file,
            model2_metadata=model2_metadata,
            output_dir=output_dir,
            comparison_metadata=comparison_metadata
        )
        
        print("✅ Comparison completed successfully!")
        print()
        print("📊 Key Results:")
        print(f"   • Model 1 ROC AUC: {results.model1_results.discrimination.roc_auc:.3f}")
        print(f"   • Model 2 ROC AUC: {results.model2_results.discrimination.roc_auc:.3f}")
        print(f"   • ROC AUC Difference: {results.model1_results.discrimination.roc_auc - results.model2_results.discrimination.roc_auc:+.3f}")
        print()
        print(f"   • Model 1 Brier Score: {results.model1_results.calibration.brier_score:.3f}")
        print(f"   • Model 2 Brier Score: {results.model2_results.calibration.brier_score:.3f}")
        print(f"   • Brier Score Difference: {results.model1_results.calibration.brier_score - results.model2_results.calibration.brier_score:+.3f}")
        print()
        
        if results.model1_results.calibration.ici is not None and results.model2_results.calibration.ici is not None:
            print(f"   • Model 1 ICI: {results.model1_results.calibration.ici:.3f}")
            print(f"   • Model 2 ICI: {results.model2_results.calibration.ici:.3f}")
            print(f"   • ICI Difference: {results.model1_results.calibration.ici - results.model2_results.calibration.ici:+.3f}")
            print()
        
        # Check for generated report
        html_files = list(output_dir.glob("*.html"))
        if html_files:
            print(f"📄 Generated HTML Report: {html_files[0]}")
            
        print(f"📁 All results saved to: {output_dir}")
        return True
        
    except Exception as e:
        print(f"❌ Comparison failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_comparison_pipeline()
    exit(0 if success else 1)
