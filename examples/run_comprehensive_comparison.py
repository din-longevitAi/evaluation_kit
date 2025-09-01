#!/usr/bin/env python3
"""
Run comprehensive comparison with all calibration metrics enabled.
This script generates a complete comparison report with all integrated metrics.
"""

import pandas as pd
from pathlib import Path
from datetime import datetime

from comparison_pipeline import ComparisonPipeline
from config import (
    EvalConfig, ModelMetadata, ModelType, ComparisonMetadata, 
    ComparisonType, ComparisonPurpose, CalibrationTestConfig
)

def run_comprehensive_comparison():
    """Run comparison with all calibration metrics enabled."""
    
    print("🔬 Running Comprehensive Comparison with All Calibration Metrics")
    print("=" * 70)
    
    # Define file paths
    model1_file = Path("test_data/model_a_20k.csv")
    model2_file = Path("test_data/model_b_20k.csv")
    output_dir = Path("results/comprehensive_calibration_comparison_20k_complete")
    
    # Verify files exist
    if not model1_file.exists() or not model2_file.exists():
        print(f"❌ Error: Data files not found!")
        print(f"   Expected: {model1_file}")
        print(f"   Expected: {model2_file}")
        return
    
    print(f"📊 Model 1 Data: {model1_file}")
    print(f"📊 Model 2 Data: {model2_file}")
    print(f"📂 Output Directory: {output_dir}")
    print()
    
    # Create comprehensive calibration test configuration with ALL metrics
    calibration_config = CalibrationTestConfig(
        # Essential tests
        ece=True,                    # Expected Calibration Error
        mce=True,                    # Maximum Calibration Error  
        brier_decomposition=True,    # Brier decomposition analysis
        spiegelhalter=True,          # Spiegelhalter statistical test
        cox_calibration=True,        # Cox Calibration test (NEW)
        
        # Advanced tests  
        ici=True,                    # Integrated Calibration Index
        risk_stratified=True,        # Risk-stratified calibration analysis
        
        # Bootstrap settings
        n_bootstraps=1000,
        bootstrap_confidence=0.95,
    )
    
    print("✅ Enabled Calibration Tests:")
    print(f"   • Expected Calibration Error (ECE)")
    print(f"   • Maximum Calibration Error (MCE)")
    print(f"   • Brier Score Decomposition")
    print(f"   • Spiegelhalter Statistical Test")
    print(f"   • Cox Calibration Test (NEW)")
    print(f"   • Integrated Calibration Index (ICI)")
    print(f"   • Risk-Stratified Calibration Analysis")
    print(f"   • Bootstrap Confidence Intervals (n=1000)")
    print()
    
    # Create evaluation configuration
    config = EvalConfig(
        thresholds=[0.05, 0.10, 0.15, 0.20, 0.25, 0.30],
        sensitivity_target=0.95,
        dca_max_threshold=1.0,
        n_bins=10,
        hosmer_lemeshow_test=True,
        bootstrap_enabled=True,
        save_plots_as_png=True,
        verbose=True,
        output_dir=output_dir,
        calibration_tests=calibration_config,  # Enable ALL calibration tests
    )
    
    # Create model metadata
    model1_metadata = ModelMetadata(
        name="Advanced_Model_A",
        model_type=ModelType.OTHER,
        evaluation_date=datetime.now(),
        description="Advanced model with target AUC 0.82, 11.9% prevalence",
        version="2.0",
        notes="Generated for comprehensive calibration testing"
    )
    
    model2_metadata = ModelMetadata(
        name="Baseline_Model_B", 
        model_type=ModelType.OTHER,
        evaluation_date=datetime.now(),
        description="Baseline model with target AUC 0.68, 14.9% prevalence",
        version="1.0",
        notes="Comparison baseline for calibration analysis"
    )
    
    # Create comparison metadata
    comparison_metadata = ComparisonMetadata(
        model1_name="Advanced_Model_A",
        model2_name="Baseline_Model_B",
        comparison_type=ComparisonType.DUAL_FILE,
        comparison_purpose=ComparisonPurpose.MODEL_SELECTION,
        analyst_name="EvaKit_Calibration_Integration_Test",
        notes="Comprehensive calibration metrics integration test: ICI, Spiegelhalter, Risk-Stratified, Cox Calibration"
    )
    
    # Run comparison pipeline
    try:
        print("🚀 Starting Comparison Pipeline...")
        pipeline = ComparisonPipeline(config)
        
        results = pipeline.run_dual_file_comparison(
            model1_file=model1_file,
            model1_metadata=model1_metadata,
            model2_file=model2_file,
            model2_metadata=model2_metadata,
            output_dir=output_dir,
            comparison_metadata=comparison_metadata
        )
        
        print("\n" + "=" * 70)
        print("✅ COMPREHENSIVE COMPARISON COMPLETED SUCCESSFULLY!")
        print("=" * 70)
        
        # Display results summary
        print(f"\n🏆 Winner: {results.comparison_summary.recommended_model}")
        print(f"🎯 Confidence: {results.comparison_summary.recommendation_confidence}")
        
        print(f"\n📊 Key Performance Metrics:")
        if 'roc_auc' in results.performance_differences:
            roc_diff = results.performance_differences['roc_auc']
            print(f"   • ROC AUC: {roc_diff.model1_value:.3f} vs {roc_diff.model2_value:.3f} ({roc_diff.absolute_difference:+.3f})")
            
        if 'brier_score' in results.performance_differences:
            brier_diff = results.performance_differences['brier_score']
            print(f"   • Brier Score: {brier_diff.model1_value:.3f} vs {brier_diff.model2_value:.3f} ({brier_diff.absolute_difference:+.3f})")
        
        print(f"\n📁 Complete Results Located:")
        print(f"   • Main Directory: {output_dir}")
        print(f"   • Comparison Report: {output_dir}/comparison_report.html")
        print(f"   • Individual Reports: {output_dir}/model1_individual/ & {output_dir}/model2_individual/")
        print(f"   • Visualizations: {output_dir}/plots/")
        print(f"   • Analysis Data: {output_dir}/comparison_analysis/")
        
        print(f"\n🎉 All calibration metrics successfully integrated and displayed!")
        
        return results
        
    except Exception as e:
        print(f"\n❌ Comparison failed: {e}")
        import traceback
        print("Full traceback:")
        print(traceback.format_exc())
        return None

if __name__ == "__main__":
    run_comprehensive_comparison()
