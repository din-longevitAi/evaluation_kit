"""Configuration and data models for the evaluation pipeline."""

from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
from pydantic import BaseModel, Field, field_validator


class ModelType(str, Enum):
    """Types of machine learning models."""

    LOGISTIC_REGRESSION = "logistic_regression"
    RANDOM_FOREST = "random_forest"
    GRADIENT_BOOSTING = "gradient_boosting"
    NEURAL_NETWORK = "neural_network"
    XGBOOST = "xgboost"
    LIGHTGBM = "lightgbm"
    CATBOOST = "catboost"
    OTHER = "other"


class PredictionType(str, Enum):
    """Type of predictions in the dataset."""

    BINARY = "binary"
    CONTINUOUS = "continuous"


class ModelMetadata(BaseModel):
    """Metadata about the model being evaluated."""

    name: str = Field(..., description="Model name/identifier")
    model_type: ModelType = Field(ModelType.OTHER, description="Type of ML model")
    features: Optional[List[str]] = Field(None, description="List of features used")
    training_dataset: Optional[str] = Field(None, description="Training dataset description")
    evaluation_date: datetime = Field(default_factory=datetime.now)
    version: Optional[str] = Field(None, description="Model version")
    notes: Optional[str] = Field(None, description="Additional notes")


class CalibrationTestConfig(BaseModel):
    """Optional calibration tests configuration (all off by default)."""

    # Essentials
    ece: bool = False
    mce: bool = False
    brier_decomposition: bool = False
    spiegelhalter: bool = False
    hosmer_lemeshow: bool = False
    cox_calibration: bool = False

    # Advanced
    ici: bool = False
    risk_stratified: bool = False
    calibration_belt: bool = False
    bootstrap_cis: bool = False
    recalibration_assessment: bool = False

    # Specialized
    subgroup_calibration: bool = False
    net_benefit_calibration: bool = False
    cross_validated_calibration: bool = False

    # Bootstrap knobs
    n_bootstraps: int = 1000
    bootstrap_confidence: float = 0.95
    bootstrap_seed: int = 42


class EvalConfig(BaseModel):
    """Configuration for evaluation pipeline."""

    # Threshold settings
    thresholds: List[float] = Field(
        default=[0.10, 0.15, 0.20, 0.40, 0.60, 0.80],
        description="Decision thresholds to evaluate",
    )
    sensitivity_target: float = Field(
        default=0.95, ge=0.0, le=1.0, description="Target sensitivity for threshold selection"
    )
    dca_max_threshold: float = Field(
        default=1.0, ge=0.0, le=1.0, description="Maximum threshold for decision curve analysis"
    )

    # Calibration settings
    n_bins: int = Field(default=10, ge=2, le=100, description="Number of bins for calibration")
    hosmer_lemeshow_test: bool = Field(default=False, description="Perform Hosmer-Lemeshow test")

    # Optional calibration tests
    calibration_tests: Optional[CalibrationTestConfig] = None

    # Bootstrap settings
    bootstrap_enabled: bool = Field(default=False, description="Enable bootstrap CIs")
    bootstrap_n_samples: int = Field(default=1000, ge=100, description="Number of bootstrap samples")
    bootstrap_confidence: float = Field(default=0.95, ge=0.0, le=1.0, description="CI level")

    # Output settings
    output_dir: Path = Field(default=Path("artifacts"), description="Output directory")
    generate_plots: bool = Field(default=True, description="Generate Plotly figures")
    generate_report: bool = Field(default=True, description="Generate final HTML report")
    save_plots_as_png: bool = Field(default=True, description="Save plots as PNG in addition to HTML")
    verbose: bool = Field(default=True, description="Verbose output")

    @field_validator("thresholds")
    @classmethod
    def validate_thresholds(cls, v: List[float]) -> List[float]:
        """Validate that thresholds are in [0, 1]."""
        for t in v:
            if not 0 <= t <= 1:
                raise ValueError(f"Threshold {t} must be in [0, 1]")
        return sorted(set(v))  # Remove duplicates and sort


class DataValidationResult(BaseModel):
    """Results from data validation."""

    is_valid: bool
    n_samples: int
    n_events: int
    n_non_events: int
    prevalence: float
    prediction_type: PredictionType
    has_model_column: bool
    unique_models: Optional[List[str]] = None
    warnings: List[str] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)


class ThresholdMetrics(BaseModel):
    """Metrics at a specific threshold."""

    threshold: Union[float, str]  # Allow string labels for optimal thresholds
    tp: int
    fp: int
    fn: int
    tn: int
    sensitivity: float
    specificity: float
    fpr: float
    fnr: float
    ppv: float
    npv: float
    lift: float
    youden_j: float


class CalibrationResults(BaseModel):
    """Results from calibration analysis."""

    brier_score: float
    brier_baseline: float
    calibration_intercept: float
    calibration_slope: float
    deciles: Dict[str, Any]
    hosmer_lemeshow_statistic: Optional[float] = None
    hosmer_lemeshow_pvalue: Optional[float] = None

    # Optional extended metrics (enabled via CalibrationTestConfig)
    ece: Optional[float] = None
    mce: Optional[float] = None
    brier_reliability: Optional[float] = None
    brier_resolution: Optional[float] = None
    brier_uncertainty: Optional[float] = None
    ici: Optional[float] = None
    risk_stratified: Optional[Dict[str, Any]] = None
    cox_calibration: Optional[Dict[str, Any]] = None


class DiscriminationResults(BaseModel):
    """Results from discrimination analysis."""

    roc_auc: float
    pr_auc: float
    roc_curve: Dict[str, np.ndarray]
    pr_curve: Dict[str, np.ndarray]
    
    model_config = {"arbitrary_types_allowed": True}


class EvaluationResults(BaseModel):
    """Complete evaluation results."""

    metadata: ModelMetadata = Field(..., description="Model metadata")
    validation: DataValidationResult = Field(..., description="Data validation results")
    discrimination: DiscriminationResults = Field(..., description="Discrimination analysis results")
    calibration: CalibrationResults = Field(..., description="Calibration analysis results")
    threshold_metrics: List[ThresholdMetrics] = Field(..., description="Threshold-based metrics")
    optimal_thresholds: Dict[str, Optional[float]] = Field(default_factory=dict, description="Optimal threshold values")
    sensitivity_threshold: Optional[float] = Field(None, description="Sensitivity-based threshold")
    sensitivity_threshold_metrics: Optional[ThresholdMetrics] = Field(None, description="Metrics at sensitivity threshold")
    decision_curve: Dict[str, np.ndarray] = Field(..., description="Decision curve analysis data")
    
    model_config = {"arbitrary_types_allowed": True, "validate_assignment": True, "extra": "allow"}


# =============================================================================
# MODEL COMPARISON DATA MODELS
# =============================================================================

class ComparisonType(str, Enum):
    """Type of model comparison being performed."""
    
    DUAL_FILE = "dual_file"  # Two separate prediction files
    MULTI_MODEL = "multi_model"  # Single file with model_name column


class ComparisonPurpose(str, Enum):
    """Purpose/context of the model comparison."""
    
    MODEL_SELECTION = "model_selection"  # Choosing between candidate models
    VALIDATION = "validation"  # Validating new model against baseline
    PERFORMANCE_MONITORING = "performance_monitoring"  # Ongoing model monitoring
    RESEARCH = "research"  # Research/publication purposes
    REGULATORY = "regulatory"  # Regulatory submission/approval
    OTHER = "other"


class ComparisonMetadata(BaseModel):
    """Metadata for model comparison analysis."""
    
    model1_name: str = Field(..., description="Name of first model")
    model2_name: str = Field(..., description="Name of second model") 
    comparison_date: datetime = Field(default_factory=datetime.now, description="When comparison was performed")
    comparison_type: ComparisonType = Field(..., description="Type of comparison (dual file vs multi-model)")
    comparison_purpose: ComparisonPurpose = Field(ComparisonPurpose.MODEL_SELECTION, description="Purpose of the comparison")
    analyst_name: Optional[str] = Field(None, description="Name of person performing analysis")
    organization: Optional[str] = Field(None, description="Organization performing analysis")
    notes: Optional[str] = Field(None, description="Additional notes about the comparison")
    
    # Technical metadata
    statistical_tests_enabled: bool = Field(True, description="Whether statistical tests were performed")
    bootstrap_enabled: bool = Field(False, description="Whether bootstrap confidence intervals were computed")
    alpha_level: float = Field(0.05, description="Significance level for statistical tests")
    
    @field_validator("alpha_level")
    @classmethod
    def validate_alpha(cls, v: float) -> float:
        """Validate alpha level is reasonable."""
        if not 0.001 <= v <= 0.1:
            raise ValueError(f"Alpha level {v} must be between 0.001 and 0.1")
        return v


class StatisticalTestResult(BaseModel):
    """Results from a statistical comparison test."""
    
    test_name: str = Field(..., description="Name of the statistical test")
    test_statistic: Optional[float] = Field(None, description="Test statistic value")
    p_value: Optional[float] = Field(None, description="P-value from the test")
    effect_size: Optional[float] = Field(None, description="Effect size measure")
    confidence_interval: Optional[Dict[str, float]] = Field(None, description="Confidence interval for difference")
    interpretation: str = Field(..., description="Plain English interpretation of the result")
    is_significant: bool = Field(..., description="Whether result is statistically significant")
    
    @field_validator("p_value")
    @classmethod
    def validate_p_value(cls, v: Optional[float]) -> Optional[float]:
        """Validate p-value is in valid range."""
        if v is not None and not 0 <= v <= 1:
            raise ValueError(f"P-value {v} must be between 0 and 1")
        return v


class PerformanceDifference(BaseModel):
    """Performance difference between two models for a specific metric."""
    
    metric_name: str = Field(..., description="Name of the performance metric")
    model1_value: float = Field(..., description="Metric value for model 1")
    model2_value: float = Field(..., description="Metric value for model 2")
    absolute_difference: float = Field(..., description="Model 2 - Model 1")
    relative_difference: Optional[float] = Field(None, description="Relative change as percentage")
    confidence_interval: Optional[Dict[str, float]] = Field(None, description="CI for the difference")
    clinical_significance: Optional[str] = Field(None, description="Clinical interpretation of the difference")
    
    @property
    def model2_is_better(self) -> bool:
        """Whether model 2 performs better (assuming higher is better)."""
        return self.absolute_difference > 0
    
    def model_post_init(self, __context):
        """Calculate relative difference if both values are positive."""
        if self.model1_value > 0 and self.relative_difference is None:
            self.relative_difference = (self.absolute_difference / self.model1_value) * 100


class ComparisonSummary(BaseModel):
    """High-level summary of model comparison results."""
    
    recommended_model: str = Field(..., description="Which model is recommended")
    recommendation_confidence: str = Field(..., description="Confidence in recommendation (High/Medium/Low)")
    key_advantages: List[str] = Field(default_factory=list, description="Key advantages of recommended model")
    key_concerns: List[str] = Field(default_factory=list, description="Key concerns or limitations")
    clinical_recommendation: str = Field(..., description="Clinical recommendation for model deployment")
    statistical_summary: str = Field(..., description="Summary of statistical significance results")


class ComparisonResults(BaseModel):
    """Complete model comparison analysis results."""
    
    # Core results
    model1_results: EvaluationResults = Field(..., description="Complete results for model 1")
    model2_results: EvaluationResults = Field(..., description="Complete results for model 2")
    comparison_metadata: Any = Field(..., description="Comparison metadata")
    
    # Statistical analysis
    statistical_tests: Dict[str, StatisticalTestResult] = Field(default_factory=dict, description="Statistical test results")
    performance_differences: Dict[str, PerformanceDifference] = Field(default_factory=dict, description="Performance differences")
    
    # Summary and recommendations
    comparison_summary: ComparisonSummary = Field(..., description="High-level comparison summary")
    
    # Technical details
    harmonized_thresholds: List[float] = Field(default_factory=list, description="Thresholds used for comparison")
    sample_size_analysis: Optional[Dict[str, Any]] = Field(None, description="Sample size adequacy analysis")
    report_path: Optional[Path] = Field(None, description="Path to generated comparison report HTML file")
    
    model_config = {"arbitrary_types_allowed": True}
    
    def get_winner(self, metric: str) -> str:
        """Get which model performs better for a specific metric."""
        if metric not in self.performance_differences:
            raise ValueError(f"Metric '{metric}' not found in performance differences")
        
        diff = self.performance_differences[metric]
        return self.model2_results.metadata.name if diff.model2_is_better else self.model1_results.metadata.name
    
    def is_significant_difference(self, metric: str) -> bool:
        """Check if difference in a metric is statistically significant."""
        test_key = f"{metric}_test"
        if test_key in self.statistical_tests:
            return self.statistical_tests[test_key].is_significant
        return False
    
    def get_clinical_recommendation(self) -> str:
        """Get the clinical recommendation from the comparison summary."""
        return self.comparison_summary.clinical_recommendation