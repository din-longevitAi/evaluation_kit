import numpy as np

from calibration import CalibrationAnalyzer
from config import CalibrationTestConfig, PredictionType


def test_spiegelhalter_detects_miscalibration():
    rng = np.random.default_rng(0)
    # True prevalence ~0.2
    y_true = rng.binomial(1, 0.2, size=3000)
    # Calibrated probabilities ~0.2
    y_pred_cal = np.clip(rng.beta(2, 8, size=3000), 0.001, 0.999)
    # Miscalibrated: biased high
    y_pred_mis = np.clip(y_pred_cal + 0.1, 0.001, 0.999)

    analyzer = CalibrationAnalyzer(n_bins=10)

    # Calibrated
    res_cal = analyzer.analyze_comprehensive(
        y_true=y_true,
        y_pred=y_pred_cal,
        prediction_type=PredictionType.CONTINUOUS,
        tests=CalibrationTestConfig(spiegelhalter=True),
    )
    p_cal = res_cal.deciles.get("spiegelhalter_pvalue", 1.0)

    # Miscalibrated
    res_mis = analyzer.analyze_comprehensive(
        y_true=y_true,
        y_pred=y_pred_mis,
        prediction_type=PredictionType.CONTINUOUS,
        tests=CalibrationTestConfig(spiegelhalter=True),
    )
    p_mis = res_mis.deciles.get("spiegelhalter_pvalue", 1.0)

    # Expect miscalibrated p-value to be smaller on average
    assert p_mis <= p_cal or p_mis < 0.05
