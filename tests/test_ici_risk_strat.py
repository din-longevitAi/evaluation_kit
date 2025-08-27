import numpy as np

from calibration import CalibrationAnalyzer
from config import CalibrationTestConfig, PredictionType


def test_ici_nonzero_when_miscalibrated():
    rng = np.random.default_rng(7)
    y_true = rng.binomial(1, 0.25, size=1500)
    y_pred_cal = np.clip(rng.beta(2, 6, size=1500), 0.001, 0.999)
    y_pred_mis = np.clip(y_pred_cal + 0.1, 0.001, 0.999)

    analyzer = CalibrationAnalyzer(n_bins=10)

    res_cal = analyzer.analyze_comprehensive(
        y_true, y_pred_cal, PredictionType.CONTINUOUS,
        tests=CalibrationTestConfig(ici=True)
    )
    res_mis = analyzer.analyze_comprehensive(
        y_true, y_pred_mis, PredictionType.CONTINUOUS,
        tests=CalibrationTestConfig(ici=True)
    )

    assert res_cal.ici is not None and res_mis.ici is not None
    assert res_mis.ici >= res_cal.ici  # miscalibration increases absolute error on average


def test_risk_stratified_has_three_groups():
    rng = np.random.default_rng(11)
    y_true = rng.binomial(1, 0.3, size=900)
    y_pred = np.clip(rng.beta(3, 5, size=900), 0.001, 0.999)

    analyzer = CalibrationAnalyzer(n_bins=10)
    res = analyzer.analyze_comprehensive(
        y_true, y_pred, PredictionType.CONTINUOUS,
        tests=CalibrationTestConfig(risk_stratified=True)
    )
    rs = res.risk_stratified
    assert rs is not None
    assert set(rs.keys()) == {'low', 'medium', 'high'}
    # Ensure counts sum to N
    assert rs['low']['n'] + rs['medium']['n'] + rs['high']['n'] == len(y_true)
