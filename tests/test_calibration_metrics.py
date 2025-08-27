import numpy as np

from calibration import CalibrationAnalyzer
from config import CalibrationTestConfig, PredictionType


def _manual_ece_mce_from_deciles(deciles):
    n = np.asarray(deciles['n'], dtype=float)
    pred = np.asarray(deciles['mean_predicted'], dtype=float)
    obs = np.asarray(deciles['mean_observed'], dtype=float)
    weights = n / n.sum()
    abs_err = np.abs(obs - pred)
    ece = float(np.sum(weights * abs_err))
    mce = float(np.max(abs_err))
    return ece, mce


def test_ece_mce_basic():
    # Simple synthetic data with moderate calibration error
    rng = np.random.default_rng(0)
    y_true = rng.binomial(1, 0.2, size=1000)
    y_pred = np.clip(y_true * 0.7 + rng.normal(0.1, 0.1, size=1000), 0, 1)

    analyzer = CalibrationAnalyzer(n_bins=10)
    res = analyzer.analyze_comprehensive(
        y_true=y_true,
        y_pred=y_pred,
        prediction_type=PredictionType.CONTINUOUS,
        tests=CalibrationTestConfig(ece=True, mce=True),
        hosmer_lemeshow=False,
        n_bins=10,
    )

    assert res.ece is not None and res.mce is not None

    # Validate against manual computation on returned deciles
    ece_manual, mce_manual = _manual_ece_mce_from_deciles(res.deciles)
    assert abs(res.ece - ece_manual) < 1e-12
    assert abs(res.mce - mce_manual) < 1e-12

    # Sanity ranges
    assert 0.0 <= res.ece <= 1.0
    assert 0.0 <= res.mce <= 1.0


def test_brier_decomposition_identity():
    rng = np.random.default_rng(1)
    y_true = rng.binomial(1, 0.3, size=2000)
    # Miscalibrated predictions (slightly biased)
    y_pred = np.clip(rng.beta(2, 5, size=2000) + 0.05, 0, 1)

    analyzer = CalibrationAnalyzer(n_bins=10)
    res = analyzer.analyze_comprehensive(
        y_true=y_true,
        y_pred=y_pred,
        prediction_type=PredictionType.CONTINUOUS,
        tests=CalibrationTestConfig(brier_decomposition=True),
        hosmer_lemeshow=False,
        n_bins=10,
    )

    assert res.brier_reliability is not None
    assert res.brier_resolution is not None
    assert res.brier_uncertainty is not None

    # Murphy decomposition: BS ≈ uncertainty + reliability - resolution
    lhs = res.brier_score
    rhs = res.brier_uncertainty + res.brier_reliability - res.brier_resolution
    assert abs(lhs - rhs) < 2e-3
