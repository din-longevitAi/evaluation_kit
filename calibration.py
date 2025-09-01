"""Calibration analysis for model evaluation.

Implements comprehensive calibration analysis including:
- Brier score and baseline Brier score
- Logistic recalibration (intercept and slope)
- Reliability analysis with deciles/quantiles
- Hosmer-Lemeshow goodness-of-fit test
- Calibration plots data preparation
"""

import logging
from typing import Dict, Optional, Tuple, List

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from statsmodels.api import families, GLM
import statsmodels.api as sm

from config import CalibrationResults, PredictionType, CalibrationTestConfig

logger = logging.getLogger(__name__)


class CalibrationAnalyzer:
    """Analyzes model calibration."""
    
    def __init__(self, n_bins: int = 10, use_quantiles: bool = True):
        """Initialize calibration analyzer.
        
        Args:
            n_bins: Number of bins for calibration analysis (default: 10 for deciles)
            use_quantiles: Whether to use quantile-based binning (True) or equal-width binning
        """
        self.n_bins = n_bins
        self.use_quantiles = use_quantiles
    
    def analyze(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        prediction_type: PredictionType,
        hosmer_lemeshow: bool = False,
    ) -> CalibrationResults:
        """Perform comprehensive calibration analysis.
        
        Implements the standard calibration metrics:
        - Brier score: mean((predicted - actual)^2) where lower is better
        - Baseline Brier: prevalence * (1 - prevalence) for comparison
        - Calibration intercept: ideal = 0 (systematic over/under-prediction)
        - Calibration slope: ideal = 1 (miscalibration spread)
        - Reliability table: observed vs predicted rates by risk deciles
        
        Args:
            y_true: True binary labels (0/1)
            y_pred: Predicted probabilities or binary predictions
            prediction_type: Type of predictions (binary or continuous)
            hosmer_lemeshow: Whether to perform Hosmer-Lemeshow test
            
        Returns:
            CalibrationResults object with all calibration metrics
        """
        logger.info("Starting calibration analysis")
        
        # For binary predictions, calibration is limited
        if prediction_type == PredictionType.BINARY:
            logger.warning("Binary predictions have limited calibration metrics")
            brier_score = float(np.mean((y_pred - y_true) ** 2))
            prevalence = float(np.mean(y_true))
            brier_baseline = prevalence * (1 - prevalence)
            
            return CalibrationResults(
                brier_score=brier_score,
                brier_baseline=brier_baseline,
                calibration_intercept=0.0,
                calibration_slope=1.0,
                deciles={
                    "bin": [1],
                    "n": [len(y_true)],
                    "mean_predicted": [float(np.mean(y_pred))],
                    "mean_observed": [prevalence],
                    "se": [float(np.sqrt(prevalence * (1 - prevalence) / len(y_true)))],
                },
            )
        
        # Calculate Brier score
        brier_score = self._calculate_brier_score(y_true, y_pred)
        prevalence = float(np.mean(y_true))
        brier_baseline = prevalence * (1 - prevalence)
        
        # Calculate calibration intercept and slope
        intercept, slope = self._calculate_calibration_regression(y_true, y_pred)
        
        # Calculate calibration by bins (deciles or quantiles)
        deciles = self._calculate_calibration_bins(y_true, y_pred)
        
        # Hosmer-Lemeshow test (optional)
        hl_statistic = None
        hl_pvalue = None
        if hosmer_lemeshow:
            hl_statistic, hl_pvalue = self._hosmer_lemeshow_test(y_true, y_pred)
        
        # Calculate calibration quality summary
        brier_skill_score = 1 - (brier_score / brier_baseline) if brier_baseline > 0 else 0
        
        logger.info(f"Calibration complete: Brier={brier_score:.4f} (baseline={brier_baseline:.4f})")
        logger.info(f"Brier Skill Score: {brier_skill_score:.3f}")
        logger.info(f"Calibration: Intercept={intercept:.3f} (ideal=0), Slope={slope:.3f} (ideal=1)")
        
        if abs(intercept) > 0.1:
            if intercept > 0:
                logger.warning("Model systematically over-predicts (positive intercept)")
            else:
                logger.warning("Model systematically under-predicts (negative intercept)")
        
        if abs(slope - 1.0) > 0.2:
            if slope < 1.0:
                logger.warning(f"Model predictions too extreme (slope={slope:.2f} < 1)")
            else:
                logger.warning(f"Model predictions too conservative (slope={slope:.2f} > 1)")
        
        return CalibrationResults(
            brier_score=brier_score,
            brier_baseline=brier_baseline,
            calibration_intercept=intercept,
            calibration_slope=slope,
            deciles=deciles,
            hosmer_lemeshow_statistic=hl_statistic,
            hosmer_lemeshow_pvalue=hl_pvalue,
        )
    
    def _calculate_brier_score(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Brier score.
        
        Brier Score = mean((predicted - actual)^2)
        Lower is better, 0 is perfect.
        """
        return float(np.mean((y_pred - y_true) ** 2))
    
    def _calculate_calibration_regression(
        self, y_true: np.ndarray, y_pred: np.ndarray
    ) -> Tuple[float, float]:
        """Calculate calibration intercept and slope using logistic regression.
        
        Fits: logit(observed) ~ intercept + slope * logit(predicted)
        Perfect calibration: intercept=0, slope=1
        
        Args:
            y_true: True binary labels
            y_pred: Predicted probabilities
            
        Returns:
            Tuple of (intercept, slope)
        """
        # Remove extreme predictions to avoid numerical issues
        mask = (y_pred > 0.001) & (y_pred < 0.999)
        if mask.sum() < 5:  # Relaxed from 10 to 5 for small datasets
            logger.warning(f"Too few non-extreme predictions for calibration regression ({mask.sum()}/10 minimum)")
            # Try with less restrictive mask
            mask_relaxed = (y_pred > 0.0001) & (y_pred < 0.9999)
            if mask_relaxed.sum() >= 3:
                logger.info("Using relaxed extreme value threshold for calibration regression")
                mask = mask_relaxed
            else:
                logger.warning("Insufficient data for calibration regression, using defaults")
                return 0.0, 1.0
        
        y_true_filtered = y_true[mask]
        y_pred_filtered = y_pred[mask]
        
        try:
            # Use statsmodels for more robust fitting
            logit_pred = np.log(y_pred_filtered / (1 - y_pred_filtered))
            
            # Add intercept term
            X = sm.add_constant(logit_pred)
            
            # Fit GLM with binomial family
            model = GLM(y_true_filtered, X, family=families.Binomial())
            result = model.fit()
            
            intercept = float(result.params[0])
            slope = float(result.params[1])
            
            logger.debug(f"Calibration regression: intercept={intercept:.3f}, slope={slope:.3f}")
            
        except Exception as e:
            logger.warning(f"Calibration regression failed: {e}. Using defaults.")
            intercept, slope = 0.0, 1.0
        
        return intercept, slope
    
    def _calculate_calibration_bins(
        self, y_true: np.ndarray, y_pred: np.ndarray
    ) -> Dict[str, list]:
        """Calculate calibration statistics by bins.
        
        Args:
            y_true: True binary labels
            y_pred: Predicted probabilities
            
        Returns:
            Dictionary with bin statistics
        """
        # Create bins
        if self.use_quantiles:
            # Use quantile-based binning for equal sample sizes
            try:
                _, bin_edges = pd.qcut(y_pred, q=self.n_bins, retbins=True, duplicates='drop')
                bins = pd.cut(y_pred, bins=bin_edges, include_lowest=True)
            except Exception:
                # Fall back to equal-width if quantiles fail
                bins = pd.cut(y_pred, bins=self.n_bins, include_lowest=True)
        else:
            bins = pd.cut(y_pred, bins=self.n_bins, include_lowest=True)
        
        # Calculate statistics for each bin
        df = pd.DataFrame({
            'predicted': y_pred,
            'actual': y_true,
            'bin': bins
        })
        
        bin_stats = []
        for bin_label in df['bin'].cat.categories:
            bin_data = df[df['bin'] == bin_label]
            n = len(bin_data)
            
            if n > 0:
                mean_pred = float(bin_data['predicted'].mean())
                mean_obs = float(bin_data['actual'].mean())
                # Standard error of proportion - use proper binomial SE formula
                # For n=1, SE = sqrt(p*(1-p)) which is valid, though CI becomes wide
                if n >= 1 and 0 <= mean_obs <= 1:
                    se = float(np.sqrt(mean_obs * (1 - mean_obs) / n))
                else:
                    se = 0.0
            else:
                mean_pred = mean_obs = se = 0.0
            
            bin_stats.append({
                'bin': str(bin_label),
                'n': n,
                'mean_predicted': mean_pred,
                'mean_observed': mean_obs,
                'se': se,
                'lower_ci': max(0, mean_obs - 1.96 * se),
                'upper_ci': min(1, mean_obs + 1.96 * se),
            })
        
        # Convert to column format for easier use
        result = {
            'bin': [s['bin'] for s in bin_stats],
            'n': [s['n'] for s in bin_stats],
            'mean_predicted': [s['mean_predicted'] for s in bin_stats],
            'mean_observed': [s['mean_observed'] for s in bin_stats],
            'se': [s['se'] for s in bin_stats],
            'lower_ci': [s['lower_ci'] for s in bin_stats],
            'upper_ci': [s['upper_ci'] for s in bin_stats],
        }
        
        # Calculate calibration slope from bins (alternative method)
        valid_bins = [i for i, n in enumerate(result['n']) if n > 0]
        if len(valid_bins) > 1:
            pred_vals = [result['mean_predicted'][i] for i in valid_bins]
            obs_vals = [result['mean_observed'][i] for i in valid_bins]
            
            # Simple linear regression slope
            corr = np.corrcoef(pred_vals, obs_vals)[0, 1] if len(pred_vals) > 1 else 1.0
            pred_std = np.std(pred_vals) if len(pred_vals) > 1 else 1.0
            obs_std = np.std(obs_vals) if len(obs_vals) > 1 else 1.0
            empirical_slope = corr * (obs_std / pred_std) if pred_std > 0 else 1.0
            
            result['empirical_slope'] = float(empirical_slope)
            logger.debug(f"Empirical calibration slope from bins: {empirical_slope:.3f}")
        
        return result
    
    def _hosmer_lemeshow_test(
        self, y_true: np.ndarray, y_pred: np.ndarray, n_bins: int = 10
    ) -> Tuple[float, float]:
        """Perform Hosmer-Lemeshow goodness-of-fit test.
        
        Tests if observed event rates match expected rates across risk deciles.
        Null hypothesis: Model is well-calibrated.
        
        Args:
            y_true: True binary labels
            y_pred: Predicted probabilities
            n_bins: Number of bins for the test
            
        Returns:
            Tuple of (test_statistic, p_value)
        """
        try:
            # Create bins based on predicted probabilities
            bins = pd.qcut(y_pred, q=n_bins, duplicates='drop')
            
            # Calculate observed and expected for each bin
            observed_events = []
            expected_events = []
            observed_non_events = []
            expected_non_events = []
            
            for bin_label in bins.cat.categories:
                mask = bins == bin_label
                
                obs_events = y_true[mask].sum()
                exp_events = y_pred[mask].sum()
                n_in_bin = mask.sum()
                
                observed_events.append(obs_events)
                expected_events.append(exp_events)
                observed_non_events.append(n_in_bin - obs_events)
                expected_non_events.append(n_in_bin - exp_events)
            
            # Calculate Hosmer-Lemeshow statistic
            observed_events = np.array(observed_events)
            expected_events = np.array(expected_events)
            observed_non_events = np.array(observed_non_events)
            expected_non_events = np.array(expected_non_events)
            
            # Avoid division by zero
            mask_events = expected_events > 0
            mask_non_events = expected_non_events > 0
            
            hl_statistic = 0.0
            if mask_events.any():
                hl_statistic += np.sum(
                    (observed_events[mask_events] - expected_events[mask_events]) ** 2
                    / expected_events[mask_events]
                )
            if mask_non_events.any():
                hl_statistic += np.sum(
                    (observed_non_events[mask_non_events] - expected_non_events[mask_non_events]) ** 2
                    / expected_non_events[mask_non_events]
                )
            
            # Calculate p-value (chi-square distribution with n_bins - 2 degrees of freedom)
            dof = len(bins.cat.categories) - 2
            p_value = 1 - stats.chi2.cdf(hl_statistic, dof)
            
            logger.info(f"Hosmer-Lemeshow test: statistic={hl_statistic:.2f}, p-value={p_value:.4f}")
            
            return float(hl_statistic), float(p_value)
            
        except Exception as e:
            logger.warning(f"Hosmer-Lemeshow test failed: {e}")
            return None, None
    
    def interpret_calibration(self, results: CalibrationResults) -> Dict[str, str]:
        """Provide plain-language interpretation of calibration results.
        
        Args:
            results: CalibrationResults object
            
        Returns:
            Dictionary with interpretation text for each metric
        """
        interpretations = {}
        
        # Brier score interpretation
        brier_vs_baseline = results.brier_score / results.brier_baseline if results.brier_baseline > 0 else 1
        if brier_vs_baseline < 0.9:
            interpretations['brier'] = f"Excellent calibration: Brier score {brier_vs_baseline:.1%} of baseline"
        elif brier_vs_baseline < 1.0:
            interpretations['brier'] = f"Good calibration: Brier score {brier_vs_baseline:.1%} of baseline"
        elif brier_vs_baseline < 1.1:
            interpretations['brier'] = f"Fair calibration: Brier score {brier_vs_baseline:.1%} of baseline"
        else:
            interpretations['brier'] = f"Poor calibration: Brier score {brier_vs_baseline:.1%} of baseline"
        
        # Intercept interpretation
        if abs(results.calibration_intercept) < 0.05:
            interpretations['intercept'] = "No systematic bias in predictions"
        elif results.calibration_intercept > 0.05:
            interpretations['intercept'] = f"Systematic over-prediction (intercept={results.calibration_intercept:.3f})"
        else:
            interpretations['intercept'] = f"Systematic under-prediction (intercept={results.calibration_intercept:.3f})"
        
        # Slope interpretation
        if 0.9 <= results.calibration_slope <= 1.1:
            interpretations['slope'] = "Well-calibrated prediction spread"
        elif results.calibration_slope < 0.9:
            interpretations['slope'] = f"Predictions too extreme (slope={results.calibration_slope:.2f})"
        else:
            interpretations['slope'] = f"Predictions too conservative (slope={results.calibration_slope:.2f})"
        
        # Hosmer-Lemeshow interpretation
        if results.hosmer_lemeshow_pvalue is not None:
            if results.hosmer_lemeshow_pvalue > 0.05:
                interpretations['hosmer_lemeshow'] = f"Good fit (p={results.hosmer_lemeshow_pvalue:.3f} > 0.05)"
            else:
                interpretations['hosmer_lemeshow'] = f"Poor fit (p={results.hosmer_lemeshow_pvalue:.3f} ≤ 0.05)"
        
        return interpretations

    def _spiegelhalter_test(self, y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float]:
        """Compute Spiegelhalter’s z-test for calibration.
        
        z = (O - E) / sqrt(V), where O = sum(y), E = sum(p), V = sum(p*(1-p))
        Returns (z_stat, p_value two-sided)
        """
        p = np.asarray(y_pred, dtype=float)
        y = np.asarray(y_true, dtype=float)
        E = float(np.sum(p))
        O = float(np.sum(y))
        V = float(np.sum(p * (1 - p)))
        if V <= 0:
            return 0.0, 1.0
        z = (O - E) / np.sqrt(V)
        # two-sided p-value from normal approximation
        from scipy.stats import norm
        pval = 2.0 * (1.0 - norm.cdf(abs(z)))
        return float(z), float(pval)

    # ---- New: Extended analysis wrapper ----
    def analyze_comprehensive(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        prediction_type: PredictionType,
        tests: Optional[CalibrationTestConfig] = None,
        hosmer_lemeshow: bool = False,
        n_bins: int = 10,
    ) -> CalibrationResults:
        """Run base analysis and optionally attach extended calibration metrics.
        
        Returns CalibrationResults with optional fields populated based on flags.
        """
        base = self.analyze(y_true, y_pred, prediction_type, hosmer_lemeshow=hosmer_lemeshow)
        if tests is None:
            return base
        
        # ECE/MCE require binning; reuse deciles from base for determinism
        if tests.ece or tests.mce:
            ece, mce = self._compute_ece_mce_from_deciles(base.deciles)
            if tests.ece:
                base.ece = float(ece)
            if tests.mce:
                base.mce = float(mce)
        
        # Brier decomposition (Murphy, 1973): uncertainty, reliability, resolution
        if tests.brier_decomposition:
            rel, res, unc = self._brier_decomposition_from_deciles(base.deciles, prevalence=float(np.mean(y_true)))
            base.brier_reliability = float(rel)
            base.brier_resolution = float(res)
            base.brier_uncertainty = float(unc)
        
        # Spiegelhalter's test already supported separately via flag; base already includes HL when requested.
        # Other advanced flags will be implemented in later tasks.
        if tests.spiegelhalter:
            z, pval = self._spiegelhalter_test(y_true, y_pred)
            base.deciles["spiegelhalter_z"] = z
            base.deciles["spiegelhalter_pvalue"] = pval
        
        # ICI (Integrated Calibration Index): mean absolute calibration error across predictions
        # ICI should be the mean absolute difference between predicted and observed probabilities
        # within bins, weighted by bin size - this is different from simple prediction error
        if tests.ici:
            # Calculate ICI using the deciles bins for consistency
            ici_value = self._compute_ici_from_deciles(base.deciles)
            base.ici = float(ici_value)
        
        # Risk-stratified calibration: low/medium/high by predicted risk tertiles (or bins)
        if tests.risk_stratified:
            base.risk_stratified = self._risk_stratified_summary(y_true, y_pred)
        
        # Cox Calibration test: assess calibration using regression approach
        if tests.cox_calibration:
            cox_results = self._cox_calibration_test(y_true, y_pred)
            base.cox_calibration = cox_results
        
        return base
    
    # ---- Helpers for extended metrics ----
    def _compute_ece_mce_from_deciles(self, deciles: Dict[str, List[float]]) -> Tuple[float, float]:
        """Compute ECE and MCE from decile table.
        
        ECE = sum_i (n_i/N) * |obs_i - pred_i|
        MCE = max_i |obs_i - pred_i|
        """
        n = np.asarray(deciles.get('n', []), dtype=float)
        pred = np.asarray(deciles.get('mean_predicted', []), dtype=float)
        obs = np.asarray(deciles.get('mean_observed', []), dtype=float)
        if len(n) == 0 or n.sum() == 0:
            return 0.0, 0.0
        weights = n / n.sum()
        abs_err = np.abs(obs - pred)
        ece = float(np.sum(weights * abs_err))
        mce = float(np.max(abs_err))
        return ece, mce
    
    def _brier_decomposition_from_deciles(
        self, deciles: Dict[str, List[float]], prevalence: float
    ) -> Tuple[float, float, float]:
        """Decompose Brier score into reliability, resolution, and uncertainty using bins.
        
        reliability = sum_i (n_i/N) * (pred_i - obs_i)^2
        resolution  = sum_i (n_i/N) * (obs_i - p)^2
        uncertainty = p * (1 - p)
        """
        n = np.asarray(deciles.get('n', []), dtype=float)
        pred = np.asarray(deciles.get('mean_predicted', []), dtype=float)
        obs = np.asarray(deciles.get('mean_observed', []), dtype=float)
        if len(n) == 0 or n.sum() == 0:
            return 0.0, 0.0, float(prevalence * (1 - prevalence))
        weights = n / n.sum()
        reliability = float(np.sum(weights * (pred - obs) ** 2))
        resolution = float(np.sum(weights * (obs - prevalence) ** 2))
        uncertainty = float(prevalence * (1 - prevalence))
        return reliability, resolution, uncertainty

    def _compute_ici_from_deciles(self, deciles: Dict[str, List[float]]) -> float:
        """Compute ICI (Integrated Calibration Index) from decile table.
        
        ICI is the mean absolute calibration error weighted by bin size.
        This is the correct definition of ICI, not the simple mean absolute error.
        
        ICI = sum_i (n_i/N) * |obs_i - pred_i|
        """
        n = np.asarray(deciles.get('n', []), dtype=float)
        pred = np.asarray(deciles.get('mean_predicted', []), dtype=float)
        obs = np.asarray(deciles.get('mean_observed', []), dtype=float)
        
        if len(n) == 0 or n.sum() == 0:
            return 0.0
            
        weights = n / n.sum()
        abs_err = np.abs(obs - pred)
        ici = float(np.sum(weights * abs_err))
        return ici

    def _risk_stratified_summary(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Dict[str, float]]:
        """Summarize calibration within risk strata: low/medium/high tertiles by prediction."""
        q = np.quantile(y_pred, [1/3, 2/3])
        strata = {
            'low': y_pred <= q[0],
            'medium': (y_pred > q[0]) & (y_pred <= q[1]),
            'high': y_pred > q[1],
        }
        out: Dict[str, Dict[str, float]] = {}
        for name, mask in strata.items():
            if np.sum(mask) == 0:
                out[name] = {'n': 0, 'mean_predicted': 0.0, 'mean_observed': 0.0}
                continue
            mp = float(np.mean(y_pred[mask]))
            mo = float(np.mean(y_true[mask]))
            out[name] = {'n': int(np.sum(mask)), 'mean_predicted': mp, 'mean_observed': mo}
        return out

    def _cox_calibration_test(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Cox Calibration test using logistic regression.
        
        Tests calibration by fitting: logit(P(Y=1)) = α + β * logit(predicted_prob)
        Well-calibrated model should have α ≈ 0 and β ≈ 1.
        
        Returns:
            Dictionary with intercept, slope, their std errors, p-values, and overall test
        """
        try:
            from scipy.stats import chi2
            from sklearn.linear_model import LogisticRegression
            import warnings
            
            # Handle edge cases
            y_pred_clipped = np.clip(y_pred, 1e-15, 1 - 1e-15)  # Avoid log(0) and log(inf)
            
            # Convert predicted probabilities to logits
            logit_pred = np.log(y_pred_clipped / (1 - y_pred_clipped))
            
            # Fit logistic regression: logit(P(Y=1)) = α + β * logit(predicted_prob)
            X = logit_pred.reshape(-1, 1)
            
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = LogisticRegression(fit_intercept=True, solver='lbfgs', max_iter=1000)
                model.fit(X, y_true)
            
            intercept = float(model.intercept_[0])
            slope = float(model.coef_[0][0])
            
            # Compute standard errors using Fisher information approximation
            # For logistic regression: Var(β) ≈ (X'WX)^(-1) where W = diag(p_i(1-p_i))
            pred_probs = model.predict_proba(X)[:, 1]
            weights = pred_probs * (1 - pred_probs)
            
            # Design matrix with intercept
            X_design = np.column_stack([np.ones(len(X)), X.flatten()])
            
            # Weighted information matrix
            W = np.diag(weights)
            try:
                fisher_info = X_design.T @ W @ X_design
                covariance = np.linalg.inv(fisher_info)
                intercept_se = float(np.sqrt(covariance[0, 0]))
                slope_se = float(np.sqrt(covariance[1, 1]))
            except np.linalg.LinAlgError:
                # Fallback if matrix is singular
                intercept_se = float('nan')
                slope_se = float('nan')
            
            # Individual coefficient p-values (Wald tests)
            if not np.isnan(intercept_se) and intercept_se > 0:
                intercept_z = intercept / intercept_se
                intercept_pvalue = float(2 * (1 - chi2.cdf(intercept_z**2, df=1)))
            else:
                intercept_pvalue = float('nan')
                
            if not np.isnan(slope_se) and slope_se > 0:
                slope_z = (slope - 1) / slope_se  # Test H0: β = 1
                slope_pvalue = float(2 * (1 - chi2.cdf(slope_z**2, df=1)))
            else:
                slope_pvalue = float('nan')
            
            # Overall calibration test: H0: α=0 AND β=1
            if not np.isnan(intercept_se) and not np.isnan(slope_se):
                # Joint test using Wald statistic
                deviation = np.array([intercept, slope - 1])
                cov_sub = covariance[:2, :2]  # Covariance of intercept and slope
                try:
                    wald_stat = deviation.T @ np.linalg.inv(cov_sub) @ deviation
                    overall_pvalue = float(1 - chi2.cdf(wald_stat, df=2))
                except np.linalg.LinAlgError:
                    overall_pvalue = float('nan')
            else:
                overall_pvalue = float('nan')
            
            return {
                'intercept': intercept,
                'intercept_se': intercept_se,
                'intercept_pvalue': intercept_pvalue,
                'slope': slope,
                'slope_se': slope_se,
                'slope_pvalue': slope_pvalue,
                'overall_pvalue': overall_pvalue,
                'well_calibrated': overall_pvalue > 0.05 if not np.isnan(overall_pvalue) else False
            }
            
        except Exception as e:
            # Return default values if computation fails
            return {
                'intercept': float('nan'),
                'intercept_se': float('nan'),
                'intercept_pvalue': float('nan'),
                'slope': float('nan'),
                'slope_se': float('nan'),
                'slope_pvalue': float('nan'),
                'overall_pvalue': float('nan'),
                'well_calibrated': False
            }