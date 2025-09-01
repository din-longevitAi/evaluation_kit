"""HTML report generation for EvaKit using Jinja2 templates."""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List

import pandas as pd
from jinja2 import Environment, FileSystemLoader, select_autoescape

logger = logging.getLogger(__name__)
def interpret_roc_auc(auc: float) -> Dict[str, Any]:
    if auc is None:
        return {"grade": "?", "text": "Unknown", "color": "#6c757d"}
    if auc >= 0.9:
        return {"grade": "A", "text": "Excellent discrimination", "color": "#28a745"}
    if auc >= 0.8:
        return {"grade": "B", "text": "Good discrimination", "color": "#17a2b8"}
    if auc >= 0.7:
        return {"grade": "C", "text": "Fair discrimination", "color": "#ffc107"}
    if auc >= 0.6:
        return {"grade": "D", "text": "Marginal discrimination", "color": "#fd7e14"}
    return {"grade": "F", "text": "Poor discrimination", "color": "#dc3545"}


def generate_strengths(ms: Dict[str, Any]) -> list:
    strengths = []
    auc = ms.get('discrimination', {}).get('roc_auc')
    if auc and auc >= 0.8:
        strengths.append(f"Strong discrimination (ROC-AUC={auc:.3f})")
    elif auc and auc >= 0.7:
        strengths.append(f"Good discrimination (ROC-AUC={auc:.3f})")
    elif auc and auc >= 0.6:
        strengths.append(f"Moderate discrimination (ROC-AUC={auc:.3f})")
    
    pr_auc = ms.get('discrimination', {}).get('pr_auc')
    prev = ms.get('data_summary', {}).get('prevalence')
    if pr_auc and prev and prev > 0:
        pr_lift = pr_auc / prev
        if pr_lift >= 3:
            strengths.append(f"Excellent PR performance ({pr_lift:.1f}× baseline)")
        elif pr_lift >= 2:
            strengths.append(f"Good PR performance ({pr_lift:.1f}× baseline)")
    
    ece = ms.get('calibration', {}).get('ece')
    if ece is not None and ece < 0.05:
        strengths.append(f"Excellent calibration (ECE={ece:.3f})")
    elif ece is not None and ece < 0.1:
        strengths.append(f"Good calibration (ECE={ece:.3f})")
    
    bss = ms.get('calibration', {}).get('brier_skill_score')
    if bss is not None and bss > 0.2:
        strengths.append(f"Positive calibration skill (BSS={bss:.3f})")
    elif bss is not None and bss > 0:
        strengths.append(f"Some calibration skill (BSS={bss:.3f})")
    
    slope = ms.get('calibration', {}).get('calibration_slope')
    if slope is not None and 0.9 <= slope <= 1.1:
        strengths.append("Well-calibrated probability spread")
    
    # Ensure we always return something
    if not strengths:
        if auc and auc > 0.5:
            strengths.append("Better than random prediction")
        n_samples = ms.get('data_summary', {}).get('n_samples')
        if n_samples and n_samples >= 10000:
            strengths.append(f"Large evaluation dataset (n={n_samples:,})")
    
    return strengths[:3]


def _render_calibration_details_html(ms: Dict[str, Any]) -> str:
    """Render calibration details as HTML with explanations."""
    cal = ms.get('calibration', {})
    
    html = '''
    <div class="calibration-metrics-table">
        <table style="width: 100%; border-collapse: collapse; margin: 1rem 0;">
            <thead>
                <tr style="background: #f8f9fa; border-bottom: 2px solid #dee2e6;">
                    <th style="padding: 0.75rem; text-align: left; font-weight: 600; color: #0066cc;">Metric</th>
                    <th style="padding: 0.75rem; text-align: center; font-weight: 600; color: #0066cc;">Value</th>
                    <th style="padding: 0.75rem; text-align: left; font-weight: 600; color: #0066cc;">Interpretation</th>
                </tr>
            </thead>
            <tbody>
    '''
    
    # Define metrics with their explanations
    metrics_info = [
        ('ece', 'Expected Calibration Error (ECE)', 
         'Average difference between predicted and observed probabilities. <strong>Lower is better.</strong> &lt;0.05: Excellent, 0.05-0.10: Good, &gt;0.15: Poor calibration.'),
        ('mce', 'Maximum Calibration Error (MCE)', 
         'Worst calibration error across all confidence bins. <strong>Lower is better.</strong> Shows the maximum miscalibration in any prediction range.'),
        ('ici', 'Integrated Calibration Index (ICI)', 
         'Weighted mean absolute calibration error across all bins. <strong>Lower is better.</strong> Similar to ECE but may use different binning strategy.'),
        ('brier_score', 'Brier Score', 
         'Overall prediction accuracy combining calibration and discrimination. <strong>Lower is better.</strong> 0=Perfect, closer to baseline=poor.'),
        ('brier_skill_score', 'Brier Skill Score', 
         'Improvement over baseline predictions. <strong>Higher is better.</strong> &gt;0: Better than baseline, &lt;0: Worse than baseline, 0: Same as baseline.'),
        ('brier_reliability', 'Brier Reliability', 
         'Calibration component of Brier score. <strong>Lower is better.</strong> Measures how well predicted probabilities match observed frequencies.'),
        ('brier_resolution', 'Brier Resolution', 
         'Discrimination component of Brier score. <strong>Higher is better.</strong> Measures ability to distinguish between different risk groups.'),
        ('brier_uncertainty', 'Brier Uncertainty', 
         'Baseline uncertainty in the data. <strong>Fixed value.</strong> Represents the irreducible uncertainty due to outcome prevalence.'),
        ('calibration_slope', 'Calibration Slope', 
         'Relationship between predicted and observed probabilities. <strong>Ideal: 1.0.</strong> &lt;1: Overprediction, &gt;1: Underprediction.'),
        ('calibration_intercept', 'Calibration Intercept', 
         'Systematic bias in predictions. <strong>Ideal: 0.0.</strong> &gt;0: Systematic overprediction, &lt;0: Systematic underprediction.')
    ]
    
    for metric_key, metric_name, explanation in metrics_info:
        value = cal.get(metric_key)
        if value is not None:
            # Color coding based on metric performance
            if metric_key in ['ece', 'mce', 'ici']:
                color = '#198754' if value < 0.05 else '#fd7e14' if value < 0.15 else '#dc3545'
            elif metric_key == 'brier_skill_score':
                color = '#198754' if value > 0 else '#dc3545' if value < -0.1 else '#fd7e14'
            elif metric_key == 'calibration_slope':
                color = '#198754' if 0.8 <= value <= 1.2 else '#fd7e14' if 0.6 <= value <= 1.4 else '#dc3545'
            elif metric_key == 'calibration_intercept':
                color = '#198754' if abs(value) < 0.1 else '#fd7e14' if abs(value) < 0.5 else '#dc3545'
            else:
                color = '#0066cc'
                
            html += f'''
                <tr style="border-bottom: 1px solid #e9ecef;">
                    <td style="padding: 0.75rem; font-weight: 500;">{metric_name}</td>
                    <td style="padding: 0.75rem; text-align: center; font-weight: 600; color: {color};">{value:.3f}</td>
                    <td style="padding: 0.75rem; font-size: 0.9rem; color: #6c757d;">{explanation}</td>
                </tr>
            '''
    
    html += '''
            </tbody>
        </table>
    </div>
    '''
    
    # Add Spiegelhalter test results if available
    deciles = cal.get('deciles', {})
    spiegelhalter_z = deciles.get('spiegelhalter_z')
    spiegelhalter_pvalue = deciles.get('spiegelhalter_pvalue')
    
    if spiegelhalter_z is not None and spiegelhalter_pvalue is not None:
        # Determine interpretation and color
        if spiegelhalter_pvalue > 0.05:
            interpretation = f"Good calibration (p={spiegelhalter_pvalue:.3f} > 0.05) - No significant miscalibration detected"
            color = '#198754'  # Green
        else:
            interpretation = f"Poor calibration (p={spiegelhalter_pvalue:.3f} ≤ 0.05) - Significant miscalibration detected"
            color = '#dc3545'  # Red
            
        html += f'''
        <div class="spiegelhalter-test" style="margin-top: 1.5rem; padding: 1rem; border: 1px solid #dee2e6; border-radius: 8px; background: #f8f9fa;">
            <h4 style="color: #0066cc; margin-bottom: 0.75rem; font-size: 1.1rem;">🧪 Spiegelhalter's Test for Calibration</h4>
            <div style="margin-bottom: 0.5rem;">
                <strong>Z-statistic:</strong> <span style="color: {color}; font-weight: 600;">{spiegelhalter_z:.3f}</span>
            </div>
            <div style="margin-bottom: 0.75rem;">
                <strong>P-value:</strong> <span style="color: {color}; font-weight: 600;">{spiegelhalter_pvalue:.6f}</span>
            </div>
            <div style="font-size: 0.9rem; color: #6c757d; line-height: 1.4;">
                <strong>Interpretation:</strong> {interpretation}
            </div>
            <div style="font-size: 0.85rem; color: #6c757d; margin-top: 0.5rem; font-style: italic;">
                Tests if observed outcomes match predicted probabilities across the entire dataset using normal approximation.
            </div>
        </div>
        '''
    
    # Add Risk-Stratified calibration analysis if available
    risk_stratified = cal.get('risk_stratified')
    if risk_stratified and isinstance(risk_stratified, dict):
        html += '''
        <div class="risk-stratified-analysis" style="margin-top: 1.5rem; padding: 1rem; border: 1px solid #dee2e6; border-radius: 8px; background: #f8f9fa;">
            <h4 style="color: #0066cc; margin-bottom: 0.75rem; font-size: 1.1rem;">📊 Risk-Stratified Calibration Analysis</h4>
            <p style="font-size: 0.9rem; color: #6c757d; margin-bottom: 1rem;">
                Calibration performance across different risk groups (tertiles based on predicted probabilities).
            </p>
            <div class="risk-strata-grid" style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 1rem;">
        '''
        
        # Define risk group styling
        risk_colors = {
            'low': '#28a745',
            'medium': '#ffc107', 
            'high': '#dc3545'
        }
        
        risk_labels = {
            'low': '🟢 Low Risk',
            'medium': '🟡 Medium Risk',
            'high': '🔴 High Risk'
        }
        
        for risk_level in ['low', 'medium', 'high']:
            if risk_level in risk_stratified:
                data = risk_stratified[risk_level]
                n = data.get('n', 0)
                mean_pred = data.get('mean_predicted', 0)
                mean_obs = data.get('mean_observed', 0)
                
                if n > 0:
                    calibration_error = abs(mean_pred - mean_obs)
                    error_color = '#198754' if calibration_error < 0.05 else '#fd7e14' if calibration_error < 0.1 else '#dc3545'
                    
                    html += f'''
                    <div class="risk-stratum" style="padding: 0.75rem; border: 1px solid {risk_colors[risk_level]}; border-radius: 6px; background: white;">
                        <div style="font-weight: 600; color: {risk_colors[risk_level]}; margin-bottom: 0.5rem;">
                            {risk_labels[risk_level]}
                        </div>
                        <div style="font-size: 0.85rem; margin-bottom: 0.25rem;">
                            <strong>N:</strong> {n:,}
                        </div>
                        <div style="font-size: 0.85rem; margin-bottom: 0.25rem;">
                            <strong>Mean Predicted:</strong> {mean_pred:.3f}
                        </div>
                        <div style="font-size: 0.85rem; margin-bottom: 0.25rem;">
                            <strong>Mean Observed:</strong> {mean_obs:.3f}
                        </div>
                        <div style="font-size: 0.85rem; padding-top: 0.5rem; border-top: 1px solid #eee;">
                            <strong>Calibration Error:</strong> 
                            <span style="color: {error_color}; font-weight: 600;">{calibration_error:.3f}</span>
                        </div>
                    </div>
                    '''
        
        html += '''
            </div>
            <div style="font-size: 0.85rem; color: #6c757d; margin-top: 1rem; font-style: italic;">
                Good calibration shows similar predicted and observed rates within each risk group. Large differences indicate miscalibration in specific risk ranges.
            </div>
        </div>
        '''
    
    # Cox Calibration test results
    cox_calibration = ms.get('calibration', {}).get('cox_calibration')
    if cox_calibration:
        intercept = cox_calibration.get('intercept')
        slope = cox_calibration.get('slope')
        overall_pvalue = cox_calibration.get('overall_pvalue')
        well_calibrated = cox_calibration.get('well_calibrated', False)
        
        if intercept is not None and intercept == intercept:  # Check for NaN
            test_result = "Pass" if well_calibrated else "Fail"
            test_color = "#28a745" if well_calibrated else "#dc3545"
            
            html += f'''
        <div class="cox-calibration-test" style="margin-top: 1.5rem; padding: 1rem; border: 1px solid #dee2e6; border-radius: 8px; background: #f8f9fa;">
            <h4 style="color: #0066cc; margin-bottom: 0.75rem; font-size: 1.1rem;">🧮 Cox Calibration Test</h4>
            <div style="margin-bottom: 0.5rem;">
                <strong>Test Result:</strong> <span style="color: {test_color}; font-weight: 600;">{test_result}</span>
                {f' (p={overall_pvalue:.4f})' if overall_pvalue is not None and overall_pvalue == overall_pvalue else ''}
            </div>
            <div style="margin-bottom: 0.5rem;">
                <strong>Intercept (α):</strong> <span style="font-weight: 600;">{intercept:.4f}</span>
                <span style="color: #6c757d; font-size: 0.9rem;">{'✓ Well-calibrated bias' if abs(intercept) < 0.05 else '⚠ Systematic bias detected'}</span>
            </div>
            <div style="margin-bottom: 0.75rem;">
                <strong>Slope (β):</strong> <span style="font-weight: 600;">{slope:.4f}</span>
                <span style="color: #6c757d; font-size: 0.9rem;">{'✓ Good calibration spread' if 0.8 <= slope <= 1.2 else '⚠ Calibration spread issue'}</span>
            </div>
            <div style="font-size: 0.85rem; color: #6c757d; margin-top: 1rem; font-style: italic;">
                <strong>Interpretation:</strong> Cox calibration tests whether predicted probabilities are well-calibrated using logistic regression. 
                Well-calibrated models should have α≈0 (no bias) and β≈1 (proper spread).
            </div>
        </div>
        '''
    
    return html


def _create_threshold_table_html(threshold_csv_path: Path) -> str:
    """Create HTML table from threshold analysis CSV."""
    import pandas as pd
    
    if not threshold_csv_path.exists():
        return '<p style="color: #6c757d;">Threshold analysis table not available.</p>'
    
    try:
        df = pd.read_csv(threshold_csv_path)
        
        html = '''
        <div class="threshold-table-container">
            <table style="width: 100%; border-collapse: collapse; margin: 1rem 0; font-size: 0.9rem;">
                <thead>
                    <tr style="background: #f8f9fa; border-bottom: 2px solid #dee2e6;">
                        <th style="padding: 0.75rem; text-align: left; font-weight: 600; color: #0066cc; border-right: 1px solid #dee2e6;">Threshold</th>
                        <th style="padding: 0.75rem; text-align: center; font-weight: 600; color: #0066cc; border-right: 1px solid #dee2e6;">Sensitivity</th>
                        <th style="padding: 0.75rem; text-align: center; font-weight: 600; color: #0066cc; border-right: 1px solid #dee2e6;">Specificity</th>
                        <th style="padding: 0.75rem; text-align: center; font-weight: 600; color: #0066cc; border-right: 1px solid #dee2e6;">PPV</th>
                        <th style="padding: 0.75rem; text-align: center; font-weight: 600; color: #0066cc; border-right: 1px solid #dee2e6;">NPV</th>
                        <th style="padding: 0.75rem; text-align: center; font-weight: 600; color: #0066cc; border-right: 1px solid #dee2e6;">F1 Score</th>
                        <th style="padding: 0.75rem; text-align: center; font-weight: 600; color: #0066cc;">Youden's J</th>
                    </tr>
                </thead>
                <tbody>
        '''
        
        # Define optimal thresholds and their descriptions
        optimal_thresholds = {
            'SENS95': '95% Sensitivity',
            'PPV95': '95% Precision', 
            'YOUDEN_OPT': 'Youden Optimal',
            'F1_OPT': 'F1 Optimal',
            'LIFT_OPT': 'Lift Optimal'
        }
        
        # Add rows for optimal thresholds
        for idx, row in df.iterrows():
            threshold = row['threshold']
            
            # Determine if this is an optimal threshold
            if threshold in optimal_thresholds:
                bg_color = "#e8f4fd"
                threshold_label = f"<strong>{optimal_thresholds[threshold]}</strong><br><small>({threshold})</small>"
                row_style = f'background: {bg_color}; border-bottom: 1px solid #dee2e6;'
            elif isinstance(threshold, (int, float)):
                threshold_label = f"{threshold:.2f}"
                row_style = 'border-bottom: 1px solid #e9ecef;'
            else:
                continue  # Skip non-numeric thresholds not in optimal list
            
            # Calculate F1 score if not present
            sensitivity = row.get('sensitivity', 0)
            ppv = row.get('ppv', 0)
            f1_score = 2 * (sensitivity * ppv) / (sensitivity + ppv) if (sensitivity + ppv) > 0 else 0
            
            html += f'''
                <tr style="{row_style}">
                    <td style="padding: 0.75rem; font-weight: 500; border-right: 1px solid #dee2e6;">{threshold_label}</td>
                    <td style="padding: 0.75rem; text-align: center; border-right: 1px solid #dee2e6;">{sensitivity:.3f}</td>
                    <td style="padding: 0.75rem; text-align: center; border-right: 1px solid #dee2e6;">{row.get('specificity', 0):.3f}</td>
                    <td style="padding: 0.75rem; text-align: center; border-right: 1px solid #dee2e6;">{ppv:.3f}</td>
                    <td style="padding: 0.75rem; text-align: center; border-right: 1px solid #dee2e6;">{row.get('npv', 0):.3f}</td>
                    <td style="padding: 0.75rem; text-align: center; border-right: 1px solid #dee2e6;">{f1_score:.3f}</td>
                    <td style="padding: 0.75rem; text-align: center;">{row.get('youden_j', 0):.3f}</td>
                </tr>
            '''
        
        html += '''
                </tbody>
            </table>
            <div style="margin-top: 1rem; padding: 1rem; background: #f8f9fa; border-radius: 8px; font-size: 0.85rem; color: #6c757d;">
                <p style="margin: 0;"><strong>Note:</strong> Highlighted rows show optimal thresholds for different clinical objectives. Regular thresholds (0.1, 0.15, 0.2, etc.) provide reference points for comparison.</p>
            </div>
        </div>
        '''
        
        return html
        
    except Exception as e:
        return f'<p style="color: #dc3545;">Error loading threshold table: {str(e)}</p>'


def generate_limitations(ms: Dict[str, Any]) -> list:
    limitations = []
    
    auc = ms.get('discrimination', {}).get('roc_auc')
    if auc and auc < 0.6:
        limitations.append(f"Poor discrimination (ROC-AUC={auc:.3f})")
    elif auc and auc < 0.7:
        limitations.append(f"Limited discrimination (ROC-AUC={auc:.3f})")
    
    ece = ms.get('calibration', {}).get('ece')
    if ece is not None and ece > 0.2:
        limitations.append(f"Poor calibration (ECE={ece:.3f})")
    elif ece is not None and ece > 0.1:
        limitations.append(f"Calibration needs improvement (ECE={ece:.3f})")
    
    slope = ms.get('calibration', {}).get('calibration_slope')
    intercept = ms.get('calibration', {}).get('calibration_intercept')
    if slope is not None:
        if slope < 0.8:
            limitations.append(f"Predictions too extreme (slope={slope:.2f})")
        elif slope > 1.2:
            limitations.append(f"Predictions too conservative (slope={slope:.2f})")
        elif slope < 0.9 or slope > 1.1:
            limitations.append(f"Suboptimal prediction spread (slope={slope:.2f})")
    
    if intercept is not None:
        if intercept < -0.5:
            limitations.append(f"Systematic under-prediction (intercept={intercept:.2f})")
        elif intercept > 0.5:
            limitations.append(f"Systematic over-prediction (intercept={intercept:.2f})")
    
    bss = ms.get('calibration', {}).get('brier_skill_score')
    if bss is not None and bss < -0.1:
        limitations.append(f"Worse than baseline calibration (BSS={bss:.3f})")
    elif bss is not None and bss < 0:
        limitations.append(f"No calibration benefit over baseline (BSS={bss:.3f})")
    
    prev = ms.get('data_summary', {}).get('prevalence')
    pr_auc = ms.get('discrimination', {}).get('pr_auc')
    if prev and pr_auc and prev > 0:
        pr_lift = pr_auc / prev
        if pr_lift < 1.5:
            limitations.append(f"Minimal PR improvement ({pr_lift:.1f}× baseline)")
        elif pr_lift < 2.0:
            limitations.append(f"Modest PR improvement ({pr_lift:.1f}× baseline)")
    
    # Ensure we always return something
    if not limitations:
        if auc and auc < 0.8:
            limitations.append("Room for discrimination improvement")
        if ece is not None and ece > 0.05:
            limitations.append("Calibration could be optimized")
    
    return limitations[:3]



def _env(templates_dir: Path) -> Environment:
    env = Environment(
        loader=FileSystemLoader(str(templates_dir)),
        autoescape=select_autoescape(['html', 'xml'])
    )
    
    # Add custom filters
    def number_format(value):
        """Format numbers with thousands separator."""
        if isinstance(value, (int, float)):
            return f"{value:,}"
        return value
    
    env.filters['number_format'] = number_format
    return env


def _format_threshold_rows(threshold_csv_path: Path) -> List[Dict[str, Any]]:
    if not threshold_csv_path.exists():
        return []
    df = pd.read_csv(threshold_csv_path)

    # Normalize to string display for matching and deduplication
    def as_disp(v) -> str:
        try:
            # numeric
            return f"{float(v):.3f}"
        except Exception:
            return str(v)

    df["threshold_display"] = df["threshold"].apply(as_disp)

    label_targets = ["LIFT_OPT", "F1_OPT", "YOUDEN_OPT", "SENS95", "PPV95"]
    numeric_targets = [f"{t:.3f}" for t in [0.2, 0.4, 0.6, 0.8]]

    # Select rows matching either numeric or label targets
    sel = df[(df["threshold_display"].isin(numeric_targets)) | (df["threshold_display"].isin(label_targets))].copy()

    # Deduplicate by threshold_display keeping first occurrence
    sel = sel.drop_duplicates(subset=["threshold_display"], keep="first")

    # Desired order
    order_map = {v: i for i, v in enumerate(numeric_targets)}
    order_map.update({"LIFT_OPT": 10, "F1_OPT": 11, "YOUDEN_OPT": 12, "SENS95": 13, "PPV95": 14})
    sel["__order"] = sel["threshold_display"].map(lambda x: order_map.get(x, 99))
    sel = sel.sort_values(["__order"]).drop(columns=["__order"])  # stable

    # Columns to display
    cols = [
        "threshold_display", "tp", "fp", "fn", "tn",
        "sensitivity", "specificity", "fpr", "fnr",
        "ppv", "npv", "lift", "youden_j",
    ]

    def fmt_num(v):
        try:
            fv = float(v)
            return f"{int(fv)}" if fv.is_integer() else f"{fv:.3f}"
        except Exception:
            return str(v)

    rows: List[Dict[str, Any]] = []
    for _, r in sel.iterrows():
        row_dict = {}
        for c in cols:
            if c in r:
                row_dict[c] = r[c] if c == "threshold_display" else fmt_num(r[c])
        rows.append(row_dict)
    return rows


def _load_clinical_metrics(results_dir: Path) -> Dict[str, Any]:
    p = results_dir / 'clinical_metrics.json'
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}


def _render_clinical_impact_html(clinical: Dict[str, Any], prevalence: float) -> str:
    if not clinical:
        return ""
    # Minimal inline table
    rows_html = ""
    for k in sorted(clinical.keys()):
        m = clinical[k]
        nns = m.get('nns', 0)
        cls = 'nns-good' if (isinstance(nns, (int, float)) and nns < 10) else 'nns-moderate' if (isinstance(nns, (int, float)) and nns < 50) else 'nns-poor'
        rows_html += f"""
        <tr>
          <td>{k.replace('threshold_','')}</td>
          <td class=\"{cls}\">{m.get('nns','')}</td>
          <td>{m.get('false_positives_per_1000','')}</td>
          <td>{m.get('false_negatives_per_1000','')}</td>
        </tr>
        """
    return f"""
    <h2>Clinical Impact Analysis</h2>
    <p>Based on a population prevalence of {prevalence:.1%}</p>
    <table class=\"metrics-table\">
      <thead>
        <tr>
          <th>Threshold</th>
          <th>NNS*</th>
          <th>False Positives per 1000</th>
          <th>False Negatives per 1000</th>
        </tr>
      </thead>
      <tbody>
        {rows_html}
      </tbody>
    </table>
    <p class=\"footnote\">*NNS = Number Needed to Screen (patients to test to find one true case)</p>
    """


def _render_clinical_impact_details_html(clinical_metrics: Dict[str, Any], prevalence: float) -> str:
    """Render clinical impact analysis as HTML with consistent styling."""
    if not clinical_metrics:
        return '<p style="color: #6c757d;">Clinical impact analysis not available.</p>'
    
    html = '''
    <div class="clinical-impact-table">
        <table style="width: 100%; border-collapse: collapse; margin: 1rem 0;">
            <thead>
                <tr style="background: #f8f9fa; border-bottom: 2px solid #dee2e6;">
                    <th style="padding: 0.75rem; text-align: left; font-weight: 600; color: #0066cc;">Threshold</th>
                    <th style="padding: 0.75rem; text-align: center; font-weight: 600; color: #0066cc;">NNS</th>
                    <th style="padding: 0.75rem; text-align: center; font-weight: 600; color: #0066cc;">FP per 1000</th>
                    <th style="padding: 0.75rem; text-align: center; font-weight: 600; color: #0066cc;">FN per 1000</th>
                    <th style="padding: 0.75rem; text-align: center; font-weight: 600; color: #0066cc;">TP per 1000</th>
                    <th style="padding: 0.75rem; text-align: center; font-weight: 600; color: #0066cc;">TN per 1000</th>
                </tr>
            </thead>
            <tbody>
    '''
    
    # Create a mapping of threshold labels to clean names
    threshold_labels = {
        'threshold_0.200': '0.2 (Fixed)',
        'threshold_0.400': '0.4 (Fixed)', 
        'threshold_0.600': '0.6 (Fixed)',
        'threshold_0.800': '0.8 (Fixed)',
        'threshold_youden_optimal': 'Youden Optimal',
        'threshold_f1_optimal': 'F1 Optimal',
        'threshold_lift_optimal': 'Lift Optimal',
        'threshold_sens_95': '95% Sensitivity',
        'threshold_ppv_95': '95% Precision'
    }
    
    # Sort thresholds by type: fixed first, then optimal
    fixed_thresholds = [k for k in clinical_metrics.keys() if k.startswith('threshold_0.')]
    optimal_thresholds = [k for k in clinical_metrics.keys() if k not in fixed_thresholds]
    
    sorted_keys = sorted(fixed_thresholds) + sorted(optimal_thresholds)
    
    for threshold_key in sorted_keys:
        if threshold_key not in clinical_metrics:
            continue
            
        metrics = clinical_metrics[threshold_key]
        threshold_label = threshold_labels.get(threshold_key, threshold_key.replace('threshold_', ''))
        
        # Extract values with safe defaults
        nns = metrics.get('nns', 0)
        fp_1000 = metrics.get('false_positives_per_1000', 0)
        fn_1000 = metrics.get('false_negatives_per_1000', 0)
        tp_1000 = metrics.get('true_positives_per_1000', 0)
        tn_1000 = metrics.get('true_negatives_per_1000', 0)
        
        # Color coding for NNS (lower is better)
        if isinstance(nns, (int, float)) and nns > 0:
            if nns < 10:
                nns_color = "#198754"  # Success green
                nns_text = "Excellent"
            elif nns < 50:
                nns_color = "#fd7e14"  # Warning orange  
                nns_text = "Moderate"
            else:
                nns_color = "#dc3545"  # Danger red
                nns_text = "High"
            nns_display = f'<span style="color: {nns_color}; font-weight: 600;">{nns:.1f}</span>'
        else:
            nns_display = '—'
        
        # Color coding for FP/FN (lower is better)
        fp_color = "#dc3545" if fp_1000 > 100 else "#fd7e14" if fp_1000 > 50 else "#198754"
        fn_color = "#dc3545" if fn_1000 > 50 else "#fd7e14" if fn_1000 > 20 else "#198754"
        
        html += f'''
                <tr style="border-bottom: 1px solid #dee2e6;">
                    <td style="padding: 0.75rem; font-weight: 600;">{threshold_label}</td>
                    <td style="padding: 0.75rem; text-align: center;">{nns_display}</td>
                    <td style="padding: 0.75rem; text-align: center; color: {fp_color}; font-weight: 500;">{fp_1000:.0f}</td>
                    <td style="padding: 0.75rem; text-align: center; color: {fn_color}; font-weight: 500;">{fn_1000:.0f}</td>
                    <td style="padding: 0.75rem; text-align: center; color: #198754; font-weight: 500;">{tp_1000:.0f}</td>
                    <td style="padding: 0.75rem; text-align: center; color: #198754; font-weight: 500;">{tn_1000:.0f}</td>
                </tr>
        '''
    
    html += '''
            </tbody>
        </table>
        <div style="margin-top: 1rem; padding: 1rem; background: #f8f9fa; border-radius: 8px; border-left: 4px solid #0066cc;">
            <p style="margin: 0; font-size: 0.9rem; color: #495057;">
                <strong>Numbers Needed to Screen (NNS):</strong> Patients to test to find one true positive case. 
                <span style="color: #198754;">●</span> &lt;10: Excellent 
                <span style="color: #fd7e14;">●</span> 10-50: Moderate 
                <span style="color: #dc3545;">●</span> &gt;50: High<br>
                <strong>Population Prevalence:</strong> {prevalence:.1%} | 
                <strong>Per 1000 Patients:</strong> Expected outcomes when screening 1000 patients at each threshold
            </p>
        </div>
    </div>
    '''
    
    return html


def _load_model_metadata(results_dir: Path) -> Dict[str, Any]:
    p = results_dir / 'model_metadata.json'
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}


def _create_model_identity_card(model_metadata: Dict[str, Any], metrics_summary: Dict[str, Any], validation_summary: Dict[str, Any]) -> str:
    # Traffic-light helper
    def quality(value: float, thresholds: Dict[str, float]) -> (str, str, str):
        if value is None:
            return "⚪", "moderate", "Unknown"
        if value >= thresholds['good']:
            return "🟢", "good", "Excellent"
        if value >= thresholds['moderate']:
            return "🟡", "moderate", "Moderate"
        return "🔴", "poor", "Needs Improvement"

    roc_auc = metrics_summary.get('discrimination', {}).get('roc_auc')
    brier_score = metrics_summary.get('calibration', {}).get('brier_score')
    brier_skill = metrics_summary.get('calibration', {}).get('brier_skill_score')
    brier_baseline = metrics_summary.get('calibration', {}).get('brier_baseline', 1.0) or 1.0
    brier_ratio = (brier_score / brier_baseline) if brier_baseline > 0 else 1.0
    calib_int = abs(metrics_summary.get('calibration', {}).get('calibration_intercept', 1.0))
    calib_slope = metrics_summary.get('calibration', {}).get('calibration_slope', 0.0)
    calib_slope_diff = abs(1.0 - calib_slope)
    calib_score = 1.0 - (calib_int + calib_slope_diff) / 2.0

    roc_ind, roc_cls, roc_txt = quality(roc_auc, {"good": 0.8, "moderate": 0.7})
    brier_ind, brier_cls, brier_txt = quality(1.0 - brier_ratio, {"good": 0.8, "moderate": 0.6})
    calib_ind, calib_cls, calib_txt = quality(calib_score, {"good": 0.9, "moderate": 0.7})

    features = model_metadata.get('features') or []
    if isinstance(features, str):
        features_list = [x.strip() for x in features.split(',') if x.strip()]
    else:
        features_list = features
    if features_list:
        features_text = ", ".join(features_list[:5]) + (f" (+{len(features_list)-5} more)" if len(features_list) > 5 else "")
    else:
        features_text = "Not specified"

    eval_date_text = str(model_metadata.get('evaluation_date', 'Not specified'))

    # Build HTML
    name = model_metadata.get('name', 'Unnamed Model')
    version = model_metadata.get('version', 'N/A')
    model_type = model_metadata.get('model_type', 'Not specified')
    train_data = model_metadata.get('training_dataset', 'Not specified')

    n_samples = validation_summary.get('n_samples', 0)
    n_events = validation_summary.get('n_events', 0)
    prevalence = validation_summary.get('prevalence', 0.0)
    prediction_type = validation_summary.get('prediction_type', 'unknown')

    # Optional BSS suffix
    bss_txt = f" | BSS: {brier_skill:.3f}" if isinstance(brier_skill, (int, float)) else ""

    card = f"""
    <div class=\"model-identity-card\">
      <div class=\"card-header\">
        <h1 class=\"model-name\">{name}</h1>
        <div class=\"model-version\">Version {version}</div>
      </div>
      <div class=\"card-body\">
        <div class=\"metadata-section\">
          <h3>Model Information</h3>
          <table class=\"metadata-table\">
            <tr><td class=\"label\">Type:</td><td class=\"value\">{model_type}</td></tr>
            <tr><td class=\"label\">Training Data:</td><td class=\"value\">{train_data}</td></tr>
            <tr><td class=\"label\">Features:</td><td class=\"value\">{features_text}</td></tr>
            <tr><td class=\"label\">Evaluated:</td><td class=\"value\">{eval_date_text}</td></tr>
          </table>
        </div>
        <div class=\"performance-section\">
          <h3>Performance Summary</h3>
          <div class=\"metrics-grid\">
            <div class=\"metric-card\">
              <div class=\"metric-label\">Discrimination</div>
              <div class=\"metric-value {roc_cls}\"><span class=\"indicator\">{roc_ind}</span><span class=\"number\">{(roc_auc or 0):.3f}</span></div>
              <div class=\"metric-sublabel\">ROC-AUC: {roc_txt}</div>
            </div>
            <div class=\"metric-card\">
              <div class=\"metric-label\">Calibration</div>
              <div class=\"metric-value {brier_cls}\"><span class=\"indicator\">{brier_ind}</span><span class=\"number\">{(brier_score or 0):.3f}</span></div>
              <div class=\"metric-sublabel\">Brier Score: {brier_txt}{bss_txt}</div>
            </div>
            <div class=\"metric-card\">
              <div class=\"metric-label\">Clinical Utility</div>
              <div class=\"metric-value\"><span class=\"number\">{(metrics_summary.get('threshold_sens95') or 0):.3f}</span></div>
              <div class=\"metric-sublabel\">Threshold @ 95% Sensitivity</div>
            </div>
          </div>
        </div>
        <div class=\"data-section\">
          <h3>Evaluation Dataset</h3>
          <div class=\"data-stats\">
            <div class=\"stat\"><span class=\"stat-value\">{n_samples:,}</span><span class=\"stat-label\">Samples</span></div>
            <div class=\"stat\"><span class=\"stat-value\">{n_events:,}</span><span class=\"stat-label\">Events</span></div>
            <div class=\"stat\"><span class=\"stat-value\">{prevalence:.1%}</span><span class=\"stat-label\">Prevalence</span></div>
            <div class=\"stat\"><span class=\"stat-value\">{prediction_type}</span><span class=\"stat-label\">Prediction Type</span></div>
          </div>
        </div>
      </div>
      <div class=\"card-footer\">
        <div class=\"quality-legend\"><span>Quality Indicators:</span> <span class=\"legend-item\">🟢 Excellent</span> <span class=\"legend-item\">🟡 Moderate</span> <span class=\"legend-item\">🔴 Needs Improvement</span></div>
      </div>
    </div>
    """
    return card


def generate_report(
    results_dir: Path,
    metrics_summary_path: Path,
    template_dir: Path,
    output_path: Path,
) -> Path:
    results_dir = Path(results_dir)
    template_dir = Path(template_dir)
    output_path = Path(output_path)

    with open(metrics_summary_path, 'r') as f:
        summary = json.load(f)

    # Resolve figure paths
    figures = {}
    for name in [
        'roc', 'pr', 'hist_scores', 'reliability', 'decision_curve', 'confusion_matrix'
    ]:
        p = results_dir / f"{name}.html"
        figures[name] = p.read_text(encoding='utf-8') if p.exists() else None

    # Threshold table HTML for tabbed report
    threshold_table_html = _create_threshold_table_html(results_dir / 'threshold_table.csv')

    # Clinical metrics (optional)
    clinical = _load_clinical_metrics(results_dir)
    clinical_html = _render_clinical_impact_html(clinical, prevalence=summary['data_summary']['prevalence']) if clinical else ""

    # Identity card
    model_metadata = _load_model_metadata(results_dir)
    identity_card_html = _create_model_identity_card(
        model_metadata=model_metadata,
        metrics_summary=summary,
        validation_summary=summary.get('data_summary', {}),
    )

    # Dashboard HTML (optional)
    dashboard_path = results_dir / 'plots' / 'dashboard.html'
    dashboard_iframe = ''
    if dashboard_path.exists():
        dashboard_iframe = """
        <h2>Performance Overview</h2>
        <div class=\"dashboard-container\">\n            <iframe src=\"plots/dashboard.html\" width=\"100%\" height=\"850\" frameborder=\"0\"></iframe>\n        </div>
        <p class=\"caption\">Interactive dashboard showing ROC/PR, calibration, and score distribution.</p>
        """

    # Threshold analysis heatmaps if present
    threshold_heatmap_iframe = ''
    thm_path = results_dir / 'plots' / 'threshold_heatmap.html'
    if thm_path.exists():
        threshold_heatmap_iframe = """
        <div class=\"heatmap-container\">\n            <iframe src=\"plots/threshold_heatmap.html\" width=\"100%\" height=\"650\" frameborder=\"0\"></iframe>\n        </div>
        """
    # Metrics evolution iframe if present
    metrics_evo_iframe = ''
    me_path = results_dir / 'plots' / 'metrics_evolution.html'
    if me_path.exists():
        metrics_evo_iframe = """
        <div class=\"heatmap-container\">\n            <iframe src=\"plots/metrics_evolution.html\" width=\"100%\" height=\"500\" frameborder=\"0\"></iframe>\n        </div>
        """
    # Risk stratification iframe if present
    risk_strat_iframe = ''
    rs_path = results_dir / 'plots' / 'risk_stratification.html'
    if rs_path.exists():
        risk_strat_iframe = """
        <div class=\"heatmap-container\">\n            <iframe src=\"plots/risk_stratification.html\" width=\"100%\" height=\"420\" frameborder=\"0\"></iframe>\n        </div>
        """
    # Clinical decision impact iframe if present
    clinical_impact_iframe = ''
    cdi_path = results_dir / 'plots' / 'clinical_decision_impact.html'
    if cdi_path.exists():
        clinical_impact_iframe = """
        <div class=\"heatmap-container\">\n            <iframe src=\"plots/clinical_decision_impact.html\" width=\"100%\" height=\"500\" frameborder=\"0\"></iframe>\n        </div>
        """
    clinical_heatmap_iframe = ''
    chm_path = results_dir / 'plots' / 'clinical_heatmap.html'
    if chm_path.exists():
        clinical_heatmap_iframe = """
        <div class=\"heatmap-container\">\n            <iframe src=\"plots/clinical_heatmap.html\" width=\"100%\" height=\"320\" frameborder=\"0\"></iframe>\n        </div>
        """

    env = _env(template_dir)
    tpl = env.get_template('report.html.j2')

    html = tpl.render(
        summary=summary,
        figures=figures,
        threshold_table_html=threshold_table_html,
        clinical_html=clinical_html,
        dashboard_iframe=dashboard_iframe,
        identity_card_html=identity_card_html,
        threshold_heatmap_iframe=threshold_heatmap_iframe,
        metrics_evo_iframe=metrics_evo_iframe,
        risk_strat_iframe=risk_strat_iframe,
        clinical_impact_iframe=clinical_impact_iframe,
        clinical_heatmap_iframe=clinical_heatmap_iframe,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding='utf-8')
    logger.info(f"Report written to {output_path}")
    return output_path


def generate_enhanced_report(
    results_dir: Path,
    metrics_summary_path: Path,
    template_dir: Path,
    output_path: Path,
) -> Path:
    results_dir = Path(results_dir)
    template_dir = Path(template_dir)
    output_path = Path(output_path)

    with open(metrics_summary_path, 'r') as f:
        summary = json.load(f)

    # Collect plot iframes/HTML
    def read_if_exists(p: Path) -> str:
        return p.read_text(encoding='utf-8') if p.exists() else ''
    
    def make_iframe(src: str, title: str, height: int = 400) -> str:
        return f'<iframe src="{src}" width="100%" height="{height}" frameborder="0" title="{title}"></iframe>'

    plots_dir = results_dir / 'plots'
    
    # Create data summary from the metrics (accessing nested data_summary)
    nested_data_summary = summary.get('data_summary', {})
    data_summary = {
        'n_samples': nested_data_summary.get('n_samples', 0),
        'n_events': nested_data_summary.get('n_events', 0),
        'prevalence': nested_data_summary.get('prevalence', 0),
        'prediction_type': nested_data_summary.get('prediction_type', 'continuous')
    }
    
    context: Dict[str, Any] = {
        'model_name': summary.get('model_name', 'Model'),
        'evaluation_date': summary.get('evaluation_date', ''),
        'summary': summary,
        'model_metadata': summary,
        'metrics_summary': summary,
        'discrimination_results': summary,
        'calibration_results': summary,
        'data_summary': data_summary,
        'strengths': generate_strengths(summary),
        'limitations': generate_limitations(summary),
        'calibration_details': _render_calibration_details_html(summary),
        'identity': _load_model_metadata(results_dir),
        'threshold_table_html': _create_threshold_table_html(results_dir / 'threshold_table.csv'),
        'clinical_metrics': _load_clinical_metrics(results_dir),
        'clinical_impact_details': _render_clinical_impact_details_html(_load_clinical_metrics(results_dir), data_summary.get('prevalence', 0.1)),
        # ROC and PR are already iframes in template
        'fig_hist': read_if_exists(results_dir / 'hist_scores.html'),
        'fig_reliability': read_if_exists(results_dir / 'reliability.html'),
        'fig_dca': read_if_exists(results_dir / 'decision_curve.html'),
        # Dashboard and heatmaps as iframes
        # Dashboard removed - no longer used in Overview tab
        'fig_threshold_heatmap': make_iframe('plots/threshold_heatmap.html', 'Threshold Performance Heatmap', 520) if (plots_dir / 'threshold_heatmap.html').exists() else '',
        'fig_clinical_heatmap': make_iframe('plots/clinical_heatmap.html', 'Clinical Impact Heatmap', 400) if (plots_dir / 'clinical_heatmap.html').exists() else '',
        'fig_risk_strat': make_iframe('plots/risk_stratification.html', 'Risk Stratification', 400) if (plots_dir / 'risk_stratification.html').exists() else '',
        'fig_metrics_evolution': make_iframe('plots/metrics_evolution.html', 'Metrics Evolution', 400) if (plots_dir / 'metrics_evolution.html').exists() else '',
        'fig_clinical_decision_impact': make_iframe('plots/clinical_decision_impact.html', 'Clinical Decision Impact', 400) if (plots_dir / 'clinical_decision_impact.html').exists() else '',
        'fig_confusion': read_if_exists(results_dir / 'confusion_matrix.html'),
        'fig_roc': read_if_exists(results_dir / 'roc.html'),
        'fig_pr': read_if_exists(results_dir / 'pr.html'),
    }

    # Interpretations
    auc = summary.get('discrimination', {}).get('roc_auc')
    context['roc_interpretation'] = interpret_roc_auc(auc)
    context['strengths'] = generate_strengths(summary)
    context['limitations'] = generate_limitations(summary)
    
    # Add calibration details
    context['calibration_details'] = _render_calibration_details_html(summary)
    
    # Add performance grade
    if auc and auc >= 0.9:
        grade = "Excellent"
        grade_class = "good"
    elif auc and auc >= 0.8:
        grade = "Good"
        grade_class = "good"
    elif auc and auc >= 0.7:
        grade = "Fair"
        grade_class = "warn"
    else:
        grade = "Poor"
        grade_class = "poor"
    context['performance_grade'] = grade
    context['performance_grade_class'] = grade_class
    context['timestamp'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    env = _env(template_dir)
    tpl = env.get_template('report_tabbed.html.j2')
    html = tpl.render(**context)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding='utf-8')
    logger.info(f"Enhanced report written to {output_path}")
    return output_path
