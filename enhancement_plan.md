### EvaKit Visualization Audit and Enhancement Roadmap

#### Project purpose and architecture (high level)
- **Goal**: End-to-end model evaluation producing interactive figures and a clinician-friendly HTML report.
- **Core flow**: `simple_cli.py` or `cli.py` → validation (`validators.py`) → discrimination (`Discrimination.py`) → calibration (`calibration.py`) → decision curve + thresholds → plots (`visualization.py`) → results saved (`evaluation_pipeline.py`) → HTML report (`report.py` + `templates/report.html.j2`).

#### Key modules and roles
- **`validators.py`**: Validates inputs, infers prediction type (binary vs continuous), adds synthetic `id` if missing, warns on data quality.
- **`Discrimination.py`**: ROC/PR curves and AUCs; computes metrics at specified thresholds; finds optimal thresholds (Lift, F1, Youden, PPV≈0.95, Sens≥0.95).
- **`calibration.py`**: Brier score/baseline, intercept/slope; decile reliability table; optional Hosmer–Lemeshow; optional extended metrics (ECE/MCE, Brier decomposition, ICI, risk-stratified summary).
- **`metrics.py`**: Threshold metrics utilities and clinically interpretable metrics (NNS, FP/FN per 1000, etc.).
- **`visualization.py`**: Plotly figures (ROC, PR, score hist, reliability, decision curve); interactive confusion matrix slider; performance dashboard; threshold heatmap; clinical heatmap.
- **`evaluation_pipeline.py`**: Orchestrates analysis, generates plots and CSV/JSON artifacts, writes dashboard/heatmaps, builds confusion-by-threshold, and triggers report generation.
- **`report.py` + `templates/report.html.j2`**: Jinja2 template renders identity card, figures (inline HTML), threshold tables, dashboard/heatmaps via iframes, and clinical table.

---

### Current visualizations and purposes
1. **ROC curve** (`plot_roc`) → `roc.html`
   - Visualizes discrimination across FPR with chance diagonal.
2. **Precision–Recall curve** (`plot_pr`) → `pr.html`
   - Shows precision vs recall with prevalence baseline line; PR-AUC reported.
3. **Score histograms by outcome** (`plot_score_histograms`) → `hist_scores.html`
   - Overlaid distributions for events vs non-events.
4. **Reliability (calibration) plot** (`plot_reliability`) → `reliability.html`
   - Decile mean predicted vs observed with 45° reference; optional LOWESS smoothing (off by default).
5. **Decision curve analysis** (`plot_decision_curve`) → `decision_curve.html`
   - Net benefit vs threshold with Treat All/None; supports labeled anchor vlines for optimal thresholds.
6. **Confusion matrix slider** (`plot_confusion_matrix_slider`) → `confusion_matrix.html`
   - Threshold slider with quick-jump buttons; annotations show TP/FP/FN/TN per frame; default frame at SENS95 if available.
7. **Performance dashboard (4-up)** (`create_performance_dashboard`) → `plots/dashboard.html`
   - ROC, PR, calibration (with CI bars if available), and score distribution in a single figure.
8. **Threshold heatmap** (`create_threshold_heatmap`) → `plots/threshold_heatmap.html`
   - Heatmap of key metrics across selected thresholds only: `0.2, 0.4, 0.6, 0.8, LIFT_OPT, F1_OPT, YOUDEN_OPT, SENS95`; per-metric maxima marked with stars.
9. **Clinical impact heatmap** (`create_clinical_impact_heatmap`) → `plots/clinical_heatmap.html`
   - Heatmap (normalized for color) showing NNS, FP/1000, FN/1000 across thresholds; text shows absolute values.

Report integration (`report.html.j2`):
- Inlines `roc`, `pr`, `hist_scores`, `reliability`, `decision_curve`, `confusion_matrix` (if present).
- Iframes for `plots/dashboard.html`, `plots/threshold_heatmap.html`, `plots/clinical_heatmap.html` (if present).
- Identity card summarizing discrimination/calibration and dataset context.
- Threshold table for the selected thresholds (see below).

---

### Thresholds in use (verified)
- **Explicit heatmap/clinical thresholds**: `0.2, 0.4, 0.6, 0.8, YOUDEN_OPT, SENS95, F1_OPT, LIFT_OPT`.
- **Confusion-by-threshold grid**: Dense `0.00..1.00` at 0.01 steps, plus appended special thresholds (labels above) when available; default slider frame SENS95 else 0.50.
- **CLI/config defaults**: User-configurable (`EvalConfig.thresholds`), e.g., `0.10, 0.15, 0.20, 0.40, 0.60, 0.80`; note that the heatmap intentionally filters to the eight listed thresholds only.

---

### Clinical metrics available (confirmed)
From `ClinicalMetricsCalculator` at selected thresholds:
- **NNS** (1/PPV), **false_positives_per_1000**, **false_negatives_per_1000**, plus `true_positives_per_1000`, `true_negatives_per_1000`, and an alias `patients_to_test_for_one_case`.
- Saved to `clinical_metrics.json` keyed as `threshold_{label}` for both numeric and special labels; used in report as (1) a small table and (2) a heatmap (NNS, FP/1000, FN/1000 only).

---

### Data currently available but not visualized
- **Calibration extras**: ECE/MCE, Brier decomposition (reliability/resolution/uncertainty), ICI, risk-stratified summaries, optional Hosmer–Lemeshow p-value — not shown in the report.
- **Empirical slope** (from bin-level summary) — not surfaced.
- **Decision curve CSV** (model, treat-all, treat-none) — plotted, but no CI bands or summary operating-point annotations by default.
- **Clinical metrics**: `true_positives_per_1000` and `true_negatives_per_1000` exist but are not included in the clinical heatmap.
- **Optimal threshold PPV≈0.95 (PPV95)** is computed but not included in the selected-threshold heatmap/table.
- **Complete results JSON** and optional `model_comparison.csv` — not visualized in the report.

---

### Metrics calculated but under-explained in report
- **Brier score vs baseline/Brier skill**: Skill is computed in summary but not explicitly explained or shown as a KPI.
- **Calibration intercept/slope**: Shown as numbers; brief clinical interpretation could be added (over-/under-prediction; spread).
- **Decision curve**: Lacks short guidance on interpreting net benefit and choosing thresholds.
- **PR-AUC vs baseline**: Ratio is shown; consider a brief note on utility for low-prevalence settings.

---

### Data flow trace (raw predictions → final report)
1. Input via `simple_cli.py`/`cli.py` → load CSV/Parquet and map columns.
2. `validators.py`: validate, infer `PredictionType`, add IDs, compute prevalence and warnings.
3. `Discrimination.py`: compute ROC/PR curves and AUCs; evaluate metrics at configured thresholds; search dense grid for optimal thresholds (`LIFT_OPT`, `F1_OPT`, `YOUDEN_OPT`, `PPV95`, `SENS95`).
4. `calibration.py`: compute Brier score/baseline, intercept/slope, deciles (with CIs); optional HL/ECE/MCE/etc.
5. `evaluation_pipeline.py`:
   - Build decision curve arrays.
   - Generate plots (ROC, PR, hist, reliability, decision curve, dashboard).
   - Compute `confusion_by_threshold.csv` on 0.01 grid and render slider figure with quick-jumps for the special thresholds.
   - Save `threshold_table.csv`; compute and persist `clinical_metrics.json` for the eight selected thresholds.
   - Generate `report.html` via `report.py` using `templates/report.html.j2` with embedded figures and heatmaps.

---

### Gaps and proposed additions (visualization first)
1. ROC/PR
   - Add threshold markers and labels for selected thresholds (0.2/0.4/0.6/0.8 and special points) with hover tooltips.
   - Add iso-F1 lines on PR; option to show prevalence shading/baseline band.
   - Optional bootstrap CIs for curves when enabled.
2. Calibration
   - Toggle LOWESS smoothing; overlay decile count bars to convey bin support.
   - Display ECE/MCE and Brier decomposition summaries with concise explanations.
   - Consider a simple “calibration belt”-style CI shading (from bootstrap), if/when implemented.
3. Decision curve
   - Annotate net benefit at selected thresholds; add quick-jump buttons consistent with the confusion slider.
   - Optional CI bands (bootstrap) and summary of best net benefit region.
4. Confusion matrix slider
   - Add per-1000 rate overlays; show derived rates (sensitivity/specificity/PPV/NPV) in hover or footer.
   - Ensure default at SENS95; keep quick-jumps visible and responsive.
5. Threshold heatmap
   - Add optional metrics (balanced accuracy, F1 already included; verify inclusion in all datasets).
   - Add a toggle to include `PPV95` if available.
6. Clinical impact heatmap
   - Add `true_positives_per_1000` and `true_negatives_per_1000`; provide tooltip definitions.
   - Provide unit toggle (per 100 / per 1000) and compact mobile layout.
7. Performance dashboard
   - Apply unified blue theme; add small KPI strip (ROC-AUC, Brier skill, prevalence) and quick threshold selector syncing all panels.

---

### Prompt 1.5: Requested gaps — confirmation and roadmap updates
- **Missing Visualizations (to add):**
  - **Metrics Evolution Plot — Completed**: Line chart across full threshold range (0–1) showing sensitivity, specificity, PPV, NPV, and F1 trends. Includes markers for `0.2/0.4/0.6/0.8` and `LIFT_OPT/F1_OPT/YOUDEN_OPT/SENS95/PPV95` when available. Output at `plots/metrics_evolution.html` and embedded in the report.
  - **Risk Stratification Performance — Completed**: Calibration summary by predicted risk groups (low <20%, medium 20–40%, high >40%). Output at `plots/risk_stratification.html` and embedded in the report.
  - **Clinical Decision Impact Plot — Completed**: TP/TN/FP/FN per 1000 across thresholds (stacked area), with quick-jump markers. Output at `plots/clinical_decision_impact.html` and embedded in the report.

- **Under-utilized Data (to surface):**
  - **ECE/MCE & Brier decomposition — Completed**: Shown in a Calibration Details card with brief descriptions. Values included in `metrics_summary.json`.
  - **Risk-stratified calibration — Completed**: Visualized as group-level calibration summary.
  - **PPV95** in threshold heatmap/table — Pending.
  - **True positives/negatives per 1000 — Completed**: Added to Clinical Decision Impact plot; available for heatmap extension.

- **Missing Interpretations (to add):**
  - **Calibration intercept/slope interpretation — Completed**: Added brief clinical guidance in report.
  - **Net benefit explanation — Completed**: Added explanatory caption below decision curve, incl. Treat All/None context.
  - **Brier skill score KPI — Completed**: Displayed in dashboard subtitle and identity card.
  - **Baseline/random comparators — Completed**: Clarified chance diagonal (ROC), prevalence baseline (PR), and Treat All/None in text.

- **Report Narrative Issues (to address):**
  - Add an **executive summary** with key KPIs and one-line interpretation.
  - Add a **recommendations** section (suggested thresholds/next steps).
  - Reorder for **progressive disclosure**: Overview → Discrimination → Calibration → Thresholds → Clinical Impact → Details/Methods.

- **Technical Gaps (to implement):**
  - **Confidence intervals** on plots when available (bootstrap bands for curves; calibration belt when enabled).
  - **Threshold markers** on ROC/PR curves for selected operating points.
  - A global **interactive threshold selector** that updates linked visuals.
  - **Synchronized dashboard** interactions (quick-jumps reflect across panels).

- **Clinical alignment**: These additions directly support threshold selection under sensitivity targets, group-level safety (risk bands), and workload/benefit trade-offs (NNS, FP/FN per 1000). They provide interpretable calibration/discrimination context and actionable decision support consistent with clinical needs.

- **Additional gaps identified:**
  - **Accessibility**: Colorblind-safe palettes and adequate contrast; descriptive tooltips/alt text.
  - **Mobile/responsive**: Ensure embedded iframes/figures scale well; stacked layout on small screens.
  - **Exportability**: Print/PDF-friendly CSS and download links for key artifacts and static images.
  - **Definitions**: Inline glossary tooltips (e.g., PPV/NPV, Brier, ECE/MCE, net benefit) and method references.
  - **Consistency**: Unified rounding/formatting, units (per 1000), and naming (threshold labels) across tables/plots.
  - **Performance**: Keep figure payload sizes manageable for large datasets; lazy-load where possible.

---

### Report redesign (phase two)
- Introduce a responsive, blue-themed design with a left-side sticky nav (jump to Discrimination, Calibration, Thresholds, Clinical Impact).
- KPI cards for key metrics with short clinical tooltips and color-coded quality indicators.
- Consolidate threshold quick-jumps (SENS95, YOUDEN_OPT, F1_OPT, LIFT_OPT, 0.2/0.4/0.6/0.8) driving linked updates in embedded figures.
- Expand identity card with training data notes and feature summary; add download links for CSV/JSON artifacts.
- Add brief interpretive text blocks per section.

---

### Implementation plan (no code changes in this phase)
1. Finalize visualization specs (behavior, interactions, tooltips, thresholds, color theme).
2. Confirm data contracts for any added metrics (e.g., CI arrays, additional clinical metrics).
3. Prepare CSS theme and component layout wireframes for the report template.
4. Sequence work: Visualization improvements → synchronized controls → template redesign.

---

### Acceptance checklist for this phase
- Inventory of current visuals and data flow documented (this file).
- Threshold set verified: `0.2, 0.4, 0.6, 0.8, YOUDEN_OPT, SENS95, F1_OPT, LIFT_OPT`.
- Clinical metrics confirmed and gaps identified.
- Roadmap agreed for visualization-first enhancements, then report redesign.



