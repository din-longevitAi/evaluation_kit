"""Simple desktop GUI for EvaKit using Tkinter.

This application allows non-technical users to:
- Select a CSV file with required columns (predicted, actual; optional id)
- Configure key evaluation options via selection boxes and sliders
- Run the full evaluation pipeline locally
- Open the generated HTML report
"""

import threading
import traceback
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Optional

import os
# Silence deprecation warning on macOS system Tk if present
os.environ.setdefault("TK_SILENCE_DEPRECATION", "1")

import pandas as pd
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from config import EvalConfig, ModelMetadata, ModelType, CalibrationTestConfig
from evaluation_pipeline import EvaluationPipeline
from cli_simple import create_comprehensive_calibration_config


class EvaKitGUI(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("EvaKit - Model Evaluation (Local GUI)")
        self.geometry("860x640")
        try:
            style = ttk.Style()
            # Use a robust theme that renders reliably on macOS
            if 'clam' in style.theme_names():
                style.theme_use('clam')
        except Exception:
            pass

        self.csv_path_var = tk.StringVar()
        self.output_dir_var = tk.StringVar(value=str(Path.cwd() / "evaluation_results_gui"))
        self.model_name_var = tk.StringVar(value="Unnamed_Model")
        self.model_version_var = tk.StringVar()

        self.pred_col_var = tk.StringVar(value="predicted")
        self.actual_col_var = tk.StringVar(value="actual")
        self.id_col_var = tk.StringVar(value="")
        self.available_columns = []

        self.thresholds_var = tk.StringVar(value="0.10,0.15,0.20,0.40,0.60,0.80")
        self.sens_target_var = tk.DoubleVar(value=0.95)
        self.dca_max_var = tk.DoubleVar(value=1.00)
        self.hl_test_var = tk.BooleanVar(value=False)
        self.generate_plots_var = tk.BooleanVar(value=True)
        self.generate_report_var = tk.BooleanVar(value=True)

        # Optional calibration tests
        self.ct_ece = tk.BooleanVar(value=False)
        self.ct_mce = tk.BooleanVar(value=False)
        self.ct_brier_decomp = tk.BooleanVar(value=False)
        self.ct_spiegelhalter = tk.BooleanVar(value=False)
        self.ct_cox = tk.BooleanVar(value=False)
        self.ct_ici = tk.BooleanVar(value=False)
        self.ct_risk_strat = tk.BooleanVar(value=False)
        self.ct_belt = tk.BooleanVar(value=False)
        self.ct_bootstrap = tk.BooleanVar(value=False)
        self.ct_recal = tk.BooleanVar(value=False)
        self.ct_subgroup = tk.BooleanVar(value=False)
        self.ct_nb_cal = tk.BooleanVar(value=False)
        self.ct_cv = tk.BooleanVar(value=False)

        self.n_bootstraps_var = tk.IntVar(value=1000)
        self.bootstrap_ci_var = tk.DoubleVar(value=0.95)
        self.bootstrap_seed_var = tk.IntVar(value=42)

        self._build_ui()

    def _build_ui(self) -> None:
        pad = {"padx": 8, "pady": 6}
        # Header (ensures visible content even if theme glitches)
        ttk.Label(self, text="EvaKit - Model Evaluation", font=("Helvetica", 16, "bold")).pack(pady=8)

        frm = ttk.Frame(self)
        frm.pack(fill=tk.BOTH, expand=True)

        # File selection
        row = 0
        ttk.Label(frm, text="Input CSV:").grid(row=row, column=0, sticky=tk.W, **pad)
        ttk.Entry(frm, textvariable=self.csv_path_var, width=70).grid(row=row, column=1, sticky=tk.W, **pad)
        ttk.Button(frm, text="Browse…", command=self._browse_csv).grid(row=row, column=2, **pad)

        # Output directory
        row += 1
        ttk.Label(frm, text="Output Directory:").grid(row=row, column=0, sticky=tk.W, **pad)
        ttk.Entry(frm, textvariable=self.output_dir_var, width=70).grid(row=row, column=1, sticky=tk.W, **pad)
        ttk.Button(frm, text="Browse…", command=self._browse_output).grid(row=row, column=2, **pad)

        # Column mapping (comboboxes populated after CSV selection)
        row += 1
        ttk.Label(frm, text="Actual Column:").grid(row=row, column=0, sticky=tk.W, **pad)
        self.actual_cb = ttk.Combobox(frm, textvariable=self.actual_col_var, values=self.available_columns, width=30)
        self.actual_cb.grid(row=row, column=1, sticky=tk.W, **pad)

        row += 1
        ttk.Label(frm, text="Predicted Column:").grid(row=row, column=0, sticky=tk.W, **pad)
        self.pred_cb = ttk.Combobox(frm, textvariable=self.pred_col_var, values=self.available_columns, width=30)
        self.pred_cb.grid(row=row, column=1, sticky=tk.W, **pad)

        row += 1
        ttk.Label(frm, text="ID Column (optional):").grid(row=row, column=0, sticky=tk.W, **pad)
        self.id_cb = ttk.Combobox(frm, textvariable=self.id_col_var, values=self.available_columns, width=30)
        self.id_cb.grid(row=row, column=1, sticky=tk.W, **pad)

        # Model info
        row += 1
        ttk.Label(frm, text="Model Name:").grid(row=row, column=0, sticky=tk.W, **pad)
        ttk.Entry(frm, textvariable=self.model_name_var, width=32).grid(row=row, column=1, sticky=tk.W, **pad)

        row += 1
        ttk.Label(frm, text="Model Version:").grid(row=row, column=0, sticky=tk.W, **pad)
        ttk.Entry(frm, textvariable=self.model_version_var, width=32).grid(row=row, column=1, sticky=tk.W, **pad)

        # Thresholds & sliders
        row += 1
        ttk.Label(frm, text="Thresholds (comma-separated):").grid(row=row, column=0, sticky=tk.W, **pad)
        ttk.Entry(frm, textvariable=self.thresholds_var, width=32).grid(row=row, column=1, sticky=tk.W, **pad)

        row += 1
        ttk.Label(frm, text="Sensitivity Target:").grid(row=row, column=0, sticky=tk.W, **pad)
        tk.Scale(frm, from_=0.50, to=0.99, resolution=0.01, orient=tk.HORIZONTAL, length=240, variable=self.sens_target_var).grid(row=row, column=1, sticky=tk.W, **pad)
        ttk.Label(frm, textvariable=tk.StringVar(value="0.95 by default"), foreground="#666").grid(row=row, column=2, sticky=tk.W)

        row += 1
        ttk.Label(frm, text="DCA Max Threshold:").grid(row=row, column=0, sticky=tk.W, **pad)
        tk.Scale(frm, from_=0.10, to=1.00, resolution=0.01, orient=tk.HORIZONTAL, length=240, variable=self.dca_max_var).grid(row=row, column=1, sticky=tk.W, **pad)

        # Toggles
        row += 1
        ttk.Checkbutton(frm, text="Generate Plots", variable=self.generate_plots_var).grid(row=row, column=0, sticky=tk.W, **pad)
        ttk.Checkbutton(frm, text="Generate Report", variable=self.generate_report_var).grid(row=row, column=1, sticky=tk.W, **pad)
        ttk.Checkbutton(frm, text="Hosmer-Lemeshow Test", variable=self.hl_test_var).grid(row=row, column=2, sticky=tk.W, **pad)

        # Optional calibration tests section
        row += 1
        lf = ttk.LabelFrame(frm, text="Optional Calibration Tests")
        lf.grid(row=row, column=0, columnspan=3, sticky=tk.EW, **pad)
        for i in range(3):
            lf.columnconfigure(i, weight=1)
        # Row A
        ttk.Checkbutton(lf, text="ECE", variable=self.ct_ece).grid(row=0, column=0, sticky=tk.W, **pad)
        ttk.Checkbutton(lf, text="MCE", variable=self.ct_mce).grid(row=0, column=1, sticky=tk.W, **pad)
        ttk.Checkbutton(lf, text="Brier Decomposition", variable=self.ct_brier_decomp).grid(row=0, column=2, sticky=tk.W, **pad)
        # Row B
        ttk.Checkbutton(lf, text="Spiegelhalter", variable=self.ct_spiegelhalter).grid(row=1, column=0, sticky=tk.W, **pad)
        ttk.Checkbutton(lf, text="Cox Calibration", variable=self.ct_cox).grid(row=1, column=1, sticky=tk.W, **pad)
        ttk.Checkbutton(lf, text="ICI", variable=self.ct_ici).grid(row=1, column=2, sticky=tk.W, **pad)
        # Row C
        ttk.Checkbutton(lf, text="Risk-Stratified", variable=self.ct_risk_strat).grid(row=2, column=0, sticky=tk.W, **pad)
        ttk.Checkbutton(lf, text="Calibration Belt", variable=self.ct_belt).grid(row=2, column=1, sticky=tk.W, **pad)
        ttk.Checkbutton(lf, text="Bootstrap CIs", variable=self.ct_bootstrap).grid(row=2, column=2, sticky=tk.W, **pad)
        # Row D
        ttk.Checkbutton(lf, text="Recalibration Assessment", variable=self.ct_recal).grid(row=3, column=0, sticky=tk.W, **pad)
        ttk.Checkbutton(lf, text="Subgroup Calibration", variable=self.ct_subgroup).grid(row=3, column=1, sticky=tk.W, **pad)
        ttk.Checkbutton(lf, text="Net Benefit Calibration", variable=self.ct_nb_cal).grid(row=3, column=2, sticky=tk.W, **pad)
        # Row E
        ttk.Checkbutton(lf, text="Cross-Validated Calibration", variable=self.ct_cv).grid(row=4, column=0, sticky=tk.W, **pad)
        ttk.Label(lf, text="Bootstraps:").grid(row=4, column=1, sticky=tk.E, **pad)
        ttk.Label(lf, text="1000 (Expert Config)", foreground="blue").grid(row=4, column=2, sticky=tk.W, **pad)
        # Row F
        ttk.Label(lf, text="CI level:").grid(row=5, column=1, sticky=tk.E, **pad)
        ttk.Entry(lf, textvariable=self.bootstrap_ci_var, width=8).grid(row=5, column=2, sticky=tk.W, **pad)
        # Row G
        ttk.Label(lf, text="Seed:").grid(row=6, column=1, sticky=tk.E, **pad)
        ttk.Entry(lf, textvariable=self.bootstrap_seed_var, width=8).grid(row=6, column=2, sticky=tk.W, **pad)

        # Actions
        row += 1
        self.run_btn = ttk.Button(frm, text="Run Evaluation", command=self._on_run_clicked)
        self.run_btn.grid(row=row, column=0, **pad)
        self.open_btn = ttk.Button(frm, text="Open Report", command=self._open_report, state=tk.DISABLED)
        self.open_btn.grid(row=row, column=1, **pad)

        # Log area
        row += 1
        ttk.Label(frm, text="Log:").grid(row=row, column=0, sticky=tk.W, **pad)
        self.log_text = tk.Text(frm, height=12, wrap=tk.WORD)
        self.log_text.grid(row=row, column=0, columnspan=3, sticky=tk.NSEW, **pad)
        frm.rowconfigure(row, weight=1)
        frm.columnconfigure(1, weight=1)

        # Footer
        row += 1
        ttk.Label(frm, text="All processing happens locally. Your data is not uploaded.", foreground="#666").grid(row=row, column=0, columnspan=3, sticky=tk.W, **pad)

        # Flush layout to screen
        try:
            self.update_idletasks()
        except Exception:
            pass

    def _append_log(self, text: str) -> None:
        self.log_text.insert(tk.END, text + "\n")
        self.log_text.see(tk.END)

    def _browse_csv(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if not path:
            return
        self.csv_path_var.set(path)
        # Load columns
        try:
            cols = list(pd.read_csv(path, nrows=0).columns)
            self.available_columns = cols
            for cb in (self.actual_cb, self.pred_cb, self.id_cb):
                cb["values"] = cols
            # Heuristic defaults
            for c in cols:
                lc = c.lower()
                if lc in ("actual", "label", "y", "target"):
                    self.actual_col_var.set(c)
                if lc in ("predicted", "score", "prob", "probability", "y_hat"):
                    self.pred_col_var.set(c)
                if lc in ("id", "patient_id", "row_id"):
                    self.id_col_var.set(c)
        except Exception as e:
            messagebox.showerror("Error", f"Could not read CSV header: {e}")

    def _browse_output(self) -> None:
        path = filedialog.askdirectory()
        if path:
            self.output_dir_var.set(path)

    def _on_run_clicked(self) -> None:
        try:
            csv_path = Path(self.csv_path_var.get()).expanduser()
            out_dir = Path(self.output_dir_var.get()).expanduser()
            if not csv_path.exists():
                messagebox.showerror("Error", "Please select a valid input CSV file.")
                return
            if not out_dir.exists():
                out_dir.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            messagebox.showerror("Error", f"Invalid paths: {e}")
            return

        # Disable run button while processing
        self.run_btn.config(state=tk.DISABLED)
        self.open_btn.config(state=tk.DISABLED)
        self._append_log("Starting evaluation…")

        t = threading.Thread(target=self._run_pipeline_threadsafe, daemon=True)
        t.start()

    def _run_pipeline_threadsafe(self) -> None:
        try:
            csv_path = Path(self.csv_path_var.get()).expanduser()
            out_dir = Path(self.output_dir_var.get()).expanduser()

            # Load data
            self._append_log(f"Loading data from: {csv_path}")
            df = pd.read_csv(csv_path)

            # Column mapping
            pred_col = self.pred_col_var.get().strip() or "predicted"
            actual_col = self.actual_col_var.get().strip() or "actual"
            id_col = self.id_col_var.get().strip() or None

            rename_map = {}
            if pred_col in df.columns and pred_col != 'predicted':
                rename_map[pred_col] = 'predicted'
            if actual_col in df.columns and actual_col != 'actual':
                rename_map[actual_col] = 'actual'
            if id_col and id_col in df.columns and id_col != 'id':
                rename_map[id_col] = 'id'
            if rename_map:
                df = df.rename(columns=rename_map)

            # Coerce types
            if 'actual' in df.columns:
                df['actual'] = pd.to_numeric(df['actual'], errors='coerce')
            if 'predicted' in df.columns:
                df['predicted'] = pd.to_numeric(df['predicted'], errors='coerce')

            # Parse thresholds
            try:
                thresholds = [float(t.strip()) for t in self.thresholds_var.get().split(',') if t.strip()]
            except Exception:
                thresholds = [0.10, 0.15, 0.20, 0.40, 0.60, 0.80]

            # Metadata & Config
            metadata = ModelMetadata(
                name=self.model_name_var.get().strip() or "Unnamed_Model",
                model_type=ModelType.OTHER,
                features=None,
                training_dataset=None,
                version=(self.model_version_var.get().strip() or None),
                notes=None,
                evaluation_date=datetime.now(),
            )
            # Build optional calibration tests config if any selected
            tests_selected = any([
                self.ct_ece.get(), self.ct_mce.get(), self.ct_brier_decomp.get(), self.ct_spiegelhalter.get(),
                self.ct_cox.get(), self.ct_ici.get(), self.ct_risk_strat.get(), self.ct_belt.get(),
                self.ct_bootstrap.get(), self.ct_recal.get(), self.ct_subgroup.get(), self.ct_nb_cal.get(), self.ct_cv.get()
            ])
            cal_tests: Optional[CalibrationTestConfig] = None
            if tests_selected:
                # Use expert-optimized bootstrap configuration 
                cal_tests = create_comprehensive_calibration_config(
                    bootstrap_enabled=self.ct_bootstrap.get()
                )
                
                # Override specific calibration tests based on GUI selections
                cal_tests.ece = self.ct_ece.get()
                cal_tests.mce = self.ct_mce.get()
                cal_tests.brier_decomposition = self.ct_brier_decomp.get()
                cal_tests.spiegelhalter = self.ct_spiegelhalter.get()
                cal_tests.cox_calibration = self.ct_cox.get()
                cal_tests.ici = self.ct_ici.get()
                cal_tests.risk_stratified = self.ct_risk_strat.get()
                cal_tests.calibration_belt = self.ct_belt.get()
                cal_tests.recalibration_assessment = self.ct_recal.get()
                cal_tests.subgroup_calibration = self.ct_subgroup.get()
                cal_tests.net_benefit_calibration = self.ct_nb_cal.get()
                cal_tests.cross_validated_calibration = self.ct_cv.get()
                
                # Keep user-configurable confidence level and seed
                cal_tests.bootstrap_confidence = float(self.bootstrap_ci_var.get())
                cal_tests.bootstrap_seed = int(self.bootstrap_seed_var.get())

            config = EvalConfig(
                thresholds=thresholds,
                sensitivity_target=float(self.sens_target_var.get()),
                dca_max_threshold=float(self.dca_max_var.get()),
                n_bins=10,
                hosmer_lemeshow_test=bool(self.hl_test_var.get()),
                output_dir=out_dir,
                verbose=False,
                generate_plots=bool(self.generate_plots_var.get()),
                generate_report=bool(self.generate_report_var.get()),
                calibration_tests=cal_tests,
            )

            # Run pipeline
            pipe = EvaluationPipeline(config)
            results = pipe.run_complete_evaluation(df, metadata)
            self._append_log("Evaluation completed. Saving results…")
            pipe.save_results(results, out_dir, save_csv=True, save_json=True)

            # Open report
            report_path = out_dir / 'report.html'
            if report_path.exists():
                self._append_log(f"Opening report: {report_path}")
                webbrowser.open(report_path.as_uri())
            else:
                self._append_log("Report not found. Check logs or configuration.")

            self._append_log("Done.")
            self.open_btn.config(state=tk.NORMAL)
        except Exception as e:
            self._append_log("Error during evaluation:\n" + traceback.format_exc())
            messagebox.showerror("Error", str(e))
        finally:
            self.run_btn.config(state=tk.NORMAL)

    def _open_report(self) -> None:
        try:
            out_dir = Path(self.output_dir_var.get()).expanduser()
            report_path = out_dir / 'report.html'
            if report_path.exists():
                webbrowser.open(report_path.as_uri())
            else:
                messagebox.showinfo("Info", "Report not found yet.")
        except Exception as e:
            messagebox.showerror("Error", str(e))


def main() -> None:
    app = EvaKitGUI()
    app.mainloop()


if __name__ == "__main__":
    main()


