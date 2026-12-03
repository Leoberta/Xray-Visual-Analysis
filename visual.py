from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from prova import load_It_data, normalize_It_manual, photocurrent, surf_sensitivity
from export import export_it_series_to_csv, export_results_to_csv
from plotting import ( plot_normalized_it_curves,plot_photocurrent_vs_dose, display_and_compare_sensitivities)

Ci_W_L = 1e-6

class PhCurAnalysisApp:
    def __init__(self, root):
        self.root = root
        self.root.title(" OFET Photocurrent Analyzer")
        self.root.geometry("1250x950")

        self.root.rowconfigure(0, weight=1)
        self.root.columnconfigure(0, weight=1)

        self.notebook = ttk.Notebook(root)
        self.notebook.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)

        self.tab_inputs = ttk.Frame(self.notebook)
        self.tab_results = ttk.Frame(self.notebook)

        self.notebook.add(self.tab_inputs, text="Parameters & Files")
        self.notebook.add(self.tab_results, text="Results & Plots")

        self.canvas_widgets = []
        self.setup_inputs_tab()
        self.setup_results_tab()

    def setup_inputs_tab(self):
        frame = ttk.LabelFrame(self.tab_inputs, text=" Configuration Parameters ", padding=15)
        frame.pack(fill="both", expand=True, padx=10, pady=10)

        # Input file path
        ttk.Label(frame, text="Data File Path:").grid(row=0, column=0, sticky="w", pady=5)
        self.entry_path = ttk.Entry(frame, width=55)
        self.entry_path.grid(row=0, column=1, padx=5, pady=5)
        ttk.Button(frame, text="Browse...", command=self.browse_file).grid(row=0, column=2, pady=5)

        # Output folder path
        ttk.Label(frame, text="Output Folder:").grid(row=1, column=0, sticky="w", pady=5)
        self.entry_out_dir = ttk.Entry(frame, width=55)
        self.entry_out_dir.insert(0, str(Path.cwd()))
        self.entry_out_dir.grid(row=1, column=1, padx=5, pady=5)
        ttk.Button(frame, text="Folder...", command=self.browse_output_dir).grid(row=1, column=2, pady=5)

        self.params = {}
        parameters_config = [
            ("Sample Name:", "Sample_P4", 2),
            ("Min Points (comma separated):", "240, 360, 480", 3),
            ("Photocurrent Prominence (prec):", "1e-9", 4),
            ("Slope Fit Value:", "1.2e-6", 5),
            ("Dose Error:", "0.05", 6),
            ("Dose Rates (comma separated):", "10.0, 20.0, 30.0", 7),
            ("Measured Photocurrents per Dose (comma separated):", "1e-8, 2e-8, 3e-8", 8),
            ("Measured Photocurrent Errors per Dose (comma separated):", "1e-9, 1.5e-9, 2e-9", 9),
        ]

        for label_text, default_val, row_idx in parameters_config:
            ttk.Label(frame, text=label_text).grid(row=row_idx, column=0, sticky="w", pady=5)
            entry = ttk.Entry(frame, width=35)
            entry.insert(0, default_val)
            entry.grid(row=row_idx, column=1, sticky="w", padx=5, pady=5)
            self.params[label_text] = entry

        run_btn = ttk.Button(frame, text="Run Analysis & Export", command=self.run_analysis)
        run_btn.grid(row=10, column=0, columnspan=3, pady=20)

    def setup_results_tab(self):
        # Top half: text logs & table
        top_frame = ttk.Frame(self.tab_results, padding=5)
        top_frame.pack(fill="x", padx=5, pady=5)

        ttk.Label(top_frame, text="Execution Logs & Summary Table:", font=("Arial", 10, "bold")).pack(anchor="w")
        self.log_text = tk.Text(top_frame, wrap="word", height=11, bg="#f8f9fa", font=("Consolas", 9))
        scrollbar = ttk.Scrollbar(top_frame, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scrollbar.set)
        self.log_text.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        # Bottom half: embedded matplotlib plots container
        self.plots_frame = ttk.LabelFrame(self.tab_results, text=" Live Plots ", padding=5)
        self.plots_frame.pack(fill="both", expand=True, padx=5, pady=5)

    def browse_file(self):
        filename = filedialog.askopenfilename(filetypes=[("Data files", "*.dat *.txt"), ("All files", "*.*")])
        if filename:
            self.entry_path.delete(0, tk.END)
            self.entry_path.insert(0, filename)

    def browse_output_dir(self):
        folder = filedialog.askdirectory()
        if folder:
            self.entry_out_dir.delete(0, tk.END)
            self.entry_out_dir.insert(0, folder)

    def log(self, message):
        self.log_text.insert(tk.END, message + "\n")
        self.log_text.see(tk.END)

    def clear_plots(self):
        for widget in self.canvas_widgets:
            widget.get_tk_widget().destroy()
        self.canvas_widgets.clear()

    def embed_figure(self, fig):
        canvas = FigureCanvasTkAgg(fig, master=self.plots_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(side="left", fill="both", expand=True, padx=5)
        self.canvas_widgets.append(canvas)

    def run_analysis(self):
        file_path = self.entry_path.get().strip()
        if not file_path:
            messagebox.showerror("Error", "Please select a data file first.")
            return

        out_dir = Path(self.entry_out_dir.get().strip() or ".")
        out_dir.mkdir(parents=True, exist_ok=True)

        self.notebook.select(self.tab_results)
        self.log_text.delete("1.0", tk.END)
        self.clear_plots()

        self.log(f"Loading file: {file_path}")

        try:
            sample_name = self.params["Sample Name:"].get().strip() or "Sample"
            min_pts = [int(x.strip()) for x in self.params["Min Points (comma separated):"].get().split(",")]
            prec = float(self.params["Photocurrent Prominence (prec):"].get())
            slope_fit = float(self.params["Slope Fit Value:"].get())
            dose_err = float(self.params["Dose Error:"].get())
            dose_rates = [float(x.strip()) for x in self.params["Dose Rates (comma separated):"].get().split(",")]
            phcur_list = [float(x.strip()) for x in self.params["Measured Photocurrents per Dose (comma separated):"].get().split(",")]
            err_ph_list = [float(x.strip()) for x in self.params["Measured Photocurrent Errors per Dose (comma separated):"].get().split(",")]

            # 1. Load & normalize It curve
            time, ids = load_It_data(file_path)
            abs_ids = np.abs(ids)
            it_norm, _, mae = normalize_It_manual(time, abs_ids, min_pts)
            mean_pc, err_pc= photocurrent(ids, prec, mae)

            # 2. Calculate surface sensitivity
            mean_phcur_ref = float(np.mean(phcur_list)) if len(phcur_list) > 0 else mean_pc
            sens, err_sens = surf_sensitivity(slope_fit, err_ph_list, mean_phcur_ref, dose_err, dose_rates)

            # 3. Export CSV results
            series_export_path = out_dir / f"results_norm_It_{sample_name}.csv"
            summary_export_path = out_dir / f"results_sensitivity_{sample_name}.csv"

            export_it_series_to_csv(
                {f"Time_{sample_name}": time, f"It_norm_{sample_name}": it_norm},
                str(series_export_path),
                sep=";",
            )
            export_results_to_csv(
                {
                    "Sample": [sample_name],
                    "Mean_Photocurrent_A": [mean_pc],
                    "Photocurrent_Error_A": [err_pc],
                    "MAE": [mae],
                    "Surface_Sensitivity_uC_Gy_cm2": [sens],
                    "Sensitivity_Error": [err_sens],
                },
                str(summary_export_path),
                sep="\t",
            )

            # 4. Print summary table in log
            _, formatted_table = display_and_compare_sensitivities(
                {sample_name: {"Sensitivity": sens, "Error": err_sens}}
            )
            self.log(f"Mean photocurrent: {mean_pc:.3e} A | MAE: {mae:.3e}")
            self.log("\n" + formatted_table + "\n")
            self.log(f"Saved CSVs to:\n  - {series_export_path}\n  - {summary_export_path}")

            # 5. Render embedded Matplotlib plots
            fig = Figure(figsize=(10, 4), dpi=100)
            ax1 = fig.add_subplot(1, 2, 1)
            ax2 = fig.add_subplot(1, 2, 2)

            plot_normalized_it_curves(
                {sample_name: time},
                {sample_name: it_norm},
                ax=ax1,
            )
            plot_photocurrent_vs_dose(
                dose_rates,
                {sample_name: phcur_list},
                {sample_name: err_ph_list},
                ax=ax2,
            )
            fig.tight_layout()
            self.embed_figure(fig)

            messagebox.showinfo("Success", f"Analysis completed and files saved in:\n{out_dir}")

        except Exception as e:
            self.log(f"[ERROR] {str(e)}")
            messagebox.showerror("Execution Error", str(e))


if __name__ == "__main__":
    root = tk.Tk()
    app = PhCurAnalysisApp(root)
    root.mainloop()