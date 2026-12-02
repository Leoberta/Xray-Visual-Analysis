import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

sns.set_theme(style="ticks", font="sans-serif")
plt.rcParams.update({"figure.dpi": 120, "font.size": 11})


def plot_normalized_it_curves(time_dict, it_norm_dict, ax=None):
    """
    Plot normalized current vs time curves for multiple datasets.
    """
    standalone = ax is None
    if standalone:
        _, ax = plt.subplots(figsize=(10, 6))

    if time_dict is None or it_norm_dict is None or len(time_dict) == 0 or len(it_norm_dict) == 0:
        raise ValueError("Time and normalized current dictionaries must not be None or empty.")
    
    for key in time_dict.keys():
        ax.plot(time_dict[key], it_norm_dict[key], label= key, linewidth=1.5)

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Normalized Current (A)")
    ax.set_title("Normalized It Curves Across Samples")
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize="small")
    ax.grid(True, linestyle="--", alpha=0.6)

    if standalone:
        plt.tight_layout()
        plt.show()


def plot_photocurrent_vs_dose(dose_rates, phcur_dict, err_phcur_dict, ax=None):
    """
    Plot photocurrent versus dose rate with error bars for different samples.
    """
    standalone = ax is None
    if standalone:
        _, ax = plt.subplots(figsize=(8, 6))

    markers = ["o", "s", "^", "d"]
    for i, (sample_name, phcur) in enumerate(phcur_dict.items()):
        err = err_phcur_dict[sample_name]
        ax.errorbar(
            dose_rates,
            phcur,
            yerr=err,
            fmt=markers[i % len(markers)],
            capsize=4,
            label=sample_name,
            linewidth=1.5,
        )

    ax.set_xlabel("Dose Rate (Gy/s or appropriate unit)")
    ax.set_ylabel("Photocurrent (A)")
    ax.set_title("Photocurrent vs Dose Rate Comparison")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.6)

    if standalone:
        plt.tight_layout()
        plt.show()


def display_and_compare_sensitivities(samples_sensitivity_data):
    """
    Display numerical results and compare surface sensitivities across samples.
    """
    df_summary = pd.DataFrame.from_dict(samples_sensitivity_data, orient="index")
    if df_summary.empty:
        raise ValueError("No sensitivity data provided or all entries are empty.")
    df_summary.index.name = "Sample"
    df_summary.reset_index(inplace=True)
    df_summary.columns = ["Sample", "Surface Sensitivity (µC/Gy·cm²)", "Combined Error"]

    formatted_table = df_summary.to_string(
        index=False,
        formatters={
            "Surface Sensitivity (µC/Gy·cm²)": lambda x: f"{x:.3e}",
            "Combined Error": lambda x: f"{x:.3e}",
        },
    )

    print("\n" + "=" * 60)
    print(" SUMMARY TABLE: SURFACE SENSITIVITY COMPARISON ".center(60, "="))
    print("=" * 60)
    print(formatted_table)
    print("=" * 60 + "\n")

    return df_summary, formatted_table