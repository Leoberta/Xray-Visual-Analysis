import pytest
import numpy as np
import pandas as pd
import matplotlib
from matplotlib.figure import Figure

# Ensure non-interactive backend during tests so no GUI window pops up
matplotlib.use("Agg")

from plotting import (plot_normalized_it_curves, plot_photocurrent_vs_dose, display_and_compare_sensitivities)


def test_plot_normalized_it_curves_should_draw_all_series_and_labels():
    """
    Verify that each sample curve is plotted with expected axis labels and title.
    """
    fig = Figure(figsize=(8, 4))
    ax = fig.add_subplot(1, 1, 1)

    time_dict = {
        "Sample P4": np.array([0.0, 1.0, 2.0]),
        "Sample P6": np.array([0.0, 1.0, 2.0]),
    }
    it_norm_dict = {
        "Sample P4": np.array([0.0, 0.5, 1.0]),
        "Sample P6": np.array([0.0, 0.2, 0.8]),
    }

    plot_normalized_it_curves(time_dict, it_norm_dict, ax=ax)

    assert len(ax.lines) == 2
    assert ax.get_xlabel() == "Time (s)"
    assert ax.get_ylabel() == "Normalized Current (A)"
    assert ax.get_title() == "Normalized It Curves Across Samples"
    labels = [line.get_label() for line in ax.lines]
    assert labels == ["Sample P4", "Sample P6"]


def test_plot_normalized_it_curves_should_handle_empty_dicts():
    """
    Verify graceful behavior when empty dictionaries are passed.
    """
    fig = Figure(figsize=(8, 4))
    ax = fig.add_subplot(1, 1, 1)

    with pytest.raises(ValueError):
        plot_normalized_it_curves({}, {}, ax=ax)
    
    assert len(ax.lines) == 0


def test_plot_photocurrent_vs_dose_should_plot_errorbars_for_each_sample():
    """
    Verify errorbar container creation and axis metadata for dose comparison.
    """
    fig = Figure(figsize=(8, 4))
    ax = fig.add_subplot(1, 1, 1)

    dose_rates = [10.0, 20.0, 30.0]
    phcur_dict = {
        "Sample_P4": [1e-8, 2e-8, 3e-8],
        "Sample_P6": [5e-9, 1e-8, 1.5e-8],
    }
    err_phcur_dict = {
        "Sample_P4": [1e-9, 1e-9, 2e-9],
        "Sample_P6": [5e-10, 8e-10, 1e-9],
    }

    plot_photocurrent_vs_dose(dose_rates, phcur_dict, err_phcur_dict, ax=ax)

    # In Matplotlib, each ax.errorbar call adds an ErrorbarContainer to ax.containers
    assert len(ax.containers) == 2
    assert ax.get_xlabel() == "Dose Rate (Gy/s or appropriate unit)"
    assert ax.get_ylabel() == "Photocurrent (A)"
    assert ax.get_title() == "Photocurrent vs Dose Rate Comparison"


def test_plot_photocurrent_vs_dose_should_raise_on_missing_sample_error():
    """
    Verify KeyError when a sample exists in phcur_dict but not in err_phcur_dict.
    """
    fig = Figure(figsize=(8, 4))
    ax = fig.add_subplot(1, 1, 1)

    with pytest.raises(KeyError):
        plot_photocurrent_vs_dose([10.0, 20.0],{"Sample_P4": [1e-8, 2e-8]}, {},  ax=ax,)


def test_display_and_compare_sensitivities_should_return_dataframe_and_table(capsys):
    """
    Verify DataFrame structure, scientific formatting, and stdout output.
    """
    samples_data = {
        "Sample_P4": {"Sensitivity": 1.2e5, "Error": 0.1e5},
        "Sample_P6": {"Sensitivity": 9.0e4, "Error": 8.0e3},
    }

    df_summary, formatted_table = display_and_compare_sensitivities(samples_data)
    captured = capsys.readouterr()

    assert isinstance(df_summary, pd.DataFrame)
    assert list(df_summary.columns) == [
        "Sample",
        "Surface Sensitivity (µC/Gy·cm²)",
        "Combined Error",
    ]
    assert df_summary["Sample"].tolist() == ["Sample_P4", "Sample_P6"]
    #assert np.isclose(df_summary.loc[0, "Surface Sensitivity (µC/Gy·cm²)"], 1.2e5)

    # Check scientific notation in formatted output and printed logs
    assert "1.200e+05" in formatted_table
    assert "9.000e+04" in formatted_table
    assert "SUMMARY TABLE: SURFACE SENSITIVITY COMPARISON" in captured.out


def test_display_and_compare_sensitivities_should_handle_empty_dict():
    """
    Verify behavior when passed an empty sensitivity dictionary.
    """
    sensitivity_data = {}
    with pytest.raises(ValueError):
        df_summary, formatted_table = display_and_compare_sensitivities(sensitivity_data)
        assert isinstance(df_summary, pd.DataFrame)
        assert df_summary.empty
        assert isinstance(formatted_table, str)