from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from app.analysis.visualizations import (
    plot_nab_series,
    plot_runtime_scaling,
    plot_tcpd_series,
)


def _data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=5, freq="h"),
            "value": [1.0, 1.0, 5.0, 1.0, 1.0],
        }
    )


def test_plot_nab_series_creates_png_and_closes_figure(tmp_path: Path) -> None:
    output = plot_nab_series(
        _data(),
        ((pd.Timestamp("2024-01-01 02:00"), pd.Timestamp("2024-01-01 02:00")),),
        (2,),
        "NAB demo",
        tmp_path / "nab.png",
    )

    assert output.is_file()
    assert output.stat().st_size > 0
    assert plt.get_fignums() == []


def test_plot_tcpd_series_creates_png_and_closes_figure(tmp_path: Path) -> None:
    output = plot_tcpd_series(
        _data(),
        {"6": (2,), "7": (), "8": (2,)},
        (2,),
        "TCPD demo",
        tmp_path / "tcpd.png",
    )

    assert output.is_file()
    assert output.stat().st_size > 0
    assert plt.get_fignums() == []


def test_plot_functions_reject_out_of_range_indices(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="inside the data range"):
        plot_nab_series(_data(), (), (5,), "invalid", tmp_path / "bad.png")


def test_plot_runtime_scaling_creates_png_and_closes_figure(tmp_path: Path) -> None:
    output = plot_runtime_scaling(
        pd.DataFrame(
            {
                "series_length": [20, 40, 80, 20, 40, 80],
                "method": ["window", "window", "window", "pelt", "pelt", "pelt"],
                "runtime_seconds_median": [
                    0.001,
                    0.002,
                    0.004,
                    0.002,
                    0.005,
                    0.012,
                ],
            }
        ),
        "Runtime scaling",
        tmp_path / "runtime_scaling.png",
    )

    assert output.is_file()
    assert output.stat().st_size > 0
    assert plt.get_fignums() == []
