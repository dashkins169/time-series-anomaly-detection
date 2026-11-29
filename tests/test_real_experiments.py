import json
from pathlib import Path

import pandas as pd
import pytest

from app.analysis.real_experiments import (
    LEGACY_REAL_RESULTS_DIRECTORY,
    RealBenchmarkConfig,
    build_real_benchmark_manifest,
    full_real_benchmark_config,
    iter_nab_detectors,
    iter_tcpd_detectors,
    real_synthetic_selected_v1,
    run_real_benchmark,
    save_real_benchmark,
    save_reproducible_real_benchmark,
    summarize_nab_runs,
    summarize_tcpd_runs_by_annotation_status,
)


def _write_nab_fixture(root: Path) -> None:
    data_path = root / "nab" / "realKnownCause" / "demo.csv"
    data_path.parent.mkdir(parents=True)
    data_path.write_text(
        "timestamp,value\n"
        "2024-01-01 00:00:00,1\n"
        "2024-01-01 01:00:00,1\n"
        "2024-01-01 02:00:00,20\n"
        "2024-01-01 03:00:00,1\n",
        encoding="utf-8",
    )
    labels_path = root / "nab" / "labels" / "combined_windows.json"
    labels_path.parent.mkdir(parents=True)
    labels_path.write_text(
        json.dumps(
            {
                "realKnownCause/demo.csv": [
                    ["2024-01-01 02:00:00", "2024-01-01 02:00:00"]
                ]
            }
        ),
        encoding="utf-8",
    )


def _write_tcpd_fixture(root: Path, name: str, points: list[int]) -> None:
    data_path = root / "tcpd" / "datasets" / name / f"{name}.json"
    data_path.parent.mkdir(parents=True, exist_ok=True)
    data_path.write_text(
        json.dumps(
            {
                "name": name,
                "n_obs": 6,
                "n_dim": 1,
                "time": {"index": list(range(6))},
                "series": [{"raw": [1, 1, 1, 10, 10, 10]}],
            }
        ),
        encoding="utf-8",
    )
    annotations_path = root / "tcpd" / "annotations.json"
    annotations_path.parent.mkdir(parents=True, exist_ok=True)
    annotations = {}
    if annotations_path.exists():
        annotations = json.loads(annotations_path.read_text(encoding="utf-8"))
    annotations[name] = {
        "6": points,
        "7": points,
        "8": [],
        "9": points,
        "10": [],
    }
    annotations_path.write_text(
        json.dumps(annotations),
        encoding="utf-8",
    )


def test_real_benchmark_returns_expected_pilot_tables(tmp_path: Path) -> None:
    _write_nab_fixture(tmp_path)
    _write_tcpd_fixture(tmp_path, "first", [3])
    _write_tcpd_fixture(tmp_path, "second", [])

    result = run_real_benchmark(
        tmp_path,
        RealBenchmarkConfig(nab_series=("demo",), tcpd_series=("first", "second")),
    )

    assert set(result.nab_runs["method"]) == {"mad", "iqr", "rolling_mad"}
    assert len(result.nab_runs) == 3
    assert set(result.tcpd_runs["method"]) == {
        "pelt",
        "pelt_rbf",
        "binseg",
        "window",
    }
    assert len(result.tcpd_runs) == 8
    assert len(result.tcpd_annotator_runs) == 40
    assert result.nab_runs["n_observations"].eq(4).all()
    assert result.tcpd_runs["n_observations"].eq(6).all()
    assert result.nab_summary["n_datasets"].tolist() == [1, 1, 1]
    assert {
        "nab_standard_raw_score",
        "nab_standard_normalized_score",
        "nab_reward_low_fp_raw_score",
        "nab_reward_low_fp_normalized_score",
        "nab_reward_low_fn_raw_score",
        "nab_reward_low_fn_normalized_score",
    }.issubset(result.nab_runs.columns)


def test_real_benchmark_maps_nab_labels_after_duplicate_timestamp_merge(
    tmp_path: Path,
) -> None:
    _write_nab_fixture(tmp_path)
    _write_tcpd_fixture(tmp_path, "demo", [3])
    duplicate_path = tmp_path / "nab" / "realKnownCause" / "demo.csv"
    duplicate_path.write_text(
        "timestamp,value\n"
        "2024-01-01 00:00:00,1\n"
        "2024-01-01 00:00:00,2\n"
        "2024-01-01 01:00:00,1\n"
        "2024-01-01 02:00:00,20\n"
        "2024-01-01 03:00:00,1\n",
        encoding="utf-8",
    )
    labels_path = tmp_path / "nab" / "labels" / "combined_windows.json"
    labels_path.write_text(
        json.dumps(
            {
                "realKnownCause/demo.csv": [
                    ["2024-01-01 00:00:00", "2024-01-01 01:00:00"]
                ]
            }
        ),
        encoding="utf-8",
    )

    result = run_real_benchmark(
        tmp_path,
        RealBenchmarkConfig(nab_series=("demo",), tcpd_series=()),
    )

    assert result.nab_runs["n_observations"].tolist() == [4, 4, 4]
    assert result.nab_runs["n_true_anomaly_indices"].tolist() == [2, 2, 2]


def test_real_benchmark_rejects_duplicate_tcpd_positions(tmp_path: Path) -> None:
    _write_nab_fixture(tmp_path)
    _write_tcpd_fixture(tmp_path, "demo", [3])
    data_path = tmp_path / "tcpd" / "datasets" / "demo" / "demo.json"
    dataset = json.loads(data_path.read_text(encoding="utf-8"))
    dataset["time"]["index"] = [0, 1, 1, 3, 4, 5]
    data_path.write_text(json.dumps(dataset), encoding="utf-8")

    with pytest.raises(ValueError, match="strictly increasing and unique"):
        run_real_benchmark(
            tmp_path,
            RealBenchmarkConfig(nab_series=(), tcpd_series=("demo",)),
        )


def test_real_benchmark_config_rejects_even_rolling_window() -> None:
    with pytest.raises(ValueError, match="odd"):
        RealBenchmarkConfig(rolling_window_size=4)


def test_real_benchmark_config_preserves_legacy_shared_penalty_defaults() -> None:
    config = RealBenchmarkConfig()

    assert config.mad_threshold == 3.5
    assert config.iqr_multiplier == 1.5
    assert config.rolling_threshold == 3.5
    assert config.rolling_window_size == 7
    assert config.change_point_penalty == 5.0
    assert config.window_width == 20
    assert config.configuration_id == "real_original_fixed_v1"
    assert {
        method: config.penalty_for(method)
        for method in ("pelt", "pelt_rbf", "binseg", "window")
    } == {
        "pelt": 5.0,
        "pelt_rbf": 5.0,
        "binseg": 5.0,
        "window": 5.0,
    }


def test_real_benchmark_config_preserves_legacy_positional_arguments() -> None:
    config = RealBenchmarkConfig(
        ("demo",),
        ("first",),
        3.5,
        1.5,
        3.5,
        7,
        5.0,
        20,
        5,
    )

    assert config.window_width == 20
    assert config.change_point_tolerance == 5
    assert config.pelt_penalty is None
    assert config.penalty_for("pelt") == 5.0


def test_synthetic_selected_profile_matches_saved_tuning_parameters() -> None:
    config = real_synthetic_selected_v1()
    project_root = Path(__file__).resolve().parents[1]
    anomaly_selected = pd.read_csv(
        project_root / "data/results/synthetic_anomaly_selected_parameters.csv"
    )
    change_point_selected = pd.read_csv(
        project_root / "data/results/synthetic_change_point_selected_parameters.csv"
    )

    anomaly_parameters = {
        row.method: (float(row.parameter_value), row.window_size)
        for row in anomaly_selected.itertuples()
    }
    change_point_parameters = {
        row.method: (float(row.parameter_value), row.window_size)
        for row in change_point_selected.itertuples()
    }

    assert config.configuration_id == "real_synthetic_selected_v1"
    assert config.parameter_source == "synthetic_tuning_selected_parameters"
    assert anomaly_parameters["mad"][0] == config.mad_threshold
    assert anomaly_parameters["iqr"][0] == config.iqr_multiplier
    assert anomaly_parameters["rolling_mad"] == (
        config.rolling_threshold,
        float(config.rolling_window_size),
    )
    for method in ("pelt", "pelt_rbf", "binseg"):
        assert change_point_parameters[method][0] == config.penalty_for(method)
    assert change_point_parameters["window"] == (
        config.penalty_for("window"),
        float(config.window_width),
    )


def test_synthetic_selected_profile_builds_seven_detector_configurations() -> None:
    config = real_synthetic_selected_v1(
        nab_series=("demo.csv",),
        tcpd_series=("first",),
    )

    nab_detectors = {
        method: (parameter, window_size)
        for method, _, parameter, window_size in iter_nab_detectors(config)
    }
    tcpd_detectors = {
        method: (parameter, window_size)
        for method, _, parameter, window_size in iter_tcpd_detectors(config)
    }

    assert config.nab_series == ("demo",)
    assert nab_detectors == {
        "mad": (3.5, None),
        "iqr": (1.5, None),
        "rolling_mad": (5.0, 7),
    }
    assert tcpd_detectors == {
        "pelt": (10.0, None),
        "pelt_rbf": (5.0, None),
        "binseg": (10.0, None),
        "window": (10.0, 20),
    }


def test_real_benchmark_records_actual_configuration_metadata(tmp_path: Path) -> None:
    _write_nab_fixture(tmp_path)
    _write_tcpd_fixture(tmp_path, "first", [3])
    config = real_synthetic_selected_v1(
        nab_series=("demo",),
        tcpd_series=("first",),
    )

    result = run_real_benchmark(tmp_path, config)

    assert result.config == config
    assert set(result.nab_runs["configuration_id"]) == {
        "real_synthetic_selected_v1"
    }
    assert set(result.tcpd_runs["configuration_id"]) == {
        "real_synthetic_selected_v1"
    }
    assert set(result.tcpd_annotator_runs["parameter_source"]) == {
        "synthetic_tuning_selected_parameters"
    }
    actual_penalties = result.tcpd_runs.set_index("method")[
        "parameter_value"
    ].to_dict()
    assert actual_penalties == {
        "pelt": 10.0,
        "pelt_rbf": 5.0,
        "binseg": 10.0,
        "window": 10.0,
    }


def test_full_real_benchmark_config_normalizes_nab_file_names() -> None:
    config = full_real_benchmark_config(
        ("ambient_temperature_system_failure.csv",),
        ("bank",),
    )

    assert config.nab_series == ("ambient_temperature_system_failure",)
    assert config.tcpd_series == ("bank",)


def test_save_real_benchmark_writes_four_csv_tables(tmp_path: Path) -> None:
    _write_nab_fixture(tmp_path)
    _write_tcpd_fixture(tmp_path, "first", [3])
    result = run_real_benchmark(
        tmp_path,
        RealBenchmarkConfig(nab_series=("demo",), tcpd_series=("first",)),
    )

    output_directory = tmp_path / "results"
    paths = save_real_benchmark(result, output_directory)

    assert set(paths) == {
        "nab_runs",
        "nab_summary",
        "tcpd_runs",
        "tcpd_annotator_runs",
    }
    assert all(path.is_file() for path in paths.values())
    assert len(pd.read_csv(paths["nab_runs"])) == 3
    assert len(pd.read_csv(paths["nab_summary"])) == 3
    assert len(pd.read_csv(paths["tcpd_runs"])) == 4
    assert len(pd.read_csv(paths["tcpd_annotator_runs"])) == 20


def test_reproducible_export_writes_manifest_and_refuses_unsafe_overwrite(
    tmp_path: Path,
) -> None:
    _write_nab_fixture(tmp_path)
    _write_tcpd_fixture(tmp_path, "first", [3])
    config = real_synthetic_selected_v1(
        nab_series=("demo",),
        tcpd_series=("first",),
    )
    result = run_real_benchmark(tmp_path, config)
    output_directory = tmp_path / "real_synthetic_selected"

    paths = save_reproducible_real_benchmark(result, output_directory)

    assert set(paths) == {
        "nab_runs",
        "nab_summary",
        "tcpd_runs",
        "tcpd_annotator_runs",
        "manifest",
    }
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    assert manifest["configuration_id"] == "real_synthetic_selected_v1"
    assert manifest["parameters"]["pelt"]["penalty"] == 10.0
    assert manifest["parameters"]["pelt_rbf"]["penalty"] == 5.0
    assert manifest["seed_policy"].startswith("not_applicable")
    assert "version" in manifest["python"]
    assert "pandas" in manifest["dependencies"]

    with pytest.raises(FileExistsError, match="already exist"):
        save_reproducible_real_benchmark(result, output_directory)
    with pytest.raises(ValueError, match="legacy results directory"):
        save_reproducible_real_benchmark(result, LEGACY_REAL_RESULTS_DIRECTORY)


def test_manifest_describes_all_seven_methods() -> None:
    manifest = build_real_benchmark_manifest(real_synthetic_selected_v1())

    assert set(manifest["parameters"]) == {
        "mad",
        "iqr",
        "rolling_mad",
        "pelt",
        "pelt_rbf",
        "binseg",
        "window",
    }


def test_nab_summary_normalizes_after_aggregating_raw_scores() -> None:
    runs = pd.DataFrame(
        [
            {
                "method": "demo",
                "dataset": "first",
                "nab_standard_raw_score": 1.0,
                "nab_standard_null_score": -1.0,
                "nab_standard_perfect_score": 1.0,
                "nab_reward_low_fp_raw_score": 1.0,
                "nab_reward_low_fp_null_score": -1.0,
                "nab_reward_low_fp_perfect_score": 1.0,
                "nab_reward_low_fn_raw_score": 1.0,
                "nab_reward_low_fn_null_score": -2.0,
                "nab_reward_low_fn_perfect_score": 1.0,
            },
            {
                "method": "demo",
                "dataset": "second",
                "nab_standard_raw_score": -1.0,
                "nab_standard_null_score": -1.0,
                "nab_standard_perfect_score": 1.0,
                "nab_reward_low_fp_raw_score": -1.0,
                "nab_reward_low_fp_null_score": -1.0,
                "nab_reward_low_fp_perfect_score": 1.0,
                "nab_reward_low_fn_raw_score": -2.0,
                "nab_reward_low_fn_null_score": -2.0,
                "nab_reward_low_fn_perfect_score": 1.0,
            },
        ]
    )

    summary = summarize_nab_runs(runs)

    row = summary.iloc[0]
    assert row["nab_standard_normalized_score"] == pytest.approx(50.0)
    assert row["nab_reward_low_fn_normalized_score"] == pytest.approx(50.0)


def test_tcpd_summary_separates_datasets_without_true_change_points() -> None:
    runs = pd.DataFrame(
        [
            {
                "dataset": "unchanged",
                "method": "pelt",
                "official_f1": 1.0,
                "covering": 1.0,
            },
            {
                "dataset": "unchanged",
                "method": "window",
                "official_f1": 0.5,
                "covering": 0.7,
            },
            {
                "dataset": "changed",
                "method": "pelt",
                "official_f1": 0.8,
                "covering": 0.6,
            },
            {
                "dataset": "changed",
                "method": "window",
                "official_f1": 0.4,
                "covering": 0.5,
            },
        ]
    )
    annotations = {
        "unchanged": {"6": [], "7": [], "8": [], "9": [], "10": []},
        "changed": {"6": [3], "7": [], "8": [3], "9": [], "10": []},
    }

    summary = summarize_tcpd_runs_by_annotation_status(runs, annotations)

    assert summary["annotation_status"].tolist() == [
        "with_change_points",
        "without_change_points",
    ]
    changed = summary.iloc[0]
    unchanged = summary.iloc[1]
    assert changed["n_datasets"] == 1
    assert changed["n_runs"] == 2
    assert changed["mean_official_f1"] == pytest.approx(0.6)
    assert unchanged["n_datasets"] == 1
    assert unchanged["n_runs"] == 2
    assert unchanged["mean_official_f1"] == pytest.approx(0.75)


def test_tcpd_summary_rejects_missing_annotation_dataset() -> None:
    runs = pd.DataFrame(
        [{"dataset": "missing", "method": "pelt", "official_f1": 0.5, "covering": 0.5}]
    )

    with pytest.raises(ValueError, match="missing datasets"):
        summarize_tcpd_runs_by_annotation_status(runs, {})
