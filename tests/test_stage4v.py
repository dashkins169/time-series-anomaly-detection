"""Tests for the reproducible stage 4V experiment script."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = PROJECT_ROOT / "scripts/run_stage4v.py"
SPEC = importlib.util.spec_from_file_location("run_stage4v", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
stage4v = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = stage4v
SPEC.loader.exec_module(stage4v)


def test_stage4v_configuration_is_frozen() -> None:
    detectors = stage4v.build_anomaly_detectors()

    assert stage4v.SENSITIVITY_SEEDS == tuple(range(4101, 4121))
    assert stage4v.SENSITIVITY_LENGTH == 300
    assert detectors["mad"].threshold == 3.5
    assert detectors["iqr"].multiplier == 1.5
    assert detectors["rolling_mad"].threshold == 5.0
    assert detectors["rolling_mad"].window_size == 7
    assert stage4v.RUNTIME_LENGTHS == (300, 600, 1200, 2400)
    assert stage4v.RUNTIME_WARMUPS == 1
    assert stage4v.RUNTIME_REPETITIONS == 10


def test_sensitivity_generation_and_results_are_reproducible() -> None:
    first_data, first_truth = stage4v.generate_sensitivity_series(
        4101, "isolated_5sigma"
    )
    second_data, second_truth = stage4v.generate_sensitivity_series(
        4101, "isolated_5sigma"
    )
    first_runs, first_summary = stage4v.run_sensitivity_analysis(
        seeds=(4101,), scenarios=("isolated_5sigma",)
    )
    second_runs, second_summary = stage4v.run_sensitivity_analysis(
        seeds=(4101,), scenarios=("isolated_5sigma",)
    )

    pd.testing.assert_frame_equal(first_data, second_data)
    assert first_truth == second_truth
    pd.testing.assert_frame_equal(first_runs, second_runs)
    pd.testing.assert_frame_equal(first_summary, second_summary)


def test_sensitivity_summary_uses_pooled_tp_fp_fn() -> None:
    runs = pd.DataFrame(
        {
            "scenario": ["demo", "demo"],
            "method": ["mad", "mad"],
            "true_positive": [1, 0],
            "false_positive": [0, 2],
            "false_negative": [1, 0],
            "precision": [1.0, 0.0],
            "recall": [0.5, 1.0],
            "f1": [2.0 / 3.0, 0.0],
        }
    )

    summary = stage4v.summarize_sensitivity_runs(runs).iloc[0]

    assert summary["true_positive"] == 1
    assert summary["false_positive"] == 2
    assert summary["false_negative"] == 1
    assert summary["pooled_precision"] == pytest.approx(1.0 / 3.0)
    assert summary["pooled_recall"] == pytest.approx(0.5)
    assert summary["pooled_f1"] == pytest.approx(0.4)
    assert summary["macro_f1"] == pytest.approx(1.0 / 3.0)


def test_manifest_records_protocol_environment_and_artifact_sizes() -> None:
    tables = {
        "anomaly_sensitivity_runs": pd.DataFrame({"value": [1, 2]}),
        "fast_service_runtime_runs": pd.DataFrame({"value": [1]}),
    }

    manifest = stage4v.build_manifest(tables)

    assert manifest["configuration_id"] == "stage4v_v1"
    assert manifest["sensitivity"]["seeds"] == list(range(4101, 4121))
    assert manifest["runtime"]["warmups"] == 1
    assert manifest["runtime"]["repetitions"] == 10
    assert manifest["runtime"]["interpretation"].endswith("not an SLA")
    assert manifest["environment"]["python"]
    assert manifest["environment"]["architecture"]
    assert manifest["artifacts"]["anomaly_sensitivity_runs"]["rows"] == 2
    json.dumps(manifest, allow_nan=False)


def test_save_refuses_to_overwrite_existing_results(tmp_path: Path) -> None:
    output_directory = tmp_path / "stage4v_v1"
    result = stage4v.Stage4VResult(
        anomaly_sensitivity_runs=pd.DataFrame({"value": [1]}),
        anomaly_sensitivity_summary=pd.DataFrame({"value": [1]}),
        fast_service_runtime_runs=pd.DataFrame({"value": [1]}),
        fast_service_runtime_summary=pd.DataFrame({"value": [1]}),
        manifest={"configuration_id": "stage4v_v1"},
    )

    paths = stage4v.save_stage4v_result(result, output_directory)

    assert all(path.is_file() for path in paths.values())
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        stage4v.save_stage4v_result(result, output_directory)


def test_expected_full_output_dimensions_are_explicit() -> None:
    assert stage4v.EXPECTED_SENSITIVITY_RUNS == 420
    assert stage4v.EXPECTED_SENSITIVITY_SUMMARY == 21
    assert stage4v.EXPECTED_RUNTIME_RUNS == 160
    assert stage4v.EXPECTED_RUNTIME_SUMMARY == 16
