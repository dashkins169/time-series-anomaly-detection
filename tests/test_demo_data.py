"""Tests for the reproducible web-demonstration data bundle."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = PROJECT_ROOT / "scripts/generate_demo_data.py"
DEMO_DIRECTORY = PROJECT_ROOT / "data/demo"
SPEC = importlib.util.spec_from_file_location("generate_demo_data", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
demo_data = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = demo_data
SPEC.loader.exec_module(demo_data)


def test_demo_configuration_contains_four_frozen_scenarios() -> None:
    scenarios = {scenario.name: scenario for scenario in demo_data.DEMO_SCENARIOS}

    assert tuple(scenarios) == (
        "normal",
        "anomalies",
        "change_points",
        "mixed",
    )
    assert demo_data.DEMO_SAMPLE_COUNT == 288
    assert [scenarios[name].config.seed for name in scenarios] == [
        5101,
        5102,
        5103,
        5104,
    ]
    assert scenarios["normal"].event_types == ()
    assert scenarios["anomalies"].event_types == ("point_anomaly",)
    assert scenarios["change_points"].event_types == ("mean_change",)
    assert scenarios["mixed"].event_types == (
        "point_anomaly",
        "mean_change",
    )


def test_demo_generation_is_deterministic_and_csv_ready() -> None:
    first = demo_data.generate_demo_series()
    second = demo_data.generate_demo_series()

    assert tuple(first) == tuple(second) == (
        "normal",
        "anomalies",
        "change_points",
        "mixed",
    )
    for name in first:
        pd.testing.assert_frame_equal(first[name].data, second[name].data)
        frame = first[name].data
        timestamps = pd.to_datetime(frame["timestamp"], errors="raise")

        assert list(frame.columns) == ["timestamp", "value"]
        assert len(frame) == demo_data.DEMO_SAMPLE_COUNT
        assert timestamps.is_monotonic_increasing
        assert not timestamps.duplicated().any()
        assert not frame.isna().any().any()
        assert np.isfinite(frame["value"].to_numpy()).all()
        assert frame["timestamp"].str.fullmatch(
            r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}"
        ).all()


def test_manifest_ground_truth_matches_generated_frames() -> None:
    generated = demo_data.generate_demo_series()
    manifest = demo_data.build_manifest(generated)

    assert manifest["configuration_id"] == "demo_series_v1"
    assert manifest["format"]["ground_truth_columns_in_csv"] is False
    assert len(manifest["scenarios"]) == 4
    for scenario_manifest in manifest["scenarios"]:
        item = generated[scenario_manifest["name"]]
        assert scenario_manifest["observation_count"] == len(item.data)
        for event_name, indices in (
            ("anomalies", item.result.true_anomaly_indices),
            ("change_points", item.result.true_change_points),
        ):
            events = scenario_manifest["ground_truth"][event_name]
            assert [event["index"] for event in events] == list(indices)
            assert [event["timestamp"] for event in events] == [
                item.data.iloc[index]["timestamp"] for index in indices
            ]
    json.dumps(manifest, allow_nan=False)


def test_all_demo_series_are_accepted_by_fast_and_quality() -> None:
    results = demo_data.build_analysis_results(demo_data.generate_demo_series())

    assert results["change_point_tolerance"] == 3
    for scenario in results["scenarios"].values():
        for profile in ("fast", "quality"):
            profile_result = scenario["profiles"][profile]
            assert profile_result["success"] is True
            assert isinstance(profile_result["anomaly_indices"], list)
            assert isinstance(profile_result["change_point_indices"], list)
    json.dumps(results, allow_nan=False)


def test_save_bundle_and_committed_artifacts_match_generation(
    tmp_path: Path,
) -> None:
    generated = demo_data.generate_demo_series()
    manifest = demo_data.build_manifest(generated)
    analysis_results = demo_data.build_analysis_results(generated)
    output_directory = tmp_path / "demo"

    paths = demo_data.save_demo_bundle(
        generated,
        manifest,
        analysis_results,
        output_directory,
    )

    assert set(paths) == {
        "normal",
        "anomalies",
        "change_points",
        "mixed",
        "manifest",
        "analysis_results",
    }
    assert all(path.is_file() for path in paths.values())
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        demo_data.save_demo_bundle(
            generated,
            manifest,
            analysis_results,
            output_directory,
        )

    committed_manifest = json.loads(
        (DEMO_DIRECTORY / "manifest.json").read_text(encoding="utf-8")
    )
    committed_analysis = json.loads(
        (DEMO_DIRECTORY / "analysis_results.json").read_text(encoding="utf-8")
    )
    assert committed_manifest == manifest
    assert committed_analysis == analysis_results

    for name, item in generated.items():
        committed_frame = pd.read_csv(DEMO_DIRECTORY / f"{name}.csv")
        pd.testing.assert_frame_equal(
            committed_frame,
            item.data,
            check_exact=False,
            atol=1e-12,
            rtol=0.0,
        )
