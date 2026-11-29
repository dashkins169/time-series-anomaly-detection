"""Generate deterministic CSV series for the future web demonstration."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.analysis.errors import AnalysisInputError  # noqa: E402
from app.analysis.metrics import (  # noqa: E402
    DetectionMetrics,
    evaluate_anomalies,
    evaluate_change_points,
)
from app.analysis.service import AnalysisService  # noqa: E402
from app.analysis.synthetic_data import (  # noqa: E402
    SyntheticSeriesConfig,
    SyntheticSeriesGenerator,
    SyntheticSeriesResult,
)


CONFIGURATION_ID = "demo_series_v1"
DEMO_START = "2025-01-01T00:00:00"
DEMO_FREQUENCY = "h"
DEMO_SAMPLE_COUNT = 288
CHANGE_POINT_TOLERANCE = 3
DEFAULT_OUTPUT_DIRECTORY = PROJECT_ROOT / "data" / "demo"
DemoProfile = Literal["fast", "quality"]


@dataclass(frozen=True)
class DemoScenario:
    """A named, documented configuration for one demonstration series."""

    name: str
    description: str
    event_types: tuple[str, ...]
    config: SyntheticSeriesConfig

    @property
    def filename(self) -> str:
        return f"{self.name}.csv"


@dataclass(frozen=True)
class GeneratedDemoSeries:
    """One exported frame together with its scenario and ground truth."""

    scenario: DemoScenario
    data: pd.DataFrame
    result: SyntheticSeriesResult


DEMO_SCENARIOS: tuple[DemoScenario, ...] = (
    DemoScenario(
        name="normal",
        description="Stationary Gaussian series without injected events.",
        event_types=(),
        config=SyntheticSeriesConfig(
            segment_lengths=(DEMO_SAMPLE_COUNT,),
            segment_means=(20.0,),
            noise_std=1.0,
            seed=5101,
        ),
    ),
    DemoScenario(
        name="anomalies",
        description="Stationary series with five injected point anomalies.",
        event_types=("point_anomaly",),
        config=SyntheticSeriesConfig(
            segment_lengths=(DEMO_SAMPLE_COUNT,),
            segment_means=(20.0,),
            noise_std=1.0,
            anomaly_positions=(43, 97, 164, 231, 270),
            anomaly_magnitudes=(5.5, -5.0, 6.0, -5.5, 5.0),
            seed=5102,
        ),
    ),
    DemoScenario(
        name="change_points",
        description="Four mean levels with three structural changes.",
        event_types=("mean_change",),
        config=SyntheticSeriesConfig(
            segment_lengths=(72, 72, 72, 72),
            segment_means=(20.0, 24.0, 18.0, 22.0),
            noise_std=1.0,
            seed=5103,
        ),
    ),
    DemoScenario(
        name="mixed",
        description=(
            "Three mean levels with four point anomalies away from the true "
            "change points."
        ),
        event_types=("point_anomaly", "mean_change"),
        config=SyntheticSeriesConfig(
            segment_lengths=(96, 96, 96),
            segment_means=(19.0, 22.0, 20.0),
            noise_std=1.0,
            anomaly_positions=(35, 125, 205, 258),
            anomaly_magnitudes=(-8.0, 8.0, -8.0, 8.0),
            seed=5104,
        ),
    ),
)


def generate_demo_series() -> dict[str, GeneratedDemoSeries]:
    """Generate all frozen scenarios using the existing project generator."""

    generated: dict[str, GeneratedDemoSeries] = {}
    for scenario in DEMO_SCENARIOS:
        result = SyntheticSeriesGenerator(scenario.config).generate(
            start=DEMO_START,
            frequency=DEMO_FREQUENCY,
        )
        data = result.data.copy()
        data["timestamp"] = data["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S")
        data["value"] = data["value"].round(8)
        generated[scenario.name] = GeneratedDemoSeries(
            scenario=scenario,
            data=data,
            result=result,
        )
    return generated


def build_manifest(
    generated: dict[str, GeneratedDemoSeries],
) -> dict[str, object]:
    """Build deterministic generation metadata and separate ground truth."""

    scenarios: list[dict[str, object]] = []
    for name, item in generated.items():
        config = item.scenario.config
        scenarios.append(
            {
                "name": name,
                "file": item.scenario.filename,
                "description": item.scenario.description,
                "seed": config.seed,
                "observation_count": len(item.data),
                "event_types": list(item.scenario.event_types),
                "generation": {
                    "scenario": config.scenario,
                    "segment_lengths": list(config.segment_lengths),
                    "segment_means": list(config.segment_means),
                    "noise_distribution": "normal",
                    "noise_std": config.noise_std,
                    "anomaly_positions": list(config.anomaly_positions),
                    "anomaly_magnitudes": list(config.anomaly_magnitudes),
                    "missing_value_rate": config.missing_value_rate,
                    "drop_timestamp_rate": config.drop_timestamp_rate,
                },
                "ground_truth": {
                    "anomalies": _event_records(
                        item.result.true_anomaly_indices,
                        item.result.true_anomaly_timestamps,
                    ),
                    "change_points": _event_records(
                        item.result.true_change_points,
                        item.result.true_change_point_timestamps,
                    ),
                },
            }
        )

    return {
        "configuration_id": CONFIGURATION_ID,
        "generator": "app.analysis.synthetic_data.SyntheticSeriesGenerator",
        "format": {
            "columns": ["timestamp", "value"],
            "timestamp": "ISO 8601 without timezone",
            "frequency": DEMO_FREQUENCY,
            "start": DEMO_START,
            "ground_truth_columns_in_csv": False,
        },
        "change_point_evaluation_tolerance": CHANGE_POINT_TOLERANCE,
        "analysis_results_file": "analysis_results.json",
        "scenarios": scenarios,
    }


def build_analysis_results(
    generated: dict[str, GeneratedDemoSeries],
) -> dict[str, object]:
    """Run every saved frame through both unchanged service profiles."""

    scenarios: dict[str, object] = {}
    for name, item in generated.items():
        records = item.data.to_dict(orient="records")
        profile_results: dict[str, object] = {}
        for profile in ("fast", "quality"):
            profile_results[profile] = _run_profile(
                profile=profile,
                records=records,
                true_anomalies=item.result.true_anomaly_indices,
                true_change_points=item.result.true_change_points,
            )
        scenarios[name] = {
            "file": item.scenario.filename,
            "profiles": profile_results,
        }

    return {
        "configuration_id": CONFIGURATION_ID,
        "input_source": "the rounded values stored in the four demo CSV files",
        "change_point_tolerance": CHANGE_POINT_TOLERANCE,
        "scenarios": scenarios,
    }


def save_demo_bundle(
    generated: dict[str, GeneratedDemoSeries],
    manifest: dict[str, object],
    analysis_results: dict[str, object],
    output_directory: Path,
) -> dict[str, Path]:
    """Save a complete bundle and refuse to replace an existing directory."""

    if output_directory.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing demo directory: {output_directory}"
        )

    manifest_text = json.dumps(
        manifest,
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )
    analysis_text = json.dumps(
        analysis_results,
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )

    output_directory.mkdir(parents=True)
    paths: dict[str, Path] = {}
    for name, item in generated.items():
        path = output_directory / item.scenario.filename
        item.data.to_csv(path, index=False, float_format="%.8f")
        paths[name] = path

    paths["manifest"] = output_directory / "manifest.json"
    paths["manifest"].write_text(manifest_text + "\n", encoding="utf-8")
    paths["analysis_results"] = output_directory / "analysis_results.json"
    paths["analysis_results"].write_text(
        analysis_text + "\n",
        encoding="utf-8",
    )
    return paths


def _run_profile(
    *,
    profile: DemoProfile,
    records: list[dict[str, Any]],
    true_anomalies: tuple[int, ...],
    true_change_points: tuple[int, ...],
) -> dict[str, object]:
    try:
        payload = AnalysisService(profile=profile).analyze(
            records,
            include_data=False,
        )
    except AnalysisInputError as error:
        return {"success": False, "error": error.to_dict()}

    anomaly_items = payload["anomalies"]["items"]
    change_point_items = payload["change_points"]["items"]
    anomaly_indices = [int(item["index"]) for item in anomaly_items]
    change_point_indices = [int(item["index"]) for item in change_point_items]
    return {
        "success": True,
        "anomaly_method": payload["anomalies"]["method"],
        "anomaly_count": len(anomaly_indices),
        "anomaly_indices": anomaly_indices,
        "anomaly_timestamps": [item["timestamp"] for item in anomaly_items],
        "anomaly_metrics": _metrics_to_dict(
            evaluate_anomalies(true_anomalies, anomaly_indices)
        ),
        "change_point_method": payload["change_points"]["method"],
        "change_point_count": len(change_point_indices),
        "change_point_indices": change_point_indices,
        "change_point_timestamps": [
            item["timestamp"] for item in change_point_items
        ],
        "change_point_metrics": _metrics_to_dict(
            evaluate_change_points(
                true_change_points,
                change_point_indices,
                tolerance=CHANGE_POINT_TOLERANCE,
            )
        ),
    }


def _event_records(
    indices: tuple[int, ...],
    timestamps: tuple[pd.Timestamp, ...],
) -> list[dict[str, object]]:
    return [
        {"index": int(index), "timestamp": timestamp.isoformat()}
        for index, timestamp in zip(indices, timestamps, strict=True)
    ]


def _metrics_to_dict(metrics: DetectionMetrics) -> dict[str, object]:
    return asdict(metrics)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
        help="New directory for the demo bundle; existing directories are refused.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    generated = generate_demo_series()
    manifest = build_manifest(generated)
    analysis_results = build_analysis_results(generated)
    paths = save_demo_bundle(
        generated,
        manifest,
        analysis_results,
        args.output_dir,
    )

    print(f"Created {CONFIGURATION_ID} in {args.output_dir}")
    for name, path in paths.items():
        print(f"- {name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
