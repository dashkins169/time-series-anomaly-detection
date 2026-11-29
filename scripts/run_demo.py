"""Run a deterministic demonstration of the analytical service."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.analysis.errors import AnalysisInputError  # noqa: E402
from app.analysis.service import AnalysisService  # noqa: E402


DemoProfile = Literal["fast", "quality"]


def build_demo_records() -> list[dict[str, object]]:
    """Create a complete deterministic series with an outlier and level shift."""

    start = datetime(2024, 1, 1)
    values: list[float] = [
        10.0,
        10.2,
        9.9,
        10.1,
        35.0,
        10.0,
        10.1,
        10.0,
        9.8,
        10.2,
        10.0,
        10.1,
        24.5,
        25.0,
        24.8,
        25.2,
        24.9,
        25.1,
        25.0,
        24.7,
    ]
    records = [
        {
            "timestamp": (start + timedelta(hours=index)).isoformat(),
            "value": value,
        }
        for index, value in enumerate(values)
    ]
    records[1], records[2] = records[2], records[1]
    return records


def build_missing_value_demo_records() -> list[dict[str, object]]:
    """Create the demo series variant used to show strict quality validation."""

    records = build_demo_records()
    records[7] = {**records[7], "value": None}
    return records


def print_json(title: str, payload: dict[str, object]) -> None:
    """Print a titled JSON block for a terminal-friendly demonstration."""

    print(f"\n=== {title} ===")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def run_profile_demo(
    records: list[dict[str, object]],
    profile: DemoProfile,
) -> dict[str, object]:
    """Run the same records through one explicitly named profile."""

    service = AnalysisService(profile=profile)
    result = service.analyze(records, include_data=False)
    payload = {
        "input_observations": len(records),
        "anomalies": result["anomalies"],
        "change_points": result["change_points"],
        "metadata": result["metadata"],
    }
    title = "Analysis result" if profile == "fast" else f"Analysis result ({profile})"
    print_json(title, payload)
    return payload


def main() -> int:
    """Compare profiles on one input and show the structured-error example."""

    records = build_demo_records()
    fast_result = run_profile_demo(records, "fast")
    quality_result = run_profile_demo(records, "quality")

    print_json(
        "Profile comparison",
        {
            "same_input": True,
            "profiles": {
                "fast": {
                    "anomaly_count": len(fast_result["anomalies"]["items"]),
                    "change_point_count": len(fast_result["change_points"]["items"]),
                },
                "quality": {
                    "anomaly_count": len(quality_result["anomalies"]["items"]),
                    "change_point_count": len(quality_result["change_points"]["items"]),
                },
            },
        },
    )

    service = AnalysisService(profile="quality")
    try:
        service.analyze(build_missing_value_demo_records(), include_data=False)
    except AnalysisInputError as error:
        print_json("Quality missing-value error", error.to_dict())

    service = AnalysisService()
    try:
        service.analyze(
            [{"timestamp": "not-a-date", "value": 1.0}],
            include_data=False,
        )
    except AnalysisInputError as error:
        print_json("Structured input error", error.to_dict())

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
