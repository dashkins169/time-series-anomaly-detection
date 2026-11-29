"""Optional differential tests against the official Numenta NAB Sweeper.

The project does not depend on NAB at runtime. To run these checks locally,
set ``NAB_REFERENCE_PATH`` to a checkout of the official NAB repository:

    NAB_REFERENCE_PATH=/path/to/NAB pytest -q tests/test_nab_reference.py

The fixture deliberately uses anomaly scores in the range [0, 1], because
that is the input contract documented by the official Sweeper. The project's
detectors may produce scores above 1, so these checks validate the scoring
formula rather than claim that every project detector is a drop-in NAB
detector.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from types import ModuleType

import pytest

from app.analysis.real_metrics import evaluate_nab_scores


REFERENCE_ROOT = os.environ.get("NAB_REFERENCE_PATH")
pytestmark = pytest.mark.skipif(
    not REFERENCE_ROOT,
    reason="set NAB_REFERENCE_PATH to run the optional official NAB reference test",
)


def _load_reference_module() -> ModuleType:
    assert REFERENCE_ROOT is not None
    sweeper_path = Path(REFERENCE_ROOT) / "nab" / "sweeper.py"
    if not sweeper_path.is_file():
        raise AssertionError(
            "NAB_REFERENCE_PATH must point to an official NAB checkout "
            "containing nab/sweeper.py"
        )

    spec = importlib.util.spec_from_file_location(
        "official_nab_sweeper", sweeper_path
    )
    if spec is None or spec.loader is None:
        raise AssertionError(f"could not load official NAB Sweeper: {sweeper_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _reference_score(
    module: ModuleType,
    scores: tuple[float, ...],
    windows: tuple[tuple[int, int], ...],
    threshold: float,
    cost_matrix: dict[str, float],
) -> float:
    sweeper = module.Sweeper(probationPercent=0.0, costMatrix=cost_matrix)
    anomaly_points = sweeper.calcSweepScore(
        list(range(len(scores))), scores, windows, "reference-fixture"
    )
    threshold_rows = sweeper.calcScoreByThreshold(anomaly_points)

    previous_row = None
    for row in threshold_rows:
        if row.threshold == threshold:
            return row.score
        if row.threshold < threshold:
            if previous_row is None:
                raise AssertionError(
                    "official NAB Sweeper cannot represent this threshold"
                )
            return previous_row.score
        previous_row = row

    raise AssertionError("official NAB Sweeper did not return a matching threshold")


@pytest.mark.parametrize(
    ("profile", "tp_weight", "fn_weight", "fp_weight"),
    (
        ("standard", 1.0, 1.0, 0.11),
        ("reward_low_fp_rate", 1.0, 1.0, 0.22),
        ("reward_low_fn_rate", 1.0, 2.0, 0.11),
    ),
)
@pytest.mark.parametrize("threshold", (0.5, 0.8))
def test_project_score_matches_official_nab_sweeper(
    profile: str,
    tp_weight: float,
    fn_weight: float,
    fp_weight: float,
    threshold: float,
) -> None:
    module = _load_reference_module()
    scores = (
        0.01,
        0.05,
        0.90,
        0.20,
        0.40,
        0.85,
        0.03,
        0.60,
        0.70,
        0.02,
        0.50,
        0.04,
    )
    windows = ((2, 4), (7, 8))
    cost_matrix = {
        "tpWeight": tp_weight,
        "fnWeight": fn_weight,
        "fpWeight": fp_weight,
        "tnWeight": 1.0,
    }

    project_metrics = evaluate_nab_scores(
        anomaly_scores=scores,
        anomaly_windows=windows,
        threshold=threshold,
        probationary_percent=0.0,
    )
    project_profile = getattr(project_metrics.official, profile)
    reference_score = _reference_score(
        module, scores, windows, threshold, cost_matrix
    )
    reference_null_score = _reference_score(
        module, scores, windows, 1.1, cost_matrix
    )

    assert project_profile.raw_score == pytest.approx(reference_score)
    assert project_profile.null_score == pytest.approx(reference_null_score)
    assert project_profile.perfect_score == pytest.approx(2.0 * tp_weight)
