"""Facade coordinating the analytical components."""

from __future__ import annotations

from dataclasses import asdict
from typing import Literal, cast

import pandas as pd

from .anomaly_detector import AnomalyDetector
from .baselines import IQRAnomalyDetector, RBFChangePointDetector
from .change_point_detector import ChangePointDetector
from .errors import AnalysisErrorCode
from .models import AnalysisResult
from .preprocessing import TimeSeriesPreprocessingError, TimeSeriesPreprocessor


AnalysisProfile = Literal["fast", "quality"]
QUALITY_MAX_OBSERVATIONS = 1200


class AnalysisPipeline:
    """Run preprocessing and detectors selected by an analysis profile.

    ``fast`` is the default profile and preserves the original MVP behavior:
    global MAD plus PELT with the detector's data-dependent penalty.  The
    ``quality`` profile uses IQR plus PELT with an RBF cost model.
    """

    def __init__(
        self,
        preprocessor: TimeSeriesPreprocessor | None = None,
        anomaly_detector: AnomalyDetector | None = None,
        change_point_detector: ChangePointDetector | None = None,
        profile: AnalysisProfile = "fast",
    ) -> None:
        self.profile = _validate_profile(profile)
        self.preprocessor = (
            preprocessor if preprocessor is not None else TimeSeriesPreprocessor()
        )
        if preprocessor is None and self.profile == "quality":
            self.preprocessor = TimeSeriesPreprocessor(fill_method="reject")
        timestamp_column = self.preprocessor.timestamp_column
        value_column = self.preprocessor.value_column
        self.anomaly_detector = (
            anomaly_detector
            if anomaly_detector is not None
            else _build_anomaly_detector(
                self.profile,
                timestamp_column=timestamp_column,
                value_column=value_column,
            )
        )
        self.change_point_detector = (
            change_point_detector
            if change_point_detector is not None
            else _build_change_point_detector(
                self.profile,
                timestamp_column=timestamp_column,
                value_column=value_column,
            )
        )

    def run(self, data: pd.DataFrame) -> AnalysisResult:
        """Run the complete analysis pipeline for *data*."""

        preprocessing = self.preprocessor.preprocess(data)
        remaining_missing = preprocessing.data[
            self.preprocessor.value_column
        ].isna()
        if remaining_missing.any():
            missing_positions = [
                position
                for position, is_missing in enumerate(remaining_missing.tolist())
                if is_missing
            ]
            raise TimeSeriesPreprocessingError(
                "Missing values remain after preprocessing and cannot be "
                "passed to detectors",
                AnalysisErrorCode.INVALID_VALUES,
                {
                    "column": self.preprocessor.value_column,
                    "fill_method": self.preprocessor.fill_method,
                    "remaining_missing_count": len(missing_positions),
                    "missing_positions": missing_positions[:10],
                },
            )
        processed_observations = len(preprocessing.data)
        if (
            self.profile == "quality"
            and processed_observations > QUALITY_MAX_OBSERVATIONS
        ):
            raise TimeSeriesPreprocessingError(
                "The quality profile supports at most "
                f"{QUALITY_MAX_OBSERVATIONS} observations after preprocessing",
                AnalysisErrorCode.INPUT_TOO_LONG,
                {
                    "profile": self.profile,
                    "max_observations": QUALITY_MAX_OBSERVATIONS,
                    "observed_observations": processed_observations,
                },
            )
        anomalies = self.anomaly_detector.detect(preprocessing.data)
        change_points = self.change_point_detector.detect(preprocessing.data)

        return AnalysisResult(
            data=preprocessing.data,
            anomalies=anomalies,
            change_points=change_points,
            metadata={
                "missing_timestamps": preprocessing.missing_timestamps,
                "imputed_mask": preprocessing.imputed_mask,
                "imputed_indices": tuple(
                    index
                    for index, was_imputed in enumerate(preprocessing.imputed_mask)
                    if was_imputed
                ),
                "imputed_count": sum(preprocessing.imputed_mask),
                "is_regular": preprocessing.is_regular,
                "frequency": self.preprocessor.frequency,
                "gap_count": preprocessing.gap_count,
                "largest_gap_seconds": preprocessing.largest_gap_seconds,
                "was_regularized": preprocessing.was_regularized,
                "duplicate_group_count": preprocessing.duplicate_group_count,
                "duplicate_row_count": preprocessing.duplicate_row_count,
                "duplicate_timestamps": preprocessing.duplicate_timestamps,
                "duplicate_details": tuple(
                    asdict(detail) for detail in preprocessing.duplicate_details
                ),
                "fill_method": self.preprocessor.fill_method,
                "anomaly_count": len(anomalies.indices),
                "change_point_count": len(change_points.indices),
                "profile": self.profile,
            },
        )


def _build_anomaly_detector(
    profile: AnalysisProfile,
    *,
    timestamp_column: str,
    value_column: str,
) -> AnomalyDetector | IQRAnomalyDetector:
    if profile == "quality":
        return IQRAnomalyDetector(
            multiplier=1.5,
            timestamp_column=timestamp_column,
            value_column=value_column,
        )
    return AnomalyDetector(
        threshold=3.5,
        timestamp_column=timestamp_column,
        value_column=value_column,
    )


def _build_change_point_detector(
    profile: AnalysisProfile,
    *,
    timestamp_column: str,
    value_column: str,
) -> ChangePointDetector | RBFChangePointDetector:
    if profile == "quality":
        return RBFChangePointDetector(
            penalty=5.0,
            timestamp_column=timestamp_column,
            value_column=value_column,
        )
    return ChangePointDetector(
        timestamp_column=timestamp_column,
        value_column=value_column,
    )


def _validate_profile(profile: str) -> AnalysisProfile:
    if profile not in {"fast", "quality"}:
        raise ValueError("profile must be either 'fast' or 'quality'")
    return cast(AnalysisProfile, profile)
