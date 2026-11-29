"""Data contracts shared by the analytical components."""

from dataclasses import dataclass, field
from typing import Any, Mapping

import pandas as pd


@dataclass(frozen=True)
class DuplicateTimestampSummary:
    """Summary of the raw values sharing one timestamp."""

    timestamp: pd.Timestamp
    count: int
    mean: float | None
    minimum: float | None
    maximum: float | None
    std: float | None


@dataclass(frozen=True)
class PreprocessingResult:
    """Result of preparing an input time series for analysis."""

    data: pd.DataFrame
    missing_timestamps: tuple[pd.Timestamp, ...] = ()
    imputed_mask: tuple[bool, ...] = ()
    was_regularized: bool = False
    duplicate_group_count: int = 0
    duplicate_row_count: int = 0
    duplicate_timestamps: tuple[pd.Timestamp, ...] = ()
    duplicate_details: tuple[DuplicateTimestampSummary, ...] = ()
    is_regular: bool = True
    gap_count: int = 0
    largest_gap_seconds: float = 0.0


@dataclass(frozen=True)
class AnomalyResult:
    """Point anomalies detected in a time series."""

    indices: tuple[int, ...]
    timestamps: tuple[pd.Timestamp, ...]
    values: tuple[float, ...]
    scores: tuple[float, ...]
    threshold: float
    method: str
    score_series: tuple[float, ...] = ()


@dataclass(frozen=True)
class ChangePointResult:
    """Structural change points detected in a time series."""

    indices: tuple[int, ...]
    timestamps: tuple[pd.Timestamp, ...]
    method: str
    parameters: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AnalysisResult:
    """Combined output of preprocessing and both detectors."""

    data: pd.DataFrame
    anomalies: AnomalyResult
    change_points: ChangePointResult
    metadata: Mapping[str, Any] = field(default_factory=dict)
