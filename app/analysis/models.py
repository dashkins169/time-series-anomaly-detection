"""форматы данных аналитической части"""

from dataclasses import dataclass, field
from typing import Any, Mapping

import pandas as pd


@dataclass(frozen=True)
class DuplicateTimestampSummary:
    """сводка исходных значений с одинаковой датой"""

    timestamp: pd.Timestamp
    count: int
    mean: float | None
    minimum: float | None
    maximum: float | None
    std: float | None


@dataclass(frozen=True)
class PreprocessingResult:
    """результат подготовки временного ряда"""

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
    """точечные аномалии временного ряда"""

    indices: tuple[int, ...]
    timestamps: tuple[pd.Timestamp, ...]
    values: tuple[float, ...]
    scores: tuple[float, ...]
    threshold: float
    method: str
    score_series: tuple[float, ...] = ()


@dataclass(frozen=True)
class ChangePointResult:
    """найденные границы структурных изменений"""

    indices: tuple[int, ...]
    timestamps: tuple[pd.Timestamp, ...]
    method: str
    parameters: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AnalysisResult:
    """общий результат подготовки и работы детекторов"""

    data: pd.DataFrame
    anomalies: AnomalyResult
    change_points: ChangePointResult
    metadata: Mapping[str, Any] = field(default_factory=dict)
