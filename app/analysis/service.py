"""Application-facing facade for the analytical pipeline."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

from .errors import AnalysisErrorCode, AnalysisInputError
from .pipeline import AnalysisPipeline, AnalysisProfile
from .preprocessing import (
    TimestampUnit,
    TimeSeriesPreprocessingError,
    TimeSeriesPreprocessor,
)
from .serialization import analysis_result_to_dict


Records = Sequence[Mapping[str, object]]


class AnalysisService:
    """Accept web-friendly records and return a serialized analysis result.

    The service is an adapter around :class:`AnalysisPipeline`: it knows how
    to convert JSON-like records into a DataFrame and how to serialize the
    result, but it does not know anything about Flask or HTTP statuses.
    """

    def __init__(
        self,
        pipeline: AnalysisPipeline | None = None,
        timestamp_column: str = "timestamp",
        value_column: str = "value",
        profile: AnalysisProfile | None = None,
        fill_method: str | None = None,
        timestamp_format: str | None = None,
        timestamp_unit: TimestampUnit | None = None,
    ) -> None:
        if not timestamp_column or not value_column:
            raise ValueError("Column names must not be empty")
        if timestamp_column == value_column:
            raise ValueError("Timestamp and value columns must be different")

        self.timestamp_column = timestamp_column
        self.value_column = value_column
        if pipeline is not None and (
            profile is not None
            or fill_method is not None
            or timestamp_format is not None
            or timestamp_unit is not None
        ):
            raise ValueError(
                "profile, fill_method, timestamp_format or timestamp_unit "
                "cannot be combined with a custom pipeline"
            )
        if pipeline is not None and (
            timestamp_column != pipeline.preprocessor.timestamp_column
            or value_column != pipeline.preprocessor.value_column
        ):
            raise ValueError(
                "timestamp_column and value_column must match the custom "
                "pipeline preprocessor configuration"
            )

        selected_profile = profile or "fast"
        selected_fill_method = fill_method
        if selected_fill_method is None:
            selected_fill_method = (
                "reject" if selected_profile == "quality" else "interpolate"
            )
        self.pipeline = pipeline or AnalysisPipeline(
            preprocessor=TimeSeriesPreprocessor(
                timestamp_column=timestamp_column,
                value_column=value_column,
                fill_method=selected_fill_method,
                timestamp_format=timestamp_format,
                timestamp_unit=timestamp_unit,
            ),
            profile=selected_profile,
        )
        self.profile = self.pipeline.profile

    def analyze(
        self,
        records: Records | pd.DataFrame,
        include_data: bool = True,
    ) -> dict[str, object]:
        """Analyze JSON-like records and return a JSON-compatible payload."""

        data = self._to_frame(records)
        try:
            result = self.pipeline.run(data)
        except TimeSeriesPreprocessingError as error:
            raise AnalysisInputError(
                code=error.code,
                message=str(error),
                details=error.details,
            ) from error

        return analysis_result_to_dict(
            result,
            timestamp_column=self.timestamp_column,
            value_column=self.value_column,
            include_data=include_data,
        )

    def _to_frame(self, records: Records | pd.DataFrame) -> pd.DataFrame:
        if isinstance(records, pd.DataFrame):
            return records.copy()
        if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
            raise AnalysisInputError(
                code=AnalysisErrorCode.INVALID_RECORDS,
                message="Input must be a sequence of records or a pandas DataFrame",
                details={
                    "input_type": type(records).__name__,
                    "expected": "sequence of mappings or pandas DataFrame",
                },
            )
        if not records:
            raise AnalysisInputError(
                code=AnalysisErrorCode.EMPTY_TIME_SERIES,
                message="Input time series is empty",
                details={"row_count": 0},
            )
        if not all(isinstance(record, Mapping) for record in records):
            invalid_positions = [
                position
                for position, record in enumerate(records)
                if not isinstance(record, Mapping)
            ]
            raise AnalysisInputError(
                code=AnalysisErrorCode.INVALID_RECORDS,
                message="Every record must be a mapping",
                details={
                    "invalid_positions": invalid_positions[:10],
                    "invalid_count": len(invalid_positions),
                    "expected_record_type": "mapping",
                },
            )

        try:
            return pd.DataFrame(records)
        except (TypeError, ValueError) as error:
            raise AnalysisInputError(
                code=AnalysisErrorCode.INVALID_RECORDS,
                message="Records cannot be converted to a tabular structure",
                details={"input_type": type(records).__name__},
            ) from error
