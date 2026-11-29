"""Domain errors exposed by the analytical service."""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum

from .serialization import _json_safe


class AnalysisErrorCode(str, Enum):
    """Stable machine-readable codes for analytical input errors."""

    INVALID_RECORDS = "INVALID_RECORDS"
    EMPTY_TIME_SERIES = "EMPTY_TIME_SERIES"
    INVALID_TIME_SERIES = "INVALID_TIME_SERIES"
    MISSING_COLUMNS = "MISSING_COLUMNS"
    INVALID_TIMESTAMP = "INVALID_TIMESTAMP"
    INVALID_VALUES = "INVALID_VALUES"
    INVALID_FREQUENCY = "INVALID_FREQUENCY"
    INPUT_TOO_LONG = "INPUT_TOO_LONG"


class AnalysisInputError(ValueError):
    """Raised when an input cannot be passed to the analysis pipeline.

    The exception deliberately contains no HTTP-specific information. The
    web layer can map ``code`` to an HTTP status while other callers can use
    the same analytical contract without depending on Flask.
    """

    def __init__(
        self,
        code: str | AnalysisErrorCode,
        message: str,
        details: Mapping[str, object] | None = None,
    ) -> None:
        if not code:
            raise ValueError("Error code must not be empty")
        if not message:
            raise ValueError("Error message must not be empty")

        super().__init__(message)
        self.code = code.value if isinstance(code, AnalysisErrorCode) else code
        self.message = message
        self.details = dict(details) if details is not None else {}

    def to_dict(self) -> dict[str, object]:
        """Return the stable error envelope for an API adapter."""

        error: dict[str, object] = {
            "code": self.code,
            "message": self.message,
        }
        if self.details:
            error["details"] = _json_safe(self.details)
        return {"error": error}
