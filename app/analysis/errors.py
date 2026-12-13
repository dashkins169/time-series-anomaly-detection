"""ошибки аналитического сервиса"""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum

from .serialization import _json_safe


class AnalysisErrorCode(str, Enum):
    """коды ошибок входных данных"""

    INVALID_RECORDS = "INVALID_RECORDS"
    EMPTY_TIME_SERIES = "EMPTY_TIME_SERIES"
    INVALID_TIME_SERIES = "INVALID_TIME_SERIES"
    MISSING_COLUMNS = "MISSING_COLUMNS"
    INVALID_TIMESTAMP = "INVALID_TIMESTAMP"
    INVALID_VALUES = "INVALID_VALUES"
    INVALID_FREQUENCY = "INVALID_FREQUENCY"
    INPUT_TOO_LONG = "INPUT_TOO_LONG"


class AnalysisInputError(ValueError):
    """ошибка входных данных аналитического сервиса

    не содержит HTTP-статус: веб-слой определяет его по коду ошибки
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
        """возвращает описание ошибки для приложения"""

        error: dict[str, object] = {
            "code": self.code,
            "message": self.message,
        }
        if self.details:
            error["details"] = _json_safe(self.details)
        return {"error": error}
