"""доступные компоненты аналитической части"""

from .errors import AnalysisErrorCode, AnalysisInputError
from .service import AnalysisService

__all__ = ["AnalysisErrorCode", "AnalysisInputError", "AnalysisService"]
