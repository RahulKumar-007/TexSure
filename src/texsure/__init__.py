"""TexSure: unified document QA for LaTeX, Markdown, math notation, and editorial quality."""

from texsure.models import (
    Category,
    CategoryRubric,
    CategoryScore,
    DocFormat,
    EvaluationReport,
    Issue,
    RubricConfig,
    Severity,
    ValidatorResult,
)
from texsure.rubric import (
    format_report_json,
    format_report_markdown,
    load_rubric,
    score_results,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "Category",
    "CategoryRubric",
    "CategoryScore",
    "DocFormat",
    "EvaluationReport",
    "Issue",
    "RubricConfig",
    "Severity",
    "ValidatorResult",
    "format_report_json",
    "format_report_markdown",
    "load_rubric",
    "score_results",
]
