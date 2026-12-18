"""Shared Pydantic v2 data models for TexSure."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class Severity(str, Enum):
    CRITICAL = "critical"
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


class Category(str, Enum):
    LATEX = "latex"
    MARKDOWN = "markdown"
    MATH_NOTATION = "math_notation"
    EDITORIAL = "editorial"


class DocFormat(str, Enum):
    LATEX = "latex"
    MARKDOWN = "markdown"
    AUTO = "auto"


def _default_penalties() -> dict[Severity, float]:
    return {
        Severity.CRITICAL: 25.0,
        Severity.ERROR: 10.0,
        Severity.WARNING: 4.0,
        Severity.INFO: 1.0,
    }


class Issue(BaseModel):
    code: str
    category: Category
    severity: Severity
    message: str
    line: int | None = None
    column: int | None = None
    snippet: str | None = None
    explanation: str | None = None
    suggestion: str | None = None
    source: str = "texsure"


class ValidatorResult(BaseModel):
    validator: str
    category: Category
    issues: list[Issue] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class CategoryRubric(BaseModel):
    weight: float
    max_score: float = 100.0
    penalties: dict[Severity, float] = Field(default_factory=_default_penalties)
    description: str = ""


class RubricConfig(BaseModel):
    name: str
    version: str = "1.0"
    pass_threshold: float = 75.0
    categories: dict[Category, CategoryRubric]


class CategoryScore(BaseModel):
    category: Category
    score: float
    max_score: float
    weight: float
    issue_counts: dict[str, int]
    passed: bool


class EvaluationReport(BaseModel):
    document: str | None = None
    doc_format: DocFormat
    overall_score: float
    grade: str
    passed: bool
    rubric_name: str
    category_scores: list[CategoryScore]
    issues: list[Issue]
    summary: str
    metadata: dict[str, Any] = Field(default_factory=dict)
