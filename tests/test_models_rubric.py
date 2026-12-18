"""Unit tests for TexSure shared models and rubric scoring."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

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
    DEFAULT_RUBRIC_PATH,
    format_report_json,
    format_report_markdown,
    grade_for_score,
    load_rubric,
    score_results,
)


def test_default_rubric_loads_and_weights_sum_to_one() -> None:
    assert DEFAULT_RUBRIC_PATH.exists()
    rubric = load_rubric()
    assert isinstance(rubric, RubricConfig)
    assert rubric.name == "default"
    assert rubric.pass_threshold == 75.0
    assert set(rubric.categories.keys()) == {
        Category.LATEX,
        Category.MARKDOWN,
        Category.MATH_NOTATION,
        Category.EDITORIAL,
    }
    total_weight = sum(c.weight for c in rubric.categories.values())
    assert total_weight == pytest.approx(1.0)
    assert rubric.categories[Category.LATEX].weight == pytest.approx(0.30)
    assert rubric.categories[Category.MARKDOWN].weight == pytest.approx(0.20)
    assert rubric.categories[Category.MATH_NOTATION].weight == pytest.approx(0.25)
    assert rubric.categories[Category.EDITORIAL].weight == pytest.approx(0.25)


def test_load_custom_rubric(tmp_path: Path) -> None:
    custom = {
        "name": "strict",
        "version": "2.0",
        "pass_threshold": 90.0,
        "categories": {
            "latex": {
                "weight": 0.6,
                "max_score": 100.0,
                "penalties": {"critical": 50, "error": 20, "warning": 5, "info": 1},
                "description": "Strict LaTeX rules.",
            },
            "editorial": {
                "weight": 0.4,
                "max_score": 100.0,
                "penalties": {"critical": 30, "error": 15, "warning": 5, "info": 1},
            },
        },
    }
    path = tmp_path / "strict.yaml"
    path.write_text(yaml.safe_dump(custom), encoding="utf-8")

    rubric = load_rubric(path)
    assert rubric.name == "strict"
    assert rubric.version == "2.0"
    assert rubric.pass_threshold == 90.0
    assert rubric.categories[Category.LATEX].penalties[Severity.ERROR] == 20.0


def test_load_rubric_rejects_non_mapping(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("- not\n- a\n- mapping\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_rubric(path)


def test_models_defaults_and_enums() -> None:
    cat_rubric = CategoryRubric(weight=0.5)
    assert cat_rubric.max_score == 100.0
    assert cat_rubric.penalties == {
        Severity.CRITICAL: 25.0,
        Severity.ERROR: 10.0,
        Severity.WARNING: 4.0,
        Severity.INFO: 1.0,
    }

    issue = Issue(
        code="TEST_01",
        category=Category.LATEX,
        severity=Severity.WARNING,
        message="Sample warning",
    )
    assert issue.source == "texsure"
    assert issue.line is None

    result = ValidatorResult(validator="dummy", category=Category.LATEX)
    assert result.issues == []
    assert result.metadata == {}


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (100.0, "A"),
        (90.0, "A"),
        (89.9, "B"),
        (80.0, "B"),
        (79.9, "C"),
        (70.0, "C"),
        (69.9, "D"),
        (60.0, "D"),
        (59.9, "F"),
        (0.0, "F"),
    ],
)
def test_grade_for_score(score: float, expected: str) -> None:
    assert grade_for_score(score) == expected


def test_score_results_clean_document() -> None:
    results = [
        ValidatorResult(validator="latex", category=Category.LATEX),
        ValidatorResult(validator="math", category=Category.MATH_NOTATION),
    ]
    report = score_results(results, document="clean.tex", doc_format=DocFormat.LATEX)
    assert isinstance(report, EvaluationReport)
    assert report.overall_score == 100.0
    assert report.grade == "A"
    assert report.passed is True
    assert report.issues == []
    assert len(report.category_scores) == 2
    assert all(isinstance(cs, CategoryScore) and cs.passed for cs in report.category_scores)


def test_score_results_penalties_and_critical_failure() -> None:
    results = [
        ValidatorResult(
            validator="latex",
            category=Category.LATEX,
            issues=[
                Issue(
                    code="TEX_ERR",
                    category=Category.LATEX,
                    severity=Severity.ERROR,
                    message="Unclosed brace",
                    line=10,
                ),
                Issue(
                    code="TEX_WARN",
                    category=Category.LATEX,
                    severity=Severity.WARNING,
                    message="Deprecated $$",
                    line=20,
                ),
            ],
        ),
        ValidatorResult(
            validator="editorial",
            category=Category.EDITORIAL,
            issues=[
                Issue(
                    code="ED_CRIT",
                    category=Category.EDITORIAL,
                    severity=Severity.CRITICAL,
                    message="Violated mandatory instruction",
                    line=3,
                )
            ],
        ),
    ]
    report = score_results(results, document="doc.tex", doc_format=DocFormat.LATEX)
    # latex: 100 - 10 - 4 = 86 (weight 0.30)
    # editorial: 100 - 25 = 75 (weight 0.25)
    # weighted average = (86*0.30 + 75*0.25) / 0.55 = 81.0
    assert report.overall_score == pytest.approx(81.0, abs=0.01)
    assert report.grade == "B"
    # Even though score >= 75, critical issue forces failure
    assert report.passed is False
    # Issues sorted by severity (CRITICAL before ERROR before WARNING)
    assert [i.code for i in report.issues] == ["ED_CRIT", "TEX_ERR", "TEX_WARN"]


def test_score_results_clamps_at_zero() -> None:
    many_errors = [
        Issue(
            code=f"ERR_{i}",
            category=Category.MARKDOWN,
            severity=Severity.ERROR,
            message="Error",
        )
        for i in range(15)
    ]
    report = score_results(
        [ValidatorResult(validator="md", category=Category.MARKDOWN, issues=many_errors)],
        doc_format=DocFormat.MARKDOWN,
    )
    assert report.overall_score == 0.0
    assert report.grade == "F"
    assert report.passed is False


def test_format_report_json_and_markdown() -> None:
    results = [
        ValidatorResult(
            validator="math",
            category=Category.MATH_NOTATION,
            issues=[
                Issue(
                    code="MATH_BARE_OP",
                    category=Category.MATH_NOTATION,
                    severity=Severity.WARNING,
                    message="Use \\sin instead of bare sin",
                    line=5,
                    column=12,
                    snippet="sin(x)",
                    suggestion="Replace with \\sin(x)",
                )
            ],
        )
    ]
    report = score_results(results, document="paper.tex", doc_format=DocFormat.LATEX)

    json_out = format_report_json(report)
    parsed = json.loads(json_out)
    assert parsed["document"] == "paper.tex"
    assert parsed["rubric_name"] == "default"
    assert parsed["issues"][0]["code"] == "MATH_BARE_OP"

    md_out = format_report_markdown(report)
    assert "# TexSure Evaluation Report" in md_out
    assert "`paper.tex`" in md_out
    assert "`MATH_BARE_OP`" in md_out
    assert "(line 5, col 12)" in md_out
    assert "Replace with \\sin(x)" in md_out
