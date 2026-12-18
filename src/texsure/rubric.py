"""Rubric loading, scoring, and report formatting for TexSure."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from texsure.models import (
    Category,
    CategoryScore,
    DocFormat,
    EvaluationReport,
    Issue,
    RubricConfig,
    Severity,
    ValidatorResult,
)

DEFAULT_RUBRIC_PATH = Path(__file__).resolve().parent / "rubrics" / "default.yaml"

_SEVERITY_ORDER = {
    Severity.CRITICAL: 0,
    Severity.ERROR: 1,
    Severity.WARNING: 2,
    Severity.INFO: 3,
}


def grade_for_score(score: float) -> str:
    """Return letter grade for a 0-100 score."""
    if score >= 90.0:
        return "A"
    if score >= 80.0:
        return "B"
    if score >= 70.0:
        return "C"
    if score >= 60.0:
        return "D"
    return "F"


def load_rubric(path: str | Path | None = None) -> RubricConfig:
    """Load a rubric YAML configuration, defaulting to the bundled rubric."""
    rubric_path = Path(path) if path is not None else DEFAULT_RUBRIC_PATH
    with rubric_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"Rubric file must contain a YAML mapping: {rubric_path}")
    return RubricConfig.model_validate(raw)


def _count_severities(issues: list[Issue]) -> dict[str, int]:
    counts = {sev.value: 0 for sev in Severity}
    for issue in issues:
        counts[issue.severity.value] += 1
    return counts


def _sort_issues(issues: list[Issue]) -> list[Issue]:
    return sorted(
        issues,
        key=lambda i: (
            _SEVERITY_ORDER.get(i.severity, 99),
            i.category.value,
            i.line if i.line is not None else 10**9,
            i.column if i.column is not None else 10**9,
            i.code,
        ),
    )


def score_results(
    results: list[ValidatorResult],
    rubric: RubricConfig | None = None,
    *,
    document: str | None = None,
    doc_format: DocFormat = DocFormat.AUTO,
) -> EvaluationReport:
    """Score validator results against a rubric and return an EvaluationReport."""
    active_rubric = rubric if rubric is not None else load_rubric()

    validators_run: list[str] = []
    validator_metadata: dict[str, Any] = {}

    for res in results:
        validators_run.append(res.validator)
        if res.metadata:
            validator_metadata[res.validator] = res.metadata

    seen_all: list[Issue] = []
    for res in results:
        seen_all.extend(res.issues)
    sorted_issues = _sort_issues(seen_all)

    grouped: dict[Category, list[Issue]] = {}
    for issue in seen_all:
        grouped.setdefault(issue.category, []).append(issue)

    present_categories = [
        cat for cat in active_rubric.categories if cat in grouped or any(r.category == cat for r in results)
    ]

    # If no validators ran, fall back to empty report with full score
    category_scores: list[CategoryScore] = []
    weighted_sum = 0.0
    total_weight = 0.0

    for cat in present_categories:
        cat_rubric = active_rubric.categories[cat]
        cat_issues = grouped.get(cat, [])
        counts = _count_severities(cat_issues)

        penalty = 0.0
        for issue in cat_issues:
            penalty += cat_rubric.penalties.get(issue.severity, 0.0)

        raw_score = max(0.0, cat_rubric.max_score - penalty)
        normalized = (raw_score / cat_rubric.max_score * 100.0) if cat_rubric.max_score > 0 else 0.0
        cat_passed = normalized >= active_rubric.pass_threshold and counts[Severity.CRITICAL.value] == 0

        category_scores.append(
            CategoryScore(
                category=cat,
                score=round(raw_score, 2),
                max_score=cat_rubric.max_score,
                weight=cat_rubric.weight,
                issue_counts=counts,
                passed=cat_passed,
            )
        )
        weighted_sum += normalized * cat_rubric.weight
        total_weight += cat_rubric.weight

    overall_score = round((weighted_sum / total_weight), 2) if total_weight > 0 else 100.0
    grade = grade_for_score(overall_score)
    total_counts = _count_severities(sorted_issues)
    has_critical = total_counts[Severity.CRITICAL.value] > 0
    passed = overall_score >= active_rubric.pass_threshold and not has_critical

    status_word = "PASSED" if passed else "FAILED"
    summary = (
        f"{status_word} with score {overall_score:.1f}/100 (Grade {grade}) using rubric "
        f"'{active_rubric.name}'. Found {len(sorted_issues)} issue(s): "
        f"{total_counts['critical']} critical, {total_counts['error']} error, "
        f"{total_counts['warning']} warning, {total_counts['info']} info."
    )

    return EvaluationReport(
        document=document,
        doc_format=doc_format,
        overall_score=overall_score,
        grade=grade,
        passed=passed,
        rubric_name=active_rubric.name,
        category_scores=category_scores,
        issues=sorted_issues,
        summary=summary,
        metadata={
            "validators": validators_run,
            "validator_metadata": validator_metadata,
            "issue_counts": total_counts,
            "pass_threshold": active_rubric.pass_threshold,
        },
    )


def format_report_json(report: EvaluationReport, indent: int = 2) -> str:
    """Serialize an EvaluationReport to formatted JSON."""
    return report.model_dump_json(indent=indent)


def format_report_markdown(report: EvaluationReport) -> str:
    """Render an EvaluationReport as a concise Markdown document."""
    status = "PASS" if report.passed else "FAIL"
    lines: list[str] = [
        "# TexSure Evaluation Report",
        "",
        f"- **Document**: `{report.document or '<inline>'}`",
        f"- **Format**: `{report.doc_format.value}`",
        f"- **Rubric**: `{report.rubric_name}`",
        f"- **Score**: **{report.overall_score:.1f} / 100** (Grade **{report.grade}** — **{status}**)",
        "",
        report.summary,
        "",
    ]

    if report.category_scores:
        lines.extend(
            [
                "## Category Scores",
                "",
                "| Category | Score | Weight | Critical | Error | Warning | Info | Status |",
                "|---|---:|---:|---:|---:|---:|---:|:---:|",
            ]
        )
        for cs in report.category_scores:
            c = cs.issue_counts
            c_status = "PASS" if cs.passed else "FAIL"
            lines.append(
                f"| `{cs.category.value}` | {cs.score:.1f}/{cs.max_score:.0f} | "
                f"{cs.weight:.2f} | {c.get('critical', 0)} | {c.get('error', 0)} | "
                f"{c.get('warning', 0)} | {c.get('info', 0)} | {c_status} |"
            )
        lines.append("")

    if report.issues:
        lines.extend(["## Issues", ""])
        for issue in report.issues:
            loc = ""
            if issue.line is not None:
                loc = f" (line {issue.line}" + (f", col {issue.column})" if issue.column is not None else ")")
            lines.append(
                f"- **[{issue.severity.value.upper()}]** `{issue.code}` "
                f"(`{issue.category.value}`){loc}: {issue.message}"
            )
            if issue.snippet:
                lines.append(f"  - Snippet: `{issue.snippet}`")
            if issue.suggestion:
                lines.append(f"  - Suggestion: {issue.suggestion}")
        lines.append("")
    else:
        lines.extend(["## Issues", "", "No issues found.", ""])

    return "\n".join(lines).rstrip() + "\n"
