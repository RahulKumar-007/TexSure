"""End-to-end tests for the TexSure CLI, benchmark runner, and rubric consistency."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

from texsure.cli import main
from texsure.models import Category, DocFormat, Issue, Severity, ValidatorResult
from texsure.rubric import load_rubric, score_results

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = REPO_ROOT / "dataset"
DOCS_DIR = DATASET_DIR / "docs"
MANIFEST_PATH = DATASET_DIR / "manifest.json"


def _load_benchmark_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "texsure_benchmark_test_mod", DATASET_DIR / "benchmark.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestCLIEndToEnd:
    """End-to-end tests for texsure.cli.main."""

    def test_validate_clean_tex_json_and_strict(self, capsys: pytest.CaptureFixture[str]) -> None:
        clean_tex = DOCS_DIR / "clean_paper.tex"
        rc = main(
            [
                "validate",
                str(clean_tex),
                "--output",
                "json",
                "--editorial",
                "heuristic",
                "--no-tectonic",
                "--strict",
            ]
        )
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["doc_format"] == "latex"
        assert payload["passed"] is True
        assert payload["overall_score"] >= 90.0
        assert payload["grade"] == "A"
        assert payload["issues"] == []

    def test_validate_clean_md_markdown_and_strict(self, capsys: pytest.CaptureFixture[str]) -> None:
        clean_md = DOCS_DIR / "clean_guide.md"
        rc = main(
            [
                "validate",
                str(clean_md),
                "--output",
                "markdown",
                "--editorial",
                "heuristic",
                "--no-markdownlint",
                "--strict",
            ]
        )
        assert rc == 0
        out = capsys.readouterr().out
        assert "# TexSure Evaluation Report" in out
        assert "PASS" in out
        assert "markdown" in out

    def test_validate_corrupted_tex_strict_fails(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        bad_tex = tmp_path / "broken.tex"
        bad_tex.write_text(
            r"""\documentclass{article}
\begin{document}
\section{Intro}
Missing brace here \textbf{oops.
\begin{itemize}
\item One
\end{document}
""",
            encoding="utf-8",
        )
        # Without --strict, returns 0 even when report fails.
        rc_non_strict = main(
            [
                "validate",
                str(bad_tex),
                "--output",
                "json",
                "--editorial",
                "none",
                "--no-tectonic",
            ]
        )
        assert rc_non_strict == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["doc_format"] == "latex"
        assert payload["issues"]
        codes = {i["code"] for i in payload["issues"]}
        assert "LATEX_UNMATCHED_BRACE_OPEN" in codes or "LATEX_MISMATCHED_ENV" in codes

        # With --strict and a low-tolerance rubric, exits 1 when failing threshold or critical.
        strict_rubric = tmp_path / "strict_rubric.yaml"
        strict_rubric.write_text(
            """name: strict_test
version: "1.0"
pass_threshold: 95.0
categories:
  latex:
    weight: 0.5
    max_score: 100.0
    penalties:
      critical: 25.0
      error: 15.0
      warning: 5.0
      info: 1.0
  math_notation:
    weight: 0.5
    max_score: 100.0
    penalties:
      critical: 25.0
      error: 15.0
      warning: 5.0
      info: 1.0
""",
            encoding="utf-8",
        )
        rc_strict = main(
            [
                "validate",
                str(bad_tex),
                "--rubric",
                str(strict_rubric),
                "--output",
                "markdown",
                "--editorial",
                "none",
                "--no-tectonic",
                "--strict",
            ]
        )
        assert rc_strict == 1
        md_out = capsys.readouterr().out
        assert "FAIL" in md_out

    def test_validate_corrupted_md_json_and_out_file(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        bad_md = DOCS_DIR / "md_heading_issues.md"
        out_file = tmp_path / "report.json"
        rc = main(
            [
                "validate",
                str(bad_md),
                "--output",
                "json",
                "--out",
                str(out_file),
                "--editorial",
                "heuristic",
                "--no-markdownlint",
            ]
        )
        assert rc == 0
        assert capsys.readouterr().out == ""
        payload = json.loads(out_file.read_text(encoding="utf-8"))
        assert payload["doc_format"] == "markdown"
        codes = {i["code"] for i in payload["issues"]}
        assert "MD_HEADING_SKIP" in codes
        assert "MD_MULTIPLE_H1" in codes

    def test_validate_missing_file_returns_2(self, capsys: pytest.CaptureFixture[str]) -> None:
        rc = main(["validate", str(DOCS_DIR / "does_not_exist.tex")])
        assert rc == 2
        assert "not found" in capsys.readouterr().err.lower()

    def test_cli_rubric_and_benchmark_subcommands(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        rc_rub = main(["rubric"])
        assert rc_rub == 0
        rub_out = capsys.readouterr().out
        assert "Rubric: default" in rub_out
        assert "latex" in rub_out
        assert "markdown" in rub_out
        assert "math_notation" in rub_out
        assert "editorial" in rub_out

        rc_bench_json = main(["benchmark", "--manifest", str(MANIFEST_PATH), "--output", "json"])
        assert rc_bench_json == 0
        summary = json.loads(capsys.readouterr().out)
        assert summary["precision"] >= 0.85
        assert summary["recall"] >= 0.85
        assert summary["f1"] >= 0.85

        rc_bench_md = main(["benchmark", "--manifest", str(MANIFEST_PATH), "--output", "markdown"])
        assert rc_bench_md == 0
        md_out = capsys.readouterr().out
        assert "# TexSure Benchmark Results" in md_out
        assert "Precision" in md_out


class TestBenchmarkMetrics:
    """Tests against dataset/benchmark.py:run_benchmark()."""

    def test_run_benchmark_meets_accuracy_thresholds(self) -> None:
        bench = _load_benchmark_module()
        summary = bench.run_benchmark(MANIFEST_PATH)

        assert summary["total_docs"] >= 16
        assert summary["clean_docs"] >= 4
        assert summary["corrupted_docs"] >= 12
        assert summary["precision"] >= 0.85
        assert summary["recall"] >= 0.85
        assert summary["f1"] >= 0.85
        assert summary["clean_doc_accuracy"] == 1.0

        for row in summary["results"]:
            if row["expected_clean"]:
                assert row["serious_issue_count"] == 0, f"Clean doc {row['id']} had serious issues"
                assert row["passed"] is True


class TestRubricScoringConsistency:
    """Verify rubric scoring is consistent across categories and formats."""

    def test_default_rubric_weights_sum_to_one(self) -> None:
        rubric = load_rubric()
        total = sum(cat.weight for cat in rubric.categories.values())
        assert total == pytest.approx(1.0)

    def test_weighted_category_scores_match_overall(self) -> None:
        rubric = load_rubric()
        results = [
            ValidatorResult(
                validator="latex",
                category=Category.LATEX,
                issues=[
                    Issue(
                        code="LATEX_UNCLOSED_ENV",
                        category=Category.LATEX,
                        severity=Severity.ERROR,
                        message="Unclosed env",
                    )
                ],
            ),
            ValidatorResult(
                validator="math_notation",
                category=Category.MATH_NOTATION,
                issues=[
                    Issue(
                        code="MATH_BARE_FUNCTION",
                        category=Category.MATH_NOTATION,
                        severity=Severity.WARNING,
                        message="Bare sin",
                    )
                ],
            ),
            ValidatorResult(
                validator="editorial",
                category=Category.EDITORIAL,
                issues=[],
            ),
        ]
        report = score_results(results, rubric, doc_format=DocFormat.LATEX)

        expected_weighted = sum(
            (cs.score / cs.max_score * 100.0) * cs.weight for cs in report.category_scores
        ) / sum(cs.weight for cs in report.category_scores)
        assert report.overall_score == pytest.approx(round(expected_weighted, 2))
        assert report.passed is True

    def test_critical_issue_fails_report_even_with_high_overall_score(self) -> None:
        rubric = load_rubric()
        results = [
            ValidatorResult(
                validator="markdown",
                category=Category.MARKDOWN,
                issues=[
                    Issue(
                        code="MD_UNCLOSED_CODE_FENCE",
                        category=Category.MARKDOWN,
                        severity=Severity.CRITICAL,
                        message="Unclosed fence",
                    )
                ],
            ),
            ValidatorResult(validator="math_notation", category=Category.MATH_NOTATION),
            ValidatorResult(validator="editorial", category=Category.EDITORIAL),
        ]
        report = score_results(results, rubric, doc_format=DocFormat.MARKDOWN)
        # Overall score is still > pass_threshold, yet critical forces fail.
        assert report.overall_score >= rubric.pass_threshold
        assert report.passed is False
        md_cat = next(c for c in report.category_scores if c.category == Category.MARKDOWN)
        assert md_cat.passed is False
