"""Command-line interface for TexSure."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from texsure.models import DocFormat, RubricConfig, ValidatorResult
from texsure.rubric import (
    format_report_json,
    format_report_markdown,
    load_rubric,
    score_results,
)
from texsure.validators.editorial import evaluate_editorial
from texsure.validators.latex import validate_latex
from texsure.validators.markdown import validate_markdown
from texsure.validators.math_notation import validate_math_notation

_LATEX_EXTENSIONS = {".tex", ".ltx"}
_MARKDOWN_EXTENSIONS = {".md", ".markdown"}


def _detect_format(path: Path, text: str, requested: str) -> DocFormat:
    """Resolve document format from CLI flag, file extension, or content."""
    if requested == "latex":
        return DocFormat.LATEX
    if requested == "markdown":
        return DocFormat.MARKDOWN

    suffix = path.suffix.lower()
    if suffix in _LATEX_EXTENSIONS:
        return DocFormat.LATEX
    if suffix in _MARKDOWN_EXTENSIONS:
        return DocFormat.MARKDOWN

    # Lightweight content fallback for extensionless / unknown files.
    if (
        "\\documentclass" in text
        or "\\begin{document}" in text
        or "\\section{" in text
    ):
        return DocFormat.LATEX
    return DocFormat.MARKDOWN


def _run_validate(args: argparse.Namespace) -> int:
    file_path = Path(args.file)
    if not file_path.is_file():
        print(f"Error: file not found: {file_path}", file=sys.stderr)
        return 2

    text = file_path.read_text(encoding="utf-8")
    doc_format = _detect_format(file_path, text, args.format)
    rubric = load_rubric(args.rubric) if args.rubric else load_rubric()

    results: list[ValidatorResult] = []
    if doc_format == DocFormat.LATEX:
        results.append(
            validate_latex(
                text,
                use_tectonic=not args.no_tectonic,
                use_pandoc=args.pandoc,
                file_path=str(file_path),
            )
        )
    else:
        results.append(
            validate_markdown(
                text,
                use_markdownlint=not args.no_markdownlint,
                file_path=str(file_path),
            )
        )

    results.append(
        validate_math_notation(
            text,
            doc_format=doc_format,
            file_path=str(file_path),
        )
    )

    if args.editorial != "none":
        results.append(
            evaluate_editorial(
                text,
                instructions=args.instructions,
                provider=args.editorial,
                doc_format=doc_format,
            )
        )

    report = score_results(
        results,
        rubric,
        document=str(file_path),
        doc_format=doc_format,
    )

    if args.output == "json":
        rendered = format_report_json(report)
    else:
        rendered = format_report_markdown(report)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    if args.strict and not report.passed:
        return 1
    return 0


def _load_benchmark_module(manifest_path: Path) -> Any:
    """Import dataset/benchmark.py cleanly from the manifest directory or cwd."""
    candidates = [
        manifest_path.resolve().parent / "benchmark.py",
        Path.cwd() / "dataset" / "benchmark.py",
        Path(__file__).resolve().parents[2] / "dataset" / "benchmark.py",
    ]
    for candidate in candidates:
        if candidate.is_file():
            spec = importlib.util.spec_from_file_location(
                "texsure_dataset_benchmark", candidate
            )
            if spec and spec.loader:
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                return module
    raise FileNotFoundError(
        "Could not locate dataset/benchmark.py. Run from repository root or specify a valid --manifest."
    )


def _format_benchmark_markdown(summary: dict[str, Any]) -> str:
    """Format benchmark result dict as a readable Markdown report."""
    lines = [
        "# TexSure Benchmark Results",
        "",
        f"- **Documents**: {summary['total_docs']} "
        f"(clean: {summary['clean_docs']}, corrupted: {summary['corrupted_docs']})",
        f"- **True Positives**: {summary['true_positives']}",
        f"- **False Positives**: {summary['false_positives']}",
        f"- **False Negatives**: {summary['false_negatives']}",
        f"- **Precision**: {summary['precision']:.4f}",
        f"- **Recall**: {summary['recall']:.4f}",
        f"- **F1 Score**: {summary['f1']:.4f}",
        f"- **Clean-Doc Accuracy**: {summary['clean_doc_accuracy']:.4f} "
        f"({summary['clean_docs_passed']}/{summary['clean_docs']})",
        "",
        "| Document | Format | Clean? | Status | Expected | Found | TP | FP | FN |",
        "| --- | --- | :---: | :---: | --- | --- | ---: | ---: | ---: |",
    ]
    for row in summary["results"]:
        expected = ", ".join(row["expected_codes"]) if row["expected_codes"] else "—"
        found = ", ".join(row["detected_codes"]) if row["detected_codes"] else "—"
        status = "PASS" if row["passed"] else "FAIL"
        is_clean = "yes" if row["expected_clean"] else "no"
        lines.append(
            f"| `{row['id']}` | {row['format']} | {is_clean} | {status} | "
            f"{expected} | {found} | {row['tp']} | {row['fp']} | {row['fn']} |"
        )
    return "\n".join(lines)


def _run_benchmark(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest)
    if not manifest_path.is_file():
        print(f"Error: manifest not found: {manifest_path}", file=sys.stderr)
        return 2

    bench_mod = _load_benchmark_module(manifest_path)
    summary = bench_mod.run_benchmark(manifest_path)

    if args.output == "json":
        print(json.dumps(summary, indent=2))
    else:
        print(_format_benchmark_markdown(summary))
    return 0


def _format_rubric_summary(rubric: RubricConfig) -> str:
    """Format RubricConfig into a clean human-readable summary."""
    lines = [
        f"Rubric: {rubric.name} (v{rubric.version})",
        f"Pass Threshold: {rubric.pass_threshold:.1f}",
        "",
        "Categories:",
    ]
    for cat, cfg in rubric.categories.items():
        cat_name = cat.value if hasattr(cat, "value") else str(cat)
        lines.append(
            f"  - {cat_name}: weight={cfg.weight:.2f}, max_score={cfg.max_score:.1f}"
        )
        if cfg.description:
            lines.append(f"      {cfg.description}")
        penalties_str = ", ".join(
            f"{sev.value if hasattr(sev, 'value') else sev}={val:g}"
            for sev, val in cfg.penalties.items()
        )
        lines.append(f"      penalties: {penalties_str}")
    return "\n".join(lines)


def _run_rubric(args: argparse.Namespace) -> int:
    rubric = load_rubric(args.rubric) if args.rubric else load_rubric()
    print(_format_rubric_summary(rubric))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="texsure",
        description="Automated validation and editorial review for LaTeX and Markdown documents.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # validate
    p_val = subparsers.add_parser(
        "validate",
        help="Validate a LaTeX or Markdown document.",
    )
    p_val.add_argument("file", help="Path to the document to validate.")
    p_val.add_argument(
        "--format",
        choices=["auto", "latex", "markdown"],
        default="auto",
        help="Document format (default: auto).",
    )
    p_val.add_argument(
        "--rubric",
        default=None,
        help="Path to a custom rubric YAML file.",
    )
    p_val.add_argument(
        "--output",
        choices=["json", "markdown"],
        default="markdown",
        help="Report output format (default: markdown).",
    )
    p_val.add_argument(
        "--out",
        default=None,
        help="Write report to this file instead of stdout.",
    )
    p_val.add_argument(
        "--editorial",
        choices=["heuristic", "auto", "none", "openai", "anthropic", "gemini"],
        default="auto",
        help="Editorial evaluation mode/provider (default: auto).",
    )
    p_val.add_argument(
        "--instructions",
        default=None,
        help="Custom writing instructions for editorial evaluation.",
    )
    p_val.add_argument(
        "--pandoc",
        action="store_true",
        help="Enable optional Pandoc check for LaTeX documents.",
    )
    p_val.add_argument(
        "--no-tectonic",
        action="store_true",
        help="Disable optional Tectonic compilation for LaTeX documents.",
    )
    p_val.add_argument(
        "--no-markdownlint",
        action="store_true",
        help="Disable optional markdownlint CLI check for Markdown documents.",
    )
    p_val.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 if the document fails the rubric pass threshold.",
    )
    p_val.set_defaults(func=_run_validate)

    # benchmark
    p_bench = subparsers.add_parser(
        "benchmark",
        help="Run detection accuracy benchmark on a document manifest.",
    )
    p_bench.add_argument(
        "--manifest",
        default="dataset/manifest.json",
        help="Path to benchmark manifest JSON (default: dataset/manifest.json).",
    )
    p_bench.add_argument(
        "--output",
        choices=["json", "markdown"],
        default="markdown",
        help="Output format (default: markdown).",
    )
    p_bench.set_defaults(func=_run_benchmark)

    # rubric
    p_rub = subparsers.add_parser(
        "rubric",
        help="Display the active scoring rubric.",
    )
    p_rub.add_argument(
        "--rubric",
        default=None,
        help="Path to a custom rubric YAML file.",
    )
    p_rub.set_defaults(func=_run_rubric)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
