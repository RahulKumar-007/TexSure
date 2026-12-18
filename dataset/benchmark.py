"""Detection accuracy benchmark runner for TexSure."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from texsure.models import DocFormat, Issue, Severity
from texsure.validators.editorial import evaluate_editorial
from texsure.validators.latex import validate_latex
from texsure.validators.markdown import validate_markdown
from texsure.validators.math_notation import validate_math_notation


def _matches_expected(detected_code: str, expected_pattern: str) -> bool:
    """Return True if a detected issue code matches an expected code or prefix."""
    return detected_code == expected_pattern or detected_code.startswith(
        expected_pattern
    )


def _resolve_doc_path(raw_path: str, manifest_path: Path) -> Path:
    """Resolve a document path relative to cwd or the manifest's parent."""
    candidate = Path(raw_path)
    if candidate.is_file():
        return candidate
    rel_to_parent = manifest_path.resolve().parent / raw_path
    if rel_to_parent.is_file():
        return rel_to_parent
    rel_to_root = manifest_path.resolve().parent.parent / raw_path
    if rel_to_root.is_file():
        return rel_to_root
    raise FileNotFoundError(f"Benchmark document not found: {raw_path}")


def _evaluate_document(
    text: str,
    doc_format: DocFormat,
    *,
    file_path: str,
    instructions: str | None = None,
) -> list[Issue]:
    """Run all deterministic validators on a document."""
    issues: list[Issue] = []

    if doc_format == DocFormat.LATEX:
        res_fmt = validate_latex(
            text,
            use_tectonic=False,
            use_pandoc=False,
            file_path=file_path,
        )
    else:
        res_fmt = validate_markdown(
            text,
            use_markdownlint=False,
            file_path=file_path,
        )
    issues.extend(res_fmt.issues)

    res_math = validate_math_notation(
        text,
        doc_format=doc_format,
        file_path=file_path,
    )
    issues.extend(res_math.issues)

    res_ed = evaluate_editorial(
        text,
        instructions=instructions,
        provider="heuristic",
        doc_format=doc_format,
    )
    issues.extend(res_ed.issues)

    return issues


def run_benchmark(
    manifest_path: str | Path = "dataset/manifest.json",
) -> dict[str, Any]:
    """Evaluate all documents in the manifest and compute detection metrics."""
    manifest_file = Path(manifest_path)
    entries = json.loads(manifest_file.read_text(encoding="utf-8"))

    total_tp = 0
    total_fp = 0
    total_fn = 0
    clean_docs = 0
    clean_docs_passed = 0
    corrupted_docs = 0
    per_doc_results: list[dict[str, Any]] = []

    for entry in entries:
        doc_id = entry["id"]
        fmt_str = entry["format"].lower()
        doc_format = DocFormat.LATEX if fmt_str == "latex" else DocFormat.MARKDOWN
        expected_clean = bool(entry.get("expected_clean", False))
        expected_codes: list[str] = list(entry.get("expected_codes", []))
        instructions: str | None = entry.get("instructions")

        doc_path = _resolve_doc_path(entry["path"], manifest_file)
        text = doc_path.read_text(encoding="utf-8")

        issues = _evaluate_document(
            text,
            doc_format,
            file_path=str(doc_path),
            instructions=instructions,
        )

        detected_codes = sorted({issue.code for issue in issues})
        serious_issues = [
            issue
            for issue in issues
            if issue.severity in (Severity.CRITICAL, Severity.ERROR)
        ]

        if expected_clean:
            clean_docs += 1
            tp = 0
            fn = 0
            fp = len(detected_codes)
            passed = len(serious_issues) == 0
            if passed:
                clean_docs_passed += 1
        else:
            corrupted_docs += 1
            matched_expected = [
                exp
                for exp in expected_codes
                if any(_matches_expected(code, exp) for code in detected_codes)
            ]
            unmatched_expected = [
                exp for exp in expected_codes if exp not in matched_expected
            ]
            unexpected_detected = [
                code
                for code in detected_codes
                if not any(_matches_expected(code, exp) for exp in expected_codes)
            ]
            tp = len(matched_expected)
            fn = len(unmatched_expected)
            fp = len(unexpected_detected)
            passed = fn == 0

        total_tp += tp
        total_fp += fp
        total_fn += fn

        per_doc_results.append(
            {
                "id": doc_id,
                "path": entry["path"],
                "format": fmt_str,
                "expected_clean": expected_clean,
                "expected_codes": expected_codes,
                "detected_codes": detected_codes,
                "issue_count": len(issues),
                "serious_issue_count": len(serious_issues),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "passed": passed,
                "description": entry.get("description", ""),
            }
        )

    precision = (
        total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 1.0
    )
    recall = (
        total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 1.0
    )
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    clean_accuracy = clean_docs_passed / clean_docs if clean_docs > 0 else 1.0

    return {
        "manifest": str(manifest_file),
        "total_docs": len(entries),
        "clean_docs": clean_docs,
        "clean_docs_passed": clean_docs_passed,
        "corrupted_docs": corrupted_docs,
        "true_positives": total_tp,
        "false_positives": total_fp,
        "false_negatives": total_fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "clean_doc_accuracy": round(clean_accuracy, 4),
        "results": per_doc_results,
    }


def format_markdown_table(summary: dict[str, Any]) -> str:
    """Format benchmark summary dictionary as a Markdown table."""
    lines = [
        "# TexSure Benchmark Summary",
        "",
        f"- **Total documents**: {summary['total_docs']} "
        f"(clean: {summary['clean_docs']}, corrupted: {summary['corrupted_docs']})",
        f"- **TP / FP / FN**: {summary['true_positives']} / "
        f"{summary['false_positives']} / {summary['false_negatives']}",
        f"- **Precision**: {summary['precision']:.4f}",
        f"- **Recall**: {summary['recall']:.4f}",
        f"- **F1**: {summary['f1']:.4f}",
        f"- **Clean-doc accuracy**: {summary['clean_doc_accuracy']:.4f} "
        f"({summary['clean_docs_passed']}/{summary['clean_docs']})",
        "",
        "| Document | Format | Clean | Status | Expected | Detected | TP | FP | FN |",
        "| --- | --- | :---: | :---: | --- | --- | ---: | ---: | ---: |",
    ]
    for row in summary["results"]:
        exp = ", ".join(row["expected_codes"]) if row["expected_codes"] else "—"
        det = ", ".join(row["detected_codes"]) if row["detected_codes"] else "—"
        clean_flag = "yes" if row["expected_clean"] else "no"
        status = "PASS" if row["passed"] else "FAIL"
        lines.append(
            f"| `{row['id']}` | {row['format']} | {clean_flag} | {status} | "
            f"{exp} | {det} | {row['tp']} | {row['fp']} | {row['fn']} |"
        )
    return "\n".join(lines)


def main() -> int:
    manifest = sys.argv[1] if len(sys.argv) > 1 else "dataset/manifest.json"
    summary = run_benchmark(manifest)
    print(format_markdown_table(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
