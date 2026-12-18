"""Static and optional CLI-assisted Markdown validator for TexSure."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from texsure.models import Category, Issue, Severity, ValidatorResult

# Opening/closing fence pattern (up to 3 leading spaces per CommonMark)
_FENCE_RE = re.compile(r"^( {0,3})(`{3,}|~{3,})(.*)$")

# Headings
_HEADING_SPACE_RE = re.compile(r"^( {0,3})(#{1,6})([ \t]+)(.*?)\s*$")
_HEADING_EMPTY_RE = re.compile(r"^( {0,3})(#{1,6})(?:[ \t]+#+[ \t]*)?$")
_HEADING_NO_SPACE_RE = re.compile(r"^( {0,3})(#{1,6})([^#\s].*)$")

# Lists
_UNORDERED_ITEM_RE = re.compile(r"^([ \t]*)([-*+])[ \t]+(.*)$")
_ORDERED_ITEM_RE = re.compile(r"^([ \t]*)(\d+)([.)])[ \t]+(.*)$")
_ORDERED_NO_SPACE_RE = re.compile(r"^([ \t]*)(\d+)([.)])([^\s\d].*)$")

# Horizontal rule / thematic break (to avoid confusing with list markers)
_HR_RE = re.compile(r"^ {0,3}(?:(\*[ \t]*){3,}|(-[ \t]*){3,}|(_[ \t]*){3,})$")

# Links and images
_EMPTY_LINK_RE = re.compile(r"(!?\[[^\]]*\])\(\s*\)")

# Emphasis patterns (run on text with inline code and escapes masked out)
_BOLD_AST_RE = re.compile(r"(?<!\*)\*\*(?!\s)(.+?)(?<!\s)\*\*(?!\*)")
_BOLD_UND_RE = re.compile(r"(?<![A-Za-z0-9_])__(?!\s)(.+?)(?<!\s)__(?![A-Za-z0-9_])")
_ITAL_AST_RE = re.compile(r"(?<!\*)\*(?!\s|\*)([^\*]+?)(?<!\s|\*)\*(?!\*)")
_ITAL_UND_RE = re.compile(
    r"(?<![A-Za-z0-9_])_(?!\s|_)([^_]+?)(?<!\s|_)_(?![A-Za-z0-9_])"
)


def _find_frontmatter_end(lines: list[str]) -> int:
    """Return 0-based index of the closing YAML frontmatter line, or -1 if none."""
    if not lines:
        return -1
    if lines[0].rstrip(" \t") != "---":
        return -1
    for i in range(1, len(lines)):
        stripped = lines[i].rstrip(" \t")
        if stripped in ("---", "..."):
            return i
    return -1


def _strip_escaped_and_inline_code(line: str) -> str:
    """Mask escaped characters and inline code spans with spaces to preserve columns."""
    chars = list(line)
    n = len(chars)
    i = 0
    while i < n:
        if chars[i] == "\\" and i + 1 < n:
            chars[i] = " "
            chars[i + 1] = " "
            i += 2
            continue
        if chars[i] == "`":
            j = i
            while j < n and chars[j] == "`":
                j += 1
            tick_len = j - i
            # Find matching closing run of exact same length
            k = j
            close_start = -1
            while k < n:
                if chars[k] == "`":
                    m = k
                    while m < n and chars[m] == "`":
                        m += 1
                    if m - k == tick_len:
                        close_start = k
                        close_end = m
                        break
                    k = m
                else:
                    k += 1
            if close_start != -1:
                for p in range(i, close_end):
                    chars[p] = " "
                i = close_end
                continue
            i = j
            continue
        i += 1
    return "".join(chars)


def _check_inline_code_paragraph(
    para_lines: list[tuple[int, str]], issues: list[Issue]
) -> None:
    """Check for unclosed inline code backtick spans across a paragraph."""
    if not para_lines:
        return
    # Concatenate lines with '\n' while mapping flat index -> (1-based line, 1-based col)
    segments: list[tuple[int, int, int]] = []  # (start_idx, end_idx, line_no)
    parts: list[str] = []
    pos = 0
    for line_no, text in para_lines:
        parts.append(text)
        segments.append((pos, pos + len(text), line_no))
        pos += len(text) + 1
    combined = "\n".join(parts)

    def _locate(idx: int) -> tuple[int, int]:
        for start, end, line_no in segments:
            if start <= idx <= end:
                return line_no, (idx - start) + 1
        return para_lines[0][0], 1

    n = len(combined)
    i = 0
    while i < n:
        if combined[i] == "\\" and i + 1 < n:
            i += 2
            continue
        if combined[i] == "`":
            j = i
            while j < n and combined[j] == "`":
                j += 1
            tick_len = j - i
            # Search for matching closing run of exact same length
            k = j
            closed = False
            while k < n:
                if combined[k] == "`":
                    m = k
                    while m < n and combined[m] == "`":
                        m += 1
                    if m - k == tick_len:
                        closed = True
                        i = m
                        break
                    k = m
                else:
                    k += 1
            if not closed:
                line_no, col_no = _locate(i)
                snippet = dict(para_lines).get(line_no, "")
                ticks = "`" * tick_len
                issues.append(
                    Issue(
                        code="MD_UNCLOSED_INLINE_CODE",
                        category=Category.MARKDOWN,
                        severity=Severity.ERROR,
                        message=f"Unclosed inline code delimiter ({ticks}).",
                        line=line_no,
                        column=col_no,
                        snippet=snippet,
                        explanation=(
                            "An inline code span opened with backticks was never closed "
                            "before the end of the paragraph."
                        ),
                        suggestion=f"Add a matching closing {ticks} or escape the backtick with \\{ticks}.",
                    )
                )
                i = j
            continue
        i += 1


def _run_markdownlint(text: str, file_path: str | None) -> tuple[list[Issue], dict[str, Any]]:
    """Run markdownlint or markdownlint-cli2 if installed on PATH."""
    issues: list[Issue] = []
    meta: dict[str, Any] = {"markdownlint_available": False}

    tool = shutil.which("markdownlint") or shutil.which("markdownlint-cli2")
    if not tool:
        return issues, meta

    tool_name = Path(tool).name
    meta["markdownlint_available"] = True
    meta["markdownlint_tool"] = tool_name

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".md", encoding="utf-8", delete=False
        ) as tmp:
            tmp.write(text)
            tmp_path = Path(tmp.name)

        if "cli2" in tool_name:
            cmd = [tool, str(tmp_path)]
        else:
            cmd = [tool, "--json", str(tmp_path)]

        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        raw_out = (proc.stdout or "").strip() or (proc.stderr or "").strip()
        if not raw_out:
            return issues, meta

        # Try JSON output (markdownlint-cli --json)
        if raw_out.startswith("[") or raw_out.startswith("{"):
            try:
                parsed = json.loads(raw_out)
                if isinstance(parsed, list):
                    for item in parsed:
                        if not isinstance(item, dict):
                            continue
                        rule_names = item.get("ruleNames") or ["MD_LINT"]
                        code = str(rule_names[0])
                        desc = str(item.get("ruleDescription") or "markdownlint issue")
                        detail = item.get("errorDetail")
                        msg = f"{desc} ({detail})" if detail else desc
                        line_no = item.get("lineNumber")
                        err_range = item.get("errorRange")
                        col_no = err_range[0] if isinstance(err_range, list) and err_range else None
                        context = item.get("errorContext")
                        issues.append(
                            Issue(
                                code=f"MARKDOWNLINT_{code}",
                                category=Category.MARKDOWN,
                                severity=Severity.WARNING,
                                message=msg,
                                line=int(line_no) if isinstance(line_no, int) else None,
                                column=int(col_no) if isinstance(col_no, int) else None,
                                snippet=str(context) if context else None,
                                source="markdownlint",
                            )
                        )
                    return issues, meta
            except json.JSONDecodeError:
                pass

        # Fallback text parser: "<file>:<line>[:<col>] <rule>/<alias> <message>"
        line_re = re.compile(
            r"^(?:.+?):(\d+)(?::(\d+))?\s+(MD\d+)(?:/[^\s]+)?\s+(.+)$"
        )
        for out_line in raw_out.splitlines():
            m = line_re.match(out_line.strip())
            if m:
                line_no = int(m.group(1))
                col_no = int(m.group(2)) if m.group(2) else None
                rule_id = m.group(3)
                msg = m.group(4).strip()
                issues.append(
                    Issue(
                        code=f"MARKDOWNLINT_{rule_id}",
                        category=Category.MARKDOWN,
                        severity=Severity.WARNING,
                        message=msg,
                        line=line_no,
                        column=col_no,
                        source="markdownlint",
                    )
                )
    except Exception as exc:  # pragma: no cover - defensive guard
        meta["markdownlint_error"] = str(exc)
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

    return issues, meta


def validate_markdown(
    text: str,
    *,
    use_markdownlint: bool = True,
    file_path: str | None = None,
) -> ValidatorResult:
    """Validate a Markdown document and return structured issues."""
    issues: list[Issue] = []
    lines = text.splitlines()

    frontmatter_end = _find_frontmatter_end(lines)
    start_idx = frontmatter_end + 1 if frontmatter_end >= 0 else 0

    # Fenced code block state
    in_fence = False
    fence_char = ""
    fence_len = 0
    fence_start_line = 0
    fence_start_col = 1
    fence_start_snippet = ""

    # Heading state
    prev_heading_level: int | None = None
    h1_count = 0

    # List state
    primary_ul_marker: str | None = None
    # Map indent level -> expected next integer for active ordered list
    ol_expected: dict[int, int] = {}

    # Emphasis consistency state
    primary_bold_style: str | None = None  # "**" or "__"
    primary_italic_style: str | None = None  # "*" or "_"

    # Whitespace / paragraph state
    consecutive_blank = 0
    blank_reported_in_run = False
    para_lines: list[tuple[int, str]] = []

    def _flush_paragraph() -> None:
        if para_lines:
            _check_inline_code_paragraph(para_lines, issues)
            para_lines.clear()

    for idx in range(start_idx, len(lines)):
        line_no = idx + 1
        line = lines[idx]

        # Handle fenced code blocks
        fence_match = _FENCE_RE.match(line)
        if in_fence:
            if fence_match:
                indent_str, marker, rest = fence_match.groups()
                m_char = marker[0]
                m_len = len(marker)
                if rest.strip() == "":
                    if m_char == fence_char and m_len >= fence_len:
                        in_fence = False
                        fence_char = ""
                        fence_len = 0
                        continue
                    if m_char != fence_char:
                        issues.append(
                            Issue(
                                code="MD_FENCE_MISMATCH",
                                category=Category.MARKDOWN,
                                severity=Severity.ERROR,
                                message=(
                                    f"Code fence opened with '{fence_char * fence_len}' "
                                    f"(line {fence_start_line}) closed with '{marker}'."
                                ),
                                line=line_no,
                                column=len(indent_str) + 1,
                                snippet=line,
                                explanation=(
                                    "Mismatched fence markers (backticks vs tildes) break "
                                    "code block rendering in CommonMark parsers."
                                ),
                                suggestion=f"Close the fence with '{fence_char * fence_len}'.",
                            )
                        )
                        in_fence = False
                        fence_char = ""
                        fence_len = 0
                        continue
            continue

        # Not currently inside a fenced code block
        if fence_match:
            _flush_paragraph()
            ol_expected.clear()
            consecutive_blank = 0
            blank_reported_in_run = False

            indent_str, marker, rest = fence_match.groups()
            m_char = marker[0]
            info = rest.strip()

            # Per CommonMark, backtick fence info string cannot contain backticks;
            # if it does, it's probably an inline code line starting with ```foo```.
            if m_char == "`" and "`" in info:
                para_lines.append((line_no, line))
            else:
                in_fence = True
                fence_char = m_char
                fence_len = len(marker)
                fence_start_line = line_no
                fence_start_col = len(indent_str) + 1
                fence_start_snippet = line

                if not info:
                    issues.append(
                        Issue(
                            code="MD_CODE_FENCE_NO_LANG",
                            category=Category.MARKDOWN,
                            severity=Severity.INFO,
                            message="Fenced code block is missing a language identifier.",
                            line=line_no,
                            column=fence_start_col,
                            snippet=line,
                            explanation=(
                                "Adding a language identifier enables syntax highlighting "
                                "and improves readability."
                            ),
                            suggestion=f"Add a language tag after the fence, e.g. '{marker}python' or '{marker}text'.",
                        )
                    )
                continue

        # Blank line tracking
        if line.strip() == "":
            _flush_paragraph()
            consecutive_blank += 1
            if consecutive_blank >= 2 and not blank_reported_in_run:
                issues.append(
                    Issue(
                        code="MD_MULTIPLE_BLANK_LINES",
                        category=Category.MARKDOWN,
                        severity=Severity.INFO,
                        message="Multiple consecutive blank lines.",
                        line=line_no,
                        column=1,
                        snippet="",
                        explanation=(
                            "Using more than one consecutive blank line is discouraged "
                            "in Markdown style guides."
                        ),
                        suggestion="Collapse consecutive blank lines into a single blank line.",
                    )
                )
                blank_reported_in_run = True
            continue
        else:
            consecutive_blank = 0
            blank_reported_in_run = False

        # Trailing whitespace (allow standard 2-space hard line break)
        stripped_right = line.rstrip(" \t")
        if len(stripped_right) < len(line):
            trailing = line[len(stripped_right):]
            if trailing != "  ":
                issues.append(
                    Issue(
                        code="MD_TRAILING_WHITESPACE",
                        category=Category.MARKDOWN,
                        severity=Severity.INFO,
                        message="Line contains trailing whitespace.",
                        line=line_no,
                        column=len(stripped_right) + 1,
                        snippet=line,
                        explanation=(
                            "Unintentional trailing whitespace creates noisy diffs. "
                            "Only a two-space suffix is recognized as a Markdown hard line break."
                        ),
                        suggestion="Remove the trailing whitespace (or use exactly two spaces for a line break).",
                    )
                )

        # Horizontal rule check (skip list checks for thematic breaks)
        if _HR_RE.match(line):
            _flush_paragraph()
            ol_expected.clear()
            continue

        # Headings
        h_empty = _HEADING_EMPTY_RE.match(line)
        h_no_space = _HEADING_NO_SPACE_RE.match(line) if not h_empty else None
        h_valid = _HEADING_SPACE_RE.match(line) if not h_empty else None

        if h_empty:
            _flush_paragraph()
            ol_expected.clear()
            indent_str, hashes = h_empty.groups()
            issues.append(
                Issue(
                    code="MD_EMPTY_HEADING",
                    category=Category.MARKDOWN,
                    severity=Severity.WARNING,
                    message=f"Empty H{len(hashes)} heading.",
                    line=line_no,
                    column=len(indent_str) + 1,
                    snippet=line,
                    explanation="Headings should contain descriptive text.",
                    suggestion="Add heading text after the '#' marker(s) or remove the empty heading.",
                )
            )
            continue

        if h_no_space:
            _flush_paragraph()
            ol_expected.clear()
            indent_str, hashes, rest = h_no_space.groups()
            issues.append(
                Issue(
                    code="MD_HEADING_NO_SPACE",
                    category=Category.MARKDOWN,
                    severity=Severity.WARNING,
                    message=f"Missing space after '{hashes}' in heading.",
                    line=line_no,
                    column=len(indent_str) + len(hashes) + 1,
                    snippet=line,
                    explanation=(
                        "CommonMark ATX headings require at least one space or tab "
                        "between the '#' marker(s) and the heading text."
                    ),
                    suggestion=f"Change to '{indent_str}{hashes} {rest}'.",
                )
            )
            continue

        if h_valid:
            _flush_paragraph()
            ol_expected.clear()
            indent_str, hashes, _spaces, heading_text = h_valid.groups()
            # Strip optional closing hash sequence
            heading_text_clean = re.sub(r"[ \t]+#+[ \t]*$", "", heading_text).strip()
            if not heading_text_clean:
                issues.append(
                    Issue(
                        code="MD_EMPTY_HEADING",
                        category=Category.MARKDOWN,
                        severity=Severity.WARNING,
                        message=f"Empty H{len(hashes)} heading.",
                        line=line_no,
                        column=len(indent_str) + 1,
                        snippet=line,
                        explanation="Headings should contain descriptive text.",
                        suggestion="Add heading text after the '#' marker(s) or remove the empty heading.",
                    )
                )
                continue

            level = len(hashes)
            if level == 1:
                h1_count += 1
                if h1_count > 1:
                    issues.append(
                        Issue(
                            code="MD_MULTIPLE_H1",
                            category=Category.MARKDOWN,
                            severity=Severity.WARNING,
                            message="Multiple top-level (H1) headings found in document.",
                            line=line_no,
                            column=len(indent_str) + 1,
                            snippet=line,
                            explanation=(
                                "Documents should typically have a single H1 title heading "
                                "with subsequent sections using H2 or deeper."
                            ),
                            suggestion="Demote this heading to '##' (H2) or lower.",
                        )
                    )
            if prev_heading_level is not None and level > prev_heading_level + 1:
                issues.append(
                    Issue(
                        code="MD_HEADING_SKIP",
                        category=Category.MARKDOWN,
                        severity=Severity.WARNING,
                        message=(
                            f"Heading level skipped from H{prev_heading_level} to H{level}."
                        ),
                        line=line_no,
                        column=len(indent_str) + 1,
                        snippet=line,
                        explanation=(
                            "Heading levels should increment by at most one level at a time "
                            "to maintain a clear document outline and accessibility."
                        ),
                        suggestion=(
                            f"Use '{'#' * (prev_heading_level + 1)} {heading_text_clean}' "
                            f"(H{prev_heading_level + 1}) instead."
                        ),
                    )
                )
            prev_heading_level = level
            # Fall through to check inline formatting/links inside the heading text

        # Lists
        ul_match = _UNORDERED_ITEM_RE.match(line)
        ol_no_space_match = _ORDERED_NO_SPACE_RE.match(line)
        ol_match = _ORDERED_ITEM_RE.match(line)

        if ul_match:
            _flush_paragraph()
            indent_str, marker, _content = ul_match.groups()
            indent_len = len(indent_str.expandtabs(4))
            ol_expected = {k: v for k, v in ol_expected.items() if k < indent_len}

            if primary_ul_marker is None:
                primary_ul_marker = marker
            elif marker != primary_ul_marker:
                issues.append(
                    Issue(
                        code="MD_INCONSISTENT_LIST_MARKER",
                        category=Category.MARKDOWN,
                        severity=Severity.WARNING,
                        message=(
                            f"Inconsistent unordered list marker '{marker}' "
                            f"(document uses '{primary_ul_marker}')."
                        ),
                        line=line_no,
                        column=len(indent_str) + 1,
                        snippet=line,
                        explanation=(
                            "Mixing '-', '*', and '+' unordered list markers within the same "
                            "document reduces consistency and readability."
                        ),
                        suggestion=f"Use '{primary_ul_marker}' consistently for unordered lists.",
                    )
                )
            if indent_len > 0 and indent_len % 2 != 0:
                issues.append(
                    Issue(
                        code="MD_MALFORMED_LIST",
                        category=Category.MARKDOWN,
                        severity=Severity.WARNING,
                        message=f"Irregular list indentation ({indent_len} spaces).",
                        line=line_no,
                        column=1,
                        snippet=line,
                        explanation=(
                            "Nested list items should use consistent multiples of 2 (or 4) spaces."
                        ),
                        suggestion=f"Indent using {((indent_len + 1) // 2) * 2} spaces.",
                    )
                )
        elif ol_no_space_match:
            _flush_paragraph()
            indent_str, num_str, punct, rest = ol_no_space_match.groups()
            issues.append(
                Issue(
                    code="MD_MALFORMED_LIST",
                    category=Category.MARKDOWN,
                    severity=Severity.WARNING,
                    message=f"Missing space after ordered list marker '{num_str}{punct}'.",
                    line=line_no,
                    column=len(indent_str) + len(num_str) + len(punct) + 1,
                    snippet=line,
                    explanation=(
                        "Ordered list items require at least one space after the delimiter "
                        "(e.g., '1. item')."
                    ),
                    suggestion=f"Change to '{indent_str}{num_str}{punct} {rest}'.",
                )
            )
        elif ol_match:
            _flush_paragraph()
            indent_str, num_str, punct, _content = ol_match.groups()
            indent_len = len(indent_str.expandtabs(4))
            num = int(num_str)

            # Clear deeper nested ordered lists when moving back out
            ol_expected = {k: v for k, v in ol_expected.items() if k <= indent_len}

            if indent_len > 0 and indent_len % 2 != 0:
                issues.append(
                    Issue(
                        code="MD_MALFORMED_LIST",
                        category=Category.MARKDOWN,
                        severity=Severity.WARNING,
                        message=f"Irregular list indentation ({indent_len} spaces).",
                        line=line_no,
                        column=1,
                        snippet=line,
                        explanation=(
                            "Nested list items should use consistent multiples of 2 (or 4) spaces."
                        ),
                        suggestion=f"Indent using {((indent_len + 1) // 2) * 2} spaces.",
                    )
                )

            if indent_len in ol_expected:
                expected = ol_expected[indent_len]
                # Allow both sequential (1, 2, 3) and all-ones (1, 1, 1) styles
                if num != expected and num != 1:
                    issues.append(
                        Issue(
                            code="MD_MALFORMED_LIST",
                            category=Category.MARKDOWN,
                            severity=Severity.WARNING,
                            message=(
                                f"Ordered list numbering jump: found {num}{punct}, "
                                f"expected {expected}{punct}."
                            ),
                            line=line_no,
                            column=len(indent_str) + 1,
                            snippet=line,
                            explanation=(
                                "Skipped or out-of-order list numbers can confuse readers "
                                "editing raw Markdown."
                            ),
                            suggestion=f"Change '{num}{punct}' to '{expected}{punct}'.",
                        )
                    )
                ol_expected[indent_len] = num + 1
            else:
                ol_expected[indent_len] = num + 1
        elif not h_valid:
            # Plain paragraph / continuation line
            if not line.startswith((" ", "\t")):
                ol_expected.clear()
            para_lines.append((line_no, line))

        # Mask inline code and escapes for emphasis / link checks
        masked = _strip_escaped_and_inline_code(line)

        # Broken links: empty URL like [text]() or ![alt]()
        for m in _EMPTY_LINK_RE.finditer(masked):
            issues.append(
                Issue(
                    code="MD_BROKEN_LINK",
                    category=Category.MARKDOWN,
                    severity=Severity.ERROR,
                    message="Link or image has an empty URL.",
                    line=line_no,
                    column=m.start() + 1,
                    snippet=line,
                    explanation="A Markdown link or image with '()' points to no destination.",
                    suggestion="Provide a valid URL or path inside the parentheses.",
                )
            )

        # Broken links: unmatched square brackets on line
        bracket_depth = 0
        first_open_col: int | None = None
        for col_idx, ch in enumerate(masked):
            if ch == "[":
                if bracket_depth == 0:
                    first_open_col = col_idx + 1
                bracket_depth += 1
            elif ch == "]":
                bracket_depth -= 1
                if bracket_depth < 0:
                    issues.append(
                        Issue(
                            code="MD_BROKEN_LINK",
                            category=Category.MARKDOWN,
                            severity=Severity.ERROR,
                            message="Unmatched closing bracket ']'.",
                            line=line_no,
                            column=col_idx + 1,
                            snippet=line,
                            explanation="A closing ']' appears without a matching opening '['.",
                            suggestion="Add the missing '[' or escape the bracket as '\\]'.",
                        )
                    )
                    bracket_depth = 0
        if bracket_depth > 0:
            issues.append(
                Issue(
                    code="MD_BROKEN_LINK",
                    category=Category.MARKDOWN,
                    severity=Severity.ERROR,
                    message="Unmatched opening bracket '['.",
                    line=line_no,
                    column=first_open_col,
                    snippet=line,
                    explanation="An opening '[' appears without a matching closing ']'.",
                    suggestion="Add the missing ']' or escape the bracket as '\\['.",
                )
            )

        # Emphasis consistency: bold (** vs __)
        for m in _BOLD_AST_RE.finditer(masked):
            if primary_bold_style is None:
                primary_bold_style = "**"
            elif primary_bold_style != "**":
                issues.append(
                    Issue(
                        code="MD_INCONSISTENT_EMPHASIS",
                        category=Category.MARKDOWN,
                        severity=Severity.WARNING,
                        message=(
                            "Inconsistent bold emphasis marker '**' "
                            f"(document uses '{primary_bold_style}')."
                        ),
                        line=line_no,
                        column=m.start() + 1,
                        snippet=line,
                        explanation="Mixing '**bold**' and '__bold__' reduces formatting consistency.",
                        suggestion=f"Use '{primary_bold_style}' consistently for bold text.",
                    )
                )

        for m in _BOLD_UND_RE.finditer(masked):
            if primary_bold_style is None:
                primary_bold_style = "__"
            elif primary_bold_style != "__":
                issues.append(
                    Issue(
                        code="MD_INCONSISTENT_EMPHASIS",
                        category=Category.MARKDOWN,
                        severity=Severity.WARNING,
                        message=(
                            "Inconsistent bold emphasis marker '__' "
                            f"(document uses '{primary_bold_style}')."
                        ),
                        line=line_no,
                        column=m.start() + 1,
                        snippet=line,
                        explanation="Mixing '**bold**' and '__bold__' reduces formatting consistency.",
                        suggestion=f"Use '{primary_bold_style}' consistently for bold text.",
                    )
                )

        # Emphasis consistency: italic (* vs _), blanking bold spans first to avoid double hits
        no_bold = _BOLD_AST_RE.sub(lambda mm: " " * len(mm.group(0)), masked)
        no_bold = _BOLD_UND_RE.sub(lambda mm: " " * len(mm.group(0)), no_bold)

        for m in _ITAL_AST_RE.finditer(no_bold):
            if primary_italic_style is None:
                primary_italic_style = "*"
            elif primary_italic_style != "*":
                issues.append(
                    Issue(
                        code="MD_INCONSISTENT_EMPHASIS",
                        category=Category.MARKDOWN,
                        severity=Severity.WARNING,
                        message=(
                            "Inconsistent italic emphasis marker '*' "
                            f"(document uses '{primary_italic_style}')."
                        ),
                        line=line_no,
                        column=m.start() + 1,
                        snippet=line,
                        explanation="Mixing '*italic*' and '_italic_' reduces formatting consistency.",
                        suggestion=f"Use '{primary_italic_style}' consistently for italic text.",
                    )
                )

        for m in _ITAL_UND_RE.finditer(no_bold):
            if primary_italic_style is None:
                primary_italic_style = "_"
            elif primary_italic_style != "_":
                issues.append(
                    Issue(
                        code="MD_INCONSISTENT_EMPHASIS",
                        category=Category.MARKDOWN,
                        severity=Severity.WARNING,
                        message=(
                            "Inconsistent italic emphasis marker '_' "
                            f"(document uses '{primary_italic_style}')."
                        ),
                        line=line_no,
                        column=m.start() + 1,
                        snippet=line,
                        explanation="Mixing '*italic*' and '_italic_' reduces formatting consistency.",
                        suggestion=f"Use '{primary_italic_style}' consistently for italic text.",
                    )
                )

    # Flush trailing paragraph for inline code checks
    _flush_paragraph()

    # Unclosed fenced code block at EOF
    if in_fence:
        issues.append(
            Issue(
                code="MD_UNCLOSED_CODE_FENCE",
                category=Category.MARKDOWN,
                severity=Severity.ERROR,
                message=(
                    f"Unclosed fenced code block opened with '{fence_char * fence_len}'."
                ),
                line=fence_start_line,
                column=fence_start_col,
                snippet=fence_start_snippet,
                explanation=(
                    "A fenced code block opened here was never closed before the end "
                    "of the document."
                ),
                suggestion=f"Add a closing '{fence_char * fence_len}' line after the code block.",
            )
        )

    metadata: dict[str, Any] = {
        "line_count": len(lines),
        "has_frontmatter": frontmatter_end >= 0,
        "file_path": file_path,
    }

    if use_markdownlint:
        lint_issues, lint_meta = _run_markdownlint(text, file_path)
        issues.extend(lint_issues)
        metadata.update(lint_meta)
    else:
        metadata["markdownlint_available"] = False
        metadata["markdownlint_skipped"] = True

    return ValidatorResult(
        validator="markdown",
        category=Category.MARKDOWN,
        issues=issues,
        metadata=metadata,
    )
