"""Mathematical notation and consistency validator for LaTeX and Markdown."""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass

from texsure.models import Category, DocFormat, Issue, Severity, ValidatorResult

VALIDATOR_NAME = "math_notation"

_MATH_ENVS: tuple[str, ...] = (
    "equation",
    "equation*",
    "align",
    "align*",
    "alignat",
    "alignat*",
    "gather",
    "gather*",
    "multline",
    "multline*",
    "flalign",
    "flalign*",
    "eqnarray",
    "eqnarray*",
    "displaymath",
    "math",
)

_VERBATIM_ENVS: frozenset[str] = frozenset(
    {"verbatim", "verbatim*", "lstlisting", "minted", "comment", "filecontents"}
)

_BARE_FUNCTIONS: tuple[str, ...] = (
    "sin",
    "cos",
    "tan",
    "log",
    "ln",
    "exp",
    "lim",
    "max",
    "min",
    "det",
    "sup",
    "inf",
    "arg",
    "dim",
    "ker",
    "rank",
)

_BARE_FUNC_RE = re.compile(
    r"(?<![\\A-Za-z])(" + "|".join(_BARE_FUNCTIONS) + r")(?![A-Za-z])"
)

# Pairs of equivalent/conflicting LaTeX symbols to check for consistency.
_SYMBOL_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("epsilon", "varepsilon", "epsilon glyph"),
    ("phi", "varphi", "phi glyph"),
    ("theta", "vartheta", "theta glyph"),
    ("leq", "le", "less-than-or-equal command"),
    ("geq", "ge", "greater-than-or-equal command"),
    ("neq", "ne", "not-equal command"),
    ("cdot", "times", "multiplication operator"),
)

# Ordered longest-first so <=> is matched before <= and =>.
_ASCII_OP_PATTERNS: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"<=>"), "<=>", r"\Leftrightarrow"),
    (re.compile(r"<="), "<=", r"\leq"),
    (re.compile(r">="), ">=", r"\geq"),
    (re.compile(r"!="), "!=", r"\neq"),
    (re.compile(r"=>"), "=>", r"\Rightarrow"),
    (re.compile(r"(?<!<)->"), "->", r"\to"),
    (re.compile(r"\.\.\."), "...", r"\dots (or \cdots)"),
)

_UNBRACED_MULTI_SCRIPT_RE = re.compile(r"(?<!\\)([_^])([A-Za-z0-9]{2,})")

_EMPTY_SCRIPT_RE = re.compile(
    r"(?<!\\)([_^])(?:\s*\{\s*\}|(?=\s|$|[+\-*/=<>),.;:\]^_]))"
)

_DOUBLE_PIPE_RE = re.compile(r"(?<!\\)\|\|")

_LEFT_RIGHT_RE = re.compile(r"\\(left|right)(?![A-Za-z])")

_VECTOR_ARROW_RE = re.compile(r"\\vec(?![A-Za-z])\s*\{")
_VECTOR_BOLD_RE = re.compile(r"\\(?:mathbf|boldsymbol|bm)(?![A-Za-z])\s*\{")

_UPRIGHT_DIFF_RE = re.compile(
    r"(?:\\(?:mathrm|operatorname)\s*\{\s*d\s*\}\s*(?:[A-Za-z]|\\[A-Za-z]+)|\\dd(?![A-Za-z]))"
)
_ITALIC_DIFF_RE = re.compile(
    r"(?:(?<=[{/\s])|(?<=\\,)|(?<=\\!)|(?<=\\;)|(?<=\\quad)|(?<=\\ ))(?<!\\)d(?=[xyztuvwsrpq](?![A-Za-z])|\\[A-Za-z]+)"
)

_MASK_TEXT_CMDS = (
    "text",
    "textbf",
    "textit",
    "textrm",
    "textsf",
    "texttt",
    "textsc",
    "operatorname",
    "mathrm",
    "mbox",
    "hbox",
    "label",
    "ref",
    "eqref",
    "cite",
    "tag",
    "url",
    "href",
)

_MASK_TEXT_CMD_RE = re.compile(
    r"\\(?:" + "|".join(_MASK_TEXT_CMDS) + r")\*?\s*\{"
)

_ENV_HEADER_RE = re.compile(r"\\(?:begin|end)\s*\{[^}]*\}")
_STARRED_CMD_RE = re.compile(r"\\[A-Za-z]+\*")


@dataclass(frozen=True)
class MathSpan:
    """A single math span extracted from a document."""

    content: str
    content_start: int
    kind: str  # "inline", "display", "env"


def _build_line_offsets(text: str) -> list[int]:
    """Return 0-based character offsets for the start of each line."""
    offsets = [0]
    for idx, ch in enumerate(text):
        if ch == "\n":
            offsets.append(idx + 1)
    return offsets


def _offset_to_line_col(offsets: list[int], pos: int) -> tuple[int, int]:
    """Convert a 0-based character offset to 1-based (line, column)."""
    line_idx = bisect.bisect_right(offsets, pos) - 1
    return line_idx + 1, pos - offsets[line_idx] + 1


def _get_line_snippet(text: str, offsets: list[int], line: int) -> str:
    """Return the trimmed text of a 1-based line number."""
    idx = line - 1
    if idx < 0 or idx >= len(offsets):
        return ""
    start = offsets[idx]
    end = offsets[idx + 1] - 1 if idx + 1 < len(offsets) else len(text)
    if end > start and text[end - 1] == "\r":
        end -= 1
    return text[start:end].strip()


def _is_escaped(text: str, pos: int) -> bool:
    """Return True if the character at pos is preceded by an odd number of backslashes."""
    backslashes = 0
    i = pos - 1
    while i >= 0 and text[i] == "\\":
        backslashes += 1
        i -= 1
    return (backslashes % 2) == 1


def _resolve_doc_format(
    text: str, doc_format: DocFormat, file_path: str | None
) -> DocFormat:
    """Resolve DocFormat.AUTO using file extension and content heuristics."""
    if doc_format != DocFormat.AUTO:
        return doc_format
    if file_path:
        lower = file_path.lower()
        if lower.endswith((".tex", ".sty", ".cls", ".ltx", ".bib")):
            return DocFormat.LATEX
        if lower.endswith((".md", ".markdown", ".mdx", ".rmd")):
            return DocFormat.MARKDOWN
    latex_markers = (
        "\\documentclass",
        "\\begin{document}",
        "\\begin{equation",
        "\\begin{align",
        "\\section{",
        "\\usepackage",
    )
    if any(marker in text for marker in latex_markers):
        return DocFormat.LATEX
    return DocFormat.MARKDOWN


def _mask_non_math_regions(text: str, doc_format: DocFormat) -> str:
    """Replace comments, verbatim blocks, and code blocks with spaces (preserving offsets)."""
    chars = list(text)
    n = len(text)

    def blank_range(start: int, end: int) -> None:
        for k in range(start, min(end, n)):
            if chars[k] != "\n":
                chars[k] = " "

    if doc_format == DocFormat.MARKDOWN:
        i = 0
        # Skip YAML frontmatter at start of file.
        if text.startswith("---\n") or text.startswith("---\r\n"):
            close_idx = text.find("\n---", 3)
            if close_idx != -1:
                line_end = text.find("\n", close_idx + 4)
                end_pos = n if line_end == -1 else line_end + 1
                blank_range(0, end_pos)
                i = end_pos

        in_fence = False
        fence_char = ""
        fence_len = 0
        while i < n:
            line_end = text.find("\n", i)
            if line_end == -1:
                line_end = n
            line = text[i:line_end]
            stripped = line.lstrip(" ")
            indent = len(line) - len(stripped)

            if not in_fence:
                if indent <= 3 and (
                    stripped.startswith("```") or stripped.startswith("~~~")
                ):
                    ch = stripped[0]
                    count = 0
                    while count < len(stripped) and stripped[count] == ch:
                        count += 1
                    if count >= 3:
                        in_fence = True
                        fence_char = ch
                        fence_len = count
                        blank_range(i, line_end)
                        i = line_end + 1
                        continue
            else:
                blank_range(i, line_end)
                if indent <= 3 and stripped.startswith(fence_char * fence_len):
                    rest = stripped.lstrip(fence_char).strip()
                    if not rest:
                        in_fence = False
                i = line_end + 1
                continue

            i = line_end + 1

        # Blank inline code spans `...` (only in already-unmasked regions).
        i = 0
        while i < n:
            if chars[i] == "`" and not _is_escaped("".join(chars), i):
                tick_len = 1
                while i + tick_len < n and chars[i + tick_len] == "`":
                    tick_len += 1
                close_re = re.compile(r"(?<!`)" + "`" * tick_len + r"(?!`)")
                m = close_re.search(text, i + tick_len)
                if m:
                    # Only blank if no blank line inside inline code span.
                    if "\n\n" not in text[i : m.end()]:
                        blank_range(i, m.end())
                        i = m.end()
                        continue
                i += tick_len
            else:
                i += 1
    else:
        # LaTeX: blank verbatim environments, \verb, and % comments.
        env_pattern = re.compile(
            r"\\begin\{("
            + "|".join(re.escape(e) for e in _VERBATIM_ENVS)
            + r")\}"
        )
        i = 0
        while i < n:
            m = env_pattern.search(text, i)
            if not m:
                break
            env_name = m.group(1)
            end_tag = f"\\end{{{env_name}}}"
            end_idx = text.find(end_tag, m.end())
            if end_idx == -1:
                blank_range(m.start(), n)
                break
            blank_range(m.start(), end_idx + len(end_tag))
            i = end_idx + len(end_tag)

        # Blank \verb<delim>...<delim>
        verb_re = re.compile(r"\\verb\*?([^\sA-Za-z])")
        for m in verb_re.finditer(text):
            if chars[m.start()] == " ":
                continue
            delim = m.group(1)
            end_idx = text.find(delim, m.end())
            if end_idx != -1:
                blank_range(m.start(), end_idx + 1)

        # Blank unescaped % comments to end of line.
        i = 0
        while i < n:
            if chars[i] == "%" and not _is_escaped(text, i):
                line_end = text.find("\n", i)
                if line_end == -1:
                    line_end = n
                blank_range(i, line_end)
                i = line_end + 1
            else:
                i += 1

    return "".join(chars)


def _extract_math_spans(masked_text: str) -> list[MathSpan]:
    """Extract math spans from masked text in document order without overlapping."""
    spans: list[MathSpan] = []
    n = len(masked_text)
    env_names_re = re.compile(
        r"\\begin\{(" + "|".join(re.escape(e) for e in _MATH_ENVS) + r")\}"
    )

    i = 0
    while i < n:
        ch = masked_text[i]

        # Check \begin{math_env} ... \end{math_env}
        if ch == "\\":
            if masked_text.startswith("\\begin{", i) and not _is_escaped(masked_text, i):
                m = env_names_re.match(masked_text, i)
                if m:
                    env_name = m.group(1)
                    end_tag = f"\\end{{{env_name}}}"
                    end_idx = masked_text.find(end_tag, m.end())
                    if end_idx != -1:
                        spans.append(
                            MathSpan(
                                content=masked_text[m.end() : end_idx],
                                content_start=m.end(),
                                kind="env",
                            )
                        )
                        i = end_idx + len(end_tag)
                        continue
            # Check \[ ... \]
            if masked_text.startswith("\\[", i) and not _is_escaped(masked_text, i):
                end_idx = _find_unescaped(masked_text, "\\]", i + 2)
                if end_idx != -1:
                    spans.append(
                        MathSpan(
                            content=masked_text[i + 2 : end_idx],
                            content_start=i + 2,
                            kind="display",
                        )
                    )
                    i = end_idx + 2
                    continue
            # Check \( ... \)
            if masked_text.startswith("\\(", i) and not _is_escaped(masked_text, i):
                end_idx = _find_unescaped(masked_text, "\\)", i + 2)
                if end_idx != -1:
                    spans.append(
                        MathSpan(
                            content=masked_text[i + 2 : end_idx],
                            content_start=i + 2,
                            kind="inline",
                        )
                    )
                    i = end_idx + 2
                    continue
            i += 1
            continue

        # Check $$ ... $$
        if ch == "$" and i + 1 < n and masked_text[i + 1] == "$" and not _is_escaped(masked_text, i):
            end_idx = _find_unescaped(masked_text, "$$", i + 2)
            if end_idx != -1:
                spans.append(
                    MathSpan(
                        content=masked_text[i + 2 : end_idx],
                        content_start=i + 2,
                        kind="display",
                    )
                )
                i = end_idx + 2
                continue
            i += 2
            continue

        # Check $ ... $
        if ch == "$" and not _is_escaped(masked_text, i):
            end_idx = _find_closing_single_dollar(masked_text, i + 1)
            if end_idx != -1:
                spans.append(
                    MathSpan(
                        content=masked_text[i + 1 : end_idx],
                        content_start=i + 1,
                        kind="inline",
                    )
                )
                i = end_idx + 1
                continue
            i += 1
            continue

        i += 1

    return spans


def _find_unescaped(text: str, token: str, start: int) -> int:
    """Find the first unescaped occurrence of token at or after start."""
    pos = start
    while True:
        idx = text.find(token, pos)
        if idx == -1:
            return -1
        if not _is_escaped(text, idx):
            return idx
        pos = idx + 1


def _find_closing_single_dollar(text: str, start: int) -> int:
    """Find closing single '$' without crossing blank lines."""
    n = len(text)
    i = start
    while i < n:
        if text[i] == "\n" and i + 1 < n and text[i + 1] == "\n":
            return -1
        if text[i] == "$" and not _is_escaped(text, i):
            if i + 1 < n and text[i + 1] == "$":
                return -1
            return i
        i += 1
    return -1


def _mask_text_commands(content: str, *, include_mathrm: bool = True) -> str:
    """Replace contents of \\text{...}, \\operatorname{...}, etc. with spaces."""
    chars = list(content)
    n = len(content)

    def blank_range(start: int, end: int) -> None:
        for k in range(start, min(end, n)):
            if chars[k] != "\n":
                chars[k] = " "

    cmds = _MASK_TEXT_CMDS if include_mathrm else tuple(c for c in _MASK_TEXT_CMDS if c != "mathrm")
    pattern = re.compile(r"\\(?:" + "|".join(cmds) + r")\*?\s*\{")

    i = 0
    while i < n:
        m = pattern.search(content, i)
        if not m:
            break
        if _is_escaped(content, m.start()):
            i = m.end()
            continue
        depth = 1
        j = m.end()
        while j < n and depth > 0:
            if content[j] == "{" and not _is_escaped(content, j):
                depth += 1
            elif content[j] == "}" and not _is_escaped(content, j):
                depth -= 1
            j += 1
        blank_range(m.start(), j)
        i = j

    # Also mask \begin{...} and \end{...} headers inside math envs.
    for m in _ENV_HEADER_RE.finditer(content):
        blank_range(m.start(), m.end())

    return "".join(chars)


def _check_span(
    span: MathSpan,
    masked_span: str,
    full_text: str,
    offsets: list[int],
    issues: list[Issue],
) -> None:
    """Run per-span math notation checks."""

    def add_issue(
        code: str,
        severity: Severity,
        message: str,
        local_pos: int,
        explanation: str,
        suggestion: str,
    ) -> None:
        abs_pos = span.content_start + local_pos
        line, col = _offset_to_line_col(offsets, abs_pos)
        snippet = _get_line_snippet(full_text, offsets, line)
        issues.append(
            Issue(
                code=code,
                category=Category.MATH_NOTATION,
                severity=severity,
                message=message,
                line=line,
                column=col,
                snippet=snippet,
                explanation=explanation,
                suggestion=suggestion,
                source=VALIDATOR_NAME,
            )
        )

    # 1. Bare function names without backslash.
    for m in _BARE_FUNC_RE.finditer(masked_span):
        fn = m.group(1)
        add_issue(
            code="MATH_BARE_FUNCTION",
            severity=Severity.WARNING,
            message=f"Bare function name '{fn}' in math mode without backslash.",
            local_pos=m.start(1),
            explanation=(
                f"Without a leading backslash, LaTeX renders '{fn}' as a product of "
                f"italic variables instead of the upright operator '\\{fn}'."
            ),
            suggestion=f"Replace '{fn}' with '\\{fn}'.",
        )

    # 2. Plain ASCII operators in math mode.
    occupied: list[tuple[int, int]] = []
    for pat, op, latex_cmd in _ASCII_OP_PATTERNS:
        for m in pat.finditer(masked_span):
            s, e = m.start(), m.end()
            if any(not (e <= os or s >= oe) for os, oe in occupied):
                continue
            occupied.append((s, e))
            add_issue(
                code="MATH_ASCII_OPERATOR",
                severity=Severity.WARNING,
                message=f"Plain ASCII operator '{op}' used in math mode.",
                local_pos=s,
                explanation=(
                    f"Using ASCII '{op}' inside math mode produces incorrect spacing "
                    f"and glyphs compared to the proper LaTeX command '{latex_cmd}'."
                ),
                suggestion=f"Replace '{op}' with '{latex_cmd}'.",
            )

    # 3. Multi-character subscripts/superscripts without braces.
    for m in _UNBRACED_MULTI_SCRIPT_RE.finditer(masked_span):
        script_op, token = m.group(1), m.group(2)
        add_issue(
            code="MATH_UNBRACED_MULTI_SCRIPT",
            severity=Severity.WARNING,
            message=f"Multi-character script '{script_op}{token}' is missing braces.",
            local_pos=m.start(),
            explanation=(
                f"LaTeX only applies '{script_op}' to the single following character, "
                f"so '{script_op}{token}' renders as '{script_op}{token[0]}' followed by "
                f"'{token[1:]}'."
            ),
            suggestion=f"Wrap the script in braces: '{script_op}{{{token}}}'.",
        )

    # 4. Empty or dangling ^ / _.
    for m in _EMPTY_SCRIPT_RE.finditer(masked_span):
        script_op = m.group(1)
        raw = m.group(0)
        add_issue(
            code="MATH_EMPTY_SCRIPT",
            severity=Severity.ERROR,
            message=f"Empty or dangling script operator '{raw.strip()}'.",
            local_pos=m.start(),
            explanation=(
                f"A '{script_op}' operator followed by an empty group, whitespace, "
                "or another operator causes missing-operand errors or unintended rendering."
            ),
            suggestion=f"Provide a valid operand in braces after '{script_op}' or remove it.",
        )

    # 5. Literal '*' for multiplication.
    starred_spans = {m.end() - 1 for m in _STARRED_CMD_RE.finditer(masked_span)}
    for idx, ch in enumerate(masked_span):
        if ch != "*" or idx in starred_spans:
            continue
        if _is_escaped(masked_span, idx):
            continue
        # Skip superscript/subscript star: x^*, x^*, x^{*}, A_*
        prev_idx = idx - 1
        while prev_idx >= 0 and masked_span[prev_idx] in " \t":
            prev_idx -= 1
        if prev_idx >= 0 and masked_span[prev_idx] in "^_":
            continue
        if prev_idx >= 0 and masked_span[prev_idx] == "{":
            brace_prev = prev_idx - 1
            while brace_prev >= 0 and masked_span[brace_prev] in " \t":
                brace_prev -= 1
            if brace_prev >= 0 and masked_span[brace_prev] in "^_":
                continue
        add_issue(
            code="MATH_ASTERISK_MULTIPLY",
            severity=Severity.WARNING,
            message="Literal '*' used for multiplication in math mode.",
            local_pos=idx,
            explanation=(
                "In mathematical typesetting, '*' renders as a raised asterisk rather "
                "than a proper multiplication symbol."
            ),
            suggestion="Use '\\cdot' or '\\times' (or omit it for implicit multiplication).",
        )

    # 6. Double pipe || instead of \|.
    for m in _DOUBLE_PIPE_RE.finditer(masked_span):
        add_issue(
            code="MATH_DOUBLE_PIPE_NORM",
            severity=Severity.WARNING,
            message="Double vertical bars '||' used instead of norm delimiter '\\|'.",
            local_pos=m.start(),
            explanation=(
                "Typing '||' in math mode produces two loosely spaced bars instead "
                "of a proper norm delimiter."
            ),
            suggestion="Use '\\|' (or '\\lVert' and '\\rVert' for norms).",
        )

    # 7. Unbalanced \left / \right within this math span.
    balance = 0
    last_left_pos: int | None = None
    for m in _LEFT_RIGHT_RE.finditer(masked_span):
        kind = m.group(1)
        if kind == "left":
            balance += 1
            last_left_pos = m.start()
        else:
            balance -= 1
            if balance < 0:
                add_issue(
                    code="MATH_UNBALANCED_LEFT_RIGHT",
                    severity=Severity.ERROR,
                    message="Unmatched '\\right' delimiter without preceding '\\left'.",
                    local_pos=m.start(),
                    explanation=(
                        "Every '\\right' delimiter inside a math expression must be paired "
                        "with a matching '\\left' delimiter in the same expression."
                    ),
                    suggestion="Add a matching '\\left' delimiter or remove '\\right'.",
                )
                balance = 0
    if balance > 0 and last_left_pos is not None:
        add_issue(
            code="MATH_UNBALANCED_LEFT_RIGHT",
            severity=Severity.ERROR,
            message=f"Unclosed '\\left' delimiter ({balance} missing '\\right').",
            local_pos=last_left_pos,
            explanation=(
                "Every '\\left' delimiter inside a math expression must be paired "
                "with a matching '\\right' delimiter in the same expression."
            ),
            suggestion="Add a matching '\\right' delimiter (use '\\right.' for an invisible close).",
        )


def _check_document_consistency(
    spans: list[MathSpan],
    masked_spans: list[str],
    raw_no_text_spans: list[str],
    full_text: str,
    offsets: list[int],
    issues: list[Issue],
) -> None:
    """Run cross-document mathematical notation consistency checks."""

    def add_consistency_issue(
        code: str,
        message: str,
        abs_pos: int,
        explanation: str,
        suggestion: str,
    ) -> None:
        line, col = _offset_to_line_col(offsets, abs_pos)
        snippet = _get_line_snippet(full_text, offsets, line)
        issues.append(
            Issue(
                code=code,
                category=Category.MATH_NOTATION,
                severity=Severity.WARNING,
                message=message,
                line=line,
                column=col,
                snippet=snippet,
                explanation=explanation,
                suggestion=suggestion,
                source=VALIDATOR_NAME,
            )
        )

    # 1. Inconsistent symbol pairs.
    for sym_a, sym_b, label in _SYMBOL_PAIRS:
        re_a = re.compile(rf"\\{sym_a}(?![A-Za-z])")
        re_b = re.compile(rf"\\{sym_b}(?![A-Za-z])")
        hits_a: list[int] = []
        hits_b: list[int] = []
        for span, mtext in zip(spans, masked_spans):
            hits_a.extend(span.content_start + m.start() for m in re_a.finditer(mtext))
            hits_b.extend(span.content_start + m.start() for m in re_b.finditer(mtext))
        if hits_a and hits_b:
            if len(hits_a) >= len(hits_b):
                preferred, minority, minor_hits = sym_a, sym_b, hits_b
            else:
                preferred, minority, minor_hits = sym_b, sym_a, hits_a
            add_consistency_issue(
                code="MATH_INCONSISTENT_SYMBOL",
                message=f"Inconsistent {label}: mixes '\\{sym_a}' and '\\{sym_b}'.",
                abs_pos=minor_hits[0],
                explanation=(
                    f"The document uses '\\{sym_a}' ({len(hits_a)}x) and '\\{sym_b}' "
                    f"({len(hits_b)}x) for the same notation."
                ),
                suggestion=f"Standardize on '\\{preferred}' instead of '\\{minority}'.",
            )

    # 2. Inconsistent vector style (\vec vs \mathbf/\boldsymbol/\bm).
    arrow_hits: list[int] = []
    bold_hits: list[int] = []
    for span, mtext in zip(spans, masked_spans):
        arrow_hits.extend(span.content_start + m.start() for m in _VECTOR_ARROW_RE.finditer(mtext))
        bold_hits.extend(span.content_start + m.start() for m in _VECTOR_BOLD_RE.finditer(mtext))
    if arrow_hits and bold_hits:
        minor_hits = bold_hits if len(arrow_hits) >= len(bold_hits) else arrow_hits
        add_consistency_issue(
            code="MATH_INCONSISTENT_VECTOR_STYLE",
            message="Inconsistent vector notation: mixes arrow ('\\vec') and bold ('\\mathbf'/'\\boldsymbol').",
            abs_pos=minor_hits[0],
            explanation=(
                f"The document mixes '\\vec{{...}}' ({len(arrow_hits)}x) with bold vector "
                f"commands ({len(bold_hits)}x)."
            ),
            suggestion="Choose a single vector notation style throughout the document.",
        )

    # 3. Inconsistent differential style (\mathrm{d}x vs italic dx).
    upright_hits: list[int] = []
    italic_hits: list[int] = []
    for span, raw_mtext in zip(spans, raw_no_text_spans):
        upright_hits.extend(
            span.content_start + m.start() for m in _UPRIGHT_DIFF_RE.finditer(raw_mtext)
        )
        # Mask out \mathrm{d} matches before looking for italic differentials.
        temp = _UPRIGHT_DIFF_RE.sub(lambda m: " " * len(m.group(0)), raw_mtext)
        italic_hits.extend(
            span.content_start + m.start() for m in _ITALIC_DIFF_RE.finditer(temp)
        )
    if upright_hits and italic_hits:
        if len(upright_hits) >= len(italic_hits):
            minor_hits = italic_hits
            suggestion = "Use upright '\\mathrm{d}' consistently for differentials."
        else:
            minor_hits = upright_hits
            suggestion = "Use italic 'd' consistently for differentials (or switch all to '\\mathrm{d}')."
        add_consistency_issue(
            code="MATH_INCONSISTENT_DIFFERENTIAL",
            message="Inconsistent differential notation: mixes upright '\\mathrm{d}' and italic 'd'.",
            abs_pos=minor_hits[0],
            explanation=(
                f"The document uses upright differential notation ({len(upright_hits)}x) "
                f"and italic differential notation ({len(italic_hits)}x)."
            ),
            suggestion=suggestion,
        )


def validate_math_notation(
    text: str,
    *,
    doc_format: DocFormat = DocFormat.AUTO,
    file_path: str | None = None,
) -> ValidatorResult:
    """Validate mathematical notation and consistency across LaTeX or Markdown text."""
    resolved_format = _resolve_doc_format(text, doc_format, file_path)
    offsets = _build_line_offsets(text)
    masked_doc = _mask_non_math_regions(text, resolved_format)
    spans = _extract_math_spans(masked_doc)

    masked_spans = [_mask_text_commands(s.content, include_mathrm=True) for s in spans]
    raw_no_text_spans = [_mask_text_commands(s.content, include_mathrm=False) for s in spans]

    issues: list[Issue] = []
    for span, mtext in zip(spans, masked_spans):
        _check_span(span, mtext, text, offsets, issues)

    _check_document_consistency(spans, masked_spans, raw_no_text_spans, text, offsets, issues)

    issues.sort(key=lambda i: (i.line or 0, i.column or 0, i.code))

    metadata = {
        "doc_format": resolved_format.value,
        "math_span_count": len(spans),
        "inline_span_count": sum(1 for s in spans if s.kind == "inline"),
        "display_span_count": sum(1 for s in spans if s.kind == "display"),
        "env_span_count": sum(1 for s in spans if s.kind == "env"),
    }
    if file_path is not None:
        metadata["file_path"] = file_path

    return ValidatorResult(
        validator=VALIDATOR_NAME,
        category=Category.MATH_NOTATION,
        issues=issues,
        metadata=metadata,
    )
