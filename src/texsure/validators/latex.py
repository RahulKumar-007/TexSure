"""LaTeX static and external-tool validator for TexSure."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Sequence

from texsure.models import Category, Issue, Severity, ValidatorResult

RAW_ENVIRONMENTS = frozenset(
    {
        "verbatim",
        "verbatim*",
        "lstlisting",
        "lstlisting*",
        "minted",
        "minted*",
        "comment",
    }
)

MATH_ENVIRONMENTS = frozenset(
    {
        "math",
        "displaymath",
        "equation",
        "equation*",
        "align",
        "align*",
        "alignat",
        "alignat*",
        "flalign",
        "flalign*",
        "gather",
        "gather*",
        "multline",
        "multline*",
        "eqnarray",
        "eqnarray*",
        "split",
        "cases",
        "dcases",
        "rcases",
        "matrix",
        "pmatrix",
        "bmatrix",
        "Bmatrix",
        "vmatrix",
        "Vmatrix",
        "smallmatrix",
        "aligned",
        "gathered",
        "subarray",
        "array",
    }
)

# Environments that reset/isolate text mode inside math (e.g. \text{...}).
FRAC_LIKE_COMMANDS = frozenset({"frac", "dfrac", "tfrac", "cfrac", "binom", "dbinom", "tbinom"})

_ENV_BEGIN_RE = re.compile(r"\\begin\s*\{([^}]*)\}")
_ENV_END_RE = re.compile(r"\\end\s*\{([^}]*)\}")
_COMMAND_RE = re.compile(r"\\([A-Za-z]+|.)")
_TECTONIC_ERR_RE = re.compile(
    r"error:\s*(?:(?P<file>[^:\n]+):(?P<line>\d+):(?:\d+:)?\s*)?(?P<msg>.+)",
    re.IGNORECASE,
)
_TEX_LINE_ERR_RE = re.compile(r"^l\.(?P<line>\d+)\s*(?P<snippet>.*)$", re.MULTILINE)
_PANDOC_POS_RE = re.compile(r"line\s+(?P<line>\d+)(?:,\s*column\s+(?P<col>\d+))?", re.IGNORECASE)


class _SourceIndex:
    """Fast 0-based offset to 1-based (line, column) lookup and snippet helper."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.lines = text.splitlines()
        self.line_starts: list[int] = [0]
        for idx, ch in enumerate(text):
            if ch == "\n":
                self.line_starts.append(idx + 1)

    def pos(self, offset: int) -> tuple[int, int]:
        if offset < 0:
            offset = 0
        line_idx = bisect_right(self.line_starts, offset) - 1
        col = offset - self.line_starts[line_idx] + 1
        return line_idx + 1, col

    def snippet(self, line: int) -> str | None:
        if 1 <= line <= len(self.lines):
            return self.lines[line - 1].rstrip()
        return None


@dataclass
class _OpenEnv:
    name: str
    offset: int
    brace_depth: int
    left_count: int = 0


@dataclass
class _MathState:
    delim: str  # "$", "$$", "\\(", "\\["
    offset: int
    content_start: int
    left_stack: list[int]


def _is_escaped(text: str, idx: int) -> bool:
    """Return True if the character at idx is preceded by an odd number of backslashes."""
    backslashes = 0
    j = idx - 1
    while j >= 0 and text[j] == "\\":
        backslashes += 1
        j -= 1
    return (backslashes % 2) == 1


def _blank_preserve_newlines(chars: list[str], start: int, end: int) -> None:
    for i in range(start, min(end, len(chars))):
        if chars[i] != "\n":
            chars[i] = " "


def _mask_non_latex_regions(text: str) -> str:
    """Replace comments, \\verb payloads, and verbatim-like env bodies with spaces.

    Preserves exact string length and all newline positions so offsets remain
    1:1 with the original source text.
    """
    n = len(text)
    chars = list(text)
    i = 0
    raw_env: str | None = None

    while i < n:
        ch = text[i]

        # Inside a raw/verbatim environment, mask everything until \end{raw_env}.
        if raw_env is not None:
            if ch == "\\" and text.startswith("\\end", i) and not _is_escaped(text, i):
                m = _ENV_END_RE.match(text, i)
                if m and m.group(1).strip() == raw_env:
                    # Leave \end{raw_env} unmasked so environment checks see it.
                    i = m.end()
                    raw_env = None
                    continue
            if ch != "\n":
                chars[i] = " "
            i += 1
            continue

        # Comment: unescaped '%' to end of line.
        if ch == "%" and not _is_escaped(text, i):
            line_end = text.find("\n", i)
            if line_end == -1:
                line_end = n
            _blank_preserve_newlines(chars, i, line_end)
            i = line_end + 1
            continue

        # Commands: check \verb and \begin{raw_env}.
        if ch == "\\" and not _is_escaped(text, i):
            if text.startswith("\\verb", i):
                after = i + 5
                # Ensure \verb is not a prefix of e.g. \verbatim.
                if after < n and text[after] == "*":
                    after += 1
                if after < n and not text[after].isalpha() and text[after] != "\n":
                    delim = text[after]
                    close = text.find(delim, after + 1)
                    newline_pos = text.find("\n", after + 1)
                    if close != -1 and (newline_pos == -1 or close < newline_pos):
                        _blank_preserve_newlines(chars, i, close + 1)
                        i = close + 1
                        continue
            m = _ENV_BEGIN_RE.match(text, i)
            if m:
                env_name = m.group(1).strip()
                if env_name in RAW_ENVIRONMENTS:
                    raw_env = env_name
                    # Leave \begin{raw_env} unmasked so environment checks see it.
                    i = m.end()
                    continue

        i += 1

    return "".join(chars)


def _skip_ws(text: str, i: int) -> int:
    n = len(text)
    while i < n and text[i] in " \t\r\n":
        i += 1
    return i


def _consume_group(text: str, start: int, open_ch: str, close_ch: str) -> int:
    """Given text[start] == open_ch, return index right after matching close_ch, or -1."""
    n = len(text)
    depth = 0
    i = start
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return -1


def _make_issue(
    src: _SourceIndex,
    *,
    code: str,
    severity: Severity,
    message: str,
    offset: int,
    explanation: str,
    suggestion: str,
    source: str = "texsure",
) -> Issue:
    line, col = src.pos(offset)
    return Issue(
        code=code,
        category=Category.LATEX,
        severity=severity,
        message=message,
        line=line,
        column=col,
        snippet=src.snippet(line),
        explanation=explanation,
        suggestion=suggestion,
        source=source,
    )


def _check_double_sub_super(
    masked: str,
    src: _SourceIndex,
    start: int,
    end: int,
    issues: list[Issue],
    seen_offsets: set[int],
) -> None:
    """Detect double subscripts (x_1_2) or double superscripts (x^a^b) in math span."""
    # Track pending script state at current brace level.
    has_sub = False
    has_sup = False
    i = start
    n = min(end, len(masked))

    while i < n:
        ch = masked[i]
        if ch in " \t\r\n":
            i += 1
            continue

        if ch == "\\":
            # Skip command token.
            m = _COMMAND_RE.match(masked, i)
            if not m:
                i += 1
                continue
            cmd = m.group(1)
            i = m.end()
            # Text-mode commands contain prose, not math scripts.
            if cmd in {"text", "textrm", "textbf", "textit", "mbox", "hbox", "operatorname"}:
                ws = _skip_ws(masked, i)
                if ws < n and masked[ws] == "{":
                    grp_end = _consume_group(masked, ws, "{", "}")
                    if grp_end != -1:
                        i = grp_end
                        has_sub = False
                        has_sup = False
                        continue
            # Operators like \sum, \int, \lim accept _ and ^; reset prior atom state.
            has_sub = False
            has_sup = False
            continue

        if ch == "{":
            grp_end = _consume_group(masked, i, "{", "}")
            if grp_end == -1:
                # Unclosed brace is reported by the brace checker.
                _check_double_sub_super(masked, src, i + 1, n, issues, seen_offsets)
                return
            # Recursively check inside the group independently.
            _check_double_sub_super(masked, src, i + 1, grp_end - 1, issues, seen_offsets)
            i = grp_end
            has_sub = False
            has_sup = False
            continue

        if ch == "_" or ch == "^":
            is_sub = ch == "_"
            if (is_sub and has_sub) or (not is_sub and has_sup):
                if i not in seen_offsets:
                    seen_offsets.add(i)
                    kind = "subscript" if is_sub else "superscript"
                    op = "_" if is_sub else "^"
                    issues.append(
                        _make_issue(
                            src,
                            code="LATEX_DOUBLE_SUB_SUPER",
                            severity=Severity.ERROR,
                            message=f"Double {kind} ('{op}') detected in math expression.",
                            offset=i,
                            explanation=(
                                f"TeX raises a 'Double {kind}' error when two '{op}' operators "
                                f"are applied to the same base token without grouping."
                            ),
                            suggestion=(
                                f"Group the expression with braces, e.g. x{op}{{a{op}b}} "
                                f"or {{x{op}a}}{op}b."
                            ),
                        )
                    )
            # Mark sub/sup as seen for this base atom.
            if is_sub:
                has_sub = True
            else:
                has_sup = True

            # Advance past the script argument.
            ws = _skip_ws(masked, i + 1)
            if ws >= n:
                return
            if masked[ws] == "{":
                grp_end = _consume_group(masked, ws, "{", "}")
                if grp_end == -1:
                    _check_double_sub_super(masked, src, ws + 1, n, issues, seen_offsets)
                    return
                # Check inside the script group independently.
                _check_double_sub_super(masked, src, ws + 1, grp_end - 1, issues, seen_offsets)
                i = grp_end
            elif masked[ws] == "\\":
                m = _COMMAND_RE.match(masked, ws)
                i = m.end() if m else ws + 1
            else:
                i = ws + 1
            continue

        if ch == "'":
            # Prime acts like a superscript on math atoms.
            i += 1
            continue

        # Any other character starts a new base atom.
        has_sub = False
        has_sup = False
        i += 1


def _check_malformed_command(
    masked: str,
    src: _SourceIndex,
    cmd: str,
    cmd_offset: int,
    after_offset: int,
    issues: list[Issue],
) -> None:
    n = len(masked)

    if cmd in FRAC_LIKE_COMMANDS:
        p1 = _skip_ws(masked, after_offset)
        if p1 >= n:
            issues.append(
                _make_issue(
                    src,
                    code="LATEX_MALFORMED_COMMAND",
                    severity=Severity.ERROR,
                    message=f"\\{cmd} is missing both required arguments.",
                    offset=cmd_offset,
                    explanation=f"\\{cmd} requires two arguments: \\{cmd}{{numerator}}{{denominator}}.",
                    suggestion=f"Provide both arguments, e.g. \\{cmd}{{a}}{{b}}.",
                )
            )
            return
        if masked[p1] == "{":
            end1 = _consume_group(masked, p1, "{", "}")
            if end1 == -1:
                issues.append(
                    _make_issue(
                        src,
                        code="LATEX_MALFORMED_COMMAND",
                        severity=Severity.ERROR,
                        message=f"\\{cmd} has an unclosed first argument '{{'.",
                        offset=cmd_offset,
                        explanation=f"The first braced argument to \\{cmd} is not closed with '}}'.",
                        suggestion=f"Close the first argument and provide the second: \\{cmd}{{a}}{{b}}.",
                    )
                )
                return
            p2 = _skip_ws(masked, end1)
            # Determine if a second argument is missing.
            missing_second = (
                p2 >= n
                or masked[p2] in "}$)&]"
                or (masked[p2] == "\\" and masked.startswith(("\\\\", "\\end", "\\right", "\\)", "\\]"), p2))
            )
            if missing_second:
                issues.append(
                    _make_issue(
                        src,
                        code="LATEX_MALFORMED_COMMAND",
                        severity=Severity.ERROR,
                        message=f"\\{cmd} is missing its second required argument.",
                        offset=cmd_offset,
                        explanation=f"\\{cmd} takes two arguments, but only one was provided.",
                        suggestion=f"Add the second braced argument, e.g. \\{cmd}{{a}}{{b}}.",
                    )
                )
        elif masked[p1] in "}$)&]":
            issues.append(
                _make_issue(
                    src,
                    code="LATEX_MALFORMED_COMMAND",
                    severity=Severity.ERROR,
                    message=f"\\{cmd} is missing its required arguments.",
                    offset=cmd_offset,
                    explanation=f"\\{cmd} requires two arguments: \\{cmd}{{a}}{{b}}.",
                    suggestion=f"Provide both arguments, e.g. \\{cmd}{{a}}{{b}}.",
                )
            )

    elif cmd == "sqrt":
        p = _skip_ws(masked, after_offset)
        if p < n and masked[p] == "[":
            opt_end = _consume_group(masked, p, "[", "]")
            if opt_end == -1:
                issues.append(
                    _make_issue(
                        src,
                        code="LATEX_MALFORMED_COMMAND",
                        severity=Severity.ERROR,
                        message="\\sqrt has an unclosed optional argument '['.",
                        offset=cmd_offset,
                        explanation="The optional root index bracket '[' in \\sqrt[...] is missing a closing ']'.",
                        suggestion="Close the optional argument, e.g. \\sqrt[n]{x}.",
                    )
                )
                return
            p = _skip_ws(masked, opt_end)
        if p >= n or masked[p] in "}$)&]":
            issues.append(
                _make_issue(
                    src,
                    code="LATEX_MALFORMED_COMMAND",
                    severity=Severity.ERROR,
                    message="\\sqrt is missing its required argument.",
                    offset=cmd_offset,
                    explanation="\\sqrt requires a radicand argument, e.g. \\sqrt{x}.",
                    suggestion="Provide a braced argument, e.g. \\sqrt{x}.",
                )
            )
        elif masked[p] == "{" and _consume_group(masked, p, "{", "}") == -1:
            issues.append(
                _make_issue(
                    src,
                    code="LATEX_MALFORMED_COMMAND",
                    severity=Severity.ERROR,
                    message="\\sqrt has an unclosed argument '{'.",
                    offset=cmd_offset,
                    explanation="The opening '{' of \\sqrt{ is never closed with '}'.",
                    suggestion="Add a matching '}' to close the \\sqrt argument.",
                )
            )


def _run_static_checks(text: str) -> list[Issue]:
    src = _SourceIndex(text)
    masked = _mask_non_latex_regions(text)
    n = len(masked)
    issues: list[Issue] = []

    brace_stack: list[int] = []
    env_stack: list[_OpenEnv] = []
    math_state: _MathState | None = None
    seen_double_sub_super: set[int] = set()

    # Track left/right for math environments that don't use $ / \( / \[.
    def _in_math_env() -> bool:
        return any(e.name in MATH_ENVIRONMENTS for e in env_stack)

    def _current_left_stack() -> list[int] | None:
        if math_state is not None:
            return math_state.left_stack
        return None

    _CLOSE_PAIR = {
        "$": "$",
        "$$": "$$",
        "\\(": "\\)",
        "\\[": "\\]",
    }

    def _close_math(close_delim: str, close_offset: int) -> None:
        nonlocal math_state
        assert math_state is not None
        open_delim = math_state.delim
        if open_delim != close_delim:
            actual_close = _CLOSE_PAIR.get(close_delim, close_delim)
            issues.append(
                _make_issue(
                    src,
                    code="LATEX_MISMATCHED_MATH_DELIM",
                    severity=Severity.ERROR,
                    message=f"Mismatched math delimiter: opened with '{open_delim}', closed with '{actual_close}'.",
                    offset=close_offset,
                    explanation=f"A math expression started with '{open_delim}' must be closed with '{_CLOSE_PAIR.get(open_delim, open_delim)}'.",
                    suggestion=_pair_suggestion(open_delim),
                )
            )
        else:
            inner = masked[math_state.content_start : close_offset]
            if not inner.strip():
                display_close = _CLOSE_PAIR.get(close_delim, close_delim)
                issues.append(
                    _make_issue(
                        src,
                        code="LATEX_EMPTY_MATH",
                        severity=Severity.WARNING,
                        message=f"Empty math expression '{open_delim}{display_close}'.",
                        offset=math_state.offset,
                        explanation="Empty math delimiters add unnecessary markup and can confuse renderers.",
                        suggestion="Remove the empty math delimiters or add a mathematical expression inside them.",
                    )
                )
            else:
                _check_double_sub_super(
                    masked,
                    src,
                    math_state.content_start,
                    close_offset,
                    issues,
                    seen_double_sub_super,
                )

        # Report any unclosed \left inside this math expression.
        for left_off in math_state.left_stack:
            issues.append(
                _make_issue(
                    src,
                    code="LATEX_UNBALANCED_LEFT_RIGHT",
                    severity=Severity.ERROR,
                    message="Unbalanced \\left delimiter without matching \\right.",
                    offset=left_off,
                    explanation="Every \\left command must be paired with a \\right command in the same math group.",
                    suggestion="Add a matching \\right delimiter (use \\right. for an invisible delimiter).",
                )
            )
        math_state = None

    def _pair_suggestion(delim: str) -> str:
        pairs = {
            "$": "Close inline math with '$'.",
            "$$": "Replace '$$ ... $$' with '\\[ ... \\]' or close with '$$'.",
            "\\(": "Close inline math with '\\)'.",
            "\\[": "Close display math with '\\]'.",
        }
        return pairs.get(delim, "Match the opening and closing math delimiters.")

    # Track the start offset of top-level math environments for double sub/super checks.
    math_env_starts: dict[int, int] = {}

    i = 0
    while i < n:
        ch = masked[i]

        # Backslash commands and escaped symbols.
        if ch == "\\":
            if i + 1 >= n:
                break
            nxt = masked[i + 1]

            # Escaped single non-letter character.
            if not nxt.isalpha():
                if nxt == "(":
                    if math_state is None:
                        math_state = _MathState("\\(", i, i + 2, [])
                    else:
                        issues.append(
                            _make_issue(
                                src,
                                code="LATEX_MISMATCHED_MATH_DELIM",
                                severity=Severity.ERROR,
                                message=f"Unexpected '\\(' inside active '{math_state.delim}' math mode.",
                                offset=i,
                                explanation="Math delimiters cannot be nested directly without closing the previous math expression.",
                                suggestion=_pair_suggestion(math_state.delim),
                            )
                        )
                    i += 2
                    continue

                if nxt == ")":
                    if math_state is None:
                        issues.append(
                            _make_issue(
                                src,
                                code="LATEX_UNCLOSED_MATH",
                                severity=Severity.ERROR,
                                message="Unexpected closing math delimiter '\\)' with no matching '\\('.",
                                offset=i,
                                explanation="A closing '\\)' appeared without a preceding opening '\\('.",
                                suggestion="Add a matching '\\(' before the expression or remove the stray '\\)'.",
                            )
                        )
                    else:
                        _close_math("\\(", i)
                    i += 2
                    continue

                if nxt == "[":
                    if math_state is None:
                        math_state = _MathState("\\[", i, i + 2, [])
                    else:
                        issues.append(
                            _make_issue(
                                src,
                                code="LATEX_MISMATCHED_MATH_DELIM",
                                severity=Severity.ERROR,
                                message=f"Unexpected '\\[' inside active '{math_state.delim}' math mode.",
                                offset=i,
                                explanation="Display math '\\[' cannot be opened inside an active math expression.",
                                suggestion=_pair_suggestion(math_state.delim),
                            )
                        )
                    i += 2
                    continue

                if nxt == "]":
                    if math_state is None:
                        issues.append(
                            _make_issue(
                                src,
                                code="LATEX_UNCLOSED_MATH",
                                severity=Severity.ERROR,
                                message="Unexpected closing math delimiter '\\]' with no matching '\\['.",
                                offset=i,
                                explanation="A closing '\\]' appeared without a preceding opening '\\['.",
                                suggestion="Add a matching '\\[' before the expression or remove the stray '\\]'.",
                            )
                        )
                    else:
                        _close_math("\\[", i)
                    i += 2
                    continue

                # Other escaped chars like \{, \}, \$, \%, \\, etc.
                i += 2
                continue

            # Alphabetic command name.
            m = _COMMAND_RE.match(masked, i)
            assert m is not None
            cmd = m.group(1)
            after = m.end()

            if cmd == "begin":
                p = _skip_ws(masked, after)
                if p >= n or masked[p] != "{":
                    issues.append(
                        _make_issue(
                            src,
                            code="LATEX_MALFORMED_COMMAND",
                            severity=Severity.ERROR,
                            message="\\begin is missing its environment name in braces.",
                            offset=i,
                            explanation="\\begin must be followed by '{environment_name}'.",
                            suggestion="Specify an environment name, e.g. \\begin{equation}.",
                        )
                    )
                    i = after
                    continue
                close_b = masked.find("}", p + 1)
                if close_b == -1:
                    issues.append(
                        _make_issue(
                            src,
                            code="LATEX_MALFORMED_COMMAND",
                            severity=Severity.ERROR,
                            message="\\begin has an unclosed environment name brace '{'.",
                            offset=i,
                            explanation="The environment name in \\begin{...} is missing a closing '}'.",
                            suggestion="Close the environment name with '}'.",
                        )
                    )
                    i = p + 1
                    continue
                env_name = masked[p + 1 : close_b].strip()
                if not env_name:
                    issues.append(
                        _make_issue(
                            src,
                            code="LATEX_MALFORMED_COMMAND",
                            severity=Severity.ERROR,
                            message="\\begin has an empty environment name.",
                            offset=i,
                            explanation="Environment names cannot be empty.",
                            suggestion="Provide a valid environment name, e.g. \\begin{itemize}.",
                        )
                    )
                else:
                    env = _OpenEnv(name=env_name, offset=i, brace_depth=len(brace_stack))
                    env_stack.append(env)
                    if env_name in MATH_ENVIRONMENTS and not any(
                        e.name in MATH_ENVIRONMENTS for e in env_stack[:-1]
                    ):
                        math_env_starts[len(env_stack) - 1] = close_b + 1
                i = close_b + 1
                continue

            if cmd == "end":
                p = _skip_ws(masked, after)
                if p >= n or masked[p] != "{":
                    issues.append(
                        _make_issue(
                            src,
                            code="LATEX_MALFORMED_COMMAND",
                            severity=Severity.ERROR,
                            message="\\end is missing its environment name in braces.",
                            offset=i,
                            explanation="\\end must be followed by '{environment_name}'.",
                            suggestion="Specify an environment name, e.g. \\end{equation}.",
                        )
                    )
                    i = after
                    continue
                close_b = masked.find("}", p + 1)
                if close_b == -1:
                    issues.append(
                        _make_issue(
                            src,
                            code="LATEX_MALFORMED_COMMAND",
                            severity=Severity.ERROR,
                            message="\\end has an unclosed environment name brace '{'.",
                            offset=i,
                            explanation="The environment name in \\end{...} is missing a closing '}'.",
                            suggestion="Close the environment name with '}'.",
                        )
                    )
                    i = p + 1
                    continue
                env_name = masked[p + 1 : close_b].strip()
                if not env_name:
                    issues.append(
                        _make_issue(
                            src,
                            code="LATEX_MALFORMED_COMMAND",
                            severity=Severity.ERROR,
                            message="\\end has an empty environment name.",
                            offset=i,
                            explanation="Environment names cannot be empty.",
                            suggestion="Provide a valid environment name matching an open \\begin{...}.",
                        )
                    )
                elif not env_stack:
                    issues.append(
                        _make_issue(
                            src,
                            code="LATEX_UNEXPECTED_END_ENV",
                            severity=Severity.ERROR,
                            message=f"Unexpected \\end{{{env_name}}} with no matching \\begin{{{env_name}}}.",
                            offset=i,
                            explanation=f"Found \\end{{{env_name}}}, but no environment is currently open.",
                            suggestion=f"Add a matching \\begin{{{env_name}}} or remove this \\end{{{env_name}}}.",
                        )
                    )
                elif env_stack[-1].name == env_name:
                    popped_idx = len(env_stack) - 1
                    popped = env_stack.pop()
                    if popped.left_count > 0:
                        issues.append(
                            _make_issue(
                                src,
                                code="LATEX_UNBALANCED_LEFT_RIGHT",
                                severity=Severity.ERROR,
                                message=f"Unbalanced \\left delimiter inside '{env_name}' environment.",
                                offset=popped.offset,
                                explanation=f"Found {popped.left_count} unclosed \\left delimiter(s) before \\end{{{env_name}}}.",
                                suggestion="Add matching \\right delimiter(s) (or \\right.) before ending the environment.",
                            )
                        )
                    if popped_idx in math_env_starts:
                        _check_double_sub_super(
                            masked,
                            src,
                            math_env_starts.pop(popped_idx),
                            i,
                            issues,
                            seen_double_sub_super,
                        )
                else:
                    # Check if matching env exists deeper in stack.
                    match_idx = None
                    for idx in range(len(env_stack) - 1, -1, -1):
                        if env_stack[idx].name == env_name:
                            match_idx = idx
                            break
                    if match_idx is not None:
                        # Close unclosed inner environments cleanly.
                        while len(env_stack) - 1 > match_idx:
                            unclosed_idx = len(env_stack) - 1
                            unclosed = env_stack.pop()
                            math_env_starts.pop(unclosed_idx, None)
                            issues.append(
                                _make_issue(
                                    src,
                                    code="LATEX_UNCLOSED_ENV",
                                    severity=Severity.ERROR,
                                    message=f"Environment '{unclosed.name}' was not closed before \\end{{{env_name}}}.",
                                    offset=unclosed.offset,
                                    explanation=f"\\begin{{{unclosed.name}}} remained open when \\end{{{env_name}}} was encountered.",
                                    suggestion=f"Add \\end{{{unclosed.name}}} before \\end{{{env_name}}}.",
                                )
                            )
                        popped_idx = len(env_stack) - 1
                        env_stack.pop()
                        if popped_idx in math_env_starts:
                            _check_double_sub_super(
                                masked,
                                src,
                                math_env_starts.pop(popped_idx),
                                i,
                                issues,
                                seen_double_sub_super,
                            )
                    else:
                        # Likely a typo in the closing environment name.
                        top = env_stack.pop()
                        math_env_starts.pop(len(env_stack), None)
                        issues.append(
                            _make_issue(
                                src,
                                code="LATEX_MISMATCHED_ENV",
                                severity=Severity.ERROR,
                                message=f"Mismatched environment: expected \\end{{{top.name}}}, found \\end{{{env_name}}}.",
                                offset=i,
                                explanation=f"The most recently opened environment is '{top.name}', which does not match '{env_name}'.",
                                suggestion=f"Change \\end{{{env_name}}} to \\end{{{top.name}}} (or update the matching \\begin).",
                            )
                        )
                i = close_b + 1
                continue

            if cmd == "left":
                ls = _current_left_stack()
                if ls is not None:
                    ls.append(i)
                elif env_stack:
                    env_stack[-1].left_count += 1
                else:
                    issues.append(
                        _make_issue(
                            src,
                            code="LATEX_UNBALANCED_LEFT_RIGHT",
                            severity=Severity.ERROR,
                            message="\\left used outside math mode or without matching \\right.",
                            offset=i,
                            explanation="\\left must appear inside a math expression and pair with \\right.",
                            suggestion="Ensure \\left is inside math mode and paired with \\right.",
                        )
                    )
                i = after
                continue

            if cmd == "right":
                ls = _current_left_stack()
                if ls is not None:
                    if ls:
                        ls.pop()
                    else:
                        issues.append(
                            _make_issue(
                                src,
                                code="LATEX_UNBALANCED_LEFT_RIGHT",
                                severity=Severity.ERROR,
                                message="Unbalanced \\right delimiter without matching \\left.",
                                offset=i,
                                explanation="Every \\right command must be preceded by a matching \\left command.",
                                suggestion="Add a matching \\left delimiter (use \\left. for an invisible delimiter).",
                            )
                        )
                elif env_stack and env_stack[-1].left_count > 0:
                    env_stack[-1].left_count -= 1
                else:
                    issues.append(
                        _make_issue(
                            src,
                            code="LATEX_UNBALANCED_LEFT_RIGHT",
                            severity=Severity.ERROR,
                            message="Unbalanced \\right delimiter without matching \\left.",
                            offset=i,
                            explanation="Every \\right command must be preceded by a matching \\left command.",
                            suggestion="Add a matching \\left delimiter (use \\left. for an invisible delimiter).",
                        )
                    )
                i = after
                continue

            if cmd in FRAC_LIKE_COMMANDS or cmd == "sqrt":
                _check_malformed_command(masked, src, cmd, i, after, issues)
                i = after
                continue

            i = after
            continue

        # Braces.
        if ch == "{":
            brace_stack.append(i)
            i += 1
            continue

        if ch == "}":
            if brace_stack:
                brace_stack.pop()
            else:
                issues.append(
                    _make_issue(
                        src,
                        code="LATEX_UNMATCHED_BRACE_CLOSE",
                        severity=Severity.ERROR,
                        message="Unmatched closing brace '}'.",
                        offset=i,
                        explanation="Found a '}' with no corresponding opening '{'.",
                        suggestion="Remove the extra '}' or add the missing opening '{'.",
                    )
                )
            i += 1
            continue

        # Math dollar delimiters: $ and $$.
        if ch == "$":
            is_double = i + 1 < n and masked[i + 1] == "$"
            delim = "$$" if is_double else "$"
            step = 2 if is_double else 1

            if math_state is None:
                math_state = _MathState(delim, i, i + step, [])
                if is_double:
                    issues.append(
                        _make_issue(
                            src,
                            code="LATEX_DEPRECATED_DISPLAY_MATH",
                            severity=Severity.WARNING,
                            message="Deprecated display math delimiter '$$' used.",
                            offset=i,
                            explanation="In LaTeX, '$$ ... $$' is plain-TeX syntax that can cause inconsistent vertical spacing and breaks some packages.",
                            suggestion="Replace '$$ ... $$' with '\\[ ... \\]' or an equation environment.",
                        )
                    )
            else:
                _close_math(delim, i)

            i += step
            continue

        i += 1

    # EOF: check unclosed math.
    if math_state is not None:
        issues.append(
            _make_issue(
                src,
                code="LATEX_UNCLOSED_MATH",
                severity=Severity.ERROR,
                message=f"Unclosed math delimiter '{math_state.delim}'.",
                offset=math_state.offset,
                explanation=f"Math mode opened with '{math_state.delim}' was never closed before the end of the document.",
                suggestion=_pair_suggestion(math_state.delim),
            )
        )
        for left_off in math_state.left_stack:
            issues.append(
                _make_issue(
                    src,
                    code="LATEX_UNBALANCED_LEFT_RIGHT",
                    severity=Severity.ERROR,
                    message="Unbalanced \\left delimiter without matching \\right.",
                    offset=left_off,
                    explanation="Every \\left command must be paired with a \\right command.",
                    suggestion="Add a matching \\right delimiter.",
                )
            )

    # EOF: check unclosed environments.
    while env_stack:
        unclosed = env_stack.pop()
        if unclosed.left_count > 0:
            issues.append(
                _make_issue(
                    src,
                    code="LATEX_UNBALANCED_LEFT_RIGHT",
                    severity=Severity.ERROR,
                    message=f"Unbalanced \\left delimiter inside unclosed '{unclosed.name}' environment.",
                    offset=unclosed.offset,
                    explanation=f"Found {unclosed.left_count} unclosed \\left delimiter(s) in '{unclosed.name}'.",
                    suggestion="Add matching \\right delimiter(s).",
                )
            )
        issues.append(
            _make_issue(
                src,
                code="LATEX_UNCLOSED_ENV",
                severity=Severity.ERROR,
                message=f"Unclosed environment '\\begin{{{unclosed.name}}}'.",
                offset=unclosed.offset,
                explanation=f"\\begin{{{unclosed.name}}} has no matching \\end{{{unclosed.name}}}.",
                suggestion=f"Add \\end{{{unclosed.name}}} to close the environment.",
            )
        )

    # EOF: check unclosed braces.
    for open_off in brace_stack:
        issues.append(
            _make_issue(
                src,
                code="LATEX_UNMATCHED_BRACE_OPEN",
                severity=Severity.ERROR,
                message="Unmatched opening brace '{'.",
                offset=open_off,
                explanation="Found an opening '{' with no matching closing '}'.",
                suggestion="Add a matching '}' or remove the stray '{'.",
            )
        )

    issues.sort(key=lambda item: (item.line or 0, item.column or 0, item.code))
    return issues


def _run_tectonic(text: str, tectonic_bin: str) -> list[Issue]:
    src = _SourceIndex(text)
    issues: list[Issue] = []

    with tempfile.TemporaryDirectory(prefix="texsure_tectonic_") as tmpdir:
        tex_path = Path(tmpdir) / "doc.tex"
        tex_path.write_text(text, encoding="utf-8")
        try:
            proc = subprocess.run(
                [tectonic_bin, "--chatter", "minimal", str(tex_path)],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return [
                Issue(
                    code="LATEX_COMPILATION_ERROR",
                    category=Category.LATEX,
                    severity=Severity.WARNING,
                    message=f"Tectonic execution failed: {exc}",
                    source="tectonic",
                )
            ]

        if proc.returncode == 0:
            return []

        combined = "\n".join(part for part in (proc.stderr, proc.stdout) if part)
        seen: set[tuple[int | None, str]] = set()
        for match in _TECTONIC_ERR_RE.finditer(combined):
            line_str = match.group("line")
            line_no = int(line_str) if line_str else None
            msg = match.group("msg").strip()
            key = (line_no, msg)
            if key in seen:
                continue
            seen.add(key)
            issues.append(
                Issue(
                    code="LATEX_COMPILATION_ERROR",
                    category=Category.LATEX,
                    severity=Severity.ERROR,
                    message=msg,
                    line=line_no,
                    snippet=src.snippet(line_no) if line_no else None,
                    explanation="Reported by Tectonic LaTeX compilation.",
                    suggestion="Fix the reported LaTeX syntax or missing package error.",
                    source="tectonic",
                )
            )

        if not issues:
            for m in _TEX_LINE_ERR_RE.finditer(combined):
                line_no = int(m.group("line"))
                snippet = m.group("snippet").strip() or src.snippet(line_no)
                issues.append(
                    Issue(
                        code="LATEX_COMPILATION_ERROR",
                        category=Category.LATEX,
                        severity=Severity.ERROR,
                        message=f"Tectonic compilation error near line {line_no}.",
                        line=line_no,
                        snippet=snippet,
                        explanation="Reported by Tectonic LaTeX compilation.",
                        suggestion="Inspect the cited line and fix the LaTeX error.",
                        source="tectonic",
                    )
                )

        if not issues:
            first_line = next((ln.strip() for ln in combined.splitlines() if ln.strip()), "Compilation failed.")
            issues.append(
                Issue(
                    code="LATEX_COMPILATION_ERROR",
                    category=Category.LATEX,
                    severity=Severity.ERROR,
                    message=first_line,
                    explanation="Tectonic exited with a non-zero status.",
                    suggestion="Run tectonic directly on the document for full diagnostics.",
                    source="tectonic",
                )
            )

    return issues


def _run_pandoc(text: str, pandoc_bin: str) -> list[Issue]:
    src = _SourceIndex(text)
    try:
        proc = subprocess.run(
            [pandoc_bin, "-f", "latex", "-t", "json"],
            input=text,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return [
            Issue(
                code="LATEX_PANDOC_ERROR",
                category=Category.LATEX,
                severity=Severity.WARNING,
                message=f"Pandoc execution failed: {exc}",
                source="pandoc",
            )
        ]

    if proc.returncode == 0 and not proc.stderr.strip():
        return []

    issues: list[Issue] = []
    stderr = proc.stderr.strip()
    if stderr:
        first_msg = stderr.splitlines()[0].strip()
        pos_match = _PANDOC_POS_RE.search(stderr)
        line_no = int(pos_match.group("line")) if pos_match else None
        col_no = int(pos_match.group("col")) if (pos_match and pos_match.group("col")) else None
        issues.append(
            Issue(
                code="LATEX_PANDOC_ERROR",
                category=Category.LATEX,
                severity=Severity.ERROR if proc.returncode != 0 else Severity.WARNING,
                message=first_msg,
                line=line_no,
                column=col_no,
                snippet=src.snippet(line_no) if line_no else None,
                explanation="Reported while parsing LaTeX with pandoc.",
                suggestion="Check the LaTeX syntax near the reported location.",
                source="pandoc",
            )
        )
    elif proc.returncode != 0:
        issues.append(
            Issue(
                code="LATEX_PANDOC_ERROR",
                category=Category.LATEX,
                severity=Severity.ERROR,
                message=f"Pandoc failed to parse LaTeX input (exit code {proc.returncode}).",
                source="pandoc",
            )
        )

    return issues


def validate_latex(
    text: str,
    *,
    use_tectonic: bool = True,
    use_pandoc: bool = False,
    file_path: str | None = None,
) -> ValidatorResult:
    """Validate LaTeX syntax with static checks and optional Tectonic/Pandoc hooks."""
    issues = _run_static_checks(text)

    tectonic_bin = shutil.which("tectonic")
    pandoc_bin = shutil.which("pandoc")

    tectonic_available = bool(tectonic_bin)
    pandoc_available = bool(pandoc_bin)
    tectonic_used = False
    pandoc_used = False

    if use_tectonic and tectonic_bin:
        tectonic_used = True
        issues.extend(_run_tectonic(text, tectonic_bin))

    if use_pandoc and pandoc_bin:
        pandoc_used = True
        issues.extend(_run_pandoc(text, pandoc_bin))

    metadata = {
        "tectonic_available": tectonic_available,
        "pandoc_available": pandoc_available,
        "tectonic_used": tectonic_used,
        "pandoc_used": pandoc_used,
    }
    if file_path is not None:
        metadata["file_path"] = file_path

    return ValidatorResult(
        validator="latex",
        category=Category.LATEX,
        issues=issues,
        metadata=metadata,
    )
