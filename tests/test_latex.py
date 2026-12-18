"""Unit tests for the TexSure LaTeX validator."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from texsure.models import Category, Severity
from texsure.validators.latex import validate_latex


def _codes(result) -> list[str]:
    return [issue.code for issue in result.issues]


def test_valid_latex_document_no_issues():
    doc = r"""
\documentclass{article}
\usepackage{amsmath}
\title{Sample Paper}
\begin{document}
\maketitle
\section{Introduction}
We consider the value $x_1^2 + x_{a_b} + y^{c^d} = 1$, where cost is \$100 and accuracy is 95\%.
Escaped braces \{a, b\} and double backslash \\% comment with { $ \begin{foo}
\[
  f(x) = \left( \frac{a + b}{c - d} \right) + \sqrt[3]{x^2 + 1}
\]
\begin{equation}
  E = mc^2
\end{equation}
\begin{align*}
  a_1 &= b_1 + c_1 \\
  a_2 &= b_2 + c_2
\end{align*}
\begin{itemize}
  \item First item with \verb|{$unclosed\begin{fake}| inside verb.
  \item Second item.
\end{itemize}
\begin{verbatim}
Unclosed { $ \begin{equation} \left( \frac{a}
\end{verbatim}
\begin{lstlisting}
x_1_2 = y^a^b; // { not LaTeX }
\end{lstlisting}
\end{document}
"""
    res = validate_latex(doc, use_tectonic=False, use_pandoc=False, file_path="sample.tex")
    assert res.validator == "latex"
    assert res.category == Category.LATEX
    assert res.issues == []
    assert "tectonic_available" in res.metadata
    assert "pandoc_available" in res.metadata
    assert res.metadata["file_path"] == "sample.tex"


def test_unmatched_open_brace():
    doc = "\\section{Title\nHello world\n"
    res = validate_latex(doc, use_tectonic=False)
    assert "LATEX_UNMATCHED_BRACE_OPEN" in _codes(res)
    issue = next(i for i in res.issues if i.code == "LATEX_UNMATCHED_BRACE_OPEN")
    assert issue.severity == Severity.ERROR
    assert issue.line == 1
    assert issue.column == 9
    assert issue.snippet == "\\section{Title"
    assert issue.explanation
    assert issue.suggestion


def test_unmatched_close_brace():
    doc = "Line one\nHello}\n"
    res = validate_latex(doc, use_tectonic=False)
    assert "LATEX_UNMATCHED_BRACE_CLOSE" in _codes(res)
    issue = next(i for i in res.issues if i.code == "LATEX_UNMATCHED_BRACE_CLOSE")
    assert issue.severity == Severity.ERROR
    assert issue.line == 2
    assert issue.column == 6
    assert issue.snippet == "Hello}"


def test_escaped_chars_and_comments_ignored():
    doc = r"""
Here are literal braces \{ and \} and dollar \$ and percent \%.
\\ % this IS a comment after a line break: { $ \begin{itemize}
% full line comment: \frac{a} x_1_2 $$
"""
    res = validate_latex(doc, use_tectonic=False)
    assert res.issues == []


def test_unclosed_environment():
    doc = "\\begin{document}\n\\begin{itemize}\n  \\item one\n\\end{document}\n"
    res = validate_latex(doc, use_tectonic=False)
    assert "LATEX_UNCLOSED_ENV" in _codes(res)
    issue = next(i for i in res.issues if i.code == "LATEX_UNCLOSED_ENV")
    assert issue.line == 2
    assert issue.column == 1
    assert "itemize" in issue.message


def test_unclosed_environment_at_eof():
    doc = "\\begin{equation}\na = b\n"
    res = validate_latex(doc, use_tectonic=False)
    assert "LATEX_UNCLOSED_ENV" in _codes(res)
    issue = next(i for i in res.issues if i.code == "LATEX_UNCLOSED_ENV")
    assert issue.line == 1
    assert "equation" in issue.message


def test_mismatched_environment():
    doc = "\\begin{itemize}\n  \\item one\n\\end{enumerate}\n"
    res = validate_latex(doc, use_tectonic=False)
    assert "LATEX_MISMATCHED_ENV" in _codes(res)
    issue = next(i for i in res.issues if i.code == "LATEX_MISMATCHED_ENV")
    assert issue.line == 3
    assert "itemize" in issue.message
    assert "enumerate" in issue.message


def test_unexpected_end_environment():
    doc = "Some text\n\\end{theorem}\n"
    res = validate_latex(doc, use_tectonic=False)
    assert "LATEX_UNEXPECTED_END_ENV" in _codes(res)
    issue = next(i for i in res.issues if i.code == "LATEX_UNEXPECTED_END_ENV")
    assert issue.line == 2
    assert "theorem" in issue.message


def test_unclosed_inline_math():
    doc = "The formula is $a + b\nand more text.\n"
    res = validate_latex(doc, use_tectonic=False)
    assert "LATEX_UNCLOSED_MATH" in _codes(res)
    issue = next(i for i in res.issues if i.code == "LATEX_UNCLOSED_MATH")
    assert issue.line == 1
    assert issue.column == 16


def test_mismatched_math_delimiters():
    doc = "Bad math \\( a + b \\]\n"
    res = validate_latex(doc, use_tectonic=False)
    assert "LATEX_MISMATCHED_MATH_DELIM" in _codes(res)
    issue = next(i for i in res.issues if i.code == "LATEX_MISMATCHED_MATH_DELIM")
    assert issue.line == 1


def test_empty_math():
    doc = "Paren \\(   \\) and bracket \\[\\] and display $$$$.\n"
    res = validate_latex(doc, use_tectonic=False)
    empty_issues = [i for i in res.issues if i.code == "LATEX_EMPTY_MATH"]
    assert len(empty_issues) == 3
    assert all(i.severity == Severity.WARNING for i in empty_issues)
    assert any("\\[\\]" in i.message for i in empty_issues)
    assert any("\\(\\)" in i.message for i in empty_issues)
    assert any("$$$$" in i.message for i in empty_issues)


def test_empty_inline_math_pair():
    doc = "Empty $  $ inline.\n"
    res = validate_latex(doc, use_tectonic=False)
    assert "LATEX_EMPTY_MATH" in _codes(res)
    issue = next(i for i in res.issues if i.code == "LATEX_EMPTY_MATH")
    assert issue.severity == Severity.WARNING
    assert issue.line == 1
    assert issue.column == 7


def test_deprecated_display_math():
    doc = "Display:\n$$\na^2 + b^2 = c^2\n$$\n"
    res = validate_latex(doc, use_tectonic=False)
    assert "LATEX_DEPRECATED_DISPLAY_MATH" in _codes(res)
    issue = next(i for i in res.issues if i.code == "LATEX_DEPRECATED_DISPLAY_MATH")
    assert issue.severity == Severity.WARNING
    assert issue.line == 2
    assert issue.column == 1
    assert "\\[" in (issue.suggestion or "")


def test_unbalanced_left_and_right():
    doc = "\\[ \\left( a + b \\]\n"
    res = validate_latex(doc, use_tectonic=False)
    assert "LATEX_UNBALANCED_LEFT_RIGHT" in _codes(res)

    doc2 = "\\[ a + b \\right) \\]\n"
    res2 = validate_latex(doc2, use_tectonic=False)
    assert "LATEX_UNBALANCED_LEFT_RIGHT" in _codes(res2)

    # Invisible delimiters \left. and \right. are balanced.
    doc3 = "\\[ \\left. \\frac{a}{b} \\right| \\]\n"
    res3 = validate_latex(doc3, use_tectonic=False)
    assert "LATEX_UNBALANCED_LEFT_RIGHT" not in _codes(res3)


def test_malformed_frac_and_sqrt():
    doc = "\\[ \\frac{a} \\]\n"
    res = validate_latex(doc, use_tectonic=False)
    assert "LATEX_MALFORMED_COMMAND" in _codes(res)
    issue = next(i for i in res.issues if i.code == "LATEX_MALFORMED_COMMAND")
    assert issue.line == 1
    assert "\\frac" in issue.message

    doc2 = "\\[ \\sqrt{x + 1 \\]\n"
    res2 = validate_latex(doc2, use_tectonic=False)
    assert "LATEX_MALFORMED_COMMAND" in _codes(res2)
    assert "LATEX_UNMATCHED_BRACE_OPEN" in _codes(res2)


def test_double_subscript_and_superscript():
    doc = "Bad $x_1_2$ and $y^a^b$ and $z_{1}_{2}$.\n"
    res = validate_latex(doc, use_tectonic=False)
    doubles = [i for i in res.issues if i.code == "LATEX_DOUBLE_SUB_SUPER"]
    assert len(doubles) == 3
    assert all(i.severity == Severity.ERROR for i in doubles)
    assert all(i.line == 1 for i in doubles)

    # Inside \begin{equation}
    doc2 = "\\begin{equation}\nx_i_j = 0\n\\end{equation}\n"
    res2 = validate_latex(doc2, use_tectonic=False)
    assert "LATEX_DOUBLE_SUB_SUPER" in _codes(res2)
    assert next(i for i in res2.issues if i.code == "LATEX_DOUBLE_SUB_SUPER").line == 2


def test_valid_nested_scripts_not_flagged():
    doc = "Good $x_1^2$, $x^2_1$, $x_{a_b}$, $x^{a^b}$, $f'_1(x)$.\n"
    res = validate_latex(doc, use_tectonic=False)
    assert "LATEX_DOUBLE_SUB_SUPER" not in _codes(res)


def test_verbatim_and_verb_variants_ignored():
    doc = r"""
\verb*+$ { \begin{nope} \frac{a}+
\begin{verbatim*}
\begin{equation}
\frac{a}
x_1_2
\end{verbatim*}
\begin{lstlisting*}
$unclosed {
\end{lstlisting*}
"""
    res = validate_latex(doc, use_tectonic=False)
    assert res.issues == []


def test_tectonic_hook_mocked_error_parsing():
    fake_proc = MagicMock(
        returncode=1,
        stdout="",
        stderr="error: doc.tex:3: Undefined control sequence \\foo\n",
    )
    with (
        patch("texsure.validators.latex.shutil.which", side_effect=lambda name: "/usr/bin/tectonic" if name == "tectonic" else None),
        patch("texsure.validators.latex.subprocess.run", return_value=fake_proc),
    ):
        res = validate_latex("a\nb\n\\foo\n", use_tectonic=True, use_pandoc=False)

    assert res.metadata["tectonic_available"] is True
    assert res.metadata["tectonic_used"] is True
    assert res.metadata["pandoc_available"] is False
    comp = [i for i in res.issues if i.code == "LATEX_COMPILATION_ERROR"]
    assert len(comp) == 1
    assert comp[0].line == 3
    assert comp[0].source == "tectonic"
    assert comp[0].snippet == "\\foo"


def test_pandoc_hook_mocked_error_parsing():
    fake_proc = MagicMock(
        returncode=65,
        stdout="",
        stderr='Error at "source" (line 2, column 4):\nunexpected end of input\n',
    )
    with (
        patch("texsure.validators.latex.shutil.which", side_effect=lambda name: "/usr/bin/pandoc" if name == "pandoc" else None),
        patch("texsure.validators.latex.subprocess.run", return_value=fake_proc),
    ):
        res = validate_latex("a\n\\bad\n", use_tectonic=False, use_pandoc=True)

    assert res.metadata["pandoc_available"] is True
    assert res.metadata["pandoc_used"] is True
    errs = [i for i in res.issues if i.code == "LATEX_PANDOC_ERROR"]
    assert len(errs) == 1
    assert errs[0].line == 2
    assert errs[0].column == 4
    assert errs[0].source == "pandoc"
