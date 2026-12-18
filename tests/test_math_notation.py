"""Unit tests for the mathematical notation validator."""

from __future__ import annotations

from texsure.models import Category, DocFormat, Severity
from texsure.validators.math_notation import validate_math_notation


def _codes(result) -> list[str]:
    return [issue.code for issue in result.issues]


def test_clean_latex_document_has_no_issues() -> None:
    text = r"""
\documentclass{article}
\begin{document}
Consider $\sin(x) + \cos(x) \leq 2$ for all $x \in \mathbb{R}$.
We define the norm $\| \mathbf{v} \|$ and the derivative:
\begin{equation}
  \frac{\mathrm{d}f}{\mathrm{d}x} = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}.
\end{equation}
Also check $x_{10} = \varepsilon \cdot \varphi$ and $\left( \frac{a}{b} \right)$.
\end{document}
"""
    res = validate_math_notation(text, doc_format=DocFormat.LATEX)
    assert res.validator == "math_notation"
    assert res.category == Category.MATH_NOTATION
    assert res.issues == []
    assert res.metadata["math_span_count"] == 6


def test_clean_markdown_document_has_no_issues() -> None:
    text = """---
title: Notes with $sin(x)$ ignored
---
# Heading

We have $y = \\log(x_{10}) + \\exp(a_1)$ and:
$$
\\vec{v} \\cdot \\vec{w} \\geq 0.
$$

```python
# Code block should be ignored: $sin(x) <= 1$
x = a * b
```

Inline code `$cos(x) != 0$` should also be ignored.
The price is \\$50 and later \\$100.
"""
    res = validate_math_notation(text, doc_format=DocFormat.MARKDOWN)
    assert res.issues == []
    assert res.metadata["doc_format"] == "markdown"
    assert res.metadata["math_span_count"] == 2


def test_latex_comments_and_verbatim_ignored() -> None:
    text = r"""
\documentclass{article}
\begin{document}
% Ignore $sin(x) <= 1$ and $x_10$ in comments
\begin{verbatim}
$cos(x) != 0$ and $a * b$
\end{verbatim}
Actual math: $y = \sin(x)$ and escaped \$5 to \$10.
\end{document}
"""
    res = validate_math_notation(text, doc_format=DocFormat.LATEX)
    assert res.issues == []
    assert res.metadata["math_span_count"] == 1


def test_extracts_all_math_delimiters() -> None:
    text = r"""
Inline $a_1$, paren \(b_2\), bracket \[c_3\], double $$d_4$$.
\begin{equation}e_5 = \sin(x)\end{equation}
\begin{align*}f_6 &= \cos(x)\end{align*}
\begin{gather}g_7 = \tan(x)\end{gather}
\begin{multline}h_8 = \log(x)\end{multline}
"""
    res = validate_math_notation(text, doc_format=DocFormat.LATEX)
    assert res.issues == []
    assert res.metadata["math_span_count"] == 8
    assert res.metadata["inline_span_count"] == 2
    assert res.metadata["display_span_count"] == 2
    assert res.metadata["env_span_count"] == 4


def test_bare_function_detection_and_false_positive_guards() -> None:
    text = r"""
Line 1
$sin(x) + cos(y) + tan(z) + log(a) + ln(b) + exp(c)$
$lim_{n \to \infty} max(x, y) + min(x, y) + det(A)$
$sup S + inf S + arg(z) + dim(V) + ker(T) + rank(M)$
$\sin(x) + \text{max value} + \mathrm{sin} + \operatorname{rank}(M)$
$argument + matrix + limit + determine + kernel + dimension$
"""
    res = validate_math_notation(text, doc_format=DocFormat.MARKDOWN)
    bare = [i for i in res.issues if i.code == "MATH_BARE_FUNCTION"]
    assert len(bare) == 16
    assert all(i.severity == Severity.WARNING for i in bare)
    assert bare[0].line == 3
    assert "\\sin" in (bare[0].suggestion or "")


def test_inconsistent_symbol_pairs() -> None:
    text = r"""
$\epsilon > 0$ and $\varepsilon > 0$.
$\phi$ and $\varphi$.
$\theta$ and $\vartheta$.
$a \leq b$ and $c \le d$.
$a \geq b$ and $c \ge d$.
$a \neq b$ and $c \ne d$.
$x \cdot y$ and $u \times v$.
"""
    res = validate_math_notation(text, doc_format=DocFormat.MARKDOWN)
    sym_issues = [i for i in res.issues if i.code == "MATH_INCONSISTENT_SYMBOL"]
    assert len(sym_issues) == 7
    assert {i.line for i in sym_issues} == {2, 3, 4, 5, 6, 7, 8}


def test_le_does_not_match_leq_or_left() -> None:
    text = r"$\left( x \leq y \right)$ and $\left[ z \geq 0 \right]$ and $a \neq b$."
    res = validate_math_notation(text, doc_format=DocFormat.MARKDOWN)
    assert res.issues == []


def test_inconsistent_vector_style() -> None:
    text = r"""
Let $\vec{x} + \vec{y} = \vec{z}$.
Later we write $\mathbf{v} = A \mathbf{x}$.
"""
    res = validate_math_notation(text, doc_format=DocFormat.MARKDOWN)
    vec_issues = [i for i in res.issues if i.code == "MATH_INCONSISTENT_VECTOR_STYLE"]
    assert len(vec_issues) == 1
    assert vec_issues[0].line == 3


def test_ascii_operators_in_math() -> None:
    text = r"""
$a <= b$
$c >= d$
$e != f$
$x -> y$
$p => q$
$p <=> q$
$1, 2, ..., n$
"""
    res = validate_math_notation(text, doc_format=DocFormat.MARKDOWN)
    ops = [i for i in res.issues if i.code == "MATH_ASCII_OPERATOR"]
    assert len(ops) == 7
    assert [i.line for i in ops] == [2, 3, 4, 5, 6, 7, 8]


def test_unbraced_multi_script() -> None:
    text = r"""
Bad: $x_10 + y^ab + a_ij$
Good: $x_{10} + y^{ab} + x_1 + x^\alpha$
"""
    res = validate_math_notation(text, doc_format=DocFormat.MARKDOWN)
    scripts = [i for i in res.issues if i.code == "MATH_UNBRACED_MULTI_SCRIPT"]
    assert len(scripts) == 3
    assert all(i.line == 2 for i in scripts)


def test_empty_and_dangling_scripts() -> None:
    text = r"""
$x^{} + y_{ } + z^ + w_ = 1$
"""
    res = validate_math_notation(text, doc_format=DocFormat.MARKDOWN)
    empty = [i for i in res.issues if i.code == "MATH_EMPTY_SCRIPT"]
    assert len(empty) == 4
    assert all(i.severity == Severity.ERROR for i in empty)


def test_asterisk_multiply_and_valid_stars() -> None:
    text = r"""
\begin{equation*}
y = 2 * x + A^* + B^{*} + \operatorname*{arg\,min} f(x)
\end{equation*}
"""
    res = validate_math_notation(text, doc_format=DocFormat.LATEX)
    stars = [i for i in res.issues if i.code == "MATH_ASTERISK_MULTIPLY"]
    assert len(stars) == 1
    assert stars[0].line == 3


def test_inconsistent_differential() -> None:
    text = r"""
$\int f(x) \mathrm{d}x$
$\frac{dy}{dx} = 2x$
"""
    res = validate_math_notation(text, doc_format=DocFormat.MARKDOWN)
    diff = [i for i in res.issues if i.code == "MATH_INCONSISTENT_DIFFERENTIAL"]
    assert len(diff) == 1
    assert diff[0].line in (2, 3)


def test_double_pipe_norm() -> None:
    text = r"""
Bad: $||x||_2$
Good: $\|x\|_2$
"""
    res = validate_math_notation(text, doc_format=DocFormat.MARKDOWN)
    pipes = [i for i in res.issues if i.code == "MATH_DOUBLE_PIPE_NORM"]
    assert len(pipes) == 2
    assert all(i.line == 2 for i in pipes)


def test_unbalanced_left_right() -> None:
    text = r"""
$\left( x + y )$
$( x + y \right)$
$\left( \frac{a}{b} \right)$
"""
    res = validate_math_notation(text, doc_format=DocFormat.MARKDOWN)
    lr = [i for i in res.issues if i.code == "MATH_UNBALANCED_LEFT_RIGHT"]
    assert len(lr) == 2
    assert [i.line for i in lr] == [2, 3]
    assert all(i.severity == Severity.ERROR for i in lr)


def test_auto_format_detection_from_file_path() -> None:
    res_tex = validate_math_notation("% $sin(x)$\n", file_path="paper.tex")
    assert res_tex.metadata["doc_format"] == "latex"
    assert res_tex.issues == []

    res_md = validate_math_notation("`$sin(x)$`\n", file_path="notes.md")
    assert res_md.metadata["doc_format"] == "markdown"
    assert res_md.issues == []
