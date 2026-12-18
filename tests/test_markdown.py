"""Unit tests for the Markdown validator."""

from __future__ import annotations

import json
import subprocess
from unittest.mock import patch

from texsure.models import Category, Severity
from texsure.validators.markdown import validate_markdown


def _codes(result) -> list[str]:
    return [issue.code for issue in result.issues]


def test_valid_markdown_no_issues():
    doc = """# Main Title

A short paragraph with **bold**, *italic*, and `inline code`.

## Section One

- First item
- Second item
  - Nested item

1. Step one
2. Step two

```python
# This is a python comment, not a heading
print("hello")
```

Here is a [valid link](https://example.com) and `a_snake_case_name` plus foo_bar_baz.
Hard break line  
Next line.
"""
    res = validate_markdown(doc, use_markdownlint=False)
    assert res.validator == "markdown"
    assert res.category == Category.MARKDOWN
    assert res.issues == [], f"Unexpected issues: {res.issues}"
    assert res.metadata["has_frontmatter"] is False


def test_yaml_frontmatter_ignored_with_accurate_line_numbers():
    doc = """---
title: My Doc
author: Jane
# not a heading
---

# Real Title

### Skipped Heading
"""
    res = validate_markdown(doc, use_markdownlint=False)
    assert res.metadata["has_frontmatter"] is True
    skips = [i for i in res.issues if i.code == "MD_HEADING_SKIP"]
    assert len(skips) == 1
    assert skips[0].line == 9
    assert not any(i.code == "MD_MULTIPLE_H1" for i in res.issues)


def test_code_block_ignores_inner_syntax():
    doc = """# Title

```bash
# heading 1 inside code
# another heading 1 inside code
### skipped heading inside code
- dash item
* star item
+ plus item
**bold** and __bold__
*italic* and _italic_
[broken]() and [unmatched
`unclosed inline code


```

Done.
"""
    res = validate_markdown(doc, use_markdownlint=False)
    assert res.issues == [], f"Unexpected issues inside code block: {res.issues}"


def test_unclosed_code_fence_backticks_and_tildes():
    doc_bt = "# Title\n\n```python\nprint(1)\n"
    res_bt = validate_markdown(doc_bt, use_markdownlint=False)
    unclosed = [i for i in res_bt.issues if i.code == "MD_UNCLOSED_CODE_FENCE"]
    assert len(unclosed) == 1
    assert unclosed[0].line == 3
    assert unclosed[0].severity == Severity.ERROR

    doc_tilde = "# Title\n\n~~~text\nhello\n"
    res_tilde = validate_markdown(doc_tilde, use_markdownlint=False)
    unclosed_t = [i for i in res_tilde.issues if i.code == "MD_UNCLOSED_CODE_FENCE"]
    assert len(unclosed_t) == 1
    assert unclosed_t[0].line == 3


def test_fence_mismatch():
    doc = "# Title\n\n```python\nx = 1\n~~~\n"
    res = validate_markdown(doc, use_markdownlint=False)
    mismatches = [i for i in res.issues if i.code == "MD_FENCE_MISMATCH"]
    assert len(mismatches) == 1
    assert mismatches[0].line == 5
    assert mismatches[0].severity == Severity.ERROR
    # Should not cascade into unclosed fence after reporting mismatch
    assert "MD_UNCLOSED_CODE_FENCE" not in _codes(res)


def test_code_fence_missing_language():
    doc = "# Title\n\n```\nplain text\n```\n"
    res = validate_markdown(doc, use_markdownlint=False)
    no_lang = [i for i in res.issues if i.code == "MD_CODE_FENCE_NO_LANG"]
    assert len(no_lang) == 1
    assert no_lang[0].line == 3
    assert no_lang[0].severity == Severity.INFO


def test_heading_hierarchy_rules():
    doc = """# First H1

### Skipped to H3

# Second H1

##No Space Heading

##
"""
    res = validate_markdown(doc, use_markdownlint=False)
    by_code = {i.code: i for i in res.issues}

    assert "MD_HEADING_SKIP" in by_code
    assert by_code["MD_HEADING_SKIP"].line == 3

    assert "MD_MULTIPLE_H1" in by_code
    assert by_code["MD_MULTIPLE_H1"].line == 5

    assert "MD_HEADING_NO_SPACE" in by_code
    assert by_code["MD_HEADING_NO_SPACE"].line == 7

    assert "MD_EMPTY_HEADING" in by_code
    assert by_code["MD_EMPTY_HEADING"].line == 9


def test_inconsistent_unordered_list_markers():
    doc = """# Lists

- alpha
* beta
+ gamma
"""
    res = validate_markdown(doc, use_markdownlint=False)
    inconsistent = [i for i in res.issues if i.code == "MD_INCONSISTENT_LIST_MARKER"]
    assert len(inconsistent) == 2
    assert [i.line for i in inconsistent] == [4, 5]


def test_malformed_ordered_and_indented_lists():
    doc = """# Lists

- parent
   - bad indent (3 spaces)

1. first
3. skipped numbering
1.no space
"""
    res = validate_markdown(doc, use_markdownlint=False)
    malformed = [i for i in res.issues if i.code == "MD_MALFORMED_LIST"]
    lines = [i.line for i in malformed]
    assert 4 in lines
    assert 7 in lines
    assert 8 in lines


def test_inconsistent_emphasis_bold_and_italic():
    doc = """# Style

This has **bold** and __also bold__.
This has *italic* and _also italic_.
Identifiers like my_var_name should not trigger.
"""
    res = validate_markdown(doc, use_markdownlint=False)
    emph = [i for i in res.issues if i.code == "MD_INCONSISTENT_EMPHASIS"]
    assert len(emph) == 2
    assert [i.line for i in emph] == [3, 4]


def test_broken_links_and_unmatched_brackets():
    doc = """# Links

Empty link: [click here]()
Empty image: ![alt]()
Unmatched open: [broken link
Unmatched close: oops]
Valid code ignored: `[not a link`
"""
    res = validate_markdown(doc, use_markdownlint=False)
    broken = [i for i in res.issues if i.code == "MD_BROKEN_LINK"]
    assert [i.line for i in broken] == [3, 4, 5, 6]
    assert all(i.severity == Severity.ERROR for i in broken)


def test_multiple_blank_lines_and_trailing_whitespace():
    doc = "# Title\n\n\nParagraph with trailing   \nNext line\n"
    res = validate_markdown(doc, use_markdownlint=False)
    codes = _codes(res)
    assert "MD_MULTIPLE_BLANK_LINES" in codes
    assert "MD_TRAILING_WHITESPACE" in codes

    blank_issue = next(i for i in res.issues if i.code == "MD_MULTIPLE_BLANK_LINES")
    assert blank_issue.line == 3

    ws_issue = next(i for i in res.issues if i.code == "MD_TRAILING_WHITESPACE")
    assert ws_issue.line == 4


def test_unclosed_inline_code():
    doc = """# Code

Here is `unclosed inline code.

Here is escaped \\` backtick which is fine.

Here is ``double backtick not closed.
"""
    res = validate_markdown(doc, use_markdownlint=False)
    unclosed = [i for i in res.issues if i.code == "MD_UNCLOSED_INLINE_CODE"]
    assert [i.line for i in unclosed] == [3, 7]
    assert all(i.severity == Severity.ERROR for i in unclosed)


def test_markdownlint_missing_binary_graceful():
    with patch("texsure.validators.markdown.shutil.which", return_value=None):
        res = validate_markdown("# Title\n", use_markdownlint=True)
    assert res.metadata["markdownlint_available"] is False


def test_markdownlint_json_parsing_mocked():
    fake_output = json.dumps(
        [
            {
                "ruleNames": ["MD013", "line-length"],
                "ruleDescription": "Line length",
                "errorDetail": "Expected: 80; Actual: 120",
                "lineNumber": 2,
                "errorRange": [81, 40],
                "errorContext": "long line...",
            }
        ]
    )
    fake_proc = subprocess.CompletedProcess(
        args=["markdownlint", "--json", "tmp.md"],
        returncode=1,
        stdout=fake_output,
        stderr="",
    )
    with (
        patch("texsure.validators.markdown.shutil.which", return_value="/usr/bin/markdownlint"),
        patch("texsure.validators.markdown.subprocess.run", return_value=fake_proc),
    ):
        res = validate_markdown("# Title\n", use_markdownlint=True)

    assert res.metadata["markdownlint_available"] is True
    assert res.metadata["markdownlint_tool"] == "markdownlint"
    lint_issues = [i for i in res.issues if i.source == "markdownlint"]
    assert len(lint_issues) == 1
    assert lint_issues[0].code == "MARKDOWNLINT_MD013"
    assert lint_issues[0].line == 2
    assert lint_issues[0].column == 81
