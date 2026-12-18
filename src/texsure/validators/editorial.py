"""Editorial validator for TexSure.

Provides deterministic heuristic prose checks (US English spelling, repeated
words, long sentences, wordy phrases, passive-voice density, spacing glitches,
and simple instruction adherence) as well as pluggable LLM-backed evaluation
via an injectable callable or built-in stdlib HTTP adapters for OpenAI,
Anthropic, and Gemini.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any, Callable

from texsure.models import Category, DocFormat, Issue, Severity, ValidatorResult

MASK_CHAR = "\x00"

# UK -> US English spelling dictionary (lowercase keys)
UK_TO_US_SPELLING: dict[str, str] = {
    "colour": "color",
    "colours": "colors",
    "coloured": "colored",
    "colouring": "coloring",
    "colourful": "colorful",
    "behaviour": "behavior",
    "behaviours": "behaviors",
    "behavioural": "behavioral",
    "analyse": "analyze",
    "analysed": "analyzed",
    "analysing": "analyzing",
    "optimise": "optimize",
    "optimised": "optimized",
    "optimises": "optimizes",
    "optimising": "optimizing",
    "optimisation": "optimization",
    "optimisations": "optimizations",
    "centre": "center",
    "centres": "centers",
    "centred": "centered",
    "organisation": "organization",
    "organisations": "organizations",
    "organisational": "organizational",
    "organise": "organize",
    "organised": "organized",
    "organises": "organizes",
    "organising": "organizing",
    "cancelled": "canceled",
    "cancelling": "canceling",
    "labelled": "labeled",
    "labelling": "labeling",
    "travelled": "traveled",
    "travelling": "traveling",
    "traveller": "traveler",
    "travellers": "travelers",
    "programme": "program",
    "programmes": "programs",
    "licence": "license",
    "licences": "licenses",
    "defence": "defense",
    "offence": "offense",
    "favour": "favor",
    "favours": "favors",
    "favoured": "favored",
    "favouring": "favoring",
    "favourite": "favorite",
    "favourites": "favorites",
    "honour": "honor",
    "honours": "honors",
    "honoured": "honored",
    "labour": "labor",
    "labours": "labors",
    "neighbour": "neighbor",
    "neighbours": "neighbors",
    "neighbouring": "neighboring",
    "rumour": "rumor",
    "rumours": "rumors",
    "realise": "realize",
    "realised": "realized",
    "realises": "realizes",
    "realising": "realizing",
    "recognise": "recognize",
    "recognised": "recognized",
    "recognises": "recognizes",
    "recognising": "recognizing",
    "normalise": "normalize",
    "normalised": "normalized",
    "normalising": "normalizing",
    "initialise": "initialize",
    "initialised": "initialized",
    "initialising": "initializing",
    "minimise": "minimize",
    "minimised": "minimized",
    "minimising": "minimizing",
    "maximise": "maximize",
    "maximised": "maximized",
    "maximising": "maximizing",
    "summarise": "summarize",
    "summarised": "summarized",
    "summarising": "summarizing",
    "standardise": "standardize",
    "standardised": "standardized",
    "visualise": "visualize",
    "visualised": "visualized",
    "visualising": "visualizing",
    "characterise": "characterize",
    "characterised": "characterized",
    "generalise": "generalize",
    "generalised": "generalized",
    "utilise": "utilize",
    "utilised": "utilized",
    "utilising": "utilizing",
    "prioritise": "prioritize",
    "prioritised": "prioritized",
    "grey": "gray",
    "aeroplane": "airplane",
    "aeroplanes": "airplanes",
    "catalogue": "catalog",
    "catalogues": "catalogs",
    "judgement": "judgment",
    "acknowledgement": "acknowledgment",
    "modelling": "modeling",
    "modelled": "modeled",
    "fulfil": "fulfill",
    "fulfils": "fulfills",
    "skilful": "skillful",
    "enrolment": "enrollment",
    "harbour": "harbor",
    "flavour": "flavor",
    "flavours": "flavors",
    "humour": "humor",
    "vigour": "vigor",
    "apologise": "apologize",
    "apologised": "apologized",
    "emphasise": "emphasize",
    "emphasised": "emphasized",
    "criticise": "criticize",
    "criticised": "criticized",
}

WORDY_PHRASES: dict[str, str] = {
    "due to the fact that": "because",
    "in spite of the fact that": "although",
    "it is important to note that": "note that (or remove)",
    "at this point in time": "now",
    "in the event that": "if",
    "for the purpose of": "to",
    "on a daily basis": "daily",
    "take into consideration": "consider",
    "until such time as": "until",
    "in close proximity to": "near",
    "a large number of": "many",
    "has the ability to": "can",
    "in the near future": "soon",
    "with regard to": "regarding",
    "make a decision": "decide",
    "by means of": "by",
    "in order to": "to",
    "is able to": "can",
}

_CONTRACTIONS_RE = re.compile(
    r"\b("
    r"don't|doesn't|didn't|can't|won't|wouldn't|shouldn't|couldn't|"
    r"isn't|aren't|wasn't|weren't|haven't|hasn't|hadn't|"
    r"it's|that's|there's|here's|what's|who's|let's|"
    r"we're|they're|you're|i'm|i've|i'll|i'd|"
    r"we've|we'll|we'd|they've|they'll|they'd|you've|you'll|you'd"
    r")\b",
    re.IGNORECASE,
)

_FIRST_PERSON_RE = re.compile(
    r"\b(i|me|my|mine|myself|we|us|our|ours|ourselves)\b",
    re.IGNORECASE,
)

_SECOND_PERSON_RE = re.compile(
    r"\b(you|your|yours|yourself|yourselves)\b",
    re.IGNORECASE,
)

_PASSIVE_VOICE_RE = re.compile(
    r"\b(?:am|is|are|was|were|be|been|being)\s+"
    r"(?:\w+ly\s+)?"
    r"(?:\w+ed|built|done|found|given|known|made|seen|shown|taken|written|"
    r"held|kept|left|read|said|sent|set|told|understood|used|chosen|drawn|"
    r"driven|eaten|fallen|forgotten|frozen|grown|hidden|proven|risen|spoken|"
    r"stolen|thrown|worn)\b",
    re.IGNORECASE,
)

_LATEX_HINT_RE = re.compile(
    r"\\(?:documentclass|usepackage|begin\{document\}|section\*?\{|subsection\*?\{|chapter\*?\{)"
)

_ABBREVIATIONS = {
    "e.g",
    "i.e",
    "et al",
    "dr",
    "mr",
    "mrs",
    "ms",
    "prof",
    "fig",
    "eq",
    "vs",
    "cf",
    "no",
    "vol",
    "pp",
    "st",
    "jr",
    "sr",
    "u.s",
    "u.k",
    "ph.d",
    "m.s",
    "b.s",
}

_LONG_SENTENCE_WORD_LIMIT = 40
_PASSIVE_RATIO_THRESHOLD = 0.35
_MIN_SENTENCES_FOR_PASSIVE_WARNING = 3


def _detect_format(text: str, doc_format: DocFormat) -> DocFormat:
    """Resolve DocFormat.AUTO to LATEX or MARKDOWN."""
    if doc_format != DocFormat.AUTO:
        return doc_format
    if _LATEX_HINT_RE.search(text):
        return DocFormat.LATEX
    return DocFormat.MARKDOWN


def _mask_span(chars: list[str], start: int, end: int) -> None:
    """Replace chars[start:end] with MASK_CHAR while preserving newlines."""
    for idx in range(start, end):
        if chars[idx] != "\n":
            chars[idx] = MASK_CHAR


def _mask_regex(chars: list[str], text: str, pattern: re.Pattern[str]) -> None:
    for match in pattern.finditer(text):
        _mask_span(chars, match.start(), match.end())


def _extract_prose(text: str, doc_format: DocFormat) -> str:
    """Return a copy of text with non-prose regions masked using MASK_CHAR.

    Preserves total length, newlines, and 1-based line/column positions so
    every regex match on the returned string maps directly to the original
    document coordinates.
    """
    resolved = _detect_format(text, doc_format)
    chars = list(text)

    if resolved == DocFormat.LATEX:
        # Mask preamble before \begin{document}
        doc_start = re.search(r"\\begin\{document\}", text)
        if doc_start:
            _mask_span(chars, 0, doc_start.end())

        # Mask \end{document} onward
        doc_end = re.search(r"\\end\{document\}", text)
        if doc_end:
            _mask_span(chars, doc_end.start(), len(text))

        # Mask verbatim / code / comment environments
        verbatim_envs = (
            r"verbatim|verbatim\*|lstlisting|minted|alltt|comment|filecontents\*?"
        )
        _mask_regex(
            chars,
            text,
            re.compile(
                rf"\\begin\{{({verbatim_envs})\}}.*?\\end\{{\1\}}",
                re.DOTALL,
            ),
        )

        # Mask display math environments
        math_envs = (
            r"equation\*?|align\*?|alignat\*?|gather\*?|multline\*?|"
            r"eqnarray\*?|displaymath|math|flalign\*?"
        )
        _mask_regex(
            chars,
            text,
            re.compile(
                rf"\\begin\{{({math_envs})\}}.*?\\end\{{\1\}}",
                re.DOTALL,
            ),
        )

        # Unescaped % comments (preserve leading backslashes)
        for line_match in re.finditer(r"[^\n]+", text):
            line_start = line_match.start()
            line_str = line_match.group(0)
            i = 0
            while i < len(line_str):
                if line_str[i] == "\\":
                    i += 2
                    continue
                if line_str[i] == "%":
                    _mask_span(chars, line_start + i, line_start + len(line_str))
                    break
                i += 1

        # Mask \verb|...|
        _mask_regex(chars, text, re.compile(r"\\verb\*?(.)(?:(?!\1).)*\1"))

        # Mask display/inline math delimiters on remaining unmasked text
        masked_snapshot = "".join(chars)
        _mask_regex(chars, masked_snapshot, re.compile(r"\$\$.*?\$\$", re.DOTALL))
        masked_snapshot = "".join(chars)
        _mask_regex(chars, masked_snapshot, re.compile(r"\\\[.*?\\\]", re.DOTALL))
        masked_snapshot = "".join(chars)
        _mask_regex(chars, masked_snapshot, re.compile(r"\\\(.*?\\\)", re.DOTALL))
        masked_snapshot = "".join(chars)
        _mask_regex(
            chars,
            masked_snapshot,
            re.compile(r"(?<!\\)\$[^$\n]+?(?<!\\)\$"),
        )

        # Mask reference/citation/meta commands with their arguments
        masked_snapshot = "".join(chars)
        _mask_regex(
            chars,
            masked_snapshot,
            re.compile(
                r"\\(?:label|ref|eqref|pageref|autoref|cref|Cref|cite[a-zA-Z]*|"
                r"bibliography|bibliographystyle|includegraphics|input|include|"
                r"url|href)\*?(?:\[[^\]]*\])?\{[^{}]*\}"
            ),
        )

        # Mask remaining LaTeX command names (e.g. \section, \textbf, \begin{itemize})
        masked_snapshot = "".join(chars)
        _mask_regex(
            chars,
            masked_snapshot,
            re.compile(r"\\(?:begin|end)\{[^{}]*\}"),
        )
        masked_snapshot = "".join(chars)
        _mask_regex(
            chars,
            masked_snapshot,
            re.compile(r"\\[a-zA-Z@]+\*?"),
        )
        # Mask bare braces left from commands so they don't glue words together
        for idx, ch in enumerate(chars):
            if ch in "{}":
                chars[idx] = MASK_CHAR

    else:
        # Markdown mode
        # Mask YAML frontmatter at start of document
        fm = re.match(r"\A---[ \t]*\n.*?\n---[ \t]*(?:\n|\Z)", text, re.DOTALL)
        if fm:
            _mask_span(chars, fm.start(), fm.end())

        # Mask fenced code blocks (``` or ~~~)
        lines = text.splitlines(keepends=True)
        offset = 0
        in_fence = False
        fence_char = ""
        fence_len = 0
        for line in lines:
            stripped = line.lstrip()
            if not in_fence:
                m = re.match(r"^(`{3,}|~{3,})", stripped)
                if m:
                    in_fence = True
                    fence_char = m.group(1)[0]
                    fence_len = len(m.group(1))
                    _mask_span(chars, offset, offset + len(line))
            else:
                _mask_span(chars, offset, offset + len(line))
                close_m = re.match(
                    rf"^{re.escape(fence_char)}{{{fence_len},}}[ \t]*\r?\n?$",
                    stripped,
                )
                if close_m:
                    in_fence = False
            offset += len(line)

        # Mask inline code spans (`...`)
        masked_snapshot = "".join(chars)
        _mask_regex(chars, masked_snapshot, re.compile(r"(`+)([^`\n]+?)\1"))

        # Mask math spans inside Markdown too
        masked_snapshot = "".join(chars)
        _mask_regex(chars, masked_snapshot, re.compile(r"\$\$.*?\$\$", re.DOTALL))
        masked_snapshot = "".join(chars)
        _mask_regex(
            chars,
            masked_snapshot,
            re.compile(r"(?<!\\)\$[^$\n]+?(?<!\\)\$"),
        )

        # Mask HTML comments
        masked_snapshot = "".join(chars)
        _mask_regex(chars, masked_snapshot, re.compile(r"<!--.*?-->", re.DOTALL))

        # Mask URL target portion of Markdown links/images: [text](url) -> keep text
        masked_snapshot = "".join(chars)
        for m in re.finditer(r"\]\(([^)]*)\)", masked_snapshot):
            _mask_span(chars, m.start() + 1, m.end())

    return "".join(chars)


def _line_col_from_offset(text: str, offset: int) -> tuple[int, int]:
    """Convert a 0-based character offset into 1-based (line, column)."""
    line = text.count("\n", 0, offset) + 1
    last_nl = text.rfind("\n", 0, offset)
    col = offset + 1 if last_nl == -1 else offset - last_nl
    return line, col


def _get_line_snippet(lines: list[str], line_no: int) -> str | None:
    if 1 <= line_no <= len(lines):
        return lines[line_no - 1].strip()[:120]
    return None


def _match_case(original: str, replacement: str) -> str:
    """Apply basic capitalization pattern of original to replacement."""
    if original.isupper():
        return replacement.upper()
    if original[0].isupper():
        return replacement[0].upper() + replacement[1:]
    return replacement


def _check_uk_spelling(prose: str, orig_lines: list[str]) -> list[Issue]:
    issues: list[Issue] = []
    for match in re.finditer(r"\b[A-Za-z]+\b", prose):
        word = match.group(0)
        lower = word.lower()
        if lower in UK_TO_US_SPELLING:
            us_word = _match_case(word, UK_TO_US_SPELLING[lower])
            line_no, col_no = _line_col_from_offset(prose, match.start())
            issues.append(
                Issue(
                    code="EDITORIAL_UK_SPELLING",
                    category=Category.EDITORIAL,
                    severity=Severity.WARNING,
                    message=f"British English spelling '{word}' detected; use US English '{us_word}'.",
                    line=line_no,
                    column=col_no,
                    snippet=_get_line_snippet(orig_lines, line_no),
                    explanation="US English spelling conventions are preferred for consistency.",
                    suggestion=f"Replace '{word}' with '{us_word}'.",
                    source="editorial_heuristic",
                )
            )
    return issues


def _check_repeated_words(prose: str, orig_lines: list[str]) -> list[Issue]:
    issues: list[Issue] = []
    for match in re.finditer(r"\b([A-Za-z]+)[ \t]+(\1)\b", prose, re.IGNORECASE):
        line_no, col_no = _line_col_from_offset(prose, match.start())
        word = match.group(1)
        issues.append(
            Issue(
                code="EDITORIAL_REPEATED_WORD",
                category=Category.EDITORIAL,
                severity=Severity.WARNING,
                message=f"Repeated consecutive word '{match.group(0)}'.",
                line=line_no,
                column=col_no,
                snippet=_get_line_snippet(orig_lines, line_no),
                explanation="Consecutive duplicate words are usually unintentional typos.",
                suggestion=f"Replace '{match.group(0)}' with '{word}'.",
                source="editorial_heuristic",
            )
        )
    return issues


def _check_wordy_phrases(prose: str, orig_lines: list[str]) -> list[Issue]:
    issues: list[Issue] = []
    # Allow matching across spaces/newlines within the same paragraph
    for phrase, replacement in WORDY_PHRASES.items():
        pattern = re.compile(
            r"\b" + r"[ \t]+".join(re.escape(part) for part in phrase.split()) + r"\b",
            re.IGNORECASE,
        )
        for match in pattern.finditer(prose):
            line_no, col_no = _line_col_from_offset(prose, match.start())
            issues.append(
                Issue(
                    code="EDITORIAL_WORDY_PHRASE",
                    category=Category.EDITORIAL,
                    severity=Severity.INFO,
                    message=f"Wordy phrase '{match.group(0)}' can be tightened.",
                    line=line_no,
                    column=col_no,
                    snippet=_get_line_snippet(orig_lines, line_no),
                    explanation="Concise phrasing improves clarity and readability.",
                    suggestion=f"Consider replacing '{match.group(0)}' with '{replacement}'.",
                    source="editorial_heuristic",
                )
            )
    return issues


def _split_sentences(prose: str) -> list[tuple[str, int]]:
    """Split prose into (sentence_text, start_offset) tuples."""
    sentences: list[tuple[str, int]] = []
    # Split on blank lines first so headings/paragraphs don't merge.
    for para_match in re.finditer(r"[^\n]+(?:\n(?![ \t]*\n)[^\n]+)*", prose):
        para = para_match.group(0)
        para_start = para_match.start()
        if not para.replace(MASK_CHAR, "").strip():
            continue

        sent_start = 0
        i = 0
        while i < len(para):
            if para[i] in ".!?":
                # Check if this is part of an abbreviation or decimal number
                before = para[:i]
                prev_word_m = re.search(r"([A-Za-z.]+)$", before)
                prev_word = prev_word_m.group(1).lower() if prev_word_m else ""
                next_char = para[i + 1] if i + 1 < len(para) else ""
                is_decimal = (
                    para[i] == "."
                    and i > 0
                    and para[i - 1].isdigit()
                    and next_char.isdigit()
                )
                is_abbrev = para[i] == "." and (
                    prev_word in _ABBREVIATIONS
                    or (len(prev_word) == 1 and prev_word.isalpha())
                )
                if not is_decimal and not is_abbrev and (i + 1 == len(para) or next_char.isspace()):
                    segment = para[sent_start : i + 1]
                    cleaned = segment.replace(MASK_CHAR, " ").strip()
                    if cleaned:
                        # Find first non-whitespace, non-mask char offset
                        lead = len(segment) - len(segment.lstrip(" \t\r\n" + MASK_CHAR))
                        sentences.append((cleaned, para_start + sent_start + lead))
                    sent_start = i + 1
            i += 1

        # Trailing sentence fragment
        if sent_start < len(para):
            segment = para[sent_start:]
            cleaned = segment.replace(MASK_CHAR, " ").strip()
            if cleaned:
                lead = len(segment) - len(segment.lstrip(" \t\r\n" + MASK_CHAR))
                sentences.append((cleaned, para_start + sent_start + lead))

    return sentences


def _check_sentences_and_passive(prose: str, orig_lines: list[str]) -> list[Issue]:
    issues: list[Issue] = []
    sentences = _split_sentences(prose)
    passive_count = 0

    for sent_text, offset in sentences:
        words = re.findall(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*", sent_text)
        word_count = len(words)
        if word_count > _LONG_SENTENCE_WORD_LIMIT:
            line_no, col_no = _line_col_from_offset(prose, offset)
            issues.append(
                Issue(
                    code="EDITORIAL_LONG_SENTENCE",
                    category=Category.EDITORIAL,
                    severity=Severity.WARNING,
                    message=f"Long sentence ({word_count} words); consider splitting for clarity.",
                    line=line_no,
                    column=col_no,
                    snippet=_get_line_snippet(orig_lines, line_no),
                    explanation=(
                        f"Sentences longer than {_LONG_SENTENCE_WORD_LIMIT} words can be "
                        "difficult for readers to parse."
                    ),
                    suggestion="Break this sentence into two or more shorter sentences.",
                    source="editorial_heuristic",
                )
            )
        if _PASSIVE_VOICE_RE.search(sent_text):
            passive_count += 1

    if len(sentences) >= _MIN_SENTENCES_FOR_PASSIVE_WARNING:
        ratio = passive_count / len(sentences)
        if ratio > _PASSIVE_RATIO_THRESHOLD:
            pct = round(ratio * 100)
            issues.append(
                Issue(
                    code="EDITORIAL_PASSIVE_VOICE",
                    category=Category.EDITORIAL,
                    severity=Severity.INFO,
                    message=(
                        f"High passive-voice density detected ({passive_count}/{len(sentences)} "
                        f"sentences, ~{pct}%)."
                    ),
                    line=1,
                    column=1,
                    snippet=_get_line_snippet(orig_lines, 1),
                    explanation="Excessive passive voice can make prose feel indirect or wordy.",
                    suggestion="Convert some passive constructions to active voice where appropriate.",
                    source="editorial_heuristic",
                )
            )

    return issues


def _check_spacing_glitches(prose: str, orig_lines: list[str]) -> list[Issue]:
    issues: list[Issue] = []
    offset = 0
    for line_idx, line in enumerate(prose.splitlines(keepends=True), start=1):
        line_body = line.rstrip("\r\n")
        stripped = line_body.lstrip(" \t")
        is_table_row = stripped.startswith("|")

        # Double spaces between non-whitespace, non-mask characters
        if not is_table_row:
            for m in re.finditer(r"([^\s\x00])([ ]{2,})([^\s\x00])", line_body):
                col = m.start(2) + 1
                issues.append(
                    Issue(
                        code="EDITORIAL_DOUBLE_SPACE",
                        category=Category.EDITORIAL,
                        severity=Severity.INFO,
                        message="Multiple consecutive spaces detected in prose.",
                        line=line_idx,
                        column=col,
                        snippet=_get_line_snippet(orig_lines, line_idx),
                        explanation="Standard modern typography uses a single space between words and sentences.",
                        suggestion="Replace multiple spaces with a single space.",
                        source="editorial_heuristic",
                    )
                )

        # Missing space after period: e.g. "word.Next"
        for m in re.finditer(r"([A-Za-z]{2,})\.([A-Z][a-z]+)", line_body):
            before_word = m.group(1).lower()
            if before_word in _ABBREVIATIONS:
                continue
            col = m.start() + len(m.group(1)) + 1
            issues.append(
                Issue(
                    code="EDITORIAL_MISSING_SPACE_AFTER_PERIOD",
                    category=Category.EDITORIAL,
                    severity=Severity.WARNING,
                    message=f"Missing space after period in '{m.group(0)}'.",
                    line=line_idx,
                    column=col,
                    snippet=_get_line_snippet(orig_lines, line_idx),
                    explanation="Sentences should be separated by a space after the terminal period.",
                    suggestion=f"Change '{m.group(0)}' to '{m.group(1)}. {m.group(2)}'.",
                    source="editorial_heuristic",
                )
            )

        offset += len(line)

    return issues


def _check_instructions(
    prose: str, orig_lines: list[str], instructions: str | None
) -> list[Issue]:
    if not instructions:
        return []

    issues: list[Issue] = []
    inst_lower = instructions.lower()

    no_contractions = bool(
        re.search(
            r"(?:no|avoid|without|do not use|don't use)\s+contractions\b",
            inst_lower,
        )
    )
    if no_contractions:
        for match in _CONTRACTIONS_RE.finditer(prose):
            line_no, col_no = _line_col_from_offset(prose, match.start())
            issues.append(
                Issue(
                    code="EDITORIAL_INSTRUCTION_VIOLATION",
                    category=Category.EDITORIAL,
                    severity=Severity.WARNING,
                    message=f"Contraction '{match.group(0)}' violates instruction to avoid contractions.",
                    line=line_no,
                    column=col_no,
                    snippet=_get_line_snippet(orig_lines, line_no),
                    explanation="Writing instructions prohibit contractions.",
                    suggestion=f"Expand '{match.group(0)}' into its full form.",
                    source="editorial_heuristic",
                )
            )

    no_first_person = bool(
        re.search(
            r"(?:no|avoid|without|do not use|don't use)\s+first[\s-]person\b",
            inst_lower,
        )
    )
    if no_first_person:
        for match in _FIRST_PERSON_RE.finditer(prose):
            line_no, col_no = _line_col_from_offset(prose, match.start())
            issues.append(
                Issue(
                    code="EDITORIAL_INSTRUCTION_VIOLATION",
                    category=Category.EDITORIAL,
                    severity=Severity.WARNING,
                    message=f"First-person pronoun '{match.group(0)}' violates writing instructions.",
                    line=line_no,
                    column=col_no,
                    snippet=_get_line_snippet(orig_lines, line_no),
                    explanation="Writing instructions prohibit first-person pronouns.",
                    suggestion="Rephrase in third person or passive/impersonal style.",
                    source="editorial_heuristic",
                )
            )

    no_second_person = bool(
        re.search(
            r"(?:no|avoid|without|do not use|don't use)\s+second[\s-]person\b",
            inst_lower,
        )
    )
    if no_second_person:
        for match in _SECOND_PERSON_RE.finditer(prose):
            line_no, col_no = _line_col_from_offset(prose, match.start())
            issues.append(
                Issue(
                    code="EDITORIAL_INSTRUCTION_VIOLATION",
                    category=Category.EDITORIAL,
                    severity=Severity.WARNING,
                    message=f"Second-person pronoun '{match.group(0)}' violates writing instructions.",
                    line=line_no,
                    column=col_no,
                    snippet=_get_line_snippet(orig_lines, line_no),
                    explanation="Writing instructions prohibit second-person pronouns.",
                    suggestion="Rephrase without directly addressing the reader.",
                    source="editorial_heuristic",
                )
            )

    no_exclamation = bool(
        re.search(
            r"(?:no|avoid|without|do not use|don't use)\s+exclamation\b",
            inst_lower,
        )
    )
    if no_exclamation:
        for match in re.finditer(r"!", prose):
            line_no, col_no = _line_col_from_offset(prose, match.start())
            issues.append(
                Issue(
                    code="EDITORIAL_INSTRUCTION_VIOLATION",
                    category=Category.EDITORIAL,
                    severity=Severity.WARNING,
                    message="Exclamation mark violates writing instructions.",
                    line=line_no,
                    column=col_no,
                    snippet=_get_line_snippet(orig_lines, line_no),
                    explanation="Writing instructions prohibit exclamation marks.",
                    suggestion="Replace '!' with a period.",
                    source="editorial_heuristic",
                )
            )

    return issues


def _run_heuristic_checks(
    text: str,
    *,
    instructions: str | None = None,
    doc_format: DocFormat = DocFormat.AUTO,
) -> list[Issue]:
    prose = _extract_prose(text, doc_format)
    orig_lines = text.splitlines()
    issues: list[Issue] = []
    issues.extend(_check_uk_spelling(prose, orig_lines))
    issues.extend(_check_repeated_words(prose, orig_lines))
    issues.extend(_check_wordy_phrases(prose, orig_lines))
    issues.extend(_check_sentences_and_passive(prose, orig_lines))
    issues.extend(_check_spacing_glitches(prose, orig_lines))
    issues.extend(_check_instructions(prose, orig_lines, instructions))
    issues.sort(key=lambda item: (item.line or 0, item.column or 0, item.code))
    return issues


def build_editorial_prompt(text: str, instructions: str | None = None) -> str:
    """Build a strict JSON editorial evaluation prompt for an LLM."""
    inst_block = ""
    if instructions:
        inst_block = (
            "\nAdditional writing instructions to verify adherence against:\n"
            f"{instructions.strip()}\n"
        )
    return (
        "You are an expert technical editor. Review the document below for:\n"
        "- Grammar, punctuation, and spelling\n"
        "- Clarity, conciseness, and flow\n"
        "- US English conventions\n"
        "- Sentence structure and readability\n"
        "- Adherence to any provided writing instructions\n"
        f"{inst_block}\n"
        "Respond with ONLY a strict JSON array of issue objects (no extra prose). "
        "Each object must contain:\n"
        '  "code": short UPPER_SNAKE_CASE identifier (e.g. "EDITORIAL_GRAMMAR"),\n'
        '  "severity": one of "critical", "error", "warning", "info",\n'
        '  "message": concise description of the issue,\n'
        '  "line": 1-based line number integer or null,\n'
        '  "column": 1-based column number integer or null,\n'
        '  "snippet": short excerpt or null,\n'
        '  "explanation": brief rationale or null,\n'
        '  "suggestion": actionable fix or null.\n\n'
        "If no editorial issues are found, return an empty JSON array: []\n\n"
        "Document:\n"
        f"{text}"
    )


def _strip_code_fences(raw: str) -> str:
    """Remove surrounding markdown code fences from a string if present."""
    stripped = raw.strip()
    fence_match = re.match(
        r"^```(?:json)?[ \t]*\r?\n(.*?)\r?\n?```$",
        stripped,
        re.DOTALL | re.IGNORECASE,
    )
    if fence_match:
        return fence_match.group(1).strip()
    return stripped


def _coerce_severity(value: Any) -> Severity:
    if isinstance(value, Severity):
        return value
    if isinstance(value, str):
        norm = value.strip().lower()
        for sev in Severity:
            if sev.value == norm:
                return sev
    return Severity.WARNING


def _coerce_optional_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int) and value >= 1:
        return value
    if isinstance(value, str) and value.strip().isdigit():
        parsed = int(value.strip())
        return parsed if parsed >= 1 else None
    return None


def parse_editorial_json(raw: str) -> list[Issue]:
    """Safely parse an LLM JSON response into a list of editorial Issue objects.

    Handles markdown code fences around JSON, dict wrappers with an ``issues``
    key, and malformed responses gracefully without raising.
    """
    if not isinstance(raw, str) or not raw.strip():
        return []

    candidate = _strip_code_fences(raw)
    data: Any = None

    for attempt in (candidate, raw.strip()):
        try:
            data = json.loads(attempt)
            break
        except json.JSONDecodeError:
            continue

    if data is None:
        # Try extracting first JSON array or object embedded in text
        for open_ch, close_ch in (("[", "]"), ("{", "}")):
            start = candidate.find(open_ch)
            end = candidate.rfind(close_ch)
            if start != -1 and end > start:
                try:
                    data = json.loads(candidate[start : end + 1])
                    break
                except json.JSONDecodeError:
                    continue

    if isinstance(data, dict) and isinstance(data.get("issues"), list):
        items = data["issues"]
    elif isinstance(data, list):
        items = data
    else:
        return []

    issues: list[Issue] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        message = item.get("message")
        if not isinstance(message, str) or not message.strip():
            continue
        code = item.get("code")
        if not isinstance(code, str) or not code.strip():
            code = "EDITORIAL_LLM_ISSUE"
        issues.append(
            Issue(
                code=code.strip(),
                category=Category.EDITORIAL,
                severity=_coerce_severity(item.get("severity")),
                message=message.strip(),
                line=_coerce_optional_int(item.get("line")),
                column=_coerce_optional_int(item.get("column")),
                snippet=item.get("snippet") if isinstance(item.get("snippet"), str) else None,
                explanation=(
                    item.get("explanation")
                    if isinstance(item.get("explanation"), str)
                    else None
                ),
                suggestion=(
                    item.get("suggestion")
                    if isinstance(item.get("suggestion"), str)
                    else None
                ),
                source="editorial_llm",
            )
        )
    return issues


def _call_openai(prompt: str, api_key: str, model: str | None = None) -> str:
    payload = {
        "model": model or "gpt-4o-mini",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
    }
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return str(body["choices"][0]["message"]["content"])


def _call_anthropic(prompt: str, api_key: str, model: str | None = None) -> str:
    payload = {
        "model": model or "claude-3-5-haiku-latest",
        "max_tokens": 2048,
        "messages": [{"role": "user", "content": prompt}],
    }
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return str(body["content"][0]["text"])


def _call_gemini(prompt: str, api_key: str, model: str | None = None) -> str:
    chosen_model = model or "gemini-2.0-flash"
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{chosen_model}:generateContent?key={api_key}"
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return str(body["candidates"][0]["content"]["parts"][0]["text"])


_PROVIDER_CONFIG: dict[str, tuple[str, Callable[[str, str, str | None], str]]] = {
    "openai": ("OPENAI_API_KEY", _call_openai),
    "anthropic": ("ANTHROPIC_API_KEY", _call_anthropic),
    "gemini": ("GEMINI_API_KEY", _call_gemini),
}


def evaluate_editorial(
    text: str,
    *,
    instructions: str | None = None,
    provider: str = "auto",
    model: str | None = None,
    doc_format: DocFormat = DocFormat.AUTO,
    llm_callable: Callable[[str], str] | None = None,
) -> ValidatorResult:
    """Evaluate editorial quality of prose in Markdown or LaTeX documents.

    Uses ``llm_callable`` if provided, otherwise checks the requested LLM
    ``provider`` (``"openai"``, ``"anthropic"``, ``"gemini"``, or ``"auto"``),
    falling back seamlessly to deterministic heuristic checks when no API key
    is available or when ``provider="heuristic"``.
    """
    resolved_format = _detect_format(text, doc_format)
    metadata: dict[str, Any] = {
        "doc_format": resolved_format.value,
        "instructions_provided": bool(instructions),
    }

    if llm_callable is not None:
        prompt = build_editorial_prompt(text, instructions=instructions)
        raw = llm_callable(prompt)
        issues = parse_editorial_json(raw)
        metadata["mode"] = "llm"
        metadata["provider"] = "callable"
        return ValidatorResult(
            validator="editorial",
            category=Category.EDITORIAL,
            issues=issues,
            metadata=metadata,
        )

    norm_provider = (provider or "auto").strip().lower()

    if norm_provider == "heuristic":
        issues = _run_heuristic_checks(
            text, instructions=instructions, doc_format=resolved_format
        )
        metadata["mode"] = "heuristic"
        metadata["provider"] = "heuristic"
        return ValidatorResult(
            validator="editorial",
            category=Category.EDITORIAL,
            issues=issues,
            metadata=metadata,
        )

    candidates: list[str]
    if norm_provider == "auto":
        candidates = ["openai", "anthropic", "gemini"]
    elif norm_provider in _PROVIDER_CONFIG:
        candidates = [norm_provider]
    else:
        issues = _run_heuristic_checks(
            text, instructions=instructions, doc_format=resolved_format
        )
        metadata["mode"] = "heuristic"
        metadata["provider"] = "heuristic"
        metadata["fallback_reason"] = f"Unknown provider '{provider}'"
        return ValidatorResult(
            validator="editorial",
            category=Category.EDITORIAL,
            issues=issues,
            metadata=metadata,
        )

    prompt = build_editorial_prompt(text, instructions=instructions)
    last_error: str | None = None
    for cand in candidates:
        env_var, adapter = _PROVIDER_CONFIG[cand]
        api_key = os.environ.get(env_var)
        if not api_key:
            continue
        try:
            raw = adapter(prompt, api_key, model)
            issues = parse_editorial_json(raw)
            metadata["mode"] = "llm"
            metadata["provider"] = cand
            if model:
                metadata["model"] = model
            return ValidatorResult(
                validator="editorial",
                category=Category.EDITORIAL,
                issues=issues,
                metadata=metadata,
            )
        except (urllib.error.URLError, KeyError, IndexError, ValueError, TimeoutError) as exc:
            last_error = f"{cand}: {exc}"

    issues = _run_heuristic_checks(
        text, instructions=instructions, doc_format=resolved_format
    )
    metadata["mode"] = "heuristic"
    metadata["provider"] = "heuristic"
    if last_error:
        metadata["fallback_reason"] = last_error
    elif norm_provider != "auto":
        env_var = _PROVIDER_CONFIG[norm_provider][0]
        metadata["fallback_reason"] = f"Missing API key {env_var}"
    return ValidatorResult(
        validator="editorial",
        category=Category.EDITORIAL,
        issues=issues,
        metadata=metadata,
    )
