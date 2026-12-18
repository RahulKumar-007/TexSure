"""Unit tests for the TexSure editorial validator."""

from __future__ import annotations

import json
import pytest

from texsure.models import Category, DocFormat, Severity
from texsure.validators.editorial import (
    build_editorial_prompt,
    evaluate_editorial,
    parse_editorial_json,
)


def _codes(result) -> list[str]:
    return [issue.code for issue in result.issues]


class TestHeuristicCleanDocs:
    def test_clean_markdown_has_no_issues(self) -> None:
        text = (
            "# Overview\n\n"
            "The system validates technical documents accurately. "
            "Authors receive clear feedback on grammar and style.\n"
        )
        res = evaluate_editorial(text, provider="heuristic", doc_format=DocFormat.MARKDOWN)
        assert res.validator == "editorial"
        assert res.category == Category.EDITORIAL
        assert res.metadata["mode"] == "heuristic"
        assert res.metadata["provider"] == "heuristic"
        assert res.issues == []

    def test_clean_latex_ignores_preamble_comments_and_math(self) -> None:
        text = (
            "\\documentclass{article}\n"
            "\\usepackage{amsmath}\n"
            "% colour behaviour the the\n"
            "\\begin{document}\n"
            "\\section{Introduction}\n"
            "The solver converges quickly for linear systems. "
            "Consider the equation $x_1 = x_2$ where values stay bounded.\n"
            "\\begin{equation}\n"
            "  f(x) = x^2\n"
            "\\end{equation}\n"
            "\\begin{verbatim}\n"
            "colour = 'red' # the the  double\n"
            "\\end{verbatim}\n"
            "\\end{document}\n"
        )
        res = evaluate_editorial(text, provider="heuristic", doc_format=DocFormat.AUTO)
        assert res.metadata["doc_format"] == "latex"
        assert res.issues == []

    def test_markdown_ignores_frontmatter_code_and_urls(self) -> None:
        text = (
            "---\n"
            "title: Colour Guide\n"
            "behaviour: analysed\n"
            "---\n\n"
            "Read the docs at [reference](https://example.org/colour/the-the.html).\n\n"
            "```python\n"
            "# colour behaviour analysed the the  spacing\n"
            "x = 'end.Start'\n"
            "```\n\n"
            "Inline `colour  the the` stays ignored.\n"
        )
        res = evaluate_editorial(text, provider="heuristic", doc_format=DocFormat.MARKDOWN)
        assert res.issues == []


class TestHeuristicChecks:
    def test_uk_spelling_detection_and_case_preservation(self) -> None:
        text = (
            "The colour scheme improves user behaviour.\n"
            "We analysed and optimised the centre organisation.\n"
            "Cancelled flights were labelled and travelled far.\n"
            "The programme updated its licence and defence rules.\n"
            "Summarised results stayed accurate.\n"
        )
        res = evaluate_editorial(text, provider="heuristic")
        uk_issues = [i for i in res.issues if i.code == "EDITORIAL_UK_SPELLING"]
        assert len(uk_issues) >= 10
        assert all(i.source == "editorial_heuristic" for i in uk_issues)
        assert all(i.severity == Severity.WARNING for i in uk_issues)

        # Check capitalized suggestion preservation
        cap_issue = next(i for i in uk_issues if "Cancelled" in i.message)
        assert "Canceled" in (cap_issue.suggestion or "")
        assert cap_issue.line == 3
        assert cap_issue.column == 1

        # Verify summarised -> summarized typo is fixed
        sum_issue = next(i for i in uk_issues if "Summarised" in i.message)
        assert "Summarized" in (sum_issue.suggestion or "")

    def test_repeated_word_detection(self) -> None:
        text = "This sentence has the the duplicate word.\nAlso Repeat repeat here."
        res = evaluate_editorial(text, provider="heuristic")
        reps = [i for i in res.issues if i.code == "EDITORIAL_REPEATED_WORD"]
        assert len(reps) == 2
        assert reps[0].line == 1
        assert reps[1].line == 2

    def test_long_sentence_detection(self) -> None:
        long_sent = " ".join(["word"] * 45) + "."
        res = evaluate_editorial(long_sent, provider="heuristic")
        long_issues = [i for i in res.issues if i.code == "EDITORIAL_LONG_SENTENCE"]
        assert len(long_issues) == 1
        assert "45 words" in long_issues[0].message
        assert long_issues[0].line == 1

    def test_wordy_phrase_detection(self) -> None:
        text = (
            "In order to finish, we acted due to the fact that "
            "at this point in time delays increased."
        )
        res = evaluate_editorial(text, provider="heuristic")
        wordy = [i for i in res.issues if i.code == "EDITORIAL_WORDY_PHRASE"]
        assert len(wordy) == 3

    def test_passive_voice_density_warning(self) -> None:
        text = (
            "The report was written by the team. "
            "The results were analyzed carefully. "
            "The figures were generated automatically. "
            "The final draft was reviewed twice."
        )
        res = evaluate_editorial(text, provider="heuristic")
        passive = [i for i in res.issues if i.code == "EDITORIAL_PASSIVE_VOICE"]
        assert len(passive) == 1
        assert passive[0].severity == Severity.INFO

    def test_spacing_glitches(self) -> None:
        text = "There are  two spaces here.\nThis ends here.Next sentence starts immediately."
        res = evaluate_editorial(text, provider="heuristic")
        codes = _codes(res)
        assert "EDITORIAL_DOUBLE_SPACE" in codes
        assert "EDITORIAL_MISSING_SPACE_AFTER_PERIOD" in codes

        missing_sp = next(
            i for i in res.issues if i.code == "EDITORIAL_MISSING_SPACE_AFTER_PERIOD"
        )
        assert missing_sp.line == 2

    def test_abbreviations_do_not_trigger_missing_space(self) -> None:
        text = "Use standard metrics, e.g. Accuracy, or ask Dr. Smith."
        res = evaluate_editorial(text, provider="heuristic")
        assert "EDITORIAL_MISSING_SPACE_AFTER_PERIOD" not in _codes(res)

    def test_markdown_table_alignment_does_not_trigger_double_space(self) -> None:
        text = "| Col A   | Col B   |\n| ------- | ------- |\n| value   | other   |\n"
        res = evaluate_editorial(text, provider="heuristic", doc_format=DocFormat.MARKDOWN)
        assert "EDITORIAL_DOUBLE_SPACE" not in _codes(res)


class TestInstructionAdherence:
    def test_no_contractions(self) -> None:
        text = "We don't think it's ready, and it won't pass."
        res = evaluate_editorial(
            text,
            instructions="Do not use contractions.",
            provider="heuristic",
        )
        inst = [i for i in res.issues if i.code == "EDITORIAL_INSTRUCTION_VIOLATION"]
        assert len(inst) == 3

    def test_avoid_first_person(self) -> None:
        text = "I believe our approach helps us ship faster."
        res = evaluate_editorial(
            text,
            instructions="Avoid first-person pronouns.",
            provider="heuristic",
        )
        inst = [i for i in res.issues if i.code == "EDITORIAL_INSTRUCTION_VIOLATION"]
        assert len(inst) == 3

    def test_avoid_second_person_and_exclamation(self) -> None:
        text = "You should check your settings!"
        res = evaluate_editorial(
            text,
            instructions="No second person. Avoid exclamation marks.",
            provider="heuristic",
        )
        inst = [i for i in res.issues if i.code == "EDITORIAL_INSTRUCTION_VIOLATION"]
        assert len(inst) == 3


class TestPromptAndJsonParsing:
    def test_build_editorial_prompt_includes_instructions(self) -> None:
        prompt = build_editorial_prompt("Sample text.", instructions="Use formal tone.")
        assert "Sample text." in prompt
        assert "Use formal tone." in prompt
        assert "JSON" in prompt

    def test_parse_plain_json_array(self) -> None:
        raw = json.dumps(
            [
                {
                    "code": "EDITORIAL_CLARITY",
                    "severity": "warning",
                    "message": "Rephrase passive clause.",
                    "line": 2,
                    "column": 5,
                    "snippet": "was done",
                    "explanation": "Active voice is clearer.",
                    "suggestion": "Use active voice.",
                }
            ]
        )
        issues = parse_editorial_json(raw)
        assert len(issues) == 1
        assert issues[0].code == "EDITORIAL_CLARITY"
        assert issues[0].category == Category.EDITORIAL
        assert issues[0].severity == Severity.WARNING
        assert issues[0].line == 2
        assert issues[0].column == 5
        assert issues[0].source == "editorial_llm"

    def test_parse_fenced_json_and_dict_wrapper(self) -> None:
        raw = (
            "```json\n"
            '{"issues": [{"code": "EDITORIAL_TONE", "severity": "unknown_level", '
            '"message": "Tone too casual.", "line": "4"}]}\n'
            "```"
        )
        issues = parse_editorial_json(raw)
        assert len(issues) == 1
        assert issues[0].code == "EDITORIAL_TONE"
        assert issues[0].severity == Severity.WARNING
        assert issues[0].line == 4

    def test_parse_malformed_json_gracefully(self) -> None:
        assert parse_editorial_json("") == []
        assert parse_editorial_json("Sorry, I cannot comply.") == []
        assert parse_editorial_json("```json\n{not valid\n```") == []
        assert parse_editorial_json('[{"missing_message": true}]') == []


class TestLLMIntegrationAndFallback:
    def test_llm_callable_injection(self) -> None:
        seen_prompts: list[str] = []

        def fake_llm(prompt: str) -> str:
            seen_prompts.append(prompt)
            return json.dumps(
                [
                    {
                        "code": "EDITORIAL_GRAMMAR",
                        "severity": "error",
                        "message": "Subject-verb disagreement.",
                        "line": 1,
                    }
                ]
            )

        res = evaluate_editorial(
            "The results shows improvement.",
            instructions="Check grammar strictly.",
            llm_callable=fake_llm,
        )
        assert len(seen_prompts) == 1
        assert "Check grammar strictly." in seen_prompts[0]
        assert res.metadata["mode"] == "llm"
        assert res.metadata["provider"] == "callable"
        assert len(res.issues) == 1
        assert res.issues[0].code == "EDITORIAL_GRAMMAR"
        assert res.issues[0].severity == Severity.ERROR

    def test_auto_provider_falls_back_to_heuristic_without_keys(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
            monkeypatch.delenv(var, raising=False)

        res = evaluate_editorial("The colour is nice.", provider="auto")
        assert res.metadata["mode"] == "heuristic"
        assert res.metadata["provider"] == "heuristic"
        assert "EDITORIAL_UK_SPELLING" in _codes(res)

    def test_explicit_provider_missing_key_falls_back_gracefully(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        res = evaluate_editorial("The colour is nice.", provider="openai")
        assert res.metadata["mode"] == "heuristic"
        assert "OPENAI_API_KEY" in res.metadata.get("fallback_reason", "")
        assert "EDITORIAL_UK_SPELLING" in _codes(res)
