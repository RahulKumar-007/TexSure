# TexSure

Unified document QA for **LaTeX**, **Markdown**, **mathematical notation**, and **editorial quality**.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

Optional LLM SDK extras (not required — built-in provider adapters use the standard library):

```bash
.venv/bin/pip install -e ".[llm]"
```

## CLI Usage

Validate a document (format auto-detected from extension):

```bash
.venv/bin/texsure validate paper.tex
.venv/bin/texsure validate notes.md --output json --out report.json
.venv/bin/texsure validate paper.tex --editorial heuristic --strict
.venv/bin/texsure validate paper.tex --instructions "Avoid first-person pronouns and contractions."
```

Common flags:
- `--format auto|latex|markdown`
- `--rubric path/to/rubric.yaml`
- `--output markdown|json`
- `--out <file>`
- `--editorial heuristic|auto|none|openai|anthropic|gemini`
- `--instructions "<text>"`
- `--pandoc` / `--no-tectonic` / `--no-markdownlint`
- `--strict` (exit code `1` if the report fails)

Inspect the active rubric or run the benchmark:

```bash
.venv/bin/texsure rubric
.venv/bin/texsure benchmark --manifest dataset/manifest.json --output markdown
```

## Validators

| Category | Module | Checks |
|---|---|---|
| `latex` | `texsure.validators.latex` | Brace matching, environments, math delimiters, `\left`/`\right`, `\frac`/subscripts, deprecated `$$`, optional `tectonic`/`pandoc` |
| `markdown` | `texsure.validators.markdown` | Code fences, heading hierarchy, lists, emphasis, links, optional `markdownlint` |
| `math_notation` | `texsure.validators.math_notation` | Bare operators (`sin`, `log`, `lim`), symbol consistency, ASCII math operators, unbraced subscripts |
| `editorial` | `texsure.validators.editorial` | US English spelling, repeated words, long sentences, wordy phrases, spacing, instruction adherence, optional LLM review (`openai`, `anthropic`, `gemini`) |

## Rubric Customization

The bundled rubric lives at `src/texsure/rubrics/default.yaml` with weights summing to `1.0`:
- `latex`: `0.30`
- `markdown`: `0.20`
- `math_notation`: `0.25`
- `editorial`: `0.25`

Copy and modify the YAML file, then pass `--rubric custom.yaml` to customize `pass_threshold`, category `weight`, `max_score`, and per-severity `penalties`.

## Benchmark & Tests

```bash
.venv/bin/pytest -v
.venv/bin/python dataset/benchmark.py
```
