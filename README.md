# PaperOrchestra (MVP)

LangGraph reproduction of [PaperOrchestra](https://arxiv.org/abs/2604.05018) — turn an idea + experimental log into a LaTeX manuscript.

## Architecture

5-agent pipeline orchestrated by LangGraph:

```
outline → (plotting || lit_review) → section_writing → assemble → refinement → END
```

| Agent | Backend | Role |
| --- | --- | --- |
| Outline | Gemini | Produce structured JSON outline (viz plan + lit search strategy + section bullets) |
| Plotting | Gemini + subprocess | Generate matplotlib code per figure, execute to PNG, 1 retry on failure |
| Literature Review | Claude (`claude-agent-sdk` subagent) | Web search + Semantic Scholar validation → citations + Intro + Related Work |
| Section Writing | Gemini | Draft abstract / method / experiments / conclusion in parallel |
| Refinement | Claude | Single-round critique + revise |

See `docs/plans/2026-04-15-paperorchestra-mvp-design.md` for full design.

## Setup

```bash
cd /home/fat/caill/PaperOrchestra
uv venv
uv pip install -e ".[dev]"
cp .env.example .env  # then fill in GEMINI_API_KEY + ANTHROPIC_API_KEY
```

## Run

```bash
.venv/bin/python -m paper_orchestra run --input examples/input.md --out ./out
```

Output:
- `./out/main.tex` — assembled + refined LaTeX
- `./out/refs.bib` — BibTeX entries
- `./out/figures/*.png` — generated figures
- `./out/outline.json`, `./out/reviews.json` — intermediate artifacts

Compile with `latexmk -pdf main.tex` (not done automatically in MVP).

## Tests

```bash
.venv/bin/pytest -v
```

Unit tests cover the pure-Python components (config, parser, assemble). The end-to-end smoke test (`tests/test_smoke.py`) requires `GEMINI_API_KEY` + `ANTHROPIC_API_KEY` in env and costs ~$0.5–$1.5 per run.

## Known Limitations (MVP)

- No VLM critic loop on generated figures (B-iteration)
- Single-round refinement (no iterative score comparison)
- No auto PDF compilation
- Uses deprecated `google-generativeai` SDK (warning is cosmetic; migration to `google-genai` planned)

## Input Format

Single markdown with YAML frontmatter + 3 H1 sections. See `examples/input.md` for a full example.
