# PaperOrchestra

LangGraph reproduction of [PaperOrchestra](https://arxiv.org/abs/2604.05018) — turn an idea + experimental log into a LaTeX manuscript.

## Architecture

6-node pipeline orchestrated by LangGraph:

```
outline → (plotting || lit_review) → section_writing → assemble → refinement → END
```

| Agent | Backend | Role |
| --- | --- | --- |
| Outline | Gemini | Structured JSON outline (viz plan + lit search strategy + section bullets) |
| Plotting | Gemini code-gen / Nano Banana 2 Pro | Data plots via matplotlib; conceptual diagrams via AI image generation. VLM critic loop for quality |
| Literature Review | Claude (`claude-agent-sdk` subagent) | Web search + Semantic Scholar validation → citations + Intro + Related Work |
| Section Writing | Gemini ×4 parallel | Draft abstract / method / experiments / conclusion |
| Assemble | Pure Python | Glue all sections into LaTeX with `\includegraphics` figure environments |
| Refinement | Claude ×N rounds | Multi-round critique + revise with score-based accept/revert |

See `docs/harness.md` for full system documentation (prompts, checklists, data flow).

## Setup

```bash
cd /home/fat/caill/PaperOrchestra
uv venv
uv pip install -e ".[dev]"
cp .env.example .env  # fill in keys (see below)
```

**Required `.env` variables:**

```
GEMINI_API_KEY=...
ANTHROPIC_API_KEY=...                          # or Nebula AI key
ANTHROPIC_BASE_URL=https://llm.ai-nebula.com   # if using Nebula proxy
```

**Optional:**

```
SEMANTIC_SCHOLAR_API_KEY=    # higher rate limits for citation validation
```

## Run

```bash
.venv/bin/python -m paper_orchestra run --input examples/input.md --out ./out
```

Output:
- `./out/main.tex` — full LaTeX manuscript (refined)
- `./out/main.pdf` — compiled PDF (if `latexmk` installed and `compile_pdf: true` in config)
- `./out/refs.bib` — BibTeX entries
- `./out/figures/*.png` — generated figures (with `\includegraphics` references in tex)
- `./out/outline.json`, `./out/reviews.json` — intermediate artifacts

## Key Features

**Multi-round Refinement** — Claude critiques and revises up to `refinement_rounds` (default 3) iterations. Revisions accepted only when total score improves; rejected rounds revert to best version.

**Dual Figure Generation** — Data plots use Gemini code-gen → matplotlib → subprocess execution. Conceptual diagrams use Nano Banana 2 Pro (`gemini-3-pro-image-preview`) AI image generation. Both paths include VLM (Gemini Vision) quality critic with issue-driven re-generation.

**PDF Auto-Compilation** — Runs `latexmk -pdf` after assembly. Gracefully skips if latexmk not installed.

**Gemini Resilience** — Direct API call first; automatic fallback to Cloudflare Worker proxy on failure.

## Configuration

`config.yaml`:

```yaml
models:
  gemini: "gemini-3.1-pro-preview"
  gemini_fast: "gemini-3-flash-preview"
  gemini_image: "gemini-3-pro-image-preview"   # Nano Banana 2 Pro
  claude: "claude-sonnet-4-6"
  claude_skill: "claude-sonnet-4-6"
limits:
  max_citations: 50
  max_plot_retries: 1
  refinement_rounds: 3
  vlm_critique_retries: 1
  compile_pdf: true
verbose: true
```

## Tests

```bash
.venv/bin/pytest -v
```

12 unit tests cover config, parser, assemble, refinement logic, and compile_pdf fallback. The smoke test (`tests/test_smoke.py`) requires API keys and costs ~$1–3 per run.

## Input Format

Single markdown with YAML frontmatter + 3 H1 sections. See `examples/input.md`.

```markdown
---
venue: neurips
title: "My Paper Title"
---

# Idea Summary
...

# Experimental Log
## Table 1: ...
| Method | Metric |
| --- | --- |
...

# Figures Info
## fig1: architecture
[conceptual] description...

## fig2: training_curve
[plot] description...
```
