# PaperOrchestra MVP Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build an MVP LangGraph reproduction of Google's PaperOrchestra (arXiv:2604.05018) — a 5-agent pipeline that turns an idea summary + experimental log into a submission-ready LaTeX manuscript.

**Architecture:** LangGraph orchestrates 5 agents (Outline, Plotting, Literature Review, Section Writing, Refinement). Outline runs first; Plotting and Literature Review run in parallel; Section Writing consumes both; Refinement does a single critique-and-revise pass; an Assemble step writes the final LaTeX directory. Outline / Plotting / Section Writing use Gemini; Literature Review uses Claude via `claude_agent_sdk` with web search + Semantic Scholar tools; Refinement uses Claude via the Anthropic SDK.

**Tech Stack:** Python 3.11+, uv (package manager), LangGraph, google-generativeai (Gemini), anthropic (Claude direct), claude-agent-sdk (Lit Review subagent), pydantic v2, tenacity, matplotlib/seaborn, pytest, httpx, pyyaml.

**Design ref:** `docs/plans/2026-04-15-paperorchestra-mvp-design.md`

**Working dir:** `/home/fat/caill/PaperOrchestra/` (use absolute paths in all commands).

**Testing philosophy:** TDD for pure-Python components (config, parser, assemble). LLM-driven agents get an implementation + a single end-to-end smoke test (not mocked). This matches the design's stated preference and avoids brittle mocks.

---

## Task 0: Project scaffold

**Files:**
- Create: `/home/fat/caill/PaperOrchestra/pyproject.toml`
- Create: `/home/fat/caill/PaperOrchestra/.gitignore`
- Create: `/home/fat/caill/PaperOrchestra/.env.example`
- Create: `/home/fat/caill/PaperOrchestra/README.md`
- Create: `/home/fat/caill/PaperOrchestra/paper_orchestra/__init__.py`
- Create: `/home/fat/caill/PaperOrchestra/paper_orchestra/agents/__init__.py`
- Create: `/home/fat/caill/PaperOrchestra/paper_orchestra/llm/__init__.py`
- Create: `/home/fat/caill/PaperOrchestra/tests/__init__.py`
- Create: `/home/fat/caill/PaperOrchestra/examples/.gitkeep`

**Step 1: Init git**

```bash
cd /home/fat/caill/PaperOrchestra && git init -b main
```

**Step 2: Write `.gitignore`**

```
.venv/
__pycache__/
*.pyc
.pytest_cache/
.env
out/
tmp/
*.log
.DS_Store
```

**Step 3: Write `pyproject.toml`**

```toml
[project]
name = "paper-orchestra"
version = "0.1.0"
description = "MVP LangGraph reproduction of PaperOrchestra"
requires-python = ">=3.11"
dependencies = [
    "langgraph>=0.2",
    "google-generativeai>=0.8",
    "anthropic>=0.40",
    "claude-agent-sdk>=0.1",
    "pydantic>=2.7",
    "tenacity>=9.0",
    "pyyaml>=6.0",
    "python-dotenv>=1.0",
    "matplotlib>=3.9",
    "seaborn>=0.13",
    "pandas>=2.2",
    "httpx>=0.27",
    "tqdm>=4.66",
]

[project.optional-dependencies]
dev = ["pytest>=8.0", "pytest-asyncio>=0.23"]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.pytest.ini_options]
testpaths = ["tests"]
asyncio_mode = "auto"
```

**Step 4: Write `.env.example`**

```
GEMINI_API_KEY=your-gemini-api-key
ANTHROPIC_API_KEY=sk-ant-...
# Optional, for Semantic Scholar API rate limits
SEMANTIC_SCHOLAR_API_KEY=
```

**Step 5: Write `README.md` (minimal)**

```markdown
# PaperOrchestra (MVP)

LangGraph reproduction of [PaperOrchestra](https://arxiv.org/abs/2604.05018) — turn an idea + experimental log into a LaTeX manuscript.

## Setup

```bash
cd /home/fat/caill/PaperOrchestra
uv venv
.venv/bin/uv pip install -e ".[dev]"
cp .env.example .env  # then fill in keys
```

## Run

```bash
.venv/bin/python -m paper_orchestra run --input examples/input.md --out ./out
```

See `docs/plans/2026-04-15-paperorchestra-mvp-design.md` for design.
```

**Step 6: Create empty package files**

Create `paper_orchestra/__init__.py`, `paper_orchestra/agents/__init__.py`, `paper_orchestra/llm/__init__.py`, `tests/__init__.py` — all empty. Create `examples/.gitkeep` empty.

**Step 7: Create venv and install**

```bash
cd /home/fat/caill/PaperOrchestra && uv venv && .venv/bin/uv pip install -e ".[dev]"
```

Expected: install completes without errors. If `claude-agent-sdk` not on PyPI yet, fall back to:
```bash
.venv/bin/uv pip install "claude-agent-sdk @ git+https://github.com/anthropics/claude-agent-sdk-python"
```

**Step 8: Verify**

```bash
cd /home/fat/caill/PaperOrchestra && .venv/bin/python -c "import langgraph, anthropic, google.generativeai, pydantic; print('ok')"
```
Expected: `ok`

**Step 9: Commit**

```bash
cd /home/fat/caill/PaperOrchestra && git add -A && git commit -m "chore: project scaffold (uv + deps + dirs)"
```

---

## Task 1: Config module (TDD)

**Files:**
- Create: `/home/fat/caill/PaperOrchestra/config.yaml`
- Create: `/home/fat/caill/PaperOrchestra/paper_orchestra/config.py`
- Test: `/home/fat/caill/PaperOrchestra/tests/test_config.py`

**Step 1: Write `config.yaml`**

```yaml
models:
  gemini: "gemini-3-pro-latest"
  gemini_fast: "gemini-flash-latest"
  claude: "claude-sonnet-4-6"
  claude_skill: "claude-sonnet-4-6"
limits:
  max_citations: 50
  max_plot_retries: 1
  refinement_rounds: 1
  semantic_scholar_timeout: 30
  llm_max_retries: 3
verbose: true
```

**Step 2: Write the failing test** (`tests/test_config.py`)

```python
from pathlib import Path
import tempfile
import textwrap
from paper_orchestra.config import load_config, Config


def test_load_config_from_yaml():
    yaml_text = textwrap.dedent("""
    models:
      gemini: "gemini-3-pro-latest"
      gemini_fast: "gemini-flash-latest"
      claude: "claude-sonnet-4-6"
      claude_skill: "claude-sonnet-4-6"
    limits:
      max_citations: 50
      max_plot_retries: 1
      refinement_rounds: 1
      semantic_scholar_timeout: 30
      llm_max_retries: 3
    verbose: true
    """)
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        f.write(yaml_text)
        path = Path(f.name)
    cfg = load_config(path)
    assert isinstance(cfg, Config)
    assert cfg.models.gemini == "gemini-3-pro-latest"
    assert cfg.limits.max_citations == 50
    assert cfg.verbose is True


def test_default_config_path():
    cfg = load_config()
    assert cfg.models.claude.startswith("claude")
```

**Step 3: Run — expect FAIL**

```bash
cd /home/fat/caill/PaperOrchestra && .venv/bin/pytest tests/test_config.py -v
```
Expected: `ImportError: cannot import name 'load_config'`

**Step 4: Implement** (`paper_orchestra/config.py`)

```python
"""Config loader for PaperOrchestra."""
from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel, ConfigDict


class Models(BaseModel):
    gemini: str
    gemini_fast: str
    claude: str
    claude_skill: str


class Limits(BaseModel):
    max_citations: int = 50
    max_plot_retries: int = 1
    refinement_rounds: int = 1
    semantic_scholar_timeout: int = 30
    llm_max_retries: int = 3


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")
    models: Models
    limits: Limits = Limits()
    verbose: bool = False


_DEFAULT_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


def load_config(path: Optional[Path] = None) -> Config:
    p = Path(path) if path else _DEFAULT_PATH
    with open(p, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return Config.model_validate(data)
```

**Step 5: Run — expect PASS**

```bash
cd /home/fat/caill/PaperOrchestra && .venv/bin/pytest tests/test_config.py -v
```
Expected: 2 passed.

**Step 6: Commit**

```bash
cd /home/fat/caill/PaperOrchestra && git add -A && git commit -m "feat(config): yaml-backed Config with pydantic validation"
```

---

## Task 2: Parser (single markdown → sections, TDD)

**Files:**
- Create: `/home/fat/caill/PaperOrchestra/paper_orchestra/parser.py`
- Test: `/home/fat/caill/PaperOrchestra/tests/test_parser.py`
- Create: `/home/fat/caill/PaperOrchestra/examples/input.md` (sample for smoke test)

**Step 1: Write the failing test**

```python
import textwrap
from paper_orchestra.parser import parse_input, ParsedInput


def test_parse_basic():
    md = textwrap.dedent("""
    ---
    venue: neurips
    title: My Paper
    ---

    # Idea Summary

    Core method description here.

    # Experimental Log

    ## Table 1

    | Method | Acc |
    | --- | --- |
    | ours | 0.9 |

    # Figures Info

    ## fig1: arch
    [conceptual] description
    """).strip()
    parsed = parse_input(md)
    assert isinstance(parsed, ParsedInput)
    assert parsed.venue == "neurips"
    assert parsed.title == "My Paper"
    assert "Core method" in parsed.idea_summary
    assert "Table 1" in parsed.experimental_log
    assert "fig1" in parsed.figures_info


def test_parse_missing_section_raises():
    md = "---\nvenue: neurips\n---\n\n# Idea Summary\n\nfoo"
    try:
        parse_input(md)
    except ValueError as e:
        assert "Experimental Log" in str(e)
        return
    assert False, "should have raised"
```

**Step 2: Run — expect FAIL**

```bash
cd /home/fat/caill/PaperOrchestra && .venv/bin/pytest tests/test_parser.py -v
```

**Step 3: Implement** (`paper_orchestra/parser.py`)

```python
"""Parse single-markdown input into structured sections."""
import re
from dataclasses import dataclass

import yaml

_FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n", re.DOTALL)


@dataclass
class ParsedInput:
    venue: str
    title: str
    idea_summary: str
    experimental_log: str
    figures_info: str


_REQUIRED_SECTIONS = ["Idea Summary", "Experimental Log", "Figures Info"]


def parse_input(md: str) -> ParsedInput:
    fm_match = _FRONTMATTER_RE.match(md)
    if not fm_match:
        raise ValueError("missing YAML frontmatter (--- venue: ... ---)")
    fm = yaml.safe_load(fm_match.group(1)) or {}
    body = md[fm_match.end():]

    sections: dict[str, str] = {}
    current = None
    buf: list[str] = []
    for line in body.splitlines():
        m = re.match(r"^# (.+)$", line)
        if m:
            if current is not None:
                sections[current] = "\n".join(buf).strip()
            current = m.group(1).strip()
            buf = []
        else:
            buf.append(line)
    if current is not None:
        sections[current] = "\n".join(buf).strip()

    for required in _REQUIRED_SECTIONS:
        if required not in sections:
            raise ValueError(f"missing required section: # {required}")

    return ParsedInput(
        venue=fm.get("venue", "neurips"),
        title=fm.get("title", "Untitled"),
        idea_summary=sections["Idea Summary"],
        experimental_log=sections["Experimental Log"],
        figures_info=sections["Figures Info"],
    )
```

**Step 4: Run — expect PASS**

```bash
cd /home/fat/caill/PaperOrchestra && .venv/bin/pytest tests/test_parser.py -v
```
Expected: 2 passed.

**Step 5: Write `examples/input.md`** (sample for smoke test later)

```markdown
---
venue: neurips
title: "Adaptive Retrieval-Augmented Reasoning for Long-Context QA"
---

# Idea Summary

We propose ARAR (Adaptive Retrieval-Augmented Reasoning), a method that dynamically decides when to retrieve external context during multi-hop question answering. The core insight is that not every reasoning step requires retrieval: a routing module predicts retrieval necessity per step, reducing latency by ~40% while maintaining accuracy. Theoretically, this is an instance of conditional computation applied to retrieval-augmented generation.

# Experimental Log

## Table 1: Main results on HotpotQA / 2WikiMultiHop

| Method | HotpotQA EM | 2Wiki EM | Avg latency (s) |
| --- | --- | --- | --- |
| Baseline RAG | 51.2 | 47.3 | 2.4 |
| Always-retrieve | 53.1 | 49.0 | 2.6 |
| ARAR (ours) | 55.7 | 51.4 | 1.5 |

## Observation: Ablation on routing module

Removing the routing module (always retrieve) drops EM by 2.6 points on HotpotQA and increases latency 73%. Replacing the learned router with random gating keeps latency low but EM drops 4.1 points.

## Observation: Training curve

Training loss converges in ~3 epochs; validation EM plateaus at epoch 4 then slightly degrades — early stopping at epoch 4.

# Figures Info

## fig1: architecture
[conceptual] System diagram with three modules: Question Encoder, Routing Module (binary gate), Retrieval-Augmented Decoder. Arrows show conditional flow: encoder output → router → (retrieve|skip) → decoder.

## fig2: training_curve
[plot] Training loss (left axis) and validation EM (right axis) vs epoch (1-6) on HotpotQA. Two y-axes, shared x-axis.

## fig3: latency_accuracy_tradeoff
[plot] Scatter of latency (x, seconds) vs HotpotQA EM (y) for the three methods. Annotate each point with method name.
```

**Step 6: Commit**

```bash
cd /home/fat/caill/PaperOrchestra && git add -A && git commit -m "feat(parser): single-markdown input parser + sample example"
```

---

## Task 3: State definition

**Files:**
- Create: `/home/fat/caill/PaperOrchestra/paper_orchestra/state.py`

**Step 1: Implement** (`paper_orchestra/state.py`)

```python
"""LangGraph State for the paper-writing pipeline."""
from pathlib import Path
from typing import Annotated, Any, TypedDict

from pydantic import BaseModel


class FigureArtifact(BaseModel):
    name: str
    path: str  # relative to output_dir
    caption: str


class Citation(BaseModel):
    key: str
    title: str
    authors: list[str]
    year: int | None = None
    venue: str | None = None
    abstract: str | None = None
    relevance: str | None = None


class PaperState(TypedDict, total=False):
    # Inputs (immutable across the run)
    title: str
    venue: str
    idea_summary: str
    experimental_log: str
    figures_info: str
    output_dir: str  # str (Path serializes poorly through LangGraph)

    # Outline
    outline: dict[str, Any]

    # Plotting
    figures: list[FigureArtifact]

    # Literature Review
    citations: list[Citation]
    bibtex: str
    intro_section: str
    related_work_section: str

    # Section Writing
    sections: dict[str, str]  # abstract / method / experiments / conclusion

    # Refinement
    final_tex: str
    review_feedback: dict[str, Any]
```

**Step 2: Sanity-check import**

```bash
cd /home/fat/caill/PaperOrchestra && .venv/bin/python -c "from paper_orchestra.state import PaperState, FigureArtifact, Citation; print('ok')"
```
Expected: `ok`

**Step 3: Commit**

```bash
cd /home/fat/caill/PaperOrchestra && git add -A && git commit -m "feat(state): LangGraph PaperState TypedDict + artifact models"
```

---

## Task 4: Gemini LLM wrapper

**Files:**
- Create: `/home/fat/caill/PaperOrchestra/paper_orchestra/llm/gemini.py`

**Step 1: Implement** (`paper_orchestra/llm/gemini.py`)

```python
"""Thin async Gemini wrapper with retry."""
import logging
import os
from typing import Type, TypeVar

import google.generativeai as genai
from pydantic import BaseModel
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_INITIALIZED = False


def _ensure_init():
    global _INITIALIZED
    if _INITIALIZED:
        return
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not set in env")
    genai.configure(api_key=api_key)
    _INITIALIZED = True


@retry(
    retry=retry_if_exception_type(Exception),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, min=2, max=30),
    reraise=True,
)
async def gemini_generate(
    model: str,
    prompt: str,
    system: str | None = None,
    response_schema: Type[T] | None = None,
    temperature: float = 0.5,
) -> str | T:
    """Generate text from Gemini, optionally with structured pydantic output."""
    _ensure_init()
    gen_kwargs: dict = {"temperature": temperature}
    if response_schema is not None:
        gen_kwargs["response_mime_type"] = "application/json"
        gen_kwargs["response_schema"] = response_schema

    m = genai.GenerativeModel(model_name=model, system_instruction=system)
    logger.debug("[gemini] model=%s prompt_len=%d", model, len(prompt))
    resp = await m.generate_content_async(prompt, generation_config=gen_kwargs)
    text = resp.text
    if response_schema is not None:
        return response_schema.model_validate_json(text)
    return text
```

**Step 2: Sanity-check import**

```bash
cd /home/fat/caill/PaperOrchestra && .venv/bin/python -c "from paper_orchestra.llm.gemini import gemini_generate; print('ok')"
```

**Step 3: Commit**

```bash
cd /home/fat/caill/PaperOrchestra && git add -A && git commit -m "feat(llm): async Gemini wrapper with tenacity retry + structured output"
```

---

## Task 5: Claude direct LLM wrapper

**Files:**
- Create: `/home/fat/caill/PaperOrchestra/paper_orchestra/llm/claude.py`

**Step 1: Implement** (`paper_orchestra/llm/claude.py`)

```python
"""Thin async Claude wrapper using anthropic SDK."""
import logging
import os

from anthropic import AsyncAnthropic
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

logger = logging.getLogger(__name__)

_CLIENT: AsyncAnthropic | None = None


def _client() -> AsyncAnthropic:
    global _CLIENT
    if _CLIENT is None:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY not set in env")
        _CLIENT = AsyncAnthropic()
    return _CLIENT


@retry(
    retry=retry_if_exception_type(Exception),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, min=2, max=30),
    reraise=True,
)
async def claude_generate(
    model: str,
    prompt: str,
    system: str | None = None,
    max_tokens: int = 8192,
    temperature: float = 0.5,
) -> str:
    """Generate text from Claude. Returns concatenated text content."""
    c = _client()
    logger.debug("[claude] model=%s prompt_len=%d", model, len(prompt))
    msg = await c.messages.create(
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
        system=system or "You are a helpful assistant.",
        messages=[{"role": "user", "content": prompt}],
    )
    return "".join(block.text for block in msg.content if hasattr(block, "text"))
```

**Step 2: Sanity-check import**

```bash
cd /home/fat/caill/PaperOrchestra && .venv/bin/python -c "from paper_orchestra.llm.claude import claude_generate; print('ok')"
```

**Step 3: Commit**

```bash
cd /home/fat/caill/PaperOrchestra && git add -A && git commit -m "feat(llm): async Claude wrapper using anthropic SDK"
```

---

## Task 6: Outline Agent

**Files:**
- Create: `/home/fat/caill/PaperOrchestra/paper_orchestra/agents/outline.py`

**Step 1: Implement**

```python
"""Outline Agent — synthesize idea + experiments → structured JSON outline."""
import logging
from typing import Any

from pydantic import BaseModel, Field

from paper_orchestra.config import Config
from paper_orchestra.llm.gemini import gemini_generate
from paper_orchestra.state import PaperState

logger = logging.getLogger(__name__)


class VisualizationItem(BaseModel):
    name: str
    type: str = Field(description='one of: "plot" | "conceptual"')
    description: str
    data_source: str = Field(description="reference to which experimental_log block")


class LitSearchStrategy(BaseModel):
    macro_queries: list[str] = Field(description="broad context queries for Introduction")
    micro_queries: list[str] = Field(description="methodology-cluster queries for Related Work")


class SectionPlan(BaseModel):
    name: str
    bullets: list[str]
    cite_hints: list[str] = []


class Outline(BaseModel):
    visualization_plan: list[VisualizationItem]
    lit_search_strategy: LitSearchStrategy
    sections: list[SectionPlan]


_PROMPT = """You are the Outline Agent for an automated paper writing pipeline.

Given an idea summary, an experimental log, and figure descriptions, produce a structured JSON outline that downstream agents will consume.

Required JSON shape (pydantic):
- visualization_plan: list of figures to generate. type is "plot" (data-driven) or "conceptual" (architecture diagram). data_source references which table/observation in the log.
- lit_search_strategy: macro_queries (broad context for Introduction, ~3-5 queries) and micro_queries (specific methodology clusters for Related Work, ~5-8 queries).
- sections: ordered list of {{abstract, introduction, related_work, method, experiments, conclusion}}, each with 4-8 content bullets and optional cite_hints (placeholder citation keys like "smith2023retrieval").

Venue: {venue}
Paper title: {title}

# Idea Summary
{idea_summary}

# Experimental Log
{experimental_log}

# Figures Info
{figures_info}
"""


async def outline_node(state: PaperState, *, config: Config) -> dict[str, Any]:
    prompt = _PROMPT.format(
        venue=state["venue"],
        title=state["title"],
        idea_summary=state["idea_summary"],
        experimental_log=state["experimental_log"],
        figures_info=state["figures_info"],
    )
    logger.info("[outline] generating outline...")
    outline: Outline = await gemini_generate(
        model=config.models.gemini,
        prompt=prompt,
        response_schema=Outline,
    )
    logger.info(
        "[outline] %d figures planned, %d sections planned",
        len(outline.visualization_plan),
        len(outline.sections),
    )
    return {"outline": outline.model_dump()}
```

**Step 2: Sanity-check import**

```bash
cd /home/fat/caill/PaperOrchestra && .venv/bin/python -c "from paper_orchestra.agents.outline import outline_node, Outline; print('ok')"
```

**Step 3: Commit**

```bash
cd /home/fat/caill/PaperOrchestra && git add -A && git commit -m "feat(outline): Gemini-backed outline agent with pydantic schema"
```

---

## Task 7: Plotting Agent

**Files:**
- Create: `/home/fat/caill/PaperOrchestra/paper_orchestra/agents/plotting.py`

**Step 1: Implement**

```python
"""Plotting Agent — generate matplotlib code per figure → execute → PNG."""
import asyncio
import logging
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

from paper_orchestra.config import Config
from paper_orchestra.llm.gemini import gemini_generate
from paper_orchestra.state import FigureArtifact, PaperState

logger = logging.getLogger(__name__)

_PROMPT = """You are the Plotting Agent. Generate a self-contained Python script that produces ONE figure and saves it to '{out_path}' using matplotlib (and seaborn if helpful).

Constraints:
- Do NOT import unavailable packages. Use only: matplotlib, seaborn, pandas, numpy.
- Encode any data from the experimental log directly in the script (no external file reads).
- Use plt.tight_layout() and savefig with dpi=150.
- For "conceptual" figures (architecture diagrams etc.), use matplotlib patches/text/arrows to draw schematically — no networkx.
- Output ONLY the Python code, no markdown fences, no commentary.

Figure spec:
- name: {name}
- type: {fig_type}
- description: {description}
- data_source reference: {data_source}

Relevant experimental log:
{experimental_log}
"""

_FIX_PROMPT = """Your previous plotting script failed. Here was the script:
```python
{code}
```

Stderr:
```
{stderr}
```

Fix the script and output ONLY the corrected Python code. No commentary, no markdown fences."""


async def _generate_one(
    fig_spec: dict,
    experimental_log: str,
    out_dir: Path,
    config: Config,
) -> FigureArtifact | None:
    name = fig_spec["name"]
    out_path = out_dir / f"{name}.png"
    prompt = _PROMPT.format(
        out_path=str(out_path),
        name=name,
        fig_type=fig_spec.get("type", "plot"),
        description=fig_spec.get("description", ""),
        data_source=fig_spec.get("data_source", ""),
        experimental_log=experimental_log,
    )

    code = await gemini_generate(model=config.models.gemini, prompt=prompt, temperature=0.3)
    code = _strip_fences(code)

    for attempt in range(config.limits.max_plot_retries + 1):
        script_path = out_dir / f"{name}.py"
        script_path.write_text(code, encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, str(script_path)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode == 0 and out_path.exists():
            return FigureArtifact(
                name=name,
                path=str(out_path.relative_to(out_dir.parent)),
                caption=fig_spec.get("description", ""),
            )
        logger.warning(
            "[plotting] %s attempt %d failed: %s",
            name, attempt + 1, proc.stderr[:300],
        )
        if attempt < config.limits.max_plot_retries:
            fix_prompt = _FIX_PROMPT.format(code=code, stderr=proc.stderr[-2000:])
            code = await gemini_generate(model=config.models.gemini, prompt=fix_prompt, temperature=0.2)
            code = _strip_fences(code)

    logger.error("[plotting] giving up on %s", name)
    return None


def _strip_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        # drop first fence line and last fence line if present
        lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        s = "\n".join(lines)
    return s.strip()


async def plotting_node(state: PaperState, *, config: Config) -> dict[str, Any]:
    out_dir = Path(state["output_dir"]) / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    plan: list[dict] = state["outline"]["visualization_plan"]
    logger.info("[plotting] generating %d figures", len(plan))
    results = await asyncio.gather(
        *[_generate_one(spec, state["experimental_log"], out_dir, config) for spec in plan]
    )
    figures = [r for r in results if r is not None]
    logger.info("[plotting] %d/%d figures succeeded", len(figures), len(plan))
    return {"figures": figures}
```

**Step 2: Sanity-check import**

```bash
cd /home/fat/caill/PaperOrchestra && .venv/bin/python -c "from paper_orchestra.agents.plotting import plotting_node; print('ok')"
```

**Step 3: Commit**

```bash
cd /home/fat/caill/PaperOrchestra && git add -A && git commit -m "feat(plotting): Gemini code-gen + subprocess execution with 1 retry"
```

---

## Task 8: Literature Review Agent (Claude SDK subagent)

**Files:**
- Create: `/home/fat/caill/PaperOrchestra/paper_orchestra/llm/semantic_scholar.py`
- Create: `/home/fat/caill/PaperOrchestra/paper_orchestra/agents/lit_review.py`

**Step 1: Implement Semantic Scholar lookup helper** (`paper_orchestra/llm/semantic_scholar.py`)

```python
"""Lightweight Semantic Scholar API client for citation validation."""
import logging
import os

import httpx

logger = logging.getLogger(__name__)

_BASE = "https://api.semanticscholar.org/graph/v1"
_FIELDS = "title,authors,year,venue,abstract,externalIds,citationCount"


async def search_paper(title: str, timeout: int = 30) -> dict | None:
    """Search Semantic Scholar by title. Returns top-1 hit or None."""
    headers = {}
    if key := os.environ.get("SEMANTIC_SCHOLAR_API_KEY"):
        headers["x-api-key"] = key
    async with httpx.AsyncClient(timeout=timeout) as cli:
        try:
            r = await cli.get(
                f"{_BASE}/paper/search",
                params={"query": title, "limit": 1, "fields": _FIELDS},
                headers=headers,
            )
            r.raise_for_status()
            data = r.json()
            if not data.get("data"):
                return None
            return data["data"][0]
        except Exception as e:
            logger.warning("[semantic_scholar] lookup failed for %r: %s", title, e)
            return None
```

**Step 2: Implement Lit Review agent** (`paper_orchestra/agents/lit_review.py`)

```python
"""Literature Review Agent — Claude subagent with WebSearch + Semantic Scholar tool."""
import json
import logging
from typing import Any

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ResultMessage,
    TextBlock,
    create_sdk_mcp_server,
    query,
    tool,
)

from paper_orchestra.config import Config
from paper_orchestra.llm.semantic_scholar import search_paper
from paper_orchestra.state import Citation, PaperState

logger = logging.getLogger(__name__)


@tool(
    "semantic_scholar_lookup",
    "Look up a paper on Semantic Scholar by title. Returns canonical metadata (authors, year, venue, abstract).",
    {"title": str},
)
async def _ss_tool(args: dict[str, Any]) -> dict[str, Any]:
    paper = await search_paper(args["title"])
    if paper is None:
        return {"content": [{"type": "text", "text": json.dumps({"found": False})}]}
    return {"content": [{"type": "text", "text": json.dumps({"found": True, "paper": paper})}]}


_SYSTEM = """You are the Literature Review Agent for an automated paper writing pipeline.

Your job:
1. Use WebSearch to find relevant papers for the given queries.
2. For every paper you intend to cite, call semantic_scholar_lookup to validate the title and obtain canonical metadata. Discard papers that cannot be validated.
3. Draft an Introduction section (~400 words) that frames the work in broader context using the macro_queries' findings.
4. Draft a Related Work section (~500 words) that organizes relevant prior work into 2-4 thematic clusters using the micro_queries' findings.
5. Output ONLY a single JSON object (no markdown, no commentary) with this exact shape:

{
  "citations": [
    {"key": "smith2023retrieval", "title": "...", "authors": ["..."], "year": 2023, "venue": "...", "abstract": "...", "relevance": "..."}
  ],
  "intro_section": "<LaTeX text using \\\\cite{key} for citations>",
  "related_work_section": "<LaTeX text using \\\\cite{key} for citations>"
}

Cite at most {max_citations} papers. Each citation key should be lastname+year+keyword (lowercase, no spaces)."""


_USER = """Paper title: {title}

Idea summary:
{idea_summary}

Macro queries (for Introduction):
{macro}

Micro queries (for Related Work):
{micro}
"""


async def lit_review_node(state: PaperState, *, config: Config) -> dict[str, Any]:
    outline = state["outline"]
    strat = outline["lit_search_strategy"]
    user_msg = _USER.format(
        title=state["title"],
        idea_summary=state["idea_summary"],
        macro="\n".join(f"- {q}" for q in strat["macro_queries"]),
        micro="\n".join(f"- {q}" for q in strat["micro_queries"]),
    )

    server = create_sdk_mcp_server(name="lit_review_tools", version="1.0.0", tools=[_ss_tool])
    options = ClaudeAgentOptions(
        model=config.models.claude_skill,
        system_prompt=_SYSTEM.format(max_citations=config.limits.max_citations),
        mcp_servers={"lit": server},
        allowed_tools=["WebSearch", "mcp__lit__semantic_scholar_lookup"],
        max_turns=30,
    )

    logger.info("[lit_review] dispatching Claude subagent (max_turns=30)...")
    text_chunks: list[str] = []
    async for msg in query(prompt=user_msg, options=options):
        if isinstance(msg, AssistantMessage):
            for block in msg.content:
                if isinstance(block, TextBlock):
                    text_chunks.append(block.text)
        elif isinstance(msg, ResultMessage):
            logger.info("[lit_review] subagent done: cost=%.4f turns=%d",
                        msg.total_cost_usd or 0.0, msg.num_turns)

    raw = "\n".join(text_chunks).strip()
    parsed = _extract_json(raw)
    citations = [Citation(**c) for c in parsed.get("citations", [])]
    bibtex = _to_bibtex(citations)
    logger.info("[lit_review] got %d citations", len(citations))
    return {
        "citations": citations,
        "bibtex": bibtex,
        "intro_section": parsed.get("intro_section", ""),
        "related_work_section": parsed.get("related_work_section", ""),
    }


def _extract_json(text: str) -> dict:
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        s = "\n".join(lines)
    # tolerate stray text before/after JSON object
    start = s.find("{")
    end = s.rfind("}")
    if start >= 0 and end > start:
        s = s[start:end + 1]
    return json.loads(s)


def _to_bibtex(citations: list[Citation]) -> str:
    entries = []
    for c in citations:
        authors = " and ".join(c.authors) if c.authors else "Unknown"
        year = c.year or "n.d."
        entries.append(
            f"@article{{{c.key},\n"
            f"  title={{{c.title}}},\n"
            f"  author={{{authors}}},\n"
            f"  year={{{year}}},\n"
            f"  journal={{{c.venue or ''}}}\n"
            f"}}"
        )
    return "\n\n".join(entries)
```

**Step 3: Sanity-check import**

```bash
cd /home/fat/caill/PaperOrchestra && .venv/bin/python -c "from paper_orchestra.agents.lit_review import lit_review_node; print('ok')"
```
Note: if `claude_agent_sdk` import errors (missing class), check the actual SDK API surface and adjust class names. Reference: https://github.com/anthropics/claude-agent-sdk-python.

**Step 4: Commit**

```bash
cd /home/fat/caill/PaperOrchestra && git add -A && git commit -m "feat(lit_review): Claude SDK subagent with WebSearch + Semantic Scholar tool"
```

---

## Task 9: Section Writing Agent

**Files:**
- Create: `/home/fat/caill/PaperOrchestra/paper_orchestra/agents/section_writing.py`

**Step 1: Implement**

```python
"""Section Writing Agent — Gemini drafts abstract / method / experiments / conclusion in parallel."""
import asyncio
import logging
from typing import Any

from paper_orchestra.config import Config
from paper_orchestra.llm.gemini import gemini_generate
from paper_orchestra.state import PaperState

logger = logging.getLogger(__name__)

_TARGETS = ["abstract", "method", "experiments", "conclusion"]

_PROMPT = """You are the Section Writing Agent. Draft the {section_name} section of a {venue} paper in LaTeX.

Paper title: {title}

Idea summary:
{idea_summary}

Section outline (bullets):
{bullets}

Available citation keys (use \\\\cite{{key}} where appropriate, do NOT invent new keys):
{cite_keys}

Available figures (reference with \\\\ref{{fig:name}}):
{figures}

Experimental log (extract numbers from here for tables/text):
{experimental_log}

Constraints:
- Output LaTeX only — no markdown fences, no commentary.
- Use \\\\section{{...}} as the top-level header for this section. Use \\\\subsection{{...}} as needed.
- For the "experiments" section, construct LaTeX tables using tabular when appropriate, citing numbers from the experimental log.
- For the "abstract" section, output \\\\begin{{abstract}} ... \\\\end{{abstract}} (no \\\\section).
- Length guidance: abstract ~150 words; method ~600 words; experiments ~500 words; conclusion ~200 words.
"""


async def _draft_one(
    section_name: str,
    state: PaperState,
    config: Config,
) -> tuple[str, str]:
    outline_sections = {s["name"].lower(): s for s in state["outline"]["sections"]}
    matched = outline_sections.get(section_name) or {"bullets": [], "cite_hints": []}
    cite_keys = [c.key for c in state.get("citations", [])]
    figures = state.get("figures", [])
    prompt = _PROMPT.format(
        section_name=section_name,
        venue=state["venue"],
        title=state["title"],
        idea_summary=state["idea_summary"],
        bullets="\n".join(f"- {b}" for b in matched["bullets"]),
        cite_keys=", ".join(cite_keys) or "(none yet — write without citations)",
        figures="\n".join(f"- {f.name}: {f.caption}" for f in figures) or "(no figures)",
        experimental_log=state["experimental_log"],
    )
    text = await gemini_generate(model=config.models.gemini, prompt=prompt, temperature=0.5)
    return section_name, _strip_fences(text)


def _strip_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        s = "\n".join(lines)
    return s.strip()


async def section_writing_node(state: PaperState, *, config: Config) -> dict[str, Any]:
    logger.info("[section_writing] drafting %d sections in parallel", len(_TARGETS))
    results = await asyncio.gather(*[_draft_one(name, state, config) for name in _TARGETS])
    return {"sections": dict(results)}
```

**Step 2: Sanity-check import**

```bash
cd /home/fat/caill/PaperOrchestra && .venv/bin/python -c "from paper_orchestra.agents.section_writing import section_writing_node; print('ok')"
```

**Step 3: Commit**

```bash
cd /home/fat/caill/PaperOrchestra && git add -A && git commit -m "feat(section_writing): Gemini parallel drafter for 4 sections"
```

---

## Task 10: Refinement Agent

**Files:**
- Create: `/home/fat/caill/PaperOrchestra/paper_orchestra/agents/refinement.py`

**Step 1: Implement**

```python
"""Content Refinement Agent — Claude critiques and revises (1 round in MVP)."""
import json
import logging
from typing import Any

from paper_orchestra.config import Config
from paper_orchestra.llm.claude import claude_generate
from paper_orchestra.state import PaperState

logger = logging.getLogger(__name__)

_SYSTEM = """You are a senior reviewer for a top ML conference. You critique papers for clarity, soundness, and novelty, then produce a revised LaTeX manuscript that incorporates your suggestions."""

_PROMPT = """Review the following LaTeX manuscript and produce a critique + a revised version.

Output a single JSON object (no markdown, no commentary):
{{
  "scores": {{"clarity": <1-10>, "soundness": <1-10>, "novelty": <1-10>}},
  "suggestions": ["<bullet>", "..."],
  "revised_tex": "<full revised LaTeX manuscript>"
}}

Constraints for revised_tex:
- Preserve all \\\\cite{{...}} and \\\\ref{{...}} keys; do not invent new ones.
- Preserve the document structure (\\\\documentclass, \\\\begin{{document}}, \\\\end{{document}}, \\\\bibliography{{refs}}).
- Improve clarity, fix awkward phrasing, tighten redundant text.

# Original manuscript

{tex}
"""


async def refinement_node(state: PaperState, *, config: Config) -> dict[str, Any]:
    tex = state["final_tex"]
    prompt = _PROMPT.format(tex=tex)
    logger.info("[refinement] sending %d chars to Claude...", len(tex))
    raw = await claude_generate(
        model=config.models.claude,
        system=_SYSTEM,
        prompt=prompt,
        max_tokens=16384,
        temperature=0.4,
    )
    parsed = _extract_json(raw)
    revised = parsed.get("revised_tex", tex)
    logger.info(
        "[refinement] scores=%s, %d suggestions, revised_len=%d",
        parsed.get("scores"), len(parsed.get("suggestions", [])), len(revised),
    )
    return {
        "review_feedback": {
            "scores": parsed.get("scores", {}),
            "suggestions": parsed.get("suggestions", []),
        },
        "final_tex": revised,
    }


def _extract_json(text: str) -> dict:
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        s = "\n".join(lines)
    start = s.find("{")
    end = s.rfind("}")
    if start >= 0 and end > start:
        s = s[start:end + 1]
    return json.loads(s)
```

**Step 2: Sanity-check import**

```bash
cd /home/fat/caill/PaperOrchestra && .venv/bin/python -c "from paper_orchestra.agents.refinement import refinement_node; print('ok')"
```

**Step 3: Commit**

```bash
cd /home/fat/caill/PaperOrchestra && git add -A && git commit -m "feat(refinement): Claude single-round critique-and-revise"
```

---

## Task 11: Assemble step (TDD)

**Files:**
- Create: `/home/fat/caill/PaperOrchestra/paper_orchestra/agents/assemble.py`
- Test: `/home/fat/caill/PaperOrchestra/tests/test_assemble.py`

**Step 1: Write the failing test**

```python
import json
from pathlib import Path

from paper_orchestra.agents.assemble import assemble_tex
from paper_orchestra.state import Citation, FigureArtifact


def test_assemble_minimal(tmp_path: Path):
    state = {
        "title": "Test Paper",
        "venue": "neurips",
        "intro_section": "\\section{Introduction}\nIntro text \\cite{a2024}.",
        "related_work_section": "\\section{Related Work}\nRelated.",
        "sections": {
            "abstract": "\\begin{abstract}\nAbs.\n\\end{abstract}",
            "method": "\\section{Method}\nMethod text.",
            "experiments": "\\section{Experiments}\nExp text.",
            "conclusion": "\\section{Conclusion}\nConc.",
        },
        "figures": [FigureArtifact(name="fig1", path="figures/fig1.png", caption="cap")],
        "citations": [Citation(key="a2024", title="X", authors=["A"], year=2024)],
        "bibtex": "@article{a2024, title={X}, author={A}, year={2024}}",
    }
    tex = assemble_tex(state)
    assert "\\documentclass" in tex
    assert "\\begin{abstract}" in tex
    assert "\\section{Introduction}" in tex
    assert "\\section{Method}" in tex
    assert "\\bibliography{refs}" in tex
    assert "Test Paper" in tex
```

**Step 2: Run — expect FAIL**

```bash
cd /home/fat/caill/PaperOrchestra && .venv/bin/pytest tests/test_assemble.py -v
```

**Step 3: Implement** (`paper_orchestra/agents/assemble.py`)

```python
"""Assemble step — pure Python, no LLM. Glue intro/related/sections/bib into final tex."""
import json
import logging
from pathlib import Path
from typing import Any

from paper_orchestra.state import PaperState

logger = logging.getLogger(__name__)


_PREAMBLE = r"""\documentclass{article}
\usepackage[utf8]{inputenc}
\usepackage{graphicx}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{hyperref}
\usepackage{cite}
\title{%TITLE%}
\author{Anonymous}
\date{}
\begin{document}
\maketitle
"""

_POSTAMBLE = r"""
\bibliographystyle{plain}
\bibliography{refs}
\end{document}
"""


def assemble_tex(state: dict[str, Any]) -> str:
    title = state.get("title", "Untitled").replace("{", "").replace("}", "")
    sections = state.get("sections", {})
    parts = [
        _PREAMBLE.replace("%TITLE%", title),
        sections.get("abstract", ""),
        state.get("intro_section", ""),
        state.get("related_work_section", ""),
        sections.get("method", ""),
        sections.get("experiments", ""),
        sections.get("conclusion", ""),
        _POSTAMBLE,
    ]
    return "\n\n".join(p for p in parts if p)


async def assemble_node(state: PaperState, *, config) -> dict[str, Any]:
    """LangGraph node: build final_tex from current state."""
    tex = assemble_tex(dict(state))
    return {"final_tex": tex}


def write_outputs(state: PaperState) -> Path:
    """Persist all artifacts to output_dir. Returns the output_dir Path."""
    out = Path(state["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "main.tex").write_text(state.get("final_tex", ""), encoding="utf-8")
    (out / "refs.bib").write_text(state.get("bibtex", ""), encoding="utf-8")
    (out / "outline.json").write_text(
        json.dumps(state.get("outline", {}), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out / "reviews.json").write_text(
        json.dumps(state.get("review_feedback", {}), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("[assemble] wrote outputs to %s", out)
    return out
```

**Step 4: Run — expect PASS**

```bash
cd /home/fat/caill/PaperOrchestra && .venv/bin/pytest tests/test_assemble.py -v
```

**Step 5: Commit**

```bash
cd /home/fat/caill/PaperOrchestra && git add -A && git commit -m "feat(assemble): pure-Python tex assembly + output writer"
```

---

## Task 12: Graph wiring

**Files:**
- Create: `/home/fat/caill/PaperOrchestra/paper_orchestra/graph.py`

**Step 1: Implement**

```python
"""LangGraph wiring for the 5-agent pipeline."""
import logging
from functools import partial

from langgraph.graph import END, START, StateGraph

from paper_orchestra.agents.assemble import assemble_node
from paper_orchestra.agents.lit_review import lit_review_node
from paper_orchestra.agents.outline import outline_node
from paper_orchestra.agents.plotting import plotting_node
from paper_orchestra.agents.refinement import refinement_node
from paper_orchestra.agents.section_writing import section_writing_node
from paper_orchestra.config import Config
from paper_orchestra.state import PaperState

logger = logging.getLogger(__name__)


def build_graph(config: Config):
    """Compile the LangGraph workflow.

    Layout:
        outline → (plotting || lit_review) → section_writing → assemble → refinement → END

    Note: refinement runs AFTER assemble (it operates on the full final_tex).
    """
    g = StateGraph(PaperState)
    g.add_node("outline", partial(outline_node, config=config))
    g.add_node("plotting", partial(plotting_node, config=config))
    g.add_node("lit_review", partial(lit_review_node, config=config))
    g.add_node("section_writing", partial(section_writing_node, config=config))
    g.add_node("assemble", partial(assemble_node, config=config))
    g.add_node("refinement", partial(refinement_node, config=config))

    g.add_edge(START, "outline")
    # Fan-out
    g.add_edge("outline", "plotting")
    g.add_edge("outline", "lit_review")
    # Fan-in (LangGraph waits for all parents before running child)
    g.add_edge("plotting", "section_writing")
    g.add_edge("lit_review", "section_writing")
    g.add_edge("section_writing", "assemble")
    g.add_edge("assemble", "refinement")
    g.add_edge("refinement", END)

    return g.compile()
```

**Step 2: Sanity-check compile**

```bash
cd /home/fat/caill/PaperOrchestra && .venv/bin/python -c "
from paper_orchestra.config import load_config
from paper_orchestra.graph import build_graph
g = build_graph(load_config())
print('compiled:', g)
"
```
Expected: prints `compiled: <CompiledStateGraph ...>`

**Step 3: Commit**

```bash
cd /home/fat/caill/PaperOrchestra && git add -A && git commit -m "feat(graph): LangGraph wiring with parallel plotting/lit_review"
```

---

## Task 13: CLI entry

**Files:**
- Create: `/home/fat/caill/PaperOrchestra/paper_orchestra/__main__.py`

**Step 1: Implement**

```python
"""CLI: python -m paper_orchestra run --input INPUT.md --out OUTDIR"""
import argparse
import asyncio
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

from paper_orchestra.agents.assemble import write_outputs
from paper_orchestra.config import load_config
from paper_orchestra.graph import build_graph
from paper_orchestra.parser import parse_input


def _setup_logging(verbose: bool):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
        stream=sys.stderr,
    )


async def _run(input_path: Path, output_dir: Path, config_path: Path | None):
    cfg = load_config(config_path) if config_path else load_config()
    _setup_logging(cfg.verbose)
    md = input_path.read_text(encoding="utf-8")
    parsed = parse_input(md)
    output_dir.mkdir(parents=True, exist_ok=True)

    init_state = {
        "title": parsed.title,
        "venue": parsed.venue,
        "idea_summary": parsed.idea_summary,
        "experimental_log": parsed.experimental_log,
        "figures_info": parsed.figures_info,
        "output_dir": str(output_dir),
    }
    graph = build_graph(cfg)
    final_state = await graph.ainvoke(init_state, config={"recursion_limit": 50})
    out = write_outputs(final_state)
    print(f"\nDone. Output: {out}")


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(prog="paper_orchestra")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run", help="Run the full pipeline")
    run_p.add_argument("--input", type=Path, required=True)
    run_p.add_argument("--out", type=Path, required=True)
    run_p.add_argument("--config", type=Path, default=None)

    args = parser.parse_args()
    if args.cmd == "run":
        asyncio.run(_run(args.input, args.out, args.config))


if __name__ == "__main__":
    main()
```

**Step 2: Sanity-check (without running)**

```bash
cd /home/fat/caill/PaperOrchestra && .venv/bin/python -m paper_orchestra run --help
```
Expected: argparse help text for `run`.

**Step 3: Commit**

```bash
cd /home/fat/caill/PaperOrchestra && git add -A && git commit -m "feat(cli): __main__ entry with dotenv + argparse"
```

---

## Task 14: End-to-end smoke test

**Files:**
- Create: `/home/fat/caill/PaperOrchestra/tests/test_smoke.py`

**Step 1: Implement**

```python
"""End-to-end smoke test. Requires real GEMINI_API_KEY and ANTHROPIC_API_KEY in env.

Skipped if either key is missing.
"""
import os
import shutil
from pathlib import Path

import pytest

from paper_orchestra.__main__ import _run

REPO = Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.skipif(
    not (os.environ.get("GEMINI_API_KEY") and os.environ.get("ANTHROPIC_API_KEY")),
    reason="requires GEMINI_API_KEY and ANTHROPIC_API_KEY",
)


@pytest.mark.asyncio
async def test_smoke_full_pipeline(tmp_path: Path):
    out_dir = tmp_path / "out"
    await _run(REPO / "examples" / "input.md", out_dir, None)

    # main.tex generated and non-trivial
    main_tex = out_dir / "main.tex"
    assert main_tex.exists(), "main.tex missing"
    tex = main_tex.read_text(encoding="utf-8")
    assert len(tex) > 1000, f"main.tex too short ({len(tex)} chars)"
    assert r"\documentclass" in tex
    assert r"\begin{document}" in tex

    # bib has at least 5 entries
    bib = (out_dir / "refs.bib").read_text(encoding="utf-8")
    assert bib.count("@article") >= 5, f"only {bib.count('@article')} bib entries"

    # at least 1 figure produced
    fig_dir = out_dir / "figures"
    pngs = list(fig_dir.glob("*.png")) if fig_dir.exists() else []
    assert len(pngs) >= 1, "no figures generated"
```

**Step 2: Run — pre-flight check**

```bash
cd /home/fat/caill/PaperOrchestra && [ -f .env ] && cat .env | grep -E "(GEMINI|ANTHROPIC)_API_KEY=" || echo "WARN: .env not configured; smoke test will skip"
```

**Step 3: Run smoke test (real APIs)**

```bash
cd /home/fat/caill/PaperOrchestra && set -a && source .env && set +a && .venv/bin/pytest tests/test_smoke.py -v -s --timeout=900
```
Expected: 1 passed in ~5-10 minutes. Cost: ~$0.5-1.5.

If it fails, **read the actual error before retrying**. Common failures:
- `claude_agent_sdk` API mismatch → check current SDK class names
- Gemini structured output rejection → outline schema may need looser typing
- Plotting subprocess failure → check `tmp_path/out/figures/*.py` for the bad code

**Step 4: Commit**

```bash
cd /home/fat/caill/PaperOrchestra && git add -A && git commit -m "test: end-to-end smoke covering all 5 agents"
```

---

## Task 15: Final cleanup + verify

**Step 1: Run full test suite**

```bash
cd /home/fat/caill/PaperOrchestra && .venv/bin/pytest -v
```
Expected: all pass (smoke may skip without keys).

**Step 2: Verify CLI runs end-to-end**

```bash
cd /home/fat/caill/PaperOrchestra && set -a && source .env && set +a && .venv/bin/python -m paper_orchestra run --input examples/input.md --out ./out
```
Expected: prints `Done. Output: ./out`. Inspect `./out/main.tex` and `./out/refs.bib`.

**Step 3: Update README with run instructions if needed**

If anything surprising came up (env var name corrections, dependency tweaks), update `README.md`.

**Step 4: Final commit**

```bash
cd /home/fat/caill/PaperOrchestra && git add -A && git commit -m "docs: finalize README" --allow-empty
```

---

## Risks & open issues to watch

1. **`claude_agent_sdk` API shape may differ** — the SDK is young. If imports fail in Task 8, check the latest README at https://github.com/anthropics/claude-agent-sdk-python and adjust class names. The general flow (options + query loop + tool decorator) is stable; specific names may shift.
2. **Gemini structured output** — `response_schema` with deeply nested pydantic may be rejected by the API. Fallback: have Gemini emit raw JSON and parse with `Outline.model_validate_json` manually.
3. **Semantic Scholar rate limits** — without an API key, ~100 reqs/5min. If Lit Review hits this, set `SEMANTIC_SCHOLAR_API_KEY` or reduce `max_citations`.
4. **Plotting code quality** — Gemini sometimes generates code referencing nonexistent CSV files. The `_PROMPT` explicitly forbids this; if it still happens, tighten the prompt with examples.
5. **MVP scope discipline** — resist the urge to add VLM critic / multi-round refinement / PDF compilation in this pass. Those go in iteration B.

---

**Plan complete and saved to `docs/plans/2026-04-15-paperorchestra-mvp-implementation.md`. Two execution options:**

**1. Subagent-Driven (this session)** — I dispatch fresh subagent per task, review between tasks, fast iteration

**2. Parallel Session (separate)** — Open new session with `superpowers:executing-plans`, batch execution with checkpoints

**Which approach?**
