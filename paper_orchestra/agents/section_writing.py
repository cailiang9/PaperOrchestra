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
