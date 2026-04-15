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
- Preserve all \\cite{{...}} and \\ref{{...}} keys; do not invent new ones.
- Preserve the document structure (\\documentclass, \\begin{{document}}, \\end{{document}}, \\bibliography{{refs}}).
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
