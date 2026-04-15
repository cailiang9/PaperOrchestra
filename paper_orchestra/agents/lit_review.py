"""Literature Review Agent -- Claude subagent with WebSearch + Semantic Scholar tool."""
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

{{
  "citations": [
    {{"key": "smith2023retrieval", "title": "...", "authors": ["..."], "year": 2023, "venue": "...", "abstract": "...", "relevance": "..."}}
  ],
  "intro_section": "<LaTeX text using \\\\cite{{key}} for citations>",
  "related_work_section": "<LaTeX text using \\\\cite{{key}} for citations>"
}}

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
    """Run the literature review Claude subagent.

    Uses WebSearch for discovery and a custom Semantic Scholar MCP tool
    for citation validation. Returns citations, bibtex, intro_section,
    and related_work_section.
    """
    outline = state["outline"]
    strat = outline["lit_search_strategy"]
    user_msg = _USER.format(
        title=state["title"],
        idea_summary=state["idea_summary"],
        macro="\n".join(f"- {q}" for q in strat["macro_queries"]),
        micro="\n".join(f"- {q}" for q in strat["micro_queries"]),
    )

    server = create_sdk_mcp_server(
        name="lit_review_tools", version="1.0.0", tools=[_ss_tool]
    )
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
            logger.info(
                "[lit_review] subagent done: cost=%.4f turns=%d",
                msg.total_cost_usd or 0.0,
                msg.num_turns,
            )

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
    """Extract a JSON object from potentially messy LLM output."""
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
        s = s[start : end + 1]
    return json.loads(s)


def _to_bibtex(citations: list[Citation]) -> str:
    """Convert Citation models to a bibtex string."""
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
