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
