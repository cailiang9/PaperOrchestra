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
