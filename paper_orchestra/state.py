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
