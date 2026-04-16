"""Config loader for PaperOrchestra."""
from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict


class _StrictBase(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Models(_StrictBase):
    gemini: str
    gemini_fast: str
    gemini_image: str = "gemini-3-pro-image-preview"
    claude: str
    claude_skill: str


class Limits(_StrictBase):
    max_citations: int = 50
    max_plot_retries: int = 1
    refinement_rounds: int = 3
    refinement_style: Literal["paperorchestra", "agentreview"] = "paperorchestra"
    refinement_feasibility_check_from_round: int = 3  # 从第 N 轮开始做可行性筛选（0=禁用）
    vlm_critique_retries: int = 1
    semantic_scholar_timeout: int = 30
    llm_max_retries: int = 3
    compile_pdf: bool = True


class Config(_StrictBase):
    models: Models
    limits: Limits = Limits()
    verbose: bool = False


_DEFAULT_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


def load_config(path: Optional[Path] = None) -> Config:
    p = Path(path) if path else _DEFAULT_PATH
    with open(p, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return Config.model_validate(data)
