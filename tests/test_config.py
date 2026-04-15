from pathlib import Path
import textwrap
from paper_orchestra.config import load_config, Config


def test_load_config_from_yaml(tmp_path):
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
    path = tmp_path / "test_config.yaml"
    path.write_text(yaml_text)
    cfg = load_config(path)
    assert isinstance(cfg, Config)
    assert cfg.models.gemini == "gemini-3-pro-latest"
    assert cfg.limits.max_citations == 50
    assert cfg.verbose is True


def test_default_config_path():
    cfg = load_config()
    assert cfg.models.claude.startswith("claude")
