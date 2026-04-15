# PaperOrchestra (MVP)

LangGraph reproduction of [PaperOrchestra](https://arxiv.org/abs/2604.05018) — turn an idea + experimental log into a LaTeX manuscript.

## Setup

```bash
cd /home/fat/caill/PaperOrchestra
uv venv
uv pip install -e ".[dev]"
cp .env.example .env  # then fill in keys
```

## Run

```bash
.venv/bin/python -m paper_orchestra run --input examples/input.md --out ./out
```

See `docs/plans/2026-04-15-paperorchestra-mvp-design.md` for design.
