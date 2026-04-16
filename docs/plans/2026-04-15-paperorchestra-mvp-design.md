# PaperOrchestra MVP — LangGraph 复现设计

**日期**: 2026-04-15
**目标**: 基于 LangGraph 复现 Google 的 PaperOrchestra（arXiv:2604.05018）MVP 版本。
**位置**: `/home/fat/caill/PaperOrchestra/`

## 1. 目标与范围

复现 PaperOrchestra 5-agent 流水线，把"idea summary + 实验日志"自动转成可投稿的 LaTeX 论文初稿。

**MVP 范围（Option A）**：
- 5 agent 编排（Outline / Plotting / Lit Review / Section Writing / Refinement）
- Plotting 和 Lit Review 在 LangGraph 中并行
- Refinement 单轮（论文里是迭代到 score 不再上升）

**MVP 不做**：
- VLM critic 闭环优化（Plotting）
- AgentReview 多轮模拟评审（Refinement 只跑 1 轮）
- PDF 自动编译（输出 .tex + 资源目录，由用户自行 latexmk）

## 2. 技术选型

| 项 | 选择 | 理由 |
|---|---|---|
| 编排框架 | LangGraph | 用户指定 |
| 包管理 | uv | CLAUDE.md 偏好 |
| Python 环境 | `.venv/bin/python` | CLAUDE.md 强约束 |
| 配置 | `config.yaml` + `.env` | CLAUDE.md 偏好 |

**LLM 分工**：

| Agent | LLM | 模型 |
|---|---|---|
| Outline | Gemini | `gemini-3.1-pro-preview` |
| Plotting | Gemini | `gemini-3.1-pro-preview` |
| Section Writing | Gemini | `gemini-3.1-pro-preview` |
| **Literature Review** | **Claude（via `claude_agent_sdk`）** | `claude-sonnet-4-6` |
| Content Refinement | Claude（直连 Anthropic SDK） | `claude-sonnet-4-6` |

## 3. 项目结构

```
/home/fat/caill/PaperOrchestra/
├── pyproject.toml
├── .env.example
├── config.yaml
├── README.md
├── docs/plans/
├── examples/
│   └── input.md                # 单 markdown 输入示例
├── paper_orchestra/
│   ├── __init__.py
│   ├── __main__.py             # CLI 入口
│   ├── config.py               # pydantic 配置模型
│   ├── state.py                # LangGraph State (TypedDict)
│   ├── graph.py                # 节点连接 + 编译
│   ├── parser.py               # 单 markdown → idea/experiments/figures
│   ├── agents/
│   │   ├── outline.py
│   │   ├── plotting.py
│   │   ├── lit_review.py
│   │   ├── section_writing.py
│   │   └── refinement.py
│   └── llm/
│       ├── gemini.py
│       └── claude.py
└── tests/
    └── test_smoke.py
```

## 4. 输入格式（单 markdown）

`examples/input.md`：

```markdown
---
venue: neurips         # 决定 LaTeX 模板
title: My Paper Title
---

# Idea Summary

我们提出一种 XXX 方法...（核心方法论 + 理论基础）

# Experimental Log

## Table 1: Main Results
| Method | Acc | F1 |
| ---    | --- | -- |
| ours   | 0.92| 0.89|
| baseline | 0.85 | 0.81 |

## Observation: Ablation
当我们移除组件 X，性能下降 3%...

# Figures Info

## fig1: architecture
[conceptual] 系统架构图，包含 encoder + decoder + retrieval 模块

## fig2: training_curve
[plot] 训练 loss 曲线，对比 ours vs baseline，x=epoch, y=loss
```

`parser.py` 解析 frontmatter + 三个 H1 sections。

## 5. LangGraph 工作流

**State**：

```python
class PaperState(TypedDict):
    idea_summary: str
    experimental_log: str
    figures_info: str
    venue: str
    output_dir: Path
    outline: dict | None
    figures: list[FigureArtifact]
    citations: list[Citation]
    bibtex: str
    intro_section: str
    related_work_section: str
    sections: dict[str, str]
    final_tex: str
    review_feedback: dict
```

**工作流**：

```
START
  ↓
[outline_node]
  ↓
  ├─→ [plotting_node]      (并行)
  └─→ [lit_review_node]
  ↓ (join)
[section_writing_node]
  ↓
[refinement_node]          (MVP: 单轮)
  ↓
[assemble_node]            (拼最终目录)
  ↓
END
```

## 6. Agent 详细职责

### 6.1 Outline Agent (Gemini)
- **In**: idea_summary, experimental_log, figures_info, venue
- **Out**: JSON outline (visualization_plan / lit_search_strategy / sections)
- 用 pydantic schema 强制结构化输出

### 6.2 Plotting Agent (Gemini)
- **In**: outline.visualization_plan, experimental_log
- **流程**: 每个 plot 让 Gemini 输出 self-contained matplotlib 代码 → subprocess 执行 → 校验 PNG → 失败重试 1 次（错误 stderr 回喂）
- **MVP 跳过**: VLM critic 闭环
- **Out**: list of (name, png_path, caption)

### 6.3 Literature Review Agent (Claude via `claude_agent_sdk`)
- **In**: outline.lit_search_strategy
- **流程**: spawn 一个 Claude 子 agent
  - System: "literature review researcher"
  - Tools: `WebSearch` + 自定义 `semantic_scholar_lookup(title)` Python tool
  - Claude 自主多轮搜索 → 输出结构化 JSON
- **Out**: citations, bibtex, intro_draft, related_work_draft

### 6.4 Section Writing Agent (Gemini)
- **In**: outline + figures + bibtex keys
- **流程**: 4 段（abstract / method / experiments / conclusion）asyncio.gather 并行
- **Out**: dict of section name → LaTeX text

### 6.5 Content Refinement Agent (Claude direct)
- **In**: 拼好的 final_tex
- **MVP**: 单轮 critique → 输出 scores + suggestions + 改写后 tex
- 不做 score 比较 / 回滚

### 6.6 Assemble (纯 Python)
- 把 venue 模板 + 各 section + bibtex + figures 拼成最终目录
- 输出: `out/<paper_id>/{main.tex, refs.bib, figures/*.png, outline.json, reviews.json}`

## 7. 配置

`config.yaml`：

```yaml
models:
  gemini: "gemini-3.1-pro-preview"
  gemini_fast: "gemini-3-flash-preview"
  claude: "claude-sonnet-4-6"
  claude_skill: "claude-sonnet-4-6"
limits:
  max_citations: 50
  max_plot_retries: 3
  refinement_rounds: 3
  semantic_scholar_timeout: 30
verbose: true
```

`.env`：`GEMINI_API_KEY` / `ANTHROPIC_API_KEY`

## 8. 错误处理

- LLM 重试: tenacity `retry_if_exception_type(ResourceExhausted)`，指数退避，max 3 次
- Plotting 失败: stderr 回喂重试 1 次，再失败跳过该图（warning）
- Lit Review 超时（>5min）: fallback 到 outline.cite_hints 占位
- API 401/403: fail-fast

## 9. 日志

- `logging.info`: 阶段进度
- `logging.debug`: prompt/response 全文（verbose=true 时启用）
- tqdm 包裹 plotting 与 section writing

## 10. 测试

- `tests/test_smoke.py`: 端到端跑 `examples/input.md`
- 断言: `out/main.tex` 存在 > 1KB；`out/refs.bib` ≥ 5 条 entries；至少 1 个 figure PNG

## 11. 成本预估

约 $0.5–$1.5 / paper（取决于检索深度）

## 12. 后续迭代（不在 MVP）

- B 标准版: 加 AgentReview 简化迭代循环
- C 完整版: VLM critic + PDF 自动编译 + 完整 Semantic Scholar 校验
