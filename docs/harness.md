# PaperOrchestra Harness Document

> 系统全景：架构、流程、Agent Prompt、Step Checklist、Validation Checklist、Todo Checklist

---

## 1. 系统架构

### 1.1 技术栈

| 层 | 选型 |
|---|---|
| 编排 | LangGraph (StateGraph) |
| Gemini 调用 | `google-genai` SDK，直连优先 + CF Proxy重试（https://cf-proxy.cailiang-thu.workers.dev/https://generativelanguage.googleapis.com with DoH Domain-over-Https resolve and fallback IPs.）  |
| Claude 调用 | `anthropic` AsyncAnthropic SDK，通过 Nebula 代理 https://docs.openai-nebula.com/cn/api-reference/endpoint/list-models |
| Claude Subagent | `claude-agent-sdk`，含 MCP 工具 |
| 图生成 | matplotlib code-gen (data plot) / Google Nano Banana 2 Pro (conceptual) |
| 配置 | pydantic v2 + YAML |
| PDF 编译 | latexmk (可选) |

### 1.2 Agent 分工

| Agent | 后端 | 输入 | 输出 |
|---|---|---|---|
| **Outline** | Gemini | idea + experiments + figures_info | JSON outline (viz_plan / lit_strategy / sections) |
| **Plotting** | Gemini code-gen / Nano Banana | outline.visualization_plan | figures/ PNG + FigureArtifact list |
| **Literature Review** | Claude SDK subagent | outline.lit_search_strategy | citations + bibtex + intro + related_work |
| **Section Writing** | Gemini ×4 并行 | outline + figures + citations | sections dict (abstract/method/experiments/conclusion) |
| **Assemble** | 纯 Python | 所有中间产物 | final_tex (完整 .tex) |
| **Refinement** | Claude | final_tex | revised final_tex + review_feedback |

### 1.3 Graph 拓扑

```
START
  │
  ▼
outline ─────────────────────────────────────── Gemini structured output
  │
  ├──▶ plotting ──────┐                         Gemini code-gen / Nano Banana + VLM critic
  │                   │
  └──▶ lit_review ────┤                         Claude SDK subagent + WebSearch + Semantic Scholar
                      │
                      ▼
              section_writing                    Gemini ×4 parallel
                      │
                      ▼
                  assemble                       纯 Python tex 拼接
                      │
                      ▼
                 refinement                      Claude ×N rounds (accept/revert)
                      │
                      ▼
                     END ──▶ write_outputs ──▶ compile_pdf (optional)
```

---

## 2. 数据流与 State

### 2.1 PaperState (LangGraph TypedDict)

```python
class PaperState(TypedDict, total=False):
    # ── 输入（不可变）──
    title: str
    venue: str                        # "neurips" | "iclr" | "cvpr" ...
    idea_summary: str
    experimental_log: str
    figures_info: str
    output_dir: str

    # ── Outline 产出 ──
    outline: dict[str, Any]           # {visualization_plan, lit_search_strategy, sections}

    # ── Plotting 产出 ──
    figures: list[FigureArtifact]     # [{name, path, caption}]

    # ── Literature Review 产出 ──
    citations: list[Citation]         # [{key, title, authors, year, venue, abstract, relevance}]
    bibtex: str
    intro_section: str
    related_work_section: str

    # ── Section Writing 产出 ──
    sections: dict[str, str]          # {abstract, method, experiments, conclusion}

    # ── Assemble + Refinement 产出 ──
    final_tex: str
    review_feedback: dict[str, Any]   # {scores, suggestions, rounds_completed}
```

### 2.2 输入格式

单 Markdown 文件，YAML frontmatter + 3 个 H1 section：

```markdown
---
venue: neurips
title: "Paper Title Here"
---

# Idea Summary
核心方法论描述...

# Experimental Log
## Table 1: ...
| Method | Metric |
| --- | --- |
| ours | 0.9 |

## Observation: ...
文字描述实验观察...

# Figures Info
## fig1: name
[conceptual] 架构图描述...

## fig2: name
[plot] 数据图描述，x=..., y=...
```

### 2.3 输出产物

```
out/
├── main.tex          # 完整 LaTeX（经 refinement 改写）
├── main.pdf          # 编译后 PDF（需 latexmk）
├── refs.bib          # BibTeX 引用
├── outline.json      # 结构化大纲
├── reviews.json      # 评审分数 + 建议 + rounds_completed
└── figures/
    ├── fig1.png      # 生成的图
    ├── fig1.py       # 生成图的代码（调试用）
    └── ...
```

---

## 3. Agent Prompt 全集

### 3.1 Outline Agent

**模型**: Gemini (`config.models.gemini`)
**输出格式**: Pydantic structured JSON

```
You are the Outline Agent for an automated paper writing pipeline.

Given an idea summary, an experimental log, and figure descriptions, produce a structured JSON outline that downstream agents will consume.

Required JSON shape (pydantic):
- visualization_plan: list of figures to generate. type is "plot" (data-driven) or "conceptual" (architecture diagram). data_source references which table/observation in the log.
- lit_search_strategy: macro_queries (broad context for Introduction, ~3-5 queries) and micro_queries (specific methodology clusters for Related Work, ~5-8 queries).
- sections: ordered list of {abstract, introduction, related_work, method, experiments, conclusion}, each with 4-8 content bullets and optional cite_hints (placeholder citation keys like "smith2023retrieval").

Venue: {venue}
Paper title: {title}

# Idea Summary
{idea_summary}

# Experimental Log
{experimental_log}

# Figures Info
{figures_info}
```

**Response Schema**:

```python
class Outline(BaseModel):
    visualization_plan: list[VisualizationItem]  # [{name, type, description, data_source}]
    lit_search_strategy: LitSearchStrategy       # {macro_queries[], micro_queries[]}
    sections: list[SectionPlan]                  # [{name, bullets[], cite_hints[]}]
```

---

### 3.2 Plotting Agent — Code-Gen Prompt

**模型**: Gemini (`config.models.gemini`)
**用途**: 数据驱动图（type="plot"）

```
You are the Plotting Agent. Generate a self-contained Python script that produces ONE figure and saves it to '{out_path}' using matplotlib (and seaborn if helpful).

Constraints:
- Do NOT import unavailable packages. Use only: matplotlib, seaborn, pandas, numpy.
- Encode any data from the experimental log directly in the script (no external file reads).
- Use plt.tight_layout() and savefig with dpi=150.
- Output ONLY the Python code, no markdown fences, no commentary.

Figure spec:
- name: {name}
- type: {fig_type}
- description: {description}
- data_source reference: {data_source}

Relevant experimental log:
{experimental_log}
```

**Code-Gen 失败修复 Prompt**:

````
Your previous plotting script failed. Here was the script:
```python
{code}
```
Stderr:
```
{stderr}
```
Fix the script and output ONLY the corrected Python code. No commentary, no markdown fences.
````

---

### 3.3 Plotting Agent — Nano Banana Image Prompt

**模型**: Gemini Image (`config.models.gemini_image` = `gemini-3-pro-image-preview`)
**用途**: 概念图（type="conceptual"）

```
Generate a clean, professional academic figure for a research paper.

Figure: {name}
Description: {description}

Style requirements:
- Clean, minimal academic style suitable for a top ML conference paper (NeurIPS/ICML/ICLR).
- Use a white background.
- Use clear labels, arrows, and boxes for architecture/flow diagrams.
- No decorative elements, no watermarks, no photorealistic elements.
- The image should be self-explanatory with clear text labels.
```

---

### 3.4 Plotting Agent — VLM Critique Prompt

**模型**: Gemini Vision (`config.models.gemini`)
**输入**: PNG 图片 + 文字描述
**输出**: JSON 评分

```
You are a figure quality reviewer for a top ML conference paper.

Evaluate this figure for an academic paper:

Figure name: {name}
Expected content: {description}

Score each aspect 1-5:
- correctness: Does the figure match the description? Are labels/data accurate?
- clarity: Is the figure easy to read? Are axes labeled, legends clear?
- aesthetics: Is the style professional and suitable for a conference paper?

Output a JSON object (no markdown, no commentary):
{
  "correctness": <1-5>,
  "clarity": <1-5>,
  "aesthetics": <1-5>,
  "issues": ["<issue1>", "..."],
  "pass": <true if all scores >= 3, false otherwise>
}
```

**VLM 失败修复 Prompt**:

````
A visual quality reviewer found issues with your plotting script's output.

Your script:
```python
{code}
```
Issues found by the reviewer:
{issues}

Fix the script to address these issues. Output ONLY the corrected Python code. No commentary, no markdown fences.
````

---

### 3.5 Literature Review Agent

**模型**: Claude (`config.models.claude_skill`) via `claude_agent_sdk`
**工具**: WebSearch + semantic_scholar_lookup (MCP)
**max_turns**: 30

**System Prompt**:

```
You are the Literature Review Agent for an automated paper writing pipeline.

Your job:
1. Use WebSearch to find relevant papers for the given queries.
2. For every paper you intend to cite, call semantic_scholar_lookup to validate the title and obtain canonical metadata. Discard papers that cannot be validated.
3. Draft an Introduction section (~400 words) that frames the work in broader context using the macro_queries' findings.
4. Draft a Related Work section (~500 words) that organizes relevant prior work into 2-4 thematic clusters using the micro_queries' findings.
5. Output ONLY a single JSON object (no markdown, no commentary) with this exact shape:

{
  "citations": [
    {"key": "smith2023retrieval", "title": "...", "authors": ["..."], "year": 2023, "venue": "...", "abstract": "...", "relevance": "..."}
  ],
  "intro_section": "<LaTeX text using \\cite{key} for citations>",
  "related_work_section": "<LaTeX text using \\cite{key} for citations>"
}

Cite at most {max_citations} papers. Each citation key should be lastname+year+keyword (lowercase, no spaces).
```

**User Prompt**:

````
Paper title: {title}

Idea summary:
{idea_summary}

Macro queries (for Introduction):
{macro}

Micro queries (for Related Work):
{micro}
````

**MCP Tool — semantic_scholar_lookup**:

```
Look up a paper on Semantic Scholar by title. Returns canonical metadata (authors, year, venue, abstract).
Input: {"title": str}
Output: {"found": bool, "paper": {...}} or {"found": false}
```

---

### 3.6 Section Writing Agent

**模型**: Gemini (`config.models.gemini`) ×4 并行
**目标 section**: abstract, method, experiments, conclusion

```
You are the Section Writing Agent. Draft the {section_name} section of a {venue} paper in LaTeX.

Paper title: {title}

Idea summary:
{idea_summary}

Section outline (bullets):
{bullets}

Available citation keys (use \\cite{key} where appropriate, do NOT invent new keys):
{cite_keys}

Available figures (reference with \\ref{fig:name}):
{figures}

Experimental log (extract numbers from here for tables/text):
{experimental_log}

Constraints:
- Output LaTeX only — no markdown fences, no commentary.
- Use \\section{...} as the top-level header for this section. Use \\subsection{...} as needed.
- For the "experiments" section, construct LaTeX tables using tabular when appropriate, citing numbers from the experimental log.
- For the "abstract" section, output \\begin{abstract} ... \\end{abstract} (no \\section).
- Length guidance: abstract ~150 words; method ~600 words; experiments ~500 words; conclusion ~200 words.
```

---

### 3.7 Refinement Agent

**模型**: Claude (`config.models.claude`)
**轮次**: 最多 `config.limits.refinement_rounds`（默认 3）
**风格**: `config.limits.refinement_style`（`"paperorchestra"` 或 `"agentreview"`）
**可行性筛选**: 从第 `config.limits.refinement_feasibility_check_from_round` 轮起（默认 3，0=禁用）

#### 模式 A: PaperOrchestra 风格（默认，3-axis）

**System Prompt**:

```
You are a senior reviewer for a top ML conference (NeurIPS/ICML/ICLR). You evaluate papers on three axes — clarity, presentation, and scientific soundness — then produce a revised LaTeX manuscript that addresses your critique.
```

**Prompt**:

```
Output a single JSON object:
{
  "scores": {"clarity": <1-10>, "presentation": <1-10>, "soundness": <1-10>},
  "suggestions": ["<bullet>", "..."],
  "revised_tex": "<full revised LaTeX manuscript>"
}
```

#### 模式 B: AgentReview 风格（单一评分 + 4 段结构化评审）

**System Prompt**:

```
You are a reviewer for a top ML conference. You write peer reviews evaluating technical quality, originality, and clarity. You also revise the manuscript to address your own critique.
```

**Prompt**:

```
Output a single JSON object:
{
  "scores": {"overall": <1-10>},
  "significance_and_novelty": "...",
  "reasons_for_acceptance": ["<reason1>", ...],  // 4 条
  "reasons_for_rejection": ["<reason1>", ...],    // 4 条
  "suggestions": ["<suggestion1>", ...],          // 4 条
  "revised_tex": "<full revised LaTeX manuscript>"
}

Rating rubric:
- 10: top 2%  |  8: top 10%  |  6: borderline accept  |  5: borderline reject  |  3: marginal  |  1: reject
```

#### 可行性筛选 Prompt（Round ≥ N 触发）

**System**:

```
You are a meta-reviewer evaluating whether review suggestions should be applied. Filter out suggestions that are infeasible, unnecessary, or potentially harmful.
```

**Prompt**:

```
Round {round_num}, manuscript already revised {prev_rounds} time(s).

Suggestions:
{suggestions}

For each decide APPLY or SKIP:
- APPLY: feasible, clearly improves, no new problems
- SKIP: needs new experiments, marginal, contradicts prior revisions, degrades other axes

Output JSON:
{
  "decisions": [{"suggestion": "...", "decision": "APPLY|SKIP", "reason": "..."}],
  "filtered_suggestions": ["<APPLY-only>"]
}
```

---

## 4. 关键逻辑

### 4.1 Plotting 路由

```
figure.type?
  ├── "conceptual" ──▶ Nano Banana 生图
  │                       ├── VLM critique pass ──▶ 返回
  │                       └── VLM critique fail ──▶ fallback 到 code-gen
  │
  └── "plot" (default) ──▶ Gemini code-gen + subprocess
                              ├── 执行成功 + VLM pass ──▶ 返回
                              ├── 执行失败 ──▶ stderr 回喂重试 (max_plot_retries)
                              └── VLM fail ──▶ issues 回喂重试 (vlm_critique_retries)
```

### 4.2 Refinement Accept/Revert + 可行性筛选

```
axes = (clarity, presentation, soundness)     # paperorchestra
      | (overall,)                            # agentreview

Round 1: 无条件接受

Round N (N≥2):
  ┌─ if N >= feasibility_check_from_round:
  │    suggestions → meta-reviewer 筛选
  │    ├── 全部 SKIP → 提前终止
  │    └── 部分 SKIP → 仅用 filtered suggestions 重新修改
  │
  ├── if new_total > old_total → ACCEPT
  ├── elif new_total == old_total AND 无单轴回退 → ACCEPT
  └── else → REVERT to best_tex, BREAK
```

### 4.3 Gemini 调用策略

```
gemini_generate(prompt)
  ├── 1. 直连 Google API ──▶ 成功 → 返回
  │                          失败 ↓
  └── 2. CF Proxy 重试（含 DNS patch + 指数退避 ×3）
         base_url = https://cf-proxy.cailiang-thu.workers.dev/https://generativelanguage.googleapis.com
```

### 4.4 JSON 提取（通用）

```python
def _extract_json(text: str) -> dict:
    # 1. 去除 markdown ```...``` 代码围栏
    # 2. 找到第一个 { 和最后一个 }
    # 3. json.loads(substring)
```

---

## 5. 配置参考

```yaml
models:
  gemini: "gemini-3.1-pro-preview"          # Outline / Plotting code-gen / Section Writing / VLM
  gemini_fast: "gemini-3-flash-preview"      # (保留，未使用)
  gemini_image: "gemini-3-pro-image-preview" # Nano Banana 2 Pro
  claude: "claude-sonnet-4-6"                # Refinement
  claude_skill: "claude-sonnet-4-6"          # Literature Review subagent

limits:
  max_citations: 50              # Lit Review 最大引用数
  max_plot_retries: 3            # code-gen 执行失败重试次数
  refinement_rounds: 3           # 最大 refinement 迭代轮数
  refinement_style: "paperorchestra"  # "paperorchestra" (3-axis) 或 "agentreview" (single overall)
  refinement_feasibility_check_from_round: 3  # 从第 N 轮起做可行性筛选（0=禁用）
  vlm_critique_retries: 3        # VLM 质量检查 → 重新生成次数
  semantic_scholar_timeout: 30   # S2 API 超时（秒）
  llm_max_retries: 5             # LLM 调用级别重试
  compile_pdf: true              # 是否自动 latexmk 编译 PDF

verbose: true                    # true→DEBUG, false→INFO
```

**环境变量** (`.env`):

```
GEMINI_API_KEY=...
ANTHROPIC_API_KEY=...              # Nebula 星云 AI key
ANTHROPIC_BASE_URL=https://llm.ai-nebula.com  # Nebula 代理
SEMANTIC_SCHOLAR_API_KEY=          # 可选，提升限流配额
```

---

## 6. 校验 Checklist

### 6.1 输入校验

- [ ] Markdown 包含 YAML frontmatter（`---` 围栏）
- [ ] frontmatter 含 `venue` 字段（默认 neurips）
- [ ] frontmatter 含 `title` 字段（默认 Untitled）
- [ ] 包含 `# Idea Summary` section（非空）
- [ ] 包含 `# Experimental Log` section（含至少一个表格或 observation）
- [ ] 包含 `# Figures Info` section（每个图以 `## figN: name` 开头，标注 `[plot]` 或 `[conceptual]`）
- [ ] 文件编码为 UTF-8（BOM 可容忍）

### 6.2 Outline 产出校验

- [ ] `outline.visualization_plan` 非空，每项有 name/type/description
- [ ] `outline.lit_search_strategy.macro_queries` 有 3-5 条
- [ ] `outline.lit_search_strategy.micro_queries` 有 5-8 条
- [ ] `outline.sections` 包含 abstract/introduction/related_work/method/experiments/conclusion
- [ ] 每个 section 有 4-8 条 bullets

### 6.3 Figure 产出校验

- [ ] 每个 figure 对应一个 PNG 文件（>0 bytes）
- [ ] data plot 类型的 figure 数据来自 experimental_log（不是虚构的）
- [ ] conceptual 类型的 figure 风格适合学术论文（白底、无装饰）
- [ ] VLM critique 三轴均 ≥ 3（correctness, clarity, aesthetics）

### 6.4 Literature Review 产出校验

- [ ] citations 数量 ≤ max_citations（默认 50）
- [ ] 每条 citation 有 key/title/authors/year
- [ ] citation key 格式为 `lastname+year+keyword`（小写无空格）
- [ ] Semantic Scholar 验证通过的 citation 有 venue 和 abstract
- [ ] intro_section 使用 `\cite{key}` 引用，key 存在于 citations 中
- [ ] related_work_section 按 2-4 个主题 cluster 组织
- [ ] bibtex 格式正确（每条 `@article{key, ...}`）

### 6.5 Section 产出校验

- [ ] abstract 用 `\begin{abstract}...\end{abstract}` 包裹，~150 words
- [ ] method 用 `\section{Method}` 开头，~600 words
- [ ] experiments 含 `\begin{tabular}` 表格（数据与 experimental_log 一致）
- [ ] conclusion 用 `\section{Conclusion}` 开头，~200 words
- [ ] 所有 `\cite{key}` 中的 key 在 bibtex 中存在
- [ ] 所有 `\ref{fig:name}` 中的 name 在 figures 中存在

### 6.6 Assemble 产出校验

- [ ] final_tex 包含 `\documentclass{article}`
- [ ] final_tex 包含 `\begin{document}` 和 `\end{document}`
- [ ] final_tex 包含 `\bibliography{refs}`
- [ ] section 顺序：abstract → intro → related_work → method → experiments → conclusion
- [ ] title 正确嵌入 `\title{...}`

### 6.7 Refinement 产出校验

- [ ] `review_feedback.style` 为 `"paperorchestra"` 或 `"agentreview"`
- [ ] paperorchestra 模式：scores 含 clarity/presentation/soundness（各 1-10）
- [ ] agentreview 模式：scores 含 overall（1-10）+ significance_and_novelty + reasons_for_acceptance/rejection
- [ ] suggestions 为字符串数组
- [ ] revised_tex 保留所有原有 `\cite{}`、`\ref{}` key
- [ ] revised_tex 保留 `\documentclass`、`\begin{document}`、`\bibliography` 结构
- [ ] rounds_completed ≤ refinement_rounds
- [ ] 如果 round > 1 被接受：total_score 严格提升 或 持平无回退
- [ ] 如果 round ≥ feasibility_check_from_round：`feasibility_logs` 记录筛选详情
- [ ] 可行性筛选后 filtered_count ≤ original_count

### 6.8 最终输出校验

- [ ] `out/main.tex` 存在且 >1KB
- [ ] `out/refs.bib` 存在且包含 ≥5 条 `@article`
- [ ] `out/figures/` 至少 1 个 PNG
- [ ] `out/outline.json` 和 `out/reviews.json` 为有效 JSON
- [ ] （如 compile_pdf=true）`out/main.pdf` 存在

---

## 7. TODO Checklist（端到端运行）

### 7.1 环境准备

- [ ] `uv venv && uv pip install -e ".[dev]"`
- [ ] `.env` 填写 `GEMINI_API_KEY`
- [ ] `.env` 填写 `ANTHROPIC_API_KEY` + `ANTHROPIC_BASE_URL`
- [ ] （可选）`.env` 填写 `SEMANTIC_SCHOLAR_API_KEY`
- [ ] （可选）`apt install texlive-latex-extra latexmk`（PDF 编译需要）

### 7.2 运行前

- [ ] 准备 `input.md`（参考 `examples/input.md` 格式）
- [ ] 确认 `config.yaml` 模型名与 API 提供商匹配
- [ ] `pytest -v` 确认 5 passed（smoke 可 skip）

### 7.3 运行

```bash
set -a && source .env && set +a
.venv/bin/python -m paper_orchestra run --input INPUT.md --out ./out
```

### 7.4 运行后检查

- [ ] 检查 `out/main.tex` 内容（`\documentclass`、各 section 齐全）
- [ ] 检查 `out/refs.bib` 引用数量和格式
- [ ] 检查 `out/figures/*.png` 图片质量
- [ ] 检查 `out/reviews.json` 分数和建议
- [ ] （如有 PDF）检查 `out/main.pdf` 能否正常打开
- [ ] 检查日志中是否有 WARNING/ERROR 需要关注
