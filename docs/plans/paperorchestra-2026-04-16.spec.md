# PaperOrchestra 新增需求 2026-04-16

## 1. 迁移到 google-genai SDK ✅

**来源**: code review 发现 `google-generativeai` 已 deprecated
**变更**:
- `pyproject.toml`: `google-generativeai>=0.8` → `google-genai>=1.0`
- `paper_orchestra/llm/gemini.py`: 从 `import google.generativeai as genai` 迁移到 `from google import genai` + `genai.Client()` API
- 消除 FutureWarning

## 2. Gemini CF Proxy Fallback ✅

**来源**: 用户指定"首次调用 gemini 直连，失败重试通过 cf-proxy"
**变更**:
- `paper_orchestra/llm/gemini.py`: 新增 `_direct_client()` + `_proxy_client()` 双客户端
- 首次调用走直连，失败后通过 `cf-proxy.cailiang-thu.workers.dev` Cloudflare Worker 代理重试
- 含 DNS monkey-patch（DoH 解析 + fallback Anycast IP）
- **参考**: `/home/fat/caill/thetagendata/scripts/test_cf_proxy_gemini.py`

## 3. Claude 通过 Nebula 星云 AI 代理 ✅

**来源**: 用户无直接 Anthropic API key，通过星云 AI 中转
**变更**:
- `.env`: 设置 `ANTHROPIC_BASE_URL=https://llm.ai-nebula.com` + Nebula API key
- Anthropic SDK 自动读取 `ANTHROPIC_BASE_URL` 环境变量，无需改代码
- `config.yaml` 模型名: `claude-sonnet-4-6`（Nebula 支持的模型 ID）

## 4. Nano Banana 2 Pro 图片生成 ✅

**来源**: 用户要求增加 AI 生图支持
**变更**:
- `config.yaml` + `config.py`: 新增 `models.gemini_image: "gemini-3-pro-image-preview"`
- `paper_orchestra/agents/plotting.py`: 路由逻辑
  - `type == "conceptual"` → 先调 Nano Banana 2 Pro（`gemini-3-pro-image-preview`）生成图片，失败 fallback 到 matplotlib
  - `type == "plot"` → 保持原 matplotlib 代码生成方式
- Nano Banana 调用方式: `client.aio.models.generate_content()` + `response_modalities=["TEXT", "IMAGE"]`
- 从 response parts 提取 `inline_data` → 写 PNG

## 5. 修正模型名 ✅

**来源**: smoke test 发现 `gemini-3-pro-latest` 不存在
**变更**:
- `config.yaml`: `gemini: "gemini-3.1-pro-preview"`, `gemini_fast: "gemini-3-flash-preview"`

## 6. Multi-round Refinement (AgentReview-style) ✅

**来源**: 论文 PaperOrchestra Content Refinement Agent 的完整实现
**变更**:
- `refinement.py`: 循环最多 `refinement_rounds` 轮（默认 3）
- 每轮 critique → revise → 与上轮 score 比较
- 接受条件：total score 提升，或持平且无单轴回退
- 被拒绝时 revert 到 best_tex 并提前退出
- `review_feedback` 增加 `rounds_completed` 字段

## 7. PDF 自动编译 ✅

**来源**: MVP 产物只有 .tex，用户需手动 latexmk
**变更**:
- `assemble.py`: 新增 `compile_pdf(output_dir)` 函数，调用 `latexmk -pdf`
- `__main__.py`: write_outputs 后自动编译（受 `config.limits.compile_pdf` 控制）
- latexmk 不存在时 warning 跳过，不阻塞流程
- latexmk 非零退出但 PDF 存在时仍采用（常见于引用 warning）

## 8. VLM Critic 图质量闭环 ✅

**来源**: 论文 PaperOrchestra Plotting Agent 的 VLM critic 设计
**变更**:
- `plotting.py`: 新增 `_vlm_critique()` — 送 PNG + description 给 Gemini Vision 打分
- matplotlib code-gen: 生成 PNG 后调 VLM critique，不通过则把 issues 回喂 Gemini 重新生成代码
- Nano Banana: VLM critique 不通过则 fallback 到 code-gen
- 受 `config.limits.vlm_critique_retries` 控制（默认 1）

## 9. 评分维度对齐 PaperOrchestra 原文 ✅

**来源**: PaperOrchestra 论文 Content Refinement Agent 使用 clarity/presentation/soundness
**变更**:
- `refinement.py`: `novelty` → `presentation`，对齐论文三维评分
- 评分维度: clarity (1-10) + presentation (1-10) + soundness (1-10)

## 10. 可配置 Review 风格 + 可行性筛选 ✅

**来源**: AgentReview 原版使用单一 1-10 + 4 段结构化评审；PaperOrchestra 第 3 轮+迭代需要评估 review 意见质量
**变更**:
- `config.yaml`: 新增 `refinement_style: "paperorchestra" | "agentreview"` 和 `refinement_feasibility_check_from_round: 3`
- `refinement.py`: 双模板支持
  - `paperorchestra` 模式: 3-axis (clarity/presentation/soundness) + suggestions + revised_tex
  - `agentreview` 模式: single overall 1-10 + significance_novelty + reasons_for_acceptance/rejection + suggestions + revised_tex
- **可行性筛选**: 从第 N 轮起（默认第 3 轮），review 意见先经 meta-reviewer 评估
  - APPLY: 可行、必要、不引入新问题
  - SKIP: 需要新实验/数据、改进边际、与前几轮修改矛盾、可能降低其他维度质量
  - 全部 SKIP 则提前终止迭代
  - 部分 SKIP 则仅用 filtered suggestions 重新修改
- `review_feedback` 增加 `style` 和 `feasibility_logs` 字段
