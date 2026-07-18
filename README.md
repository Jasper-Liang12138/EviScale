# PCB-AHA

PCB-AHA is a source-fair, auditable framework for multimodal reasoning with external experience. The public framework is **AHA 5.0.0**; the frozen adjudication behavior in this release is **CCEA v4.2**.

PCB-AHA 是一个面向外部经验增强多模态推理的、来源公平且可审计的框架。当前公共框架版本为 **AHA 5.0.0**，本次发布保留的证据裁决机制版本为 **CCEA v4.2**。

## Architecture / 整体架构

```mermaid
flowchart LR
    I["InferenceInput<br/>question + options + media"] --> EA["Stage 1: EA<br/>Experience Admission"]
    R["Raw Experience Store"] --> EA
    S["Skill Bank"] --> EA
    EA --> B["Baseline context"]
    EA --> X["Admitted Raw context"]
    EA --> K["Admitted Skill context"]
    B --> SHG["Stage 2: SHG<br/>Source-Separated Hypothesis Generation"]
    X --> SHG
    K --> SHG
    SHG --> H["Locked Baseline / Raw / Skill hypotheses"]
    H --> CCEA["Stage 3: CCEA<br/>Cross-Candidate Evidence Adjudication"]
    CCEA --> O["AHAResult + auditable trace"]
```

### Stage 1 — Experience Admission (EA) / 经验准入

EA retrieves external cases and Skill Cards, audits whether they are transferable to the current problem, and exposes only admitted material downstream. Rejected memory is not visible to SHG.

EA 负责检索历史案例和 Skill Cards，审计它们是否适用于当前问题，并且只把通过准入的内容交给下一阶段。被拒绝的经验不会进入 SHG。

For the current Task2 adapter:

- Raw retrieval ranks the training memory by visual, question, and option similarity and recalls the top 3 cases.
- EA audits all 3 cases independently and selects at most one strict `USE` case by: more `yes`, fewer `no`, more `partial`, then higher retrieval score.
- A case is eligible only when `transfer_decision == use` and none of the three match fields is `no`.
- If no case is eligible, Raw-SHG still answers but receives only the current input; no historical image, signature, text, options, or answer is passed downstream.
- Skill retrieval prefers the same question intent and ranks by `0.7 × visual-field overlap + 0.3 × question/options text overlap`.
- The top-6 Skill Cards enter a VLM Gate: `APPLICABLE | UNCERTAIN | REJECT`.
- EA selects 1–3 non-rejected cards with relevance and visual-dimension complementarity; all rejected means the Skill source abstains.

当前 Task2 adapter 中：Raw 先按视觉、问题和选项相似度召回 top-3，再逐条审计。只有 `transfer_decision == use` 且三个匹配字段都不是 `no` 的案例可以进入 Raw-SHG；候选按 `yes` 更多、`no` 更少、`partial` 更多、检索分更高的顺序选 top-1。若三条都不合格，Raw-SHG 仍然作答，但只接收当前输入，不接收任何历史图片、签名、文本、选项或答案。Skill 则优先召回相同问题意图，按 `0.7 × 视觉字段重合 + 0.3 × 问题/选项文本重合` 排序，top-6 经过 Gate 后录用 1–3 张。

### Stage 2 — Source-Separated Hypothesis Generation (SHG) / 来源隔离假设生成

SHG runs three independent sources exactly once:

1. **Baseline** sees only the current problem.
2. **Raw** sees the current problem and admitted historical case fields.
3. **Skill** sees the current problem and 1–3 admitted procedural Skill Cards.

Each source produces a `SourceHypothesis` with a locked `AnswerValue`, observations, claims, reason, and provenance. Sources cannot read one another's answers. CCEA cannot create a fourth candidate or reopen locked answers.

SHG 分别运行 Baseline、Raw、Skill 三路。三路互相不可见，每路只生成一次并锁定答案。输出统一为 `SourceHypothesis`，包含锁定答案、观察、主张、理由和来源信息。CCEA 不能生成第四个候选，也不能重新修改三路答案。

### Stage 3 — Cross-Candidate Evidence Adjudication (CCEA) / 跨候选证据裁决

CCEA v4.2 performs a source-fair comparison among locked candidates:

```text
candidate observations
→ atomic observation normalization
→ current-input verification
→ candidate clause compilation
→ evidence-to-clause alignment
→ FULL / PARTIAL / INVALID bundles
→ evidence decision
→ contrastive comparison when tied
→ forced choice when still unresolved
```

Repeated evidence from multiple sources does not gain extra weight. Source identity, historical accuracy, candidate order, and Baseline fallback are not decision features. Task-specific answer semantics and special rules belong to the adapter rather than the generic CCEA core.

CCEA 先把三路观察合并为原子证据，再根据当前输入独立验证，随后把证据对齐到候选命题并构建 `FULL / PARTIAL / INVALID` Bundle。多来源重复同一事实不会增加权重；来源身份、历史正确率、候选顺序和 Baseline fallback 都不能参与裁决。任务特异的答案语义和特殊规则由 adapter 提供，不写入通用 CCEA 核心。

## Code Layout / 代码结构

```text
pcb_aha/
  contracts.py                 public AHA data contracts / 公共数据契约
  ports.py                     adapter and storage interfaces / 接口定义
  retrieval.py                 task-neutral weighted retrieval / 通用检索
  prompting.py                 source-fair core prompts / 核心公平约束
  pipeline.py                  EA → SHG → CCEA orchestration / 三阶段编排
  runtime.py                   stores, caches, artifact writer / 运行时组件
  reporting.py                 task-neutral metrics / 通用指标
  vlm_client.py                strict JSON VLM client / VLM 调用与重试
  stages/
    experience_admission.py    Stage 1 EA
    hypothesis_generation.py   Stage 2 SHG
    evidence_adjudication.py   Stage 3 CCEA
  adapters/
    registry.py                task adapter registry / adapter 注册
    reference_text_qa.py       text-QA reference adapter / 文本 QA 示例
    task2/                     PCB-Bench Task2-specific policies / Task2 规则

skill_builders/
  base.py                      SkillBankBuilder protocol
  registry.py                  Builder registry
  task2/simple_kimi_v1/        only formal Task2 Builder / 唯一正式 Task2 Builder

scripts/aha/                   stable release CLIs / 稳定 CLI
configs/                       versioned experiment configs / 版本化配置
tests/                         unit and characterization tests / 测试
docs/                          architecture and contributor guides / 文档
```

The generic `pcb_aha` package must not import a concrete Skill Builder. PCB fields, Task2 intents, A–E semantics, and Task2 special-answer rules must remain under `pcb_aha/adapters/task2/`.

通用 `pcb_aha` 包禁止导入具体 Skill Builder。PCB 字段、Task2 意图分类、A–E 答案语义以及 Task2 特殊答案规则必须留在 `pcb_aha/adapters/task2/`。

## Current Task2 Release / 当前 Task2 正式方案

- Adapter: `pcb_bench.task2`
- AHA version: `v5.0`
- CCEA version: `v4.2`
- Skill Builder: `task2.simple_kimi_v1`
- Skill Bank: 43 two-level Kimi-induced cards
- Formal model default: `qwen/qwen3-vl-30b-a3b-instruct`
- Python: `>=3.10`

The Builder groups all training examples by five Task2 intents, performs batched first-level induction with Kimi K2.5, performs one broad second-level induction per intent, validates the schema, assigns stable IDs, and emits a standard `SkillBankArtifact`. Runtime code consumes only the artifact schema and does not depend on Builder internals.

Builder 将训练样本按五类 Task2 问题意图分组，使用 Kimi K2.5 完成分批一级归纳和每组一次的宽松二级归纳，再执行 schema 校验和稳定 ID 分配，最终输出标准 `SkillBankArtifact`。运行时只读取 artifact，不依赖 Builder 内部实现。

## Quick Start / 快速开始

### 1. Install / 安装

```bash
cd /work/home/PCB_AHA/AHA_core_method
python -m pip install -e '.[dev]'
```

Configure the model endpoint without committing credentials:

```bash
export OPENROUTER_API_KEY='...'
export OPENROUTER_BASE_URL='https://openrouter.ai/api/v1'  # optional
```

不要把 API key 写入仓库。数据集、图片、表示缓存和 Skill Bank 也不应提交到源码仓库。

### 2. Run offline tests / 运行离线测试

```bash
python -m pytest -q
```

The `aha-core-v5.0.0` release passes 147 offline tests.

### 3. Check an experiment environment / 检查实验环境

```bash
python scripts/aha/check_environment.py \
  --config configs/smoke/task2_ccea_v42_smoke5.yaml
```

This checks Python, credentials, manifest, image root, Skill Bank, and cache paths without calling the model API.

该命令不会调用模型，只检查 Python、凭据、manifest、图片目录、Skill Bank 和缓存路径。

### 4. Run Smoke5 / 运行 Smoke5

```bash
python scripts/aha/run_experiment.py \
  --config configs/smoke/task2_ccea_v42_smoke5.yaml
```

Every `run_id` must be unique. Outputs are written to:

```text
/work/home/PCB_AHA/artifacts/<artifact_tier>/<run_id>/
  config.resolved.yaml
  provenance.json
  status.json
  trace.jsonl
  report.json
```

每个 `run_id` 必须唯一。`trace.jsonl` 保存逐题完整三阶段记录，`report.json` 保存汇总指标，`provenance.json` 保存 commit、配置、数据和 Skill Bank 哈希。

### 5. Validate a run / 验证实验产物

```bash
python scripts/aha/validate_run.py \
  --run-dir /work/home/PCB_AHA/artifacts/smoke/<run_id>
```

Validation requires a complete run, matching report/trace counts, no duplicate sample IDs, zero infrastructure failures, clean Git provenance, and complete Skill Bank provenance.

验证要求实验状态完整、report 与 trace 数量一致、样本 ID 不重复、基础设施失败为 0、Git provenance 干净且 Skill Bank provenance 完整。

Promote a validated staging run only when it is ready to become immutable:

```bash
python scripts/aha/validate_run.py \
  --run-dir /work/home/PCB_AHA/artifacts/staging/<run_id> \
  --promote
```

### 6. Build a new Task2 Skill Bank / 构建新的 Task2 Skill Bank

```bash
python scripts/aha/build_skill_bank.py \
  --builder task2.simple_kimi_v1 \
  --config <builder-config.yaml>
```

This operation sends configured training images, questions, options, and correct option text to the configured model provider. Confirm data-export permission and cost before running it. Existing formal experiments should normally reuse the validated 43-card Bank.

该命令会把配置中的训练图片、问题、选项和正确选项文本发送给模型服务。运行前必须确认数据外发许可和费用。普通正式实验应优先复用已经验证的 43 张 Bank。

### 7. Replay CCEA only / 只重放 Stage3

```bash
python scripts/aha/replay_ccea.py \
  --manifest <manifest.jsonl> \
  --trace-in <existing-trace.jsonl> \
  --out <report.json> \
  --trace-out <replay-trace.jsonl> \
  --image-root <image-directory>
```

Use replay only when Candidate Cards are already locked and EA/SHG must remain unchanged.

只有在三路 Candidate Cards 已锁定、且 EA/SHG 必须保持不变时，才使用 Stage3 replay。

## Experiment Configuration / 实验配置

A run YAML declares:

```yaml
aha_version: v5.0
ccea_version: v4.2
task_adapter: pcb_bench.task2
skill_builder: task2.simple_kimi_v1
model: qwen/qwen3-vl-30b-a3b-instruct
artifact_tier: smoke
run_id: unique_run_name

paths:
  manifest: /path/to/manifest.jsonl
  skill_bank: /path/to/skill_bank.json
  signature_cache: /path/to/signatures.jsonl
  image_root: /path/to/images

run:
  train_limit: 170
  eval_limit: 5
  eval_splits: [val]

admission:
  skill_retrieval_top_k: 6
  max_admitted_skills: 3
  admit_uncertain: true
```

The configured `skill_builder` must match the `builder_id` stored in the Skill Bank artifact. The inference pipeline never reads gold answers through `InferenceInput`.

配置中的 `skill_builder` 必须与 Skill Bank artifact 内的 `builder_id` 一致。推理阶段只接收不含 gold answer 的 `InferenceInput`。

## Adding a New Task / 新任务接入

1. Implement dataset decoding and `ProblemInstance` construction.
2. Define `TaskCapabilities` for text/image and MCQ/free-form output.
3. Implement adapter-owned admission, answer semantics, evidence policy, and domain prompt context.
4. Register the adapter in `pcb_aha/adapters/registry.py`.
5. If needed, implement a separate `SkillBankBuilder` plugin that emits `SkillBankArtifact`.
6. Add adapter unit tests plus an EA → SHG → CCEA end-to-end Fake-VLM test.

接入新任务时，应把数据读取、能力声明、准入策略、答案语义、证据维度和领域 prompt 放入独立 adapter。Skill 构建方案作为单独 Builder 插件存在，不能反向污染通用核心。必须增加 adapter 单测和 Fake-VLM 三阶段端到端测试。

## Development Rules / 开发规则

- Keep `/work/home/PCB_AHA/AHA_core_method` release-oriented and Git clean.
- Develop experiments in dedicated worktrees under `/work/home/PCB_AHA/worktrees/`.
- Put exploratory code in `experiments/<name>/`, not `pcb_aha/` or `scripts/aha/`.
- Write outputs only under `/work/home/PCB_AHA/artifacts/<tier>/<run_id>/`.
- Keep datasets read-only under `/work/home/PCB_AHA/data/`; shared caches belong in `/work/home/PCB_AHA/cache/`.
- Never use source weights, candidate order, or historical accuracy in CCEA decisions.
- Do not modify CCEA behavior while claiming a Builder-only or organization-only change.

正式源码目录应保持 Git clean。探索实验必须使用独立 worktree；临时代码不要放进正式 core 和稳定 CLI；结果、数据和缓存严格分区。任何 Builder 或目录重构都不得暗中改变 CCEA 行为。

## Documentation / 进一步文档

- `docs/ARCHITECTURE.md` — detailed AHA contracts and data flow / 详细架构与数据流
- `docs/BASELINE.md` — frozen release baseline / 冻结基线
- `docs/EXPERIMENT_GUIDE.md` — experiment placement and tiers / 实验分区与结果等级
- `docs/REPOSITORY_LAYOUT.md` — collaborator file-placement guide / 合作者文件放置指南
- `docs/legacy_source_map.md` — read-only legacy implementation map / 历史源码映射

Release tag: `aha-core-v5.0.0`.
