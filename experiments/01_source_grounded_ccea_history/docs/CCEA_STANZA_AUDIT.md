# CCEA v4.2 Stanza + Audit Experiment

This worktree keeps the CCEA v4.2 evidence flow and adds four mechanisms:

1. Stanza safely parses option clauses with exact source offsets.
2. Python determines question polarity and computes three-valued expression truth.
3. A source-blind VLM fusion planner proposes only strict-equivalence groups; Python
   merges provenance while retaining one original observation text verbatim.
4. One optional EA -> SHG -> CCEA retry runs only when both the primary alignment
   and its audit explicitly contradict every locked candidate with grounded evidence.

Arm E keeps the original CCEA candidate and clause identifiers so the AO-fusion effect
is isolated. Opaque CCEA identifiers remain an independent, disabled configuration for
future Arm F. The experiment does not contain Scene Facts,
Inference Edges, Scene Cross-Check, source weighting, forced Skill admission, or
three-round answer exclusion.

## Flow

```text
EA
-> Baseline / Raw / Skill (one locked answer per source)
-> Python creates source-blind observation IDs
-> VLM proposes strict-equivalence ID groups only
-> Python merges original observation texts and provenance
-> VLM atomic-observation verification
-> VLM clause alignment
-> one-pass alignment audit on candidate disagreement or grounded all-INVALID
-> Stanza clauses + Python polarity and bundle logic
-> twice-confirmed grounded all-INVALID only: one EA / SHG / CCEA retry
-> contrastive comparison / strict forced choice
```

Missing evidence maps to `NEI`, not `INVALID`. An answer is eligible for exclusion
only when its opposite truth is supported by a valid Evidence Argument citing at
least one `VERIFIED` Atomic Observation.

## Offline Setup

```bash
pip install -e '.[dev]'
python -c "import stanza; stanza.download('en', processors='tokenize,pos,lemma,constituency')"
```

Formal execution never downloads a model automatically. Missing Stanza models stop
the pipeline before the first sample.

The VLM fusion planner receives only anonymous IDs, original texts, and dimensions.
It cannot see the question, options, image, answer, candidate source, or provenance;
it cannot generate, split, rewrite, or verify facts. Its strict JSON Schema allows only
disjoint `merge_groups`. Invalid plans and provider failures become an identity
partition, so every proposal is retained and the sample continues.

## Replay

Use `--audit-rounds 1` for the Stanza + Python-polarity control and
`--audit-rounds 2` for the complete experiment.

```bash
python scripts/aha/replay_ccea.py \
  --manifest /work/home/PCB_AHA/data/manifests/task2_seed13_170_50_50.jsonl \
  --trace-in SOURCE_TRACE.jsonl \
  --skill-bank /work/home/PCB_AHA/artifacts/development/task2_simple_kimi_v1/skill_bank.json \
  --signature-cache /work/home/PCB_AHA/cache/signatures/task2_seed13.jsonl \
  --image-root /work/home/PCB_AHA/data/Task2-Image-Text-QA_and_CQ_evaluation \
  --out-dir /work/home/PCB_AHA/artifacts/development/OUTPUT_NAME \
  --audit-rounds 2 \
  --no-blind-ccea-ids
```

## 中文说明

这个实验保留 v4.2 的主流程，增加四点：Stanza 安全拆分选项、Python
判断题目极性并执行三值逻辑、VLM 引导的 AO 严格等价融合，以及最多一次
证据审计重试。VLM 只返回哪些匿名 observation ID 可以合并，不看题目、选项、
图片、答案或来源，也不能生成、拆分、改写和验证事实。Python 只从原 observation
中逐字选择 canonical 文本并合并 provenance；异常时全部保留，不中断样本。

Arm E 保持原 CCEA candidate/clause ID，用来单独测量 AO Fusion 的作用；答案 ID
匿名化留给后续独立的 Arm F，不与本实验混在一起。

只有 Primary Alignment 和 Alignment Audit 都把所有已锁定候选判为有明确
当前图片反证的 `INVALID`，系统才会把失败 clause 和缺失证据维度反馈给 EA，
把相同审计和已否定答案反馈给 SHG，然后完整重跑一次。单纯看不清、缺少
证据或两次 Alignment 结论不一致都不会触发排除。
