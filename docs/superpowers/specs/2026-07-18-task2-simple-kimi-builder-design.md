# Task2 Simple Kimi Builder Migration Design

## Objective

Replace the formal Task2 v4.2 Skill Builder and its type-specific runtime admission with the tested two-level Kimi builder from `worktrees/simple-skill-bank/experiments/task2_simple_kimi_v1/`.

The migration changes Task2 Skill construction, retrieval, admission, and Skill hypothesis validation. It does not change generic EA/SHG orchestration or CCEA v4.2 evidence adjudication.

## Builder Boundary

- Delete `skill_builders/task2/v42/` and its registry entry.
- Add `skill_builders/task2/simple_kimi_v1/` as the only formal Task2 builder.
- Preserve the two-level induction flow: 170 train samples, five question-intent groups, batches of at most eight, first-level provisional skills, and one broad second-level induction per intent.
- Use `moonshotai/kimi-k2.5` and the existing standard `SkillBankArtifact` output.
- Keep schema validation, stable program-generated IDs, sample coverage, call trace, and duplicate diagnostics.
- Do not add post-second-level automatic deduplication.

## Formal Bank

The initial formal runtime Bank is the existing 43-card artifact:

```text
/work/home/EviScale/artifacts/development/task2_simple_kimi_v1/skill_bank.json
```

Its cards contain:

```text
skill_id
question_intent
visual_dimensions
required_visual_fields
applicability_conditions
procedure
failure_boundaries
support_sample_ids
```

Runtime code must not require `skill_kind`, `DECISION_PROGRAM`, `VISUAL_PRIMITIVE`, or Builder-specific metadata.

## Task2 Admission

Retrieval first prefers cards with the same inferred question intent. Ranking uses:

```text
0.7 * visual-field overlap
+ 0.3 * question/options text overlap
```

The retriever returns top-6, filling from other intents only when the matching intent has fewer than six cards.

The VLM Gate audits each retrieved card as `APPLICABLE`, `UNCERTAIN`, or `REJECT`. Selection orders `APPLICABLE` before `UNCERTAIN`, then uses relevance, required-evidence completeness, retrieval score, and incremental visual-dimension coverage. It admits one to three cards when any non-rejected card exists. If all six are rejected, the Skill route abstains.

There is no forced admission and no type quota.

## Skill Hypothesis

The Skill SHG prompt receives only admitted cards and admitted audit summaries. It must re-observe the current image and treat each Skill as a procedure, not as current evidence or an inherited answer.

Validation requires:

- the answer is a current non-special Task2 option;
- every referenced Skill ID belongs to the admitted set;
- at least one admitted Skill is used;
- each use records current-image observed fields and a non-empty operation result;
- each mapped option equals the locked answer.

The old Decision Program and intermediate-concept requirements are removed. One existing repair call remains available for an invalid Skill hypothesis.

## Configuration And Reporting

- Change formal, smoke, and development configs to `skill_builder: task2.simple_kimi_v1`.
- Point Task2 runs to the 43-card Bank above or to a newly built artifact with the same schema.
- Report retrieved count, admitted count, admission distribution, Skill coverage, Skill active accuracy, and Candidate Oracle metrics.
- Remove Decision/Primitive activation metrics from new Task2 reports.

## Tests And Acceptance

- Builder contract and schema tests cover all 170 samples, two induction levels, stable IDs, and at least 30 final cards.
- Retrieval tests cover same-intent priority, score calculation, top-6 fill, and deterministic ties.
- Admission tests cover 1-3 selection, dimension complementarity, and all-reject abstention.
- SHG tests cover admitted-ID subset enforcement, current-image operation results, and one repair.
- Existing generic EviScale and CCEA v4.2 tests remain green.
- Smoke5 must complete 5/5 with zero infrastructure failures and non-zero Skill active coverage.

## Non-Goals

- No CCEA algorithm or prompt changes.
- No Stanza, Scene Facts, Inference Edges, or Cross-Check additions.
- No compatibility wrapper for `task2.v42`.
- No migration of historical reports or immutable legacy artifacts.

## 中文摘要

正式 Task2 Skill 构建方案改为 Simple Kimi 两级归纳，并删除旧 `task2.v42` Builder。运行时使用统一的 43 张 Skill schema，不再区分 Decision Program 和 Visual Primitive。召回 top-6，Gate 后录用 1-3 张非 REJECT Skill；全部 REJECT 时 Skill 路 abstain。Skill SHG 只校验 admitted ID、当前图片操作结果和答案映射。通用 EviScale 核心与 CCEA v4.2 保持不变。
