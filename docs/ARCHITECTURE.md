# PCB-AHA Architecture

```text
Current problem + external experience
                 |
                 v
      Experience Admission (EA)
                 |
                 v
 Source-Separated Hypothesis Generation (SHG)
       baseline | raw | skill
                 |
                 v
 Cross-Candidate Evidence Adjudication (CCEA)
                 |
                 v
      evidence decision + strict answer
```

EA filters Raw Visual Cases and retrieved Skill Cards. SHG generates one `SourceHypothesis` per admitted source. CCEA normalizes observations, verifies them against the current image, grounds option clauses, constructs answer bundles, and resolves or explicitly leaves the case unresolved.

The core consumes `SkillBankArtifact`; it does not know how a Bank was induced. Builders implement `SkillBankBuilder` and are registered explicitly.

---

# PCB-AHA 架构（中文）

```text
当前问题 + 外部经验
        |
        v
   经验准入（EA）
        |
        v
来源隔离的假设生成（SHG）
 baseline | raw | skill
        |
        v
跨候选证据裁决（CCEA）
        |
        v
  证据结论 + 严格答案
```

EA 负责过滤 Raw Visual Case 和检索到的 Skill Card。SHG 为每个获准来源各生成一个 `SourceHypothesis`。CCEA 负责规范化 observations、根据当前图片验证 observations、将证据对齐到真实选项 clauses、构建答案级 evidence bundles，并给出已验证结论；若证据不足，则显式保留为 unresolved。

核心框架只消费标准化的 `SkillBankArtifact`，不关心 Skill Bank 如何归纳生成。各类 Builder 实现统一的 `SkillBankBuilder` 接口，并通过注册机制显式接入。
