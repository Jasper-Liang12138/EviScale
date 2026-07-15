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
