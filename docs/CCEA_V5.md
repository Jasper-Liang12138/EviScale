# CCEA v5 Source-Grounded Clause Adjudication

CCEA v5 consumes three locked source hypotheses and never creates a candidate.

~~~text
Supporting Evidence from each source
→ anonymous strict-equivalence fusion
→ one independent VLM call per Clause
→ ENTAILED / CONTRADICTED / NEI
→ Python expression truth
→ FULL / PARTIAL / INVALID / NEI
~~~

Clause Verifier may use multiple Evidence items and the current image. Non-NEI verdicts require valid decisive Evidence IDs. Missing evidence is not contradiction. Python applies AND/OR and adapter-provided Query Polarity without semantic reinterpretation.

When all candidates are explicitly INVALID and an untried answer exists, the coordinator passes invalid answers, failed clauses, and missing evidence dimensions into one full retry round. NEI does not trigger answer exclusion.
