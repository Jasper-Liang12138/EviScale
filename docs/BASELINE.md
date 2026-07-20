# AHA Core v6.0 Reference

Migration reference, Task2 Eval100:

~~~text
Strict accuracy:  75/100
Candidate Oracle: 78/100
Baseline:         71/100
Raw:              72/100
Skill:            72/100
~~~

Configuration: qwen/qwen3-vl-30b-a3b-instruct, Simple Kimi Bank, all SHG temperatures 0.8, independent Clause Verifier, and at most two all-INVALID audit rounds.

First formal v6 acceptance:

- 100 canonical results and zero final skipped samples.
- Strict accuracy at least 75%.
- Candidate Oracle at least 78%.
- Complete source, audit, token, cost, and retry metrics.
- Historical v4.2 artifacts remain read-only.

The archived v4.2 implementation is characterization data, not an executable compatibility mode in v6.
