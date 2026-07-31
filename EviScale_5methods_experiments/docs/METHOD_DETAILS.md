# Method Details

The settings below are scientific parameters. They are frozen for the paper
reproduction and are not general recommendations.

## Graph of Thoughts

Each question uses seven logical calls:

1. three deterministic candidate branches;
2. one deterministic visual audit for each candidate;
3. one deterministic aggregation call over the two highest-scoring branches.

Candidate and aggregation calls use `temperature=0.0`, `top_p=1.0`, and
`max_tokens=1200`. Audit calls use the same sampling values and
`max_tokens=1000`. Strict JSON objects are parsed at every stage.

## Self-Refine

Each question uses an initial answer followed by two feedback/refinement
cycles: five logical calls in the normal path. Initial generation uses
`temperature=0.4` and `max_tokens=600`; feedback uses `temperature=0.3` and
`max_tokens=700`; refinement uses `temperature=0.2` and `max_tokens=700`.
`top_p=1.0` throughout. If the final answer marker cannot be parsed, one
format-repair call is allowed with `temperature=0.0` and `max_tokens=64`. The
repair recovers the intended option and is not allowed to reconsider the task.

## RankedVotingSC

Each question uses eight independent complete-ranking ballots. Ballots use
`temperature=0.7`, `top_p=0.9`, and `max_tokens=256`; derived seeds are
`seed + ballot_index`. A ballot is valid only if every option label appears
exactly once. The primary decision is mean reciprocal rank voting (MRRV).

## Debate-or-Vote

Each question uses five agents, one initial round, and five revision rounds,
for 30 logical calls. Calls use `temperature=1.0`, `top_p=0.9`, and
`max_tokens=384`. Every agent sees the other agents' most recent opinions
before revising. The primary result is the majority answer after the final
revision round. The initial-round vote is retained only as an auxiliary result.

## EviScale

EviScale uses the full frozen repository core:

- experience admission from the matching Skill Bank;
- source-separated candidate generation from baseline, raw, and skill
  evidence;
- clause-level evidence verification;
- contrastive and strict evidence adjudication;
- at most two audit rounds.

The method also depends on the matching dataset manifest, visual-signature
cache, Skill Bank, adapter version, and core configuration. For that reason the
release does not provide a reduced sample-level substitute. Use
`scripts/run_eviscale.py`, which delegates to the frozen core runner in the
repository root.

## Supplementary: All-Evidence One-Shot with EA

This separately labeled experiment consumes the first-round EA admission from
the matching EviScale source trace. It exposes admitted raw memory, historical
images, and Skills as optional context, keeps the current image authoritative,
and makes one strict answer request. It is not a primary-matrix method and must
not be presented as directly comparable without its supplementary label and
source-trace dependency.
