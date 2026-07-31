# Reproducibility Contract

## Matched design

The formal comparison uses the same 100 PCB-Bench CQ sample IDs for every
model, method, and seed. The five matched seeds are `213`, `313`, `413`, `613`,
and `713`. Aggregate only complete 100-sample jobs and preserve the pairing by
seed when computing differences, confidence intervals, or paired tests.

## Frozen factors

The following must remain unchanged:

- provider model identifiers;
- prompts and response contracts;
- temperatures, top-p values, token limits, and derived seeds;
- candidate, ballot, agent, debate-round, and refinement-round counts;
- parsers, repair rules, vote logic, and aggregation logic;
- EviScale core version, adapter version, Skill Bank, representation cache,
  and candidate-source semantics;
- ordered sample-ID set.

A change to any frozen factor is a new experimental condition.

## Data integrity

The formal loader requires 100 unique samples with image paths, questions,
options, and gold answers. Record the dataset SHA-256 and the locked sample-ID
digest in every run. The release deliberately excludes the dataset and images;
obtain them under the dataset's own access and license terms.

## Provider integrity

The runner records the requested and returned model identifiers, provider
usage, stage, sampling parameters, and sanitized failure metadata. A returned
model that does not match the requested base model is rejected. Credentials
must be supplied only through environment variables.

## Completion rule

A seed-level job is complete only when it has exactly one terminal record for
each of the 100 locked samples. Accuracy is `correct / valid`; skipped or parse
failure records remain auditable and are never silently discarded. The strict
aggregator rejects duplicates, incomplete jobs, and mixed provenance.

## Statistical reporting

Report the arithmetic mean and sample standard deviation across the five
matched seeds. For method differences, use matched-seed differences rather
than treating the ten method runs as independent. Any bootstrap or paired test
must state its resampling unit, number of resamples, confidence level, and
random seed.
