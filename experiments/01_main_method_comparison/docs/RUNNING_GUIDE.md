# Running Guide

All commands in this guide start from the
`experiments/01_main_method_comparison` directory. Validation commands are free; model
execution is a paid external operation.

## Prerequisites

- Python 3.10 or newer;
- access to the PCB-Bench CQ dataset and images;
- an OpenRouter account only when running paid inference;
- for EviScale, the matching Skill Bank and visual-signature cache.

The full Git repository is required for EviScale because its frozen core lives
at the repository root. The other seven methods can be run directly from this
directory.

## Installation

Create an isolated environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## API Configuration

Export the credential in the shell. Never place a real value in a tracked
file:

```bash
export OPENROUTER_API_KEY="your-key-from-the-provider-dashboard"
```

`.env.example` lists the required variable but contains no value. The runners
do not print the credential.

## Dataset Preparation

The release does not redistribute PCB-Bench. Follow the repository-level
[`data/README.md`](../../../data/README.md) to obtain the official checkout and
create the locked 100-question manifest. The short form is:

```bash
python ../../../scripts/data/prepare_pcb_bench.py \
  --source /path/to/PCB-Bench \
  --output-dir /path/to/eviscale-data
```

Then prepare:

1. `/path/to/eviscale-data/task2_eval100.jsonl`, containing exactly 100 locked CQ samples;
2. the official `Task2-Image-Text-QA_and_CQ_evaluation` directory as image root;
3. `configs/paths.yaml`, copied from `configs/paths.example.yaml`, with local
   relative or absolute paths.

Each sample requires a stable sample ID, question, ordered options, gold answer,
and image path. Validate before running:

```bash
python scripts/validate_dataset.py \
  --dataset /path/to/task2-cq-eval100.jsonl \
  --image-root /path/to/task2-images
```

## No-Cost Validation

Run the complete offline gate:

```bash
python scripts/validate_environment.py --root .
python scripts/plan_experiments.py --root .
python -m pytest tests -q
```

Validate the external dataset with the command in the previous section. The
planner must report 160 unique jobs. None of these commands makes a model call.

## Run One Job

First inspect a baseline job without paying for inference:

```bash
python scripts/run_experiment.py \
  --dataset /path/to/task2-cq-eval100.jsonl \
  --image-root /path/to/task2-images \
  --method ranked_voting_sc \
  --model qwen3_vl_30b_a3b \
  --seed 213 \
  --dry-run
```

Remove `--dry-run` to execute the 100 questions. Valid baseline method IDs are
`direct`, `graph_of_thoughts`, `self_refine`, `self_consistency`,
`ranked_voting_sc`, `debate_or_vote`, and `multi_agent_debate`.

Run EviScale with a local copy of the repository core configuration:

```bash
python scripts/run_eviscale.py \
  --config /path/to/eviscale-qwen30b-seed213.yaml
```

The EviScale YAML must reference the matching manifest, image root, Skill Bank,
signature cache, model, seed-specific sampling values, and a unique run ID.
The wrapper deliberately invokes the frozen core rather than the baseline
adapter.

## Run the Complete Matrix

Generate the canonical 160-job list:

```bash
python scripts/plan_experiments.py --root . --json > planned_jobs.json
```

Use a scheduler to invoke one explicit command per row. For the seven baseline
methods, map each row to `scripts/run_experiment.py`. For EviScale, generate
one core YAML per model and seed and invoke `scripts/run_eviscale.py`. Keep the
model, method, and seed caps explicit in the scheduler and write every job to a
unique output directory.

Do not launch a second copy of a job that already has a live process or active
lease.

## Concurrency and Cost

Concurrency changes throughput and provider pressure, not the scientific call
graph. Parallelize across seed-level jobs first. Keep one output directory per
job and respect provider rate, credit, and concurrency limits.

Approximate logical calls per question are 5 for Direct, 7 for Graph of
Thoughts, 5 for Self-Refine (plus an optional format repair), 5 for
Self-Consistency, 8 for RankedVotingSC, 30 for Debate-or-Vote, and 30 for
Multi-Agent Debate. EviScale has a data-dependent call graph. Estimate cost from a
small explicitly labeled pilot and provider-reported usage before launching
the full matrix.

Never assume that one API credential permits unlimited parallel calls. A 429,
401, or 403 response is a scheduling or account event and must not be converted
into a skipped scientific result.

## Resume an Interrupted Job

Resume a baseline job with the exact original identity:

```bash
python scripts/run_experiment.py \
  --dataset /path/to/task2-cq-eval100.jsonl \
  --image-root /path/to/task2-images \
  --method debate_or_vote \
  --model gemini_2_5_flash_lite \
  --seed 313 \
  --resume
```

Resume EviScale with:

```bash
python scripts/run_eviscale.py \
  --config /path/to/original-eviscale-config.yaml \
  --resume
```

Resume rejects provenance changes and skips only structurally valid terminal
records. Never change the seed, model, dataset digest, configuration, or output
path while resuming.

## Aggregate Results

After all requested jobs contain exactly 100 terminal records, pass their job
directories explicitly:

```bash
python scripts/aggregate_results.py \
  outputs/self_refine/gpt_5_nano/seed213 \
  outputs/self_refine/gpt_5_nano/seed313 \
  outputs/self_refine/gpt_5_nano/seed413 \
  outputs/self_refine/gpt_5_nano/seed613 \
  outputs/self_refine/gpt_5_nano/seed713 \
  --output /path/to/self-refine-gpt5nano-summary.json
```

The aggregator reports per-seed accuracy plus matched-seed mean and sample
standard deviation. It rejects duplicates, incomplete jobs, and mixed
provenance.

## Output Layout

Baseline jobs use:

```text
outputs/<method>/<model>/seed<seed>/
```

See `docs/RESULT_FORMAT.md` for file schemas. Keep generated outputs outside
version control. EviScale uses the artifact location specified in its core
configuration.

## Troubleshooting

- **Missing API key:** export `OPENROUTER_API_KEY` in the current shell.
- **Dataset validation fails:** check duplicate IDs, option order, gold labels,
  image paths, and the locked 100-sample digest.
- **HTTP 401 or 403:** stop the affected credential lane and verify account
  status; do not retry indefinitely.
- **HTTP 429:** reduce concurrency or wait for the provider limit to reset.
- **Returned model mismatch:** stop the job and inspect provider routing.
- **Existing output error:** use `--resume` only for the exact same job.
- **EviScale artifact missing:** verify the Skill Bank, signature cache, and
  manifest were generated for the same adapter and dataset split.
- **Aggregation rejects a job:** inspect `run_manifest.json` and terminal row
  counts; do not fill missing records manually.
