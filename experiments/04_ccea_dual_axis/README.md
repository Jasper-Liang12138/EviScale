# Candidate and Evidence Scaling

This experiment separates two effects in Candidate-Closed Evidence Adjudication:

- increasing the number of sources that can propose candidate answers;
- increasing the number of sources whose evidence is available to clause
  adjudication.

For source set `S = {Baseline, Raw, Skill}`, the runner enumerates every legal
non-empty pair `(C, E)` such that `E` is a subset of `C`. It reports candidate
coverage, final accuracy, and selection regret.

## Inputs

- A completed EviScale trace JSONL containing locked source hypotheses, evidence,
  clauses, verdicts, and gold labels.
- For formal re-adjudication, the task configuration, manifest, image root, and
  model credentials required by the Clause Verifier.

## Trace Replay

The trace replay makes no model calls. It conservatively downgrades a non-NEI
Clause Verdict to NEI when the selected evidence subset removes its decisive
evidence.

```bash
PYTHONPATH=. python experiments/04_ccea_dual_axis/scripts/analysis/run_ccea_dual_axis.py \
  --trace <trace.jsonl> \
  --out-dir <output-dir>

PYTHONPATH=.:experiments/04_ccea_dual_axis/scripts/analysis \
  python experiments/04_ccea_dual_axis/scripts/analysis/report_ccea_dual_axis.py \
  --out-dir <output-dir>
```

## Formal Re-adjudication

The formal runner freezes EA, SHG, and evidence fusion. It re-runs only the
independent Clause Verifier for each evidence-source subset, then replays the
programmatic decision for compatible candidate subsets.

```bash
PYTHONPATH=. python experiments/04_ccea_dual_axis/scripts/analysis/run_ccea_dual_axis_formal.py --help
```

## Figure

The replay reporter writes `candidate_axis.csv` and `evidence_axis.csv` to the
output directory. Render the figure from those generated files:

```bash
python experiments/04_ccea_dual_axis/figure/plot_dual_axis_scaling.py \
  --candidate-csv <output-dir>/candidate_axis.csv \
  --evidence-csv <output-dir>/evidence_axis.csv \
  --output-stem <output-dir>/dual_axis_scaling
```
