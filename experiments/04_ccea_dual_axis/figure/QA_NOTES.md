# CCEA Dual-Axis Scaling Figure

## Figure contract

- Core conclusion: Candidate-source scaling expands answer coverage, whereas evidence-source scaling reduces selection regret and converts available coverage into final accuracy.
- Archetype: Quantitative grid with two aligned panels.
- Target output: Double-column manuscript figure, approximately 183 mm wide.
- Backend: Python/Matplotlib only.
- Panel a: Candidate scaling at fixed `k_E=1`.
- Panel b: Evidence scaling at fixed `k_C=3`.
- Primary evidence: Candidate coverage, final accuracy, and their shaded difference.
- Statistics: Deterministic Eval100 aggregate percentages; no error bars are implied.
- Source data: `dual_axis_scaling_data.csv`.

## Integrity and interpretation

- All six reported configurations are plotted; no rows are excluded.
- Both panels use the same y-axis range and metric definitions.
- Selection regret is defined as `coverage - accuracy` in percentage points.
- The y-axis is truncated to emphasize small scaling differences; exact values are printed at each point.
- The figure does not imply confidence intervals or replicate variability because only aggregate Eval100 results are available.
