# Artifact availability and limits

| Material | In this checkout | Consequence |
|---|---|---|
| Generic pipeline, task adapter and Skill builder | Yes | Inspect and execute current implementation |
| Eight experiment modules and claim map | Yes | Runnable controls, subject to external inputs |
| Frozen 270-row split, source revision, checksums, preparation script | Yes | Reconstruct inputs from independently acquired upstream data |
| PCB-Bench text/images | No | Acquire upstream; rights remain upstream |
| Original 43 Skill Cards and signature cache | No | Exact historical inference needs matching external artifacts |
| Five-seed original traces for every method/model | No | Full table and paired-statistic verification is unavailable from checkout alone |
| Original complete API billing and request records | No | Published cost estimates cannot be independently invoiced here |
| Public additional appendix PDF and source | Yes | See paper/README.md for checksum and version caveat |

Missing artifacts are not evidence of zero failures or confirmed agreement.
In particular, original per-run Oracle values for all models, denominator
reconciliation, gate-route counts, and MAD configuration-to-prediction matching
must be checked against records before making stronger reproducibility claims.
A rerun with a regenerated Bank is a new experiment and must be labelled so.

Source question IDs are disjoint from evaluation IDs. Same-image different-text
items are distinct questions under the paper's multimodal question protocol;
this does not establish image-level or source-domain independence.
