# Publication preparation validation — 2026-12-14

Base commit: 2d7695e. Branch: release/aaai2027-public.

| Check | Result |
|---|---|
| Full offline suite, Python 3.11 | 350 passed, 2 external-artifact skips, 4 subtests passed |
| Architecture/hardcoding guards | Passed in full suite |
| Release-tree credential/generated-file scan | 0 findings |
| Historical credential pattern scan | 710 reachable blobs; 0 findings |
| pip check | No broken requirements |
| Dependency audit | No known vulnerabilities in the validated environment |
| Stanza 1.13.0 | Real archived English models loaded and parsed offline |
| Frozen auxiliary inputs | 43 cards, 170 Raw records, 270 representations; hashes verified |
| Skill supports | 148 unique IDs; all training; zero evaluation overlap |
| Upstream data preparation | Real local upstream files/images verified; both manifest hashes reproduced |
| Original/rebuilt manifest comparison | All 270 records identical outside metadata, including order |
| Full image-text duplicate check | 0/100 evaluation questions match source questions; decoded image pixels, normalized stem and unordered choices |
| Original EviScale reference records | 20 reports and traces authenticated against their archived checksum index |
| Python sdist/wheel | Built successfully; license/notices and file hygiene checked |
| Public appendix | Compiled without undefined references/overfull boxes; spacing warnings remain |
| Actual paid API Smoke5/Eval100 | Not run; OPENROUTER_API_KEY is absent from the current environment |

Stanza 1.15 pulled in flagged orjson; Stanza 1.14 introduced a separate model-
loading advisory. The Task2 extra now pins tested Stanza 1.13.0, requiring no
orjson. No advisory was excluded or ignored. See dependency-audit.json.
The environment's pip/setuptools were upgraded. Audit results are time-specific.

MIT was explicitly approved by the repository owner on 2026-12-14. Upstream
benchmark content, paper figures and model services retain their own terms.
Pattern scans are bounded checks rather than a comprehensive rights audit.
The auxiliary and reference assets are prepared under ignored release-assets/;
publication status is tracked separately from these local validation results.
