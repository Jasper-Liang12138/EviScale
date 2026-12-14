# Publication preparation validation — 2026-12-14

Base commit: `2d7695e`. Working branch: `release/aaai2027-public`.

| Check | Result |
|---|---|
| Full offline pytest suite, Python 3.11 | 345 passed, 2 skipped, 4 subtests passed |
| Architecture and hardcoding guards | Included in full suite |
| Skips | External formal Skill Bank; external trace/data for source heterogeneity |
| Current release-tree credential/generated-file pattern scan | 0 findings |
| Historical credential pattern scan | 710 reachable blob objects; 0 findings |
| Dependency consistency (`pip check`) | No broken requirements |
| Python sdist and wheel | Built successfully in /tmp/eviscale-dist |
| Wheel metadata/hygiene | License and third-party notices present; no .env/secrets paths |
| Public appendix compile | 8 pages; no undefined references or overfull boxes; underfull text warnings remain |
| Appendix extracted text | Named authors, full-question identity protocol; anonymous restriction absent |
| Actual API Smoke5 / Eval100 | Not run: matching external inputs and authorized API setup absent |
| Dependency vulnerability audit | 4 findings in transitive orjson 3.13.0; no fixed version supplied by audit database |

See [dependency-audit.json](dependency-audit.json) for vulnerability identifiers.
The validation environment's pip and setuptools were upgraded after their initial
findings. The remaining orjson dependency is pulled in through Stanza; it has not
been silently removed from the runtime or excluded from the audit. Resolve or
assess these findings before claiming security clearance.

Pattern scans are bounded checks, not proof that no secrets exist. Third-party
origin, figure permissions and code ownership require author verification.
This preparation creates no remote release or tag and does not certify complete
numerical reproduction. The source has not been pushed to GitHub.
