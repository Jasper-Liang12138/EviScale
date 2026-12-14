# Public release procedure

Proposed tag: `aaai2027-v1.0.0`.
Proposed title: **EviScale — AAAI 2027 Paper Companion v1.0.0**.
The Python package remains `6.0.0` for implementation compatibility; internal
`aha_version` and `ccea_version` values are not publication release names.
Use a prerelease until the gates below are cleared.

See [VALIDATION.md](VALIDATION.md) for checks already executed and unresolved findings.

## Release gates

- [ ] Authors confirm original code ownership, MIT choice, borrowed-code
  provenance, paper/figure permissions and expert-participation disclosures.
- [ ] Check the rebuilt public additional appendix against final CRC; replace
  it only with an identified final version and update its hash.
- [ ] Supply historical Bank/cache/trace access or retain explicit availability
  limitations; do not claim full numerical reproduction from this checkout.
- [ ] Run offline CI and hardcoding checks, dependency audit and a credential
  scan of Git history as well as the release tree. Resolve findings.
- [ ] Run actual Smoke5 with authorized data/API credentials; record status,
  commit, input hashes and output location. Do not promote skipped runs.
- [ ] Verify paper authors, title, conference metadata and final public links.
- [ ] Tag a clean reviewed commit, build assets, and verify archive contents.

## Build and publish

```bash
python -m pytest -q
python scripts/release/check_public_release.py
python -m pip install --upgrade pip setuptools
python -m pip install build pip-audit
python -m pip_audit
python -m build
# Review diff, commit and all gates before the publication commands below.
git tag -a aaai2027-v1.0.0 -m 'EviScale AAAI 2027 paper companion v1.0.0'
git push origin HEAD
git push origin aaai2027-v1.0.0
gh release create aaai2027-v1.0.0 --verify-tag \
  --title 'EviScale — AAAI 2027 Paper Companion v1.0.0' \
  --notes-file docs/RELEASE_NOTES.md paper/additional-appendix.pdf
```

Do not publish an actual final release while gates remain open. Prefer the
stable repository URL in the CRC; use the tag-specific URL for immutable
artifact references. GitHub auto-generated source archives include the
experiment package; the Python wheel intentionally contains importable runtime
and builder packages only. No new tag or remote release has been created by
preparing these files.
