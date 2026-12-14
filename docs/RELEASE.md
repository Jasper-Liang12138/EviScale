# Public release procedure

Proposed tag: `aaai2027-v1.0.0`.
Proposed title: **EviScale — AAAI 2027 Paper Companion v1.0.0**.
The Python package remains `6.0.0` for implementation compatibility; internal
`aha_version` and `ccea_version` values are not publication release names.
Use a prerelease until the gates below are cleared.

See [VALIDATION.md](VALIDATION.md) for checks already executed and unresolved findings.

## Release readiness

- [x] MIT license approved by the repository owner (2026-12-14).
- [x] Code, citation, public appendix, instructions and portable configs prepared.
- [x] Original Bank/cache/Raw inputs recovered, authenticated and packaged.
- [x] Original EviScale run inventory and manifest-hash crosswalk prepared.
- [x] Offline suite, hardcoding, credential scans and dependency audit passed.
- [ ] Paid API Smoke5 on the release commit (requires configured credentials).
- [ ] Review and publish the release attachments and final tag.

The existing `aha-core-v6.0.0-repro-704cc11` release is historical and is preserved.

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
  --notes-file docs/RELEASE_NOTES.md paper/additional-appendix.pdf \
  release-assets/eviscale-aaai2027-frozen-inputs.tar.gz \
  release-assets/eviscale-aaai2027-run-inventory.json
```

Do not publish an actual final release while gates remain open. Prefer the
stable repository URL in the CRC; use the tag-specific URL for immutable
artifact references. GitHub auto-generated source archives include the
experiment package; the Python wheel intentionally contains importable runtime
and builder packages only. No new tag or remote release has been created by
preparing these files.
