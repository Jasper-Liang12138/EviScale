#!/usr/bin/env python3
"""Offline release-tree hygiene checks; never prints credential values."""
from __future__ import annotations
import hashlib
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    paths = subprocess.check_output(
        ['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z'],
        cwd=ROOT,
    ).decode().split('\0')
    findings = []
    patterns = [
        re.compile(rb'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),
        re.compile(rb'\bgh[pousr]_[A-Za-z0-9]{30,}'),
        re.compile(rb'\bsk-(?:or-v1-)?[A-Za-z0-9_-]{32,}'),
    ]
    for relative in sorted(set(paths) - {''}):
        path = ROOT / relative
        if not path.is_file():
            continue
        parts = Path(relative).parts
        if (path.name.startswith('.env') and path.name != '.env.example') or path.suffix == '.env' or any(
            part in {'secrets', 'runs', 'artifacts', '__pycache__'} for part in parts
        ):
            findings.append(f'private/generated file: {relative}')
        if path.suffix.lower() in {'.pdf', '.png', '.jpg', '.jpeg', '.gif'}:
            continue
        content = path.read_bytes()
        if any(pattern.search(content) for pattern in patterns):
            findings.append(f'possible credential (value withheld): {relative}')
    expected = 'cbe9bb1240922c7520376db632f2d01352f13a16a0765cddeb726c0bb0dc0bee'
    appendix = ROOT / 'paper/additional-appendix.pdf'
    if not appendix.is_file() or hashlib.sha256(appendix.read_bytes()).hexdigest() != expected:
        findings.append('additional appendix missing or checksum changed; review provenance')
    for relative in ['LICENSE', 'CITATION.cff', 'THIRD_PARTY_NOTICES.md', 'docs/REPRODUCING.md']:
        if not (ROOT / relative).is_file():
            findings.append(f'missing release document: {relative}')
    for finding in findings:
        print(finding)
    print(f'{len(findings)} release-tree finding(s). History, dependency and rights audits are separate.')
    return int(bool(findings))


if __name__ == '__main__':
    sys.exit(main())
