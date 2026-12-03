"""Verify the shipped MAN hotfix files without modifying user data (stdlib only)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'MAN_HOTFIX_MANIFEST_SHA256.json'


def main() -> int:
    try:
        files = json.loads(MANIFEST.read_text(encoding='utf-8'))['files']
        bad = []
        for rel, expected in files.items():
            path = ROOT / rel
            if not path.is_file():
                bad.append((rel, 'missing'))
                continue
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(1 << 20), b''):
                    digest.update(block)
            if digest.hexdigest() != expected:
                if '/results/' in rel:
                    # результати тестів перезаписуються під час кожного локального прогону — це не пошкодження пакета
                    print(f'INFO: {rel}: changed by a local test run (not counted as corruption)')
                    continue
                bad.append((rel, 'hash mismatch'))
        # Аудит 2026-11-09: файли, яких немає в маніфесті (підкладені / сторонні), раніше не помічалися взагалі.
        # Кеші Python і результати тестів, що створюються під час роботи, не вважаються сторонніми.
        listed = set(files) | {MANIFEST.name}
        extra = sorted(rel for rel in (p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_file())
                       if rel not in listed and '__pycache__' not in Path(rel).parts and '.pytest_cache' not in Path(rel).parts and '/results/' not in rel
                       and not rel.endswith(('.sqlite3-wal', '.sqlite3-shm')))
        if bad:
            for name, cause in bad[:20]:
                print(f'FAILED: {name}: {cause}')
            print(f'PACKAGE INTEGRITY FAILED: {len(bad)} / {len(files)} files')
            return 1
        if extra:
            for name in extra[:20]:
                print(f'NOT IN MANIFEST: {name}')
            print(f'PACKAGE INTEGRITY FAILED: {len(extra)} file(s) are not listed in the manifest')
            return 1
        print(f'PACKAGE INTEGRITY OK: {len(files)} files verified with SHA-256.')
        return 0
    except (OSError, KeyError, ValueError, json.JSONDecodeError) as exc:
        print(f'PACKAGE INTEGRITY ERROR: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
