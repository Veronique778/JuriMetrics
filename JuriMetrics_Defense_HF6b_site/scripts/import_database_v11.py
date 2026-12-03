#!/usr/bin/env python3
"""Move *a copy* of an existing SQLite database into a clean JuriMetrics release.

Source opened read-only, sqlite3.backup creates consistent snapshot (including WAL).
No overwrites, no deletes. Does not run migrations or change the user's old DB.
"""
from __future__ import annotations

import argparse
from contextlib import closing
import os
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_TABLE = 'django_migrations'


def copy_existing(source: Path, destination: Path) -> dict:
    source = source.expanduser()
    if source.is_symlink():
        raise ValueError('Source symlinks are not allowed.')
    source = source.resolve(strict=True)
    destination = destination.expanduser().absolute()
    if not source.is_file() or source.suffix.lower() not in ('.sqlite3', '.db', '.sqlite'):
        raise ValueError('Source must be a regular existing SQLite file (.sqlite3/.db/.sqlite).')
    if source.stat().st_size > 2_000_000_000:
        raise ValueError('Source exceeds 2 GB safety limit.')
    if destination.exists() or destination.is_symlink():
        raise FileExistsError('Destination already exists. No overwrite permitted; preserve and back up current database.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Atomic reservation avoids a check-then-create race that could overwrite an
    # unrelated SQLite file if another process creates it between the two steps.
    fd = os.open(destination, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    os.close(fd)
    try:
        with closing(sqlite3.connect(source.as_uri() + '?mode=ro', uri=True, timeout=3)) as src:
            if src.execute('PRAGMA quick_check(1)').fetchone()[0] != 'ok':
                raise ValueError('Source SQLite quick_check failed.')
            tables = {r[0] for r in src.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if REQUIRED_TABLE not in tables:
                raise ValueError('Source does not look like a migrated Django database.')
            with closing(sqlite3.connect(destination)) as dst:
                src.backup(dst)
                if dst.execute('PRAGMA quick_check(1)').fetchone()[0] != 'ok':
                    raise ValueError('Destination SQLite quick_check failed.')
    except BaseException:
        destination.unlink(missing_ok=True)
        raise
    return {'source': str(source), 'copied_to': str(destination), 'size_bytes': destination.stat().st_size,
            'note': 'Source preserved. Run Django migrations on copied DB only after backup.'}


def main():
    parser = argparse.ArgumentParser(description='Safely copy previous JuriMetrics SQLite database; never overwrite.')
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--destination', type=Path, default=ROOT / 'data' / 'db.sqlite3')
    args = parser.parse_args()
    try:
        print(copy_existing(args.source, args.destination))
    except (ValueError, FileNotFoundError, FileExistsError, sqlite3.Error, OSError) as exc:
        print('COPY REFUSED:', exc, file=sys.stderr)
        return 2
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
