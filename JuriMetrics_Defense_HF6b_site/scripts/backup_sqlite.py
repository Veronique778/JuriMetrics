"""Consistent SQLite backup before any migrations. Standard library only."""
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import os
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / 'data' / 'db.sqlite3'
OUT = ROOT / 'data' / 'backups'


def main():
    if not DB.is_file():
        print('SQLite database is absent; nothing to back up. Migrations may create it.')
        return 0
    if DB.is_symlink():
        raise ValueError('Refusing to back up symlinked DB')
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    target = OUT / f'db-before-migrate-{stamp}.sqlite3'
    temp = OUT / f'.{target.name}.tmp'
    src = sqlite3.connect(f'file:{DB.as_posix()}?mode=ro', uri=True, timeout=10)
    try:
        dst = sqlite3.connect(str(temp), timeout=10)
        try:
            src.backup(dst)
            result = dst.execute('PRAGMA integrity_check').fetchone()[0]
            if result != 'ok':
                raise RuntimeError(f'Backup integrity check failed: {result}')
        finally:
            dst.close()
    finally:
        src.close()
    os.replace(temp, target)
    print(f'Backup created: {target}')
    print(f'SHA256: {sha256(target.read_bytes()).hexdigest()}')
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        print(f'BACKUP ERROR: {exc}', file=sys.stderr)
        raise SystemExit(1)
