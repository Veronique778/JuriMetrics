"""Consistent local SQLite backup before migrations; never touches source data."""
from pathlib import Path
from datetime import datetime, timezone
import sqlite3

base=Path(__file__).resolve().parents[1]
source=base/'data'/'db.sqlite3'
if source.is_file():
    if source.is_symlink() or source.stat().st_size>2_000_000_000:
        raise SystemExit('Unsafe or oversized database backup target')
    folder=base/'data'/'backups';folder.mkdir(parents=True,exist_ok=True)
    name=datetime.now(timezone.utc).strftime('pre-v10-%Y%m%dT%H%M%S%fZ.sqlite3')
    target=folder/name
    with sqlite3.connect(f'file:{source.as_posix()}?mode=ro',uri=True) as db:
        with sqlite3.connect(target) as dest:
            db.backup(dest)
    print('SQLite backup created:',target)
else:
    print('No existing SQLite database to back up.')
