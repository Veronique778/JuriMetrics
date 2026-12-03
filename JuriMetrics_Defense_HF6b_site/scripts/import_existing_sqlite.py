"""One-time non-destructive move from a prior JuriMetrics. Standard library only.

Run before manage.py migrate; refuses overwrite. Never connects to the network.
"""
import argparse
import hashlib
import os
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'data' / 'db.sqlite3'


def import_db(source):
    src = Path(source).expanduser().resolve(strict=True)
    if not src.is_file() or Path(source).is_symlink() or src.suffix != '.sqlite3':
        raise ValueError('Джерело має бути звичайним файлом SQLite, не символьним посиланням')
    if src == DEST.resolve() or DEST.exists() or DEST.is_symlink():
        raise ValueError('Цільова база вже існує: нічого не перезаписано')
    DEST.parent.mkdir(parents=True, exist_ok=True)
    target_tmp = DEST.with_name('.db.importing.tmp')
    if target_tmp.exists():
        raise ValueError('Є незавершений імпорт: видали тимчасовий файл лише після перевірки')
    try:
        reader = sqlite3.connect(f'file:{src.as_posix()}?mode=ro', uri=True)
        try:
            if reader.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                raise ValueError('Вихідна SQLite не пройшла перевірку цілісності')
            names = {row[0] for row in reader.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if 'django_migrations' not in names:
                raise ValueError('Це не база Django: немає django_migrations')
            writer = sqlite3.connect(target_tmp)
            try:
                reader.backup(writer)
                if writer.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                    raise ValueError('Копія пошкоджена')
            finally:
                writer.close()
        finally:
            reader.close()
        os.replace(target_tmp, DEST)
        sha = hashlib.sha256(DEST.read_bytes()).hexdigest()
        print(f'Базу перенесено в {DEST}; sha256: {sha}. Тепер запусти manage.py migrate.')
    finally:
        if target_tmp.exists(): target_tmp.unlink()

if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Безпечно перенести наявну SQLite без перезапису')
    p.add_argument('--from-db', required=True, help='Шлях до data/db.sqlite3 старої версії')
    args = p.parse_args()
    try: import_db(args.from_db)
    except (OSError, ValueError, sqlite3.Error) as exc:
        print('Імпорт скасовано: '+str(exc), file=sys.stderr)
        sys.exit(1)
