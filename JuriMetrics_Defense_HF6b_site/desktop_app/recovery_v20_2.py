"""Безпечне відновлення баз із резервної копії (v20.2).

Відновлення «на льоту» небезпечне: рушій тримає відкриті з'єднання SQLite (WAL) у кількох потоках.
Тому кнопка «Відновити» лише ПЛАНУЄ відновлення (файл restore_pending.json), а саме відновлення виконується
під час наступного запуску програми, ДО відкриття баз. Поточна версія бази перед заміною зберігається
в backups/ (before_restore_*), тож операцію можна скасувати повторним відновленням.
"""
from __future__ import annotations

import json
import shutil
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

PENDING = 'restore_pending.json'
TARGETS = {'autonomous_ai': 'autonomous_ai.sqlite3', 'native_records': 'native_records.sqlite3'}


def list_backups(home: Path) -> list[dict]:
    folder = Path(home) / 'backups'
    out = []
    if not folder.is_dir():
        return out
    for p in sorted(folder.glob('*.sqlite3'), key=lambda x: x.stat().st_mtime, reverse=True):
        kind = _detect_kind(p)
        out.append({'path': str(p), 'name': p.name, 'kind': kind, 'size': p.stat().st_size,
                    'modified': datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec='seconds')})
    return out


def _detect_kind(path: Path) -> str:
    try:
        with closing(sqlite3.connect(Path(path).as_uri() + '?mode=ro', uri=True)) as db:
            tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    except sqlite3.Error:
        return 'unknown'
    if 'ae_cases' in tables:
        return 'autonomous_ai'
    if 'standalone_records' in tables:
        return 'native_records'
    return 'unknown'


def schedule_restore(home: Path, backup: str | Path) -> str:
    backup = Path(backup)
    kind = _detect_kind(backup)
    if kind not in TARGETS:
        raise ValueError('Файл не схожий на резервну копію бази JuriMetrics.')
    with closing(sqlite3.connect(backup.as_uri() + '?mode=ro', uri=True)) as db:
        if db.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
            raise ValueError('Резервна копія не пройшла перевірку цілісності — відновлення скасовано.')
    p = Path(home) / PENDING
    data = json.loads(p.read_text(encoding='utf-8')) if p.is_file() else {}
    data[kind] = str(backup)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding='utf-8')
    return kind


def apply_pending_restore(home: Path) -> list[str]:
    home = Path(home)
    p = home / PENDING
    if not p.is_file():
        return []
    data = json.loads(p.read_text(encoding='utf-8'))
    done = []
    for kind, src in data.items():
        target = home / TARGETS.get(kind, '')
        src = Path(src)
        if kind not in TARGETS or not src.is_file():
            continue
        if target.is_file():
            stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            (home / 'backups').mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(target)) as cur, closing(sqlite3.connect(home / 'backups' / f'before_restore_{kind}_{stamp}.sqlite3')) as dst:
                with cur, dst:
                    cur.backup(dst)
        for suffix in ('-wal', '-shm'):
            side = Path(str(target) + suffix)
            if side.exists():
                side.unlink()
        tmp = target.with_suffix('.restoring')
        shutil.copyfile(src, tmp)
        tmp.replace(target)
        done.append(f'{target.name} ← {src.name}')
    p.unlink()
    return done
