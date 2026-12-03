"""Безпечні міграції даних (v20.3): «немає підтвердженої резервної копії — немає міграції, що змінює дані».

Що робить ``MigrationGuard`` перед будь-якою операцією, яка змінює наявні дані (перенесення старої бази,
перебудова профілів після оновлення, масове виправлення):
  1. перевіряє цілісність баз (``PRAGMA quick_check``); пошкоджену базу не мігрує;
  2. створює ПЕРЕВІРЕНУ резервну копію (SQLite backup API → ``integrity_check`` копії → звірка кількості рядків
     основних таблиць → SHA-256 → маніфест ``*.json`` поруч із копією). Якщо копію обов'язкової бази не
     створено або не підтверджено — міграція НЕ починається (``MigrationBlocked``), дані не змінюються;
  3. веде журнал міграцій у двох місцях: append-only файл ``migrations.jsonl`` у профілі (переживає пошкодження
     бази) і таблиця ``ae_migrations``;
  4. після збою процесу ``recover_after_crash()`` (викликається ДО відкриття баз) знаходить незавершену міграцію:
     якщо база ціла — позначає «перервано» (міграції ідемпотентні й продовжуються), якщо пошкоджена —
     відновлює її з підтвердженої копії, а пошкоджений файл зберігає поруч.

Окремі записи всередині міграції пишуться у вкладених транзакціях SQLite (SAVEPOINT): помилка в одному записі
не лишає напівзаписаних даних.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import time
import uuid
from contextlib import closing
from datetime import datetime
from pathlib import Path

JOURNAL_FILE = 'migrations.jsonl'
KEEP_BACKUPS = 5
COUNT_TABLES = ('ae_cases', 'ae_messages', 'ae_sessions', 'ae_saved', 'ae_annotations', 'ae_models',
                'standalone_records', 'local_users', 'favorites', 'search_history')


class MigrationBlocked(RuntimeError):
    """Міграцію не розпочато: немає підтвердженої копії або база пошкоджена. Дані НЕ змінено."""


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec='seconds')


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def quick_check(db_path: Path) -> str:
    """'ok' або опис проблеми. Відкриває базу лише для читання."""
    db_path = Path(db_path)
    if not db_path.is_file():
        return 'missing'
    try:
        with closing(sqlite3.connect(db_path.as_uri() + '?mode=ro', uri=True, timeout=10)) as db:
            return str(db.execute('PRAGMA quick_check').fetchone()[0])
    except sqlite3.DatabaseError as exc:
        return f'error: {exc}'


def table_counts(db: sqlite3.Connection) -> dict[str, int]:
    names = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    return {t: db.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0] for t in COUNT_TABLES if t in names}


def content_signature(db_path: Path) -> str:
    """Дешевий відбиток вмісту (кількості рядків + останні зміни) — щоб не робити дві копії незмінної бази поспіль."""
    try:
        with closing(sqlite3.connect(Path(db_path).as_uri() + '?mode=ro', uri=True, timeout=10)) as db:
            parts = [json.dumps(table_counts(db), sort_keys=True)]
            names = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if 'ae_cases' in names:
                parts.append(str(db.execute('SELECT MAX(updated_at), MAX(id) FROM ae_cases').fetchone()))
            if 'ae_messages' in names:
                parts.append(str(db.execute('SELECT MAX(id) FROM ae_messages').fetchone()))
            if 'ae_import_events' in names:
                parts.append(str(db.execute('SELECT MAX(id) FROM ae_import_events').fetchone()))
            if 'standalone_records' in names:
                parts.append(str(db.execute('SELECT MAX(id), SUM(length(circumstances)) FROM standalone_records').fetchone()))
    except sqlite3.DatabaseError:
        return ''
    return hashlib.sha256('|'.join(parts).encode()).hexdigest()


def _replace_backup_after_close(tmp: Path, target: Path) -> None:
    """Move a *closed* SQLite backup into place; tolerate brief Windows file-scanner locks.

    WinError 32/33 can occur when antivirus/indexing temporarily holds the new file.
    Never retry unrelated errors such as permissions or missing disk space.
    """
    for delay in (0.15, 0.35, 0.75, None):
        try:
            os.replace(tmp, target)
            return
        except OSError as exc:
            if delay is None or getattr(exc, 'winerror', None) not in (32, 33):
                raise
            time.sleep(delay)


def verified_backup(db_path: Path, folder: Path, *, label: str = 'before_migration', app_version: str = '') -> Path:
    """Create and verify a SQLite backup; all handles close before its rename (Windows)."""
    db_path, folder = Path(db_path), Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    target = folder / f'{label}_{db_path.stem}_{stamp}.sqlite3'
    tmp = target.with_suffix('.partial')
    try:
        # sqlite3.Connection.__exit__ only COMMITs / ROLLBACKs. It does NOT close
        # the connection! Windows refuses os.replace() while dst still has tmp open.
        with closing(sqlite3.connect(db_path, timeout=30)) as src, closing(sqlite3.connect(tmp, timeout=30)) as dst:
            with src, dst:
                src.execute('BEGIN')  # read a consistent snapshot for counts and backup
                src_counts = table_counts(src)
                src.backup(dst)
                src.execute('COMMIT')
                if dst.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                    raise MigrationBlocked(f'Копія {db_path.name} не пройшла integrity_check.')
                dst_counts = table_counts(dst)
        if dst_counts != src_counts:
            raise MigrationBlocked(f'Копія {db_path.name}: кількість рядків не збігається ({src_counts} ≠ {dst_counts}).')
        _replace_backup_after_close(tmp, target)
        manifest = {'source': str(db_path), 'backup': str(target), 'created_at': _now(), 'sha256': sha256_file(target),
                    'size': target.stat().st_size, 'counts': dst_counts, 'integrity': 'ok', 'app_version': app_version,
                    'signature': content_signature(db_path)}
        with open(target.with_suffix('.json'), 'w', encoding='utf-8') as fh:
            json.dump(manifest, fh, ensure_ascii=False, indent=1)
            fh.flush()
            os.fsync(fh.fileno())
        return target
    except (MigrationBlocked, sqlite3.Error, OSError) as exc:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass  # A different Windows process may still be holding a leftover temp file.
        if isinstance(exc, MigrationBlocked):
            raise
        raise MigrationBlocked(f'Не вдалося створити резервну копію {db_path.name}: {exc}') from exc


def verify_backup(path: Path) -> bool:
    path = Path(path)
    man = path.with_suffix('.json')
    if not path.is_file() or not man.is_file():
        return False
    try:
        meta = json.loads(man.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return False
    return meta.get('sha256') == sha256_file(path) and quick_check(path) == 'ok'


def _reusable_backup(db_path: Path, folder: Path, label: str) -> Path | None:
    sig = content_signature(db_path)
    if not sig:
        return None
    for man in sorted(Path(folder).glob(f'{label}_{Path(db_path).stem}_*.json'), reverse=True)[:3]:
        try:
            meta = json.loads(man.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        b = Path(meta.get('backup', ''))
        if meta.get('signature') == sig and b.is_file() and verify_backup(b):
            return b
    return None


def rotate_backups(folder: Path, db_stem: str, label: str = 'before_migration', keep: int = KEEP_BACKUPS) -> None:
    files = sorted(Path(folder).glob(f'{label}_{db_stem}_*.sqlite3'), key=lambda p: p.stat().st_mtime, reverse=True)
    for old in files[keep:]:
        old.unlink(missing_ok=True)
        old.with_suffix('.json').unlink(missing_ok=True)


# ───────────────────────────── журнал ─────────────────────────────
class Journal:
    def __init__(self, profile_dir: Path):
        self.path = Path(profile_dir) / JOURNAL_FILE

    def write(self, entry: dict) -> None:
        entry = dict(entry, at=_now())
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, 'a', encoding='utf-8') as fh:
            fh.write(json.dumps(entry, ensure_ascii=False, default=str) + '\n')
            fh.flush()
            os.fsync(fh.fileno())

    def entries(self) -> list[dict]:
        if not self.path.is_file():
            return []
        out = []
        for line in self.path.read_text(encoding='utf-8', errors='replace').splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue          # обірваний останній рядок після збою
        return out

    def state(self) -> dict[str, dict]:
        """Останній стан кожної міграції (за id)."""
        st: dict[str, dict] = {}
        for e in self.entries():
            mid = e.get('id')
            if mid:
                st[mid] = {**st.get(mid, {}), **e}
        return st

    def unfinished(self) -> list[dict]:
        return [e for e in self.state().values() if e.get('status') == 'running']


class MigrationGuard:
    """Контекст безпечної міграції. ``backup_paths``: [(шлях_до_бази, обов'язкова_копія)]."""

    def __init__(self, storage, *, kind: str, backup_paths=(), check_paths=(), app_version: str = '', details: dict | None = None,
                 backup_folder: Path | None = None):
        self.storage = storage
        self.kind = kind
        self.profile = Path(storage.path).parent
        self.folder = Path(backup_folder) if backup_folder else self.profile / 'backups'
        self.backup_paths = [(Path(p), bool(req)) for p, req in (backup_paths or [(storage.path, True)])]
        self.check_paths = [Path(p) for p in check_paths] or [p for p, _ in self.backup_paths]
        self.app_version = app_version
        self.details = dict(details or {})
        self.journal = Journal(self.profile)
        self.id = uuid.uuid4().hex[:12]
        self.backups: list[str] = []
        self.warnings: list[str] = []
        self.started = 0.0

    def __enter__(self):
        self.started = time.time()
        for p in self.check_paths:
            if Path(p).is_file():
                qc = quick_check(p)
                if qc != 'ok':
                    self._block(f'База {Path(p).name} не пройшла перевірку цілісності ({qc}). Міграцію скасовано; '
                                'відновіть базу з резервної копії («Налаштування → Резервні копії»).')
        for p, required in self.backup_paths:
            if not Path(p).is_file():
                continue
            try:
                b = _reusable_backup(p, self.folder, 'before_migration')
                if b is None:
                    b = verified_backup(p, self.folder, label='before_migration', app_version=self.app_version)
                    rotate_backups(self.folder, Path(p).stem)
                self.backups.append(str(b))
            except MigrationBlocked as exc:
                if required:
                    self._block(f'{exc} Міграцію «{self.kind}» не розпочато — наявні дані не змінено.')
                self.warnings.append(str(exc))
        entry = {'id': self.id, 'kind': self.kind, 'status': 'running', 'backups': self.backups, 'app_version': self.app_version,
                 'details': self.details, 'warnings': self.warnings,
                 'databases': [str(p) for p, _ in self.backup_paths]}
        self.journal.write(entry)
        self._db_journal('running')
        return self

    def __exit__(self, exc_type, exc, tb):
        status = 'done' if exc_type is None else 'failed'
        error = '' if exc is None else f'{exc_type.__name__}: {exc}'
        self.details['seconds'] = round(time.time() - self.started, 2)
        self.journal.write({'id': self.id, 'kind': self.kind, 'status': status, 'error': error, 'details': self.details})
        try:
            self._db_journal(status, error)
        except sqlite3.Error:
            pass
        return False

    def _block(self, message: str):
        self.journal.write({'id': self.id, 'kind': self.kind, 'status': 'blocked', 'error': message, 'details': self.details})
        raise MigrationBlocked(message)

    def _db_journal(self, status: str, error: str = ''):
        with self.storage.tx() as db:
            row = db.execute('SELECT id FROM ae_migrations WHERE details_json LIKE ?', (f'%"journal_id": "{self.id}"%',)).fetchone()
            details = json.dumps({**self.details, 'journal_id': self.id}, ensure_ascii=False, default=str)
            if row:
                db.execute('UPDATE ae_migrations SET status=?, finished_at=?, details_json=?, error=? WHERE id=?',
                           (status, _now() if status != 'running' else None, details, error[:2000], row[0]))
            else:
                db.execute('INSERT INTO ae_migrations(kind,status,started_at,app_version,backups_json,details_json,error) '
                           'VALUES(?,?,?,?,?,?,?)', (self.kind, status, _now(), self.app_version,
                                                      json.dumps(self.backups, ensure_ascii=False), details, error[:2000]))


def recover_after_crash(profile_dir: Path) -> list[dict]:
    """Викликати ДО відкриття баз. Повертає перелік дій (для повідомлення користувачу)."""
    profile_dir = Path(profile_dir)
    journal = Journal(profile_dir)
    actions = []
    for e in journal.unfinished():
        dbs = [Path(p) for p in e.get('databases', [])]
        damaged = [p for p in dbs if p.is_file() and quick_check(p) != 'ok']
        if not damaged:
            journal.write({'id': e['id'], 'kind': e.get('kind'), 'status': 'interrupted',
                           'details': {'note': 'процес завершився під час міграції; база ціла — міграцію буде продовжено'}})
            actions.append({'id': e['id'], 'kind': e.get('kind'), 'action': 'resume'})
            continue
        restored, failed = [], []
        for p in damaged:
            backup = next((Path(b) for b in e.get('backups', []) if Path(b).name.startswith(f'before_migration_{p.stem}_')), None)
            if backup is None or not verify_backup(backup):
                failed.append(p.name)
                continue
            stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            shutil.move(str(p), str(p.with_name(f'{p.name}.corrupted_{stamp}')))
            for suffix in ('-wal', '-shm'):
                side = Path(str(p) + suffix)
                if side.exists():
                    shutil.move(str(side), str(side.with_name(f'{side.name}.corrupted_{stamp}')))
            tmp = p.with_suffix('.restoring')
            shutil.copyfile(backup, tmp)
            os.replace(tmp, p)
            restored.append(f'{p.name} ← {backup.name}')
        journal.write({'id': e['id'], 'kind': e.get('kind'), 'status': 'restored' if not failed else 'failed',
                       'error': ('не вдалося відновити: ' + ', '.join(failed)) if failed else '',
                       'details': {'restored': restored}})
        actions.append({'id': e['id'], 'kind': e.get('kind'), 'action': 'restored' if not failed else 'failed',
                        'restored': restored, 'failed': failed})
    return actions


def migration_history(profile_dir: Path, limit: int = 50) -> list[dict]:
    st = Journal(profile_dir).state()
    return sorted(st.values(), key=lambda e: e.get('at', ''), reverse=True)[:limit]
