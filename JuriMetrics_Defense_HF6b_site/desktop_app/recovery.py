"""Offline, intentionally explicit desktop profile recovery.

Only snapshots produced by this application, inside the profile's backup folder,
can be restored. The CLI caller must hold desktop_instance_lock and obtain
an explicit yes flag. No network calls and no user data in diagnostic output.
"""
from __future__ import annotations

from desktop_app.sqlite_session import transaction

import os
import hashlib
from pathlib import Path
import re
import sqlite3
import tempfile

from .runtime import DesktopError, backup_database

BACKUP_RE = re.compile(r"(?:startup|before_import|before_restore)_[0-9a-f]{16}\.sqlite3\Z")


def validate_snapshot(path: Path) -> None:
    if not path.is_file() or path.is_symlink():
        raise DesktopError('Snapshot is missing or is a symbolic link.')
    if BACKUP_RE.fullmatch(path.name):
        hasher = hashlib.sha256()
        with path.open('rb') as backup_stream:
            for chunk in iter(lambda: backup_stream.read(1024 * 1024), b''):
                hasher.update(chunk)
        digest = hasher.hexdigest()[:16]
        if path.name.rsplit('_', 1)[-1] != digest + '.sqlite3':
            raise DesktopError('Snapshot filename does not match file checksum.')
    try:
        with transaction(path.as_uri() + '?mode=ro', uri=True) as db:
            if db.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                raise DesktopError('Snapshot failed SQLite integrity check.')
            tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if not {'auth_user', 'django_migrations'}.issubset(tables):
                raise DesktopError('Snapshot is not a compatible Django database.')
    except sqlite3.Error as exc:
        raise DesktopError('Snapshot is not a valid SQLite database.') from exc


def list_snapshots(home: Path, *, validate: bool = False) -> list[dict]:
    directory = Path(home).resolve() / 'backups'
    if not directory.exists():
        return []
    items = []
    for p in sorted(directory.iterdir(), reverse=True):
        if not BACKUP_RE.fullmatch(p.name) or p.is_symlink() or not p.is_file():
            continue
        item = {'name': p.name, 'size_bytes': p.stat().st_size}
        if validate:
            try:
                validate_snapshot(p)
                item['integrity'] = 'ok'
            except DesktopError:
                item['integrity'] = 'invalid'
        items.append(item)
    return items


def restore_snapshot(home: Path, snapshot_name: str, *, confirmed: bool = False) -> str:
    """Restore with a pre-restore snapshot and atomic replace.

    Caller must hold the OS-level profile lock; application must be stopped.
    No path traversal, symlinks or arbitrary SQLite files are accepted.
    """
    if not confirmed:
        raise DesktopError('Restoring data requires --confirm-restore.')
    if not BACKUP_RE.fullmatch(snapshot_name):
        raise DesktopError('Supply a snapshot filename from --list-backups, not a path.')
    home = Path(home).resolve()
    directory = home / 'backups'
    if directory.is_symlink():
        raise DesktopError('Backup directory must not be a symbolic link.')
    snapshot = directory / snapshot_name
    validate_snapshot(snapshot)
    destination = home / 'db.sqlite3'
    if not destination.is_file():
        raise DesktopError('No active database exists. Use --import-db to initialize a profile.')
    previous = backup_database(destination, directory, prefix='before_restore')
    if previous is None:
        raise DesktopError('Cannot protect the current database before restoring.')
    fd, name = tempfile.mkstemp(prefix='.restore_', suffix='.sqlite3', dir=home)
    os.close(fd)
    temporary = Path(name)
    try:
        with transaction(snapshot.as_uri() + '?mode=ro', uri=True) as source, transaction(temporary) as target:
            source.backup(target)
        validate_snapshot(temporary)
        # In the desktop CLI the server is down; do not orphan a stale WAL.
        # A crashed process may leave a WAL with committed data: SQLite backup
        # above preserved it in the pre-restore snapshot, and no live locks exist.
        for suffix in ('-wal', '-shm'):
            sidecar = Path(str(destination) + suffix)
            if sidecar.exists():
                raise DesktopError('SQLite WAL/SHM sidecar detected. Close the app and investigate before restoring.')
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return previous.name
