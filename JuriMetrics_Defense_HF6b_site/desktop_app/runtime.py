"""Filesystem-safe desktop runtime utilities; no Django/GUI imports for testability."""
from __future__ import annotations

from desktop_app.sqlite_session import transaction

import hashlib
from contextlib import contextmanager
import os
from pathlib import Path
import secrets
import sqlite3
import tempfile
import sys
from typing import Mapping


class DesktopError(RuntimeError):
    """A recoverable desktop launch/setup error."""


def project_root() -> Path:
    """Bundled read-only files live in PyInstaller _MEIPASS, otherwise project root."""
    if getattr(sys, 'frozen', False):
        return Path(sys._MEIPASS).resolve()
    return Path(__file__).resolve().parents[1]


def profile_root(environ: Mapping[str, str] | None = None) -> Path:
    env = os.environ if environ is None else environ
    explicit = env.get('JURIMETRICS_DESKTOP_HOME')
    if explicit:
        return Path(explicit).expanduser().resolve()
    base = env.get('LOCALAPPDATA') or env.get('APPDATA')
    if base:
        return Path(base).resolve() / 'JuriMetricsDesktop'
    return Path.home() / '.local' / 'share' / 'JuriMetricsDesktop'


def initialize_profile(home: Path) -> tuple[Path, Path, Path]:
    home = Path(home).resolve()
    home.mkdir(parents=True, exist_ok=True, mode=0o700)
    if os.name != 'nt':
        home.chmod(0o700)
    (home / 'logs').mkdir(exist_ok=True)
    (home / 'backups').mkdir(exist_ok=True)
    (home / 'staticfiles').mkdir(exist_ok=True)
    (home / 'ai_training').mkdir(exist_ok=True)
    (home / 'semantic_v10').mkdir(exist_ok=True)
    (home / 'quality_reports').mkdir(exist_ok=True)
    (home / 'custom_engine').mkdir(exist_ok=True)
    secret_file = home / 'django_secret.key'
    if not secret_file.exists():
        # File created exclusively, never replace an existing key that signs sessions.
        try:
            with secret_file.open('x', encoding='utf-8') as stream:
                stream.write(secrets.token_urlsafe(64))
        except FileExistsError:
            pass
    if os.name != "nt":
        secret_file.chmod(0o600)
    secret = secret_file.read_text(encoding='utf-8').strip()
    if len(secret) < 48:
        raise DesktopError('Invalid desktop signing key; refusing to start.')
    return home / 'db.sqlite3', secret_file, home / 'staticfiles'


def configure_environment(home: Path, root: Path, env: dict[str, str] | None = None) -> dict[str, str]:
    """Set local-only Django settings; do not load user-provided .env in release."""
    target = os.environ if env is None else env
    db, key, static = initialize_profile(home)
    target['DJANGO_SETTINGS_MODULE'] = 'config.settings.desktop'
    target['DJANGO_SECRET_KEY'] = key.read_text(encoding='utf-8').strip()
    target['DJANGO_DEBUG'] = 'false'
    target['DJANGO_ALLOWED_HOSTS'] = '127.0.0.1,localhost'
    target['DB_ENGINE'] = 'django.db.backends.sqlite3'
    target['DB_NAME'] = str(db)
    target['JURIMETRICS_DESKTOP_STATIC_ROOT'] = str(static)
    target['JURIMETRICS_DESKTOP_HOME'] = str(home)
    target['JURIMETRICS_VERSION'] = '17.1.0-desktop'
    target['JURIMETRICS_DESKTOP_MODE'] = '1'
    target.setdefault('JURIMETRICS_CUSTOM_MODEL_DIR', str(home / 'custom_engine'))
    apps = str(root / 'apps')
    if apps not in sys.path:
        sys.path.insert(0, apps)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return target


def import_old_database(source: Path, destination: Path, *, overwrite: bool = False) -> Path:
    """Migrate a stopped project's SQLite database using SQLite's backup API.

    This does not merge different user databases and intentionally refuses to overwrite
    an existing desktop database unless the user explicitly requests it.
    """
    src = Path(source).expanduser().resolve()
    dst = Path(destination).expanduser().resolve()
    if not src.is_file() or src == dst:
        raise DesktopError('The source SQLite file must exist and differ from destination.')
    if dst.exists() and not overwrite:
        raise DesktopError('Desktop database already exists; import refused to protect history.')
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + '.importing')
    if tmp.exists():
        raise DesktopError('Abandoned import file exists; investigate before retrying.')
    try:
        with transaction(src.as_uri() + '?mode=ro', uri=True) as old:
            check = old.execute('PRAGMA quick_check').fetchone()[0]
            if check != 'ok':
                raise DesktopError('Source SQLite integrity check failed.')
            existing_tables = {row[0] for row in old.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
            if not {'django_migrations', 'auth_user'}.issubset(existing_tables):
                raise DesktopError('Source is not a migrated JuriMetrics/Django database.')
            with transaction(tmp) as new:
                old.backup(new)
                if new.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
                    raise DesktopError('Imported database integrity check failed.')
        if dst.exists():
            # Explicit overwrite still protects the original for rollback.
            backup = dst.parent / 'backups'
            backup.mkdir(exist_ok=True)
            snapshot = backup_database(dst, backup, prefix="before_import")
            if snapshot is None:
                raise DesktopError('Could not protect previous database before overwrite.')
            # Replacing the main file while SQLite still owns a WAL could apply
            # old transactions to the imported database. Preserve data and stop.
            if any(Path(str(dst) + suffix).exists() for suffix in ('-wal', '-shm')):
                raise DesktopError('SQLite WAL/SHM sidecar detected. Close the app before importing.')
        tmp.replace(dst)
    except (sqlite3.Error, OSError) as exc:
        raise DesktopError(f'SQLite import failed: {exc}') from exc
    finally:
        tmp.unlink(missing_ok=True)
    return dst


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def backup_database(database: Path, folder: Path, *, prefix: str = 'startup') -> Path | None:
    """Atomically back up a *consistent SQLite snapshot*, including WAL contents.

    Hashing the live .sqlite3 file is incorrect when SQLite uses WAL: recent
    writes may live only in the -wal file. The name is based on the snapshot.
    """
    if prefix not in {'startup', 'before_import', 'before_restore', 'before_migration', 'manual'}:
        raise ValueError('Unknown snapshot purpose.')
    database = Path(database).expanduser().resolve()
    if not database.is_file():
        return None
    folder = Path(folder).expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix='.snapshot_', suffix='.sqlite3', dir=folder)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        with transaction(database.as_uri() + '?mode=ro', uri=True) as source, transaction(temporary) as snapshot:
            if source.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
                raise DesktopError('Cannot back up an inconsistent SQLite database.')
            source.backup(snapshot)
            if snapshot.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                raise DesktopError('The database snapshot did not pass integrity checks.')
        digest = _sha256_file(temporary)
        target = folder / (prefix + '_' + digest[:16] + '.sqlite3')
        if target.exists() and (target.is_symlink() or _sha256_file(target) != digest):
            raise DesktopError('Existing snapshot checksum mismatch; refusing to replace or trust it.')
        if not target.exists():
            _replace_tolerant(temporary, target)
        return target
    except (sqlite3.Error, OSError) as exc:
        raise DesktopError(f'SQLite backup failed: {exc}') from exc
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass  # Windows: антивірус/індексатор ще тримає тимчасовий файл — це не повинно ламати запуск


def _replace_tolerant(tmp: Path, target: Path) -> None:
    """Windows WinError 32/33: антивірус або індексатор тимчасово тримає щойно створений файл — коротко повторюємо."""
    import time
    for delay in (0.15, 0.35, 0.75, 1.5, None):
        try:
            tmp.replace(target)
            return
        except OSError as exc:
            if delay is None or getattr(exc, 'winerror', None) not in (32, 33):
                raise
            time.sleep(delay)


@contextmanager
def desktop_instance_lock(home: Path):
    """Cross-platform OS lock; released automatically on a process crash.

    A persistent lock file by itself would get stuck after a power outage.
    Advisory Windows/Linux kernel locks avoid this issue. All desktop CLI
    operations modifying the profile should use the same lock.
    """
    home = Path(home).expanduser().resolve()
    home.mkdir(parents=True, exist_ok=True)
    lock_path = home / 'instance.lock'
    with lock_path.open('a+b') as handle:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b'0')
            handle.flush()
        handle.seek(0)
        locked = False
        try:
            if os.name == 'nt':
                import msvcrt
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError as exc:
                    raise DesktopError('JuriMetrics is already running in this profile. Close it before importing or launching.') from exc
            else:
                import fcntl
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as exc:
                    raise DesktopError('JuriMetrics is already running in this profile. Close it before importing or launching.') from exc
            locked = True
            yield
        finally:
            if locked:
                if os.name == 'nt':
                    import msvcrt
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
