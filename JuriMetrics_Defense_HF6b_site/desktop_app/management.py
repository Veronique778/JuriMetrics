"""Select the active private Desktop profile for data/AI management commands.

Runs before importing Django. Explicit settings/database selections always win.
No schema changes or migrations are performed here.
"""
from __future__ import annotations

from desktop_app.sqlite_session import transaction

import os
from pathlib import Path
import sqlite3

from .runtime import DesktopError, configure_environment, profile_root

DESKTOP_COMMANDS = frozenset({
    'ai_status', 'ai_prepare_dataset', 'ai_train_custom', 'ai_evaluate_custom',
    'ai_build_index', 'ai_search_custom', 'import_decisions',
    'export_legal_ai', 'train_legal_ai',
})


def has_option(arguments, name):
    return any(value == name or value.startswith(name + '=') for value in arguments)


def requires_database(command, arguments):
    if has_option(arguments, '--help') or '-h' in arguments:
        return False
    if command in {'ai_train_custom', 'ai_evaluate_custom'}:
        return False
    if command == 'ai_prepare_dataset' and has_option(arguments, '--cases') and has_option(arguments, '--pairs'):
        return False
    if command == 'ai_search_custom' and has_option(arguments, '--index'):
        return False
    return True


def select_desktop_profile(arguments, root: Path, environ=None, *, windows=None):
    """Return whether automatic Desktop selection was applied; preserve user choices."""
    env = os.environ if environ is None else environ
    if len(arguments) < 2 or arguments[1] not in DESKTOP_COMMANDS:
        return False
    command, options = arguments[1], arguments[2:]
    if ('DJANGO_SETTINGS_MODULE' in env or 'DB_NAME' in env
            or has_option(options, '--settings')):
        return False
    if windows is None:
        windows = os.name == 'nt'
    if not windows and not env.get('JURIMETRICS_DESKTOP_HOME'):
        return False
    home = profile_root(env)
    database = home / 'db.sqlite3'
    if requires_database(command, options):
        message = ('Desktop database is not initialized for this command. '
                   'Start START_JURIMETRICS.bat or run python scripts/check_desktop_profile_v17.py first. '
                   'No database was created or migrated by this command.')
        if not database.is_file():
            raise DesktopError(message)
        try:
            # mode=ro prevents SQLite creating a stray empty database in either directory.
            with transaction(database.as_uri() + '?mode=ro', uri=True, timeout=2) as connection:
                tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                required = {'django_migrations', 'auth_user', 'decisions_courtdecision',
                            'legal_ai_legalrecord', 'legal_ai_legalpair', 'legal_ai_pairvote',
                            'workspace_savedactivity'}
                if not required.issubset(tables):
                    raise DesktopError(message)
        except sqlite3.Error as exc:
            raise DesktopError('Desktop SQLite is unreadable; preserve the file and run desktop diagnostics.') from exc
    configure_environment(home, Path(root), env)
    return True
