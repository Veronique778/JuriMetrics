"""Start existing JuriMetrics as a native Windows window backed by private Django.

Run: python -m desktop_app.launcher
Offline checks: python -m desktop_app.launcher --check
Use --import-db PATH once while the old server is stopped to retain past accounts/history.
"""
from __future__ import annotations

from desktop_app.sqlite_session import transaction

import argparse
from contextlib import closing
import json
import logging
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
from threading import Thread
import time
from urllib.error import URLError, HTTPError
from urllib.request import urlopen
import webbrowser

from .recovery import list_snapshots, restore_snapshot
from .runtime import (
    DesktopError, backup_database, configure_environment, desktop_instance_lock,
    import_old_database, initialize_profile, profile_root, project_root,
)

LOG = logging.getLogger('jurimetrics.desktop')


def find_local_port() -> int:
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def add_logging(log_file: Path) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(name)s: %(message)s',
        handlers=[logging.FileHandler(log_file, encoding='utf-8'), logging.StreamHandler()],
    )


def check_prerequisites() -> dict[str, bool]:
    import importlib.util
    return {name: importlib.util.find_spec(name) is not None for name in
            ('django', 'waitress', 'whitenoise', 'webview')}


def missing_desktop_packages(*, headless: bool) -> list[str]:
    needed = ('django', 'waitress', 'whitenoise') if headless else ('django', 'waitress', 'whitenoise', 'webview')
    state = check_prerequisites()
    return [name for name in needed if not state.get(name, False)]


def prepare_django(home: Path, root: Path) -> None:
    configure_environment(home, root)
    import django
    django.setup()
    from django.core.management import call_command
    backup_database(home / 'db.sqlite3', home / 'backups')
    # Django migrations are idempotent. The first run creates the local user DB.
    call_command('check', verbosity=0)
    call_command('migrate', '--noinput', verbosity=0)
    call_command('collectstatic', '--noinput', verbosity=0)


def start_java(home: Path, root: Path):
    """Start an *owned* Java process on an ephemeral loopback port.

    A hardcoded port 8081 might be occupied by another JuriMetrics version.
    Never re-use or connect to an unknown Java service.
    """
    jar = root / 'services' / 'jurimetrics-analytics' / 'target' / 'jurimetrics-analytics-1.0.0.jar'
    java = shutil.which('java')
    os.environ['ANALYTICS_SERVICE_URL'] = 'http://127.0.0.1:1'
    if not jar.is_file() or not java:
        LOG.warning('Java analytics unavailable: missing installed Java 21 or JAR.')
        return None
    port = find_local_port()
    health_url = f'http://127.0.0.1:{port}/api/v1/health'
    with (home / 'logs' / 'java.log').open('a', encoding='utf-8') as log:
        try:
            p = subprocess.Popen(
                [java, '-jar', str(jar), '--server.address=127.0.0.1', f'--server.port={port}'],
                cwd=str(home), stdout=log, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
            )
        except OSError as exc:
            LOG.warning('Java process could not be started: %s', exc)
            return None
    deadline = time.monotonic() + 25
    ready = False
    while time.monotonic() < deadline:
        if p.poll() is not None:
            break
        try:
            with urlopen(health_url, timeout=1) as response:
                if response.status == 200:
                    payload = json.load(response)
                    ready = isinstance(payload, dict) and payload.get('status') == 'ok'
                    if ready:
                        break
        except (OSError, ValueError, URLError):
            pass
        time.sleep(0.3)
    if not ready:
        LOG.warning('Java analytics failed readiness; continuing without Java.')
        stop_process(p)
        return None
    os.environ['ANALYTICS_SERVICE_URL'] = f'http://127.0.0.1:{port}'
    LOG.info('Java analytics ready on owned local port %s, PID %s', port, p.pid)
    return p


def stop_process(p) -> None:
    if not p or p.poll() is not None:
        return
    p.terminate()
    try:
        p.wait(timeout=7)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait(timeout=5)


def wait_http(url: str, timeout: float = 20) -> None:
    """A successful homepage must be HTTP 200, not an error page or redirect loop."""
    end = time.monotonic() + timeout
    last = None
    while time.monotonic() < end:
        try:
            with urlopen(url, timeout=1.5) as response:
                if response.status == 200:
                    return
                last = f'Unexpected HTTP {response.status}'
        except (OSError, URLError, HTTPError) as exc:
            last = str(exc)
        time.sleep(0.2)
    raise DesktopError(f'Local Django homepage did not start successfully: {last}')


def verify_desktop_routes(origin: str) -> dict[str, int]:
    """Read-only end-to-end smoke tests of the real local Waitress/Django stack.

    Static assets, homepage and login must be available; a 404/403 or an
    arbitrary server responding on the port is not success.
    """
    paths = ('/', '/account/login/', '/account/register/',
             '/static/css/desktop_v15.css', '/static/css/desktop_v16.css')
    result: dict[str, int] = {}
    for path in paths:
        try:
            with urlopen(origin.rstrip('/') + path, timeout=8) as response:
                code = response.status
                payload = response.read(512 * 1024)
                if code != 200:
                    raise DesktopError(f'Desktop route {path} returned HTTP {code}.')
                if path.endswith('.css'):
                    if b'{' not in payload:
                        raise DesktopError('Desktop CSS was empty or not a stylesheet.')
                elif b'html' not in payload.lower():
                    raise DesktopError(f'Desktop route {path} did not return HTML.')
                result[path] = code
        except (OSError, HTTPError, URLError) as exc:
            raise DesktopError(f'Desktop route {path} failed: {exc}') from exc
    return result



def verify_v17_routes(origin: str) -> dict[str, int]:
    """Smoke the actual search, jurimetry and search styling before showing GUI."""
    checks = ('/search/', '/research/quick/', '/static/css/quick_v17.css')
    out = {}
    for path in checks:
        try:
            with urlopen(origin.rstrip('/') + path, timeout=10) as response:
                payload = response.read(512 * 1024)
                if response.status != 200:
                    raise DesktopError('JuriMetrics v17 HTTP failure: ' + path)
                if path.endswith('.css') and b'.qm-' not in payload:
                    raise DesktopError('Missing v17 responsive style')
                if path.endswith('/') and b'<html' not in payload.lower():
                    raise DesktopError('Missing rendered v17 page: ' + path)
                out[path] = response.status
        except (OSError, HTTPError, URLError) as exc:
            raise DesktopError(f'JuriMetrics v17 route {path} unavailable: {exc}') from exc
    return out


def startup_page(home: Path) -> str:
    """Lead a new desktop profile directly to account creation."""
    import sqlite3
    db = home / 'db.sqlite3'
    try:
        with transaction(db.as_uri() + '?mode=ro', uri=True) as conn:
            total = conn.execute('SELECT COUNT(*) FROM auth_user').fetchone()[0]
            return '/account/register/' if total == 0 else '/'
    except (sqlite3.Error, OSError):
        return '/'

def database_diagnostics(home: Path) -> dict:
    """Non-sensitive diagnostics: never print names, user data, query text or keys."""
    import sqlite3
    db = home / 'db.sqlite3'
    report: dict = {'database_exists': db.is_file(), 'database_integrity': 'missing',
                    'auth_tables': False, 'history_table': False}
    if not db.is_file():
        return report
    try:
        with transaction(db.as_uri() + '?mode=ro', uri=True, timeout=2) as conn:
            report['database_integrity'] = conn.execute('PRAGMA quick_check').fetchone()[0]
            tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            report['auth_tables'] = 'auth_user' in tables
            report['history_table'] = 'workspace_savedactivity' in tables
    except sqlite3.Error as exc:
        report['database_integrity'] = 'unreadable:' + type(exc).__name__
    return report


def launch(*, headless: bool = False, browser_fallback: bool = False, browser_only: bool = False) -> str:
    root = project_root()
    home = profile_root()
    initialize_profile(home)
    add_logging(home / 'logs' / 'desktop.log')
    with desktop_instance_lock(home):
        return _launch_locked(home, root, headless=headless, browser_fallback=browser_fallback, browser_only=browser_only)


def _launch_locked(home: Path, root: Path, *, headless: bool, browser_fallback: bool = False, browser_only: bool = False) -> str:
    LOG.info('JuriMetrics desktop profile initialized.')
    configure_environment(home, root)
    missing = missing_desktop_packages(headless=(headless or browser_fallback or browser_only))
    if missing:
        raise DesktopError('Missing desktop Python packages: ' + ', '.join(missing) +
                           '. Run START_DESKTOP_V17_WINDOWS.bat.')
    java = None
    server = None
    thread = None
    try:
        java = start_java(home, root)
        prepare_django(home, root)
        from config.wsgi import application
        from waitress.server import create_server
        port = find_local_port()
        server = create_server(application, host='127.0.0.1', port=port, threads=6)
        thread = Thread(target=server.run, name='jurimetrics-local-http', daemon=True)
        thread.start()
        url = f'http://127.0.0.1:{port}/'
        wait_http(url)
        # Do not show a window while login/static files are broken.
        routes = verify_desktop_routes(url)
        routes.update(verify_v17_routes(url))
        LOG.info('Desktop HTTP routes verified: %s', ','.join(routes))
        LOG.info('Local Django is ready on loopback port %s', port)
        if headless:
            report = {'status': 'passed', 'routes': routes, 'java_ready': java is not None,
                      'data': database_diagnostics(home)}
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return url
        first_page = startup_page(home)
        landing_url = f'http://127.0.0.1:{port}' + ('/search/' if first_page == '/' else first_page)
        if not browser_only:
            try:
                import webview
                webview_home = home / 'webview_profile'
                webview_home.mkdir(parents=True, exist_ok=True)
                webview.create_window('JuriMetrics Desktop', landing_url, width=1320, height=850,
                                      min_size=(540, 480), background_color='#101725')
                # Persist cookies across window restarts, in the user's profile.
                webview.start(gui='edgechromium', debug=False, private_mode=False,
                              storage_path=str(webview_home))
                return url
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                if not browser_fallback:
                    raise
                LOG.warning('Windows GUI unavailable; using normal browser: %s', exc)
            except Exception as exc:
                # Edge WebView2/CLR initialization can raise backend-specific errors.
                if not browser_fallback:
                    raise
                LOG.warning('Windows GUI failed; using browser: %s', exc)
        LOG.warning('JuriMetrics running in browser mode at %s', landing_url)
        print('JuriMetrics ready:', landing_url, flush=True)
        print('Keep this terminal open. Press Ctrl+C when finished.', flush=True)
        try:
            webbrowser.open(landing_url)
        except (OSError, webbrowser.Error) as exc:
            LOG.warning('Could not open browser automatically: %s', exc)
        try:
            while thread.is_alive():
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        return url
    finally:
        if server is not None:
            server.close()
        if thread is not None and thread.is_alive():
            thread.join(timeout=3)
        stop_process(java)
        LOG.info('Desktop runtime stopped.')


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='JuriMetrics v17 Desktop')
    parser.add_argument('--check', action='store_true', help='safe diagnostics without loading Django')
    parser.add_argument('--import-db', type=Path, help='copy old SQLite before first launch')
    parser.add_argument('--backup-now', action='store_true', help='create a consistent snapshot of desktop data')
    parser.add_argument('--headless-smoke', action='store_true', help='test Django HTTP pages and assets')
    parser.add_argument('--browser', action='store_true', help='run local Django in normal browser (no pywebview)')
    parser.add_argument('--browser-fallback', action='store_true', help='open browser if Edge WebView2 is unavailable')
    parser.add_argument('--restore-menu', action='store_true', help='interactive safe restore; app must be closed')
    parser.add_argument('--list-backups', action='store_true', help='list only snapshots in the private profile')
    parser.add_argument('--verify-backups', action='store_true', help='verify snapshots without exposing data')
    parser.add_argument('--restore-backup', metavar='SNAPSHOT', help='restore a snapshot created by the desktop app')
    parser.add_argument('--confirm-restore', action='store_true', help='explicit permission for restore; app must be closed')
    parser.add_argument('--support-report', action='store_true', help='write privacy-safe diagnostics into profile')
    args = parser.parse_args(argv)
    home = profile_root()
    if args.check or args.support_report:
        root = project_root()
        report = {
            'version': '17.1.0',
            'python': sys.version.split()[0],
            'project_root_exists': (root / 'manage.py').is_file(),
            'desktop_modules': check_prerequisites(),
            'database': database_diagnostics(home),
            'java_executable_available': bool(shutil.which('java')),
            'java_jar_available': (root / 'services/jurimetrics-analytics/target/jurimetrics-analytics-1.0.0.jar').is_file(),
            'backup_count': len(list_snapshots(home)),
            'note': 'No personal records, local paths or credentials included.',
        }
        payload = json.dumps(report, ensure_ascii=False, indent=2)
        if args.support_report:
            initialize_profile(home)
            directory = home / 'diagnostics'
            directory.mkdir(parents=True, exist_ok=True)
            (directory / 'support_v17_1.json').write_text(payload + '\n', encoding='utf-8')
            # Keep the old support filename for older v16 diagnostic scripts.
            (directory / 'support_v16.json').write_text(payload + '\n', encoding='utf-8')
            print('Saved privacy-safe support_v17_1.json in the desktop diagnostics folder.')
        else:
            print(payload)
        return 0 if report['project_root_exists'] else 1
    try:
        if args.confirm_restore and not args.restore_backup:
            raise DesktopError('--confirm-restore must be used with --restore-backup.')
        if args.restore_menu:
            with desktop_instance_lock(home):
                entries = list_snapshots(home, validate=True)
                valid = [item for item in entries if item.get('integrity') == 'ok']
                if not valid:
                    raise DesktopError('No valid desktop backups found.')
                print('CLOSE THE DESKTOP APP BEFORE RESTORING. Choose a snapshot:')
                for i, item in enumerate(valid, 1):
                    print(f"{i}. {item['name']} ({item['size_bytes']} bytes)")
                choice = input('Snapshot number (or 0 to cancel): ').strip()
                if not choice.isdecimal() or not 1 <= int(choice) <= len(valid):
                    print('Restore canceled.')
                    return 0
                label = valid[int(choice) - 1]['name']
                if input('Type RESTORE to confirm replacing current data: ').strip() != 'RESTORE':
                    print('Restore canceled.')
                    return 0
                protected = restore_snapshot(home, label, confirmed=True)
                print('Restored. Previous data is protected in ' + protected)
            return 0
        if args.list_backups or args.verify_backups:
            with desktop_instance_lock(home):
                print(json.dumps(list_snapshots(home, validate=args.verify_backups), ensure_ascii=False, indent=2))
            return 0
        if args.restore_backup:
            with desktop_instance_lock(home):
                protected = restore_snapshot(home, args.restore_backup, confirmed=args.confirm_restore)
                print('Database restored. Previous database safely backed up as ' + protected)
            return 0
        if args.import_db:
            with desktop_instance_lock(home):
                initialize_profile(home)
                imported = import_old_database(args.import_db, home / 'db.sqlite3')
                print('Desktop database imported and checked successfully.')
            return 0
        if args.backup_now:
            with desktop_instance_lock(home):
                snapshot = backup_database(home / 'db.sqlite3', home / 'backups')
                if snapshot is None:
                    raise DesktopError('No desktop database exists yet. Launch the app first.')
                print('Database snapshot created: ' + snapshot.name)
            return 0
        launch(headless=args.headless_smoke, browser_fallback=args.browser_fallback, browser_only=args.browser)
        return 0
    except (DesktopError, ImportError, OSError, RuntimeError) as exc:
        # Explain startup errors even for PyInstaller --windowed (no console).
        message = f'JuriMetrics startup error: {exc}'
        LOG.error('%s', message)
        if getattr(sys, 'stderr', None) is not None:
            print(message, file=sys.stderr)
        elif sys.platform == 'win32':
            try:
                import ctypes
                ctypes.windll.user32.MessageBoxW(0, str(exc), 'JuriMetrics — Помилка запуску', 0x10)
            except (AttributeError, OSError):
                pass
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
