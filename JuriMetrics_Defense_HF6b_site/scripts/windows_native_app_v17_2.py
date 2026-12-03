"""Windows JuriMetrics DESKTOP launcher (stdlib only).

Ensures the local Django backend and pywebview native Windows shell exist,
then starts desktop_app.launcher WITHOUT browser fallback. Optional ML is not
installed during normal app startup. The complete startup transcript is saved
and shown, with a Windows dialog on failure.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import os
from pathlib import Path
import subprocess
import sys
import traceback

from scripts import windows_bootstrap_v17_1 as bootstrap

ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = ROOT / 'logs' / 'desktop_startup.log'


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()
        return len(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def notify_failure(message: str) -> None:
    """Notify even when started by double-clicking the .bat."""
    if os.name != 'nt':
        return
    try:
        import ctypes
        ctypes.windll.user32.MessageBoxW(
            None, message, 'JuriMetrics - Помилка запуску', 0x10
        )
    except (AttributeError, OSError):
        pass


def run_logged(command: list[str], *, label: str) -> int:
    """Keep console readable, and retain errors from pip/Django/Windows GUI."""
    print(f'[{label}] Executing {Path(command[0]).name} ...', flush=True)
    env = os.environ.copy()
    env['PYTHONUNBUFFERED'] = '1'
    try:
        with subprocess.Popen(
            command, cwd=str(ROOT), env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding='utf-8', errors='replace', bufsize=1,
        ) as process:
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end='', flush=True)
            return process.wait()
    except OSError as exc:
        print(f'[{label}] Cannot start process: {exc}', flush=True)
        return 1


def ensure_dependencies(*, install_ml: bool) -> bool:
    bootstrap.create_or_repair_venv()
    if bootstrap.missing_imports(bootstrap.CORE):
        print('[1/3] Installing Django and local app service (required) ...')
        rc = run_logged([
            str(bootstrap.PY), '-m', 'pip', 'install',
            '--disable-pip-version-check', '--only-binary=:all:', '--prefer-binary',
            '-r', str(ROOT / 'requirements-desktop-core-v17_1.txt'),
        ], label='CORE')
        if rc != 0 or bootstrap.missing_imports(bootstrap.CORE):
            print('[ERROR] Mandatory Django dependencies could not be installed.')
            return False
    else:
        print('[1/3] Django/local service: OK')

    # The GUI is NOT optional. Never silently substitute a browser tab.
    if bootstrap.missing_imports(('webview',)):
        print('[2/3] Installing native Windows application window (pywebview) ...')
        rc = run_logged([
            str(bootstrap.PY), '-m', 'pip', 'install',
            '--disable-pip-version-check', '--only-binary=:all:', '--prefer-binary',
            '-r', str(ROOT / 'requirements-desktop-gui-v17_1.txt'),
        ], label='WINDOW')
        if rc != 0 or bootstrap.missing_imports(('webview',)):
            print('[ERROR] Windows GUI installation failed. A browser will NOT be opened.')
            return False
    else:
        print('[2/3] Native Windows application window: OK')

    if install_ml:
        print('[OPTIONAL] Installing TF-IDF/ML libraries ...')
        if bootstrap.missing_imports(bootstrap.ML):
            rc = run_logged([
                str(bootstrap.PY), '-m', 'pip', 'install',
                '--disable-pip-version-check', '--only-binary=:all:', '--prefer-binary',
                '-r', str(ROOT / 'requirements-desktop-ml-v17_1.txt'),
            ], label='ML')
            if rc != 0 or bootstrap.missing_imports(bootstrap.ML):
                print('[WARNING] ML unavailable. App will continue with lexical search.')
    else:
        print('[OPTIONAL] ML installation skipped for faster, safer first startup.')
    return True


def run_native(*, install_ml: bool = False) -> int:
    if not (ROOT / 'manage.py').is_file() or not (ROOT / 'desktop_app' / 'launcher.py').is_file():
        print('[ERROR] Extract the FULL archive first; files are missing.')
        return 2
    compatible, info = bootstrap.supported_runtime()
    print('[PYTHON]', info)
    if not compatible:
        print('[ERROR] Install the regular 64-bit Python 3.13, not free-threaded or ARM.')
        print('For example: py -3.13 -V')
        return 2
    if not ensure_dependencies(install_ml=install_ml):
        return 3
    print('[3/3] Starting the actual DESKTOP application window ...')
    print('[INFO] An internal server is used only behind the application window.')
    print('[INFO] No web browser will be launched.')
    return run_logged([str(bootstrap.PY), '-m', 'desktop_app.launcher'], label='DESKTOP')


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Start the native JuriMetrics Windows app')
    parser.add_argument('--install-ml', action='store_true', help='optional ML, not required for app startup')
    args = parser.parse_args(argv)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open('w', encoding='utf-8') as record:
        tee_out = Tee(sys.stdout, record)
        tee_err = Tee(sys.stderr, record)
        with redirect_stdout(tee_out), redirect_stderr(tee_err):
            print('=== JuriMetrics desktop startup (no browser fallback) ===')
            print('Startup log:', LOG_PATH)
            try:
                status = run_native(install_ml=args.install_ml)
            except Exception:
                traceback.print_exc()
                status = 4
            if status:
                print(f'[FAILED] Exit code {status}. See log: {LOG_PATH}')
                notify_failure('JuriMetrics не зміг відкрити вікно програми.\n'
                               'Збережено журнал помилок:\n' + str(LOG_PATH) + '\n'
                               'Надішли цей файл для діагностики.')
            else:
                print('[CLOSED] Desktop application closed normally.')
            return status


if __name__ == '__main__':
    raise SystemExit(main())
