"""JuriMetrics Windows installer/runner; standard library only.

Installed base packages must work before GUI/ML are attempted. Never compile a
scientific Python dependency from source on end-user machines. This module does
not import Django or numpy and can repair a partially installed virtualenv.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import importlib.util
import os
from pathlib import Path
import platform
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parents[1]
VENV = ROOT / '.venv'
PY = VENV / 'Scripts' / 'python.exe' if os.name == 'nt' else VENV / 'bin' / 'python'
CORE = ('django', 'waitress', 'whitenoise', 'dotenv', 'requests')
ML = ('numpy', 'scipy', 'sklearn')
NEURAL = ('torch',)


def supported_runtime() -> tuple[bool, str]:
    gil_disabled = bool(getattr(sys, '_is_gil_enabled', lambda: True)() is False)
    # sysconfig flag also works on 3.13t builds with the GIL temporarily enabled.
    import sysconfig
    free_threaded = gil_disabled or bool(sysconfig.get_config_var('Py_GIL_DISABLED'))
    good = (sys.implementation.name == 'cpython' and
            sys.version_info[:2] == (3, 13) and
            sys.maxsize > 2**32 and platform.machine().lower() in {'amd64', 'x86_64'}
            and not free_threaded)
    detail = f'{sys.version.split()[0]} / {platform.machine()} / {"free-threaded" if free_threaded else "standard"}'
    return good, detail


def python_is_compatible(executable: Path) -> bool:
    if not executable.is_file():
        return False
    code = ("import sys,sysconfig,platform;"
            "assert sys.implementation.name=='cpython' and sys.version_info[:2]==(3,13);"
            "assert sys.maxsize>2**32 and platform.machine().lower() in ('amd64','x86_64');"
            "assert not sysconfig.get_config_var('Py_GIL_DISABLED')")
    try:
        result = subprocess.run([str(executable), '-c', code], timeout=12,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return result.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def preserve_old_venv() -> Path:
    suffix = datetime.now().strftime('%Y%m%d_%H%M%S')
    candidate = ROOT / ('.venv_incompatible_' + suffix)
    index = 1
    while candidate.exists():
        candidate = ROOT / f'.venv_incompatible_{suffix}_{index}'
        index += 1
    VENV.rename(candidate)
    return candidate


def create_or_repair_venv() -> None:
    if VENV.exists() and not python_is_compatible(PY):
        print('[SETUP] Existing .venv is incompatible or broken.')
        try:
            old = preserve_old_venv()
        except OSError as exc:
            raise RuntimeError('Close all JuriMetrics terminals and processes, then retry: ' + str(exc)) from exc
        print('[SETUP] Saved old environment to', old.name)
    if not python_is_compatible(PY):
        print('[SETUP] Creating Python 3.13 virtual environment...')
        venv.EnvBuilder(with_pip=True, clear=False, symlinks=False).create(VENV)
        if not python_is_compatible(PY):
            raise RuntimeError('Virtual environment did not use standard Python 3.13 x64.')


def missing_imports(modules: tuple[str, ...]) -> list[str]:
    expression = '\n'.join('import ' + name for name in modules)
    # An importable old Django/partial install is not necessarily usable by this
    # release. Use metadata without importing any optional pretrained model.
    if modules == CORE:
        expression += '''
from importlib.metadata import version
import re
for distribution, lower, upper in (
    ('Django', (5, 2), (5, 3)), ('waitress', (3, 0), (4,)),
    ('whitenoise', (6, 8), (7,)), ('requests', (2, 32), (3,)),
    ('python-dotenv', (1, 0, 1), (2,)),
):
    installed = tuple(int(p) for p in re.match(r'\\d+(?:\\.\\d+)*', version(distribution)).group().split('.'))
    assert lower <= installed < upper, distribution + ' incompatible version'
'''
    elif modules == NEURAL:
        expression += "\nassert (2, 6) <= tuple(int(p) for p in torch.__version__.split('+')[0].split('.')[:2]) < (3,)"
    try:
        result = subprocess.run([str(PY), '-c', expression], capture_output=True,
                                text=True, timeout=40)
    except (OSError, subprocess.TimeoutExpired):
        return list(modules)
    return [] if result.returncode == 0 else list(modules)


def pip_install(requirements: str) -> bool:
    path = ROOT / requirements
    if not path.is_file():
        raise RuntimeError(f'Missing requirements: {requirements}. Extract the FULL archive, not a patch.')
    # --only-binary=:all: is essential: never attempt to compile NumPy, SciPy
    # or other native wheels on a Windows PC without Build Tools.
    command = [str(PY), '-m', 'pip', 'install', '--disable-pip-version-check',
               '--only-binary=:all:', '--prefer-binary', '-r', str(path)]
    print('[SETUP]', ' '.join(command[1:]))
    return subprocess.call(command, cwd=str(ROOT)) == 0


def run_application(*, gui: bool) -> int:
    flags = [] if gui else ['--browser']
    # Optional GUI unavailable -> run full Django application in a browser.
    return subprocess.call([str(PY), '-m', 'desktop_app.launcher', '--browser-fallback', *flags], cwd=str(ROOT))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='JuriMetrics desktop installation repair')
    parser.add_argument('--install-only', action='store_true', help='install requirements without launching')
    parser.add_argument('--browser', action='store_true', help='force browser fallback')
    parser.add_argument('--skip-ml', action='store_true', help='use transparent lexical search only')
    parser.add_argument('--install-neural', action='store_true',
                        help='install optional PyTorch wheels for the custom model; never downloads model weights')
    args = parser.parse_args(argv)
    if not (ROOT / 'manage.py').is_file() or not (ROOT / 'requirements.txt').is_file():
        print('ERROR: Full JuriMetrics folder required (manage.py and requirements.txt missing).')
        return 2
    good, info = supported_runtime()
    print('[PYTHON]', info)
    if not good:
        print('ERROR: Install STANDARD 64-bit Python 3.13 from python.org.')
        print('Free-threaded/32-bit/other versions are not used by this installer.')
        return 2
    try:
        create_or_repair_venv()
        if missing_imports(CORE):
            print('[1/3] Installing Django and server essentials...')
            if not pip_install('requirements-desktop-core-v17_1.txt') or missing_imports(CORE):
                print('ERROR: Core Django installation failed. The log above contains the real reason.')
                print('Check internet access, VPN/proxy and available disk space.')
                return 3
        else:
            print('[1/3] Django server requirements already installed.')
        if not args.skip_ml:
            if missing_imports(ML):
                print('[2/3] Installing optional local TF-IDF ML wheels...')
                if not pip_install('requirements-desktop-ml-v17_1.txt') or missing_imports(ML):
                    print('WARNING: TF-IDF unavailable; lexical search still works. No compiler needed.')
            else:
                print('[2/3] Local ML libraries ready.')
        else:
            print('[2/3] Optional ML skipped.')
        if args.install_neural:
            print('[NEURAL] Installing optional custom-engine computation library (no model weights)...')
            if missing_imports(NEURAL):
                if not pip_install('requirements-custom-ai.txt') or missing_imports(NEURAL):
                    print('WARNING: Custom neural engine unavailable; baseline search remains available.')
            else:
                print('[NEURAL] PyTorch available. A trained, validated local checkpoint is still required.')
        use_gui = not args.browser
        if use_gui:
            if missing_imports(('webview',)):
                print('[3/3] Installing optional desktop window...')
                if not pip_install('requirements-desktop-gui-v17_1.txt') or missing_imports(('webview',)):
                    print('WARNING: pywebview unavailable; opening site in default browser instead.')
                    use_gui = False
            else:
                print('[3/3] Desktop window dependency ready.')
        else:
            print('[3/3] Browser mode requested.')
        print('[SETUP] Django:', 'READY', '| ML:', 'READY' if not missing_imports(ML) else 'LEXICAL',
              '| GUI:', 'READY' if use_gui else 'BROWSER')
        if args.install_only:
            print('Installation check completed. You can run START_JURIMETRICS.bat now.')
            return 0
        return run_application(gui=use_gui)
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print('INSTALL ERROR:', exc)
        return 4


if __name__ == '__main__':
    raise SystemExit(main())
