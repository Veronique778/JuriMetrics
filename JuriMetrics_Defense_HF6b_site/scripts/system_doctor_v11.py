#!/usr/bin/env python3
"""Read-only v11 end-to-end diagnostic. Standard library only.

No Django required. Never opens or creates DB in write mode. External calls
are restricted to an explicitly supplied loopback Java URL.
"""
from __future__ import annotations

import argparse
from contextlib import closing
import importlib.util
import json
import os
from pathlib import Path
import sqlite3
import sys
from urllib.parse import urlparse
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_JAVA_METHODOLOGY = '1.0.0'


def database_state(root: Path) -> dict:
    path = root / 'data' / 'db.sqlite3'
    if not path.is_file():
        return {'status': 'missing', 'primary': 0, 'preliminary': 0, 'synthetic': 0,
                'message': 'No local database: a fresh ZIP does not include previous SQLite data.'}
    if path.is_symlink():
        return {'status': 'unsafe_symlink'}
    try:
        # URI mode=ro prevents creating a missing db; quick_check can identify corrupt DB.
        with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True, timeout=2)) as con:
            integrity = con.execute('PRAGMA quick_check(1)').fetchone()[0]
            tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            primary = (con.execute('SELECT COUNT(*) FROM decisions_courtdecision').fetchone()[0]
                       if 'decisions_courtdecision' in tables else 0)
            preliminary = (con.execute('SELECT COUNT(*) FROM legal_ai_legalrecord').fetchone()[0]
                           if 'legal_ai_legalrecord' in tables else 0)
            synthetic = (con.execute('''SELECT COUNT(*) FROM decisions_courtdecision d
                      JOIN sources_datasource s ON s.id = d.source_id WHERE s.is_synthetic=1''').fetchone()[0]
                         if {'decisions_courtdecision', 'sources_datasource'} <= tables else 0)
            verified = (con.execute("SELECT COUNT(*) FROM decisions_courtdecision WHERE verification_status='verified'").fetchone()[0]
                        if 'decisions_courtdecision' in tables else 0)
            migration = 'django_migrations' in tables
        return {'status': 'ok' if integrity == 'ok' else 'corrupt', 'integrity': integrity,
                'primary': primary, 'preliminary': preliminary, 'synthetic': synthetic,
                'verified_flag_count': verified, 'migration_table': migration,
                'note': 'Verified flag is a local attestation, not independent source verification.'}
    except (sqlite3.Error, OSError) as exc:
        return {'status': 'unreadable', 'message': str(exc)[:160]}


def java_state(url: str, timeout=1.5) -> dict:
    """Only contact loopback to prevent this diagnostic becoming an SSRF endpoint."""
    parsed = urlparse(url)
    if parsed.scheme != 'http' or parsed.hostname not in ('127.0.0.1', 'localhost', '::1') or parsed.username or parsed.password:
        return {'status': 'invalid_address', 'message': 'Only http://localhost Java is supported in local doctor.'}
    endpoint = url.rstrip('/') + '/api/v1/health'
    try:
        with urlopen(endpoint, timeout=timeout) as resp:
            body = resp.read(8192)
            data = json.loads(body)
        if data.get('status') != 'ok' or data.get('methodologyVersion') != EXPECTED_JAVA_METHODOLOGY:
            return {'status': 'incompatible', 'response': data}
        return {'status': 'ok', 'service_version': data.get('serviceVersion'),
                'methodology_version': data.get('methodologyVersion')}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {'status': 'unavailable', 'message': type(exc).__name__}


def inspect(root=ROOT, *, check_java=True, java_url='http://127.0.0.1:8081'):
    env_python = root / '.venv' / 'Scripts' / 'python.exe'
    dependencies = {name: bool(importlib.util.find_spec(name))
                    for name in ('django', 'numpy', 'torch', 'sklearn', 'sentence_transformers')}
    java_jar = root / 'services' / 'jurimetrics-analytics' / 'target' / 'jurimetrics-analytics-1.0.0.jar'
    models_dir = root / 'models' / 'semantic_e5'
    db = database_state(root)
    java = java_state(java_url) if check_java else {'status': 'not_checked'}
    issues = []
    if not env_python.is_file() and os.name == 'nt':
        issues.append('Missing .venv: run START_COMPLETE_V11_WINDOWS.bat')
    if not dependencies['django']:
        issues.append('Django not available in this Python: install requirements.txt in .venv')
    if db['status'] == 'missing':
        issues.append('No local SQLite. Each extracted release has separate data; restore previous DB or migrate.')
    elif db['status'] != 'ok':
        issues.append('SQLite damaged or unreadable; restore backup before migrations.')
    elif db['primary'] == 0:
        issues.append('Main corpus empty: import genuine decisions or EXPLICITLY load synthetic demo.')
    if java['status'] != 'ok':
        issues.append('Java analytics is not ready; start START_JAVA_WINDOWS.bat in second terminal.')
    if not java_jar.is_file():
        issues.append('Java analytics JAR missing.')
    if not models_dir.is_dir():
        issues.append('Optional E5 model is not installed; lexical search still works.')
    return {'version': '11.0-audit', 'root': str(root), 'python': sys.version.split()[0],
            'python_executable': sys.executable, 'virtual_environment': sys.prefix != sys.base_prefix,
            'windows_project_venv_exists': env_python.is_file(), 'dependencies': dependencies,
            'database': db, 'java': java, 'java_jar_exists': java_jar.is_file(),
            'optional_e5_model_dir': models_dir.is_dir(), 'issues': issues,
            'disclaimer': 'This checks integration readiness, not accuracy on actual judgments.'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--no-java', action='store_true')
    parser.add_argument('--json', type=Path)
    a = parser.parse_args()
    result = inspect(a.root.resolve(), check_java=not a.no_java)
    payload = json.dumps(result, indent=2, ensure_ascii=False)
    print(payload)
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(payload, encoding='utf-8')
    return 0  # Diagnostics are informative; broken installation should still print details.


if __name__ == '__main__':
    raise SystemExit(main())
