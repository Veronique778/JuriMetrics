"""Збирання релізу JuriMetrics 23.0.0: ZIP з UTF-8 назвами, без кешів / журналів / профілів / приватних баз,
з маніфестом SHA-256 усіх файлів (RELEASE_MANIFEST_V23_0_0_SHA256.json).

    py -3.13 scripts/build_release_v23.py  <тека_виводу>
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOP = 'JuriMetrics_v23_0_0'
NAME = 'JuriMetrics_v23_0_0_LEGAL_AI_RESEARCH_PLATFORM.zip'
EXCLUDE_DIRS = {'__pycache__', '.pytest_cache', '.mypy_cache', '.ruff_cache', 'node_modules', '.venv', 'venv'}
EXCLUDE_SUFFIX = ('.pyc', '.pyo', '.log', '.partial', '.tmp', '-wal', '-shm')
ALLOWED_DB = ('tests_v20_3/fixtures/',)          # навмисні тестові фікстури попередніх версій


def included(rel: str) -> bool:
    parts = rel.split('/')
    if any(p in EXCLUDE_DIRS for p in parts):
        return False
    if rel.endswith(EXCLUDE_SUFFIX):
        return False
    if len(parts) >= 2 and parts[0].startswith('tests_') and parts[1] == 'results':
        return False                                 # результати локальних прогонів (є в TEST_RESULTS_V22_0.md)
    if rel.startswith('RELEASE_MANIFEST_') and rel != 'RELEASE_MANIFEST_V23_0_0_SHA256.json':
        return False
    if rel.endswith(('.sqlite3', '.db')) and not rel.startswith(ALLOWED_DB):
        return False                                 # жодних робочих / приватних баз
    if rel.startswith(('logs/', 'profile/', 'downloads/', 'backups/', 'integration_v22_1_results/', 'jm_integration_v22_1/',
                       'archive/', 'reports/')):
        return False
    if rel.startswith(('JURIMETRICS_DIAGNOSTICS_V23', 'JURIMETRICS_DB_AUDIT')):
        return False                                 # локальні звіти діагностики користувача
    return True


def main(out_dir: str) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in ROOT.rglob('*') if p.is_file())
    rels = [str(p.relative_to(ROOT)).replace('\\', '/') for p in files]
    chosen = [(p, r) for p, r in zip(files, rels) if included(r)]
    manifest = {'version': '23.0.0', 'built_at': time.strftime('%Y-%m-%dT%H:%M:%S'), 'files': {}}
    for p, r in chosen:
        manifest['files'][r] = hashlib.sha256(p.read_bytes()).hexdigest()
    mf_name = 'RELEASE_MANIFEST_V23_0_0_SHA256.json'
    target = out / NAME
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p, r in chosen:
            if r == mf_name:
                continue
            z.write(p, f'{TOP}/{r}')
        z.writestr(f'{TOP}/{mf_name}', json.dumps(manifest, ensure_ascii=False, indent=1))
    sha = hashlib.sha256(target.read_bytes()).hexdigest()
    (out / (NAME + '.sha256')).write_text(f'{sha}  {NAME}\n', encoding='utf-8')
    return {'zip': str(target), 'files': len(chosen), 'bytes': target.stat().st_size, 'sha256': sha}


if __name__ == '__main__':
    print(json.dumps(main(sys.argv[1] if len(sys.argv) > 1 else str(ROOT.parent)), ensure_ascii=False, indent=1))
