"""Offline Windows/Linux preflight. No DB access or network activity."""
import importlib.util
import json
import platform
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = (
    'manage.py', 'config/settings/base.py',
    'apps/legal_ai/migrations/0002_dual_blind_votes.py',
    'jurimetrics_ai/annotation_protocol.py',
    'static/css/research_v7.css',
    'data/legal_ai_seed/cases.jsonl',
    'data/legal_ai_seed/candidate_pairs_review.csv',
)


def inspect():
    files = {p: (ROOT / p).is_file() for p in REQUIRED}
    private_db = (ROOT / 'data/db.sqlite3').exists()
    return {
        'release': '7.0.0', 'python': platform.python_version(),
        'required_files': files,
        'django_installed': importlib.util.find_spec('django') is not None,
        'private_database_detected': private_db,
        'secrets_env_configured': (ROOT / '.env').exists(),
        'status': 'ready_for_django_migration' if all(files.values()) else 'missing_required_files',
        'notes': ('Migration + Django HTTP tests must run locally. '
                  'Verification flags are human declarations, not registry proof.'),
    }


if __name__ == '__main__':
    info = inspect()
    print(json.dumps(info, ensure_ascii=False, indent=2))
    raise SystemExit(0 if info['status'] == 'ready_for_django_migration' else 1)
