"""Offline integrity check for JuriMetrics v8; does not contact any registry."""
import hashlib
import json
from pathlib import Path
from doctor_v7 import inspect

ROOT = Path(__file__).resolve().parents[1]
ADDED = (
    'apps/decisions/preliminary_search.py',
    'apps/decisions/management/commands/search_health.py',
    'static/css/search_v8.css',
    'apps/decisions/templates/decisions/search.html',
    'START_SEARCH_TESTS_WINDOWS.bat',
    'tests_search_v8/test_preliminary_search.py',
)


def check():
    report = inspect()
    added = {p: (ROOT / p).is_file() for p in ADDED}
    report.update({
        'release': '8.0.0',
        'v8_files': added,
        'seed_sha256': hashlib.sha256((ROOT / 'data/legal_ai_seed/cases.jsonl').read_bytes()).hexdigest()
                       if (ROOT / 'data/legal_ai_seed/cases.jsonl').exists() else None,
        'status': ('ready_for_django_migration' if all(report['required_files'].values()) and all(added.values())
                   else 'missing_required_files'),
        'safety': 'Unverified metadata is displayed separately and cannot be auto-promoted into legal conclusions.',
    })
    return report


if __name__ == '__main__':
    output = check()
    print(json.dumps(output, ensure_ascii=False, indent=2))
    raise SystemExit(0 if output['status'] == 'ready_for_django_migration' else 1)
