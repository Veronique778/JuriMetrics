"""Offline installation diagnostic. Python standard library only; no user data leaked."""
import importlib.util
import json
import os
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def diagnose():
    required = ['manage.py', 'config/settings/base.py', 'data/legal_ai_seed/cases.jsonl',
                'data/legal_ai_seed/candidate_pairs_review.csv', 'templates/base.html']
    dependencies = {name: bool(importlib.util.find_spec(name)) for name in
                    ('django', 'dotenv', 'requests')}
    result = {
        'version': '5.0.0', 'python': sys.version.split()[0], 'os': platform.system(),
        'working_folder_correct': Path.cwd().resolve() == ROOT.resolve(),
        'required_files': {p: (ROOT / p).is_file() for p in required},
        'dependencies': dependencies, 'database_exists': (ROOT / 'data/db.sqlite3').exists(),
        'local_env_exists': (ROOT / '.env').exists(),
        'warnings': [],
    }
    if sys.version_info < (3, 10): result['warnings'].append('Потрібен Python 3.10 або новіший')
    if not all(result['required_files'].values()): result['warnings'].append('Неповна розпакована збірка')
    if not dependencies['django']: result['warnings'].append('Django не встановлений: встанови requirements.txt')
    if not result['local_env_exists']:
        result['warnings'].append('Немає .env: створи з .env.example і власним SECRET_KEY перед публічним запуском')
    if not result['database_exists']: result['warnings'].append('База ще не створена: виконай migrate, потім seed_legal_ai')
    return result


if __name__ == '__main__':
    result = diagnose()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    sys.exit(1 if not all(result['required_files'].values()) or sys.version_info < (3, 10) else 0)
