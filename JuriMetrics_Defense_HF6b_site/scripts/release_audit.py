"""Audit the exported ZIP itself, not only its source directory. Standard library."""
import argparse
import json
import re
import zipfile
from pathlib import PurePosixPath

REQUIRED = {
    'manage.py', 'START_WINDOWS.bat', 'START_TESTS_WINDOWS.bat', 'START_HERE_V5.md',
    'apps/control_center/model_registry.py', 'apps/control_center/governance.py',
    'apps/control_center/templates/control_center/models.html',
    'apps/control_center/templates/control_center/quality.html',
    'apps/control_center/templates/control_center/diagnostic.html',
    'static/css/atlas_v5.css', 'data/legal_ai_seed/cases.jsonl',
    'data/legal_ai_seed/candidate_pairs_review.csv',
    'jurimetrics_ai/pipeline.py',
    'services/jurimetrics-analytics/target/jurimetrics-analytics-1.0.0.jar',
}


def audit_zip(path):
    with zipfile.ZipFile(path) as z:
        infos = z.infolist()
        names = [i.filename for i in infos if not i.is_dir()]
        count = len(names)
        issues = []
        if len(names) != len(set(names)):
            issues.append('Duplicated ZIP file paths')
        missing = sorted(REQUIRED.difference(names))
        if missing:
            issues.append('Missing files: ' + ', '.join(missing))
        forbidden = []
        for info in infos:
            name = info.filename
            parts = PurePosixPath(name).parts
            if PurePosixPath(name).is_absolute() or '..' in parts or name.startswith('\\'):
                issues.append('Path traversal: ' + name)
            # Reject Unix symlinks in output ZIP.
            if ((info.external_attr >> 16) & 0o170000) == 0o120000:
                issues.append('Symlink: ' + name)
            if any(x in parts for x in ('.venv', '__pycache__', 'backups', 'ai_training', '.git')) or \
               name == '.env' or re.search(r'\.(?:sqlite3|db|pem|p12|key)$', name, re.I) or \
               (name.startswith('data/') and (name.endswith('.bak') or name.endswith('.log'))):
                forbidden.append(name)
            if name.endswith('.pyc') or name.startswith('/'):
                forbidden.append(name)
        if forbidden:
            issues.append('Private or build files in ZIP: ' + ', '.join(forbidden[:8]))
        if z.testzip() is not None:
            issues.append('Corrupt ZIP entry')
        return {'passed': not issues, 'files': count, 'zip_bytes': __import__('os').path.getsize(path),
                'checks': ['required_files', 'private_data_excluded', 'no_traversal',
                           'no_duplicates', 'no_symlinks', 'crc_ok'], 'issues': issues}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('zip_path')
    args = p.parse_args()
    results = audit_zip(args.zip_path)
    print(json.dumps(results, indent=2))
    raise SystemExit(0 if results['passed'] else 1)
