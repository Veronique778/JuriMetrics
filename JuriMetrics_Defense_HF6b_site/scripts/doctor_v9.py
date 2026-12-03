"""Zero-dependency JuriMetrics v9 diagnostic. Does not touch any database."""
from __future__ import annotations
from pathlib import Path
import ast
import importlib.util
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
REQUIRED=[
    'manage.py','apps/analysis/narrative_discovery.py',
    'apps/decisions/views.py','apps/decisions/forms.py',
    'apps/decisions/templates/analysis/analysis.html',
    'static/css/discovery_v9.css',
    'scripts/evaluate_discovery_v9.py',
    'examples/v9/synthetic_cases.jsonl',
    'examples/v9/evaluation_queries.jsonl',
]

def main():
    files={name:(ROOT/name).is_file() for name in REQUIRED}
    syntax_errors=[]
    for source in ROOT.rglob('*.py'):
        if any(p in {'venv','.venv','node_modules'} for p in source.relative_to(ROOT).parts):
            continue
        try:ast.parse(source.read_text(encoding='utf-8-sig'),filename=str(source))
        except (SyntaxError,UnicodeError) as error:syntax_errors.append(f'{source.relative_to(ROOT)}: {error}')
    sensitive_files=[str(x.relative_to(ROOT)) for pat in ('*.sqlite3','.env','.env.local','*.sqlite3.bak')
                     for x in ROOT.rglob(pat) if not '.venv' in x.parts]
    report={
        'release':'JuriMetrics DISCOVERY v9.0',
        'python':sys.version.split()[0],
        'project_root':str(ROOT),
        'required_files':files,
        'python_syntax_errors':syntax_errors[:15],
        'sensitive_files_present':sensitive_files[:15],
        'venv_python_windows':(ROOT/'.venv/Scripts/python.exe').is_file(),
        'django_available':importlib.util.find_spec('django') is not None,
        'is_complete':all(files.values()) and not syntax_errors,
        'note':'No court registry is queried; training requires independent legal verification.',
    }
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return 0 if report['is_complete'] else 1

if __name__=='__main__':raise SystemExit(main())
