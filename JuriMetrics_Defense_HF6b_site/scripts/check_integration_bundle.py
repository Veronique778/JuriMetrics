"""Dependency-free build sanity checks. Does NOT substitute for Django tests."""
from pathlib import Path
from collections import Counter
import ast
import csv
import hashlib
import json
import sqlite3
import sys

ROOT=Path(__file__).resolve().parent.parent
issues=[]
python_files=[]
for file in ROOT.rglob('*.py'):
    if any(part in {'.venv','venv','__pycache__','.tools'} for part in file.parts):continue
    python_files.append(file)
    try:ast.parse(file.read_text(encoding='utf-8-sig'),filename=str(file))
    except (SyntaxError,UnicodeError) as e: issues.append(f'Python syntax: {file}: {e}')

seed=ROOT/'data'/'legal_ai_seed'
try:
    records=[json.loads(line) for line in (seed/'cases.jsonl').read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    with (seed/'candidate_pairs_review.csv').open(encoding='utf-8-sig',newline='') as f: pairs=list(csv.DictReader(f))
    with (seed/'ai_suggestions.csv').open(encoding='utf-8-sig',newline='') as f: hints=list(csv.DictReader(f))
    ids=[r['case_id'] for r in records]
    valid=set(ids)
    keys=[tuple(sorted((r['left'],r['right']))) for r in pairs]
    keysh={tuple(sorted((r['left'],r['right']))) for r in hints}
    if len(records)!=100 or len(set(ids))!=100:issues.append('Seed must have 100 unique records')
    if len(pairs)!=226 or len(set(keys))!=226:issues.append('Seed must have 226 unique pairs')
    if len(hints)!=226 or set(keys)!=keysh:issues.append('Suggestions must correspond exactly to candidates')
    if any(a not in valid or b not in valid or a==b for a,b in keys):issues.append('Some pair references are invalid')
    if any(r.get('source_verified') is True for r in records):issues.append('Unverified seed may not assert source verification')
except Exception as e:issues.append(f'Dataset check failed: {e}')

required=['manage.py','requirements.txt','requirements-ai.txt','config/urls.py',
          'apps/legal_ai/migrations/0001_initial.py','apps/legal_ai/tests/test_workflow.py',
          'apps/legal_ai/templates/legal_ai/index.html','apps/legal_ai/templates/legal_ai/pair.html',
          'apps/legal_ai/templates/legal_ai/record.html','jurimetrics_ai/pipeline.py',
          'services/jurimetrics-analytics/target/jurimetrics-analytics-1.0.0.jar']
for item in required:
    if not (ROOT/item).is_file():issues.append('Missing '+item)

try:
    conn=sqlite3.connect(f'file:{ROOT/"data/db.sqlite3"}?mode=ro',uri=True)
    existing={row[0] for row in conn.execute("select name from sqlite_master where type='table'")}
    if not {'django_migrations','auth_user','decisions_courtdecision'}.issubset(existing):
        issues.append('Original SQLite tables not intact')
except Exception as e: issues.append(f'SQLite: {e}')
print(json.dumps({'python_files_parsed':len(python_files), 'seed_records':len(records) if 'records' in locals() else 0,
                  'seed_pairs':len(pairs) if 'pairs' in locals() else 0,
                  'sqlite_sha256':hashlib.sha256((ROOT/'data/db.sqlite3').read_bytes()).hexdigest(),
                  'issues':issues, 'note':'Django runtime tests still required on Windows'},ensure_ascii=False,indent=2))
sys.exit(bool(issues))
