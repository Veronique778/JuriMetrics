"""Dependency-free release structure and data audit; NOT a substitute for Django tests."""
import ast
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
CHECKS = []


def check(name, condition, details=''):
    CHECKS.append({'test':name,'pass':bool(condition),'details':details})


def main():
    required = [
        'manage.py','config/urls.py','config/settings/base.py','apps/legal_ai/models.py',
        'apps/legal_ai/migrations/0001_initial.py',
        'apps/control_center/migrations/0001_initial.py', 'apps/control_center/tests/test_control_center.py',
        'apps/control_center/templates/control_center/home.html',
        'apps/control_center/templates/control_center/records.html',
        'apps/control_center/templates/control_center/audit.html',
        'static/css/atlas_v4.css','static/js/atlas_v4.js',
        'START_WINDOWS.bat','TEST_WINDOWS.bat','START_HERE_V4.md',
    ]
    check('required files', all((ROOT/name).is_file() for name in required))
    good = True
    failures=[]
    for source in ROOT.rglob('*.py'):
        try:ast.parse(source.read_text(encoding='utf-8-sig'),filename=str(source))
        except SyntaxError as exc:
            good=False;failures.append(f'{source.relative_to(ROOT)}:{exc.lineno}')
    check('all Python files parse',good,';'.join(failures[:10]))

    seed=ROOT/'data/legal_ai_seed'
    try:
        with (seed/'cases.jsonl').open(encoding='utf-8-sig') as fh:
            cases=[json.loads(line) for line in fh if line.strip()]
        ids={str(c['case_id']) for c in cases}
        with (seed/'candidate_pairs_review.csv').open(encoding='utf-8-sig',newline='') as fh:
            pairs=list(csv.DictReader(fh))
        keys=[tuple(sorted((p['left'],p['right']))) for p in pairs]
        valid = len(cases)==100 and len(ids)==100 and len(pairs)==226 and len(set(keys))==226 and all(a in ids and b in ids and a!=b for a,b in keys)
        check('seed corpus integrity',valid, f'{len(cases)} cases / {len(pairs)} pairs')
    except (OSError,ValueError,KeyError,TypeError) as exc:
        check('seed corpus integrity',False,str(exc))

    db=ROOT/'data/db.sqlite3'
    if db.exists():
        connection=sqlite3.connect(f'file:{db.as_posix()}?mode=ro',uri=True)
        try:
            result=connection.execute('PRAGMA integrity_check').fetchone()[0]
            tables={x[0] for x in connection.execute('SELECT name FROM sqlite_master WHERE type="table"')}
            check('bundled SQLite integrity',result=='ok')
            check('original Django schema remains',all(x in tables for x in ('auth_user','django_migrations','decisions_courtdecision')))
        finally:connection.close()
    else:
        check('bundled SQLite or new database', True, 'No database bundled; migrations will create one')

    base=(ROOT/'templates/base.html').read_text(encoding='utf-8')
    check('admin and human review nav', all(url in base for url in ("control_center:home","control_center:records","legal_ai:index","admin:index")))
    check('logout uses CSRF-protected POST', 'method="post"' in base and "'logout'" in base and '{% csrf_token %}' in base)
    js=(ROOT/'static/js/atlas_v4.js').read_text(encoding='utf-8')
    check('front-end avoids unsafe evaluation', not any(pattern in js for pattern in ('eval(', 'innerHTML','document.write(', 'new Function(')))
    settings=(ROOT/'config/settings/base.py').read_text(encoding='utf-8')
    check('security middleware installed','config.response_security.ResearchResponseSecurityMiddleware' in settings)
    check('audit app installed','control_center.apps.ControlCenterConfig' in settings)
    check('WSGI/ASGI app imports',all('sys.path.insert(0, APPS_DIR)' in (ROOT / f'config/{name}.py').read_text(encoding='utf-8') for name in ('asgi','wsgi')))
    model=(ROOT/'apps/legal_ai/models.py').read_text(encoding='utf-8')
    check('source links are vetted', 'def safe_source_url' in model and 'registry_url_matches' in model)
    log_file=(ROOT/'apps/legal_ai/views.py').read_text(encoding='utf-8')
    check('review actions recorded', 'record_event(user=request.user' in log_file)

    results = {'release':'JuriMetrics v4.0', 'checks':len(CHECKS),
               'passed':sum(x['pass'] for x in CHECKS),
               'failed':[x for x in CHECKS if not x['pass']],
               'results':CHECKS}
    print(json.dumps(results,ensure_ascii=False,indent=2))
    return 1 if results['failed'] else 0


if __name__=='__main__':
    sys.exit(main())
