"""Pure-stdlib diagnostics for v8.1. Do not import or modify Django database."""
import importlib.util
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
REQUIRED=['manage.py','apps/analysis/narrative_discovery.py','apps/decisions/templates/analysis/analysis.html',
          'static/css/narrative_v81.css','apps/decisions/management/commands/seed_narrative_demo.py',
          'scripts/narrative_smoke_v81.py','tests_narrative_v81/test_narrative_discovery.py']
status={x:(ROOT/x).is_file() for x in REQUIRED}
report={'release':'8.1.0','python':sys.version.split()[0],'root':str(ROOT),
        'required_files':status,'django_available':importlib.util.find_spec('django') is not None,
        'personal_sqlite_present':(ROOT/'data'/'db.sqlite3').exists(),
        'status':'ready_for_local_django_tests' if all(status.values()) else 'missing_files'}
print(json.dumps(report,indent=2,ensure_ascii=False))
if not all(status.values()):sys.exit(1)
