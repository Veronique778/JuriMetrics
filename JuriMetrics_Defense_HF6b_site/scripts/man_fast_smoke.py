"""Quick release smoke for the COMPLETE original v23 Windows desktop app.

All GUI interactions use a brand-new temporary profile. User accounts, history,
original SQLite corpus and settings are never written to by this command.
"""
from __future__ import annotations

import os
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def run() -> int:
    from desktop_app.native_tk import APP_VERSION, PAGES
    from tests_v23.test_v23_navigation_all import test_every_registered_page_opens_without_exception

    checks = 0
    if APP_VERSION != '23.0.0':
        raise AssertionError(f'Unexpected app version: {APP_VERSION}')
    checks += 1
    print(f'[OK] Original JuriMetrics {APP_VERSION} code', flush=True)

    demo_db = ROOT / 'demo_man' / 'corpus_v22.sqlite3'
    if not demo_db.is_file():
        raise FileNotFoundError('Bundled demo database is missing')
    db_uri = demo_db.resolve().as_uri() + '?mode=ro'
    with sqlite3.connect(db_uri, uri=True) as con:
        integrity = con.execute('PRAGMA quick_check').fetchone()[0]
        count = int(con.execute('SELECT COUNT(*) FROM decisions').fetchone()[0])
    if integrity != 'ok' or count < 1:
        raise AssertionError(f'DEMO integrity or data problem: {integrity}, {count}')
    checks += 1
    print(f'[OK] Bundled DEMO: SQLite quick_check=ok; {count} synthetic decisions', flush=True)

    # Real Tk is opened, every old and new page is rendered, then closed. The
    # fixture redirects all writes to a temporary home and prevents auto-import.
    test_every_registered_page_opens_without_exception()
    checks += 1
    print(f'[OK] Native Tk GUI: opened {len(PAGES)} registered sections; no page errors', flush=True)
    print(f'PASS: {checks} release checks; NO changes made to real user profile', flush=True)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(run())
    except BaseException as exc:
        if isinstance(exc, SystemExit):
            raise
        import traceback
        traceback.print_exc()
        print('FAIL: release smoke did not pass', file=sys.stderr, flush=True)
        raise SystemExit(1)
