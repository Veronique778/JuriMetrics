"""JuriMetrics 22.0 — командний рядок корпусу (без графічного інтерфейсу; працює офлайн).

    py -3.13 -m jurimetrics_ai.legal22.cli inspect  <архів.zip>
    py -3.13 -m jurimetrics_ai.legal22.cli import   <архів.zip|documents.csv|*.json|*.xml> [--resume N] [--synthetic]
    py -3.13 -m jurimetrics_ai.legal22.cli attach   <тека_або_zip_з_текстами>
    py -3.13 -m jurimetrics_ai.legal22.cli process  [--limit N]
    py -3.13 -m jurimetrics_ai.legal22.cli quality
    py -3.13 -m jurimetrics_ai.legal22.cli ask      "запитання українською" [--user ID] [--synthetic]
    py -3.13 -m jurimetrics_ai.legal22.cli export   <файл.xlsx> [--all] [--synthetic]
    py -3.13 -m jurimetrics_ai.legal22.cli backup | integrity | doctor | jobs
    py -3.13 -m jurimetrics_ai.legal22.cli migrate-legacy
Профіль — той самий, що в застосунку (змінна JURIMETRICS_DESKTOP_HOME або типова тека користувача).
"""
from __future__ import annotations

import argparse
import json
import sys


def _home():
    from desktop_app.runtime import profile_root
    return profile_root()


def main(argv=None) -> int:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding='utf-8')
        except Exception:  # noqa: BLE001
            pass
    ap = argparse.ArgumentParser(prog='jurimetrics22', description='JuriMetrics 22.0 — корпус судових рішень')
    ap.add_argument('cmd')
    ap.add_argument('path', nargs='?')
    ap.add_argument('--resume', type=int)
    ap.add_argument('--synthetic', action='store_true')
    ap.add_argument('--limit', type=int)
    ap.add_argument('--user', type=int, default=0)
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--official-only', action='store_true', help='AI читає лише підтверджені офіційні метадані')
    ap.add_argument('--source', choices=('dsa_2025', 'dsa_2026'), default='dsa_2026')
    ap.add_argument('--kind', choices=('admin_offence', 'criminal', 'civil', 'administrative', 'commercial'))
    ap.add_argument('--years', default='')
    ap.add_argument('--no-raw', action='store_true')
    ap.add_argument('--note', default='', help='quarantine-confirm / quarantine-reject: обов\'язкове обґрунтування')
    ap.add_argument('--username', default='', help='Локальний логін для ручної перевірки карантину')
    ap.add_argument('--replace', action='store_true', help='quarantine-confirm: замінити наявний інший текст рішення')
    a = ap.parse_args(argv)
    if a.synthetic:
        print('ВІДМОВЛЕНО: режим --synthetic вимкнений. Тільки дані з підтвердженим джерелом.', file=sys.stderr)
        return 2
    from .corpus import LegalCorpus22
    from .opendata import inspect_source

    def progress(info):
        print('  …', json.dumps(info, ensure_ascii=False), flush=True)
    if a.cmd == 'inspect':
        print(json.dumps(inspect_source(a.path), ensure_ascii=False, indent=1))
        return 0
    c = LegalCorpus22(_home())
    if a.cmd == 'import':
        r = c.import_opendata(a.path, resume_job=a.resume, progress=progress, data_level='synthetic' if a.synthetic else None)
        print(json.dumps(r.to_dict(), ensure_ascii=False, indent=1))
    elif a.cmd == 'sync-official':
        from .connector import report_text, sync_official
        from pathlib import Path
        filters = {}
        if a.kind:
            filters['justice_kind_keys'] = [a.kind]
        if a.years:
            filters['years'] = [y.strip() for y in a.years.split(',') if y.strip().isdigit()]
        rep = sync_official(c, a.source, Path(_home()) / 'downloads' / 'edrsr',
                            filters=filters, keep_raw=not a.no_raw, progress=progress)
        for line in report_text(rep) if rep.get('counts') else [str(rep.get('error', 'підключення не вдалося'))]:
            print(line)
        return 0 if rep.get('ok') else 1
    elif a.cmd == 'attach':
        print(json.dumps(c.attach_texts(a.path, progress=progress), ensure_ascii=False, indent=1))
    elif a.cmd == 'process':
        ids = c.pipeline.pending_ids(limit=a.limit) if a.limit else None
        print(json.dumps(c.process(ids=ids, progress=progress), ensure_ascii=False))
    elif a.cmd == 'quality':
        print(json.dumps(c.quality(), ensure_ascii=False, indent=1))
    elif a.cmd == 'ask':
        r = c.analyst.ask(a.path + (' (синтетичні дані)' if a.synthetic and not a.official_only else ''),
                          owner_id=a.user, official_only=a.official_only)
        print(r['conclusion'])
        print('\n'.join(r['algorithm']))
    elif a.cmd == 'export':
        sql = "SELECT id FROM decisions WHERE data_level='official_metadata'" + ('' if a.all else ' LIMIT 100000')
        ids = [r['id'] for r in c.db.rows(sql)]
        print(json.dumps(c.export(ids, a.path), ensure_ascii=False, indent=1))
    elif a.cmd == 'backup':
        print(c.db.backup(label='cli'))
    elif a.cmd == 'integrity':
        r = c.db.integrity()
        print(json.dumps(r, ensure_ascii=False, indent=1))
        return 0 if r['ok'] else 1
    elif a.cmd == 'doctor':
        print(json.dumps(c.doctor(), ensure_ascii=False, indent=1))
        print(json.dumps(c.modules(), ensure_ascii=False, indent=1))
    elif a.cmd == 'jobs':
        print(json.dumps(c.db.rows('SELECT id, status, source_path, rows_done, inserted, duplicates, errors, member, next_record '
                                   'FROM import_jobs ORDER BY id DESC LIMIT 20'), ensure_ascii=False, indent=1))
    elif a.cmd == 'quarantine-list':          # доопрацювання 2026-11-09: карантин текстів
        from jurimetrics_ai.legal23 import quarantine as Q
        print(json.dumps({'counts': Q.counts(c.db), 'items': Q.list_items(c.db, status=None if a.all else 'pending')},
                         ensure_ascii=False, indent=1, default=str))
    elif a.cmd in ('quarantine-confirm', 'quarantine-reject'):
        from jurimetrics_ai.legal23 import quarantine as Q
        import getpass
        if not a.username.strip():
            print('ВІДМОВЛЕНО: для ручного підтвердження вкажіть --username (локальний обліковий запис).')
            return 2
        if not sys.stdin.isatty():
            print('ВІДМОВЛЕНО: для ручної перевірки потрібен інтерактивний термінал і пароль.')
            return 2
        try:
            secret = getpass.getpass('Пароль локального акаунта JuriMetrics: ')
        except (EOFError, KeyboardInterrupt):
            print('Скасовано перевірку облікового запису.')
            return 2
        try:
            r = Q.review(c, int(a.path), action=a.cmd.split('-')[1], actor_id=a.user or None,
                         username=a.username, password=secret, note=a.note, replace=a.replace)
        except ValueError as exc:
            print(f'ВІДМОВЛЕНО: {exc}')
            return 2
        print(json.dumps(r, ensure_ascii=False, indent=1, default=str))
    elif a.cmd == 'quarantine-log':
        print(json.dumps(c.db.rows('SELECT * FROM text_review_log ORDER BY id DESC LIMIT 200'), ensure_ascii=False, indent=1, default=str))
    elif a.cmd == 'migrate-legacy':
        print(json.dumps(c.migrate_legacy(progress=progress), ensure_ascii=False, indent=1))
    else:
        ap.error(f'невідома команда {a.cmd}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
