"""Read-only JuriMetrics data-flow audit. Never reads or prints case texts or personal data.

Examples:
    py -3.13 scripts/audit_data_flow.py
    py -3.13 scripts/audit_data_flow.py --profile "%LOCALAPPDATA%\\JuriMetricsDesktop"

The v22 corpus and old desktop database are DIFFERENT SQLite files. The audit
counts actual records and eligible rows, not whether a server is reachable.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import json
import os
from pathlib import Path
import sqlite3
import sys

DB_FILES = ('corpus_v22.sqlite3', 'autonomous_ai.sqlite3', 'native_records.sqlite3', 'db.sqlite3')


def default_profile() -> Path:
    custom = os.environ.get('JURIMETRICS_DESKTOP_HOME')
    if custom:
        return Path(custom).expanduser()
    base = os.environ.get('LOCALAPPDATA') or os.environ.get('APPDATA')
    return (Path(base) / 'JuriMetricsDesktop') if base else (Path.home() / '.local/share/JuriMetricsDesktop')


def _tables(con):
    return {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def _count(con, sql: str) -> int:
    return int(con.execute(sql).fetchone()[0] or 0)


def analyze_db(path: Path) -> dict:
    info = {'file': str(path), 'exists': path.is_file()}
    if not path.is_file():
        return info
    info['file_bytes'] = path.stat().st_size
    try:
        with sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True, timeout=5) as con:
            con.execute('PRAGMA query_only=ON')
            info['quick_check'] = con.execute('PRAGMA quick_check').fetchone()[0]
            tables = _tables(con)
            if 'decisions' in tables:
                info['kind'] = 'v22 normalized corpus'
                info['decisions'] = _count(con, 'SELECT count(*) FROM decisions')
                info['by_data_level'] = {str(level): n for level, n in con.execute(
                    "SELECT data_level, count(*) FROM decisions GROUP BY data_level")}
                info['official_metadata'] = _count(con, "SELECT count(*) FROM decisions WHERE data_level='official_metadata'")
                info['official_with_text'] = _count(con,
                    "SELECT count(*) FROM decisions WHERE data_level='official_metadata' AND has_text=1")
                info['official_processed_text'] = _count(con,
                    "SELECT count(*) FROM decisions WHERE data_level='official_metadata' AND has_text=1 AND pipeline_state='done'")
                info['official_known_outcomes'] = _count(con,
                    "SELECT count(*) FROM decisions d JOIN outcomes o ON o.decision_id=d.id WHERE d.data_level='official_metadata' AND o.code NOT IN ('unknown','interim')") if 'outcomes' in tables else 0
                info['official_by_category'] = {str(k or 'UNSPECIFIED'): n for k,n in con.execute(
                    "SELECT category, count(*) FROM decisions WHERE data_level='official_metadata' GROUP BY category")}
                info['legacy_in_corpus'] = _count(con, "SELECT count(*) FROM decisions WHERE data_level='legacy'")
                info['synthetic_in_corpus'] = _count(con, "SELECT count(*) FROM decisions WHERE data_level='synthetic'")
                info['text_documents'] = _count(con, 'SELECT count(*) FROM source_documents') if 'source_documents' in tables else 0
                if 'import_jobs' in tables:
                    info['import_jobs'] = [dict(zip(('id','status','read','added','updated','errors'), row)) for row in
                        con.execute('SELECT id, status, rows_done, inserted, updated, errors FROM import_jobs ORDER BY id DESC LIMIT 5')]
                info['legacy_will_affect_strict_AI'] = False
            if 'ae_cases' in tables:
                info['kind'] = info.get('kind', 'v20/v21 autonomous engine')
                info['old_case_count'] = _count(con, 'SELECT count(*) FROM ae_cases')
                cols = {r[1] for r in con.execute('PRAGMA table_info(ae_cases)')}
                if 'is_demo' in cols:
                    info['old_demo_count'] = _count(con, 'SELECT count(*) FROM ae_cases WHERE is_demo=1')
            if 'native_records' in tables:
                info['native_record_count'] = _count(con, 'SELECT count(*) FROM native_records')
            if 'auth_user' in tables:
                info['django_user_count'] = _count(con, 'SELECT count(*) FROM auth_user')
            if 'decisions' not in tables and 'ae_cases' not in tables:
                info['kind'] = info.get('kind', 'other application data')
    except (sqlite3.Error, OSError) as exc:
        info['error'] = str(exc)
    return info


def run(profile: Path) -> dict:
    return {'at': datetime.now().isoformat(timespec='seconds'), 'profile': str(profile),
            'databases': [analyze_db(profile / name) for name in DB_FILES]}


def format_report(data: dict) -> str:
    lines = ['JuriMetrics — ДІАГНОСТИКА РЕАЛЬНИХ ДАНИХ (ЛИШЕ ЧИТАННЯ)',
             'Дата: ' + data['at'], 'Профіль Windows/desktop: ' + data['profile'],
             'Ніякі записи не видалені, не додані й не змінені.', '']
    for db in data['databases']:
        lines.append('Файл: ' + db['file'])
        if not db['exists']:
            lines.append('  НЕ ЗНАЙДЕНО (це може бути нормою)\n')
            continue
        lines.append('  Перевірка: ' + str(db.get('quick_check', db.get('error', '?'))))
        lines.append('  Тип: ' + db.get('kind', '?'))
        for label, key in [('Усього рішень', 'decisions'), ('Офіційних метаданих', 'official_metadata'),
                           ('Офіційних із текстом', 'official_with_text'), ('Офіційних із обробленим текстом', 'official_processed_text'),
                           ('Офіційних із визначеним результатом', 'official_known_outcomes'), ('Старих у корпусі', 'legacy_in_corpus'),
                           ('Синтетичних у корпусі', 'synthetic_in_corpus'), ('Старих справ окремої бази', 'old_case_count')]:
            if key in db:
                lines.append(f'  {label}: {db[key]}')
        for key, title in [('by_data_level', 'Рівні джерел'), ('official_by_category', 'Офіційні за видами судочинства')]:
            if key in db:
                lines.append('  ' + title + ': ' + json.dumps(db[key], ensure_ascii=False, sort_keys=True))
        if db.get('import_jobs') is not None:
            lines.append('  Останні імпорти (id / статус / прочитано / додано / оновлено / помилки):')
            for x in db['import_jobs']:
                lines.append('   ' + ' / '.join(str(x[k]) for k in ('id','status','read','added','updated','errors')))
        lines.append('')
    v22 = data['databases'][0]
    lines.extend(['--- ВИСНОВОК ---'])
    if not v22.get('exists'):
        lines.append('Нова база corpus_v22.sqlite3 відсутня за цим шляхом. Запустіть JuriMetrics із тим самим профілем.')
    elif v22.get('error'):
        lines.append('Не вдалося прочитати базу: ' + v22['error'])
    elif v22.get('official_metadata', 0) == 0:
        lines.append('У корпусі немає підтверджених офіційних метаданих. Підключення сторінки реєстру ≠ імпорт записів. ' 
                     'Перевірте звіт імпорту. Локальний ZIP без завантажувального маніфесту має рівень manual.')
    else:
        lines.append(f'Офіційні записи справді імпортовано: {v22["official_metadata"]}. '
                     f'Доступні для аналізу фактів/доказів після обробки: {v22.get("official_processed_text", 0)}.')
        if not v22.get('official_with_text'):
            lines.append('У корпусі тільки метадані: результат справи/докази з них отримати не можна. Додайте тексти.')
    lines.append('У режимі «ТІЛЬКИ офіційні дані ЄДРСР» старі, ручні та DEMO-записи виключені з AI-вибірки.')
    lines.append('Для захисту наукової роботи зазначайте окремо: метадані / рішення з текстами / перевірені результати.')
    return '\n'.join(lines) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser(description='JuriMetrics read-only database audit')
    ap.add_argument('--profile', type=Path, default=default_profile())
    ap.add_argument('--output', type=Path)
    ap.add_argument('--json', action='store_true')
    args = ap.parse_args(argv)
    data = run(args.profile.expanduser().resolve())
    text = json.dumps(data, ensure_ascii=False, indent=2) if args.json else format_report(data)
    print(text)
    if args.output:
        args.output.write_text(text, encoding='utf-8-sig')
    return 0


if __name__ == '__main__':
    sys.exit(main())
