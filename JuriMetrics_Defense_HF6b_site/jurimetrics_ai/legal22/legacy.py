"""JuriMetrics 22.0 — перенесення бази попередніх версій (v20.x / v21.x, таблиця ``ae_cases``) у корпус v22.

Стара база відкривається ЛИШЕ для читання (``mode=ro``) і не змінюється. Перед записом у непорожній корпус — перевірена
резервна копія корпусу. Демонстраційні записи (is_demo=1) переносяться з рівнем «synthetic», решта — «legacy»
(не «офіційні»: походження старих записів програмою не підтверджене). Якщо ID документа вже є в корпусі (наприклад, з
офіційного імпорту) — метадані НЕ перезаписуються; лише додається текст із позначкою «legacy», якщо тексту ще немає.
Результат старої класифікації зберігається окремою ознакою legacy_outcome для порівняння з класифікаторами v22.
Повторне перенесення ідемпотентне.
"""
from __future__ import annotations

import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path

from .opendata import norm_cause, store_text
from .schema import CorpusDB, now

PROCEEDING_TO_CAT = {'admin': 'admin_offence', 'criminal': 'criminal', 'civil': 'civil', 'administrative_court': 'administrative',
                     'commercial': 'commercial'}


def legacy_count(path) -> int:
    p = Path(path)
    if not p.is_file():
        return 0
    try:
        with closing(sqlite3.connect(f'file:{p.as_posix()}?mode=ro', uri=True)) as c:
            return c.execute('SELECT count(*) FROM ae_cases').fetchone()[0]
    except sqlite3.Error:
        return 0


def migrate_legacy(db: CorpusDB, legacy_path, *, cancel=None, progress=None, backup: bool = True) -> dict:
    lp = Path(legacy_path)
    out = {'source': str(lp), 'added': 0, 'texts_attached': 0, 'already': 0, 'skipped': 0, 'synthetic': 0, 'backup': ''}
    if not lp.is_file():
        out['note'] = 'стара база не знайдена'
        return out
    if backup and (db.scalar('SELECT count(*) FROM decisions') or 0) > 0:
        out['backup'] = str(db.backup(label='before_legacy_migration'))
    ts = now()
    with closing(sqlite3.connect(f'file:{lp.as_posix()}?mode=ro', uri=True)) as src:
        src.row_factory = sqlite3.Row
        cols = {r[1] for r in src.execute('PRAGMA table_info(ae_cases)')}
        if not cols:
            out['note'] = 'у старій базі немає таблиці ae_cases'
            return out
        total = src.execute('SELECT count(*) FROM ae_cases').fetchone()[0]
        cur = src.execute('SELECT * FROM ae_cases ORDER BY id')
        done = 0
        while True:
            rows = cur.fetchmany(200)
            if not rows:
                break
            if cancel and cancel():
                out['cancelled'] = True
                break
            with db.write() as c:
                for r in rows:
                    r = dict(r)
                    raw_id = (r.get('doc_id') or '').strip()
                    doc_id = raw_id if re.fullmatch(r'\d{5,12}', raw_id) else f'legacy:{r["id"]}'
                    synthetic = bool(r.get('is_demo'))
                    level = 'synthetic' if synthetic else 'legacy'
                    if synthetic:
                        doc_id = f'synthetic-legacy:{r["id"]}' if not doc_id.startswith('legacy:') else doc_id.replace('legacy:',
                                                                                                                      'synthetic-legacy:')
                    ex = c.execute('SELECT id, has_text FROM decisions WHERE doc_id=?', (doc_id,)).fetchone()
                    text = r.get('text') or ''
                    if ex:
                        out['already'] += 1
                        if text.strip() and not ex['has_text']:
                            store_text(c, ex['id'], text.encode('utf-8'), text, kind='legacy_text', origin=f'{lp.name}#ae_cases:{r["id"]}',
                                       encoding='utf-8', mime='text/plain', text_level=level,
                                       provenance={'note': 'текст із бази попередньої версії', 'legacy_id': r['id']})
                            out['texts_attached'] += 1
                        continue
                    court_id = None
                    if r.get('court'):
                        row = c.execute('SELECT id FROM courts WHERE name=?', (r['court'],)).fetchone()
                        court_id = row[0] if row else c.execute('INSERT INTO courts(name, source) VALUES(?,?)',
                                                                (r['court'], 'legacy')).lastrowid
                    case_id = None
                    if r.get('case_number'):
                        cn = norm_cause(r['case_number'])
                        c.execute('INSERT OR IGNORE INTO cases(cause_num_norm, cause_num, created_at) VALUES(?,?,?)',
                                  (cn, r['case_number'], ts))
                        case_id = c.execute('SELECT id FROM cases WHERE cause_num_norm=?', (cn,)).fetchone()[0]
                    cat = PROCEEDING_TO_CAT.get(r.get('proceeding') or '')
                    did = c.execute(
                        'INSERT INTO decisions(doc_id, case_id, court_id, category, category_basis, instance, cause_num, adjudication_date, '
                        'judge, doc_url, data_level, imported_at, updated_at, legacy_ref, verification) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                        (doc_id, case_id, court_id, cat, 'перенесено з v20/v21 (proceeding)' if cat else None, r.get('instance') or None,
                         r.get('case_number') or None, (r.get('decision_date') or '')[:10] or None, r.get('judge') or None,
                         r.get('source_url') or None, level, ts, ts, f'ae_cases:{r["id"]}', 'unverified')).lastrowid
                    if text.strip():
                        store_text(c, did, text.encode('utf-8'), text, kind='legacy_text', origin=f'{lp.name}#ae_cases:{r["id"]}',
                                   encoding='utf-8', mime='text/plain', text_level=level,
                                   provenance={'note': 'текст із бази попередньої версії', 'legacy_id': r['id'],
                                               'legacy_source': r.get('source_name', ''), 'license': r.get('license', '')})
                    c.execute('INSERT OR REPLACE INTO extracted_features(decision_id, feature, value, method, confidence, verified) '
                              'VALUES(?,?,?,?,?,?)', (did, 'legacy_outcome', json.dumps(
                                  {'code': r.get('outcome_code'), 'group': r.get('outcome_group'), 'confidence': r.get('outcome_confidence'),
                                   'verification': r.get('verification')}, ensure_ascii=False), 'v20/v21', 'n/a', 'auto'))
                    out['added'] += 1
                    out['synthetic'] += int(synthetic)
                db.audit('legacy_migration_batch', details={'rows': len(rows)}, c=c)
            done += len(rows)
            if progress:
                progress({'stage': 'legacy', 'done': done, 'total': total})
    return out
