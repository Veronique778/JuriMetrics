"""JuriMetrics V24 — ЧИТАЮЧИЙ (read-only) аудит локальної бази corpus_v22.sqlite3 без завантаження у пам'ять.

База відкривається URI ``mode=ro`` (запис фізично неможливий); запити — агрегатні, великі BLOB/текст не читаються,
крім вибірки для оцінки якості (довжина тексту обчислюється в SQL). Результат: JSON + Markdown у папці --out.
Опційно ``--export-verified N``: експорт до N справ у JSONL — лише офіційні метадані + офіційний текст, що пройшов перевірку
прив'язки; без імен сторін/адрес (персональні дані маскуються), для інтеграційних тестів НА ЦЬОМУ КОМП'ЮТЕРІ (не для публікації).

Запуск:  python scripts/audit_corpus_readonly.py [--db ШЛЯХ] [--out ПАПКА] [--export-verified 200]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
import time
from pathlib import Path


def default_db() -> Path:
    base = os.environ.get('LOCALAPPDATA') or str(Path.home() / '.local' / 'share')
    return Path(base) / 'JuriMetricsDesktop' / 'corpus_v22.sqlite3'


def connect_ro(db: Path) -> sqlite3.Connection:
    con = sqlite3.connect(f'file:{db.as_posix()}?mode=ro', uri=True, timeout=30)
    con.execute('PRAGMA query_only=ON')
    con.execute('PRAGMA cache_size=-65536')
    return con


def q1(con, sql, args=()):
    r = con.execute(sql, args).fetchone()
    return r[0] if r else None


def qd(con, sql, args=(), limit=None):
    cur = con.execute(sql, args)
    rows = cur.fetchmany(limit) if limit else cur.fetchall()
    return {str(a): b for a, b in rows}


def tables(con):
    return {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type IN ('table','view')")}


def audit(db: Path, log=print) -> dict:
    t0 = time.time()
    con = connect_ro(db)
    T = tables(con)
    out: dict = {'db': str(db), 'size_bytes': db.stat().st_size, 'started': time.strftime('%Y-%m-%dT%H:%M:%S'), 'mode': 'read-only',
                 'tables': {}, 'limits': []}
    log('Таблиці й кількості рядків…')
    for t in sorted(T):
        if t.startswith(('sqlite_',)) or '_fts_' in t or t.endswith(('_data', '_idx', '_docsize', '_config', '_content')):
            continue
        try:
            out['tables'][t] = q1(con, f'SELECT COUNT(*) FROM "{t}"')
        except sqlite3.DatabaseError as e:
            out['tables'][t] = f'помилка: {e}'
    if 'decisions' not in T:
        out['limits'].append('таблиці decisions немає — це не база корпусу v22')
        return out
    log('Рішення…')
    shared = 'owner_id IS NULL'
    out['decisions_total'] = q1(con, 'SELECT COUNT(*) FROM decisions')
    out['decisions_shared'] = q1(con, f'SELECT COUNT(*) FROM decisions WHERE {shared}')
    out['by_data_level'] = qd(con, 'SELECT data_level, COUNT(*) FROM decisions GROUP BY 1')
    out['by_text_level'] = qd(con, 'SELECT text_level, COUNT(*) FROM decisions GROUP BY 1')
    out['by_verification'] = qd(con, 'SELECT verification, COUNT(*) FROM decisions GROUP BY 1')
    out['synthetic_count'] = q1(con, "SELECT COUNT(*) FROM decisions WHERE data_level='synthetic' OR text_level LIKE '%synthetic%'") or 0
    if 'source_documents' in T:
        out['synthetic_source_docs'] = q1(con, "SELECT COUNT(*) FROM source_documents WHERE kind='synthetic_text'") or 0
    out['with_text'] = q1(con, 'SELECT COUNT(*) FROM decisions WHERE has_text=1')
    out['official_with_text'] = q1(con, "SELECT COUNT(*) FROM decisions WHERE data_level='official_metadata' AND has_text=1 AND text_level='official_text'")
    out['unique_cases'] = q1(con, "SELECT COUNT(DISTINCT cause_num) FROM decisions WHERE cause_num IS NOT NULL AND cause_num<>''")
    out['duplicates_doc_id'] = q1(con, 'SELECT COUNT(*) FROM (SELECT doc_id FROM decisions GROUP BY doc_id HAVING COUNT(*)>1)')
    out['duplicate_text_sha'] = q1(con, "SELECT COUNT(*) FROM (SELECT text_sha256 FROM decisions WHERE text_sha256 IS NOT NULL AND text_sha256<>'' "
                                        "GROUP BY text_sha256 HAVING COUNT(*)>1)")
    out['by_year'] = qd(con, "SELECT substr(adjudication_date,1,4) y, COUNT(*) FROM decisions WHERE adjudication_date IS NOT NULL GROUP BY y ORDER BY y")
    out['no_date'] = q1(con, "SELECT COUNT(*) FROM decisions WHERE adjudication_date IS NULL OR adjudication_date=''")
    out['by_category'] = qd(con, "SELECT COALESCE(category,'(не визначено)'), COUNT(*) FROM decisions GROUP BY 1 ORDER BY 2 DESC")
    out['top_category_codes'] = qd(con, "SELECT COALESCE(category_code,'?'), COUNT(*) c FROM decisions WHERE has_text=1 GROUP BY 1 ORDER BY c DESC", limit=40)
    out['by_instance'] = qd(con, "SELECT COALESCE(instance,'(?)'), COUNT(*) FROM decisions GROUP BY 1")
    out['top_courts'] = qd(con, "SELECT COALESCE(court_code,'?'), COUNT(*) c FROM decisions GROUP BY 1 ORDER BY c DESC", limit=20)
    out['pipeline_state'] = qd(con, 'SELECT pipeline_state, COUNT(*) FROM decisions GROUP BY 1')
    log('Текст, посилання, норми…')
    if 'text_link_checks' in T:
        out['text_link_checks'] = qd(con, 'SELECT COALESCE(status,"?"), COUNT(*) FROM text_link_checks GROUP BY 1')
    out['text_len'] = {'avg': q1(con, 'SELECT AVG(text_len) FROM decisions WHERE has_text=1'),
                       'min': q1(con, 'SELECT MIN(text_len) FROM decisions WHERE has_text=1 AND text_len>0'),
                       'max': q1(con, 'SELECT MAX(text_len) FROM decisions WHERE has_text=1'),
                       'under_300': q1(con, 'SELECT COUNT(*) FROM decisions WHERE has_text=1 AND text_len<300')}
    if 'decision_norms' in T:
        out['decisions_with_norms'] = q1(con, 'SELECT COUNT(DISTINCT decision_id) FROM decision_norms')
        out['norm_links'] = q1(con, 'SELECT COUNT(*) FROM decision_norms')
        out['top_norms'] = qd(con, "SELECT n.code||' ст.'||n.article, COUNT(*) c FROM decision_norms dn JOIN legal_norms n ON n.id=dn.norm_id "
                                   "GROUP BY 1 ORDER BY c DESC", limit=25)
    if 'outcomes' in T:
        out['outcomes_known'] = q1(con, "SELECT COUNT(*) FROM outcomes WHERE code IS NOT NULL AND code NOT IN ('','unknown')")
    if 'legal_norms' in T:
        out['articles_in_legal_base'] = q1(con, 'SELECT COUNT(*) FROM legal_norms')
    # придатність до навчання (критерій V23/V24: офіційні метадані + офіційний текст + відомі категорія)
    # V24.1: придатність = текст пройшов перевірку походження конкретного source_document (legal24.provenance) + є офіційна
    # категорія справи ЄДРСР (мітка JM-Neural). Для JM-FactLaw додатково потрібна стаття з резолютивної частини — рахує тренер.
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from jurimetrics_ai.legal24.provenance import where_clause

        class _W:
            def rows(self, sql, args=()):
                return [{'name': r[0]} for r in con.execute(sql, args).fetchall()]
        w = where_clause(_W())
        out['training_suitable'] = q1(con, f"SELECT COUNT(DISTINCT d.id) FROM source_documents s JOIN decisions d ON d.id=s.decision_id "
                                           f"WHERE {w} AND d.category_code IS NOT NULL AND d.category_code != ''")
        out['training_suitable_rule'] = 'legal24.provenance (6 умов) + офіційна category_code'
    except Exception as e:  # noqa: BLE001
        out['training_suitable'] = None
        out['limits'].append(f'придатність до навчання не обчислено: {e}')
    log('Індекс повнотекстового пошуку…')
    if 'decisions_fts' in T:
        try:
            out['fts_docs'] = q1(con, 'SELECT COUNT(*) FROM decisions_fts_docsize')
        except sqlite3.DatabaseError:
            out['fts_docs'] = None
        out['fts_vs_text_gap'] = (out['with_text'] or 0) - (out['fts_docs'] or 0)
    else:
        out['limits'].append('таблиці decisions_fts немає: повнотекстовий пошук недоступний')
    out['integrity_quick'] = con.execute('PRAGMA quick_check').fetchone()[0]
    out['elapsed_s'] = round(time.time() - t0, 1)
    con.close()
    return out


_PII = [(re.compile(r'\b\d{10}\b'), '[ІПН]'), (re.compile(r'(?:\+?\s?38)?[\s-]?\(?0[\s-]?\d{2}\)?[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}'), '[ТЕЛ]'),
        (re.compile(r'[\w.+-]+@[\w-]+\.[\w.-]+'), '[EMAIL]'),
        (re.compile(r'\b[А-ЯІЇЄҐ][а-яіїєґ\']+\s+[А-ЯІЇЄҐ]\.\s?[А-ЯІЇЄҐ]\.'), '[ОСОБА]'),
        (re.compile(r'\b[А-ЯІЇЄҐ][а-яіїєґ\']+\s+[А-ЯІЇЄҐ][а-яіїєґ\']+\s+[А-ЯІЇЄҐ][а-яіїєґ\']+(?:вич|вна|ович|івна|ївна|євич|євна)\b'), '[ОСОБА]'),
        (re.compile(r'\b[А-ЯІЇЄҐ]{2}\s?\d{6}\b'), '[ПАСПОРТ]')]


def mask(text: str) -> str:
    for rx, rep in _PII:
        text = rx.sub(rep, text)
    return text


def export_verified(db: Path, path: Path, n: int, log=print) -> dict:
    """До n справ: офіційні метадані + офіційний текст (дозволено публічним законодавством: відкриті дані ЄДРСР), PII маскується."""
    con = connect_ro(db)
    con.row_factory = sqlite3.Row
    link = "AND NOT EXISTS (SELECT 1 FROM text_link_checks l WHERE l.decision_id=d.id AND l.status NOT IN ('ok','confirmed','verified'))" \
        if 'text_link_checks' in tables(con) else ''
    rows = con.execute(
        f"""SELECT d.id, d.doc_id, d.cause_num, d.court_code, d.category, d.instance, d.adjudication_date, d.judgment_code,
                   (SELECT s.text FROM source_documents s WHERE s.decision_id=d.id AND s.kind='full_text' LIMIT 1) AS text
            FROM decisions d WHERE d.data_level='official_metadata' AND d.text_level='official_text' AND d.has_text=1 AND d.owner_id IS NULL
              AND d.category IS NOT NULL AND d.text_len>=300 {link}
            ORDER BY (d.id*2654435761)%1000003 LIMIT ?""", (int(n),)).fetchall()
    path.parent.mkdir(parents=True, exist_ok=True)
    k = 0
    with path.open('w', encoding='utf-8') as f:
        for r in rows:
            if not r['text']:
                continue
            f.write(json.dumps({'doc_id': r['doc_id'], 'court_code': r['court_code'], 'category': r['category'], 'instance': r['instance'],
                                'date': r['adjudication_date'], 'judgment_code': r['judgment_code'], 'text_masked': mask(r['text'])[:20000],
                                'provenance': 'official EDRSR open data / reyestr.court.gov.ua', 'pii_masked': True},
                               ensure_ascii=False) + '\n')
            k += 1
    con.close()
    return {'exported': k, 'requested': n, 'path': str(path), 'note': 'Вибірка псевдовипадкова, детермінована; лише для локальних тестів.'}


def to_markdown(a: dict) -> str:
    L = ['# Аудит локальної бази (read-only)', '', f'Файл: `{a["db"]}` · {a["size_bytes"]/1e9:.2f} ГБ · режим: **{a["mode"]}**', '']
    if a.get('limits'):
        L += ['## Обмеження', *[f'- {x}' for x in a['limits']], '']
    keys = ['decisions_total', 'decisions_shared', 'unique_cases', 'with_text', 'official_with_text', 'training_suitable', 'synthetic_count',
            'duplicates_doc_id', 'duplicate_text_sha', 'no_date', 'decisions_with_norms', 'norm_links', 'outcomes_known', 'articles_in_legal_base',
            'fts_docs', 'fts_vs_text_gap', 'integrity_quick', 'elapsed_s']
    L += ['## Підсумок', '| Показник | Значення |', '|---|---|', *[f'| {k} | {a.get(k, "Немає даних")} |' for k in keys], '']
    for k in ('by_data_level', 'by_text_level', 'by_verification', 'by_category', 'by_instance', 'pipeline_state', 'text_link_checks', 'by_year',
              'top_courts', 'top_norms', 'text_len', 'tables'):
        if k in a:
            L += [f'## {k}', '```', json.dumps(a[k], ensure_ascii=False, indent=1), '```', '']
    if a.get('synthetic_count'):
        L += ['> ⚠ **У базі є синтетичні записи.** Вони не використовуються у production (джерельний фільтр), але їх слід видалити '
              'через «Якість бази даних» після резервної копії.', '']
    return '\n'.join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--db', type=Path, default=default_db())
    ap.add_argument('--out', type=Path, default=Path('audit_out'))
    ap.add_argument('--export-verified', type=int, default=0, metavar='N')
    a = ap.parse_args(argv)
    if not a.db.is_file():
        print(f'База не знайдена: {a.db}\nВкажіть --db "...\\corpus_v22.sqlite3".', file=sys.stderr)
        return 2
    a.out.mkdir(parents=True, exist_ok=True)
    res = audit(a.db)
    if a.export_verified:
        res['export'] = export_verified(a.db, a.out / 'verified_cases_sample.jsonl', a.export_verified)
    (a.out / 'corpus_audit.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    (a.out / 'corpus_audit.md').write_text(to_markdown(res), encoding='utf-8')
    print(f'Готово: {a.out / "corpus_audit.md"}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
