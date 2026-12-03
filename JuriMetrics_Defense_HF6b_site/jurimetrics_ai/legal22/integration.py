"""JuriMetrics 22.1 — інтеграційна перевірка на СПРАВЖНЬОМУ офіційному архіві ЄДРСР (§9 ТЗ, 15 кроків).

Кожен крок отримує статус PASS / FAIL / SKIP і ФАКТИЧНЕ значення. Поля записів звіряються з первинними рядками самого
архіву (повторне потокове читання documents.csv), а не з очікуваннями програми. Синтетичні архіви (файл-маркер
SYNTHETIC_TEST_DATA.txt) позначаються в звіті й не можуть дати PASS кроку «≥ 1000 реальних записів».

Запуск:  py -3.13 scripts/real_data_integration_v22_1.py --zip edrsr_data_2026.zip [--kind admin_offence] [--texts тека]
Мережа не використовується, якщо не передано --download (лише офіційні хости, за явною дією користувача).
"""
from __future__ import annotations

import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path

from .opendata import OFFICIAL_FIELDS, Source, _iter_csv, inspect_source, parse_date

ACCEPTANCE_QUERY = (
    "Водій підтвердив, що добровільно відмовився від проходження огляду на стан алкогольного сп'яніння. Відеозапис із нагрудної "
    "камери поліцейського фіксує відмову. Водій не заперечує факту відмови. Поліцейські склали протокол за ч. 1 ст. 130 КУпАП. "
    "Знайди судові справи з подібними фактичними обставинами, порівняй доказову ситуацію та визнач, які результати справ "
    "підтверджуються даними реєстру")
STEP_NAMES = ['Отримання архіву (локальна копія або завантаження)', 'Перевірка структури архіву', 'Імпорт метаданих',
              'Кількість імпортованих записів', 'Відкриття 20 випадкових записів', 'Звірка полів із первинними рядками архіву',
              'Побудова індексу', 'Пошук за номером (ID) рішення', 'Пошук за судом', 'Пошук за категорією (видом судочинства)',
              'Пошук за статтею (ч. 1 ст. 130 КУпАП)', 'Пошук за фактами серед рішень із повним текстом',
              'Перевірка офіційних посилань', 'Експорт в Excel', 'Повторний імпорт без дублікатів']


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


class Steps:
    def __init__(self):
        self.items = []

    def add(self, n: int, status: str, actual, note: str = ''):
        self.items.append({'n': n, 'name': STEP_NAMES[n - 1], 'status': status, 'actual': actual, 'note': note,
                           'at': time.strftime('%Y-%m-%dT%H:%M:%S')})
        return status == 'PASS'


def _scan_documents(path: Path, ids: set, court_code: str, kind_codes: set, row_filter) -> dict:
    """Повторне потокове читання documents.csv: первинні рядки вибраних ID і контрольні лічильники для звірки."""
    out = {'rows': {}, 'court_n': 0, 'kind_n': 0, 'total_pass_filter': 0}
    with Source(path) as src:
        for m in src.members:
            if not m.lower().endswith(('documents.csv', '.tsv')) or 'documents' not in m.lower():
                continue
            for _no, _raw, rec in _iter_csv(src, m):
                if row_filter is not None and not row_filter(rec):
                    continue
                out['total_pass_filter'] += 1
                did = (rec.get('doc_id') or '').strip()
                if did in ids:
                    out['rows'][did] = rec
                if court_code and (rec.get('court_code') or '').strip() == court_code:
                    out['court_n'] += 1
                if kind_codes and (rec.get('justice_kind') or '').strip() in kind_codes:
                    out['kind_n'] += 1
    return out


def run(zip_path=None, work_dir=None, *, download_key: str = '', kind: str = '', years=None, texts_dir=None, seed: int = 22,
        progress=None) -> dict:
    from .connector import download, import_official, resolve_filters
    from .corpus import LegalCorpus22
    from .diagnostics import rebuild_index
    from .export import REQUIRED_SHEETS
    from .opendata import make_row_filter, review_url
    t0 = time.perf_counter()
    work = Path(work_dir or Path.cwd() / 'jm_integration_v22_1')
    work.mkdir(parents=True, exist_ok=True)
    S = Steps()
    rep = {'version': '22.1.0', 'started_at': time.strftime('%Y-%m-%dT%H:%M:%S'), 'work_dir': str(work), 'steps': S.items}
    # 1
    path = Path(zip_path) if zip_path else None
    if download_key:
        d = download(download_key, work / 'downloads', progress=progress)
        if not d.get('ok'):
            S.add(1, 'FAIL', d.get('error'))
            return _finish(rep, t0)
        path = Path(d['path'])
        rep['source_url'] = d['url']
    if not path or not path.is_file():
        S.add(1, 'FAIL', f'файл не знайдено: {path}')
        return _finish(rep, t0)
    rep['archive'] = {'path': str(path), 'size': path.stat().st_size, 'sha256': _sha(path)}
    S.add(1, 'PASS', f'{path.name}: {path.stat().st_size:,} байт, SHA-256 {rep["archive"]["sha256"][:16]}…'.replace(',', ' '))
    # 2
    st = inspect_source(path)
    dicts = sorted(m['kind'][5:] for m in st['members'] if m['kind'].startswith('dict:'))
    rep['structure'] = {'official_format': st['official_format'], 'members': [(m['member'], m['kind'], m['size']) for m in st['members']],
                        'dictionaries': dicts, 'texts': st['texts'], 'synthetic_marker': st['synthetic'], 'warnings': st['warnings'],
                        'documents_header': next((m['header'] for m in st['members'] if m['kind'] == 'documents'), [])}
    rep['synthetic_archive'] = bool(st['synthetic'])
    ok2 = st['official_format'] and len(dicts) == 6
    S.add(2, 'PASS' if ok2 else 'FAIL', f'офіційний формат: {st["official_format"]}; довідники: {", ".join(dicts) or "—"}; '
                                         f'файлів текстів: {st["texts"]}' + ('; СИНТЕТИЧНИЙ МАРКЕР' if st['synthetic'] else ''),
          '; '.join(st['warnings']))
    # 3
    corpus = LegalCorpus22(work / 'profile')
    filters = {}
    if kind:
        filters['justice_kind_keys'] = [kind]
    if years:
        filters['years'] = [str(y) for y in years]
    try:
        filters = resolve_filters(path, filters) if filters else {}
    except ValueError as exc:
        S.add(3, 'FAIL', str(exc))
        return _finish(rep, t0)
    imp = import_official(corpus, path, filters=filters or None, source_url=rep.get('source_url', ''), progress=progress,
                          keep_raw=True)
    rep['import'] = {k: imp.get(k) for k in ('ok', 'status', 'counts', 'dictionaries', 'full_texts', 'distribution', 'error', 'disk')}
    if not imp.get('ok'):
        S.add(3, 'FAIL', imp.get('error') or imp.get('status'))
        return _finish(rep, t0)
    c = imp['counts']
    S.add(3, 'PASS' if c['added'] > 0 else 'FAIL', f'прочитано {c["read"]}, додано {c["added"]}, оновлено {c["updated"]}, без змін '
                                                   f'{c["unchanged_duplicates"]}, відфільтровано {c["skipped_by_filter"]}, помилки '
                                                   f'{c["errors"]}, попередження {c["warnings"]}')
    # 4
    db = corpus.db
    real = int(db.scalar("SELECT count(*) FROM decisions WHERE data_level='official_metadata'") or 0)
    total = int(db.scalar('SELECT count(*) FROM decisions') or 0)
    with_text = int(db.scalar('SELECT count(*) FROM decisions WHERE has_text=1') or 0)
    rep['counts'] = {'total': total, 'official_metadata': real, 'with_full_text': with_text,
                     'by_justice_kind': imp['distribution']['justice_kinds'], 'by_year': imp['distribution']['years']}
    S.add(4, 'PASS' if real >= 1000 else 'FAIL', f'усього {total}; офіційних метаданих {real}; з повним текстом {with_text}',
          'вимога ТЗ: ≥ 1000 реальних записів метаданих' + ('; архів СИНТЕТИЧНИЙ — реальних записів 0' if st['synthetic'] else ''))
    # 5
    rng = random.Random(seed)
    all_ids = [r['id'] for r in db.rows('SELECT id FROM decisions')]
    pick = rng.sample(all_ids, min(20, len(all_ids)))
    recs = db.rows(f'SELECT d.*, c.name AS court_name FROM decisions d LEFT JOIN courts c ON c.id=d.court_id WHERE d.id IN '
                   f'({",".join("?" * len(pick))})', pick)
    opened = [r for r in recs if r['doc_id'] and r['court_code'] and r['adjudication_date']]
    rep['sample_records'] = [{k: r[k] for k in ('doc_id', 'cause_num', 'court_name', 'adjudication_date', 'category_code',
                                                'justice_kind_code', 'doc_url', 'reg_status')} for r in recs]
    S.add(5, 'PASS' if len(opened) == len(pick) == min(20, len(all_ids)) else 'FAIL',
          f'відкрито {len(recs)} записів; з ID, судом і датою: {len(opened)}')
    # 6 + контрольні лічильники для кроків 9–10
    top_court = db.rows('SELECT court_code, court_id, count(*) n FROM decisions GROUP BY 1, 2 ORDER BY 3 DESC LIMIT 1')
    court_code = top_court[0]['court_code'] if top_court else ''
    kind_codes = set(filters.get('justice_kinds') or [])
    if not kind_codes:
        kc = db.rows('SELECT justice_kind_code k, count(*) n FROM decisions GROUP BY 1 ORDER BY 2 DESC LIMIT 1')
        kind_codes = {kc[0]['k']} if kc and kc[0]['k'] else set()
    scan = _scan_documents(path, {r['doc_id'] for r in recs}, court_code, kind_codes, make_row_filter(filters or None))
    mismatches = []
    for r in recs:
        src = scan['rows'].get(r['doc_id'])
        if src is None:
            mismatches.append(f'{r["doc_id"]}: рядок не знайдено в архіві')
            continue
        pairs = {'court_code': r['court_code'], 'judgment_code': r['judgment_code'], 'justice_kind': r['justice_kind_code'],
                 'category_code': r['category_code'], 'cause_num': r['cause_num'], 'judge': r['judge'], 'doc_url': r['doc_url']}
        for f, v in pairs.items():
            if (src.get(f) or '').strip() != (v or ''):
                mismatches.append(f'{r["doc_id"]}.{f}: архів «{src.get(f)}» ≠ база «{v}»')
        d, _p = parse_date((src.get('adjudication_date') or '').strip())
        if d != r['adjudication_date']:
            mismatches.append(f'{r["doc_id"]}.adjudication_date: архів «{src.get("adjudication_date")}» ≠ база «{r["adjudication_date"]}»')
        stv = (src.get('status') or '').strip()
        exp = 'removed' if stv == '0' else ('active' if stv == '1' else None)
        if exp != r['reg_status']:
            mismatches.append(f'{r["doc_id"]}.status: архів «{stv}» ≠ база «{r["reg_status"]}»')
    rep['field_check'] = {'fields': [f for f in OFFICIAL_FIELDS if f not in ('receipt_date', 'date_publ')], 'mismatches': mismatches[:50]}
    S.add(6, 'PASS' if not mismatches and recs else 'FAIL', f'перевірено {len(recs)} записів × 10 полів; розбіжностей: {len(mismatches)}',
          '; '.join(mismatches[:5]))
    # 7
    if texts_dir:
        att = corpus.attach_texts(texts_dir)
        rep['texts_attached'] = att
    ri = rebuild_index(corpus)
    rep['index'] = {k: ri[k] for k in ('processed_total', 'fts_rows', 'fts_consistent')} | {'category_map': ri['category_map']}
    S.add(7, 'PASS' if ri['fts_consistent'] else 'FAIL', f'оброблено текстів: {ri["processed_total"]}; документів у FTS: {ri["fts_rows"]}; '
                                                        f'зіставлень «норма → категорія»: {ri["category_map"]["mappings"]}',
          'архів без повних текстів — FTS містить лише додані тексти' if not ri['processed_total'] else '')
    # 8
    probe = recs[0]['doc_id'] if recs else ''
    got = db.rows('SELECT id FROM decisions WHERE doc_id=?', (probe,))
    S.add(8, 'PASS' if len(got) == 1 else 'FAIL', f'ID {probe}: знайдено {len(got)}')
    # 9
    n_court = int(db.scalar('SELECT count(*) FROM decisions WHERE court_code=?', (court_code,)) or 0)
    S.add(9, 'PASS' if n_court == scan['court_n'] and n_court > 0 else 'FAIL',
          f'суд {court_code}: у базі {n_court}, у первинних рядках архіву (з урахуванням фільтра) {scan["court_n"]}')
    # 10
    n_kind = int(db.scalar(f'SELECT count(*) FROM decisions WHERE justice_kind_code IN ({",".join("?" * len(kind_codes))})',
                           list(kind_codes)) or 0) if kind_codes else 0
    cat = db.rows(f'SELECT category, count(*) n FROM decisions WHERE justice_kind_code IN ({",".join("?" * len(kind_codes))}) '
                  f'GROUP BY 1', list(kind_codes)) if kind_codes else []
    S.add(10, 'PASS' if n_kind == scan['kind_n'] and n_kind > 0 and all(r['category'] for r in cat) else 'FAIL',
          f'вид судочинства {sorted(kind_codes)}: у базі {n_kind}, в архіві {scan["kind_n"]}; модулі: '
          + ', '.join(f'{r["category"]} — {r["n"]}' for r in cat))
    # 11
    a = corpus.analyst.ask('Статистика результатів за ч. 1 ст. 130 КУпАП', owner_id=1)
    nm = a['funnel']['norm']
    expect = int(db.scalar(f"SELECT count(*) FROM decisions WHERE has_text=0 AND category='admin_offence' AND data_level IN "
                           f"('official_metadata','manual','legacy') AND coalesce(reg_status,'active')!='removed' AND category_code IN "
                           f"({','.join('?' * len(nm.get('category_codes') or []))})", nm.get('category_codes') or []) or 0) \
        if nm.get('category_codes') else 0
    rep['article_search'] = {'funnel': a['funnel']['stages'], 'category_map': nm.get('category_map')}
    if not nm.get('category_codes') and not nm.get('text_primary'):
        S.add(11, 'FAIL', 'у довіднику категорій архіву не знайдено категорії, що відповідає ст. 130 КУпАП, і текстів із цією нормою немає',
              'перевірте назви категорій у cause_categories.csv (звіт: category_map)')
    else:
        S.add(11, 'PASS' if nm['metadata_by_category'] == expect and (nm['metadata_by_category'] + nm['text_primary']) > 0 else 'FAIL',
              f'за категорією ЄДРСР (без тексту): {nm["metadata_by_category"]} (контроль SQL: {expect}); за текстом: {nm["text_primary"]}; '
              f'категорії: ' + '; '.join(f'{m["category_code"]} «{(m["category_name"] or "")[:60]}»' for m in nm.get('category_map') or []))
    # 12
    if ri['processed_total']:
        a2 = corpus.analyst.ask(ACCEPTANCE_QUERY, owner_id=1)
        rep['acceptance_query'] = {'funnel': a2['funnel']['stages'], 'n_exact': a2['tiers']['n_exact'],
                                   'n_potential': a2['tiers']['n_potential'], 'n_incompatible': a2['tiers']['n_incompatible'],
                                   'stats': a2['research_stats'], 'diagnosis': a2['funnel']['diagnosis']}
        n_norm_text = a2['funnel']['norm'].get('text_primary', 0)
        found = a2['tiers']['n_exact'] + a2['tiers']['n_potential'] + a2['tiers']['n_incompatible']
        # рішення з текстом і потрібною нормою є → пошук зобов'язаний їх показати (жодної прихованої порожньої видачі)
        S.add(12, 'PASS' if (n_norm_text == 0 or found > 0) else 'FAIL',
              f'рішень із текстом і ч. 1 ст. 130 КУпАП: {n_norm_text}; точні збіги {a2["tiers"]["n_exact"]}, потенційні '
              f'{a2["tiers"]["n_potential"]}, несумісні {a2["tiers"]["n_incompatible"]}', '; '.join(a2['funnel']['diagnosis']))
    else:
        S.add(12, 'SKIP', 'повних текстів немає (архів містить лише метадані; --texts не передано)',
              'крок не підміняється синтетичними документами')
    # 13
    bad, empty_doc_url = [], 0
    from urllib.parse import urlsplit
    for r in recs:
        u = (r['doc_url'] or '').strip()
        ru = review_url(r['doc_id'], r['data_level'])
        if r['data_level'] == 'synthetic':
            if ru:
                bad.append(f'{r["doc_id"]}: синтетичний запис отримав посилання на реальний реєстр')
            continue
        if not ru or r['doc_id'] not in ru:
            bad.append(f'{r["doc_id"]}: посилання на сторінку рішення в ЄДРСР не сформовано')
        if not u:
            empty_doc_url += 1
            continue
        parts = urlsplit(u)
        if parts.scheme not in ('http', 'https') or not (parts.hostname or '').endswith('court.gov.ua'):
            bad.append(f'{r["doc_id"]}: doc_url «{u[:80]}» не є посиланням офіційного сервера')
    hosts = Counter((urlsplit(r['doc_url']).hostname or '—') if r['doc_url'] else 'порожньо' for r in recs)
    S.add(13, 'PASS' if not bad and recs else 'FAIL', f'перевірено {len(recs)} записів (без мережі); хости doc_url: '
                                                      + ', '.join(f'{k} — {v}' for k, v in hosts.items()) +
          f'; без doc_url: {empty_doc_url}', '; '.join(bad[:5]))
    # 14
    ids = [r['id'] for r in recs] + [r['id'] for r in db.rows("SELECT id FROM decisions WHERE category='admin_offence' LIMIT 5000")]
    ids = list(dict.fromkeys(ids))
    xr = corpus.export(ids, work / 'integration_export.xlsx', meta={'Перевірка': 'інтеграційна v22.1'})
    if xr.get('error'):
        S.add(14, 'FAIL', xr['error'])
    else:
        from openpyxl import load_workbook
        wb = load_workbook(xr['path'], read_only=True)
        ok14 = wb.sheetnames[:8] == REQUIRED_SHEETS and xr['rows']['Decisions'] == len(ids)
        S.add(14, 'PASS' if ok14 else 'FAIL', f'{xr["path"]}: листи {", ".join(wb.sheetnames[:8])}; рядків Decisions {xr["rows"]["Decisions"]}')
        wb.close()
    # 15
    imp2 = import_official(corpus, path, filters=filters or None, keep_raw=True)
    c2 = imp2.get('counts') or {}
    total2 = int(db.scalar('SELECT count(*) FROM decisions') or 0)
    S.add(15, 'PASS' if imp2.get('ok') and c2.get('added') == 0 and total2 == total else 'FAIL',
          f'повторно: додано {c2.get("added")}, оновлено {c2.get("updated")}, без змін {c2.get("unchanged_duplicates")}; рішень {total} → {total2}')
    return _finish(rep, t0)


def _finish(rep, t0) -> dict:
    rep['seconds'] = round(time.perf_counter() - t0, 1)
    st = Counter(s['status'] for s in rep['steps'])
    rep['summary'] = {'PASS': st.get('PASS', 0), 'FAIL': st.get('FAIL', 0), 'SKIP': st.get('SKIP', 0), 'executed': len(rep['steps']),
                      'of': len(STEP_NAMES)}
    return rep


def to_markdown(rep: dict) -> str:
    lines = [f'# JuriMetrics 22.1.0 — інтеграційна перевірка на офіційному архіві ЄДРСР', '',
             f'Запуск: {rep["started_at"]} · тривалість {rep.get("seconds")} с · робоча тека `{rep["work_dir"]}`']
    if rep.get('archive'):
        lines.append(f'Архів: `{rep["archive"]["path"]}` · {rep["archive"]["size"]:,} байт · SHA-256 `{rep["archive"]["sha256"]}`'.replace(',', ' '))
    if rep.get('synthetic_archive'):
        lines.append('')
        lines.append('**УВАГА: архів має маркер СИНТЕТИЧНИХ даних — це НЕ перевірка на реальних даних.**')
    s = rep.get('summary', {})
    lines += ['', f'**Підсумок:** PASS {s.get("PASS")} · FAIL {s.get("FAIL")} · SKIP {s.get("SKIP")} · виконано кроків {s.get("executed")} з {s.get("of")}',
              '', '| № | Крок | Статус | Фактичний результат | Примітка |', '|---|---|---|---|---|']
    for x in rep['steps']:
        lines.append(f'| {x["n"]} | {x["name"]} | **{x["status"]}** | {str(x["actual"]).replace("|", "/")} | {str(x["note"]).replace("|", "/")} |')
    if rep.get('counts'):
        lines += ['', '## Кількість записів', '```', json.dumps(rep['counts'], ensure_ascii=False, indent=1), '```']
    if rep.get('structure'):
        lines += ['', '## Фактична структура архіву', '```', json.dumps(rep['structure'], ensure_ascii=False, indent=1)[:6000], '```']
    return '\n'.join(lines) + '\n'
