"""JuriMetrics 22.1 — Official Court Data Connector (офіційні відкриті дані ЄДРСР).

Що встановлено з офіційних джерел (перевірено 02–03.11.2026, див. docs/v22/OFFICIAL_SOURCE_STRUCTURE_V22_1.md):
  * ДСА, сторінки відкритих даних: «ЄДРСР за 2026 рік» — https://dsa.court.gov.ua/dsa/inshe/oddata/7636/ ;
    «ЄДРСР за 2025 рік» — https://dsa.court.gov.ua/dsa/inshe/oddata/879/ . Кожна містить readme_<рік>.pdf і
    edrsr_data_<рік>.zip; посилання на файли мають вигляд …/storage/portal/open_data_files/91509/<id>/<хеш>.zip і
    ЗМІНЮЮТЬСЯ під час щоденного оновлення, тому програма щоразу визначає їх заново з паспорта набору
    (https://dsa.court.gov.ua/open_data_json.php?json=<id>), а не зберігає «вшитими».
  * data.gov.ua, набір https://data.gov.ua/dataset/16ab7f06-7414-405f-8354-0a492475272d (CC BY 4.0, щоденне оновлення).
    API CKAN порталу заборонене robots.txt — програма його не використовує; ресурси визначаються зі сторінки набору.
  * Структура архіву (readme ДСА): documents.csv (doc_id, court_code, judgment_code, justice_kind, category_code,
    cause_num, adjudication_date, receipt_date, judge, doc_url, status, date_publ) + довідники cause_categories.csv,
    courts.csv, instances.csv, judgment_forms.csv, justice_kinds.csv, regions.csv; табуляція, рядки в лапках, UTF-8.
    ПОВНИХ ТЕКСТІВ РІШЕНЬ АРХІВ НЕ МІСТИТЬ — лише метадані та посилання doc_url на файл тексту (HTML / RTF) на сервері
    відкритих даних. Програма ніколи не видає метадані за повні тексти.
  * https://reyestr.court.gov.ua/ — вебінтерфейс із захистом від автоматизованого доступу. Програма лише відкриває його в
    браузері для ручного перегляду; жодних автоматизованих запитів, обходу CAPTCHA чи масового скрапінгу.

Мережа використовується ЛИШЕ за явною дією користувача (кнопки сторінки «Джерела та база даних» або CLI).
Умови використання ДСА вимагають посилання на джерело з гіперпосиланням — воно зберігається в походженні кожного імпорту.
"""
from __future__ import annotations

import http.client
import json
import re
import shutil
import time
import urllib.error
import urllib.request
from collections import Counter
from html import unescape
from pathlib import Path

from .fetch import USER_AGENT, check_url, download_archive
from .schema import now

OFFICIAL_SOURCES = [
    {'key': 'dsa_2026', 'year': 2026, 'title': 'ЄДРСР за 2026 рік — відкриті дані ДСА',
     'page': 'https://dsa.court.gov.ua/dsa/inshe/oddata/7636/', 'passport': 'https://dsa.court.gov.ua/open_data_json.php?json=7636',
     'automated': True},
    {'key': 'dsa_2025', 'year': 2025, 'title': 'ЄДРСР за 2025 рік — відкриті дані ДСА',
     'page': 'https://dsa.court.gov.ua/dsa/inshe/oddata/879/', 'passport': 'https://dsa.court.gov.ua/open_data_json.php?json=879',
     'automated': True},
    {'key': 'datagov', 'year': None, 'title': 'ЄДРСР — набір на порталі data.gov.ua (CC BY 4.0)',
     'page': 'https://data.gov.ua/dataset/16ab7f06-7414-405f-8354-0a492475272d', 'passport': '', 'automated': True},
    {'key': 'reyestr', 'year': None, 'title': 'Вебінтерфейс ЄДРСР (лише ручний перегляд у браузері)',
     'page': 'https://reyestr.court.gov.ua/', 'passport': '', 'automated': False,
     'note': 'Захищений від автоматизованого доступу. Програма не надсилає йому запитів; відкрийте в браузері й збережіть потрібні '
             'рішення вручну, потім додайте їх через «Імпортувати документи».'},
]
ATTRIBUTION = ('Джерело даних: Державна судова адміністрація України, відкриті дані «Єдиний державний реєстр судових рішень» '
               '(https://dsa.court.gov.ua/dsa/inshe/oddata/), data.gov.ua')
_RES_EXT = re.compile(r'\.(zip|pdf|csv|json)(?:$|\?)', re.I)
# documents.csv займає більшу частину бази; оцінка з вимірювань v22.0 (1 000 000 метаданих ≈ 859 МБ бази)
BYTES_PER_ROW_DB = 900


def source(key: str) -> dict:
    for s in OFFICIAL_SOURCES:
        if s['key'] == key:
            return dict(s)
    raise KeyError(key)


def _get(url: str, *, opener=None, timeout: int = 30, max_bytes: int = 4 * 1024 * 1024) -> tuple[bytes, str]:
    chk = check_url(url, purpose='archive')
    if not chk.ok:
        raise PermissionError(' '.join(chk.reasons))
    opener = opener or urllib.request.build_opener()
    with opener.open(urllib.request.Request(url, headers={'User-Agent': USER_AGENT}), timeout=timeout) as resp:
        ctype = (resp.headers.get('Content-Type') or '').lower()
        body = resp.read(max_bytes + 1)
    if len(body) > max_bytes:
        raise ValueError('відповідь сервера завелика для сторінки опису набору')
    return body, ctype


def parse_passport(data) -> dict:
    """Паспорт набору ДСА (JSON). Ресурси шукаються в усій структурі: пари «назва файлу → посилання»."""
    if isinstance(data, (bytes, str)):
        data = json.loads(data)
    res = []

    def walk(x, key=''):
        if isinstance(x, dict):
            for k, v in x.items():
                walk(v, str(k))
        elif isinstance(x, list):
            for v in x:
                walk(v, key)
        elif isinstance(x, str) and x.startswith(('http://', 'https://')) and _RES_EXT.search(x):
            name = key if _RES_EXT.search(key or '') else x.rsplit('/', 1)[-1]
            res.append({'name': name, 'url': x})
    walk(data)
    title = ''
    if isinstance(data, dict):
        for k in ('Заголовок', 'title', 'Назва'):
            if isinstance(data.get(k), str):
                title = data[k]
                break
    return {'title': title, 'resources': _classify(res), 'keys': sorted(data.keys()) if isinstance(data, dict) else []}


def parse_dataset_page(html: str, base: str = 'https://data.gov.ua') -> dict:
    """Сторінка набору data.gov.ua (HTML): посилання на ресурси …/resource/<id>/download/<файл>."""
    res = []
    for m in re.finditer(r'href="([^"]+/download/[^"]+)"', html or '', re.I):
        url = unescape(m.group(1))
        if url.startswith('/'):
            url = base.rstrip('/') + url
        if _RES_EXT.search(url):
            res.append({'name': url.rsplit('/', 1)[-1], 'url': url})
    t = re.search(r'<title>(.*?)</title>', html or '', re.I | re.S)
    return {'title': unescape(t.group(1)).strip() if t else '', 'resources': _classify(res), 'keys': []}


def _classify(res: list[dict]) -> list[dict]:
    out, seen = [], set()
    for r in res:
        if r['url'] in seen:
            continue
        seen.add(r['url'])
        n = r['name'].casefold()
        r['kind'] = 'archive' if n.endswith('.zip') else ('readme' if 'readme' in n or n.endswith('.pdf') else 'other')
        y = re.search(r'(20\d\d)', r['name'])
        r['year'] = int(y.group(1)) if y else None
        out.append(r)
    return out


def discover(key: str, *, opener=None) -> dict:
    """Визначити ПОТОЧНІ ресурси офіційного набору (посилання змінюються щодня). Мережевий запит — лише за дією користувача."""
    s = source(key)
    out = {'source': key, 'title': s['title'], 'page': s['page'], 'checked_at': now(), 'ok': False, 'resources': [],
           'automated': s['automated'], 'note': s.get('note', '')}
    if not s['automated']:
        out['error'] = s['note']
        return out
    try:
        if s['passport']:
            body, _ct = _get(s['passport'], opener=opener)
            info = parse_passport(body.decode('utf-8-sig', errors='replace'))
        else:
            body, _ct = _get(s['page'], opener=opener)
            info = parse_dataset_page(body.decode('utf-8', errors='replace'))
        out.update(ok=bool(info['resources']), resources=info['resources'], dataset_title=info['title'], keys=info['keys'])
        if not info['resources']:
            out['error'] = 'Опис набору отримано, але посилань на файли не знайдено — структура сторінки могла змінитися.'
    except PermissionError as exc:
        out['error'] = str(exc)
    except urllib.error.HTTPError as exc:
        out['error'] = f'Сервер відповів кодом {exc.code}. Повтори не виконуються; спробуйте пізніше або завантажте архів вручну.'
    except (urllib.error.URLError, OSError, ValueError, http.client.HTTPException) as exc:
        # фінальний аудит 2026-11-09 (D2): обрив chunked-відповіді (IncompleteRead) раніше виходив за межі discover()
        out['error'] = f'Джерело недоступне: {type(exc).__name__}: {exc}. Можна завантажити архів у браузері й імпортувати ZIP із комп’ютера.'
    return out


def resolve_filters(path, filters: dict | None) -> dict:
    """Фільтр інтерфейсу (ключі категорій-модулів, роки) → ОФІЦІЙНІ коди justice_kind цього архіву.

    Коди не «вшиваються» в програму: вони беруться з довідника justice_kinds.csv самого архіву за назвою виду судочинства."""
    from . import categories as cats
    from .opendata import Source, _iter_csv, _member_kind
    f = dict(filters or {})
    keys = f.pop('justice_kind_keys', None)
    if keys:
        codes = []
        with Source(Path(path)) as src:
            for m in src.members:
                if _member_kind(m) == 'dict:justice_kinds':
                    for _no, _raw, rec in _iter_csv(src, m):
                        code = (rec.get('justice_kind') or rec.get('code') or '').strip()
                        name = (rec.get('name') or '').strip()
                        if code and cats.from_justice_kind_name(name) in keys:
                            codes.append(code)
        if not codes:
            raise ValueError('У довіднику justice_kinds.csv архіву не знайдено вибраних видів судочинства — фільтр не застосовано, '
                             'імпорт не розпочато. Зніміть фільтр або перевірте архів.')
        f['justice_kinds'] = sorted(set(codes))
        f['justice_kind_keys'] = list(keys)
    return f


def disk_check(target_dir, *, archive_bytes: int = 0, expected_rows: int = 0) -> dict:
    try:
        du = shutil.disk_usage(str(target_dir))
    except OSError as exc:
        return {'ok': True, 'note': f'не вдалося перевірити диск: {exc}'}
    need = archive_bytes + expected_rows * BYTES_PER_ROW_DB
    return {'ok': du.free > need * 1.2, 'free_bytes': du.free, 'need_bytes': need,
            'note': f'вільно {du.free / 1e9:.1f} ГБ; орієнтовно потрібно {need / 1e9:.1f} ГБ (+20 % запасу)'}


def download(key_or_url: str, dest_dir, *, opener=None, progress=None, cancel=None) -> dict:
    """Завантажити поточний архів набору (з докачуванням). Повертає шлях і походження (URL, SHA-256, час)."""
    url = key_or_url
    if not key_or_url.startswith('http'):
        d = discover(key_or_url, opener=opener)
        arch = [r for r in d.get('resources', []) if r['kind'] == 'archive']
        if not arch:
            return {'ok': False, 'error': d.get('error') or 'архів у наборі не знайдено'}
        url = arch[0]['url']
    r = download_archive(url, dest_dir, opener=opener, progress=progress, cancel=cancel)
    if r.get('ok'):
        r['attribution'] = ATTRIBUTION
    return r


def import_official(corpus, path, *, filters: dict | None = None, source_url: str = '', owner_id=None, progress=None, cancel=None,
                    keep_raw: bool = True) -> dict:
    """Імпорт офіційного архіву (локальний файл) з перевіркою структури, фільтрами і докладним звітом."""
    from .diagnostics import _meta_set
    from .opendata import inspect_source
    p = Path(path)
    t0 = time.perf_counter()
    structure = inspect_source(p)
    report = {'file': str(p), 'structure': {'official_format': structure['official_format'], 'documents': structure['documents'],
                                           'dictionaries': structure['dictionaries'], 'texts_in_archive': structure['texts'],
                                           'warnings': structure['warnings'], 'synthetic_marker': structure['synthetic']},
              'filters': filters or {}, 'source_url': source_url}
    if not structure['documents'] and not structure['dictionaries']:
        report['ok'] = False
        report['error'] = 'У файлі не знайдено documents.csv або довідників офіційного формату — це не архів відкритих даних ЄДРСР.'
        return report
    doc_bytes = sum(m['size'] for m in structure['members'] if m['kind'] == 'documents')
    est_rows = doc_bytes // 180                  # ≈ 180 байт на рядок documents.csv (оцінка, не обіцянка)
    report['estimated_rows'] = est_rows
    report['disk'] = disk_check(Path(corpus.db.path).parent, expected_rows=0 if filters else est_rows)
    free = report['disk'].get('free_bytes')
    if free is not None and free < max(500 * 1024 ** 2, 0 if filters else report['disk']['need_bytes']):
        report['ok'] = False
        report['error'] = ('Недостатньо вільного місця на диску для безпечного імпорту: ' + report['disk']['note'] +
                           ('. Звільніть місце або увімкніть фільтр (вид судочинства / роки).' if not filters else ''))
        return report
    from .provenance import check_download_provenance
    attestation = check_download_provenance(p, source_url=source_url)
    report['source_verification'] = attestation
    if not attestation['verified']:
        report.setdefault('warnings', []).append('Походження не підтверджене: ' + attestation['reason'] +
                                                  '. Записи НЕ маркуються як офіційні метадані.')
    else:
        source_url = attestation['url']
        report['source_url'] = source_url
    before = int(corpus.db.scalar('SELECT count(*) FROM decisions') or 0)
    res = corpus.import_opendata(p, filters=filters, source_url=source_url, owner_id=owner_id, progress=progress, cancel=cancel,
                                 keep_raw=keep_raw)
    r = res.to_dict()
    after = int(corpus.db.scalar('SELECT count(*) FROM decisions') or 0)
    job = r['job_id']
    db = corpus.db
    report.update(ok=r['status'] == 'done', status=r['status'], job_id=job, data_level=r['data_level'],
                  counts={'read': r['rows_read'], 'added': r['inserted'], 'updated': r['updated'], 'unchanged_duplicates': r['duplicates'],
                          'skipped_by_filter': r['skipped_filter'], 'removed_in_registry': r['removed'], 'errors': r['errors'],
                          'warnings': r['warnings'], 'texts_attached': r['texts_attached'], 'decisions_before': before,
                          'decisions_after': after},
                  dictionaries=r['dictionaries'], notes=r['notes'], seconds=round(time.perf_counter() - t0, 1))
    report['full_texts'] = {
        'in_archive': structure['texts'],
        'statement': ('Архів містить ЛИШЕ метадані (без повних текстів рішень). Поле doc_url — посилання на файл тексту на сервері '
                      'відкритих даних; тексти можна додати окремо (ручний імпорт або «Завантажити тексти» для вибраних рішень).'
                      if not structure['texts'] else f'В архіві знайдено файлів текстів: {structure["texts"]}.')}
    report['distribution'] = {
        'justice_kinds': db.rows("SELECT coalesce(k.name, d.justice_kind_code, '—') AS name, count(*) AS n FROM decisions d "
                                 "LEFT JOIN dictionaries k ON k.kind='justice_kinds' AND k.code=d.justice_kind_code "
                                 'WHERE d.import_job_id=? GROUP BY 1 ORDER BY 2 DESC LIMIT 10', (job,)),
        'forms': db.rows("SELECT coalesce(k.name, d.judgment_code, '—') AS name, count(*) AS n FROM decisions d "
                         "LEFT JOIN dictionaries k ON k.kind='judgment_forms' AND k.code=d.judgment_code "
                         'WHERE d.import_job_id=? GROUP BY 1 ORDER BY 2 DESC LIMIT 10', (job,)),
        'years': db.rows("SELECT substr(adjudication_date,1,4) AS name, count(*) AS n FROM decisions WHERE import_job_id=? "
                         'GROUP BY 1 ORDER BY 1', (job,)),
        'courts_top': db.rows("SELECT coalesce(c.name, d.court_code, '—') AS name, count(*) AS n FROM decisions d LEFT JOIN courts c "
                              'ON c.id=d.court_id WHERE d.import_job_id=? GROUP BY 1 ORDER BY 2 DESC LIMIT 10', (job,)),
        'categories_top': db.rows("SELECT coalesce(k.name, d.category_code, '—') AS name, count(*) AS n FROM decisions d "
                                  "LEFT JOIN dictionaries k ON k.kind='cause_categories' AND k.code=d.category_code "
                                  'WHERE d.import_job_id=? GROUP BY 1 ORDER BY 2 DESC LIMIT 10', (job,)),
        'category_module': db.rows("SELECT coalesce(category, 'не визначено') AS name, count(*) AS n FROM decisions "
                                   'WHERE import_job_id=? GROUP BY 1 ORDER BY 2 DESC', (job,))}
    report['errors_sample'] = db.rows('SELECT severity, member, record_no, field, error FROM import_errors WHERE job_id=? '
                                      "ORDER BY CASE severity WHEN 'error' THEN 0 WHEN 'warning' THEN 1 ELSE 2 END, id LIMIT 50", (job,))
    report['category_map'] = corpus.db.rows('SELECT norm_code, article, category_code, category_name FROM norm_category_map '
                                            'WHERE confirmed >= 0 ORDER BY norm_code, article LIMIT 60')
    if r['status'] == 'done' and r['data_level'] == 'official_metadata':
        _meta_set(db, 'official_last_sync', {'at': now(), 'file': str(p), 'source_url': source_url, 'job_id': job,
                                             'added': r['inserted'], 'updated': r['updated']})
    report['attribution'] = ATTRIBUTION
    return report


def report_text(rep: dict) -> list[str]:
    """Звіт після імпорту — людською мовою, лише фактичні числа."""
    if not rep.get('ok') and rep.get('error'):
        return [f'Імпорт не виконано: {rep["error"]}']
    c = rep['counts']
    lines = [f'Імпорт {"завершено" if rep["ok"] else rep.get("status")}: {rep["file"]} (задача №{rep["job_id"]}, {rep["seconds"]} с)',
             f'Рівень даних: {rep["data_level"]}. Офіційна структура: {"так" if rep["structure"]["official_format"] else "НІ"}.',
             'Походження: ' + (rep.get('source_verification') or {}).get('reason', 'не перевірено') + '.',
             f'Прочитано рядків: {c["read"]}; додано: {c["added"]}; оновлено: {c["updated"]}; без змін (повтори): '
             f'{c["unchanged_duplicates"]}; пропущено фільтром: {c["skipped_by_filter"]}; вилучено з реєстру (status=0): '
             f'{c["removed_in_registry"]}; помилки: {c["errors"]}; попередження: {c["warnings"]}.',
             f'Рішень у базі: {c["decisions_before"]} → {c["decisions_after"]}.',
             'Довідники: ' + ', '.join(f'{k} — {v}' for k, v in (rep.get('dictionaries') or {}).items()),
             rep['full_texts']['statement']]
    for key, title in (('justice_kinds', 'Вид судочинства'), ('category_module', 'Модуль категорії'), ('years', 'Роки'),
                       ('forms', 'Форми рішень'), ('courts_top', 'Суди (топ-10)'), ('categories_top', 'Категорії справ (топ-10)')):
        rows = rep['distribution'].get(key) or []
        if rows:
            lines.append(f'{title}: ' + '; '.join(f'{r["name"]} — {r["n"]}' for r in rows))
    if rep.get('category_map'):
        lines.append('Зіставлення «норма → категорія ЄДРСР» (для пошуку серед метаданих без тексту): ' + '; '.join(
            f'ст. {m["article"]} {m["norm_code"]} → {m["category_code"]}' for m in rep['category_map'][:12]))
    for e in rep.get('errors_sample') or []:
        lines.append(f'  [{e["severity"]}] {e["member"]} рядок {e["record_no"]}: {e["error"]}')
    lines.append(rep.get('attribution', ''))
    return lines


def distribution_counter(rows) -> Counter:
    return Counter({r['name']: r['n'] for r in rows})


def sync_official(corpus, source_key: str, dest_dir, *, filters: dict | None = None,
                  keep_raw: bool = False, opener=None, progress=None, cancel=None) -> dict:
    """User-initiated official dataset synchronization: discover -> download -> attest -> import.

    Does not access reyestr.court.gov.ua, does not synthesize records, does not infer
    full-text evidence from metadata. Never reports 'connected' until data were imported.
    """
    if source_key not in ('dsa_2025', 'dsa_2026'):
        return {'ok': False, 'stage': 'source', 'error': 'Автоматичний імпорт підтримує офіційні набори ДСА за 2025/2026 роки.'}
    cancelled = cancel or (lambda: False)
    if cancelled():
        return {'ok': False, 'stage': 'cancel', 'error': 'Операцію скасовано.'}
    d = discover(source_key, opener=opener)
    archives = [r for r in d.get('resources', []) if r.get('kind') == 'archive']
    year = source(source_key)['year']
    archives = [r for r in archives if r.get('year') == year or r.get('name', '').endswith(f'{year}.zip')]
    if not archives:
        return {'ok': False, 'stage': 'discover', 'error': d.get('error') or 'Офіційний архів не знайдено в паспорті набору.',
                'page': d['page']}
    from .provenance import is_official_archive_url
    url = archives[0]['url']
    if not is_official_archive_url(url):
        return {'ok': False, 'stage': 'discover', 'error': 'Паспорт повернув неочікувану адресу ZIP.', 'page': d['page']}
    if progress:
        progress({'stage': 'discover', 'url': url})
    if cancelled():
        return {'ok': False, 'stage': 'cancel', 'error': 'Операцію скасовано.'}
    r = download(url, dest_dir, opener=opener, progress=progress, cancel=cancelled)
    if not r.get('ok'):
        return {'ok': False, 'stage': 'download', 'error': r.get('error', 'Не вдалося завантажити архів.'), 'page': d['page']}
    if cancelled():
        return {'ok': False, 'stage': 'cancel', 'error': 'Архів збережено; імпорт скасовано.', 'archive': r['path']}
    try:
        resolved = resolve_filters(r['path'], filters)
        result = import_official(corpus, r['path'], filters=resolved, source_url=url, progress=progress,
                                 cancel=cancelled, keep_raw=keep_raw)
    except (ValueError, OSError) as exc:
        return {'ok': False, 'stage': 'import', 'error': str(exc), 'archive': r['path'], 'page': d['page']}
    result['archive'] = r['path']
    result['archive_sha256'] = r['sha256']
    result['page'] = d['page']
    result['stage'] = 'complete' if result.get('ok') else 'import'
    result['archive_downloaded'] = True
    return result
