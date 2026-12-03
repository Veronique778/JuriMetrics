"""Менеджер наборів даних (v20.3): класи даних, контроль якості метаданих, перевірка номерів і посилань,
журнал походження кожного запису. Лише локальні операції — жодних мережевих звернень у цьому модулі
(завантаження за URL, ініційоване користувачем, — у ``desktop_app.dataset_fetch`` з перевіркою допустимості).

Класи даних (не змішуються в статистиці й позначаються в інтерфейсі):
  * ``synthetic``         — синтетичні / ДЕМО (is_demo=1) — ніколи не входять у реальну статистику;
  * ``real_unverified``   — імпортовані реальні, не звірені (unverified / source_linked);
  * ``real_verified``     — звірені користувачем з першоджерелом (source_checked);
  * ``expert_verified``   — перевірені експертом.
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

DATA_CLASS_UK = {'synthetic': 'синтетичні (ДЕМО)', 'real_unverified': 'реальні, не перевірені',
                 'real_verified': 'реальні, звірені з першоджерелом', 'expert_verified': 'перевірені експертом'}
EDRSR_START = '2006-06-01'          # ЄДРСР веде облік рішень з червня 2006 р.

# Типові формати номерів справ в Україні: 754/1234/23, 3/754/12/24, 910/1234/22, 2-1234/2011, 33/824/77/24,
# 1-кп/754/123/23, 2/754/1234/21, 640/12345/20, 9901/123/19 тощо.
_CASE_RE = re.compile(r'^(?:\d{1,2}-?[а-яіїєґa-z]{0,3}/)?\d{1,4}(?:-\d{1,6})?(?:/\d{1,7}){1,3}(?:-[а-яіїєґa-z]{1,3})?$', re.I)
_REYESTR_RE = re.compile(r'^https?://(?:www\.)?reyestr\.court\.gov\.ua/Review/(\d{5,12})/?$', re.I)


def data_class(row: dict) -> str:
    if row.get('is_demo') or row.get('verification') == 'demo':
        return 'synthetic'
    v = row.get('verification') or 'unverified'
    if v == 'expert_verified':
        return 'expert_verified'
    if v == 'source_checked':
        return 'real_verified'
    return 'real_unverified'


def validate_case_number(value: str) -> tuple[bool, str]:
    v = (value or '').strip().replace(' ', '')
    if not v:
        return False, 'номер справи відсутній'
    if not _CASE_RE.match(v):
        return False, f'нетиповий формат номера «{value}»'
    return True, ''


def validate_doc_id(value: str) -> tuple[bool, str]:
    v = (value or '').strip()
    if not v:
        return True, ''
    if not re.fullmatch(r'\d{5,12}', v):
        return False, f'ID документа ЄДРСР має складатися з 5–12 цифр («{value}»)'
    return True, ''


def link_consistency(url: str, doc_id: str) -> tuple[bool, str]:
    """Посилання на реєстр має містити той самий ID документа."""
    url = (url or '').strip()
    if not url:
        return True, ''
    m = _REYESTR_RE.match(url)
    if 'reyestr.court.gov.ua' in url.casefold() and not m:
        return False, 'посилання на ЄДРСР нетипового формату (очікується …/Review/<ID>)'
    if m and doc_id and m.group(1) != doc_id:
        return False, f'ID у посиланні ({m.group(1)}) не збігається з ID документа ({doc_id})'
    if not url.lower().startswith('https://') and 'reyestr.court.gov.ua' in url.casefold():
        return False, 'посилання на ЄДРСР без HTTPS'
    return True, ''


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


ISSUES = {
    'no_date': 'немає дати рішення', 'date_future': 'дата в майбутньому', 'date_before_edrsr': 'дата до запуску ЄДРСР (2006)',
    'no_court': 'немає назви суду', 'no_norm': 'норму не визначено', 'code_unknown': 'кодекс не визначено',
    'outcome_unknown': 'результат не визначено', 'outcome_low_conf': 'результат визначено з низькою впевненістю',
    'metadata_only': 'лише метадані (немає тексту)', 'short_text': 'короткий опис замість повного тексту',
    'bad_case_number': 'нетиповий номер справи', 'bad_doc_id': 'некоректний ID документа', 'link_mismatch': 'посилання не відповідає ID',
    'no_source': 'немає посилання на джерело', 'duplicate_group': 'можливий дублікат (номер + дата + суд)',
}
SEVERITY = {'date_future': 'error', 'link_mismatch': 'error', 'bad_doc_id': 'error', 'duplicate_group': 'warn',
            'metadata_only': 'warn', 'outcome_unknown': 'warn', 'no_norm': 'warn', 'bad_case_number': 'warn',
            'date_before_edrsr': 'warn'}


def quality_report(storage, *, sample: int = 50) -> dict:
    """Контроль якості метаданих усього корпусу: кількість проблем кожного типу і приклади справ."""
    cols = ('id', 'case_number', 'case_number_norm', 'doc_id', 'court', 'decision_date', 'primary_code', 'primary_article',
            'outcome_group', 'outcome_confidence', 'text_len', 'source_url', 'verification', 'is_demo')
    rows = [dict(r) for r in storage.read().execute(f'SELECT {", ".join(cols)} FROM ae_cases ORDER BY id')]
    today = date.today().isoformat()
    issues: dict[str, list[int]] = defaultdict(list)
    classes = Counter(data_class(r) for r in rows)
    dup = Counter((r['case_number_norm'], r['decision_date'], (r['court'] or '').casefold()) for r in rows if r['case_number_norm'])
    for r in rows:
        cid = r['id']
        d = r['decision_date'] or ''
        if not d:
            issues['no_date'].append(cid)
        elif d > today:
            issues['date_future'].append(cid)
        elif d < EDRSR_START:
            issues['date_before_edrsr'].append(cid)
        if not (r['court'] or '').strip():
            issues['no_court'].append(cid)
        if not r['primary_article']:
            issues['no_norm'].append(cid)
        elif not r['primary_code']:
            issues['code_unknown'].append(cid)
        if (r['outcome_group'] or 'unknown') == 'unknown':
            issues['outcome_unknown'].append(cid)
        elif r['outcome_confidence'] == 'low':
            issues['outcome_low_conf'].append(cid)
        tl = int(r['text_len'] or 0)
        if tl == 0:
            issues['metadata_only'].append(cid)
        elif tl < 600:
            issues['short_text'].append(cid)
        ok, _ = validate_case_number(r['case_number'])
        if r['case_number'] and not ok:
            issues['bad_case_number'].append(cid)
        ok, _ = validate_doc_id(r['doc_id'] or '')
        if not ok:
            issues['bad_doc_id'].append(cid)
        ok, _ = link_consistency(r['source_url'], r['doc_id'] or '')
        if not ok:
            issues['link_mismatch'].append(cid)
        if not r['source_url'] and not r['doc_id']:
            issues['no_source'].append(cid)
        if r['case_number_norm'] and dup[(r['case_number_norm'], r['decision_date'], (r['court'] or '').casefold())] > 1:
            issues['duplicate_group'].append(cid)
    n = len(rows)
    out_issues = [{'key': k, 'label': ISSUES[k], 'severity': SEVERITY.get(k, 'info'), 'count': len(v),
                   'share': round(len(v) / n, 4) if n else 0.0, 'case_ids': v[:sample]}
                  for k, v in sorted(issues.items(), key=lambda kv: -len(kv[1]))]
    score = 0.0
    if n:
        bad = len({c for k, v in issues.items() if SEVERITY.get(k) in ('error', 'warn') for c in v})
        score = round(1 - bad / n, 3)
    return {'n': n, 'classes': {k: classes.get(k, 0) for k in DATA_CLASS_UK}, 'issues': out_issues,
            'clean_share': score,
            'notes': ['Контроль якості автоматичний: позначені записи не видаляються; перевірте їх за першоджерелом.',
                      '«Лише метадані» і «короткий опис» не є повними текстами судових рішень — для аналізу змісту імпортуйте тексти.']}


def record_checks(rec: dict) -> list[str]:
    """Попередження для одного запису під час імпорту (номер, ID, посилання, дата)."""
    out = []
    ok, why = validate_case_number(rec.get('case_number', ''))
    if rec.get('case_number') and not ok:
        out.append(why)
    ok, why = validate_doc_id(rec.get('doc_id', ''))
    if not ok:
        out.append(why)
    ok, why = link_consistency(rec.get('source_url', ''), rec.get('doc_id', ''))
    if not ok:
        out.append(why)
    d = rec.get('decision_date') or ''
    if d and d > date.today().isoformat():
        out.append(f'дата в майбутньому ({d})')
    return out


class DatasetManager:
    """Контрольований імпорт із журналом походження (файл / тека / ZIP / URL / стара база)."""

    def __init__(self, engine):
        self.engine = engine
        self.storage = engine.storage

    def import_file(self, path, *, user_id: int = 0, official: bool = False, origin_uri: str = '', origin_kind: str = 'file',
                    checks: dict | None = None, progress=None, cancel=None):
        path = Path(path)
        imp = self.engine.importer(user_id)
        rep = imp.import_path(path, source_kind='official_open_data' if official else 'user_file', progress=progress, cancel=cancel,
                              notes=f'походження: {origin_kind} {origin_uri or path}')
        size, sha = 0, ''
        if path.is_file():
            size, sha = path.stat().st_size, sha256_of(path)
        self.storage.add_source(batch_id=rep.batch_id, kind=origin_kind, uri=origin_uri or str(path), sha256=sha, size=size,
                                license='CC BY 4.0 — ДСА України (data.gov.ua)' if official else '', checks=checks or {})
        warnings = self.batch_warnings(rep.case_ids)
        self.engine.search_service.invalidate()
        return rep, warnings

    def batch_warnings(self, case_ids: list[int], limit: int = 30) -> list[str]:
        out = []
        if not case_ids:
            return out
        rows = self.storage.get_cases(case_ids[:5000], with_text=False)
        for cid, r in rows.items():
            probs = record_checks({'case_number': r.get('case_number'), 'doc_id': r.get('doc_id') or '',
                                   'source_url': r.get('source_url'), 'decision_date': r.get('decision_date')})
            if probs:
                out.append(f'№ {r.get("case_number") or cid}: ' + '; '.join(probs))
            if len(out) >= limit:
                break
        return out

    def classes(self) -> dict:
        rows = self.storage.read().execute('SELECT is_demo, verification, COUNT(*) FROM ae_cases GROUP BY is_demo, verification')
        c = Counter()
        for is_demo, ver, n in rows:
            c[data_class({'is_demo': is_demo, 'verification': ver})] += n
        return {k: c.get(k, 0) for k in DATA_CLASS_UK}

    def quality(self) -> dict:
        return quality_report(self.storage)

    def provenance(self, case_id: int) -> dict:
        return self.storage.case_provenance(case_id)

    def batches(self, limit: int = 200) -> list[dict]:
        out = []
        for b in self.storage.batches(limit):
            b = dict(b)
            b['sources'] = self.storage.sources_for_batch(b['id'])
            out.append(b)
        return out
