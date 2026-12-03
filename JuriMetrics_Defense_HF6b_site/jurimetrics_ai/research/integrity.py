"""Менеджер корпусу (v21.0): класи даних, повнота метаданих, дублікати, повний текст, походження, персональні дані.

Класи даних (явне розмежування): ДЕМО · неперевірені імпортовані · пов'язані з першоджерелом · звірені з першоджерелом ·
перевірені експертом. Перевірка «персональних даних» шукає в текстах телефони, e-mail, РНОКПП (10 цифр), номери
банківських карток (контроль Луна) і паспортів; звіт містить лише КІЛЬКОСТІ та id справ, а не самі значення.
``anonymize`` маскує такі значення (наприклад, перед експортом фрагментів)."""
from __future__ import annotations

import re
from collections import Counter

CLASS_UK = {'demo': 'ДЕМО (синтетичні)', 'unverified': 'неперевірені імпортовані', 'source_linked': 'є посилання на першоджерело',
            'source_checked': 'звірені з першоджерелом', 'expert_verified': 'перевірені експертом'}
META_FIELDS = ('case_number', 'court', 'decision_date', 'instance', 'primary_article', 'outcome_group', 'source_url', 'doc_id')
_PII = {
    'phone': re.compile(r'(?<!\d)(?:\+?38)?[\s(-]*0\d{2}[\s)-]*\d{3}[\s-]?\d{2}[\s-]?\d{2}(?!\d)'),
    'email': re.compile(r'\b[\w.+-]+@[\w-]+\.[\w.-]+\b'),
    'tax_id': re.compile(r'(?<![\d/№-])\d{10}(?![\d/-])'),
    'card': re.compile(r'(?<!\d)(?:\d{4}[ -]?){3}\d{4}(?!\d)'),
    'passport': re.compile(r'\b[А-ЯІЇЄҐ]{2}\s?\d{6}\b|(?<!\d)\d{9}(?!\d)'),
}
PII_UK = {'phone': 'номери телефонів', 'email': 'e-mail', 'tax_id': 'можливі РНОКПП', 'card': 'номери банківських карток',
          'passport': 'можливі номери паспортів / ID-карток'}


def _luhn(digits: str) -> bool:
    d = [int(c) for c in digits if c.isdigit()]
    s = 0
    for i, x in enumerate(reversed(d)):
        if i % 2:
            x *= 2
            if x > 9:
                x -= 9
        s += x
    return len(d) == 16 and s % 10 == 0


def pii_hits(text: str) -> dict[str, int]:
    out = {}
    for k, rx in _PII.items():
        found = rx.findall(text or '')
        if k == 'card':
            found = [f for f in found if _luhn(f)]
        if found:
            out[k] = len(found)
    return out


def anonymize(text: str) -> str:
    def mask(m):
        return '[ПРИХОВАНО]'
    out = text or ''
    for k, rx in _PII.items():
        if k == 'card':
            out = rx.sub(lambda m: '[ПРИХОВАНО]' if _luhn(m.group(0)) else m.group(0), out)
        else:
            out = rx.sub(mask, out)
    return out


def corpus_audit(storage, *, include_demo: bool = True, scan_pii: bool = True, batch: int = 500) -> dict:
    db = storage.read()
    rows = [dict(r) for r in db.execute('SELECT id, is_demo, verification, text_len, text_sha, case_number_norm, court, '
                                        'decision_date, instance, primary_article, outcome_group, source_url, doc_id, import_batch '
                                        'FROM ae_cases' + ('' if include_demo else ' WHERE is_demo=0'))]
    n = len(rows)
    classes = Counter('demo' if r['is_demo'] else (r['verification'] or 'unverified') for r in rows)
    meta = {f: sum(1 for r in rows if r.get(f) and r.get(f) != 'unknown') for f in META_FIELDS}
    dup_text = sum(c - 1 for c in Counter(r['text_sha'] for r in rows if r['text_sha']).values() if c > 1)
    key = Counter((r['case_number_norm'], r['decision_date'], r['court']) for r in rows if r['case_number_norm'])
    dup_meta = sum(c - 1 for c in key.values() if c > 1)
    full = sum(1 for r in rows if int(r['text_len'] or 0) >= 600)
    batches = {b['id']: b for b in storage.batches(10000)}
    prov = Counter()
    for r in rows:
        b = batches.get(r['import_batch'])
        prov[(b['kind'] if b else 'невідомо') + ((' · ' + b['license'][:40]) if b and b.get('license') else '')] += 1
    out = {'n': n, 'classes': {CLASS_UK.get(k, k): v for k, v in classes.items()},
           'metadata_completeness': {f: {'filled': v, 'share': v / n if n else None} for f, v in meta.items()},
           'duplicates': {'identical_text_extra_copies': dup_text, 'same_number_date_court_extra': dup_meta},
           'full_text': {'with_full_text': full, 'share': full / n if n else None},
           'provenance': dict(prov.most_common(20)),
           'notes': ['Дублікати під час імпорту не додаються вдруге; тут показано залишкові збіги (наприклад, різні ID з '
                     'однаковим текстом).', 'Статус «звірено» не присвоюється лише за коректним форматом URL.']}
    if scan_pii:
        pii = Counter()
        cases = Counter()
        sample = {}
        ids = [r['id'] for r in rows]
        for i in range(0, len(ids), batch):
            for cid, r in storage.get_cases(ids[i:i + batch], with_text=True).items():
                h = pii_hits(r.get('text') or '')
                for k, v in h.items():
                    pii[k] += v
                    cases[k] += 1
                    sample.setdefault(k, []).append(cid) if len(sample.get(k, [])) < 10 else None
        out['personal_data'] = {PII_UK[k]: {'occurrences': pii[k], 'cases': cases[k], 'example_case_ids': sample.get(k, [])}
                                for k in pii}
        out['personal_data_note'] = ('Показано лише кількості та id справ (не самі значення). Рішення ЄДРСР зазвичай знеособлені; '
                                     'знайдені збіги можуть бути хибними (наприклад, 10-значні номери, що не є РНОКПП). '
                                     'Перед поширенням фрагментів використовуйте маскування.')
    return out
