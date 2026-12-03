"""JuriMetrics 22.0 — «База судових рішень» (Data Explorer) і панель «Якість бази даних».

Показує, які саме поля заважають дослідженню; інструменти очищення (дублікати, неправильні дати), ручне підтвердження
класифікації, масове маркування. Кожна ручна зміна фіксується у verification_records і audit_logs (нічого не
перезаписується непомітно); автоматичне значення зберігається поряд (outcomes.auto_code).
"""
from __future__ import annotations

import json

from . import categories as cats
from .schema import VERIFICATION, now

META_FIELDS = [('cause_num', 'номер справи'), ('court_id', 'суд'), ('adjudication_date', 'дата рішення'), ('category', 'категорія (модуль)'),
               ('category_code', 'категорія справи (довідник)'), ('instance', 'інстанція'), ('judgment_code', 'форма рішення'),
               ('judge', 'суддя'), ('doc_url', 'посилання на текст')]


def _scope(owner_id):
    return ('(owner_id IS NULL OR owner_id=?)', [owner_id]) if owner_id is not None else ('owner_id IS NULL', [])


def overview(db, *, owner_id=None, include_synthetic: bool = False) -> dict:
    sc, a = _scope(owner_id)
    sc += " AND data_level='official_metadata'"  # strict production audit
    with db.read() as c:
        total = c.execute(f'SELECT count(*) FROM decisions WHERE {sc}', a).fetchone()[0]
        lv = dict(c.execute(f'SELECT data_level, count(*) FROM decisions WHERE {sc} GROUP BY 1', a).fetchall())
        tl = dict(c.execute(f'SELECT text_level, count(*) FROM decisions WHERE {sc} GROUP BY 1', a).fetchall())
        years = c.execute(f"SELECT substr(adjudication_date,1,4) y, count(*) FROM decisions WHERE {sc} GROUP BY 1 ORDER BY 1", a).fetchall()
        courts = c.execute(f'SELECT coalesce(ct.name, d.court_code, \'(невідомий суд)\') n, count(*) k FROM decisions d LEFT JOIN courts ct '
                           f'ON ct.id=d.court_id WHERE {sc.replace("owner_id", "d.owner_id").replace("data_level", "d.data_level")} '
                           f'GROUP BY 1 ORDER BY 2 DESC LIMIT 40', a).fetchall()
        catrows = c.execute(f'SELECT coalesce(category, \'\'), count(*) FROM decisions WHERE {sc} GROUP BY 1 ORDER BY 2 DESC', a).fetchall()
        completeness = {}
        if total:
            for f, label in META_FIELDS:
                k = c.execute(f"SELECT count(*) FROM decisions WHERE {sc} AND {f} IS NOT NULL AND {f} != ''", a).fetchone()[0]
                completeness[f] = {'label': label, 'filled': k, 'share': round(k / total, 4)}
        with_text = c.execute(f'SELECT count(*) FROM decisions WHERE {sc} AND has_text=1', a).fetchone()[0]
        classified = c.execute(f"SELECT count(*) FROM outcomes o JOIN decisions d ON d.id=o.decision_id WHERE "
                               f"{sc.replace('owner_id', 'd.owner_id').replace('data_level', 'd.data_level')} AND o.code NOT IN ('unknown')",
                               a).fetchone()[0]
        unverified = c.execute(f"SELECT count(*) FROM outcomes o JOIN decisions d ON d.id=o.decision_id WHERE "
                               f"{sc.replace('owner_id', 'd.owner_id').replace('data_level', 'd.data_level')} AND o.verified='auto'",
                               a).fetchone()[0]
        expert = c.execute(f"SELECT count(*) FROM outcomes o JOIN decisions d ON d.id=o.decision_id WHERE "
                           f"{sc.replace('owner_id', 'd.owner_id').replace('data_level', 'd.data_level')} AND o.verified LIKE 'expert%'",
                           a).fetchone()[0]
        removed = c.execute(f"SELECT count(*) FROM decisions WHERE {sc} AND reg_status='removed'", a).fetchone()[0]
        pending = c.execute(f"SELECT count(*) FROM decisions WHERE {sc} AND has_text=1 AND pipeline_state != 'done'", a).fetchone()[0]
        errors = c.execute('SELECT severity, count(*) FROM import_errors GROUP BY 1').fetchall()
    return {'total': total, 'by_level': lv, 'by_text_level': tl, 'confirmed_sources': lv.get('official_metadata', 0),
            'official_texts': tl.get('official_text', 0), 'by_year': [(y or 'без дати', k) for y, k in years],
            'by_court': [tuple(r) for r in courts],
            'by_category': [((cats.get(k).title if cats.get(k) else (k or 'не визначено')), v) for k, v in catrows],
            'completeness': completeness, 'with_text': with_text, 'classified': classified, 'unverified_outcomes': unverified,
            'expert_outcomes': expert, 'removed_from_registry': removed, 'pipeline_pending': pending,
            'import_messages': dict(errors)}


def blocking_fields(db, *, owner_id=None, include_synthetic: bool = False) -> list[dict]:
    """Які поля заважають дослідженню: частка пропусків і конкретний вплив на аналіз."""
    ov = overview(db, owner_id=owner_id, include_synthetic=include_synthetic)
    n = ov['total']
    if not n:
        return [{'field': '—', 'problem': 'База порожня', 'impact': 'Імпортуйте офіційний архів відкритих даних ЄДРСР.', 'severity': 'high'}]
    out = []
    unknown_outcome = n - ov['classified']
    if unknown_outcome:
        share = unknown_outcome / n
        out.append({'field': 'Результат справи', 'missing': unknown_outcome, 'share': round(share, 4),
                    'severity': 'high' if share > 0.5 else 'medium',
                    'impact': f'Статистика результатів спирається лише на {ov["classified"]} з {n} рішень; невідомі результати '
                              'виключаються зі знаменника (не вважаються негативними).',
                    'fix': 'Додайте повні тексти (результат визначається з резолютивної частини) і запустіть обробку.'})
    no_text = n - ov['with_text']
    if no_text:
        out.append({'field': 'Повний текст', 'missing': no_text, 'share': round(no_text / n, 4),
                    'severity': 'high' if no_text / n > 0.5 else 'medium',
                    'impact': 'Без тексту неможливі: факти, докази, твердження сторін, висновки суду, схожість за змістом.',
                    'fix': 'Прив’яжіть тексти (файли за ID документа) або завантажте їх із сервера відкритих даних для вибірки.'})
    for f, d in ov['completeness'].items():
        miss = n - d['filled']
        if not miss:
            continue
        share = miss / n
        impact = {'adjudication_date': 'Рішення без дати не потрапляють у часові ряди й аналіз редакцій норм.',
                  'court_id': 'Без суду неможливе порівняння практики судів.',
                  'category': 'Без виду судочинства не застосовується класифікатор результатів.',
                  'cause_num': 'Без номера справи неможливо пов’язати інстанції однієї справи й контролювати витік train/test.',
                  'instance': 'Без інстанції змішуються перший розгляд і перегляд.',
                  'judge': 'Суддя не потрібен для більшості аналізів (і може бути відсутнім законно).',
                  'doc_url': 'Без посилання текст не можна отримати з офіційного сервера.',
                  'category_code': 'Без категорії справи звужується фільтрація за правовим інститутом.',
                  'judgment_code': 'Без форми рішення не відокремлюються вироки / постанови / ухвали.'}.get(f, '')
        out.append({'field': d['label'], 'missing': miss, 'share': round(share, 4),
                    'severity': 'low' if f == 'judge' else ('high' if share > 0.3 else 'medium' if share > 0.05 else 'low'),
                    'impact': impact, 'fix': 'Перевірте довідники архіву (courts / justice_kinds) і повторіть імпорт.'
                    if f in ('court_id', 'category', 'instance') else ''})
    if ov['unverified_outcomes']:
        out.append({'field': 'Перевірка класифікації', 'missing': ov['unverified_outcomes'],
                    'share': round(ov['unverified_outcomes'] / n, 4), 'severity': 'medium',
                    'impact': 'Результати визначені автоматично (правила) і не перевірені експертом — для наукових висновків потрібна '
                              'вибіркова ручна перевірка й оцінка точності.', 'fix': 'Розділ «Розмітка й оцінювання».'})
    order = {'high': 0, 'medium': 1, 'low': 2}
    return sorted(out, key=lambda x: (order[x['severity']], -x.get('share', 0)))


def find_duplicates(db, *, limit: int = 500) -> dict:
    with db.read() as c:
        same_text = [dict(r) for r in c.execute(
            'SELECT text_sha256 AS sha, group_concat(id) AS ids, count(*) AS n FROM decisions WHERE text_sha256 IS NOT NULL '
            'GROUP BY text_sha256 HAVING count(*) > 1 LIMIT ?', (limit,))]
        same_meta = [dict(r) for r in c.execute(
            "SELECT cause_num, court_id, adjudication_date, judgment_code, group_concat(id) AS ids, count(*) AS n FROM decisions "
            "WHERE cause_num IS NOT NULL AND adjudication_date IS NOT NULL GROUP BY cause_num, court_id, adjudication_date, judgment_code "
            "HAVING count(*) > 1 LIMIT ?", (limit,))]
    return {'same_text': same_text, 'same_requisites': same_meta,
            'note': 'Однакові реквізити можуть бути законними (кілька ухвал в один день) — потрібна ручна перевірка. '
                    'Повтори за ID документа усуваються під час імпорту автоматично.'}


def invalid_dates(db, *, limit: int = 500) -> dict:
    with db.read() as c:
        logical = [dict(r) for r in c.execute(
            "SELECT id, doc_id, adjudication_date, receipt_date, date_publ FROM decisions WHERE (receipt_date IS NOT NULL AND "
            "adjudication_date IS NOT NULL AND receipt_date > adjudication_date) OR (date_publ IS NOT NULL AND adjudication_date IS NOT NULL "
            "AND date_publ < adjudication_date) LIMIT ?", (limit,))]
        rejected = [dict(r) for r in c.execute(
            "SELECT job_id, member, record_no, field, error, raw FROM import_errors WHERE field IN ('adjudication_date','receipt_date',"
            "'date_publ') ORDER BY id DESC LIMIT ?", (limit,))]
    return {'logical_conflicts': logical, 'rejected_at_import': rejected,
            'note': 'Некоректні дати під час імпорту не «виправляються» — у базі NULL, оригінал — у журналі імпорту й raw_meta.'}


def confirm_outcome(db, decision_id: int, *, code: str, user_id: int, note: str = '') -> dict:
    """Ручне підтвердження / виправлення результату. Автоматичний код зберігається (auto_code)."""
    with db.write() as c:
        d = c.execute('SELECT category FROM decisions WHERE id=?', (decision_id,)).fetchone()
        if d is None:
            raise KeyError(decision_id)
        mod = cats.get(d['category'] or '')
        allowed = set(mod.outcomes) | {'upheld', 'changed', 'overturned', 'remanded', 'interim', 'unknown'} if mod else {code}
        if code not in allowed:
            raise ValueError(f'Код «{code}» не належить до класифікації категорії {d["category"]}: {sorted(allowed)}')
        cur = c.execute('SELECT code, auto_code, verified FROM outcomes WHERE decision_id=?', (decision_id,)).fetchone()
        old = cur['code'] if cur else None
        auto = cur['auto_code'] if cur else None
        verdict = 'expert_confirmed' if old == code else 'expert_corrected'
        label = (mod.outcomes.get(code) if mod else None) or code
        group = (mod.groups.get(code) if mod else None) or ('appeal_' + code if code in ('upheld', 'changed', 'overturned', 'remanded')
                                                             else code)
        c.execute('INSERT INTO outcomes(decision_id, category, code, label, group_code, verified, auto_code, updated_at, basis, method) '
                  'VALUES(?,?,?,?,?,?,?,?,?,?) ON CONFLICT(decision_id) DO UPDATE SET code=excluded.code, label=excluded.label, '
                  'group_code=excluded.group_code, verified=excluded.verified, updated_at=excluded.updated_at, basis=excluded.basis',
                  (decision_id, d['category'], code, label, group, verdict, auto or old, now(), 'ручна перевірка експерта', 'expert'))
        c.execute('INSERT INTO verification_records(decision_id, target, field, old_value, new_value, verdict, user_id, note, created_at) '
                  'VALUES(?,?,?,?,?,?,?,?,?)', (decision_id, 'outcomes', 'code', old, code, verdict, user_id, note, now()))
        c.execute('INSERT INTO expert_labels(owner_id, kind, decision_id, target, value, note, created_at) VALUES(?,?,?,?,?,?,?) '
                  'ON CONFLICT(owner_id, kind, decision_id, target) DO UPDATE SET value=excluded.value, note=excluded.note, '
                  'created_at=excluded.created_at', (user_id, 'outcome', decision_id, '', code, note, now()))
        db.audit('confirm_outcome', user_id=user_id, target=str(decision_id), details={'old': old, 'new': code, 'verdict': verdict}, c=c)
    return {'decision_id': decision_id, 'verdict': verdict, 'old': old, 'new': code}


def mass_mark(db, ids: list[int], *, verification: str, user_id: int, note: str = '') -> int:
    if verification not in VERIFICATION:
        raise ValueError(verification)
    n = 0
    with db.write() as c:
        for i in range(0, len(ids), 500):
            part = ids[i:i + 500]
            q = ','.join('?' * len(part))
            old = dict(c.execute(f'SELECT id, verification FROM decisions WHERE id IN ({q})', part).fetchall())
            n += c.execute(f'UPDATE decisions SET verification=?, updated_at=? WHERE id IN ({q})', (verification, now(), *part)).rowcount
            c.executemany('INSERT INTO verification_records(decision_id, target, field, old_value, new_value, verdict, user_id, note, '
                          'created_at) VALUES(?,?,?,?,?,?,?,?,?)',
                          [(i_, 'decisions', 'verification', old.get(i_), verification, 'mass_mark', user_id, note, now()) for i_ in part])
        db.audit('mass_mark', user_id=user_id, details={'n': n, 'verification': verification}, c=c)
    return n


def decision_card(db, decision_id: int, *, owner_id=None) -> dict | None:
    """Усе про одне рішення для швидкого відкриття (метадані, текст, ознаки, твердження, докази, результат, джерела)."""
    with db.read() as c:
        d = c.execute('SELECT d.*, ct.name AS court FROM decisions d LEFT JOIN courts ct ON ct.id=d.court_id WHERE d.id=?',
                      (decision_id,)).fetchone()
        if d is None:
            return None
        d = dict(d)
        if d['owner_id'] is not None and d['owner_id'] != owner_id:
            return None          # приватний документ іншого користувача
        d.pop('raw_meta', None)
        src = [dict(r) for r in c.execute('SELECT id, kind, origin, sha256, size, encoding, mime, retrieved_at, provenance, text '
                                          'FROM source_documents WHERE decision_id=? ORDER BY id DESC', (decision_id,))]
        out = {'decision': d, 'sources': src,
               'outcome': dict(c.execute('SELECT * FROM outcomes WHERE decision_id=?', (decision_id,)).fetchone() or {}),
               'states': [dict(r) for r in c.execute('SELECT * FROM fact_states WHERE decision_id=?', (decision_id,))],
               'assertions': [dict(r) for r in c.execute('SELECT * FROM factual_assertions WHERE decision_id=? ORDER BY start',
                                                         (decision_id,))],
               'evidence': [dict(r) for r in c.execute('SELECT * FROM evidence_items WHERE decision_id=?', (decision_id,))],
               'norms': [dict(r) for r in c.execute('SELECT n.code, n.article, n.part, dn.role, dn.mentions, dn.quote FROM decision_norms dn '
                                                    'JOIN legal_norms n ON n.id=dn.norm_id WHERE dn.decision_id=?', (decision_id,))],
               'features': {r['feature']: dict(r) for r in c.execute('SELECT * FROM extracted_features WHERE decision_id=?',
                                                                     (decision_id,))},
               'parties': [dict(r) for r in c.execute('SELECT role, mention FROM parties WHERE decision_id=?', (decision_id,))],
               'proceedings': [dict(r) for r in c.execute('SELECT * FROM proceedings WHERE decision_id=? ORDER BY event_date',
                                                          (decision_id,))],
               'verification': [dict(r) for r in c.execute('SELECT * FROM verification_records WHERE decision_id=? ORDER BY id DESC',
                                                           (decision_id,))],
               'versions': [dict(r) for r in c.execute('SELECT id, version, row_checksum, replaced_at, reason FROM decision_versions '
                                                       'WHERE decision_id=? ORDER BY id', (decision_id,))]}
    from .opendata import review_url
    out['source_url'] = review_url(d['doc_id'], d['data_level'])
    if d.get('outcome_details'):
        out['outcome']['details'] = json.loads(out['outcome'].get('details') or '{}')
    return out
