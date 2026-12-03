"""V26.1 P5: збирання й експертна розмітка РЕАЛЬНИХ правових запитів людей (основа майбутнього мовного модуля).

Принципи (обов'язкові, перевіряються кодом):
  * лише реальні запити, які люди ДОБРОВІЛЬНО надали; згода — обов'язкове поле (версія тексту згоди + час); без згоди
    запис не зберігається. Учасник може відкликати згоду — записи з його псевдонімом видаляються (revoke);
  * знеособлення ДО збереження: ПІБ / ініціали, телефони, e-mail, адреси, номери документів / ІПН / карток, номерні знаки,
    дати народження, номери справ замінюються мітками; початковий текст НЕ зберігається;
  * зберігання лише локально: <профіль>/annotation/queries_v261.sqlite3 (нічого не надсилається в мережу);
  * запити НЕ генеруються ні Claude, ні іншими ШІ; підказки системи правил (Cognitive AI Engine) можна переглянути, але в
    розмітку потрапляє лише те, що ввів / підтвердив експерт (поле suggestions_used фіксує, чи дивився він підказки);
  * метрики мовного модуля — «Немає даних», доки немає достатньої кількості перевірених записів (READINESS).

Поля: запит (знеособлений), намір, юридично значущі факти, заперечення, можливі норми, потрібні уточнення, релевантні
джерела, експертна оцінка; службові: псевдонім учасника й анотатора, джерело, статус (draft / reviewed), час.
"""
from __future__ import annotations

import hashlib
import json
import re
import secrets
import sqlite3
import time
from collections import Counter
from pathlib import Path

CONSENT_VERSION = 'consent-v26.2-uk-1'
CONSENT_TEXT = ('Я добровільно надаю текст свого запиту для наукового дослідження JuriMetrics (МАН). Текст буде знеособлено '
                'до збереження, зберігатиметься лише локально на комп\'ютері дослідника, не передаватиметься третім особам і '
                'може бути видалений на мою вимогу (за псевдонімом учасника). Я розумію, що це не юридична консультація, що мені '
                'виповнилося 18 років і що я можу припинити участь будь-коли без наслідків.')
INTENTS = ('кваліфікація діяння', 'шанси / результат справи', 'порядок дій / процедура', 'строки', 'докази',
           'відповідальність / санкція', 'оскарження', 'інше')
ANSWER_VERDICTS = ('не оцінено', 'правильна', 'частково правильна', 'неправильна')
SOURCES = ('доброволець (анкета)', 'консультація (з дозволу)', 'навчальний захід (з дозволу)')
READINESS = {'min_reviewed': 300, 'min_annotators': 2, 'min_double_annotated': 50}

# ───────────────────────── знеособлення ─────────────────────────
_RULES = [
    (re.compile(r'[\w.+-]+@[\w-]+\.[\w.-]+'), '[EMAIL]'),
    (re.compile(r'(?:\+?38)?[\s(-]*0\d{2}[\s)-]*\d{3}[\s-]*\d{2}[\s-]*\d{2}\b'), '[ТЕЛЕФОН]'),
    (re.compile(r'\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b'), '[КАРТКА]'),
    (re.compile(r'\b(?:справ[аиі]|№)\s*№?\s*\d{1,4}/\d{1,7}/\d{2,4}(?:[-/]\S+)?', re.I), '[НОМЕР_СПРАВИ]'),
    (re.compile(r'\b\d{1,4}/\d{2,7}/\d{2,4}\b'), '[НОМЕР_СПРАВИ]'),
    (re.compile(r'\b[A-ZА-ЯІЇЄ]{2}\s?\d{4}\s?[A-ZА-ЯІЇЄ]{2}\b'), '[НОМЕРНИЙ_ЗНАК]'),
    (re.compile(r'\b[A-ZА-ЯІЇЄ]{2}\s?\d{6}\b'), '[ДОКУМЕНТ]'),
    (re.compile(r'\b\d{9,10}\b'), '[НОМЕР]'),
    (re.compile(r'\b(?:народ\w*|д\.\s?н\.)\s*\d{1,2}[./]\d{1,2}[./]\d{2,4}', re.I), '[ДАТА_НАРОДЖЕННЯ]'),
    (re.compile(r'\b(?:вул(?:иця|\.)?|просп(?:ект|\.)?|пров(?:улок|\.)?|бульв(?:ар|\.)?|пл(?:оща|\.)?)\s+[^,.;\n]{2,40}?'
                r'(?:,?\s*(?:буд\.?\s*)?\d+[\w/-]*)?(?:,?\s*кв\.?\s*\d+)?(?=[,.;\n]|$)', re.I), '[АДРЕСА]'),
    (re.compile(r'\b[А-ЯІЇЄҐ]\.\s?[А-ЯІЇЄҐ]\.\s?[А-ЯІЇЄҐ][а-яіїєґ\'’]+'), '[ОСОБА]'),
    (re.compile(r'\b[А-ЯІЇЄҐ][а-яіїєґ\'’]+\s+[А-ЯІЇЄҐ]\.\s?[А-ЯІЇЄҐ]\.'), '[ОСОБА]'),
    (re.compile(r'\b[А-ЯІЇЄҐ][а-яіїєґ\'’]+(?:енко|ченко|ук|юк|чук|ський|цький|ська|цька|ов|ова|ев|ева|єв|єва|ін|іна|ич|вич|івна|ович|евич|ак|як)'
                r'\s+[А-ЯІЇЄҐ][а-яіїєґ\'’]+(?:\s+[А-ЯІЇЄҐ][а-яіїєґ\'’]+(?:ович|івна|ївна|евич|йович|ович|овна))?\b'), '[ОСОБА]'),
]
_GIVEN = re.compile(r'\b(?:Олександр\w*|Андрі\w*|Іван\w*|Петр\w*|Марі\w*|Олен\w*|Наталі\w*|Сергі\w*|Дмитр\w*|Юлі\w*|Оксан\w*|'
                    r'Тетян\w*|Володимир\w*|Віктор\w*|Ірин\w*|Анн\w*|Михайл\w*|Мико\w*|Василь?\w*|Світлан\w*)\b')


def anonymize(text: str) -> tuple[str, dict]:
    """Повертає знеособлений текст і лічильник замін за типами (для звіту, без самих значень)."""
    t = ' '.join((text or '').split())
    cnt = Counter()
    for rx, lab in _RULES:
        t, n = rx.subn(lab, t)
        if n:
            cnt[lab] += n
    t, n = _GIVEN.subn('[ІМ\'Я]', t)
    if n:
        cnt["[ІМ'Я]"] += n
    return t, dict(cnt)


def residual_pii(text: str) -> list[str]:
    """Залишкові ознаки персональних даних після знеособлення (запис з ними не зберігається)."""
    probs = []
    if re.search(r'\d{7,}', text):
        probs.append('довга послідовність цифр')
    if re.search(r'@', text):
        probs.append('символ @')
    return probs


# ───────────────────────── сховище ─────────────────────────
SCHEMA = """
CREATE TABLE IF NOT EXISTS queries(
  id INTEGER PRIMARY KEY, query_anon TEXT NOT NULL, query_sha256 TEXT NOT NULL, participant TEXT NOT NULL,
  consent_version TEXT NOT NULL, consent_at TEXT NOT NULL, source TEXT NOT NULL, created_at TEXT NOT NULL,
  anonymization TEXT, UNIQUE(query_sha256, participant));
CREATE TABLE IF NOT EXISTS annotations(
  id INTEGER PRIMARY KEY, query_id INTEGER NOT NULL REFERENCES queries(id) ON DELETE CASCADE, annotator TEXT NOT NULL,
  intent TEXT, facts TEXT, negations TEXT, norms TEXT, clarifications TEXT, sources TEXT, assessment TEXT,
  rating INTEGER, status TEXT NOT NULL DEFAULT 'draft', suggestions_used INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL, UNIQUE(query_id, annotator));
CREATE TABLE IF NOT EXISTS revocations(participant TEXT PRIMARY KEY, at TEXT NOT NULL, removed INTEGER NOT NULL);
"""
_MIGRATIONS = [("annotations", "system_answer", "TEXT"), ("annotations", "answer_verdict", "TEXT"),
               ("annotations", "answer_comment", "TEXT")]
_NORM = re.compile(r'^(КК|КУпАП|ЦК|КЗпП|СК|ЖК|ЗК|ПК|ГК|КАС|ЦПК|КПК|ГПК|ЗУ\s?[\w-]+):\d+(?:-\d+)?(?:\.\d+)?$')


def db_path(profile) -> Path:
    return Path(profile) / 'annotation' / 'queries_v261.sqlite3'


def connect(profile) -> sqlite3.Connection:
    p = db_path(profile)
    p.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(p)
    con.row_factory = sqlite3.Row
    con.execute('PRAGMA foreign_keys=ON')
    con.executescript(SCHEMA)
    for t, col, typ in _MIGRATIONS:          # V26.2: правильність відповіді системи (без втрати наявних записів)
        if col not in {r[1] for r in con.execute(f'PRAGMA table_info({t})')}:
            con.execute(f'ALTER TABLE {t} ADD COLUMN {col} {typ}')
    con.commit()
    return con


def new_pseudonym(prefix='P') -> str:
    return f'{prefix}-{secrets.token_hex(4)}'


def _now():
    return time.strftime('%Y-%m-%dT%H:%M:%S')


def add_query(con, text: str, *, participant: str, consent: bool, source: str, consent_version: str = CONSENT_VERSION) -> dict:
    if not consent:
        raise ValueError('немає добровільної згоди учасника — запит не зберігається')
    if consent_version != CONSENT_VERSION:
        raise ValueError('невідома версія тексту згоди')
    if source not in SOURCES:
        raise ValueError(f'джерело має бути одним із: {", ".join(SOURCES)}')
    if not re.fullmatch(r'P-[0-9a-f]{8}', participant or ''):
        raise ValueError('псевдонім учасника має бути згенерований інструментом (P-xxxxxxxx), а не ім\'я')
    if con.execute('SELECT 1 FROM revocations WHERE participant=?', (participant,)).fetchone():
        raise ValueError('учасник відкликав згоду — нові записи не приймаються')
    anon, stats = anonymize(text)
    if len(anon) < 10:
        raise ValueError('запит закороткий')
    res = residual_pii(anon)
    if res:
        raise ValueError('після знеособлення лишилися можливі персональні дані: ' + ', '.join(res) + ' — відредагуйте текст')
    sha = hashlib.sha256(anon.encode('utf-8')).hexdigest()
    cur = con.execute('INSERT OR IGNORE INTO queries(query_anon, query_sha256, participant, consent_version, consent_at, source, '
                      'created_at, anonymization) VALUES(?,?,?,?,?,?,?,?)',
                      (anon, sha, participant, consent_version, _now(), source, _now(), json.dumps(stats, ensure_ascii=False)))
    con.commit()
    qid = cur.lastrowid if cur.rowcount else con.execute('SELECT id FROM queries WHERE query_sha256=? AND participant=?',
                                                         (sha, participant)).fetchone()[0]
    return {'id': qid, 'query_anon': anon, 'anonymization': stats, 'duplicate': not cur.rowcount}


def _list(v) -> str:
    if isinstance(v, str):
        v = [x.strip() for x in re.split(r'[\n;]+', v) if x.strip()]
    return json.dumps(list(v or []), ensure_ascii=False)


def annotate(con, query_id: int, *, annotator: str, intent: str, facts, negations, norms, clarifications, sources,
             assessment: str, rating: int | None = None, status: str = 'draft', suggestions_used: bool = False,
             system_answer: str = '', answer_verdict: str = 'не оцінено', answer_comment: str = '') -> dict:
    if answer_verdict not in ANSWER_VERDICTS:
        raise ValueError(f'оцінка відповіді: {", ".join(ANSWER_VERDICTS)}')
    if answer_verdict != 'не оцінено' and not (system_answer or '').strip():
        raise ValueError('щоб оцінити правильність, збережіть текст відповіді JuriMetrics')
    if intent not in INTENTS:
        raise ValueError(f'намір має бути одним із: {", ".join(INTENTS)}')
    if status not in ('draft', 'reviewed'):
        raise ValueError('статус: draft або reviewed')
    if not re.fullmatch(r'A-[0-9a-f]{8}', annotator or ''):
        raise ValueError('псевдонім анотатора має бути згенерований інструментом (A-xxxxxxxx)')
    nl = json.loads(_list(norms))
    bad = [n for n in nl if not _NORM.match(n)]
    if bad:
        raise ValueError('норми записуються як «КОДЕКС:стаття», напр. КУпАП:130, КК:185 — неправильно: ' + ', '.join(bad))
    if status == 'reviewed' and not (assessment or '').strip():
        raise ValueError('для статусу reviewed потрібна експертна оцінка')
    if not con.execute('SELECT 1 FROM queries WHERE id=?', (query_id,)).fetchone():
        raise ValueError('запиту немає')
    con.execute('INSERT INTO annotations(query_id, annotator, intent, facts, negations, norms, clarifications, sources, assessment, '
                'rating, status, suggestions_used, created_at, updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?) '
                'ON CONFLICT(query_id, annotator) DO UPDATE SET intent=excluded.intent, facts=excluded.facts, '
                'negations=excluded.negations, norms=excluded.norms, clarifications=excluded.clarifications, '
                'sources=excluded.sources, assessment=excluded.assessment, rating=excluded.rating, status=excluded.status, '
                'suggestions_used=excluded.suggestions_used, updated_at=excluded.updated_at',
                (query_id, annotator, intent, _list(facts), _list(negations), json.dumps(nl, ensure_ascii=False),
                 _list(clarifications), _list(sources), (assessment or '').strip(), rating, status, int(bool(suggestions_used)),
                 _now(), _now()))
    con.execute('UPDATE annotations SET system_answer=?, answer_verdict=?, answer_comment=? WHERE query_id=? AND annotator=?',
                ((system_answer or '').strip() or None, answer_verdict, (answer_comment or '').strip() or None, query_id, annotator))
    con.commit()
    return {'query_id': query_id, 'annotator': annotator, 'status': status}


def revoke(con, participant: str) -> int:
    n = con.execute('DELETE FROM queries WHERE participant=?', (participant,)).rowcount
    con.execute('INSERT OR REPLACE INTO revocations(participant, at, removed) VALUES(?,?,?)', (participant, _now(), n))
    con.commit()
    return n


def _kappa(pairs) -> float | None:
    if not pairs:
        return None
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return round((po - pe) / (1 - pe), 3) if pe < 1 else None


def stats(con) -> dict:
    q = con.execute('SELECT count(*) FROM queries').fetchone()[0]
    rows = con.execute("SELECT query_id, annotator, intent, norms, status FROM annotations").fetchall()
    rev = [r for r in rows if r['status'] == 'reviewed']
    by_q = {}
    for r in rev:
        by_q.setdefault(r['query_id'], []).append(r)
    double = [v for v in by_q.values() if len(v) >= 2]
    kappa = _kappa([(v[0]['intent'], v[1]['intent']) for v in double])
    ann = len({r['annotator'] for r in rev})
    ready = (len(by_q) >= READINESS['min_reviewed'] and ann >= READINESS['min_annotators']
             and len(double) >= READINESS['min_double_annotated'])
    verd = Counter(r[0] for r in con.execute("SELECT answer_verdict FROM annotations WHERE status='reviewed' AND "
                                             "answer_verdict IS NOT NULL AND answer_verdict != 'не оцінено'"))
    nv = sum(verd.values())
    acc_answers = {'assessed': nv, 'verdicts': dict(verd),
                   'share_correct': round(verd.get('правильна', 0) / nv, 3) if nv else None,
                   'note': None if nv >= 30 else 'Немає даних: потрібно щонайменше 30 оцінених експертом відповідей'}
    return {'answers_assessment': acc_answers, 'queries': q, 'annotations': len(rows), 'reviewed_queries': len(by_q), 'annotators': ann,
            'double_annotated': len(double), 'intent_kappa': kappa,
            'intents': dict(Counter(r['intent'] for r in rev)), 'readiness': READINESS, 'ready_for_language_model': ready,
            'language_model_metrics': None if not ready else 'можна навчати й оцінювати (окремий крок)',
            'note': ('Немає даних для навчання мовного модуля: потрібно ≥ {min_reviewed} перевірених запитів, ≥ {min_annotators} '
                     'анотаторів, ≥ {min_double_annotated} запитів з подвійною розміткою.'.format(**READINESS) if not ready else '')}


def export(con, out: Path) -> dict:
    """Перевірені записи → JSONL (для навчання / оцінки) і файл експертної оцінки JM-FactLaw (одна норма КК / КУпАП)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = con.execute("SELECT q.id, q.query_anon, q.source, a.annotator, a.intent, a.facts, a.negations, a.norms, "
                       "a.clarifications, a.sources, a.assessment, a.rating, a.suggestions_used, a.system_answer, "
                       "a.answer_verdict, a.answer_comment FROM annotations a "
                       "JOIN queries q ON q.id=a.query_id WHERE a.status='reviewed' ORDER BY q.id, a.annotator").fetchall()
    n = fl = 0
    with open(out / 'annotated_queries_v261.jsonl', 'w', encoding='utf-8') as f, \
            open(out / 'factlaw_expert_eval.jsonl', 'w', encoding='utf-8') as g:
        for r in rows:
            d = dict(r)
            for k in ('facts', 'negations', 'norms', 'clarifications', 'sources'):
                d[k] = json.loads(d[k] or '[]')
            f.write(json.dumps(d, ensure_ascii=False) + '\n')
            n += 1
            crim = [x for x in d['norms'] if x.split(':')[0] in ('КК', 'КУпАП')]
            if len(crim) == 1:
                g.write(json.dumps({'text': d['query_anon'], 'expected': crim[0], 'annotator': d['annotator'],
                                    'source': d['source'], 'reviewed': True}, ensure_ascii=False) + '\n')
                fl += 1
    return {'annotated': n, 'factlaw_expert_eval': fl, 'dir': str(out)}
