"""Case Intelligence (v21.0) — структурована картка судового рішення з прив'язкою КОЖНОГО елемента до фрагмента тексту.

Що робить ``analyze(text)``:
  1. нормалізує текст (той самий ``clean_text``, що й рушій v20.x — тому всі позиції [start, end) збігаються);
  2. визначає структуру документа (вступна, фактичні обставини, позиції сторін, мотивувальна, резолютивна частини);
  3. реквізити (номер справи, суд, дата, суддя, форма документа, інстанція, вид провадження) — лише якщо знайдені в тексті;
  4. норми з позиціями; учасників і їхні процесуальні ролі; процесуальні обставини;
  5. твердження (``legal_facts``) з розрізненням: встановив суд / стверджує сторона / суд відхилив / фактичний опис /
     логічний висновок / невідомо — і встановлені факти (FactSheet.established);
  6. докази та їхній статус (наявний, досліджено, не досліджено, визнано недопустимим, відсутній, лише згадано);
  7. результат — ЛИШЕ з резолютивної частини (якщо її не знайдено — «не визначено», без здогадок);
  8. хронологію (дата + речення, у якому вона згадана);
  9. попередження про неповні чи суперечливі дані.

Нічого не домислюється: відсутній реквізит = порожнє значення з поясненням, а не вигадане.
``CardStore`` зберігає ОКРЕМО: незмінний початковий текст, версії автоматичного розбору та людські виправлення
(з історією й можливістю скасувати кожне)."""
from __future__ import annotations

import copy
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

from jurimetrics_ai.autonomous_engine import outcomes as oc
from jurimetrics_ai.autonomous_engine.anatomy import _PART_RES, _PERSON_RE, _PROC_RES  # noqa: PLC2701 — спільні шаблони
from jurimetrics_ai.autonomous_engine.dates import extract_dates
from jurimetrics_ai.autonomous_engine.legal_facts import (CONTEXT_UK, FALSE, TRUE, UNKNOWN, extract_facts, fact_roles,
                                                          predicate_label)
from jurimetrics_ai.autonomous_engine.norms import choose_primary_norm, extract_norms, parse_case_number
from jurimetrics_ai.autonomous_engine.profile import detect_instance, detect_proceeding
from jurimetrics_ai.autonomous_engine.sections import segment
from jurimetrics_ai.autonomous_engine.text import clean_text, split_sentences

CI_VERSION = 'ci-21.0.1'
SECTION_UK = {'header': 'Вступна частина', 'facts': 'Фактичні обставини', 'positions': 'Позиції сторін',
              'reasoning': 'Мотивувальна частина', 'dispositive': 'Резолютивна частина'}
SOURCE_UK = {'court_established': 'встановив суд', 'party_claim': 'стверджує сторона', 'court_rejected': 'суд відхилив',
             'stated_in_text': 'фактичний опис у тексті', 'implied': 'логічний висновок', 'unknown': 'невідомо'}
EV_STATUS_UK = {'present': 'наявний', 'examined': 'досліджено судом', 'not_examined': 'не досліджено',
                'rejected': 'визнано недопустимим / відхилено', 'absent': 'відсутній', 'mentioned': 'лише згадано',
                'not_mentioned': 'не згадано'}
_COURT_RE = re.compile(
    r"(?:(?:[А-ЯІЇЄҐ][\w'’-]*\s+){0,4}(?:районн|міськрайонн|міськ|окружн|апеляційн|господарськ|адміністративн|"
    r"районн\w*\s+у\s+місті)\w*\s+суд\w*(?:\s+(?:м\.\s*|міста\s+)?[А-ЯІЇЄҐ][\w'’-]+(?:\s+област\w+)?)?)|"
    r"(?:Верховн\w+\s+Суд\w*(?:\s+у\s+складі[^.,;\n]{0,80})?)|(?:Касаційн\w+\s+\w+\s+суд\w*)")
_JUDGE_RE = re.compile(r"(?:судд[яіею]|головуюч\w*\s+судд[яі]|у\s+складі\s+судді)\s*[:–-]?\s*"
                       r"([А-ЯІЇЄҐ][\w'’-]+(?:\s+[А-ЯІЇЄҐ]\.\s*[А-ЯІЇЄҐ]\.|\s+[А-ЯІЇЄҐ][\w'’-]+){0,2})")
_FORM_RE = re.compile(r"\b(ПОСТАНОВА|УХВАЛА|ВИРОК|РІШЕННЯ|ПОСТАНОВЛЕНИЕ|ОПРЕДЕЛЕНИЕ|ПРИГОВОР|РЕШЕНИЕ)\b")
_FORM_UK = {'ПОСТАНОВЛЕНИЕ': 'ПОСТАНОВА', 'ОПРЕДЕЛЕНИЕ': 'УХВАЛА', 'ПРИГОВОР': 'ВИРОК', 'РЕШЕНИЕ': 'РІШЕННЯ'}
SHORT_TEXT = 600


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec='seconds')


def _span(text: str, a: int, b: int, limit: int = 320) -> dict:
    a, b = max(0, int(a)), min(len(text), int(b))
    q = text[a:b]
    return {'start': a, 'end': b, 'quote': q if len(q) <= limit else q[:limit] + '…'}


def _sentence_at(spans: list[tuple[int, int]], pos: int) -> tuple[int, int]:
    for a, b in spans:
        if a <= pos < b:
            return a, b
    return pos, pos


def claim_source(context: str, value: str) -> str:
    if value == UNKNOWN:
        return 'unknown'
    return {'court': 'court_established', 'party': 'party_claim', 'party_rejected': 'court_rejected',
            'fact': 'stated_in_text', 'case': 'stated_in_text', 'implied': 'implied'}.get(context, 'stated_in_text')


# ───────────────────────────── аналіз ─────────────────────────────
def analyze(text: str, onto, *, meta: dict | None = None, ocr: dict | None = None) -> dict:
    meta = dict(meta or {})
    seg = segment(text or '')
    clean = seg.clean
    card: dict = {'version': CI_VERSION, 'text_len': len(clean), 'text_sha': hashlib.sha256(clean.encode()).hexdigest(),
                  'structure': [], 'requisites': {}, 'norms': [], 'participants': [], 'procedural': [], 'claims': [],
                  'established': [], 'evidence': [], 'outcome': {}, 'chronology': [], 'warnings': [], 'unknowns': [],
                  'ocr': dict(ocr or {})}
    if not clean.strip():
        card['warnings'].append({'kind': 'no_text', 'text': 'Тексту немає — автоматичний розбір неможливий.'})
        card['outcome'] = {'code': 'unknown', 'label': oc.OUTCOME_LABELS.get('unknown', 'не визначено'), 'group': 'unknown',
                           'confidence': 'none', 'basis': 'немає тексту'}
        return card
    sents = split_sentences(clean)
    # 1. структура
    for name, (a, b) in seg.spans.items():
        if b > a and clean[a:b].strip():
            card['structure'].append({'section': name, 'label': SECTION_UK.get(name, name), 'start': a, 'end': b})
    card['structure'].sort(key=lambda s: s['start'])
    header_end = seg.spans.get('header', (0, 0))[1] or min(len(clean), 1500)
    head = clean[:max(header_end, min(len(clean), 1500))]
    # 2. норми
    norms = extract_norms(clean)
    prim = choose_primary_norm(norms)
    seen = set()
    for n in norms:
        key = (n.code, n.article, n.part, n.start)
        if key in seen:
            continue
        seen.add(key)
        item = {'label': n.label(), 'code': n.code, 'article': n.article, 'part': n.part, 'point': n.point,
                'primary': bool(prim and n.key == prim.key), 'section': _section_of(seg, n.start)}
        item.update(_span(clean, n.start, n.end))
        card['norms'].append(item)
    # 3. реквізити (лише знайдене в тексті; інакше — порожньо з поясненням)
    req = card['requisites']
    nums = parse_case_number(head) or parse_case_number(clean[:4000])
    if nums:
        pos = clean.find(nums[0])
        req['case_number'] = {'value': nums[0], **(_span(clean, pos, pos + len(nums[0])) if pos >= 0 else {})}
    m = _COURT_RE.search(head)
    if m:
        req['court'] = {'value': re.sub(r'\s+', ' ', m.group(0)).strip(), **_span(clean, m.start(), m.end())}
    ds = [d for d in extract_dates(head, limit=20)]
    if ds:
        d = ds[0]
        req['decision_date'] = {'value': d.iso(), **_span(clean, d.start, d.end)}
    m = _JUDGE_RE.search(head)
    if m:
        req['judge'] = {'value': m.group(1).strip(), **_span(clean, m.start(1), m.end(1))}
    m = _FORM_RE.search(head)
    if m:
        req['form'] = {'value': _FORM_UK.get(m.group(1), m.group(1)), **_span(clean, m.start(), m.end())}
    court_v = (req.get('court') or {}).get('value') or meta.get('court', '')
    req['instance'] = {'value': detect_instance(court_v, clean[:3000]), 'basis': 'назва суду / формулювання вступу'}
    req['proceeding'] = {'value': detect_proceeding(clean, norms), 'basis': 'кодекс основної норми та формулювання'}
    for key, label in (('case_number', 'номер справи'), ('court', 'суд'), ('decision_date', 'дату рішення')):
        if key not in req:
            mv = meta.get(key) or ''
            if mv:
                req[key] = {'value': mv, 'basis': 'метадані імпорту (у тексті не знайдено)'}
            card['warnings'].append({'kind': 'missing_requisite', 'field': key,
                                     'text': f'У тексті не знайдено {label}' + (' — взято з метаданих.' if mv else '.')})
    # 4. учасники та процесуальні обставини
    for key, label, rx in _PART_RES:
        hits = list(rx.finditer(clean))
        if hits:
            a, b = _sentence_at(sents, hits[0].start())
            card['participants'].append({'role': key, 'label': label, 'count': len(hits), 'mention': hits[0].group(0),
                                         **_span(clean, a, b)})
    persons = sorted({m.group(0) for m in _PERSON_RE.finditer(clean)})
    if persons:
        card['participants'].append({'role': 'anonymized', 'label': 'знеособлені особи', 'count': len(persons),
                                     'mention': ', '.join(persons[:8]), 'start': 0, 'end': 0, 'quote': ''})
    for key, label, rx in _PROC_RES:
        mm = rx.search(clean)
        if mm:
            a, b = _sentence_at(sents, mm.start())
            card['procedural'].append({'key': key, 'label': label, 'section': _section_of(seg, mm.start()), **_span(clean, a, b)})
    # 5. твердження і встановлені факти
    sheet = extract_facts(clean, onto, kind='document', sentence_roles=fact_roles(seg))
    for i, c in enumerate(sheet.claims):
        if not c.quote:
            continue
        src = claim_source(c.context, c.value)
        card['claims'].append({'id': f'c{i}', 'predicate': c.predicate, 'concept': c.concept,
                               'label': predicate_label(c.predicate, onto), 'value': c.value, 'source': src,
                               'source_label': SOURCE_UK[src], 'context': CONTEXT_UK.get(c.context, c.context),
                               'modality': c.modality, 'negated': c.negated, 'section': _section_of(seg, c.start),
                               'note': c.note, **_span(clean, c.start, c.end)})
    for pred in sheet.predicates():
        if pred.endswith('.not_examined'):
            continue
        fv = sheet.established(pred)
        if fv.value in (TRUE, FALSE) and fv.claims:
            best = fv.claims[0]
            card['established'].append({'predicate': pred, 'label': predicate_label(pred, onto), 'value': fv.value,
                                        'source': claim_source(best.context, fv.value), **_span(clean, best.start, best.end)})
        raw = sheet.value(pred, family=False)
        if raw.note.startswith('суперечлив'):
            card['warnings'].append({'kind': 'conflict', 'predicate': pred,
                                     'text': f'Суперечливі твердження в тексті: {predicate_label(pred, onto)} — {raw.note}',
                                     'spans': [[x.start, x.end] for x in (raw.claims + raw.others)[:4]]})
        elif fv.value == UNKNOWN and raw.value in (TRUE, FALSE) and raw.claims and \
                all(x.context in ('party', 'party_rejected') for x in raw.claims):
            card['unknowns'].append({'predicate': pred, 'label': predicate_label(pred, onto),
                                     'note': 'лише твердження сторони (або відхилене судом) — не встановлений факт'})
    # 6. докази
    for cid in sheet.evidence_concepts():
        cobj = onto.get(cid)
        st = sheet.evidence_state(cid)
        stp = sheet.evidence_state(cid, allow_party=True)
        first = next((x for x in sheet.claims if x.concept == cid and x.quote), None)
        cl = (st['claims'] or [{}])[0] if st['claims'] else None
        a, b = (cl['start'], cl['end']) if cl else ((first.start, first.end) if first else (0, 0))
        card['evidence'].append({'concept': cid, 'label': cobj.label if cobj else cid, 'status': st['state'],
                                 'status_label': EV_STATUS_UK.get(st['state'], st['state']), 'handling': st['handling'],
                                 'existence': st['existence'], 'party_only': bool(stp.get('party_only')) and st['state'] == 'mentioned',
                                 'source': claim_source(cl['context'], TRUE) if cl else 'unknown', **_span(clean, a, b)})
    # 7. результат — лише з резолютивної частини
    card['outcome'] = _outcome(seg, clean, sents)
    if card['outcome']['code'] == 'unknown':
        card['warnings'].append({'kind': 'no_outcome', 'text': card['outcome']['basis']})
    mo = meta.get('outcome_field') or ''
    if mo and card['outcome']['code'] != 'unknown':
        fo = oc.classify_field(mo)
        if fo.code not in ('unknown', card['outcome']['code']):
            card['warnings'].append({'kind': 'outcome_mismatch', 'text': f'Результат у метаданих («{mo}») не збігається з '
                                                                        f'резолютивною частиною ({card["outcome"]["label"]}).'})
    # 8. хронологія
    for d in extract_dates(clean, limit=80):
        a, b = _sentence_at(sents, d.start)
        card['chronology'].append({'date': d.iso(), 'mention': d.text, 'section': _section_of(seg, d.start),
                                   'is_decision_date': bool(req.get('decision_date', {}).get('start') == d.start),
                                   **_span(clean, a, b, limit=240)})
    card['chronology'].sort(key=lambda e: (e['date'], e['start']))
    # 9. неповнота
    if len(clean) < SHORT_TEXT:
        card['warnings'].append({'kind': 'short', 'text': f'Текст короткий ({len(clean)} симв.) — імовірно, лише опис або '
                                                          'метадані; висновки щодо обставин ненадійні.'})
    if not seg.dispositive_found:
        card['warnings'].append({'kind': 'no_dispositive', 'text': 'Резолютивну частину не знайдено.'})
    if not card['norms']:
        card['warnings'].append({'kind': 'no_norms', 'text': 'Правових норм у тексті не знайдено.'})
    if ocr and ocr.get('used'):
        card['warnings'].insert(0, {'kind': 'ocr', 'text': 'Текст отримано через OCR — можливі помилки розпізнавання '
                                                            f'(середня впевненість {ocr.get("confidence", "невідома")}). '
                                                            'Звірте ключові фрагменти з оригіналом.'})
    return card


def _section_of(seg, pos: int) -> str:
    for name, (a, b) in seg.spans.items():
        if a <= pos < b:
            return name
    return ''


def _outcome(seg, clean: str, sents) -> dict:
    if not seg.dispositive_found:
        return {'code': 'unknown', 'label': oc.OUTCOME_LABELS.get('unknown', 'не визначено'), 'group': 'unknown',
                'confidence': 'none', 'basis': 'Резолютивну частину не знайдено — результат не визначено (без здогадок).'}
    a0, b0 = seg.spans['dispositive']
    disp = clean[a0:b0]
    whole = oc.classify_text(disp, before=clean[:a0][-12000:])
    span = None
    for a, b in sents:
        if a < a0 or a >= b0:
            continue
        o = oc.classify_text(clean[a:b])
        if o.code == whole.code and o.code not in ('unknown', 'other'):
            span = (a, b)
            break
    if span is None:
        span = (a0, min(b0, a0 + 400))
    out = {'code': whole.code, 'label': whole.label, 'group': whole.stat_group, 'confidence': whole.confidence,
           'ground': getattr(whole, 'ground', '') or '', 'basis': 'резолютивна частина', **_span(clean, *span)}
    if whole.code in ('unknown', 'other'):
        out['basis'] = 'Резолютивну частину знайдено, але результат не розпізнано — потрібна ручна перевірка.'
    return out


# ───────────────────────────── отримання тексту ─────────────────────────────
def extract_text(path: str | Path, *, ocr_fn=None) -> tuple[str, dict]:
    """Текст із PDF / DOCX / TXT / HTML / RTF. Для PDF без текстового шару — необов'язковий OCR (якщо доступний)."""
    from jurimetrics_ai.autonomous_engine.importer import bytes_to_text
    p = Path(path)
    data = p.read_bytes()
    info = {'name': p.name, 'kind': p.suffix.casefold().lstrip('.'), 'ocr': {'used': False}}
    text = clean_text(bytes_to_text(p.name, data))
    if p.suffix.casefold() == '.pdf' and len(text.strip()) < 200:
        fn = ocr_fn or ocr_pdf
        res = fn(data)
        if res.get('ok'):
            text = clean_text(res['text'])
            info['ocr'] = {'used': True, 'confidence': res.get('confidence', 'невідома'), 'engine': res.get('engine', '')}
        else:
            info['ocr'] = {'used': False, 'available': False, 'message': res.get('message', '')}
    return text, info


def ocr_available() -> tuple[bool, str]:
    try:
        import pytesseract  # type: ignore  # noqa: F401
        import pypdfium2  # type: ignore  # noqa: F401
    except Exception:  # noqa: BLE001
        return False, ('OCR не встановлено. Необов\'язково: pip install pytesseract pypdfium2 і програма Tesseract OCR '
                       'з мовними пакетами ukr/rus (окремо від мінімальної збірки).')
    try:
        import pytesseract  # type: ignore
        pytesseract.get_tesseract_version()
    except Exception as exc:  # noqa: BLE001
        return False, f'Пакет pytesseract є, але програма Tesseract недоступна: {exc}'
    return True, ''


def ocr_pdf(data: bytes, *, lang: str = 'ukr+rus', max_pages: int = 60) -> dict:
    ok, msg = ocr_available()
    if not ok:
        return {'ok': False, 'message': msg}
    import io

    import pypdfium2  # type: ignore
    import pytesseract  # type: ignore
    pdf = pypdfium2.PdfDocument(io.BytesIO(data))
    texts, confs = [], []
    for i in range(min(len(pdf), max_pages)):
        img = pdf[i].render(scale=2).to_pil()
        d = pytesseract.image_to_data(img, lang=lang, output_type=pytesseract.Output.DICT)
        confs += [float(c) for c in d.get('conf', []) if str(c) not in ('-1', '')]
        texts.append(pytesseract.image_to_string(img, lang=lang))
    conf = f'{sum(confs) / len(confs):.0f}/100' if confs else 'невідома'
    return {'ok': True, 'text': '\n'.join(texts), 'confidence': conf, 'engine': 'Tesseract (локально)'}


# ───────────────────────────── сховище карток ─────────────────────────────
def _get_path(obj, path: str):
    cur = obj
    for part in path.split('.'):
        cur = cur[int(part)] if isinstance(cur, list) else cur[part]
    return cur


def _set_path(obj, path: str, value) -> None:
    parts = path.split('.')
    cur = obj
    for part in parts[:-1]:
        cur = cur[int(part)] if isinstance(cur, list) else cur.setdefault(part, {})
    last = parts[-1]
    if isinstance(cur, list):
        cur[int(last)] = value
    else:
        cur[last] = value


class CardStore:
    """Картки справ: текст (незмінний) · автоматичні розбори (версії) · людські виправлення (журнал з відкатом)."""

    EDIT_OPS = ('set', 'add', 'reject', 'confirm')

    def __init__(self, storage, onto):
        self.storage = storage
        self.onto = onto

    def create(self, text: str, *, title: str = '', source: dict | None = None, case_id: int | None = None,
               meta: dict | None = None, user_id: int = 0) -> int:
        source = dict(source or {})
        clean = clean_text(text or '')
        card = analyze(clean, self.onto, meta=meta, ocr=source.get('ocr'))
        sha = hashlib.sha256(clean.encode()).hexdigest()
        title = title or (card['requisites'].get('case_number', {}).get('value') or source.get('name') or 'Документ')
        with self.storage.tx() as db:
            cur = db.execute('INSERT INTO rx_cards(user_id,case_id,title,source_json,text,text_sha,created_at,updated_at) '
                             'VALUES(?,?,?,?,?,?,?,?)', (user_id, case_id, title[:200], json.dumps(source, ensure_ascii=False),
                                                         clean, sha, now(), now()))
            cid = cur.lastrowid
            db.execute('INSERT INTO rx_card_auto(card_id,algo_version,auto_json,created_at) VALUES(?,?,?,?)',
                       (cid, CI_VERSION, json.dumps(card, ensure_ascii=False), now()))
        return cid

    def create_from_case(self, engine, case_id: int, *, user_id: int = 0) -> int:
        row = engine.storage.get_case(case_id, with_text=True)
        if row is None:
            raise ValueError(f'Справу #{case_id} не знайдено.')
        meta = {k: row.get(k, '') for k in ('case_number', 'court', 'decision_date', 'outcome_field')}
        src = {'kind': 'corpus', 'case_id': case_id, 'verification': row.get('verification', ''),
               'is_demo': bool(row.get('is_demo')), 'source_url': row.get('source_url', '')}
        return self.create(row.get('text') or '', title=row.get('case_number') or f'Справа #{case_id}', source=src,
                           case_id=case_id, meta=meta, user_id=user_id)

    def _require_owner(self, card_id: int, user_id: int | None) -> None:
        """Reject direct access to another local profile's card, even if its ID is known."""
        if user_id is None:
            return  # trusted migration / existing internal callers
        row = self.storage.read().execute('SELECT user_id FROM rx_cards WHERE id=?', (card_id,)).fetchone()
        if row is None:
            raise KeyError(card_id)
        if int(row[0]) != int(user_id):
            raise PermissionError('Ця картка належить іншому користувачу.')

    def text(self, card_id: int, *, user_id: int | None = None) -> str:
        self._require_owner(card_id, user_id)
        r = self.storage.read().execute('SELECT text FROM rx_cards WHERE id=?', (card_id,)).fetchone()
        if r is None:
            raise KeyError(card_id)
        return r[0]

    def info(self, card_id: int, *, user_id: int | None = None) -> dict:
        self._require_owner(card_id, user_id)
        r = self.storage.read().execute('SELECT * FROM rx_cards WHERE id=?', (card_id,)).fetchone()
        if r is None:
            raise KeyError(card_id)
        d = dict(r)
        d['source'] = json.loads(d.pop('source_json') or '{}')
        return d

    def cards(self, user_id: int | None = None, limit: int = 200) -> list[dict]:
        q = 'SELECT id,user_id,case_id,title,text_sha,created_at,updated_at FROM rx_cards'
        args: tuple = ()
        if user_id is not None:
            q += ' WHERE user_id=?'
            args = (user_id,)
        return [dict(r) for r in self.storage.read().execute(q + ' ORDER BY id DESC LIMIT ?', args + (limit,))]

    def auto(self, card_id: int, version: int | None = None, *, user_id: int | None = None) -> dict:
        self._require_owner(card_id, user_id)
        rows = self.storage.read().execute('SELECT id,algo_version,auto_json,created_at FROM rx_card_auto WHERE card_id=? '
                                           'ORDER BY id', (card_id,)).fetchall()
        if not rows:
            raise KeyError(card_id)
        r = rows[-1] if version is None else rows[version]
        d = json.loads(r['auto_json'])
        d['_auto_id'], d['_auto_count'] = r['id'], len(rows)
        return d

    def edits(self, card_id: int, *, include_reverted: bool = True, user_id: int | None = None) -> list[dict]:
        self._require_owner(card_id, user_id)
        q = 'SELECT * FROM rx_card_edits WHERE card_id=?' + ('' if include_reverted else ' AND reverted=0') + ' ORDER BY id'
        out = []
        for r in self.storage.read().execute(q, (card_id,)):
            d = dict(r)
            d['old'], d['new'] = json.loads(d.pop('old_json')), json.loads(d.pop('new_json'))
            out.append(d)
        return out

    def effective(self, card_id: int, *, user_id: int | None = None) -> dict:
        self._require_owner(card_id, user_id)
        """Автоматичний розбір + чинні людські виправлення (автоматичний результат не перезаписується)."""
        card = copy.deepcopy(self.auto(card_id))
        card['human_edits'] = 0
        for e in self.edits(card_id, include_reverted=False):
            self._apply(card, e)
            card['human_edits'] += 1
        return card

    def _apply(self, card: dict, e: dict) -> None:
        op, path, val = e['op'], e['path'], e['new']
        if op == 'set':
            _set_path(card, path, val)
            if path == 'outcome.code':
                # A corrected classification must not retain the OLD visible label/group/ground.
                from jurimetrics_ai.autonomous_engine.outcomes import OUTCOME_LABELS
                outcome = card['outcome']
                outcome['label'] = OUTCOME_LABELS.get(val, str(val))
                outcome['group'] = val
                outcome['ground'] = ''
                outcome['basis'] = 'виправлено користувачем; перевірте текст рішення'
                outcome['confidence'] = 'human'
            card.setdefault('_human_fields', []).append(path)
        elif op == 'add':
            item = dict(val or {})
            item['origin'] = 'human'
            _get_path(card, path).append(item)
        elif op in ('reject', 'confirm'):
            item = _get_path(card, path)
            if isinstance(item, dict):
                item['human'] = 'rejected' if op == 'reject' else 'confirmed'
                if e.get('note'):
                    item['human_note'] = e['note']

    def edit(self, card_id: int, op: str, path: str, value=None, *, note: str = '', user_id: int = 0) -> int:
        if op not in self.EDIT_OPS:
            raise ValueError(f'Невідома операція виправлення: {op}')
        card = self.effective(card_id, user_id=user_id)
        try:
            old = _get_path(card, path)
        except (KeyError, IndexError, ValueError, TypeError):
            if op != 'set':
                raise ValueError(f'Шлях «{path}» відсутній у картці.') from None
            old = None
        if op == 'add' and not isinstance(old, list):
            raise ValueError(f'«{path}» — не перелік; додати елемент неможливо.')
        if op == 'add':
            text = self.text(card_id)
            v = dict(value or {})
            if 'start' in v and 'end' in v:          # фрагмент, позначений людиною, — дослівно з тексту
                a, b = int(v['start']), int(v['end'])
                if not (0 <= a < b <= len(text)):
                    raise ValueError('Фрагмент поза межами тексту.')
                v['quote'] = text[a:b]
            value = v
        with self.storage.tx() as db:
            cur = db.execute('INSERT INTO rx_card_edits(card_id,user_id,op,path,old_json,new_json,note,created_at) '
                             'VALUES(?,?,?,?,?,?,?,?)', (card_id, user_id, op, path, json.dumps(old, ensure_ascii=False),
                                                         json.dumps(value, ensure_ascii=False), note, now()))
            db.execute('UPDATE rx_cards SET updated_at=? WHERE id=?', (now(), card_id))
        return cur.lastrowid

    def revert(self, card_id: int, edit_id: int, *, user_id: int | None = None) -> None:
        self._require_owner(card_id, user_id)
        with self.storage.tx() as db:
            n = db.execute('UPDATE rx_card_edits SET reverted=1 WHERE id=? AND card_id=?', (edit_id, card_id)).rowcount
        if not n:
            raise KeyError(edit_id)

    def reanalyze(self, card_id: int, *, user_id: int | None = None) -> dict:
        self._require_owner(card_id, user_id)
        """Нова версія автоматичного розбору (попередні версії й людські виправлення зберігаються)."""
        info = self.info(card_id)
        card = analyze(info['text'], self.onto, ocr=info['source'].get('ocr'))
        with self.storage.tx() as db:
            db.execute('INSERT INTO rx_card_auto(card_id,algo_version,auto_json,created_at) VALUES(?,?,?,?)',
                       (card_id, CI_VERSION, json.dumps(card, ensure_ascii=False), now()))
        return card

    def history(self, card_id: int, *, user_id: int | None = None) -> list[dict]:
        self._require_owner(card_id, user_id)
        out = [{'kind': 'auto', 'at': r['created_at'], 'text': f'Автоматичний розбір {r["algo_version"]}'}
               for r in self.storage.read().execute('SELECT algo_version, created_at FROM rx_card_auto WHERE card_id=? ORDER BY id',
                                                    (card_id,))]
        for e in self.edits(card_id):
            out.append({'kind': 'edit', 'id': e['id'], 'at': e['created_at'], 'reverted': bool(e['reverted']),
                        'text': f'{e["op"]} {e["path"]}' + (f' — {e["note"]}' if e['note'] else '') +
                                (' (скасовано)' if e['reverted'] else '')})
        return out

    def query_text(self, card_id: int, *, user_id: int | None = None) -> str:
        self._require_owner(card_id, user_id)
        """Текст для пошуку схожих: фактичні обставини та мотивування (без вступу і резолютивної частини)."""
        text = self.text(card_id)
        card = self.effective(card_id)
        parts = [text[s['start']:s['end']] for s in card['structure'] if s['section'] in ('facts', 'positions', 'reasoning')]
        return '\n'.join(parts) if parts and sum(map(len, parts)) > 200 else text
