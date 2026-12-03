"""Анатомія юридичного тексту (v20.3): окремо норми, факти, учасники, докази, процесуальні дії, рішення,
мотивування, посилання на законодавство, хронологія, заперечення та невідомі обставини (uk / ru).

Працює поверх наявних складників (``sections.segment``, онтологія з статусами, ``norms``, ``dates``, ``outcomes``) —
це не окремий AI, а структурований розбір того, що вже розпізнає рушій.

Статуси доказів НЕ ототожнюються:
  * ``absent``        — доказу немає (заперечено: «відеозапису немає», «свідків не допитано»);
  * ``not_mentioned`` — доказ у тексті не згадано (невідомо — це НЕ «відсутній»);
  * ``present``       — доказ є;
  * ``not_examined``  — доказ є, але його не досліджено («відеозапис у судовому засіданні не досліджувався»);
  * ``inadmissible``  — доказ визнано недопустимим.
Уточнення (``not_examined`` / ``inadmissible``) визначаються евристично за реченням, у якому згадано доказ,
і позначаються як автоматична оцінка.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from .dates import extract_dates
from .norms import extract_norms
from .ontology import Ontology, ROLE_UK
from .ontology_data import NORM_CONCEPT_HINTS
from .sections import segment
from .text import clean_text, split_sentences

QUALIFIER_UK = {'present': 'є', 'absent': 'відсутній / заперечено', 'not_mentioned': 'не згадано (невідомо)',
                'not_examined': 'є, але не досліджено', 'inadmissible': 'визнано недопустимим', 'uncertain': 'невизначено',
                # v20.4: стани з тристанових фактів
                'examined': 'суд дослідив', 'rejected': 'суд відхилив / визнав недопустимим',
                'mentioned': 'згадано (наявність не встановлено)', 'conflict': 'суперечливі відомості'}

_INADMISSIBLE = re.compile(
    r"недопустим\w*(?:\s+\w+){0,2}\s+доказ|визна\w*[^.;!?]{0,80}недопустим|не\s+може\s+бути\s+покладен\w*\s+в\s+основу|"
    r"отриман\w*\s+(?:з|із)\s+(?:істотним\s+)?порушенням|неналежн\w*\s+(?:та|і|й)\s+недопустим|"
    r"недопустим\w*\s+доказательств|признан\w*[^.;!?]{0,80}недопустим|не\s+может\s+быть\s+положен\w*\s+в\s+основу|"
    r"получен\w*\s+с\s+(?:существенным\s+)?нарушением|inadmissible", re.I)
_NOT_EXAMINED = re.compile(
    r"не\s+(?:був|була|було|були)\s+досліджен|не\s+досліджува|не\s+досліджен|не\s+дослідив\w*|суд\s+(?:\w+\s+){0,2}не\s+дослід|"
    r"недосліджен|не\s+переглядал|не\s+переглядав|не\s+переглянув\w*|"
    r"не\s+(?:був|була|було|були)\s+переглянут|не\s+переглянут|не\s+оглядал|не\s+відтворювал|не\s+(?:був|була|було)\s+оглянут|"
    r"не\s+исследова|не\s+был\w*\s+исследова|не\s+просматрива|не\s+был\w*\s+просмотр|not\s+examined", re.I)

PARTICIPANTS = [
    ('driver', 'водій', r"водi?ї?[йяюєі]\w*|водител\w*"),
    ('police', 'поліцейський / інспектор', r"поліцейськ\w*|працівник\w*\s+поліції|інспектор\w*|патрульн\w*|полицейск\w*|сотрудник\w*\s+полиции|инспектор\w*"),
    ('witness', 'свідок', r"свідк\w*|свідок|свидетел\w*"),
    ('attesting', 'понятий', r"понят\w*"),
    ('defense', 'захисник / адвокат', r"захисник\w*|адвокат\w*|защитник\w*"),
    ('victim', 'потерпілий', r"потерпіл\w*|потерпевш\w*"),
    ('accused', 'обвинувачений / підозрюваний / особа, що притягається', r"обвинувачен\w*|підозрюван\w*|обвиняем\w*|подозреваем\w*|"
                                                                       r"особ\w*,?\s+(?:яка|що)\s+притяга\w*|лиц\w*,?\s+привлекаем\w*"),
    ('prosecutor', 'прокурор', r"прокурор\w*"),
    ('judge', 'суддя', r"судд[яіею]\w*|судья\w*|судье\w*"),
    ('expert', 'експерт / лікар', r"експерт\w*|лікар\w*|эксперт\w*|врач\w*"),
    ('plaintiff', 'позивач', r"позивач\w*|истец\w*|истца\w*"),
    ('defendant', 'відповідач', r"відповідач\w*|ответчик\w*"),
]
_PART_RES = [(k, label, re.compile(r'(?<![\w])(?:' + pat + r')', re.I)) for k, label, pat in PARTICIPANTS]
_PERSON_RE = re.compile(r'\b(?:ОСОБА|ОСОБИ|ЛИЦО|PERSON)_\d+\b')

PROCEDURAL = [
    ('protocol', 'складено протокол', r"склад\w*\s+(?:адміністративн\w+\s+)?протокол|протокол\w*\s+(?:було\s+)?складен\w*|составлен\w*\s+протокол"),
    ('suspension', 'відсторонено від керування', r"відсторон\w*\s+від\s+керуван|отстранен\w*\s+от\s+управлен"),
    ('referral', 'направлено на огляд', r"направ\w*\s+на\s+(?:медичн\w+\s+)?огляд|направ\w*\s+на\s+освидетельствован"),
    ('exam', 'проведено огляд / тест', r"огляд\w*\s+(?:було\s+)?проведен|проведен\w*\s+огляд|пройш\w*\s+огляд|освидетельствован\w*\s+проведен"),
    ('detention', 'затримання', r"затрима\w*|задержан\w*"),
    ('hearing_postponed', 'розгляд відкладено', r"(?:розгляд|судове\s+засідання)\s+(?:справи\s+)?відклад\w*|отложен\w*\s+рассмотрен"),
    ('expertise', 'призначено експертизу', r"призначи\w*\s+(?:\w+\s+)?експертиз|назначи\w*\s+(?:\w+\s+)?экспертиз"),
    ('interrogation', 'допит', r"допита\w*|допит\w*|допрош\w*"),
    ('appeal', 'апеляційна скарга', r"апеляційн\w+\s+скарг\w*|апелляционн\w+\s+жалоб\w*"),
    ('motion', 'клопотання', r"клопотан\w*|ходатайств\w*"),
    ('suspicion', 'повідомлено про підозру', r"повідомлен\w*\s+про\s+підозру|уведомлен\w*\s+о\s+подозрении"),
    ('measure', 'запобіжний захід', r"запобіжн\w+\s+зах[іо]д|мер\w*\s+пресечения"),
    ('examination_evidence', 'досліджено докази', r"досліди\w*\s+(?:матеріали|докази)|дослідивши|исследова\w*\s+(?:материалы|доказательства)"),
    ('attached', 'долучено до матеріалів', r"долуч\w*\s+до\s+матеріалів|приобщ\w*\s+к\s+материалам"),
]
_PROC_RES = [(k, label, re.compile(r'(?<![\w])(?:' + pat + r')', re.I)) for k, label, pat in PROCEDURAL]

_ACTS_RE = re.compile(
    r"(?:Закон\w*\s+України\s+[«\"“]?(?:Про|про)\s+[^»\"”.;]{3,80}[»\"”]?|Конституці\w+\s+України|Правил\w*\s+дорожнього\s+руху|\bПДР\b|"
    r"Інструкці\w+\s+[^.;]{3,90}|Порядк\w+\s+(?:направлення|проведення|огляду)[^.;]{0,80}|Конвенці\w+\s+про\s+захист\s+прав\s+людини[^.;]{0,40}|"
    r"постанов\w+\s+Пленуму\s+[^.;]{3,80}|Кодекс\w*\s+[^.;]{3,60}|Закон\w*\s+Украин\w*\s+[«\"“]?[Оо]\s+[^»\"”.;]{3,80}[»\"”]?|"
    r"Правил\w*\s+дорожного\s+движения)")


def evidence_qualifier(sentence: str) -> str:
    """'' | 'inadmissible' | 'not_examined' для речення, у якому згадано доказ."""
    s = sentence or ''
    if _INADMISSIBLE.search(s):
        return 'inadmissible'
    if _NOT_EXAMINED.search(s):
        return 'not_examined'
    return ''


def qualifiers_for_mentions(text: str, mentions, onto: Ontology, sentence_spans=None) -> dict[str, str]:
    """Уточнення статусу для доказів, згаданих як наявні (status asserted)."""
    spans = sentence_spans if sentence_spans is not None else split_sentences(text)
    out: dict[str, str] = {}
    for m in mentions:
        c = onto.get(m.concept)
        if c is None or c.role != 'evidence' or m.status != 'asserted':
            continue
        sent = next(((a, b) for a, b in spans if a <= m.start < b), None)
        if sent is None:
            continue
        q = evidence_qualifier(text[sent[0]:sent[1]])
        if q and (out.get(m.concept) != 'inadmissible'):
            out[m.concept] = q
    return out


def evidence_status(concept_state: dict | None) -> str:
    """Підсумковий статус доказу для показу й статистики (п'ять значень, невідоме ≠ відсутнє)."""
    if not concept_state:
        return 'not_mentioned'
    q = concept_state.get('qualifier') or ''
    if q in ('inadmissible', 'not_examined'):
        return q
    st = concept_state.get('status')
    if st == 'asserted':
        return 'present'
    if st == 'negated':
        return 'absent'
    return 'uncertain'


@dataclass
class Anatomy:
    kind: str = 'document'                 # document | prompt
    norms: list = field(default_factory=list)
    facts: list = field(default_factory=list)
    participants: list = field(default_factory=list)
    evidence: list = field(default_factory=list)
    procedure: list = field(default_factory=list)
    decision: dict = field(default_factory=dict)
    reasoning: list = field(default_factory=list)
    legislation: list = field(default_factory=list)
    chronology: list = field(default_factory=list)
    negations: list = field(default_factory=list)
    unknowns: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    claims: list = field(default_factory=list)    # v20.4: твердження з дослівними фрагментами тексту

    def to_dict(self) -> dict:
        return asdict(self)

    def summary_lines(self) -> list[str]:
        out = []
        if self.norms:
            out.append('Норми: ' + '; '.join(n['label'] for n in self.norms[:8]))
        if self.facts:
            out.append('Факти: ' + '; '.join(f[:120] for f in self.facts[:8]))
        if self.participants:
            out.append('Учасники: ' + ', '.join(f'{p["label"]} ({p["count"]})' for p in self.participants))
        if self.evidence:
            out.append('Докази: ' + '; '.join(f'{e["label"]} — {QUALIFIER_UK.get(e["status"], e["status"])}' for e in self.evidence))
        if self.procedure:
            out.append('Процесуальні дії: ' + ', '.join(p['label'] for p in self.procedure))
        if self.decision:
            out.append('Рішення суду: ' + self.decision.get('label', ''))
        if self.chronology:
            out.append('Хронологія: ' + '; '.join(f'{c["date"]} — {c["text"][:60]}' for c in self.chronology[:6]))
        if self.negations:
            out.append('Заперечено / відсутнє: ' + ', '.join(n['label'] for n in self.negations))
        if self.unknowns:
            out.append('Не згадано / невідомо: ' + ', '.join(u['label'] for u in self.unknowns))
        return out


def _participants(text: str) -> list[dict]:
    out = []
    for key, label, rx in _PART_RES:
        hits = rx.findall(text)
        if hits:
            out.append({'key': key, 'label': label, 'count': len(hits)})
    persons = sorted(set(_PERSON_RE.findall(text)))
    if persons:
        out.append({'key': 'anonymized', 'label': 'знеособлені особи: ' + ', '.join(persons[:6]), 'count': len(persons)})
    return out


def _procedure(text: str) -> list[dict]:
    out = []
    for key, label, rx in _PROC_RES:
        m = rx.search(text)
        if m:
            a = max(0, m.start() - 60)
            out.append({'key': key, 'label': label, 'snippet': text[a:m.end() + 60].replace('\n', ' ').strip()})
    return out


def _legislation(text: str) -> list[dict]:
    seen, out = set(), []
    for n in extract_norms(text):
        label = n.label()
        if label not in seen:
            seen.add(label)
            out.append({'kind': 'norm', 'label': label})
    for m in _ACTS_RE.finditer(text):
        label = re.sub(r'\s+', ' ', m.group(0)).strip()[:120]
        if label.casefold() not in seen:
            seen.add(label.casefold())
            out.append({'kind': 'act', 'label': label})
    return out[:40]


def _chronology(text: str) -> list[dict]:
    spans = split_sentences(text)
    out = []
    for d in extract_dates(text, limit=40):
        pos = getattr(d, 'start', None)
        snippet = ''
        if pos is not None:
            sent = next(((a, b) for a, b in spans if a <= pos < b), None)
            if sent:
                snippet = text[sent[0]:sent[1]].replace('\n', ' ').strip()
        out.append({'date': d.iso(), 'text': snippet[:200]})
    uniq = {}
    for e in out:
        uniq.setdefault((e['date'], e['text']), e)
    return sorted(uniq.values(), key=lambda e: e['date'])


def analyze_document(text: str, onto: Ontology, *, profile=None) -> Anatomy:
    """Розбір повного тексту рішення (для картки справи й «Розпізнаних фактів»)."""
    from . import outcomes as oc
    text = clean_text(text or '')
    an = Anatomy(kind='document')
    if not text.strip():
        an.notes.append('Повного тексту немає — розбір неможливий (лише метадані).')
        return an
    seg = segment(text)
    an.facts = [s.text.strip() for s in seg.sentences if s.role in ('fact',) and s.section in ('facts', 'header', 'positions')][:40]
    an.reasoning = [s.text.strip() for s in seg.sentences if s.role == 'court' or s.section == 'reasoning'][:30]
    an.participants = _participants(text)
    an.procedure = _procedure(text)
    an.legislation = _legislation(text)
    an.norms = [x for x in an.legislation if x['kind'] == 'norm']
    an.chronology = _chronology(seg.section_text('facts') or text[:20000])
    _, mentions = onto.find(text)
    from .legal_facts import FactSheet, extract_facts
    data = getattr(profile, 'facts', None) if profile is not None else None
    if isinstance(data, dict) and data.get('claims') is not None and data.get('text_len') == len(seg.clean):
        sheet = FactSheet.from_compact(data, onto)
    else:
        from .legal_facts import fact_roles
        sheet = extract_facts(seg.clean, onto, kind='document', sentence_roles=fact_roles(seg))
    an.claims = sheet.claims_for_display()
    seen_ev = {}
    for cid in sheet.evidence_concepts():
        c = onto.get(cid)
        st = sheet.evidence_state(cid)
        status = {'rejected': 'inadmissible'}.get(st['state'], st['state'])
        first = next((x for x in sheet.claims if x.concept == cid), None)
        seen_ev[cid] = {'concept': cid, 'label': c.label if c else cid, 'status': status, 'handling': st['handling'],
                        'handling_label': st.get('handling_label', ''), 'existence': st['existence'],
                        'party_only': st.get('party_only', False),
                        'snippet': (first.quote if first else '')[:160], 'quote': (st['claims'][0]['quote'] if st['claims'] else
                                                                               (first.quote if first else ''))[:220],
                        'source': (st['claims'][0]['context'] if st['claims'] else '')}
    an.evidence = list(seen_ev.values())
    negs = {}
    for m in mentions:
        c = onto.get(m.concept)
        if c is not None and m.status == 'negated' and c.role != 'reasoning':
            negs.setdefault(m.concept, {'concept': m.concept, 'label': c.label, 'role': ROLE_UK.get(c.role, c.role), 'text': m.text})
    an.negations = list(negs.values())
    if seg.dispositive_found:
        disp = seg.section_text('dispositive')
        o = oc.classify_text(disp, before=seg.clean[:seg.spans['dispositive'][0]][-12000:])
        an.decision = {'code': o.code, 'label': o.label, 'confidence': o.confidence, 'text': disp.strip()[:600]}
    elif profile is not None:
        o = profile.outcome_obj
        an.decision = {'code': o.code, 'label': o.label, 'confidence': o.confidence, 'text': ''}
        an.notes.append('Резолютивну частину не знайдено — рішення визначено з низькою впевненістю.')
    key = None
    pn = (profile.primary_norm if profile is not None else None) or {}
    if pn.get('article'):
        key = (pn.get('code') or '', pn.get('article'))
    for cid in NORM_CONCEPT_HINTS.get(key, []) if key else []:
        c = onto.get(cid)
        if c is not None and cid not in seen_ev and cid not in negs and not any(m.concept == cid for m in mentions):
            an.unknowns.append({'concept': cid, 'label': c.label, 'note': 'не згадано в тексті — НЕ означає відсутності'})
    return an


def analyze_prompt(u, onto: Ontology) -> Anatomy:
    """Розбір опису користувача (з об'єкта Understanding): що є фактом опису, що — окремою доказовою обставиною."""
    an = Anatomy(kind='prompt')
    an.norms = [{'kind': 'norm', 'label': n.label()} for n in u.norms]
    an.participants = _participants(u.prompt)
    an.procedure = _procedure(u.fact_text or u.prompt)
    an.legislation = _legislation(u.prompt)
    an.chronology = [{'date': d, 'text': ''} for d in u.event_dates]
    from .legal_facts import LegalClaim, FactSheet
    claims = [LegalClaim(**{k: v for k, v in c.items() if k in LegalClaim.__dataclass_fields__}) for c in (u.claims or [])]
    sheet = FactSheet(claims, onto, text_len=len(u.prompt), kind='prompt') if claims else None
    an.claims = list(u.claims or [])
    for it in u.items:
        entry = {'concept': it.concept, 'label': it.label, 'text': it.text, 'origin': it.origin,
                 'attribution': it.attribution}
        if it.role == 'evidence':
            if sheet is not None and sheet.mentions_concept(it.concept):
                st = sheet.evidence_state(it.concept)
                status = {'rejected': 'inadmissible'}.get(st['state'], st['state'])
                quote = st['claims'][0]['quote'] if st['claims'] else ''
                an.evidence.append({**entry, 'status': status, 'handling': st['handling'], 'existence': st['existence'],
                                    'handling_label': st.get('handling_label', ''), 'quote': quote[:220]})
            else:
                status = it.qualifier or {'asserted': 'present', 'negated': 'absent'}.get(it.status, 'uncertain')
                an.evidence.append({**entry, 'status': status})
        elif it.role in ('fact', 'argument'):
            if getattr(it, 'mention_only', False):
                an.facts.append(f'{it.label}: лише згадка юридичного поняття («{it.text}» у складі назви процедури) — '
                                'НЕ встановлений факт')
            else:
                an.facts.append(f'{it.label}: {it.status_uk}' + (' (зі слів сторони)' if it.attribution == 'party' else '') +
                                (' — критерій пошуку' if it.origin == 'criterion' else ''))
        elif it.role == 'procedure':
            an.procedure.append({'key': it.concept, 'label': f'{it.label}: {it.status_uk}', 'snippet': it.text})
        if it.status == 'negated':
            an.negations.append({**entry, 'role': ROLE_UK.get(it.role, it.role)})
        elif it.status in ('uncertain', 'asked') and not getattr(it, 'mention_only', False):
            an.unknowns.append({**entry, 'note': 'невизначено / питання'})
    # окремі обставини щодо поводження суду з доказами («суд не дослідив відеозапис»)
    for c in claims:
        if c.predicate.endswith(('.examined', '.rejected')) and c.value != 'UNKNOWN':
            what = ('суд не дослідив' if c.value == 'FALSE' else 'суд дослідив') if c.predicate.endswith('.examined') else \
                ('суд відхилив / визнав недопустимим' if c.value == 'TRUE' else 'суд прийняв як допустимий')
            an.procedure.append({'key': c.predicate, 'label': f'{what}: {onto.label(c.concept).lower()}', 'snippet': c.quote})
    for label in getattr(u, 'not_mentioned', []) or []:
        an.unknowns.append({'concept': '', 'label': label, 'note': 'не згадано у вашому описі'})
    if u.desired_outcomes:
        from . import outcomes as oc
        an.decision = {'code': ','.join(u.desired_outcomes), 'label': 'бажаний результат у знайдених справах (лише фільтр): ' +
                       ', '.join(oc.OUTCOME_LABELS[o].lower() for o in u.desired_outcomes), 'confidence': 'запит'}
    return an
