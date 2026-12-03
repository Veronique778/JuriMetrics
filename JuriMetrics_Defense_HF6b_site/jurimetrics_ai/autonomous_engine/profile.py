"""Структурований профіль судового рішення (CaseProfile).

Профіль будується з тексту + метаданих і зберігається в базі. Він розділяє:
  * факти / докази / процесуальні обставини (статус: є / відсутнє / невідомо) — канал схожості;
  * аргументи сторін (з реакцією суду, якщо її видно з тексту);
  * мотивування суду;
  * результат (окремо; не входить до каналу схожості фактів);
  * норми, дати, суд, інстанцію, процитовані рішення Верховного Суду.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, asdict

from . import outcomes as oc
from .dates import extract_dates, parse_date
from .norms import NormRef, choose_primary_norm, extract_norms, normalize_article, normalize_case_number, parse_norm
from .ontology import Ontology
from .sections import segment
from .text import clean_text, text_fingerprint

PROFILE_VERSION = 8  # v21.0: нові поняття (електронні платежі, банківські виписки); v20.5: «суд відхилив твердження сторони», межі речення для оцінки суду, лінійний розбір великих текстів; v20.4: тристанові факти з цитатами (prof.facts), згадка поняття ≠ факт; v20.3: уточнення статусу доказів (не досліджено / недопустимий); v20.2: норма з кодексом і частиною

_TIER = {'court': 3, 'fact': 2, '': 1, 'party': 0}


@dataclass
class ConceptState:
    concept: str
    status: str                 # asserted | negated | uncertain (підсумок)
    polarity: int
    source: str                 # court | fact | party — звідки підсумковий статус
    count: int = 1
    snippet: str = ''
    party_status: str = ''      # що стверджувала сторона (якщо було)
    court_status: str = ''      # що встановив суд (якщо видно)
    section: str = ''

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Argument:
    concept: str
    label: str
    claimed: str          # asserted | negated (що стверджувала сторона)
    court_response: str   # accepted | rejected | unclear
    snippet: str = ''

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class CaseProfile:
    version: int = PROFILE_VERSION
    case_number: str = ''
    doc_id: str = ''
    court: str = ''
    judge: str = ''
    decision_date: str = ''
    instance: str = ''
    proceeding: str = ''        # admin | criminal | civil | administrative_court | unknown
    norms: list[dict] = field(default_factory=list)
    primary_norm: dict | None = None
    concepts: dict[str, dict] = field(default_factory=dict)
    arguments: list[dict] = field(default_factory=list)
    outcome: dict = field(default_factory=dict)
    event_dates: list[str] = field(default_factory=list)
    cited_cases: list[str] = field(default_factory=list)
    fact_text: str = ''
    reasoning_text: str = ''
    party_text: str = ''
    sections_found: bool = False
    text_len: int = 0
    warnings: list[str] = field(default_factory=list)
    facts: dict = field(default_factory=dict)   # v20.4: FactSheet.to_compact() — твердження з дослівними фрагментами тексту

    # --- зручності -----------------------------------------------------------------
    def concept_vector(self) -> dict[str, int]:
        out = {}
        for cid, st in self.concepts.items():
            if st['status'] == 'asserted':
                out[cid] = 1
            elif st['status'] == 'negated':
                out[cid] = -1
        return out

    @property
    def outcome_obj(self) -> oc.Outcome:
        # v21.0: кеш за ідентичністю словника outcome (його лише замінюють, не змінюють на місці) — статистика
        # викликає цю властивість десятки разів на справу
        cached = self.__dict__.get('_outcome_cache')
        if cached is not None and cached[0] is self.outcome:
            return cached[1]
        d = dict(self.outcome or {})
        d.pop('label', None)
        o = oc.Outcome(**{k: v for k, v in d.items() if k in oc.Outcome.__dataclass_fields__})
        self.__dict__['_outcome_cache'] = (self.outcome, o)
        return o

    def norm_refs(self) -> list[NormRef]:
        out = []
        for n in self.norms:
            out.append(NormRef(code=n.get('code', ''), article=n.get('article', ''), part=n.get('part', ''),
                               point=n.get('point', ''), explicit=n.get('explicit', True), start=0, end=0, text=n.get('text', '')))
        return out

    def primary(self) -> NormRef | None:
        p = self.primary_norm
        if not p:
            return None
        return NormRef(code=p.get('code', ''), article=p.get('article', ''), part=p.get('part', ''),
                       point=p.get('point', ''), explicit=p.get('explicit', True), start=0, end=0, text=p.get('text', ''))

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: str | dict) -> 'CaseProfile':
        data = json.loads(raw) if isinstance(raw, str) else dict(raw)
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)


_PROCEEDING = [
    ('admin', re.compile(r'купап|адміністративн\w+\s+правопорушен|адміністративн\w+\s+стягнен|притягнення\s+до\s+адміністративн', re.I)),
    ('criminal', re.compile(r'\bкк\s+україни|кримінальн\w+\s+(?:провадженн|правопорушен|кодекс)|обвинувачен|вирок', re.I)),
    ('civil', re.compile(r'\bцк\s+україни|цпк|позовн\w+\s+заяв|позивач', re.I)),
    ('administrative_court', re.compile(r'\bкас\s+україни|адміністративн\w+\s+позов|суб.єкт\w*\s+владних\s+повноважень', re.I)),
]
_INSTANCE_FROM_COURT = [
    ('cassation', re.compile(r'верховн\w+\s+суд|касаційн', re.I)),
    ('appeal', re.compile(r'апеляційн', re.I)),
]


def detect_instance(court: str, text: str = '') -> str:
    for code, rx in _INSTANCE_FROM_COURT:
        if rx.search(court or ''):
            return code
    head = (text or '')[:3000]
    if re.search(r'апеляційн\w+\s+скарг', head, re.I) and re.search(r'апеляційн\w+\s+суд', head, re.I):
        return 'appeal'
    if re.search(r'касаційн\w+\s+скарг', head, re.I):
        return 'cassation'
    return 'first' if court else ''


def detect_proceeding(text: str, norms: list[NormRef]) -> str:
    codes = {n.code for n in norms}
    if 'КУпАП' in codes:
        return 'admin'
    if 'КК' in codes or 'КПК' in codes:
        return 'criminal'
    if 'ЦК' in codes or 'ЦПК' in codes:
        return 'civil'
    if 'КАС' in codes:
        return 'administrative_court'
    sample = (text or '')[:6000]
    for code, rx in _PROCEEDING:
        if rx.search(sample):
            return code
    return 'unknown'


def build_profile(record: dict, onto: Ontology | None = None) -> CaseProfile:
    """record: text, case_number, doc_id, court, judge, decision_date, articles/article/part, outcome, instance."""
    onto = onto or Ontology.default()
    text = clean_text(record.get('text') or '')
    prof = CaseProfile(text_len=len(text))
    prof.case_number = normalize_case_number(record.get('case_number') or '') if record.get('case_number') else ''
    prof.doc_id = str(record.get('doc_id') or '').strip()
    prof.court = str(record.get('court') or '').strip()
    prof.judge = str(record.get('judge') or '').strip()
    d = parse_date(record.get('decision_date') or record.get('date'))
    prof.decision_date = d.isoformat() if d else ''

    seg = segment(text)
    prof.sections_found = seg.dispositive_found
    prof.cited_cases = seg.cited_cases[:30]
    # норми: з метаданих (явно) + з тексту
    meta_norms = _meta_norms(record, text)
    text_norms = extract_norms(text[:200000]) if text else []
    all_norms: list[NormRef] = []
    seen = set()
    for n in meta_norms + text_norms:
        if n.key not in seen:
            seen.add(n.key)
            all_norms.append(n)
    prof.norms = [n.to_dict() for n in all_norms[:40]]
    primary = choose_primary_norm(meta_norms) or _primary_from_text(text_norms, seg)
    if primary is not None and meta_norms and (not primary.part or not primary.explicit or not primary.code):
        # v20.2: метадані без частини/кодексу доповнюються ЯВНОЮ нормою з тексту того самого рішення (не вигадується)
        same = [n for n in text_norms if n.article == primary.article and n.code and
                (not primary.code or n.code == primary.code or not primary.explicit)]
        if same:
            best = next((n for n in same if n.part), same[0])
            primary = NormRef(code=best.code, article=primary.article, part=primary.part or best.part, point=primary.point or best.point,
                              explicit=True, start=0, end=0, text=best.text)
    prof.primary_norm = primary.to_dict() if primary else None
    prof.proceeding = detect_proceeding(text, all_norms)
    prof.instance = record.get('instance') or detect_instance(prof.court, text)

    # результат: з резолютивної частини; якщо її немає — з поля outcome (нижча впевненість)
    disp = seg.section_text('dispositive') if seg.dispositive_found else ''
    outcome = oc.Outcome()
    if disp:
        outcome = oc.classify_text(disp, before=seg.clean[:seg.spans['dispositive'][0]][-12000:], instance=prof.instance)
    if outcome.code in ('unknown', 'other') and record.get('outcome'):
        outcome = oc.classify_field(str(record.get('outcome')))
    if outcome.code in ('unknown', 'other') and len(text) >= 3000 and not disp:
        # повний текст без розпізнаного маркера резолютивної частини: пробуємо кінець тексту (низька впевненість).
        # Короткі анотації так не класифікуються: у них часто описано рішення 1-ї інстанції або прохання сторони.
        tail = text[-2500:]
        o2 = oc.classify_text(tail, instance=prof.instance, confidence='low')
        if o2.code not in ('unknown', 'other'):
            outcome = o2
    prof.outcome = outcome.to_dict()
    if outcome.confidence == 'low':
        prof.warnings.append('Результат визначено з низькою впевненістю (резолютивну частину не знайдено).')

    # канали тексту
    fact_roles = ('fact', 'court', 'party')
    prof.fact_text = seg.text_by_roles(fact_roles, ('header', 'facts', 'positions', 'reasoning'))[:30000]
    if not prof.fact_text.strip() and text:
        prof.fact_text = text[:30000]
    prof.reasoning_text = seg.text_by_roles(('court', 'outcome', 'law'), ('reasoning',))[:8000]
    prof.party_text = seg.text_by_roles(('party',))[:5000]
    prof.event_dates = [x.iso() for x in extract_dates(seg.section_text('facts') or text[:4000], limit=8)][:5]

    # поняття з ролями речень
    clean_found, mentions = onto.find(text) if text else ('', [])
    sent_index = [(s.start, s.end, s.role, s.section) for s in seg.sentences]

    def locate(pos: int):
        lo, hi = 0, len(sent_index) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            a, b, role, section = sent_index[mid]
            if pos < a:
                hi = mid - 1
            elif pos >= b:
                lo = mid + 1
            else:
                return role, section
        return 'fact', 'facts'

    agg: dict[str, ConceptState] = {}
    party_claims: dict[str, tuple[str, str]] = {}
    court_mentions: dict[str, list[tuple[str, str]]] = {}
    for m in mentions:
        c = onto.get(m.concept)
        if c is None:
            continue
        role, section = locate(m.start)
        if role in ('law', 'outcome', 'header', 'procedural') and c.role != 'procedure':
            continue  # цитати закону та результат не описують факти справи
        if m.status not in ('asserted', 'negated'):
            continue
        src = 'party' if (m.attribution == 'party' or role == 'party') else ('court' if (m.attribution == 'court' or role == 'court') else 'fact')
        if c.role == 'reasoning':
            court_mentions.setdefault('__rs__', []).append((m.concept, m.text))
            continue
        if src == 'party':
            party_claims.setdefault(m.concept, (m.status, m.text))
        if src == 'court':
            court_mentions.setdefault(m.concept, []).append((m.status, m.text))
        st = agg.get(m.concept)
        if st is None:
            agg[m.concept] = ConceptState(m.concept, m.status, m.polarity, src, 1, m.text[:160], section=section,
                                          party_status=m.status if src == 'party' else '',
                                          court_status=m.status if src == 'court' else '')
            continue
        st.count += 1
        if src == 'party' and not st.party_status:
            st.party_status = m.status
        if src == 'court':
            st.court_status = st.court_status or m.status
        if _TIER[src] > _TIER[st.source] or (_TIER[src] == _TIER[st.source] and m.status == 'negated' and src == 'court'):
            st.status, st.polarity, st.source, st.snippet, st.section = m.status, m.polarity, src, m.text[:160], section
    prof.concepts = {k: v.to_dict() for k, v in agg.items()}
    # v20.4: тристанові факти з цитатами (суб'єкт / дія / об'єкт / заперечення / процесуальний контекст)
    from .legal_facts import (MENTION_SENSITIVE, UNKNOWN, _non_existence_negation, extract_facts, fact_roles,
                              qualifiers_from_sheet)
    try:
        sheet = extract_facts(text, onto, kind='document', mentions=mentions, clean=clean_found,
                              sentence_roles=fact_roles(seg))
    except Exception:  # noqa: BLE001 — розбір фактів не повинен блокувати імпорт рішення
        sheet = None
    if sheet is not None:
        prof.facts = sheet.to_compact()
        for cid, st in list(prof.concepts.items()):
            c = onto.get(cid)
            if c is None:
                continue
            if c.role == 'evidence' and st['status'] == 'negated':
                cues = [m.cue for m in mentions if m.concept == cid and m.status == 'negated']
                if cues and all(_non_existence_negation(x) for x in cues) and \
                        sheet.evidence_state(cid)['existence'] != 'FALSE':
                    # «відеозапис не досліджувався» — заперечено дію з доказом, а не його наявність
                    st['status'], st['polarity'] = 'asserted', 1
            if cid in MENTION_SENSITIVE and st['status'] in ('asserted', 'negated'):
                own = [x for x in sheet.claims if x.concept == cid]
                if own and all(x.modality == 'mention' and x.value == UNKNOWN for x in own):
                    del prof.concepts[cid]          # «огляд на стан сп'яніння» — лише назва процедури
        quals = qualifiers_from_sheet(sheet)
        for cid, q in quals.items():
            if prof.concepts.get(cid, {}).get('status') == 'asserted':
                prof.concepts[cid]['qualifier'] = q

    # аргументи сторін і реакція суду (обережна евристика, позначена як автоматична)
    rs = court_mentions.get('__rs__', [])
    accept_signal = any(cid == 'rs_accept' for cid, _ in rs)
    reject_signal = any(cid == 'rs_reject' for cid, _ in rs)
    favourable = outcome.stat_group in ('closed', 'acquittal', 'released', 'returned') or outcome.code == 'overturned'
    for cid, (claimed, snip) in party_claims.items():
        c = onto.get(cid)
        if c is None or not _is_argument(cid, c.role, claimed):
            continue
        cm = court_mentions.get(cid, [])
        response = 'unclear'
        if cm:
            same = any(s == claimed for s, _ in cm)
            if same and (accept_signal or favourable):
                response = 'accepted'
            elif not same or (reject_signal and not favourable):
                response = 'rejected'
        prof.arguments.append(Argument(cid, c.label, claimed, response, snip[:160]).to_dict())
    if not text:
        prof.warnings.append('Повного тексту рішення немає — профіль побудовано лише з метаданих.')
    elif len(text) < 600:
        prof.warnings.append('Текст дуже короткий — профіль неповний.')
    return prof


_NOT_ARGUMENTS = frozenset({'pr_defense_counsel', 'ev_protocol', 'pr_protocol_drawn', 'driver_role', 'police_stop',
                            'ev_explanations', 'ev_documents', 'pr_appeal', 'pr_cassation', 'pr_party_absent', 'ev_photo'})


def _is_argument(cid: str, role: str, claimed: str) -> bool:
    """Що з тверджень сторони вважати аргументом: дефекти, відсутність доказів, процесуальні порушення."""
    if cid in _NOT_ARGUMENTS:
        return False
    if role == 'argument' or cid in ('pr_protocol_defect', 'pr_limitation', 'sober', 'exam_passed'):
        return True
    if role in ('evidence', 'procedure') and claimed == 'negated':
        return True
    return False


def _code_hint(value: str) -> str:
    v = (value or '').casefold()
    if 'купап' in v or 'коап' in v:
        return 'КУпАП'
    if re.search(r'\bкк\b|кримінальн', v):
        return 'КК'
    if re.search(r'\bцк\b|цивільн', v):
        return 'ЦК'
    return ''


def _meta_norms(record: dict, text: str) -> list[NormRef]:
    """Норма з полів запису (article/part/code або вільний рядок articles).

    v20.2: «130 КУпАП», «ч. 1 ст. 130», «частина перша статті 130» у полі article розбираються структуровано;
    якщо кодекс у метаданих не названо і його визначено за текстом — норма позначається explicit=False
    (кодекс встановлено автоматично), щоб інтерфейс не видавав це за точний збіг.
    """
    meta = ' '.join(str(record.get(k) or '') for k in ('articles', 'article', 'part', 'norm', 'code'))
    if not meta.strip():
        return []
    many = extract_norms(meta)
    if len({n.article for n in many}) > 1:
        return many
    art_field = str(record.get('article') or record.get('norm') or record.get('articles') or '')
    spec = parse_norm(art_field, code=str(record.get('code') or ''), part=str(record.get('part') or ''))
    if not spec.article:
        return many
    explicit = True
    if not spec.code:
        spec.code = _code_hint(meta)
    if not spec.code:
        kind = detect_proceeding(text, [])
        spec.code = {'admin': 'КУпАП', 'criminal': 'КК', 'civil': 'ЦК'}.get(kind, '')
        explicit = not spec.code
    label = f'{"ч. " + spec.part + " " if spec.part else ""}ст. {spec.article} {spec.code}'.strip()
    return [NormRef(code=spec.code, article=spec.article, part=spec.part, point=spec.paragraph, explicit=explicit,
                    start=0, end=0, text=label)]


def _primary_from_text(norms: list[NormRef], seg) -> NormRef | None:
    """Основна норма з тексту: найчастіша стаття матеріального права, яку згадано в резолютивній частині або вступі."""
    if not norms:
        return None
    disp = seg.section_text('dispositive') + ' ' + seg.section_text('header')
    disp_norms = extract_norms(disp) if disp.strip() else []
    material = [n for n in disp_norms if n.code in ('КУпАП', 'КК', 'ЦК', 'КЗпП', 'ПК') and n.article not in ('247', '283', '284', '285', '294', '38', '22', '268', '256', '251', '252', '280')]
    if material:
        return choose_primary_norm(material)
    candidates = [n for n in norms if n.article not in ('247', '283', '284', '285', '294', '38', '22', '268', '256', '251', '252', '280', '7', '9')]
    return choose_primary_norm(candidates or norms)


def fingerprint(text: str) -> str:
    return text_fingerprint(text) if text and text.strip() else ''
