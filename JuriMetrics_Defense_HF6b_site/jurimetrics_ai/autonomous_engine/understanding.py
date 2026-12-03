"""Компонент A — розуміння запиту (Prompt Understanding), uk / ru / en.

Що робить:
  * ділить запит на «факти вашої справи» та «що потрібно знайти / зробити» (критерії, намір);
  * виділяє норму (кодекс, статтю, частину, пункт), номери справ і ID рішень ЄДРСР;
  * знаходить факти, докази, процесуальні обставини, аргументи сторін — зі статусом:
    зазначено / відсутнє / невідомо / питання (відсутність згадки ≠ відсутність доказу);
  * бажаний результат справ (лише ФІЛЬТР — ніколи не ознака схожості), інстанцію, суди, період, ліміт;
  * формує уточнювальні питання та пояснення «що я зрозумів».
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

from . import outcomes as oc
from .dates import Period, extract_dates, extract_period
from .matcher import Lexicon, status_label
from .norms import NormRef, choose_primary_norm, extract_norms, parse_case_number, ARTICLE_TOPICS
from .ontology import Ontology, ROLE_UK
from .ontology_data import NORM_CONCEPT_HINTS
from .text import clean_text, detect_language, split_sentences, content_stems

# ───────────── намір і тип речення (мова шаблонів матчера) ─────────────
_INTENT_SPEC = {
    'request': ['знайд*|знайти|підбер*|підібрати|покаж*|показати|пошука*|шукай|шукати|наведи|навести|дай|дайте|надай|надайте|'
                'порівня*|проаналізу*|аналізу*|визнач*|оціни|оцініть|оцінити|порахуй|підрахуй|сформуй|сформувати|зроби|виведи|'
                'склади|перевір*|потрібн*|потрібно|цікав*|хочу|допоможи|find|search|show|compare|analy*|list|give|need|want|'
                'найди|найти|покажи|сравни*|проанализируй|подбери|выведи|посчитай|нужн*|хочу|помоги'],
    'find_verb': ['знайд*|знайти|підбер*|підібрати|покаж*|показати|пошука*|шукай|шукати|наведи|навести|виведи|find|search|show|'
                  'list|найди|найти|покажи|подбери|выведи|поищи'],
    'question_start': ['які|яка|який|яке|скільки|де|коли|чому|what|which|why|какие|какая|сколько|почему'],
    'corpus_ref': ['справ* ~2 у|в|де|що ~1 яких|которых|котрих', 'справ* ~1 де', 'рішенн* ~2 у|в ~1 яких|де', 'практик*',
                   'cases ~2 where|which', 'дела ~2 где|которых', 'решени* ~2 где|которых', 'прецедент*', 'аналогічн* ~2 справ*'],
    'compare': ['порівня*|порівнянн*|зіставити|зістав*|співстав*|відмінн*|різниц*|відрізня*|compare|comparison|differ*|'
                'сравн*|сопостав*|отлич*'],
    'statistics': ['статистик*|відсот*|відсоток|частк*|ймовірн*|шанс*|розподіл*|динамік*|тенденц*|юриметр*|statistic*|'
                   'percent*|сколько|процент*|вероятност*|частот*|скільки', 'як ~2 часто', 'how ~2 often|many'],
    'arguments': ['аргумент*|доводи|довод*|спрацювал*|спрацюва*|argument*|сработал*', 'позиці* ~3 захист*', 'лінія ~2 захисту',
                  'стратегі* ~2 захисту'],
    'explain': ['поясни|поясніть|роз\'ясни|роз\'ясніть|explain|объясни', 'що ~2 означає|таке', 'what ~2 is|means', 'что ~2 такое|означает'],
    'report': ['звіт*|репорт|експорт*|збережи|зберегти|report|export|отчет*'],
    'similar': ['схож*|подібн*|аналогічн*|similar|похож*|аналогичн*|такі ~2 самі|такими ~2 ж'],
    'evidence_focus': ['доказ*|доказов*|evidence|доказательств*'],
    'procedure_focus': ['процесуальн*|процедур*|procedur*|процессуальн*'],
    'table': ['таблиц*|table'], 'chart': ['графік*|діаграм*|chart|graph|график*|диаграмм*'],
    'appeal': ['апеляційн*|апеляці*|апеляц*|appeal*|апелляц*'],
    'cassation': ['касаційн*|касаці*|касац*|cassation|кассац*', 'верховн* ~2 суд*', 'supreme ~2 court'],
    'first': ['перш* ~2 інстанц*', 'районн* ~2 суд*|судів', 'місцев* ~2 суд*|судів', 'first ~2 instance', 'первой ~2 инстанц*'],
    'verified_only': ['лише|тільки|only|только ~3 перевірен*|офіційн*|verified|official|проверенн*|официальн*'],
    # v20.4: виключення з вибірки («не включай рішення, де …») — частина запиту, а не факт справи
    'exclude': ['не ~1 включай|включайте|включати|враховуй|враховуйте|показуй|показуйте|додавай|додавайте',
                'виключи|виключіть|відкинь|відкиньте|прибери|приберіть|відфільтруй|відфільтруйте|зніми|зніміть|скасуй|скасуйте',
                'исключи|исключите|убери|уберите|exclude|omit', 'за ~1 винятком', 'не ~1 показывай|включай'],
}
_INTENT_LEX = Lexicon({k: {'patterns': v} for k, v in _INTENT_SPEC.items()})

_DOC_ID_RE = re.compile(r'reyestr\.court\.gov\.ua/Review/(\d{5,12})|(?:ЄДРСР|ЕГРСР|EDRSR|ідентифікатор\w*|doc[_ ]?id|id\s+рішення|'
                        r'рішення\s*(?:№|n|#)|ID)\s*[:#№]?\s*(\d{6,12})', re.I)
_LIMIT_RE = re.compile(r'(?:топ|top|перш\w*|найкращ\w*|найбільш\s+схож\w*)?\s*(\d{1,3})\s+(?:справ\w*|рішен\w*|решени\w*|дел\b|cases|'
                       r'decisions|приклад\w*|схож\w*|подібн\w*)', re.I)
_COURT_RE = re.compile(r"([А-ЯІЇЄҐ][а-яіїєґ'’-]+(?:\s+[а-яіїєґ'’-]+){0,2})\s+(районн\w*|міськ\w*|міськрайонн\w*|апеляційн\w*|окружн\w*|"
                       r"господарськ\w*|адміністративн\w*)\s+суд\w*")
_REGION_RE = re.compile(r"([А-ЯІЇЄҐ][а-яіїєґ'’-]+(?:ської|цької|зької))\s+області", re.U)

# Що зазвичай важливо для окремих норм — для уточнювальних питань (НЕ вважається відсутнім, якщо не згадано).
NORM_CHECKLISTS: dict[tuple[str, str], list[tuple[tuple[str, ...], str]]] = {
    ('КУпАП', '130'): [
        (('ev_video', 'ev_bodycam', 'ev_dashcam'), 'Чи є відеозапис події (нагрудна камера, відеореєстратор)?'),
        (('ev_breath_result', 'ev_medical_act', 'refusal_exam', 'exam_passed'),
         'Чи проходив водій огляд (прилад / медичний заклад) і який результат, чи була відмова?'),
        (('ev_attesting', 'ev_witness'), 'Чи були поняті або свідки?'),
        (('pr_rights_explained',), 'Чи роз’яснювали особі права (ст. 268 КУпАП, ст. 63 Конституції)?'),
        (('ev_protocol', 'pr_protocol_drawn', 'pr_protocol_defect'), 'Чи складено протокол і чи є в ньому недоліки?'),
    ],
    ('КУпАП', '124'): [
        (('accident', 'property_damage'), 'Які наслідки ДТП (пошкодження, постраждалі)?'),
        (('ev_video', 'ev_dashcam', 'ev_cctv'), 'Чи є відеозапис ДТП?'),
        (('ev_witness',), 'Чи є свідки?'),
        (('ev_expert',), 'Чи є схема ДТП або автотехнічна експертиза?'),
    ],
    ('КК', '286'): [
        (('injury_victim', 'injury_light', 'injury_moderate', 'injury_severe', 'death'), 'Які наслідки для потерпілого?'),
        (('ev_expert',), 'Чи проводилась автотехнічна / судово-медична експертиза?'),
        (('intoxication_alcohol', 'sober'), 'Чи був водій тверезим?'),
    ],
}


@dataclass
class Item:
    concept: str
    label: str
    role: str
    status: str
    polarity: int
    text: str
    cue: str = ''
    sentence: int = 0
    origin: str = 'case'      # case | criterion
    attribution: str = ''
    qualifier: str = ''       # v20.3, лише для доказів: not_examined | inadmissible (інакше '')
    strict: bool = False      # v20.3: «лише ті, де …» — жорсткий фільтр знайдених справ (не лише вага схожості)
    turn: int = 0             # v20.3: номер репліки діалогу, у якій це сказано (для активного контексту)
    mention_only: bool = False  # v20.4: лише згадка юридичного поняття («огляд на стан сп'яніння»), а не встановлений факт

    @property
    def status_uk(self) -> str:
        return status_label(self.status)

    def to_dict(self) -> dict:
        return {'concept': self.concept, 'label': self.label, 'role': self.role, 'status': self.status,
                'polarity': self.polarity, 'text': self.text, 'cue': self.cue, 'origin': self.origin,
                'attribution': self.attribution, 'qualifier': self.qualifier, 'strict': self.strict, 'turn': self.turn,
                'mention_only': self.mention_only}


@dataclass
class Understanding:
    prompt: str
    language: str = 'uk'
    intents: list[str] = field(default_factory=list)
    norms: list[NormRef] = field(default_factory=list)
    primary_norm: NormRef | None = None
    inferred_norms: list[tuple[str, str, str]] = field(default_factory=list)  # (code, article, причина)
    case_numbers: list[str] = field(default_factory=list)
    doc_ids: list[str] = field(default_factory=list)
    items: list[Item] = field(default_factory=list)
    desired_outcomes: list[str] = field(default_factory=list)
    desired_grounds: list[str] = field(default_factory=list)
    instances: list[str] = field(default_factory=list)
    courts: list[str] = field(default_factory=list)
    regions: list[str] = field(default_factory=list)
    period: Period | None = None
    event_dates: list[str] = field(default_factory=list)
    limit: int | None = None
    verified_only: bool = False
    result_type: str = 'list'
    focus: list[str] = field(default_factory=list)
    stat_outcomes: list[str] = field(default_factory=list)
    fact_text: str = ''
    criteria_text: str = ''
    sentence_kinds: list[tuple[str, str]] = field(default_factory=list)
    contradictions: list[str] = field(default_factory=list)
    questions: list[str] = field(default_factory=list)
    not_mentioned: list[str] = field(default_factory=list)
    dialog_turn: int = 0
    request_spans: list = field(default_factory=list)      # v20.4: [start, end] запитових частин (умови пошуку)
    conditions: dict = field(default_factory=dict)          # v20.4: формалізовані умови (StructuredQuery.to_dict)
    claims: list = field(default_factory=list)              # v20.4: твердження опису з цитатами (LegalClaim.to_dict)

    # --- вибірки ---------------------------------------------------------------------------
    def case_items(self, role: str | None = None) -> list[Item]:
        return [i for i in self.items if i.origin == 'case' and (role is None or i.role == role)]

    def criteria(self) -> list[Item]:
        return [i for i in self.items if i.origin == 'criterion']

    @property
    def missing_evidence(self) -> list[Item]:
        return [i for i in self.items if i.role in ('evidence', 'procedure') and i.status == 'negated' and i.origin == 'case']

    @property
    def unknown(self) -> list[Item]:
        return [i for i in self.items if i.status in ('uncertain', 'asked') and not i.mention_only]

    def concept_vector(self) -> dict[str, int]:
        """concept → +1 (є) / −1 (відсутнє); невідоме не включається."""
        out: dict[str, int] = {}
        for i in self.items:
            if i.status == 'asserted':
                out.setdefault(i.concept, 1)
            elif i.status == 'negated':
                out[i.concept] = -1
        return out

    @property
    def is_empty(self) -> bool:
        return not (self.items or self.norms or self.case_numbers or self.doc_ids or len(content_stems(self.prompt)) >= 3)

    def summary_lines(self, onto: Ontology | None = None) -> list[str]:
        """«Що я зрозумів» — людською мовою (для чату та звіту)."""
        lines: list[str] = []
        lang = {'uk': 'українська', 'ru': 'російська', 'en': 'англійська', 'mixed': 'змішана'}.get(self.language, self.language)
        lines.append(f'Мова запиту: {lang}.')
        if self.primary_norm:
            extra = [n.label() for n in self.norms if n.key != self.primary_norm.key]
            lines.append(f'Норма: {self.primary_norm.label()} (зазначено у запиті)' + (f'; також: {", ".join(extra)}' if extra else '') + '.')
        elif self.inferred_norms:
            hyp = '; '.join(f'ст. {a} {c} — {why}' for c, a, why in self.inferred_norms)
            lines.append(f'Норму прямо не зазначено. Можливо: {hyp}. Це лише припущення — його НЕ використано як жорсткий фільтр.')
        else:
            lines.append('Норму не зазначено — пошук іде за фактами без фільтра за статтею.')
        if self.case_numbers or self.doc_ids:
            lines.append('Ідентифікатори: ' + ', '.join([f'справа № {n}' for n in self.case_numbers] + [f'ID ЄДРСР {d}' for d in self.doc_ids]) + '.')
        for role in ('fact', 'evidence', 'procedure', 'argument'):
            its = self.case_items(role)
            if its:
                parts = [f'{i.label} — {i.status_uk}' + (' (зі слів сторони)' if i.attribution == 'party' else '') for i in its]
                lines.append(f'{ROLE_UK[role].capitalize()} у вашій справі: ' + '; '.join(parts) + '.')
        crit = self.criteria()
        if crit:
            lines.append('Ознаки, які мають бути у знайдених справах: ' + '; '.join(f'{i.label} — {i.status_uk}' for i in crit) + '.')
        if self.desired_outcomes:
            labels = ', '.join(oc.OUTCOME_LABELS[o].lower() for o in self.desired_outcomes)
            g = (' Підстава: ' + ', '.join(oc.GROUND_LABELS[x] for x in self.desired_grounds) + '.') if self.desired_grounds else ''
            lines.append(f'Бажаний результат у знайдених справах: {labels}. Його використано лише як фільтр, не як ознаку схожості фактів.{g}')
        if self.stat_outcomes:
            lines.append('Порахую частку результатів: ' + ', '.join(oc.OUTCOME_LABELS[o].lower() for o in self.stat_outcomes) + '.')
        if self.instances:
            lines.append('Інстанція: ' + ', '.join({'first': 'перша', 'appeal': 'апеляційна', 'cassation': 'касаційна'}[i] for i in self.instances) + '.')
        if self.courts or self.regions:
            lines.append('Суди / регіони: ' + ', '.join(self.courts + self.regions) + '.')
        if self.period:
            lines.append(f'Період рішень: {self.period.label()} («{self.period.text}»).')
        if self.event_dates:
            lines.append('Дати подій у вашому описі: ' + ', '.join(self.event_dates) + ' (важливо для редакції закону).')
        tasks = {'find': 'знайти схожі справи', 'compare': 'порівняти справи', 'statistics': 'порахувати статистику',
                 'arguments': 'проаналізувати аргументи сторін', 'lookup': 'знайти справу за номером / ID',
                 'explain': 'пояснити норму / поняття', 'report': 'підготувати звіт'}
        lines.append('Завдання: ' + ', '.join(tasks[t] for t in self.intents if t in tasks) + '.')
        if self.not_mentioned:
            lines.append('Не згадано (і я НЕ вважаю це відсутнім): ' + '; '.join(self.not_mentioned) + '.')
        if self.contradictions:
            lines.append('Суперечності в описі: ' + '; '.join(self.contradictions) + '.')
        return lines

    def to_dict(self) -> dict:
        return {
            'prompt': self.prompt, 'language': self.language, 'intents': self.intents,
            'norms': [n.to_dict() for n in self.norms],
            'primary_norm': self.primary_norm.to_dict() if self.primary_norm else None,
            'inferred_norms': self.inferred_norms, 'case_numbers': self.case_numbers, 'doc_ids': self.doc_ids,
            'items': [i.to_dict() for i in self.items], 'desired_outcomes': self.desired_outcomes,
            'desired_grounds': self.desired_grounds, 'instances': self.instances, 'courts': self.courts,
            'regions': self.regions, 'period': self.period.to_dict() if self.period else None,
            'event_dates': self.event_dates, 'limit': self.limit, 'verified_only': self.verified_only,
            'result_type': self.result_type, 'focus': self.focus, 'questions': self.questions, 'stat_outcomes': self.stat_outcomes,
            'not_mentioned': self.not_mentioned, 'contradictions': self.contradictions, 'dialog_turn': self.dialog_turn,
            'fact_text': self.fact_text, 'criteria_text': self.criteria_text,
            'request_spans': self.request_spans, 'conditions': self.conditions, 'claims': self.claims,
        }


class PromptUnderstanding:
    def __init__(self, ontology: Ontology | None = None, *, today: date | None = None):
        self.onto = ontology or Ontology.default()
        self.today = today

    def analyze(self, prompt: str, *, context: Understanding | None = None) -> Understanding:
        u = self._analyze(prompt, context=context)
        if u.items and _STRICT_RE.search(u.prompt):
            # «Тепер лише ті, де немає відеозапису» — обмеження вибірки, а не факт справи користувача
            spans = split_sentences(u.prompt)
            strict_sents = {i for i, (a, b) in enumerate(spans) if _STRICT_RE.search(u.prompt[a:b])}
            for it in u.items:
                if it.sentence in strict_sents and it.role in ('fact', 'evidence', 'procedure') and it.status in ('asserted', 'negated'):
                    it.strict = True
                    it.origin = 'criterion'
        if u.items:
            # v20.3: «доказ є, але не досліджено» / «визнано недопустимим» — окремо від «відсутній» і «не згадано»
            from .anatomy import evidence_qualifier
            spans = split_sentences(u.prompt)
            for it in u.items:
                if it.role == 'evidence' and it.status == 'asserted' and 0 <= it.sentence < len(spans):
                    a, b = spans[it.sentence]
                    it.qualifier = evidence_qualifier(u.prompt[a:b])
        self._apply_claims(u, context)
        return u

    def _apply_claims(self, u: Understanding, context: Understanding | None) -> None:
        """v20.4: твердження з цитатами (суб'єкт / дія / об'єкт / заперечення / контекст) уточнюють розпізнані ознаки:
        * «суд його не дослідив» — окрема обставина (займенник віднесено до доказу), статус доказу — «не досліджено»;
        * «відеозапис не досліджувався» — заперечено ДІЮ з доказом, а не його наявність;
        * «огляд на стан сп'яніння» — згадка поняття, а не встановлений факт сп'яніння."""
        from .legal_facts import UNKNOWN, _non_existence_negation, extract_facts
        ctx_ev = []
        if context is not None:
            ctx_ev = [i.concept for i in context.items if i.role == 'evidence' and not self.onto.get(i.concept).parent] or \
                     [i.concept for i in context.items if i.role == 'evidence']
        try:
            sheet = extract_facts(u.prompt, self.onto, kind='prompt', context_evidence=ctx_ev or None)
        except Exception:  # noqa: BLE001 — допоміжний шар не повинен ламати розуміння
            return
        self._last_sheet = sheet
        u.claims = sheet.claims_for_display()
        spans = split_sentences(u.prompt)
        for it in u.items:
            if not (0 <= it.sentence < len(spans)):
                continue
            a, b = spans[it.sentence]
            here = [c for c in sheet.claims if a <= c.start < b and c.concept == it.concept]
            if it.role == 'evidence':
                st = sheet.evidence_state(it.concept)
                if it.status == 'negated' and _non_existence_negation(it.cue) and st['state'] in ('not_examined', 'examined',
                                                                                                  'rejected', 'present'):
                    it.status, it.polarity = 'asserted', 1
                if it.status == 'asserted':
                    it.qualifier = {'not_examined': 'not_examined', 'rejected': 'inadmissible'}.get(st['state'], it.qualifier)
                    if st['state'] == 'examined' and it.qualifier == 'not_examined':
                        it.qualifier = ''
                continue
            if here and all(c.modality == 'mention' and c.value == UNKNOWN for c in here) and it.status == 'asserted':
                it.status, it.mention_only = 'uncertain', True
                it.cue = 'лише згадка поняття'

        return u

    def _analyze(self, prompt: str, *, context: Understanding | None = None) -> Understanding:
        clean = clean_text(prompt or '').strip()
        u = Understanding(prompt=clean, language=detect_language(clean))
        if not clean:
            u.questions.append('Опишіть, будь ласка, обставини справи або вкажіть номер справи.')
            return u
        # 1) речення → факти / запит
        sent_spans = split_sentences(clean)
        kinds: list[str] = []
        _, intent_mentions = _INTENT_LEX.find(clean)
        by_sent: dict[int, set[str]] = {}
        for m in intent_mentions:
            if m.status != 'negated':
                by_sent.setdefault(m.sent, set()).add(m.concept)
        request_cut: dict[int, int] = {}   # речення → позиція початку «запитової» частини
        for idx, (a, b) in enumerate(sent_spans):
            text = clean[a:b]
            tags = by_sent.get(idx, set())
            is_req = (bool(tags & {'request', 'corpus_ref', 'statistics', 'compare', 'exclude'}) or text.rstrip().endswith('?')
                      or bool(_EXCLUDE_CMD.search(text)))     # v20.5: «Не включай …» — «не» гасило намір у матчері
            if 'question_start' in tags and ('corpus_ref' in tags or text.rstrip().endswith('?')):
                is_req = True
            kind = 'request' if is_req else 'facts'
            if is_req:
                # «Водій відмовився від огляду, знайди схожі справи» — частина до дієслова-запиту є фактами
                first_req = min((m.start for m in intent_mentions if m.sent == idx and m.concept in ('request', 'corpus_ref')),
                                default=None)
                if first_req is not None:
                    cut = clean.rfind(',', a, first_req)
                    if cut > a and len(clean[a:cut].split()) >= 3:
                        request_cut[idx] = cut
                        kind = 'mixed'
            kinds.append(kind)
            u.sentence_kinds.append((text.strip(), kind))

        for idx, (a, b) in enumerate(sent_spans):
            if kinds[idx] == 'request':
                u.request_spans.append([a, b])
            elif kinds[idx] == 'mixed':
                u.request_spans.append([request_cut[idx], b])

        def is_request_pos(sent_idx: int, pos: int) -> bool:
            k = kinds[sent_idx] if sent_idx < len(kinds) else 'facts'
            if k == 'request':
                return True
            if k == 'mixed':
                return pos >= request_cut[sent_idx]
            return False

        # 2) інтенції
        tags_all = set()
        for m in intent_mentions:
            if m.status != 'negated':
                tags_all.add(m.concept)
        u.norms = extract_norms(clean)
        u.primary_norm = choose_primary_norm(u.norms)
        u.case_numbers = [n for n in parse_case_number(clean) if not _looks_like_norm_or_date(n)]
        u.doc_ids = list(dict.fromkeys((m.group(1) or m.group(2)) for m in _DOC_ID_RE.finditer(clean)))
        intents: list[str] = []
        if u.case_numbers or u.doc_ids:
            intents.append('lookup')
        if 'compare' in tags_all:
            intents.append('compare')
        if 'statistics' in tags_all:
            intents.append('statistics')
        if 'arguments' in tags_all:
            intents.append('arguments')
        if 'explain' in tags_all and not (tags_all & {'similar', 'corpus_ref'}):
            intents.append('explain')
        if 'report' in tags_all:
            intents.append('report')
        wants_find = bool(tags_all & {'similar', 'corpus_ref', 'find_verb'}) or ('request' in tags_all and not intents)
        if wants_find or not intents or ('compare' in intents and not u.case_numbers and not u.doc_ids):
            intents.insert(0, 'find')
        u.intents = list(dict.fromkeys(intents))
        if 'table' in tags_all:
            u.result_type = 'table'
        if 'chart' in tags_all or 'statistics' in tags_all:
            u.result_type = 'chart'
        if 'report' in tags_all:
            u.result_type = 'report'
        u.focus = [f for f, t in (('arguments', 'arguments'), ('evidence', 'evidence_focus'), ('procedure', 'procedure_focus'))
                   if t in tags_all]
        u.verified_only = 'verified_only' in tags_all
        # 3) поняття онтології
        _, mentions = self.onto.find(clean)
        req_parts: list[str] = []
        fact_parts: list[str] = []
        for idx, (a, b) in enumerate(sent_spans):
            if kinds[idx] == 'request':
                req_parts.append(clean[a:b])
            elif kinds[idx] == 'mixed':
                fact_parts.append(clean[a:request_cut[idx]])
                req_parts.append(clean[request_cut[idx]:b])
            else:
                fact_parts.append(clean[a:b])
        u.fact_text = ' '.join(p.strip() for p in fact_parts if p.strip())
        request_text = ' '.join(p.strip() for p in req_parts if p.strip())
        seen: dict[tuple[str, str], Item] = {}
        for m in mentions:
            c = self.onto.get(m.concept)
            if c is None or c.role == 'reasoning':
                continue
            origin = 'criterion' if is_request_pos(m.sent, m.start) else 'case'
            status = m.status
            if origin == 'criterion' and status == 'asked':
                status = 'asserted' if m.polarity > 0 else 'negated'
            role = 'argument' if (m.attribution == 'party' and c.role in ('fact', 'evidence', 'procedure', 'argument')
                                  and origin == 'case' and c.role != 'fact') else c.role
            key = (m.concept, origin)
            item = Item(m.concept, c.label, role, status, m.polarity, m.text, m.cue, m.sent, origin, m.attribution)
            prev = seen.get(key)
            if prev is None:
                seen[key] = item
            elif prev.status != item.status:
                if {prev.status, item.status} == {'asserted', 'negated'} and origin == 'case':
                    u.contradictions.append(f'«{c.label}» і зазначено, і заперечено')
                # конкретніший статус перемагає «невідомо»
                if prev.status in ('uncertain', 'asked') and item.status in ('asserted', 'negated'):
                    seen[key] = item
        # підпорядковані згадки («відеозапис» поруч із «нагрудна камера») лишаємо — вони потрібні для пошуку
        u.items = sorted(seen.values(), key=lambda i: (i.origin != 'case', i.sentence))
        # протилежні поняття, обидва стверджені
        asserted = {i.concept for i in u.case_items() if i.status == 'asserted'}
        for i in list(asserted):
            for o in self.onto.get(i).opposes if self.onto.get(i) else []:
                if o in asserted and i < o:
                    u.contradictions.append(f'«{self.onto.label(i)}» суперечить «{self.onto.label(o)}»')
        u.criteria_text = ' '.join(i.text for i in u.criteria())
        # 4) результат, інстанція, суди, період, ліміт
        # результат у реченні зі «скільки / відсоток» — це мета статистики, а не фільтр
        filter_parts, stat_parts = [], []
        for idx, (a, b) in enumerate(sent_spans):
            if kinds[idx] == 'facts':
                continue
            part = clean[request_cut[idx]:b] if kinds[idx] == 'mixed' else clean[a:b]
            (stat_parts if 'statistics' in by_sent.get(idx, set()) else filter_parts).append(part)
        filter_text = ' '.join(filter_parts)
        u.desired_outcomes = oc.desired_outcomes(filter_text) if filter_text else []
        u.desired_grounds = oc.desired_grounds(filter_text) if filter_text else []
        u.stat_outcomes = oc.desired_outcomes(' '.join(stat_parts)) if stat_parts else []
        if u.desired_outcomes and any(i.concept in ('arg_insufficient', 'arg_inadmissible') for i in u.criteria()):
            if 'evidence' not in u.desired_grounds:
                u.desired_grounds.append('evidence')
        inst_scope = request_text or clean
        _, inst_m = _INTENT_LEX.find(inst_scope)
        inst_tags = {m.concept for m in inst_m if m.status != 'negated'}
        u.instances = [i for i in ('first', 'appeal', 'cassation') if i in inst_tags]
        u.courts = list(dict.fromkeys(m.group(0) for m in _COURT_RE.finditer(request_text or '')))
        u.regions = list(dict.fromkeys(m.group(1) + ' області' for m in _REGION_RE.finditer(request_text or '')))
        u.period = extract_period(request_text, today=self.today) if request_text else None
        u.event_dates = [d.iso() for d in extract_dates(u.fact_text)][:5]
        lm = _LIMIT_RE.search(request_text or '')
        if lm:
            u.limit = max(1, min(100, int(lm.group(1))))
        # 5) ймовірна норма (лише підказка)
        if not u.norms:
            present = {i.concept for i in u.items if i.status in ('asserted', 'negated')}
            for (code, art), concepts in NORM_CONCEPT_HINTS.items():
                hit = [c for c in concepts if c in present]
                if len(hit) >= 2 or (len(hit) == 1 and len(concepts) == 1):
                    topic = ARTICLE_TOPICS.get((code, art)) or ARTICLE_TOPICS.get(art, '')
                    why = 'ознаки: ' + ', '.join(self.onto.label(c).lower() for c in hit)
                    u.inferred_norms.append((code, art, (topic + '; ' if topic else '') + why))
        # 6) не згадано + уточнювальні питання
        self._questions(u, context)
        return u

    def _questions(self, u: Understanding, context: Understanding | None) -> None:
        qs: list[str] = []
        mentioned = {i.concept for i in u.items}
        if context:
            mentioned |= {i.concept for i in context.items}
        if u.is_empty:
            qs.append('Опишіть обставини справи: що сталося, яка стаття (якщо відома), які є докази.')
        if not u.norms and not u.case_numbers and not u.doc_ids:
            if u.inferred_norms:
                c, a, _ = u.inferred_norms[0]
                qs.append(f'Уточніть норму: це ст. {a} {c}? Якщо так — додам фільтр за статтею.')
            elif u.items:
                qs.append('Яку статтю (і частину) інкриміновано? Без неї шукаю лише за фактами.')
        pn = u.primary_norm
        if pn and not pn.part and pn.article in ('130', '286', '185', '190', '121', '122', '124'):
            qs.append(f'Яка частина ст. {pn.article}{" " + pn.code if pn.code else ""}? Поки шукаю за всіма частинами, '
                      'віддаючи перевагу точному збігу.')
        key = (pn.code, pn.article) if pn else None
        if not key and u.inferred_norms:
            key = (u.inferred_norms[0][0], u.inferred_norms[0][1])
        for concepts, question in NORM_CHECKLISTS.get(key, []) if key else []:
            if not any(c in mentioned for c in concepts):
                label = self.onto.label(concepts[0])
                u.not_mentioned.append(label.lower())
                if len(qs) < 4:
                    qs.append(question + ' (Не згадано — я не вважаю це відсутнім.)')
        for i in u.unknown[:2]:
            qs.append(f'Ви зазначили, що «{i.label.lower()}» не підтверджено/невідомо — чи можете уточнити?')
        for c in u.contradictions[:1]:
            qs.append(f'Уточніть, будь ласка: {c}.')
        u.questions = qs[:5]


_EXCLUDE_CMD = re.compile(r"(?:^|[\s,;:])(?:не\s+(?:включай|включайте|показуй|показуйте|враховуй|враховуйте|бери|беріть)|"
                          r"виключи|виключіть|відкинь|відкиньте|відфільтруй|исключи|исключите|не\s+включай|не\s+показывай|"
                          r"exclude|omit)\b", re.I)
_STRICT_RE = re.compile(r"\b(?:лише|тільки|виключно|только|исключительно|only)\s+(?:ті|те|такі|ці|справи|рішення|дела|решения|"
                        r"де|в\s+яких|у\s+яких|где|в\s+которых|with|without|where|без|з|із|с)\b", re.I)


def _looks_like_norm_or_date(value: str) -> bool:
    """«1452/735» (номер наказу) — не номер справи; дати теж відсікаємо."""
    return value in ('1452/735',) or bool(re.fullmatch(r'\d{1,2}/\d{1,2}/\d{2,4}', value))
