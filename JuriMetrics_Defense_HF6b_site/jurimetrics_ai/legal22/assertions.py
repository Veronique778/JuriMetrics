"""JuriMetrics 22.0 — Legal Fact Understanding Engine (розпізнавання юридичних тверджень).

Це ПРАВИЛОВИЙ (rule-based) рушій над онтологією правових понять — не нейронна мережа і не мовна модель.

Кожне твердження (``Assertion``) містить: суб'єкт, дію, об'єкт, заперечення, джерело (хто стверджує),
процесуальну роль джерела, часовий контекст, правове значення, статус доведеності, дослівний фрагмент
(зміщення у ``clean_text``), евристичну впевненість правил (НЕ ймовірність) і спосіб виведення (direct / anaphora /
implication).

Стани твердження / положення (не TRUE/FALSE):
  ALLEGED              — стверджується стороною (або описано без зазначення джерела);
  DENIED               — заперечується;
  DISPUTED             — сторони суперечать одна одній;
  SUPPORTED            — твердження підтверджується певними доказами за доступним описом;
  ESTABLISHED_BY_COURT — встановлено судом у тексті рішення;
  NOT_ESTABLISHED      — суд не встановив факт (не доведено / встановлено протилежне / відхилено);
  UNKNOWN              — інформації недостатньо (у т. ч. умовні речення, питання, припущення).

Агрегація для положення (proposition = поняття онтології): висновок суду > суперечність сторін > підтвердження
доказами > твердження однієї сторони > заперечення. «Встановлений судом факт» і «доказова достатність» показуються
окремо й лишаються UNKNOWN, якщо в тексті немає відповідного висновку суду.
"""
from __future__ import annotations

import copy
import re
from dataclasses import asdict, dataclass, field

from jurimetrics_ai.autonomous_engine import ontology_data
from jurimetrics_ai.autonomous_engine.legal_facts import MENTION_SENSITIVE, _MENTION_FRAME, _SIGNS_FRAME, _TERM_FRAME
from jurimetrics_ai.autonomous_engine.ontology import Ontology
from jurimetrics_ai.autonomous_engine.text import TOKEN_RE, clean_text, content_stems, fold_word, split_sentences

from . import categories as cats

ENGINE_VERSION = 'lfue-22.1.0'
STATUSES = ('ALLEGED', 'DENIED', 'DISPUTED', 'SUPPORTED', 'ESTABLISHED_BY_COURT', 'NOT_ESTABLISHED', 'UNKNOWN')
STATUS_UK = {'ALLEGED': 'стверджується', 'DENIED': 'заперечується', 'DISPUTED': 'спірне (сторони суперечать)',
             'SUPPORTED': 'підтверджується доказами (за описом)', 'ESTABLISHED_BY_COURT': 'встановлено судом',
             'NOT_ESTABLISHED': 'суд не встановив', 'UNKNOWN': 'невідомо'}
FINDING_UK = {'established': 'суд встановив', 'established_negation': 'суд встановив протилежне',
              'not_established': 'суд визнав недоведеним', 'UNKNOWN': 'невідомо'}
SUFFICIENCY_UK = {'sufficient': 'доказів достатньо (за висновком суду)', 'insufficient': 'доказів недостатньо',
                  'UNKNOWN': 'невідомо'}
ROLE_UK = {'prosecution': 'сторона обвинувачення / орган, що склав протокол', 'defense': 'сторона захисту / особа',
           'claimant': 'позивач / заявник', 'respondent': 'відповідач', 'court': 'суд', 'witness': 'свідок', 'victim': 'потерпілий',
           'expert': 'експерт', 'third_party': 'інша особа', 'user': 'користувач (опис запиту)', 'unknown': 'джерело не зазначено'}

# ───────────────────────────── додаткові поняття v22 ─────────────────────────────
V22_CONCEPTS = [
    dict(id='exam_consent', label='Згода пройти огляд на стан сп’яніння', role='fact',
         patterns=['погоджу* ~3 пройти|огляд*|освідчен*|продув*|тест*', 'погодив* ~3 пройти|пройт*', 'був|була ~2 згоден|згодна ~4 огляд*|пройти',
                   'готов* ~3 пройти ~3 огляд*|тест*|освідчен*', 'просив* ~4 провести ~3 огляд*|освідчен*'],
         opposes=['refusal_exam'], excl='exam', priority=3, weight=0.8, domain='traffic'),
    dict(id='accusation', label='Обвинувачення / притягнення до відповідальності', role='procedure',
         patterns=['звинувачу*|обвинувачу* ~6 у|в', 'інкриміну*', 'пред\'явлен* ~3 обвинувачен*'], weight=0.3, domain='general'),
]
# суплементи до шаблонів базових понять (розмовні форми, виявлені в тестах v21)
PATTERN_SUPPLEMENTS = {
    'refusal_exam': ['відмовля* ~4 огляд*|освідчен*|продув*|тест*', 'відмовою ~3 огляд*',
                     'не ~2 погодив*|погоджув* ~3 продут*|дмухнут*|продувати|дмухати'],
    'theft': ['викрав|викрала|викрали ~3 велосипед*|автомобіл*|майно|речі|кошти|гроші|сумк*|ноутбук*', 'таємно ~2 заволод*'],
}

# ───────────────────────────── учасники ─────────────────────────────
ACTORS = [
    # (ключ, процесуальна роль, підпис, шаблон)
    ('police', 'prosecution', 'поліцейський', r"поліцейськ\w*|працівник\w*\s+(?:патрульної\s+)?поліці\w*|інспектор\w*(?:\s+\w*поліці\w*)?|"
                                             r"патрульн\w+|правоохоронц\w*|співробітник\w*\s+поліці\w*"),
    ('protocol', 'prosecution', 'протокол про правопорушення', r"(?:у|в)\s+протокол\w*|протоколом|згідно\s+(?:з|із)\s+протокол\w*|"
                                                              r"відповідно\s+до\s+протокол\w*"),
    ('prosecutor', 'prosecution', 'прокурор', r"прокурор\w*|сторон\w+\s+обвинувачення|державн\w+\s+обвинувач\w*"),
    ('defender', 'defense', 'захисник', r"захисник\w*|адвокат\w*|сторон\w+\s+захисту"),
    ('accused', 'defense', 'обвинувачений', r"обвинувачен(?:ий|ого|ому|им|а|ої|ій|у)\b|підозрюван\w+|засуджен(?:ий|ого|ому|им)\b"),
    ('person_liable', 'defense', 'особа, що притягується', r"особа,?\s+(?:яка|що)\s+притягу\w+(?:\s+до\s+\w+\s+відповідальності)?|"
                                                          r"правопорушник\w*|ОСОБА_\d+"),
    ('driver', 'defense', 'водій', r"водій|водія|водієві|водієм|водії|водіїв"),
    ('appellant', 'defense', 'апелянт / скаржник', r"апелянт\w*|скаржник\w*|особа,?\s+яка\s+подала\s+апеляційну\s+скаргу"),
    ('plaintiff', 'claimant', 'позивач', r"позивач\w*|заявник\w*|стягувач\w*"),
    ('defendant', 'respondent', 'відповідач', r"відповідач\w*|боржник\w*"),
    ('victim', 'victim', 'потерпілий', r"потерпіл\w+"),
    ('witness', 'witness', 'свідок', r"свід(?:ок|ка|ку|ки|ків|ком)\b|понят\w+"),
    ('expert', 'expert', 'експерт', r"експерт\w*|висновк\w*\s+експерт\w*"),
    ('representative', 'third_party', 'представник', r"представник\w*"),
    ('court', 'court', 'суд', r"(?:апеляційн\w+\s+|касаційн\w+\s+|місцев\w+\s+)?суд(?:ом|у|і)?(?:\s+першої\s+інстанції)?\b|"
                              r"колегі\w+\s+суддів|суддя\b|судом\b"),
]
_ACTOR_RES = [(k, role, label, re.compile(r'(?<![\w])(?:' + rx + r')', re.I | re.U)) for k, role, label, rx in ACTORS]
ACTOR_LABEL = {k: label for k, _r, label, _x in ACTORS}
ACTOR_ROLE = {k: role for k, role, _l, _x in ACTORS}
ACTOR_LABEL.update({'user': 'користувач', 'text': 'текст рішення (джерело не зазначене)', 'unknown': 'невідоме джерело'})
ACTOR_ROLE.update({'user': 'user', 'text': 'unknown', 'unknown': 'unknown', 'prosecution_generic': 'prosecution'})
ACTOR_LABEL['prosecution_generic'] = 'сторона обвинувачення (без уточнення)'

_W = r"(?:[\w'’-]+\s+)"
# мовленнєві / пропозиційні дієслова з підрядним «що»
SPEECH = r"(?:стверджу\w*|зазнач\w*|поясни\w*|пояснюва\w*|вказ\w*|вказу\w*|заяв\w*|заявля\w*|повідоми\w*|повідомля\w*|наполяга\w*|" \
         r"говор\w*|каже|казав\w*|сказа\w*|посила\w*|вважа\w*|наголош\w*|доводи\w*|доводить|показа\w*|зізна\w*|визна\w*|" \
         r"зауважи\w*|зауважу\w*|повідом\w*|звертає\s+увагу|скаржи\w*|зазнача\w*|" \
         r"підтверди(?:в|ла|ли|ло)\b|підтверджу(?:є|ють|вав|вала|вали)\b)"
ACCUSE = r"(?:звинувачу\w*|звинуватил\w*|обвинувачу\w*|обвинуватил\w*|інкриміну\w*|притягу\w*|притягнул\w*)"
DENY = r"(?:заперечу\w*|заперечи\w*|заперечува\w*|спростову\w*|спростува\w*|відкида\w*|оспорю\w*|оспорю\w*)"
COURT_POS = (r"(?:суд\w*\s+(?:першої\s+інстанції\s+|апеляційної\s+інстанції\s+)?(?:правильно\s+|обґрунтовано\s+)?"
             r"(?:встанови\w*|встановлю\w*|з'ясува\w*|дійш\w*\s+(?:до\s+)?(?:обґрунтованого\s+)?висновку|приходить\s+до\s+висновку|"
             r"вважає\s+(?:встановлен\w*|доведен\w*)|констату\w*|визнає\s+(?:встановлен\w*|доведен\w*))"
             r"|судом\s+(?:достовірно\s+|об'єктивно\s+)?встановлено|встановлено\s+(?:судом|в\s+судовому\s+засіданні)|"
             r"як\s+встановлено\s+судом|суд\s+вважає\s+доведеним)")
COURT_NEG = (r"(?:суд\w*\s+не\s+(?:встанови\w*|вбачає\w*|знаходить)|суд\w*\s+вважає\s+(?:недоведен\w*|не\s*доведен\w*)|"
             r"(?:не\s+доведен\w*|недоведен\w*)|не\s+знайш\w*\s+(?:свого\s+)?(?:об'єктивного\s+)?підтвердженн\w*|"
             r"не\s+підтвердж\w*|не\s+підтверджен\w*|не\s+встановлен\w*|відсутн\w+\s+(?:належн\w+\s+(?:і|та|й)\s+допустим\w+\s+)?"
             r"доказ\w*\s+(?:на\s+підтвердження|того|які\s+б)|не\s+надано\s+(?:жодн\w+\s+|належн\w+\s+(?:і|та|й)\s+допустим\w+\s+)?"
             r"доказ\w*|не\s+містять\s+(?:жодн\w+\s+)?доказ\w*)")
COURT_NEG_WRAP = (r"доказ\w*\s+(?:того|на\s+підтвердження(?:\s+того)?)\s*,?\s*(?:що\b)?(?P<inner>.{3,240}?)\s*,?\s+"
                  r"(?:суду\s+|позивачем\s+|стороною\s+обвинувачення\s+|органом\s+\w+\s+)?не\s+(?:надано|подано|наведено|здобуто|"
                  r"долучено|встановлено)")
QUOTE_SPEECH = re.compile(r"^\s*[«\"„“](?P<q>.+?)[»\"”]\s*,?\s*[—–-]\s*(?P<verb>" + SPEECH + r")\s+(?P<who>.{1,80}?)\s*[.!]?\s*$",
                          re.I | re.U)
_PARTY_NOUNS = re.compile(r"(?:доводи|довод\w*|твердженн\w*|пояснення|поясненн\w*|позиці\w*|версі\w*|аргумент\w*|посиланн\w*|"
                          r"заперечення|скарг\w*)\s+(?:[\w'’-]+\s+){0,2}$", re.I | re.U)
COURT_REJECT = (r"(?:суд\w*\s+(?:критично\s+оцінює|не\s+погоджу\w*\s+(?:з|із)|відхиля\w*|не\s+бере\s+до\s+уваги)|"
                r"спростову\w*|спростован\w*|є\s+безпідставн\w*|не\s+заслуговують\s+на\s+увагу)")
SUPPORT = (r"(?:спростову\w*|спростован\w*|підтвердж\w*|зафіксован\w*\s+на|зафіксован\w*\s+(?:у|в)|вбачається\s+з|згідно\s+(?:з|із)|"
           r"фіксу(?:є|ють|вав|вала|вало|вали)\b|зафіксова\w*|зафіксува\w*|"
           r"підтверджується|засвідчен\w*|відображен\w*\s+на)")
# рамка фіксації доказом (джерело — доказ, а не особа)
EVID_FIX = re.compile(r"(?:фіксу(?:є|ють|вав|вала|вало|вали)\b|зафіксова\w*|зафіксува\w*|відобража\w*|відображен\w*|"
                      r"засвідчу\w*|засвідчен\w*|містить\s+(?:відео)?запис\w*)", re.I | re.U)
# анафоричний об'єкт («відповідну заяву», «цей факт», «це») → положення, про яке йшлося безпосередньо перед цим
_ANAPHOR_OBJ = re.compile(r"(?:відповідн\w+|зазначен\w+|ц(?:ю|ей|і|ього|я|е)|так\w+)\s+(?:заяв\w*|факт\w*|обставин\w*|дії|дію|"
                          r"відмов\w*|поведінк\w*|подію)|\bце\b|\bцього\b", re.I | re.U)
# особа, щодо якої ведеться провадження: її визнання — твердження сторони проти власного інтересу, а не висновок суду
ADMITTING_ROLES = ('defense', 'respondent')
CONDITIONAL = r"(?:якщо|якби|у\s+разі|в\s+разі|за\s+умови|у\s+випадку|в\s+випадку|коли\s+б|чи\s+можна|гіпотетично)"
HEDGE = r"(?:можливо|ймовірно|імовірно|мабуть|нібито|начебто|очевидно|напевно|вірогідно)"
INSUFF = re.compile(
    r"недостатн\w*\s+(?:\S+\s+){0,2}доказ|доказ\w*\s+(?:\S+\s+){0,3}недостатн|не\s+надано\s+(?:\S+\s+){0,3}доказ|"
    r"(?:відсутн\w*|не\s+було|бракує|бракувало|немає)\s+(?:\S+\s+){0,3}доказ|не\s+містять\s+(?:\S+\s+){0,3}доказ|"
    r"поза\s+розумним\s+сумнівом\s+не\s+доведен|не\s+доведен\w*|недоведен\w*|не\s+знайш\w*\s+(?:свого\s+)?підтвердженн|"
    r"сукупніст\w*\s+доказ\w*\s+(?:\S+\s+){0,2}не\s+(?:є\s+)?достатн", re.I)
SUFF = re.compile(
    r"(?<!не\s)(?:сукупніст\w*\s+(?:\S+\s+){0,3}доказ\w*\s+(?:\S+\s+){0,4}доведен|доказ\w*\s+(?:\S+\s+){0,2}достатн|"
    r"повністю\s+доведен|поза\s+розумним\s+сумнівом\s+доведен|вин\w*\s+(?:\S+\s+){0,6}(?:повністю\s+)?доведен\w*\s+"
    r"(?:\S+\s+){0,6}доказ|знайшл\w*\s+(?:своє\s+)?(?:повне\s+)?підтвердженн)", re.I)
_TIME = re.compile(r"\b\d{1,2}\.\d{1,2}\.\d{2,4}(?:\s*(?:р\.|року))?|\b\d{4}-\d{2}-\d{2}\b|\bо\s+\d{1,2}[:.]\d{2}\b|"
                   r"\b(?:під\s+час|до|після|перед|згодом|раніше|того\s+ж\s+дня|наступного\s+дня)\s+(?:[\w'’-]+\s+){0,2}"
                   r"(?:огляд\w*|зупинк\w*|затриманн\w*|складанн\w*|засіданн\w*|ДТП|пригод\w*|події|розгляду)", re.I | re.U)
_SPLIT = re.compile(r";\s+|:\s+(?=[а-яіїєґa-z])|,\s+(?=(?:[\w'’ʼ-]+\s+){1,3}(?:немає|нема|не\s+було|не\s+існує|відсутн\w*)\b)|,\s+(?=(?:немає|нема|не\s+було|відсутн\w*)\s+[\w'’ʼ-]+)|(?<![\u00bb\u201d\x22,])\s+—\s+|,\s+(?=(?:а|але|проте|однак|натомість|тоді\s+як)\s)|\s+(?=(?:але|проте|однак|натомість)\s)|"
                    r"\s+(?=(?:та|і|й|а)\s+(?:(?:також|водночас|при\s+цьому|у\s+той\s+же\s+час|натомість)\s+)?" +
                    "(?:" + SPEECH + "|" + DENY + "|" + ACCUSE + r"|не\s+визна\w*)\b)", re.I | re.U)
_SKIP_ROLES = ('reasoning', 'evidence')
_PROP_ROLES = ('fact', 'procedure', 'argument')
_STOP_HEADS = frozenset(fold_word(w) for w in 'не ні без був була було були має мав мали від для при про під над за до на '
                                              'у в з із зі та і й а що як його її їх особа особи суд суду'.split())


@dataclass
class Assertion:
    id: int
    proposition: str
    label: str
    polarity: int                 # +1 — положення стверджується; −1 — заперечується (стверджується його відсутність)
    kind: str                     # claim | finding | not_established | support | description | hypothetical | question
    proof_status: str
    subject: str = ''
    action: str = ''
    object: str = ''
    negated: bool = False
    source: str = 'unknown'
    source_label: str = ''
    source_role: str = 'unknown'
    procedural_role: str = ''
    modality: str = 'asserted'    # asserted | conditional | question | hedged | quoted | reported
    temporal: str = ''
    legal_significance: str = ''
    quote: str = ''
    start: int = 0
    end: int = 0
    sentence: int = 0
    section: str = ''
    confidence: float = 0.0
    confidence_label: str = ''
    via: str = 'direct'           # direct | anaphora | implication
    evidence: list = field(default_factory=list)
    sufficiency: str = 'UNKNOWN'
    explanation: str = ''
    presupposed: bool = False     # v23: неявне звинувачення, яке передбачає заперечення («заперечує відмову»)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PropositionState:
    proposition: str
    label: str
    status: str = 'UNKNOWN'
    positive_sources: list = field(default_factory=list)
    negative_sources: list = field(default_factory=list)
    court_finding: str = 'UNKNOWN'          # established | established_negation | not_established | UNKNOWN
    evidence_sufficiency: str = 'UNKNOWN'   # sufficient | insufficient | UNKNOWN
    supporting_evidence: list = field(default_factory=list)
    assertions: list = field(default_factory=list)
    conflict_in_court_text: bool = False
    explanation: str = ''
    admitted_by: list = field(default_factory=list)   # особа, щодо якої ведеться провадження, визнала положення

    def to_dict(self) -> dict:
        return asdict(self)


class FactAnalysis:
    def __init__(self, clean: str, assertions: list[Assertion], states: dict[str, PropositionState], kind: str,
                 doc_sufficiency: str = 'UNKNOWN'):
        self.clean = clean
        self.assertions = assertions
        self.states = states
        self.kind = kind
        self.doc_sufficiency = doc_sufficiency

    def state(self, prop: str) -> PropositionState:
        return self.states.get(prop) or PropositionState(prop, prop)

    def status(self, prop: str) -> str:
        return self.state(prop).status

    def to_dict(self) -> dict:
        return {'engine': ENGINE_VERSION, 'kind': self.kind, 'assertions': [a.to_dict() for a in self.assertions],
                'states': {k: v.to_dict() for k, v in self.states.items()}, 'doc_sufficiency': self.doc_sufficiency}

    def summary_lines(self) -> list[str]:
        out = []
        for st in self.states.values():
            line = f'{st.label}: {st.status} ({STATUS_UK[st.status]})'
            if st.positive_sources:
                line += ' · стверджує: ' + ', '.join(ACTOR_LABEL.get(s, s) for s in st.positive_sources)
            if st.negative_sources:
                line += ' · заперечує: ' + ', '.join(ACTOR_LABEL.get(s, s) for s in st.negative_sources)
            line += f' · висновок суду: {FINDING_UK[st.court_finding]} · доказова достатність: ' \
                    f'{SUFFICIENCY_UK[st.evidence_sufficiency]}'
            out.append(line)
        return out


def build_ontology() -> Ontology:
    raw = copy.deepcopy(ontology_data.CONCEPTS)
    for c in raw:
        if c['id'] in PATTERN_SUPPLEMENTS:
            c['patterns'] = list(c['patterns']) + PATTERN_SUPPLEMENTS[c['id']]
    ids = {c['id'] for c in raw}
    for c in cats.all_concepts() + V22_CONCEPTS:
        if c['id'] not in ids:
            raw.append(copy.deepcopy(c))
            ids.add(c['id'])
    return Ontology(raw, source='builtin')


_ONTO: Ontology | None = None


def default_ontology() -> Ontology:
    global _ONTO
    if _ONTO is None:
        _ONTO = build_ontology()
    return _ONTO


def _significance(onto: Ontology, cid: str) -> str:
    c = onto.get(cid)
    if c is None:
        return ''
    norms = [f'{art} {code}' for (code, art), ids in ontology_data.NORM_CONCEPT_HINTS.items() if cid in ids]
    role = {'fact': 'юридичний факт', 'procedure': 'процесуальна обставина', 'argument': 'аргумент / підстава',
            'evidence': 'доказ'}.get(c.role, c.role)
    out = role + (' · ознака складу за ст. ' + ', '.join(norms) if norms else '')
    if c.weight >= 0.8:
        out += ' · висока юридична вага'
    return out


def _conf_label(x: float) -> str:
    return 'висока' if x >= 0.8 else 'середня' if x >= 0.6 else 'низька'


class AssertionEngine:
    """``analyze(text, kind='document'|'query', sections=None)`` → FactAnalysis."""

    def __init__(self, onto: Ontology | None = None):
        self.onto = onto or default_ontology()
        self._heads = self._build_heads()

    def _build_heads(self) -> dict[str, list[str]]:
        """Опорні слова понять для анафори («заперечує відмову» → «відмова від огляду», згадана раніше)."""
        heads: dict[str, list[str]] = {}
        try:
            from jurimetrics_ai.legal22.categories import HEADLESS_PATTERNS
        except Exception:  # noqa: BLE001
            HEADLESS_PATTERNS = frozenset()
        for cid, c in self.onto.concepts.items():
            if c.role not in _PROP_ROLES:
                continue
            for p in c.patterns:
                if p in HEADLESS_PATTERNS:
                    continue
                first = p.split()[0]
                for alt in first.split('|'):
                    stem = fold_word(alt.rstrip('*'))
                    if len(stem) >= 5 and stem not in _STOP_HEADS and '~' not in stem:
                        heads.setdefault(stem, [])
                        if cid not in heads[stem]:
                            heads[stem].append(cid)
        return heads

    # ── публічний API ──
    def analyze(self, text: str, *, kind: str = 'document', sections: dict | None = None) -> FactAnalysis:
        clean = clean_text(text or '')
        assertions: list[Assertion] = []
        discourse: list[str] = []         # поняття в порядку згадування
        subjects: dict[str, str] = {}     # поняття → останній відомий суб'єкт дії
        last_actor: str = ''
        doc_suff = 'UNKNOWN'
        for si, (a, b) in enumerate(split_sentences(clean)):
            sent = clean[a:b]
            if not sent.strip():
                continue
            section = _section_at(sections, a) if sections else ''
            if section == 'dispositive':
                continue                  # резолютивна частина — результат, а не факти
            s_suff = _sufficiency(sent)
            if s_suff != 'UNKNOWN' and kind == 'document':
                doc_suff = s_suff if doc_suff in ('UNKNOWN', s_suff) else 'conflict'
            question = sent.rstrip().endswith('?') or bool(re.match(r'\s*(?:чи|а\s+чи)\b', sent, re.I))
            prev_actor, carry = '', None
            for (ca, cb, sep) in _split_clauses(sent):
                clause = sent[ca:cb]
                ctx = {'clean': clean, 'offset': a + ca, 'si': si, 'section': section, 'kind': kind, 'question': question,
                       'inherited': prev_actor or last_actor, 'discourse': discourse, 'subjects': subjects, 's_suff': s_suff,
                       'carry': carry if sep in (',а', ';', 'та', 'і', 'й', 'а', '') else None}
                new, actor, frame = self._clause(clause, ctx)
                subst = [a for a in new if a.proposition not in _ROLE_ONLY]
                if not subst:
                    # клауза без власного положення: «Водій це заперечує», «поліцейський стверджує протилежне»
                    new = new + self._contrary(clause, ctx, assertions)
                else:
                    # «Водій каже, що не відмовлявся, свідок повідомив інакше» — суперечність у тій самій клаузі ПІСЛЯ згадки
                    tail_at = max(a.end for a in subst) - ctx['offset']
                    if 0 < tail_at < len(clause) and (_CONTRARY.search(clause, tail_at) or _DENY_ANAPHOR.search(clause, tail_at)):
                        new = new + self._contrary(clause[tail_at:], dict(ctx, offset=ctx['offset'] + tail_at), assertions + new,
                                                   allow_object=False)
                    elif frame and frame['type'] == 'deny':
                        # «Водій вину не визнав, факт відмови заперечив» — об'єкт заперечення («факт відмови») не став
                        # власним поняттям клаузи; це положення, про яке йшлося раніше
                        cut = max(clause.rfind(',', 0, frame['pos']), clause.rfind(';', 0, frame['pos'])) + 1
                        obj_text = clause[cut:frame['pos']]
                        if obj_text.strip() and not any(_stems_overlap(obj_text, a.label) for a in subst):
                            new = new + self._contrary(clause[cut:], dict(ctx, offset=ctx['offset'] + cut,
                                                                          inherited=actor or ctx['inherited']), assertions + new)
                if actor:
                    prev_actor = actor
                carry = (frame['type'], actor) if frame and frame['type'] in ('speech', 'accuse') and actor else \
                    (carry if not frame else None)
                assertions.extend(new)
            if prev_actor:
                last_actor = prev_actor
        for i, x in enumerate(assertions, 1):
            x.id = i
        assertions = self._implications(assertions, discourse)
        states = self._aggregate(assertions)
        return FactAnalysis(clean, assertions, states, kind, doc_suff)

    # ── протилежне / анафоричне заперечення іншого джерела (доопрацювання 2026-11-09) ──
    def _contrary(self, clause: str, ctx: dict, prior: list, *, allow_object: bool = True) -> list:
        """«Поліцейський стверджує протилежне», «Водій це заперечує», «з цим не погоджується», «факт відмови заперечив».

        Клауза без власного поняття, що суперечить попередньому твердженню, стає окремим твердженням ТОГО Ж положення
        від свого джерела з протилежною полярністю. Тоді агрегування дає «спірне» (різні джерела) або «невідомо» (одне
        джерело суперечить собі), а не «заперечується». Висновків суду цей крок не створює."""
        if ctx['question'] or re.search(COURT_POS + '|' + COURT_REJECT, clause, re.I | re.U):
            return []
        mode, m = '', _CONTRARY.search(clause)
        if m:
            mode, vpos = 'opposite', m.start('verb')
        else:
            m = _DENY_ANAPHOR.search(clause)
            if m:
                mode, vpos = 'deny', m.start()
            else:
                m = re.search(DENY, clause, re.I | re.U) if allow_object else None
                if m and not re.search(r"\bне\s+$", clause[:m.start()]):
                    mode, vpos = 'deny_obj', m.start()
        if not mode:
            return []
        refs = [a for a in prior if a.kind in ('claim', 'description', 'support') and not a.presupposed
                and a.proposition not in _ROLE_ONLY]
        if not refs:
            return []
        group = {}
        if mode == 'deny_obj':
            # заперечення з іменним об'єктом: положення, назва якого збігається з об'єктом, — найновіше з усіх попередніх
            for a in sorted(refs, key=lambda a: a.start):
                if _stems_overlap(clause[:vpos], a.label):
                    group[a.proposition] = a
            if not group:
                return []
            last_prop = max(group.values(), key=lambda a: a.start).proposition
            group = {last_prop: group[last_prop]}
        else:
            last = max(refs, key=lambda a: a.start)
            for a in sorted((a for a in refs if a.sentence == last.sentence), key=lambda a: a.start):
                group[a.proposition] = a               # останнє твердження про кожне положення
        actor = _actor_before(clause, vpos)[0] or ctx['inherited'] or ('user' if ctx['kind'] == 'query' else 'text')
        if actor == 'court':
            return []
        out = []
        for prop, ref in group.items():
            pol = -1 if mode == 'deny_obj' else -ref.polarity
            y = copy.copy(ref)
            y.polarity, y.negated, y.kind, y.source = pol, pol < 0, 'claim', actor
            y.source_label = ACTOR_LABEL.get(actor, 'сторона обвинувачення (без уточнення)' if actor == 'prosecution_generic' else actor)
            y.source_role = ACTOR_ROLE.get(actor, 'unknown')
            y.procedural_role = ROLE_UK.get(y.source_role, y.source_role)
            y.modality, y.proof_status = 'reported', _assertion_status('claim', pol)
            y.quote = ctx['clean'][ctx['offset']:ctx['offset'] + len(clause)].strip()[:600]
            y.start, y.end = ctx['offset'] + m.start(), ctx['offset'] + m.end()
            y.sentence, y.section, y.via = ctx['si'], ctx['section'], 'contrary'
            y.confidence = 0.6
            y.confidence_label = _conf_label(0.6)
            y.evidence, y.presupposed, y.sufficiency = [], False, 'UNKNOWN'
            y.explanation = (f'{ACTOR_LABEL.get(actor, actor)} суперечить попередньому твердженню щодо «{ref.label}» '
                             f'(«{m.group(0).strip()}») — положення спірне, висновку суду тут немає')
            out.append(y)
        return out

    # ── клауза ──
    def _clause(self, clause: str, ctx: dict):
        clean, offset, kind, section = ctx['clean'], ctx['offset'], ctx['kind'], ctx['section']
        frame = _frame(clause)
        if frame is None:
            # доопрацювання 2026-11-09: «інспектор вказує на відмову» — твердження особи, а не опис від користувача / тексту
            nm = _NOMINAL_SPEECH.search(clause)
            if nm and _actor_before(clause, nm.start())[0] not in ('', 'court', 'protocol'):
                frame = {'type': 'speech', 'pos': nm.start(), 'end': nm.end(), 'text': nm.group(0)}
        ftype = frame['type'] if frame else ''
        if frame and frame.get('actor_text'):
            actor, _span = _actor_before(frame['actor_text'], len(frame['actor_text']))
            _span = None
        else:
            actor, _span = _actor_before(clause, frame['pos'] if frame else len(clause))
        party_actor = ''
        if ftype == 'accuse' and ACTOR_ROLE.get(actor, '') != 'prosecution':
            actor = 'prosecution_generic'    # «водіїв звинувачували у…» — особа перед дієсловом є обвинуваченою, а не джерелом
        if ftype in ('court_pos', 'court_neg', 'court_reject'):
            if actor and actor != 'court' and _span and _PARTY_NOUNS.search(clause[:_span[0]]):
                party_actor = actor          # «доводи захисника … спростовуються» — твердження сторони + висновок суду
            actor = 'court'
        if not actor and ftype in ('speech', 'deny', 'admit', 'accuse'):
            low = clause[:frame['pos']].strip().casefold()
            if low in ('', 'та', 'і', 'й', 'а', 'але', 'проте', 'також') or re.match(r'^(?:він|вона|вони|той|та|також|при\s+цьому)\b', low):
                actor = ctx['inherited']
        if not frame and ctx.get('carry'):
            ftype, actor = ctx['carry']          # продовження непрямої мови тієї самої особи («…, а водій не відмовлявся»)
            frame = {'type': ftype, 'pos': 0, 'end': 0, 'text': ''}
        # зміст: сигнал рамки маскується пробілами (зміщення зберігаються)
        if frame and frame.get('inner'):
            ia, ib = frame['inner']
            masked = ' ' * ia + clause[ia:ib] + ' ' * (len(clause) - ib)
        elif frame and frame['end']:
            if ftype in ('court_neg', 'court_reject') and frame['pos'] > 2:
                masked = clause[:frame['pos']] + ' ' * (frame['end'] - frame['pos']) + clause[frame['end']:]
            else:
                masked = ' ' * frame['end'] + clause[frame['end']:]
        else:
            masked = clause
        if _span and frame:      # джерело твердження — не зміст («доводи захисника» ≠ поняття «участь захисника»)
            masked = masked[:_span[0]] + ' ' * (_span[1] - _span[0]) + masked[_span[1]:]
        mentions = [m for m in self._mentions(masked) if self.onto.role(m.concept) in _PROP_ROLES and m.concept != 'driver_role']
        if not mentions and ftype in ('deny', 'admit', 'court_neg', 'court_reject'):
            mentions = self._anaphora(masked, ctx['discourse'])
        if not mentions and ftype in ('deny', 'admit') and frame['pos'] > 2:
            # «Факт відмови водій заперечує» — об'єкт стоїть перед дієсловом
            before = clause[:frame['pos']] + ' ' * (len(clause) - frame['pos'])
            mentions = [m for m in self._mentions(before) if self.onto.role(m.concept) in _PROP_ROLES] or \
                self._anaphora(before, ctx['discourse'])
        # фіксація доказом: «Відеозапис фіксує відмову», «На відеозаписі зафіксовано відповідну заяву» — об'єкт часто
        # анафоричний; він відновлюється за опорним словом або як положення, про яке йшлося безпосередньо перед цим.
        fix = None if ftype in ('court_pos', 'court_neg', 'court_reject', 'deny') else EVID_FIX.search(clause)
        if fix and not mentions and any(self.onto.role(m.concept) == 'evidence' for m in self._mentions(clause)):
            mentions = self._anaphora(' ' * fix.end() + masked[fix.end():], ctx['discourse'], generic=True)
        evid = []
        if mentions and re.search(SUPPORT, clause, re.I):   # пошук доказів у клаузі — лише якщо є рамка підтвердження
            evid = sorted({m.concept for m in self._mentions(clause) if self.onto.role(m.concept) == 'evidence'})
        supported = bool(evid)
        cond = bool(re.search(r'(?:^|[\s,(])' + CONDITIONAL + r'\b', clause, re.I))
        hedge = bool(re.search(r'(?<![\w])' + HEDGE + r'(?![\w])', clause, re.I))
        quoted = bool(re.search(r'[«"„“].{3,}[»"”]', clause))
        temporal = '; '.join(dict.fromkeys(m.group(0) for m in _TIME.finditer(clause)))[:200]
        content_subject = _subject_in(masked[frame['end']:] if frame and frame['end'] and not frame.get('inner') else masked)
        out = []
        for m in mentions:
            via = getattr(m, 'via', 'direct')
            pol = m.polarity
            modality = 'asserted'
            if cond:
                modality = 'conditional'
            elif ctx['question'] or m.status == 'asked':
                modality = 'question'
            elif hedge or m.status == 'uncertain':
                modality = 'hedged'
            elif quoted:
                modality = 'quoted'
            elif ftype in ('speech', 'deny', 'admit', 'accuse'):
                modality = 'reported'
            subject = content_subject or (ctx['subjects'].get(m.concept, '') if via == 'anaphora' else '') or \
                (ACTOR_LABEL.get(actor, '') if ftype in ('speech', 'deny', 'admit') and actor not in ('', 'court', 'protocol') else '')
            pieces = []   # (kind, polarity, source)
            if modality in ('conditional', 'question'):
                pieces.append(('hypothetical' if modality == 'conditional' else 'question', pol,
                               (actor if frame and actor else ('user' if kind == 'query' else 'text'))))
            elif ftype == 'court_pos':
                if pol < 0 and _NOT_PROVEN.search(clause, m.start):
                    # «суд дійшов висновку, що факт відмови не доведено» — суд НЕ встановив факт; висновку «відмови не було»
                    # у тексті немає, тож він суду не приписується (доопрацювання 2026-11-09)
                    pieces.append(('not_established', 1, 'court'))
                else:
                    pieces.append(('finding', pol, 'court'))
            elif ftype == 'court_neg':
                if party_actor:
                    pieces.append(('claim', pol, party_actor))
                pieces.append(('not_established' if pol > 0 else 'neg_not_established', pol, 'court'))
            elif ftype == 'court_reject':
                if party_actor:
                    pieces.append(('claim', pol, party_actor))
                pieces.append(('finding', -pol, 'court'))
            elif ftype in ('speech', 'admit', 'accuse'):
                pieces.append(('finding' if actor == 'court' else 'claim', pol, actor or ('prosecution_generic' if ftype == 'accuse'
                                                                                          else 'text')))
            elif ftype == 'deny':
                pieces.append(('claim', -pol, actor or 'text'))
                # v23: пресупозиція заперечення в описі: «водій заперечує відмову» — заперечують те, що комусь ЗАКИДАЮТЬ;
                # положення стає спірним (обвинувачення стверджує ↔ особа заперечує), а не просто «заперечується».
                if kind == 'query' and pol > 0 and not re.search(r"(?:що|те,?\s+що)\s*$", frame.get('text') or ''):
                    pieces.append(('presupposed', pol, 'prosecution_generic'))
            elif kind == 'document' and section == 'reasoning' and _court_voice(clause):
                pieces.append(('finding', pol, 'court'))
            else:
                pieces.append(('description', pol, 'user' if kind == 'query' else 'text'))
            for k, p, src in pieces:
                presup = k == 'presupposed'
                if presup:
                    k = 'claim'
                if k in ('claim', 'description') and supported and p > 0:
                    k = 'support'
                status = _assertion_status(k, p)
                conf = 0.9 if frame and frame.get('text') else (0.75 if frame else 0.7)
                if via == 'anaphora':
                    conf -= 0.25
                if modality == 'hedged':
                    conf -= 0.2
                if k == 'description' and kind == 'document':
                    conf -= 0.1
                conf = round(max(0.2, min(0.95, conf)), 2)
                srole = ACTOR_ROLE.get(src, 'prosecution' if src == 'prosecution_generic' else 'unknown')
                slabel = ACTOR_LABEL.get(src, 'сторона обвинувачення' if src == 'prosecution_generic' else src)
                out.append(Assertion(
                    id=0, proposition=m.concept, label=self.onto.label(m.concept), polarity=p, kind=k, proof_status=status,
                    subject=subject, action=self.onto.label(m.concept), object=_object_of(m.text), negated=p < 0, source=src,
                    source_label=slabel, source_role=srole, procedural_role=ROLE_UK.get(srole, srole), modality=modality,
                    temporal=temporal, legal_significance=_significance(self.onto, m.concept),
                    quote=clean[offset:offset + len(clause)].strip(), start=offset + m.start, end=offset + m.end,
                    sentence=ctx['si'], section=section, confidence=conf, confidence_label=_conf_label(conf), via=via,
                    evidence=evid if (supported and k in ('support', 'finding')) else [],
                    sufficiency=ctx['s_suff'] if k not in ('hypothetical', 'question', 'neg_not_established') else 'UNKNOWN',
                    explanation=('пресупозиція рамки заперечення: заперечують те, що особі закидають (обвинувачення в описі '
                                 'не назване прямо)') if presup else _explain(ftype, k, p, src, via, modality), presupposed=presup))
            if subject:
                ctx['subjects'][m.concept] = subject
            disc = ctx['discourse']
            if m.concept in disc:
                disc.remove(m.concept)
            disc.append(m.concept)
        return out, actor, frame

    def _mentions(self, text: str):
        if not text.strip():
            return []
        _clean, ms = self.onto.find(text)
        out = []
        for m in ms:
            if m.subsumed_by and self.onto.role(m.concept) not in _PROP_ROLES:
                continue
            if m.concept in MENTION_SENSITIVE:
                before = _clean[max(0, m.start - 80):m.start]
                if _MENTION_FRAME.search(before) or _SIGNS_FRAME.search(before) or _TERM_FRAME.search(before):
                    continue      # «огляд на стан сп'яніння» — назва поняття, а не твердження про сп'яніння
            out.append(m)
        return out

    def _anaphora(self, text: str, discourse: list[str], *, generic: bool = False):
        """Опорне слово без повного шаблону («відмову», «факт відмови») → поняття, згадане раніше в тексті.

        Якщо раніше поняття не згадувалося, а опорне слово однозначне (належить лише одному поняттю онтології) —
        поняття відновлюється за самим опорним словом (via='head'). ``generic`` — також загальні анафори
        («відповідну заяву», «цей факт», «це») → останнє обговорюване положення."""
        from jurimetrics_ai.autonomous_engine.matcher import Mention

        def mk(cid, a, b, word, via):
            neg = bool(re.search(r"\bне\s+(?:[\w'’-]+\s+)?$", text[:a], re.I))
            m = Mention(concept=cid, start=a, end=b, sent=0, status='negated' if neg else 'asserted',
                        polarity=-1 if neg else 1, text=word)
            m.via = via
            return [m]
        unique = None
        for tm in TOKEN_RE.finditer(text):
            w = fold_word(tm.group(0))
            for stem, cids in self._heads.items():
                if w.startswith(stem):
                    for cid in reversed(discourse):
                        if cid in cids:
                            return mk(cid, tm.start(), tm.end(), tm.group(0), 'anaphora')
                    if unique is None and len(cids) == 1:
                        unique = (cids[0], tm.start(), tm.end(), tm.group(0))
        if generic and discourse:
            g = _ANAPHOR_OBJ.search(text)
            if g:
                return mk(discourse[-1], g.start(), g.end(), g.group(0), 'anaphora')
        if unique is not None:
            return mk(*unique, 'head')
        return []

    def _implications(self, assertions: list[Assertion], discourse: list[str]) -> list[Assertion]:
        """Протилежні поняття (``opposes``): «погоджувався пройти огляд» ⇒ заперечення «відмови від огляду» тим самим джерелом."""
        out = list(assertions)
        have = {(x.proposition, x.source, x.polarity, x.kind) for x in assertions}
        nid = len(assertions)
        first_pos: dict[str, int] = {}
        for x in sorted(assertions, key=lambda z: z.start):
            first_pos.setdefault(x.proposition, x.start)
        for x in assertions:
            if x.polarity <= 0 or x.kind in ('hypothetical', 'question') or x.via != 'direct':
                continue
            c = self.onto.get(x.proposition)
            if c is None:
                continue
            for opp in c.opposes:
                if opp not in first_pos or first_pos[opp] > x.start:
                    continue          # виводимо лише щодо положення, яке вже обговорювалося раніше в тексті
                key = (opp, x.source, -1, x.kind)
                if key in have:
                    continue
                have.add(key)
                nid += 1
                y = copy.copy(x)
                y.id, y.proposition, y.label = nid, opp, self.onto.label(opp)
                y.polarity, y.negated = -1, True
                y.proof_status = _assertion_status(x.kind if x.kind != 'support' else 'claim', -1)
                y.via = 'implication'
                y.confidence = round(max(0.2, x.confidence - 0.25), 2)
                y.confidence_label = _conf_label(y.confidence)
                y.legal_significance = _significance(self.onto, opp)
                y.explanation = f'логічно випливає з твердження «{x.label}» (поняття протилежні)'
                y.evidence = []
                out.append(y)
        return out

    # ── агрегація ──
    def _aggregate(self, assertions: list[Assertion]) -> dict[str, PropositionState]:
        by: dict[str, list[Assertion]] = {}
        for x in assertions:
            by.setdefault(x.proposition, []).append(x)
        states = {}
        for prop, xs in by.items():
            st = PropositionState(prop, xs[0].label, assertions=[x.id for x in xs])
            real = [x for x in xs if x.kind not in ('hypothetical', 'question')]
            court = [x for x in real if x.kind in ('finding', 'not_established')]
            pos = [x for x in real if x.kind in ('claim', 'support', 'description') and x.polarity > 0]
            explicit = [x for x in pos if not x.presupposed]
            if explicit or not any(x.polarity < 0 for x in real):
                pos = explicit                 # неявне звинувачення потрібне лише тоді, коли явного немає
            neg = [x for x in real if x.kind in ('claim', 'description') and x.polarity < 0]
            st.positive_sources = list(dict.fromkeys(x.source for x in pos))
            st.negative_sources = list(dict.fromkeys(x.source for x in neg))
            st.supporting_evidence = sorted({e for x in real for e in x.evidence})
            st.admitted_by = list(dict.fromkeys(x.source for x in pos if ACTOR_ROLE.get(x.source) in ADMITTING_ROLES
                                                and x.kind in ('claim', 'support')))
            if court:
                kinds = {('pos' if (x.kind == 'finding' and x.polarity > 0) else 'neg') for x in court}
                st.conflict_in_court_text = len(kinds) > 1
                last = max(court, key=lambda x: x.start)
                if last.kind == 'not_established':
                    st.court_finding, st.status = 'not_established', 'NOT_ESTABLISHED'
                elif last.polarity < 0:
                    st.court_finding, st.status = 'established_negation', 'NOT_ESTABLISHED'
                else:
                    st.court_finding, st.status = 'established', 'ESTABLISHED_BY_COURT'
                st.explanation = 'визначено за висновком суду' + (' (у тексті є різні висновки судів — враховано останній)'
                                                                  if st.conflict_in_court_text else '')
            elif pos and neg and (set(st.positive_sources) != set(st.negative_sources) or len(st.positive_sources) > 1):
                st.status = 'DISPUTED'
                st.explanation = 'одне джерело стверджує, інше заперечує; висновку суду в тексті немає'
            elif pos and neg:
                st.status = 'UNKNOWN'
                st.explanation = 'суперечливі твердження одного джерела'
            elif pos and any(x.kind == 'support' for x in pos):
                st.status = 'SUPPORTED'
                st.explanation = 'твердження супроводжується посиланням на доказ (оцінки доказу судом у тексті немає)'
            elif pos:
                st.status = 'ALLEGED'
                st.explanation = 'лише твердження без висновку суду'
            elif neg:
                st.status = 'DENIED'
                st.explanation = 'лише заперечення без висновку суду'
            else:
                st.status = 'UNKNOWN'
                st.explanation = 'лише умовні / питальні згадки'
            if st.admitted_by and not neg and not court:
                st.explanation += ('; положення визнає ' + ', '.join(ACTOR_LABEL.get(a, a) for a in st.admitted_by) +
                                   ' — це позиція сторони, а не висновок суду')
            suff = [x.sufficiency for x in real if x.sufficiency != 'UNKNOWN']
            if st.court_finding == 'not_established' and not suff:
                suff = ['insufficient']
            if suff:
                st.evidence_sufficiency = 'insufficient' if 'insufficient' in suff and st.court_finding != 'established' \
                    else suff[-1]
            states[prop] = st
        return states


# ───────────────────────────── допоміжні функції ─────────────────────────────
def _section_at(sections: dict, pos: int) -> str:
    for name, (a, b) in sections.items():
        if a <= pos < b:
            return name
    return ''


def _split_clauses(sent: str) -> list[tuple[int, int, str]]:
    """Клаузи речення: (початок, кінець, розділювач перед клаузою)."""
    out, start, sep = [], 0, ''
    for m in _SPLIT.finditer(sent):
        if m.start() > start:
            out.append((start, m.start(), sep))
        sep_txt = (m.group(0) + sent[m.end():m.end() + 8]).strip().casefold()
        sep = ';' if sep_txt.startswith(';') else (',а' if sep_txt.startswith(', а') else sep_txt.split()[0] if sep_txt else '')
        start = m.end()
    out.append((start, len(sent), sep))
    return [(a, b, s) for a, b, s in out if sent[a:b].strip()]


# ── доопрацювання 2026-11-09: суперечливі твердження різних джерел ──
_OPPOSITE = r"(?:протилежн\w*|інакше|інакш\w*|зворотн\w*|навпаки|по-іншому)"
# «поліцейський стверджує протилежне», «свідок повідомив інакше», «водій наполягає на протилежному», «пояснив суду інакше»
_CONTRARY = re.compile(r"(?P<verb>" + SPEECH + r"|запевня\w*|свідч\w*|перекону\w*)(?:\s+[\w'’-]+){0,2}?\s+(?:на\s+|про\s+)?"
                       + _OPPOSITE + r"(?![\w])", re.I | re.U)
_ANA_OBJ = r"(?:це|цього|цей\s+факт|цю\s+обставину|ці\s+обставини|таке|зазначене|вказане|ці\s+твердження|ці\s+доводи)"
# «водій це заперечує», «заперечує цей факт», «з цим не погоджується», «із цим не згоден»
_DENY_ANAPHOR = re.compile(r"(?:(?<![\w])" + _ANA_OBJ + r"\s+(?:[\w'’-]+\s+)?" + DENY + r"|" + DENY + r"\s+(?:[\w'’-]+\s+)?" + _ANA_OBJ +
                           r"(?![\w])|(?:з|із)\s+(?:цим|цього|таким|зазначеним|цим\s+твердженням|цими\s+твердженнями)\s+"
                           r"(?:[\w'’-]+\s+)?не\s+(?:погоджу\w*|згод\w*)|не\s+(?:погоджу\w*|згод\w*)\s+(?:з|із)\s+"
                           r"(?:цим|цього|таким|зазначеним|цим\s+твердженням|цими\s+твердженнями))", re.I | re.U)
# мовленнєве дієслово з ІМЕННИМ додатком: «інспектор вказує на відмову», «захисник посилається на відсутність …»
_NOMINAL_SPEECH = re.compile(r"(?:вказу\w*|вказа\w*|посила\w*|наголошу\w*|наголоси\w*|повідоми\w*|повідомля\w*|заяви\w*|"
                             r"заявля\w*|стверджу\w*|наполяга\w*|скаржи\w*|зазнача\w*)\s+(?:на|про)\s+(?!" + _OPPOSITE + r")",
                             re.I | re.U)
# «не доведено / не підтверджено / не знайшло підтвердження» — суд НЕ встановив, а не «встановив протилежне»
_GENERIC_OBJ = frozenset({'факт', 'обстав', 'доказ', 'твердж', 'заяв', 'запере'})


def _stems_overlap(text: str, label: str) -> bool:
    """Об'єкт заперечення («факт відмови») ↔ назва положення («Відмова від проходження огляду…»): спільна основа ≥ 4 літер
    (основи можуть мати різну довжину: «видм» / «видмов»)."""
    a = {x for x in content_stems(text) if len(x) >= 4 and x not in _GENERIC_OBJ}
    b = {x for x in content_stems(label) if len(x) >= 4}
    return any(x.startswith(y) or y.startswith(x) for x in a for y in b)


_ROLE_ONLY = frozenset({'driver_role'})      # поняття-роль («водій»), а не положення, яке можна стверджувати чи заперечувати
_NOT_PROVEN = re.compile(r"(?:не\s+доведен\w*|недоведен\w*|не\s+підтвердж\w*|не\s+знайш\w*\s+(?:свого\s+)?(?:об'єктивного\s+)?"
                         r"підтвердженн\w*|не\s+встановлен\w*|не\s+було\s+доведено)", re.I | re.U)

_FRAME_RES = [
    ('court_neg', re.compile(COURT_NEG, re.I | re.U)),
    ('court_reject', re.compile(COURT_REJECT, re.I | re.U)),
    ('court_pos', re.compile(COURT_POS, re.I | re.U)),
    ('admit', re.compile(r"\bне\s+" + DENY + r"(?:\s*,?\s*що)?", re.I | re.U)),
    ('deny', re.compile(DENY + r"(?:\s*,?\s*(?:що|факт\w*|те,?\s+що))?", re.I | re.U)),
    ('admit', re.compile(r"(?:визна(?:в|ла|ли|є|ють)|підтверди(?:в|ла|ли)|підтверджу(?:є|ють)|зізна(?:вся|лася|лись|ється))\b"
                         r"(?!\s*,?\s*що\b)(?!\s+(?:свою\s+|повністю\s+|частково\s+)?(?:вин\w*|позов\w*|позовн\w*))"
                         r"(?:\s+(?:факт\w*|свою|своєї))?", re.I | re.U)),
    ('accuse', re.compile(ACCUSE + r"(?:\s+(?:[\w'’-]+\s+){0,3}?(?:у|в)\b)?", re.I | re.U)),
    ('speech', re.compile(SPEECH + r"(?:\s+(?:[\w'’-]+\s+){0,4}?)?\s*,?\s*(?:що|нібито|начебто)\b", re.I | re.U)),
    ('speech', re.compile(r"(?:за\s+словами|на\s+думку|згідно\s+з\s+поясненнями|як\s+пояснив\w*|як\s+зазнач\w*)\s+(?:[\w'’-]+\s+){0,3}?"
                          r"[\w'’-]+\s*,", re.I | re.U)),
]


def _frame(clause: str) -> dict | None:
    q = QUOTE_SPEECH.match(clause)
    if q:
        return {'type': 'speech', 'pos': 0, 'end': 0, 'text': q.group('verb'), 'inner': (q.start('q'), q.end('q')),
                'actor_text': q.group('who')}
    w = re.search(COURT_NEG_WRAP, clause, re.I | re.U)
    best = {'type': 'court_neg', 'pos': w.start(), 'end': w.end(), 'text': w.group(0), 'inner': (w.start('inner'), w.end('inner'))} \
        if w else None
    for kind, rx in _FRAME_RES:
        for m in rx.finditer(clause):
            if kind == 'deny' and re.search(r"\bне\s+$", clause[:m.start()]):
                continue             # «не заперечує» — це визнання (admit)
            if kind == 'admit' and re.search(r"(?:вин\w*|позов\w*|провин\w*)\s+(?:[\w'’-]+\s+){0,2}$", clause[:m.start()], re.I):
                continue             # «вину визнав», «позов визнав» — окремі поняття онтології (не рамка визнання факту)
            cand = {'type': kind, 'pos': m.start(), 'end': m.end(), 'text': m.group(0)}
            if best is None or cand['pos'] < best['pos']:
                best = cand          # пріоритет: найраніша позиція; при рівності — порядок у списку
            break
    return best


def _actor_before(clause: str, pos: int) -> tuple[str, tuple[int, int] | None]:
    head = clause[:pos]
    best = None
    for key, _role, _label, rx in _ACTOR_RES:
        for m in rx.finditer(head):
            if best is None or m.start() < best[1][0] or (m.start() == best[1][0] and key != 'court'):
                if key == 'court' and best is not None:
                    continue
                best = (key, (m.start(), m.end()))
    if best is None:
        # «За словами водія, …» / «На думку захисника, …»
        m = re.match(r"\s*(?:за\s+словами|на\s+думку|згідно\s+з\s+поясненнями|як\s+пояснив\w*|як\s+зазнач\w*)\s+(.{0,60}?),",
                     clause, re.I | re.U)
        if m:
            for key, _role, _label, rx in _ACTOR_RES:
                if rx.search(m.group(1)):
                    return key, (m.start(1), m.end(1))
        return '', None
    return best


def _subject_in(content: str) -> str:
    for key, _role, label, rx in _ACTOR_RES:
        if key in ('court', 'protocol'):
            continue
        m = rx.search(content[:80])
        if m:
            return label
    return ''


def _object_of(text: str) -> str:
    return re.sub(r'\s+', ' ', text or '').strip()[:80]


def _court_voice(clause: str) -> bool:
    return bool(re.match(r"\s*(?:таким\s+чином|отже|за\s+таких\s+обставин|з\s+урахуванням|враховуючи|оцінивши|дослідивши|"
                         r"проаналізувавши|з\s+матеріалів\s+справи\s+(?:вбачається|встановлено)|судом\s+встановлено|"
                         r"вина\b|винуватість\b|суд\b)", clause, re.I | re.U))


def _sufficiency(sent: str) -> str:
    if INSUFF.search(sent):
        return 'insufficient'
    if SUFF.search(sent):
        return 'sufficient'
    return 'UNKNOWN'


def _assertion_status(kind: str, pol: int) -> str:
    if kind in ('hypothetical', 'question'):
        return 'UNKNOWN'
    if kind == 'finding':
        return 'ESTABLISHED_BY_COURT' if pol > 0 else 'NOT_ESTABLISHED'
    if kind == 'not_established':
        return 'NOT_ESTABLISHED'
    if kind == 'neg_not_established':
        return 'UNKNOWN'          # суд визнав недоведеним ЗАПЕРЕЧЕННЯ — це не встановлює саме положення
    if kind == 'support':
        return 'SUPPORTED'
    return 'ALLEGED' if pol > 0 else 'DENIED'


def _explain(ftype: str, kind: str, pol: int, src: str, via: str, modality: str) -> str:
    bits = []
    if ftype:
        bits.append({'speech': 'мовленнєва рамка «X стверджує / пояснює, що…»', 'deny': 'рамка заперечення «X заперечує…»',
                     'admit': 'рамка визнання «X не заперечує…»', 'accuse': 'рамка обвинувачення',
                     'court_pos': 'висновок суду «суд встановив…»', 'court_neg': 'висновок суду «не доведено / не встановлено»',
                     'court_reject': 'суд відхиляє / спростовує твердження'}.get(ftype, ftype))
    else:
        bits.append('без мовленнєвої рамки')
    if via == 'anaphora':
        bits.append('поняття відновлено за опорним словом (анафора)')
    if modality in ('conditional', 'question', 'hedged'):
        bits.append({'conditional': 'умовне речення — факт не стверджується', 'question': 'питання — факт не стверджується',
                     'hedged': 'припущення (нібито / можливо)'}[modality])
    bits.append('заперечення положення' if pol < 0 else 'ствердження положення')
    return '; '.join(bits)
