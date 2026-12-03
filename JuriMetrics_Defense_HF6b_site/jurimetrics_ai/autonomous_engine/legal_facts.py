"""v20.4 — юридичні твердження (claims) і тристанові факти з прив'язкою до фрагментів тексту.

Навіщо окремий шар. Матчер понять (``matcher.py``) відповідає на питання «чи згадано поняття і з яким
статусом». Для суворого юридичного пошуку цього замало:

  * «Відеозапис існує, проте суд його не дослідив» — це ДВІ окремі обставини: наявність доказу і
    недослідження доказу судом (дія суду над об'єктом, виражена займенником «його»);
  * «огляд на стан сп'яніння» — це згадка юридичного поняття, а НЕ встановлений факт сп'яніння;
  * «доказ є», «доказ відсутній», «доказ не згадано», «доказ не досліджено», «доказ відхилено» —
    п'ять різних станів, які не можна зводити один до одного.

Кожне твердження (``LegalClaim``) містить: предикат, значення TRUE / FALSE / UNKNOWN, суб'єкт, дію, об'єкт,
ознаку заперечення, модальність (ствердження / згадка / припущення / питання / твердження сторони),
процесуальний контекст (суд / сторона / фактичний опис) і ДОСЛІВНИЙ фрагмент вхідного тексту зі зміщеннями.
Цитати ніколи не генеруються: це завжди ``clean_text(text)[start:end]``.

Предикати:
  * ``<доказ>.exists``        — доказ існує (TRUE) / відсутній (FALSE) / невідомо;
  * ``<доказ>.examined``      — суд дослідив (TRUE) / не дослідив (FALSE) / невідомо;
  * ``<доказ>.not_examined``  — похідний: суд НЕ дослідив (інверсія examined, UNKNOWN лишається UNKNOWN);
  * ``<доказ>.rejected``      — суд відхилив / визнав недопустимим (TRUE) / прийняв як допустимий (FALSE);
  * ``<поняття>``             — факт, процесуальна обставина чи аргумент (TRUE / FALSE / UNKNOWN).
UNKNOWN ніколи не ототожнюється з FALSE.
"""
from __future__ import annotations

import bisect
import re
from dataclasses import asdict, dataclass, field

from .ontology import Ontology
from .text import clean_text, split_sentences

TRUE, FALSE, UNKNOWN = 'TRUE', 'FALSE', 'UNKNOWN'
BARE_MENTION = 'названо без дієслова наявності'
CIRCUMSTANTIAL = 'згадка в обставинному звороті — заперечення присудка стосується іншого члена речення'
# v21.0: «Поняті ПІД ЧАС СКЛАДАННЯ ПРОТОКОЛУ не залучалися» — заперечення стосується понятих, а не протоколу
_CIRC_BEFORE = re.compile(r"(?:під\s+час|при|у\s+ході|в\s+ході|в\s+процесі|у\s+процесі|во\s+время|при\s+проведенн\w*)"
                          r"\s+(?:[\w'’-]+\s+){0,2}$", re.I)
VALUE_UK = {TRUE: 'так', FALSE: 'ні', UNKNOWN: 'невідомо'}
FACTS_VERSION = 2   # v20.5: контекст party_rejected; v20.4 — 1

# Рівні надійності джерела твердження (вище — важливіше):
#   court  — суд установив / дослідив (мотивувальна частина, «суд встановив», дія суду);
#   fact   — фактичний опис (у рішенні) або опис користувача (у запиті);
#   implied — логічно випливає з іншого твердження (суд дослідив доказ ⇒ доказ існує);
#   party  — лише твердження сторони (захисник, апелянт…) — НЕ встановлює факт для суворого пошуку.
TIER = {'court': 3, 'fact': 2, 'case': 2, 'implied': 1, 'party': 0, 'party_rejected': 0}
CONTEXT_UK = {'court': 'суд', 'fact': 'фактичний опис', 'case': 'ваш опис', 'implied': 'логічний висновок',
              'party': 'твердження сторони', 'party_rejected': 'твердження сторони, відхилене судом', 'query': 'умова запиту'}
MODALITY_UK = {'asserted': 'ствердження', 'mention': 'лише згадка поняття', 'hypothetical': 'припущення / невідомо',
               'question': 'питання', 'party_claim': 'твердження сторони', 'implied': 'випливає з іншого твердження',
               'conflict': 'суперечливі твердження', 'rejected_by_court': 'твердження сторони, яке суд відхилив'}

EVIDENCE_STATE_UK = {
    'present': 'є (інформація про дослідження відсутня)', 'absent': 'відсутній', 'not_mentioned': 'не згадано',
    'not_examined': 'є, але суд не дослідив', 'examined': 'суд дослідив', 'rejected': 'суд відхилив / визнав недопустимим',
    'mentioned': 'згадано (наявність не встановлено)', 'conflict': 'суперечливі відомості',
}
HANDLING_UK = {'examined': 'суд дослідив доказ', 'rejected': 'суд відхилив доказ', 'not_examined': 'суд не дослідив доказ',
               'not_mentioned': 'суд не згадав доказ', 'no_info': 'інформація про дослідження відсутня',
               'conflict': 'суперечливі відомості про дослідження'}

# Поняття, які в певних конструкціях є лише назвою юридичного поняття (а не встановленим фактом).
MENTION_SENSITIVE = frozenset({'intoxication_alcohol', 'narcotic_intoxication', 'alcohol_consumed', 'sober'})
_MENTION_FRAME = re.compile(
    r"(?:огляд\w*|освід\w*|освидетельств\w*|тест\w*|перевір\w*|обстеж\w*|експертиз\w*|экспертиз\w*|направлен\w*|направ\w*|"
    r"медогляд\w*|алкотест\w*|проходженн\w*|проходити|пройти|прохождени\w*|exam\w*|test\w*)"
    r"(?:\s+[\w'’-]+){0,3}?\s+(?:на|щодо|для\s+встановлення|для\s+визначення|на\s+предмет|for)\s+"
    r"(?:[\w'’-]+\s+){0,1}(?:стан\w*|предмет\w*|наявн\w*|состояни\w*|наличи\w*)?\s*(?:[\w'’-]+\s+){0,1}$", re.I)
_SIGNS_FRAME = re.compile(r"(?:ознак\w*|признак\w*|підозр\w*|signs?\s+of)(?:\s+[\w'’-]+){0,2}\s*$", re.I)
_TERM_FRAME = re.compile(r"(?:поняття|термін\w*|визначенн\w*|питанн\w*\s+(?:про|щодо))(?:\s+[\w'’-]+){0,2}\s*$", re.I)

# Дієслова / вирази, що лише ЗГАДУЮТЬ доказ, не стверджуючи його наявності.
_MENTION_VERBS = re.compile(r"\b(?:згаду\w*|згадано|згадан\w*|згадк\w*|йдеться|йшлося|мова\s+йде|ідеться|"
                            r"упомина\w*|упомянут\w*|упоминани\w*|речь\s+идет|mention\w*|refer\w*\s+to)\b", re.I)
# Дієслова / вирази, що СТВЕРДЖУЮТЬ наявність доказу (у межах того самого фрагмента речення).
_EXIST_CUES = re.compile(
    r"(?:^|[\s,(«\"])(?:є|наявн\w*|існу\w*|існував\w*|існувал\w*|долуч\w*|додан\w*|додано|додає\w*|приєдна\w*|міст\w*ся|"
    r"міститься|надан\w*|надав\w*|надал\w*|надійш\w*|зафіксова\w*|зафіксував\w*|фіксувал\w*|записан\w*|записал\w*|"
    r"здійснювал\w*|велас\w*|велос\w*|вівся|велася|велося|мається|був|була|було|були|отриман\w*|вилучен\w*|витребуван\w*|"
    r"підтверджу\w*|підтверджен\w*|спростову\w*|згідно\s+з|відповідно\s+до|вбачається|видно|"
    r"имеется|имелась|имелся|имеются|приобщ\w*|содерж\w*|представлен\w*|предоставлен\w*|зафиксирова\w*|"
    r"подтвержда\w*|подтвержден\w*|существу\w*|exists?|existed|available|recorded|attached)(?=$|[\s,.;:)»\"!?])", re.I)
# Відмінкові форми, що самі по собі вказують на використання доказу: «відеозаписом», «на відеозаписі», «з відеозапису».
_USE_CASE = re.compile(r"(?:^|\s)(?:на|з|із|зі|з\s+наданого|из|на\s+наданому)\s*$", re.I)

# Заперечення, які стосуються НЕ наявності доказу, а дій із ним (дослідження, підтвердження, оцінки).
_NON_EXISTENCE_NEG_STEMS = ('досліджув', 'досліджен', 'дослідив', 'оглянут', 'оглядал', 'переглянут', 'переглядал', 'переглянув',
                            'відтвор', 'підтверджен', 'підтверджув', 'доведен', 'врахов', 'оцінен', 'прийнят', 'исследова',
                            'просматрива', 'просмотр', 'осматрива', 'осмотрен', 'подтвержд', 'принят')


def _non_existence_negation(cue: str) -> bool:
    """Чи стосується заперечення дії з доказом (дослідження, підтвердження…), а не його наявності.
    Сигнали матчера «згорнуті» (і→и, є→е), тому порівнюємо згорнуті основи."""
    from .text import fold_word
    folded = ' '.join(fold_word(w) for w in (cue or '').split())
    return any(fold_word(stem) in folded for stem in _NON_EXISTENCE_NEG_STEMS)


# ─────────────── дії суду з доказом ───────────────
_EXAM_VERB = re.compile(
    r"^(?:дослід(?:ив|ила|или|ивши|ити|жено|жений|жена|жені|жене|жуван\w*|жував\w*|жувал\w*|жується|жуються|жує|жують|жуючи)"
    r"|переглян(?:ув|ула|ули|увши|уто|утий|ута|уті|уте|ути)|переглядав\w*|переглядал\w*|переглядається|переглядаючи"
    r"|оглян(?:ув|ула|ули|увши|уто|утий|ута|уті|уте)|оглядав\w*|оглядал\w*"
    r"|відтвор(?:ив|ила|или|ено|ений|ена|ивши|ювався|ювалася|ювалось|ювали|ював|ювала|юється)"
    r"|вивч(?:ив|ила|или|ивши|ено|ений)"
    r"|исследова\w*|исследу\w*|просмотре\w*|просмотрен\w*|просматрива\w*|осмотре\w*|осмотрен\w*|изучи\w*|изучен\w*"
    r"|examined|reviewed|viewed|watched)$", re.I)
_EXAM_NOUN = re.compile(r"^(?:дослідженн\w*|перегляд|перегляду|переглядом|переглянення|огляд|огляду|оглядом|відтворенн\w*|"
                        r"исследовани\w*|просмотр\w*|examination|review)$", re.I)
_UNEXAM_ADJ = re.compile(r"^(?:недосліджен\w*|непереглянут\w*|неисследован\w*|непросмотрен\w*|unexamined)$", re.I)
_NEG_WORDS = frozenset({'не', 'ні', 'нi', 'not', 'never', 'ніколи', 'никогда'})
_WITHOUT = frozenset({'без', 'without'})
_PRONOUNS = frozenset({'його', 'її', 'їх', 'він', 'вона', 'воно', 'вони', 'ним', 'нею', 'ними', 'него', 'нее', 'неё', 'их',
                       'его', 'её', 'ее', 'он', 'она', 'оно', 'они', 'it', 'them'})
_TRANSPARENT = frozenset({
    'у', 'в', 'судовому', 'судовом', 'засіданні', 'заседании', 'суд', 'судом', 'суддя', 'суддею', 'судья', 'судьей', 'був', 'була',
    'було', 'були', 'был', 'была', 'было', 'были', 'жодного', 'разу', 'так', 'і', 'й', 'и', 'та', 'також', 'повторно', 'належним',
    'чином', 'повно', 'всебічно', 'детально', 'безпосередньо', 'першої', 'інстанції', 'апеляційний', 'апеляційним',
    'місцевий', 'місцевим', 'районний', 'районним', 'першой', 'инстанции', 'під', 'час', 'розгляду', 'справи', 'ході', 'ходе',
    'фактично', 'взагалі', 'вообще', 'зовсім', 'just', 'by', 'the', 'court', 'was', 'were', 'not', 'in', 'hearing', 'ж',
    'же', 'навіть', 'даже', 'при', 'цьому', 'этом', 'зміст', 'змісту', 'содержание', 'наданий', 'наданого', 'долучений',
    'долученого', 'наявний', 'наявного', 'вказаний', 'вказаного', 'зазначений', 'зазначеного', 'цей', 'цього', 'этот',
    'этого', 'вищезазначений', 'вищевказаний', 'повністю', 'полностью', 'засідання',
})
_ARG_NOUNS = frozenset({'матеріали', 'матеріалів', 'матеріалах', 'докази', 'доказів', 'доказами', 'обставини', 'обставин',
                        'справу', 'справи', 'материалы', 'доказательства', 'обстоятельства', 'дело', 'питання', 'доводи',
                        'клопотання', 'ходатайство', 'скаргу', 'жалобу', 'evidence', 'materials', 'case'})
_HARD_BREAK = re.compile(r"[;:—–]|\b(?:але|проте|однак|втім|натомість|тоді\s+як|хоча|але\s+й|но|однако|however|but|although|whereas)\b",
                         re.I)
_PARTY_CUE = re.compile(
    r"\b(?:стверджу\w*|заявля\w*|заявив\w*|зазнача\w*|зазначив\w*|вказу\w*|вказав\w*|наголошу\w*|наголосив\w*|посила\w*|"
    r"доводи\w*|доводить|доводять|на\s+думку|скарз\w*|скарг\w*|клопоч\w*|просить|просять|вважа\w*\s+(?:захисник|апелянт|особа)|"
    r"утвержда\w*|указыва\w*|ссыла\w*|по\s+мнению|жалоб\w*|claims?|argues?|alleges?)\b", re.I)
_PARTY_SUBJ = re.compile(r"\b(?:захисник\w*|адвокат\w*|апелянт\w*|скаржник\w*|заявник\w*|позивач\w*|відповідач\w*|особа,?\s+(?:яка|що)\s+"
                         r"притяга\w*|представник\w*|прокурор\w*|сторона\s+захисту|захист|защитник\w*|апеллянт\w*|defen[cs]e|appellant)\b",
                         re.I)
_COURT_EVAL = re.compile(r"\b(?:спростову\w*|спростован\w*|не\s+знайшл\w*\s+(?:свого\s+)?підтвердження|безпідставн\w*|необґрунтован\w*|"
                         r"не\s+заслуговують|суд\s+(?:відхиляє|не\s+погоджується|критично)|опроверга\w*|опровергнут\w*|"
                         r"не\s+нашли\s+подтверждения|несостоятельн\w*)\b", re.I)
_PARTY_STRONG = re.compile(r"\b(?:довод\w*|твердженн\w*|позиці\w*|версі\w*)\s+(?:особи|захисник\w*|апелянт\w*|скаржник\w*|сторони|"
                           r"позивач\w*|відповідач\w*|представник\w*|захисту|обвинуваченого|лица|защитник\w*|апеллянт\w*)|"
                           r"\bна\s+думку\s+(?:захисту|захисника|апелянта|сторони|особи)|\bпо\s+мнению\s+(?:защиты|защитника)", re.I)
_REFERS_TO_ARGS = re.compile(r"\b(?:ц[іи]|такі|зазначені|вказані|наведені|ці\s+самі|эти|указанные)\s+(?:доводи|твердження|аргументи|"
                             r"доводы|утверждения)|\bдоводи\s+(?:захисник\w*|апелянт\w*|особи|сторони)|\bїх\b", re.I)
_COURT_FINDING = re.compile(r"\b(?:суд\w*\s+(?:встановив|встановила|з'ясував|дійшов|вважає|констатує|перевірив)|судом\s+встановлено|"
                            r"встановлено|з'ясовано|апеляційний\s+суд\s+(?:встановив|дійшов|вважає)|суд\s+установил|установлено)\b", re.I)
# Відхилення / неприйняття доказу (reject) та прийняття як допустимого (accept).
_REJECT_RES = [
    (re.compile(r"визна\w*(?:\s+\S+){0,5}?\s+недопустим\w*", re.I), 'reject', 'визнано недопустимим'),
    (re.compile(r"\bнедопустим\w*\s+доказ\w*", re.I), 'reject', 'недопустимий доказ'),
    (re.compile(r"\bне\s+(?:може|можуть|могли|міг)\s+бути\s+(?:покладен\w*|використан\w*|взят\w*|визнан\w*\s+допустим\w*)", re.I),
     'reject', 'не може бути покладено в основу'),
    (re.compile(r"\bвиключ\w*(?:\s+\S+){0,3}?\s+з\s+(?:числа|переліку|кола)\s+доказ\w*", re.I), 'reject', 'виключено з доказів'),
    (re.compile(r"\bкритично\s+(?:\S+\s+){0,2}?(?:оціню\w*|оцінив\w*|оцінен\w*|ставиться)|\bоціню\w*\s+(?:\S+\s+){0,2}критично", re.I), 'reject',
     'оцінено критично'),
    (re.compile(r"\bотриман\w*\s+(?:\S+\s+){0,2}з\s+(?:істотним\s+)?порушенням", re.I), 'reject', 'отримано з порушенням'),
    (re.compile(r"\bпризна\w*(?:\s+\S+){0,4}?\s+недопустим\w*|\bнедопустим\w*\s+доказательств\w*|\bкритически\s+оцен\w*", re.I),
     'reject', 'признано недопустимым'),
    (re.compile(r"\bне\s+(?:прийня\w*|прийма\w*|бере|взяв|взяла|взято|врахову\w*|врахував\w*|враховано|принял\w*|принят\w*|"
                r"принима\w*)(?:\s+\S+){0,4}?\s+(?:до\s+уваги|як\s+(?:\S+\s+){0,2}?доказ\w*|як\s+(?:\S+\s+){0,1}?допустим\w*|"
                r"во\s+внимание|в\s+качестве\s+доказ\w*|в\s+якості\s+доказ\w*)", re.I), 'reject', 'не прийнято як доказ'),
    (re.compile(r"\bвідхил\w*(?:\s+\S+){0,3}?\s+як\s+(?:\S+\s+){0,2}доказ\w*", re.I), 'reject', 'відхилено як доказ'),
    (re.compile(r"(?<!не\s)\bвизна\w*(?:\s+\S+){0,4}?\s+(?:належн\w*\s+(?:і|та|й)\s+)?\bдопустим\w*", re.I), 'accept',
     'визнано допустимим'),
    (re.compile(r"(?<!не\s)\b(?:бере|взяв|взяла|взято|приймає|прийняв|прийняла|прийнято|врахову\w*|врахував\w*)(?:\s+\S+){0,3}?\s+"
                r"(?:до\s+уваги|як\s+(?:\S+\s+){0,2}?(?:належн\w*\s+(?:і|та|й)\s+)?допустим\w*\s+доказ\w*)", re.I), 'accept',
     'прийнято як доказ'),
    (re.compile(r"(?<!не\s)\bпоклада\w*(?:\s+\S+){0,3}?\s+в\s+основу|(?<!не\s)\bпоклав\w*(?:\s+\S+){0,3}?\s+в\s+основу", re.I),
     'accept', 'покладено в основу рішення'),
    (re.compile(r"(?<!не\s)\bпризна\w*(?:\s+\S+){0,3}?\s+допустим\w*", re.I), 'accept', 'признано допустимым'),
]
# Відмова в дослідженні: «відхилив клопотання про перегляд відеозапису», «залишив поза увагою».
_REFUSE_EXAM = re.compile(r"(?:відхил\w*|відмов\w*\s+у\s+задоволенні|отклон\w*|отказа\w*\s+в\s+удовлетворении)\s+(?:\S+\s+){0,2}?"
                          r"(?:клопотан\w*|ходатайств\w*)\s+(?:\S+\s+){0,3}?(?:про|о|об)\s+(?:дослідженн\w*|перегляд\w*|огляд\w*|"
                          r"відтворенн\w*|исследовани\w*|просмотр\w*)", re.I)
_IGNORED = re.compile(r"\b(?:залиши\w*|залишено|оставил\w*|оставлен\w*)\s+поза\s+увагою|\bоставил\w*\s+без\s+внимания", re.I)

_TOKEN = re.compile(r"[\w'’ʼ-]+", re.U)
_HEDGE = re.compile(r"\b(?:невідомо|не\s+відомо|неясно|незрозуміло|можливо|ймовірно|імовірно|мабуть|якщо|якби|чи|неизвестно|"
                    r"возможно|вероятно|если|ли|unknown|unclear|whether|if|maybe|perhaps|possibly)\b", re.I)


@dataclass
class LegalClaim:
    predicate: str
    concept: str
    value: str                 # TRUE | FALSE | UNKNOWN
    label: str = ''
    subject: str = ''
    action: str = ''
    object: str = ''
    negated: bool = False
    modality: str = 'asserted'
    context: str = 'fact'      # court | fact | case | implied | party
    start: int = 0
    end: int = 0
    quote: str = ''
    sentence: int = 0
    note: str = ''
    origin: str = ''           # для запиту: case | criterion (заповнює рівень вище)
    at: int = 0                # позиція самої згадки / дії (якір) — усередині фрагмента [start, end)
    at_end: int = 0
    raw: str = ''              # значення до врахування припущення / питання («а якщо суд переглянув…?» → TRUE)

    def to_dict(self) -> dict:
        return asdict(self)

    def compact(self) -> dict:
        return {'p': self.predicate, 'c': self.concept, 'v': self.value, 'subj': self.subject, 'act': self.action,
                'obj': self.object, 'neg': self.negated, 'mod': self.modality, 'ctx': self.context, 's': self.start,
                'e': self.end, 'q': self.quote, 'n': self.note, 'sent': self.sentence, 'a': self.at, 'ae': self.at_end,
                'r': self.raw}

    @classmethod
    def from_compact(cls, d: dict, label: str = '') -> 'LegalClaim':
        return cls(predicate=d.get('p', ''), concept=d.get('c', ''), value=d.get('v', UNKNOWN), label=label,
                   subject=d.get('subj', ''), action=d.get('act', ''), object=d.get('obj', ''), negated=bool(d.get('neg')),
                   modality=d.get('mod', 'asserted'), context=d.get('ctx', 'fact'), start=int(d.get('s') or 0),
                   end=int(d.get('e') or 0), quote=d.get('q', ''), note=d.get('n', ''), sentence=int(d.get('sent') or 0),
                   at=int(d.get('a') or 0), at_end=int(d.get('ae') or 0), raw=d.get('r', ''))


@dataclass
class FactValue:
    predicate: str
    value: str = UNKNOWN
    claims: list = field(default_factory=list)      # LegalClaim, що підтримують підсумкове значення
    others: list = field(default_factory=list)      # інші (слабші / невідомі / сторони) твердження
    note: str = ''

    @property
    def best(self):
        return self.claims[0] if self.claims else None

    @property
    def established(self) -> bool:
        """Значення встановлено текстом (не лише твердженням сторони і не лише здогадкою)."""
        return self.value in (TRUE, FALSE) and bool(self.claims) and self.claims[0].context != 'party'


class FactSheet:
    """Набір тристанових фактів одного тексту (запиту або рішення) з усіма твердженнями."""

    def __init__(self, claims: list[LegalClaim], onto: Ontology, *, text_len: int = 0, kind: str = 'document'):
        self.claims = claims
        self.onto = onto
        self.text_len = text_len
        self.kind = kind
        self._values: dict[str, FactValue] = {}
        self._aggregate()

    # --- агрегація -----------------------------------------------------------------------------
    def _aggregate(self) -> None:
        by: dict[str, list[LegalClaim]] = {}
        for c in self.claims:
            by.setdefault(c.predicate, []).append(c)
        for pred, cl in by.items():
            self._values[pred] = _resolve(pred, cl)
        # похідний предикат: not_examined = NOT examined (UNKNOWN лишається UNKNOWN)
        for pred in [p for p in self._values if p.endswith('.examined')]:
            base = pred[:-len('.examined')]
            fv = self._values[pred]
            inv = {TRUE: FALSE, FALSE: TRUE}.get(fv.value, UNKNOWN)
            self._values[base + '.not_examined'] = FactValue(base + '.not_examined', inv, list(fv.claims), list(fv.others),
                                                              fv.note)

    def value(self, predicate: str, *, family: bool = True) -> FactValue:
        """Значення предиката з урахуванням ієрархії («відеозапис» ⊃ «нагрудна камера»).

        Ствердження дочірнього поняття (TRUE) підтверджує батьківське; заперечення лише дочірнього
        («відео з нагрудної камери відсутнє») НЕ означає, що доказу загалом немає → UNKNOWN.
        """
        concept, attr = (predicate.split('.', 1) + [''])[:2] if '.' in predicate else (predicate, '')
        if attr == 'mentioned':
            # «згадано в тексті» — властивість ТЕКСТУ (не світу): для повного тексту відома завжди
            fam = {concept, *self._descendants(concept)} if family else {concept}
            own = [c for c in self.claims if c.concept in fam and c.modality != 'implied']
            if own:
                first = own[0]
                return FactValue(predicate, TRUE, [LegalClaim(predicate, first.concept, TRUE, predicate_label(predicate, self.onto),
                                                              action='згадувати', object=first.object, modality='asserted',
                                                              context='fact', start=first.start, end=first.end, quote=first.quote,
                                                              sentence=first.sentence, note='доказ згадано в тексті',
                                                              at=first.at, at_end=first.at_end)], [])
            if self.kind == 'document' and self.text_len >= 600:
                return FactValue(predicate, FALSE, [LegalClaim(predicate, concept, FALSE, predicate_label(predicate, self.onto),
                                                               modality='asserted', context='fact',
                                                               note='у повному тексті доказ не згадано')], [])
            return FactValue(predicate, UNKNOWN, [], [], 'текст неповний — відсутність згадки не встановлено')
        if attr == 'not_examined' and family:
            ex = self.value(f'{concept}.examined')
            inv = {TRUE: FALSE, FALSE: TRUE}.get(ex.value, UNKNOWN)
            return FactValue(predicate, inv, list(ex.claims), list(ex.others), ex.note)

        def key(m: str) -> str:
            return f'{m}.{attr}' if attr else m
        members = [concept] + (self._descendants(concept) if family else [])
        vals = [self._values[key(m)] for m in members if key(m) in self._values]
        if not vals:
            return FactValue(predicate)
        own = self._values.get(key(concept))
        known = [v for v in vals if v.value in (TRUE, FALSE)]
        others = [c for v in vals for c in v.claims + v.others]
        if attr in ('exists', ''):
            trues = [v for v in known if v.value == TRUE]
            if trues:
                return own if own is not None and own.value == TRUE else trues[0]
            if own is not None and own.value == FALSE:
                return own
            if known:
                return FactValue(predicate, UNKNOWN, [], others,
                                 'заперечено лише окремий різновид — щодо поняття загалом невідомо')
            return FactValue(predicate, UNKNOWN, [], others, own.note if own is not None else '')
        # дії суду з доказом (examined / rejected): твердження всіх різновидів доказу зводяться разом за рівнем джерела
        # (суд > фактичний опис > твердження сторони); однаковий рівень із різними значеннями → UNKNOWN (суперечність)
        pooled = [c for v in vals for c in v.claims + v.others]
        fv = _resolve(predicate, pooled)
        if fv.value == UNKNOWN and fv.note.startswith('суперечлив'):
            fv.note = 'суперечливі твердження одного рівня щодо цього доказу (або його різновидів) — значення не встановлено'
        return fv

    def established(self, predicate: str) -> FactValue:
        """Як ``value``, але значення, що спирається ЛИШЕ на твердження сторони, вважається невстановленим."""
        fv = self.value(predicate)
        if fv.value in (TRUE, FALSE) and fv.claims and all(c.context in ('party', 'party_rejected') for c in fv.claims):
            if any(c.context == 'party_rejected' for c in fv.claims):
                return FactValue(predicate, UNKNOWN, [], fv.claims + fv.others,
                                 'суд відхилив твердження сторони — факт не встановлено (і протилежне не випливає автоматично)')
            return FactValue(predicate, UNKNOWN, [], fv.claims + fv.others,
                             'лише твердження сторони — у тексті не встановлено судом чи фактичним описом')
        return fv

    def _descendants(self, concept: str) -> list[str]:
        return [cid for cid in self.onto.concepts if concept in self.onto.ancestors(cid)]

    def predicates(self) -> list[str]:
        return list(self._values)

    def mentions_concept(self, concept: str) -> bool:
        fam = {concept, *self._descendants(concept)}
        return any(c.concept in fam for c in self.claims)

    # --- доказ: п'ять станів ---------------------------------------------------------------------
    def evidence_state(self, concept: str, *, allow_party: bool = False) -> dict:
        """Наявність + поводження суду з доказом. Невідоме ≠ відсутнє; не згадано ≠ не досліджено.
        allow_party=True — для показу/порівняння: твердження сторони враховується, але позначається (party_only)."""
        if not self.mentions_concept(concept):
            return {'state': 'not_mentioned', 'existence': UNKNOWN, 'handling': 'not_mentioned',
                    'label': EVIDENCE_STATE_UK['not_mentioned'], 'claims': []}
        get = self.established if (self.kind == 'document' and not allow_party) else self.value
        ex = get(f'{concept}.exists')
        exam = get(f'{concept}.examined')
        rej = get(f'{concept}.rejected')
        claims = [c for fv in (ex, exam, rej) for c in fv.claims]
        if rej.value == TRUE:
            state, handling = 'rejected', 'rejected'
        elif exam.value == FALSE and ex.value != FALSE:
            state, handling = 'not_examined', 'not_examined'
        elif exam.value == TRUE:
            state, handling = 'examined', 'examined'
        elif ex.value == FALSE:
            state, handling = 'absent', 'not_mentioned'
        elif ex.value == TRUE:
            state, handling = 'present', 'no_info'
        else:
            state, handling = 'mentioned', 'no_info'
        if exam.note.startswith('суперечлив') or rej.note.startswith('суперечлив'):
            handling = 'conflict'
        party_only = any(fv.note.startswith('лише твердження сторони') for fv in (ex, exam, rej)) or (
            allow_party and any(fv.claims and all(c.context in ('party', 'party_rejected') for c in fv.claims) for fv in (ex, exam, rej)
                                if fv.value != UNKNOWN))
        return {'party_only': party_only, 'state': state, 'existence': ex.value, 'handling': handling, 'label': EVIDENCE_STATE_UK[state],
                'handling_label': HANDLING_UK[handling], 'claims': [c.to_dict() for c in claims]}

    def evidence_concepts(self) -> list[str]:
        out = []
        for c in self.claims:
            con = self.onto.get(c.concept)
            if con is not None and con.role == 'evidence' and c.concept not in out:
                out.append(c.concept)
        return out

    # --- серіалізація ----------------------------------------------------------------------------
    def to_compact(self) -> dict:
        return {'v': FACTS_VERSION, 'kind': self.kind, 'text_len': self.text_len,
                'claims': [c.compact() for c in self.claims[:120]]}

    @classmethod
    def from_compact(cls, data: dict, onto: Ontology) -> 'FactSheet':
        claims = [LegalClaim.from_compact(d, predicate_label(d.get('p', ''), onto)) for d in data.get('claims', [])]
        return cls(claims, onto, text_len=int(data.get('text_len') or 0), kind=data.get('kind', 'document'))

    def claims_for_display(self) -> list[dict]:
        out = []
        for c in self.claims:
            d = c.to_dict()
            d['value_uk'] = VALUE_UK.get(c.value, c.value)
            d['context_uk'] = CONTEXT_UK.get(c.context, c.context)
            d['modality_uk'] = MODALITY_UK.get(c.modality, c.modality)
            out.append(d)
        return out


def _resolve(pred: str, claims: list[LegalClaim]) -> FactValue:
    known = [c for c in claims if c.value in (TRUE, FALSE)]
    if not known:
        return FactValue(pred, UNKNOWN, [], claims)
    top = max(TIER.get(c.context, 1) for c in known)
    best = [c for c in known if TIER.get(c.context, 1) == top]
    vals = {c.value for c in best}
    best_ids = {id(c) for c in best}              # v20.5: за ідентичністю (порівняння dataclass було O(n²) на великих текстах)
    others = [c for c in claims if id(c) not in best_ids]
    if len(vals) > 1:
        return FactValue(pred, UNKNOWN, [], claims, 'суперечливі твердження одного рівня — значення не встановлено')
    best.sort(key=lambda c: (c.modality != 'asserted', c.start))
    return FactValue(pred, best[0].value, best, others)


def predicate_label(pred: str, onto: Ontology) -> str:
    if '.' not in pred:
        return onto.label(pred)
    concept, attr = pred.split('.', 1)
    lab = onto.label(concept)
    return {'exists': f'{lab}: наявність', 'examined': f'{lab}: суд дослідив', 'not_examined': f'{lab}: суд не дослідив',
            'rejected': f'{lab}: суд відхилив / визнав недопустимим', 'mentioned': f'{lab}: згадано в тексті'}.get(attr, f'{lab}: {attr}')


def condition_text(pred: str, value: str, onto: Ontology) -> str:
    """Людське формулювання «предикат = значення»."""
    if '.' not in pred:
        lab = onto.label(pred).lower()
        return {TRUE: f'{lab} — так', FALSE: f'{lab} — ні (заперечено)', UNKNOWN: f'{lab} — невідомо'}.get(value, lab)
    concept, attr = pred.split('.', 1)
    lab = onto.label(concept).lower()
    table = {
        ('exists', TRUE): f'доказ наявний: {lab}', ('exists', FALSE): f'доказ відсутній: {lab}',
        ('exists', UNKNOWN): f'наявність доказу «{lab}» — невідомо',
        ('examined', TRUE): f'суд дослідив: {lab}', ('examined', FALSE): f'суд не дослідив: {lab}',
        ('examined', UNKNOWN): f'чи досліджено «{lab}» — невідомо',
        ('not_examined', TRUE): f'суд не дослідив: {lab}', ('not_examined', FALSE): f'суд дослідив: {lab}',
        ('not_examined', UNKNOWN): f'факт недослідження «{lab}» невідомий',
        ('rejected', TRUE): f'суд відхилив / визнав недопустимим: {lab}', ('rejected', FALSE): f'суд прийняв як допустимий: {lab}',
        ('rejected', UNKNOWN): f'оцінка допустимості «{lab}» невідома',
        ('mentioned', TRUE): f'у тексті згадано: {lab}', ('mentioned', FALSE): f'у тексті не згадано: {lab}',
    }
    return table.get((attr, value), f'{lab}: {attr} = {value}')


# ───────────────────────────── витяг ─────────────────────────────
class _Tok:
    __slots__ = ('w', 'low', 's', 'e', 'sent')

    def __init__(self, w, s, e, sent):
        self.w, self.low, self.s, self.e, self.sent = w, w.casefold().replace('’', "'").replace('ʼ', "'"), s, e, sent


def extract_facts(text: str, onto: Ontology, *, kind: str = 'document', mentions=None, clean: str | None = None,
                  sentence_roles: list[tuple[int, int, str]] | None = None, context_evidence: list[str] | None = None,
                  ) -> FactSheet:
    """Витяг тверджень із тексту.

    kind — 'document' (рішення суду) або 'prompt' (опис / запит користувача).
    mentions/clean — уже знайдені згадки (щоб не шукати двічі під час побудови профілю).
    sentence_roles — [(start, end, role)] ролі речень (court / party / fact / law …) з ``sections.segment``.
    context_evidence — поняття доказів із попереднього контексту діалогу (для займенника «його»).
    """
    if clean is None or mentions is None:
        clean, mentions = onto.find(clean_text(text or ''))
    spans = split_sentences(clean)
    toks: list[_Tok] = []
    si = 0
    for m in _TOKEN.finditer(clean):
        while si < len(spans) - 1 and m.start() >= spans[si][1]:
            si += 1
        toks.append(_Tok(m.group(0), m.start(), m.end(), si))
    ev_mentions = []
    claims: list[LegalClaim] = []
    base_ctx = 'case' if kind == 'prompt' else 'fact'

    # v20.5: бінарний пошук замість лінійного перебору (великі документи — десятки тисяч речень і згадок)
    roles_sorted = sorted(sentence_roles or [])
    role_starts = [r[0] for r in roles_sorted]
    sent_starts = [a for a, _ in spans]

    def role_at(pos: int) -> str:
        if not roles_sorted:
            return ''
        i = bisect.bisect_right(role_starts, pos) - 1
        if i >= 0 and roles_sorted[i][0] <= pos < roles_sorted[i][1]:
            return roles_sorted[i][2]
        return ''

    def sent_of(pos: int) -> int:
        if not spans:
            return 0
        i = bisect.bisect_right(sent_starts, pos) - 1
        if i >= 0 and spans[i][0] <= pos < spans[i][1]:
            return i
        return max(0, min(len(spans) - 1, i))

    def segment_bounds(pos: int) -> tuple[int, int]:
        """Фрагмент речення між «жорсткими» межами (; : — але / проте / однак …)."""
        si_ = sent_of(pos)
        a, b = spans[si_] if spans else (0, len(clean))
        lo, hi = a, b
        for m in _HARD_BREAK.finditer(clean, a, b):
            if m.end() <= pos:
                lo = max(lo, m.end())
            elif m.start() >= pos:
                hi = min(hi, m.start())
                break
        return lo, hi

    def quote_span(a: int, b: int, *, focus: tuple[int, int] | None = None) -> tuple[int, int]:
        a, b = max(0, a), min(len(clean), b)
        while a < b and clean[a] in ' ,\n\t':
            a += 1
        while b > a and clean[b - 1] in ' ,\n\t':
            b -= 1
        if b - a > 260 and focus:
            fa, fb = focus
            a2 = max(a, fa - 110)
            b2 = min(b, fb + 110)
            while a2 > a and clean[a2 - 1].isalnum():
                a2 -= 1
            while b2 < b and clean[b2].isalnum():
                b2 += 1
            a, b = a2, b2
        return a, b

    def context_for(pos: int, mention_attr: str = '') -> str:
        """Процесуальний контекст твердження: court (суд встановив) · fact (фактичний опис) · party (твердження сторони) ·
        party_rejected (твердження сторони, яке суд відхилив / спростував). v20.5: межі — лише поточне речення
        (раніше вікно виходило в наступне речення) і наступне речення лише для «ці / такі доводи»."""
        if kind == 'prompt':
            return 'case'
        role = role_at(pos)
        si_ = sent_of(pos)
        sa, sb = spans[si_] if spans else (0, len(clean))
        before = clean[sa:pos]
        court_find = _COURT_FINDING.search(before)
        cues = list(_PARTY_CUE.finditer(before)) + list(_PARTY_STRONG.finditer(before))
        party_pos = max((m.start() for m in cues), default=-1)
        party = (role == 'party' or mention_attr == 'party' or bool(_PARTY_STRONG.search(before)) or
                 bool(_PARTY_CUE.search(before) and (_PARTY_SUBJ.search(before) or role == 'party')))
        if party:
            ev_after = _COURT_EVAL.search(clean, pos, sb)
            ev_before = [m for m in _COURT_EVAL.finditer(before) if m.start() > party_pos]
            if ev_before:
                return 'court'      # «… спростовуються ВІДЕОЗАПИСОМ» — доказ, яким суд спростовує довід
            if ev_after:
                return 'party_rejected'
            if si_ + 1 < len(spans):
                na, nb = spans[si_ + 1]
                nxt = clean[na:nb]
                if _COURT_EVAL.search(nxt) and _REFERS_TO_ARGS.search(nxt):
                    return 'party_rejected'   # «Суд критично оцінює ці доводи» у наступному реченні
            if court_find and court_find.start() > party_pos:
                return 'court'      # «Суд встановив, що …» після слів сторони
            return 'party'
        if role == 'court' or mention_attr == 'court' or court_find:
            return 'court'
        return 'fact'

    # 1) згадки понять → твердження
    for m in mentions:
        c = onto.get(m.concept)
        if c is None or c.role == 'reasoning':
            continue
        if kind == 'document' and role_at(m.start) in ('law', 'outcome'):
            continue          # цитати закону й резолютивна частина не описують факти справи
        lo, hi = segment_bounds(m.start)
        qa, qb = quote_span(lo, hi, focus=(m.start, m.end))
        ctx = context_for(m.start, m.attribution)
        sent = sent_of(m.start)
        status = m.status
        modality = {'asserted': 'asserted', 'negated': 'asserted', 'uncertain': 'hypothetical', 'asked': 'question'}.get(status,
                                                                                                                     'asserted')
        value = {'asserted': TRUE, 'negated': FALSE}.get(status, UNKNOWN)
        if ctx == 'party':
            modality = 'party_claim' if modality == 'asserted' else modality
        elif ctx == 'party_rejected':
            modality = 'rejected_by_court' if modality == 'asserted' else modality
        note = ''
        if status == 'negated' and kind == 'document' and _CIRC_BEFORE.search(clean[max(lo, m.start - 45):m.start]):
            value, note = UNKNOWN, CIRCUMSTANTIAL
            modality = 'mention' if modality == 'asserted' else modality
            claims.append(LegalClaim(f'{m.concept}.exists' if c.role == 'evidence' else m.concept, m.concept, value,
                                     predicate_label(f'{m.concept}.exists' if c.role == 'evidence' else m.concept, onto),
                                     subject='', action='', object=m.text, negated=False, modality=modality, context=ctx,
                                     start=qa, end=qb, quote=clean[qa:qb], sentence=sent, note=note, at=m.start, at_end=m.end))
            if c.role == 'evidence':
                ev_mentions.append(m)
            continue
        if c.role == 'evidence':
            ev_mentions.append(m)
            neg_cue = m.cue or ''
            seg_text = clean[lo:hi]
            pred = f'{m.concept}.exists'
            if status == 'negated' and _non_existence_negation(neg_cue):
                # «відеозапис не досліджувався» — заперечено дію з доказом, а не його наявність
                value, note = UNKNOWN, f'заперечення «{neg_cue}» стосується дії з доказом, а не його наявності'
                modality = 'hypothetical' if modality == 'asserted' else modality
            elif status == 'asserted':
                mention_cue = _MENTION_VERBS.search(seg_text)
                prefix = clean[max(lo, m.start - 24):m.start]
                exist_cue = _EXIST_CUES.search(' ' + seg_text + ' ')
                used = bool(_USE_CASE.search(prefix)) or bool(re.match(r"\w*(?:ом|ою|ами|ями|ем|єм|ією)\b", clean[m.start:m.end]))
                if mention_cue and not (exist_cue and not _MENTION_VERBS.search(exist_cue.group(0))):
                    value, modality = UNKNOWN, 'mention'
                    note = f'лише згадка («{mention_cue.group(0)}») — наявність доказу не стверджується'
                elif kind == 'document' and not exist_cue and not used:
                    value, modality = UNKNOWN, 'mention'
                    note = 'доказ названо без ствердження його наявності'
                elif not exist_cue and not used:
                    note = BARE_MENTION      # опис користувача: доказ названо без дієслова наявності
            claims.append(LegalClaim(pred, m.concept, value, predicate_label(pred, onto), subject='', action='існувати',
                                     object=m.text, negated=status == 'negated', modality=modality, context=ctx,
                                     start=qa, end=qb, quote=clean[qa:qb], sentence=sent, note=note, at=m.start, at_end=m.end))
            continue
        # факти / процесуальні обставини / аргументи
        if m.concept in MENTION_SENSITIVE and value != UNKNOWN:
            before = clean[max(0, m.start - 90):m.start]
            frame = _MENTION_FRAME.search(before) or _SIGNS_FRAME.search(before) or _TERM_FRAME.search(before)
            if frame:
                value, modality = UNKNOWN, 'mention'
                note = (f'«{clean[frame.start() + max(0, m.start - 90):m.end].strip()}» — назва юридичного поняття / '
                        'процедури, а не встановлений факт')
        subj = _subject_of(clean, lo, m.start)
        claims.append(LegalClaim(m.concept, m.concept, value, onto.label(m.concept), subject=subj,
                                 action=_action_word(m.text), object='', negated=status == 'negated', modality=modality,
                                 context=ctx, start=qa, end=qb, quote=clean[qa:qb], sentence=sent, note=note, at=m.start,
                                 at_end=m.end))

    # 2) дії суду з доказами: дослідження / недослідження
    ev_pos = sorted(((m.start, m.end, m.concept, m.text) for m in ev_mentions), key=lambda x: x[0])
    ev_starts = [x[0] for x in ev_pos]
    tok_starts = [t.s for t in toks]
    tok_ev: dict[int, tuple] = {}
    for x in ev_pos:
        j = bisect.bisect_left(tok_starts, x[0])
        while j < len(toks) and toks[j].s < x[1]:
            tok_ev.setdefault(j, x)
            j += 1

    def ev_in(lo_: int, hi_: int) -> list:
        """Згадки доказів, що починаються в [lo_, hi_)."""
        return ev_pos[bisect.bisect_left(ev_starts, lo_):bisect.bisect_left(ev_starts, hi_)]

    def ev_at_token(i: int):
        return tok_ev.get(i)

    def antecedent(pos: int):
        si_ = sent_of(pos)
        lo_s = spans[max(0, si_ - 2)][0] if spans else 0
        cands = ev_in(lo_s, pos)
        if cands:
            return cands[-1], ''
        if context_evidence:
            cid = context_evidence[-1]
            return (pos, pos, cid, onto.label(cid).lower()), 'з попереднього контексту діалогу'
        return None, ''

    def bind_object(i_verb: int, i_first: int):
        """Об'єкт дії: займенник перед дієсловом → антецедент; прямий додаток після; доказ перед дієсловом у фрагменті."""
        sent = toks[i_verb].sent
        for k in range(i_first - 1, max(-1, i_first - 4), -1):
            if toks[k].sent != sent:
                break
            if toks[k].low in _PRONOUNS:
                ant, why = antecedent(toks[k].s)
                if ant:
                    return ant, f'займенник «{toks[k].w}» → «{ant[3]}»' + (f' ({why})' if why else '')
            if toks[k].low not in _TRANSPARENT and toks[k].low not in _NEG_WORDS:
                break
        k = i_verb + 1
        steps = 0
        while k < len(toks) and toks[k].sent == sent and steps < 6:
            hit = ev_at_token(k)
            if hit:
                return hit, ''
            low = toks[k].low
            if low in _PRONOUNS:
                ant, why = antecedent(toks[k].s)
                if ant:
                    return ant, f'займенник «{toks[k].w}» → «{ant[3]}»' + (f' ({why})' if why else '')
            if low in _ARG_NOUNS or (low not in _TRANSPARENT and low not in ('та', 'і', 'й', 'а', 'також') and len(low) > 3
                                     and not low.startswith(('судов', 'засідан'))):
                break
            k += 1
            steps += 1
        lo, hi = segment_bounds(toks[i_verb].s)
        before = [x for x in ev_in(lo, toks[i_first].s) if toks[i_first].s - x[1] <= 120]
        if before:
            return before[-1], ''
        return None, ''

    for i, t in enumerate(toks):
        is_verb = bool(_EXAM_VERB.match(t.low))
        is_noun = bool(_EXAM_NOUN.match(t.low))
        is_unexam = bool(_UNEXAM_ADJ.match(t.low))
        if not (is_verb or is_noun or is_unexam):
            continue
        neg = is_unexam
        first = i
        j = i - 1
        while j >= 0 and toks[j].sent == t.sent and i - j <= 4:
            low = toks[j].low
            if low in _NEG_WORDS or low in _WITHOUT:
                neg = True
                first = j
                break
            if low in _TRANSPARENT or low in _PRONOUNS:
                j -= 1
                continue
            break
        if is_noun:
            # іменник: «перегляд відеозапису», «без дослідження відеозапису» — лише з безпосереднім доказом поруч
            nxt = [k for k in range(i + 1, min(len(toks), i + 4)) if toks[k].sent == t.sent]
            hit = next((ev_at_token(k) for k in nxt if ev_at_token(k)), None)
            if hit is None or not (neg or _clause_has_court_action(clean, t.s)):
                continue
            obj, why = hit, ''
        else:
            obj, why = bind_object(i, first)
        if obj is None:
            continue
        s0 = min(toks[first].s, obj[0]) if obj[0] < toks[first].s and toks[first].s - obj[0] < 160 else toks[first].s
        e0 = max(t.e, obj[1]) if obj[1] > t.e and obj[1] - t.e < 120 else t.e
        lo, hi = segment_bounds(t.s)
        if obj[0] < lo and sent_of(obj[0]) == t.sent:
            lo = segment_bounds(obj[0])[0]
        qa, qb = quote_span(min(lo, s0), max(hi, e0), focus=(s0, e0))
        ctx = context_for(t.s)
        value = FALSE if neg else TRUE
        cid = obj[2]
        pred = f'{cid}.examined'
        hedged = _hedged(clean, lo, toks[first].s, hi)
        modality = {'party': 'party_claim', 'party_rejected': 'rejected_by_court'}.get(ctx, 'asserted')
        raw = ''
        if hedged:
            raw = value
            value, modality = UNKNOWN, hedged
            why = (why + '; ' if why else '') + ('питання' if hedged == 'question' else 'припущення / невідомо')
        claims.append(LegalClaim(pred, cid, value, predicate_label(pred, onto), subject=_court_subject(clean, lo, t.s) or 'суд',
                                 action='досліджувати', object=obj[3], negated=neg,
                                 modality=modality, context=ctx, start=qa, end=qb,
                                 quote=clean[qa:qb], sentence=t.sent, note=why, at=toks[first].s, at_end=t.e, raw=raw))
        if ctx not in ('party', 'party_rejected') and not hedged:
            # дослідження / недослідження доказу передбачає, що доказ існує (якщо прямо не сказано протилежне)
            pe = f'{cid}.exists'
            claims.append(LegalClaim(pe, cid, TRUE, predicate_label(pe, onto), subject='', action='існувати', object=obj[3],
                                     modality='implied', context='implied', start=qa, end=qb, quote=clean[qa:qb], sentence=t.sent,
                                     note='наявність випливає з того, що суд ' + ('не дослідив' if neg else 'дослідив') + ' цей доказ',
                                     at=toks[first].s, at_end=t.e))

    for rx_ in (_REFUSE_EXAM, _IGNORED):
        for m in rx_.finditer(clean):
            hit = next((x for x in ev_in(m.start(), m.end() + 61) if sent_of(x[0]) == sent_of(m.start())), None)
            if hit is None:
                hit = next((x for x in reversed(ev_in(m.start() - 400, m.start())) if x[1] <= m.start() and m.start() - x[1] <= 100 and
                            sent_of(x[0]) == sent_of(m.start())), None)
            if hit is None:
                continue
            lo, hi = segment_bounds(m.start())
            qa, qb = quote_span(lo, hi, focus=(m.start(), m.end()))
            ctx = context_for(m.start())
            pred = f'{hit[2]}.examined'
            claims.append(LegalClaim(pred, hit[2], FALSE, predicate_label(pred, onto), subject='суд', action='досліджувати',
                                     object=hit[3], negated=True,
                                     modality={'party': 'party_claim', 'party_rejected': 'rejected_by_court'}.get(ctx, 'asserted'),
                                     context=ctx, start=qa, end=qb, quote=clean[qa:qb], sentence=sent_of(m.start()),
                                     note=m.group(0), at=m.start(), at_end=m.end()))

    # 3) відхилення / прийняття доказу
    rej_seen: set = set()
    for rx_, base, why in _REJECT_RES:
        for m in rx_.finditer(clean):
            ms, me = m.start(), m.end()
            sent = sent_of(ms)
            inside = ev_in(ms, me)
            obj = inside[0] if inside else None
            if obj is None:
                pro = [t for t in toks[bisect.bisect_left(tok_starts, ms - 25):bisect.bisect_left(tok_starts, me)]
                       if t.sent == sent and t.low in _PRONOUNS]
                if pro:
                    obj, _ = antecedent(pro[0].s)
            if obj is None:
                lo, hi = segment_bounds(ms)
                before = [x for x in ev_in(lo, ms) if ms - x[1] <= 90]
                after = [x for x in ev_in(me, hi) if x[0] - me <= 30]
                obj = before[-1] if before else (after[0] if after else None)
            if obj is None:
                continue
            # «протокол … як недопустимий доказ» — доказ, а не аргумент; поняття arg_* сюди не потрапляють
            neg_before = re.search(r"\bне\s*$", clean[max(0, ms - 4):ms]) is not None
            kind_ = base
            if neg_before and base == 'reject' and not m.group(0).lower().startswith('не'):
                kind_ = 'accept'
            value = TRUE if kind_ == 'reject' else FALSE
            lo, hi = segment_bounds(ms)
            hedged = _hedged(clean, lo, ms, hi)
            raw = ''
            if hedged:
                raw, value = value, UNKNOWN
            qa, qb = quote_span(min(lo, obj[0]), max(hi, obj[1]), focus=(min(ms, obj[0]), max(me, obj[1])))
            ctx = context_for(ms)
            pred = f'{obj[2]}.rejected'
            if (pred, qa, value) in rej_seen:
                continue
            rej_seen.add((pred, qa, value))
            claims.append(LegalClaim(pred, obj[2], value, predicate_label(pred, onto), subject='суд', action='оцінювати допустимість',
                                     object=obj[3], negated=kind_ == 'reject',
                                     modality=hedged or {'party': 'party_claim', 'party_rejected': 'rejected_by_court'}.get(ctx, 'asserted'),
                                     context=ctx, start=qa, end=qb, quote=clean[qa:qb], sentence=sent, note=why,
                                     at=min(ms, obj[0]), at_end=max(me, obj[1]), raw=raw))
            if ctx not in ('party', 'party_rejected') and not hedged:
                pe = f'{obj[2]}.exists'
                claims.append(LegalClaim(pe, obj[2], TRUE, predicate_label(pe, onto), action='існувати', object=obj[3],
                                         modality='implied', context='implied', start=qa, end=qb, quote=clean[qa:qb],
                                         sentence=sent, note='наявність випливає з того, що суд оцінював допустимість доказу',
                                         at=min(ms, obj[0]), at_end=max(me, obj[1])))
    claims.sort(key=lambda c: (c.start, c.predicate))
    # дублікати (однаковий предикат, значення і фрагмент)
    uniq, seen = [], set()
    for c in claims:
        key = (c.predicate, c.value, c.start, c.end, c.context)
        if key not in seen:
            seen.add(key)
            uniq.append(c)
    return FactSheet(uniq, onto, text_len=len(clean), kind=kind)


def _hedged(clean: str, lo: int, pos: int, hi: int) -> str:
    """'' | 'hypothetical' | 'question' — чи подано дію як припущення / питання («невідомо, чи суд досліджував …»)."""
    tail = clean[pos:hi].rstrip()
    end = clean[hi:hi + 1]
    if end == '?' or tail.endswith('?'):
        return 'question'
    m = _HEDGE.search(clean[lo:pos])
    if m:
        return 'question' if m.group(0).lower() in ('чи', 'ли', 'whether') and not re.search(
            r"невідомо|неясно|незрозуміло|неизвестно|unknown|unclear", clean[lo:pos], re.I) else 'hypothetical'
    return ''


def _clause_has_court_action(clean: str, pos: int) -> bool:
    a = max(0, pos - 80)
    return bool(re.search(r"\b(?:суд\w*|під\s+час|у\s+ході|в\s+ходе|при)\b", clean[a:pos], re.I))


def _subject_of(clean: str, lo: int, pos: int) -> str:
    before = clean[lo:pos]
    m = None
    for m in re.finditer(r"\b(водi?[йяюєі]\w*|водител\w*|особа|суд\w*|поліцейськ\w*|інспектор\w*|захисник\w*|потерпіл\w*|driver)\b",
                         before, re.I):
        pass
    return m.group(1) if m else ''


def _court_subject(clean: str, lo: int, pos: int) -> str:
    seg = clean[lo:pos]
    m = re.search(r"\b(апеляційн\w+\s+суд\w*|місцев\w+\s+суд\w*|районн\w+\s+суд\w*|суд\w*\s+першої\s+інстанції|суд\w*|судд\w+|"
                  r"суд\w*\s+первой\s+инстанции)\b", seg, re.I)
    return m.group(1) if m else ''


def _action_word(text: str) -> str:
    return (text or '').strip()[:60]


# ───────────────────────────── допоміжне для інших модулів ─────────────────────────────
def fact_roles(seg) -> list[tuple[int, int, str]]:
    """Ролі речень для витягу фактів. Сегментатор позначає висновки мотивувальної частини («вина доведена …») як
    'outcome'; для фактів це — твердження суду. Пропускаються лише цитати закону й резолютивна частина."""
    out = []
    for x in seg.sentences:
        role = x.role
        if getattr(x, 'section', '') == 'dispositive':
            role = 'outcome'
        elif role == 'outcome':
            role = 'court'
        out.append((x.start, x.end, role))
    return out


def sheet_for_profile(prof, onto: Ontology, text_provider=None) -> FactSheet | None:
    """FactSheet з профілю справи (v20.4) або, якщо профіль старий, — з повного тексту (ліниво)."""
    data = getattr(prof, 'facts', None)
    if isinstance(data, dict) and data.get('v') == FACTS_VERSION:
        return FactSheet.from_compact(data, onto)
    if text_provider is None:
        return None
    text = text_provider() or ''
    if not text.strip():
        return FactSheet([], onto, text_len=0)
    from .sections import segment
    clean = clean_text(text)
    seg = segment(clean)
    return extract_facts(clean, onto, kind='document', sentence_roles=fact_roles(seg))


def qualifiers_from_sheet(sheet: FactSheet) -> dict[str, str]:
    """Сумісність із v20.3: concept → 'not_examined' | 'inadmissible' (для індексу ae_case_qualifiers і фільтрів пошуку)."""
    out = {}
    for cid in sheet.evidence_concepts():
        st = sheet.evidence_state(cid)
        if st['state'] == 'rejected':
            out[cid] = 'inadmissible'
        elif st['state'] == 'not_examined':
            out[cid] = 'not_examined'
    return out
