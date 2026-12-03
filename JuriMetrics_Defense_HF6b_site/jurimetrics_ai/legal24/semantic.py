"""JuriMetrics V24 — Legal Semantic Understanding: розуміння побутового опису БЕЗ юридичної термінології.

Пайплайн (кожен крок прозорий і перевірюваний):
  1. нормалізація української (апострофи, регістр, цифри, пунктуація) і основи слів (спільний стемер JM-Neural);
  2. розпізнавання юридично значущих фактів за ЕКСПЕРТНИМ ЛЕКСИКОНОМ «побутова лексика → правове поняття → гіпотези норм»;
  3. гібридне ранжування гіпотез: лексикон + (за наявності) активна мережа JM-FactLaw — зважене злиття рангів (RRF);
  4. уточнювальні запитання, якщо ознак замало або кілька понять близькі за оцінкою;
  5. (поза цим модулем) пошук реальних справ за нормою, статистика й індекс — через наявні модулі V23.

Принципи: це ГІПОТЕЗИ, не юридична кваліфікація; лексикон — довідкова база знань про право (не навчальні й не тестові
«запити»), позначена ``expert_review='pending'`` до перевірки юристом; жодних виміряних метрик цей модуль не заявляє —
оцінювання потребує експертно розмічених РЕАЛЬНИХ формулювань (scripts/eval_semantic_v24.py).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from jurimetrics_ai.legal23.neural23 import stems_of

LEXICON_VERSION = 'lex-24.1'
DISCLAIMER = ('Гіпотези за словником ознак, а не правова кваліфікація. Остаточна кваліфікація залежить від доказів, редакції закону '
              'та оцінки суду; зверніться до юриста.')

_APOS = str.maketrans({'’': "'", 'ʼ': "'", '`': "'", '´': "'", '′': "'"})
_WS = re.compile(r'\s+')
_NONWORD = re.compile(r"[^\w'\- ]+", re.UNICODE)


def normalize(text: str) -> str:
    """Нормалізація: єдиний апостроф, нижній регістр, без пунктуації й надлишкових пробілів, ё/ґ → без змін, цифри збережено."""
    t = (text or '').translate(_APOS).casefold().replace(' ', ' ')
    t = _NONWORD.sub(' ', t)
    return _WS.sub(' ', t).strip()


def _st(words: str) -> frozenset:
    return frozenset(stems_of(words))


@dataclass(frozen=True)
class Norm:
    act: str            # КУпАП / КК / ЦК / СК …
    article: str        # '130', '286-1'
    label: str          # коротка назва

    @property
    def key(self) -> str:
        return f'{self.act.casefold()}:{self.article}'

    def __str__(self):
        return f'{self.act} ст. {self.article}'


@dataclass
class Concept:
    id: str
    label: str                  # юридично значуща обставина простою мовою
    triggers: list              # список груп; група = слова, УСІ основи яких мають бути в запиті (AND); групи — OR
    norms: list                 # гіпотези норм
    clarify: list = field(default_factory=list)
    expert_review: str = 'pending'
    _compiled: list = field(default_factory=list, repr=False)

    def __post_init__(self):
        self._compiled = [_st(g) for g in self.triggers]


def _c(id, label, triggers, norms, clarify=()):
    return Concept(id, label, list(triggers), [Norm(*n) for n in norms], list(clarify))


LEXICON: list[Concept] = [
    _c('drunk_driving', 'керування транспортом у стані сп\'яніння / відмова від огляду',
       ['п\'яний кермо', 'напідпитку кермо', 'сп\'яніння кермо', 'алкоголь водій', 'випив кермо', 'п\'яним за кермом', 'п\'яною за кермом', 'п\'яна за кермом', 'нетверезий кермо', 'нетверезим за кермом', 'відмовився огляд водій',
        'відмовився дмухати', 'відмовився алкотест', 'запах алкоголю водій'],
       [('КУпАП', '130', 'керування у стані сп\'яніння / відмова від огляду'), ('КК', '286-1', 'керування у стані сп\'яніння (кримінальна)')],
       ['Чи була ДТП і чи є постраждалі? (від цього залежить, чи справа адміністративна, чи кримінальна)',
        'Чи притягувалась ця особа за таке ж порушення протягом року?']),
    _c('traffic_death', 'ДТП із загибеллю або тілесними ушкодженнями', ['дтп загинув', 'збив пішохода', 'переїхав загинула', 'збив дитину', 'зіткнення загинули'],
       [('КК', '286', 'порушення правил безпеки руху, що спричинило наслідки'), ('КК', '286-1', 'керування у стані сп\'яніння, що спричинило наслідки')],
       ['Чи був водій тверезий? Чи є висновок експерта про тяжкість ушкоджень?']),
    _c('hit_and_run', 'залишення місця ДТП / пошкодження авто і втеча', ['зачепив машину поїхав', 'зачепив автомобіль втік', 'залишив місце дтп', 'вдарив машину поїхав', 'пошкодив авто втік'],
       [('КУпАП', '122-4', 'залишення місця ДТП'), ('КК', '286', 'якщо є постраждалі')],
       ['Чи були постраждалі люди або лише пошкоджено майно?']),
    _c('no_license', 'керування без права керування', ['без посвідчення керував', 'без прав керував', 'немає прав кермо', 'скутер без посвідчення', 'не має прав водій'],
       [('КУпАП', '126', 'керування без права керування')], ['Чи позбавлявся водій права керування раніше?']),
    _c('shop_petty_theft', 'викрадення чужого майна невеликої вартості (магазин)', ['вкрав магазин', 'украв магазин', 'вкрав шоколадку', 'взяв без оплати магазин', 'не заплатив магазин вкрав'],
       [('КУпАП', '51', 'дрібне викрадення'), ('КК', '185', 'крадіжка, якщо вартість велика')],
       ['Яка приблизна вартість викраденого? (від неї залежить: адміністративна ст. 51 КУпАП чи кримінальна ст. 185 КК)']),
    _c('theft_secret', 'таємне викрадення майна', ['вкрав', 'украли', 'викрали', 'витягли з кишені', 'зникли речі', 'зник телефон', 'зникли інструменти', 'вкрали гаманець', 'вкрали телефон'],
       [('КК', '185', 'крадіжка')],
       ['Хтось бачив, як забирали майно, чи це сталося таємно?', 'Яка приблизна вартість майна? Чи було проникнення в житло / сховище?']),
    _c('snatching', 'відкрите викрадення («грабіж»)', ['вихопив з рук', 'вирвав сумку', 'вихопив телефон', 'відкрито забрав', 'зірвав ланцюжок'],
       [('КК', '186', 'грабіж')], ['Чи застосовували силу або погрози? (тоді це може бути розбій)']),
    _c('robbery', 'напад із насильством / погрозою для заволодіння майном', ['погрожуючи ножем забрав', 'напав забрав гаманець', 'з ножем забрали', 'побили і забрали', 'забрали під погрозою'],
       [('КК', '187', 'розбій')], ['Яка зброя / знаряддя застосовувалось? Які тілесні ушкодження?']),
    _c('fraud', 'заволодіння майном шляхом обману', ['передзвонили банку', 'назвала код смс', 'код з смс зникли гроші', 'шахраї', 'обманули гроші', 'шахрайство', 'довірливість обман', 'лжеінвестиції'],
       [('КК', '190', 'шахрайство')], ['Чи ви самі передали гроші / коди добровільно під впливом обману?']),
    _c('assault_light', 'побиття, тілесні ушкодження', ['вдарив обличчя', 'побив', 'синяк', 'бійка', 'штовхнув ударив', 'побої'],
       [('КК', '125', 'умисне легке тілесне ушкодження'), ('КК', '126', 'побої і мордування'), ('КУпАП', '173', 'дрібне хуліганство')],
       ['Чи зафіксовані ушкодження медиками / експертизою? Яка тяжкість?', 'Чи був це конфлікт між знайомими, чи в громадському місці?']),
    _c('assault_serious', 'тяжкі тілесні ушкодження ножем / зброєю', ['штрикнув ножем', 'поранив ножем', 'реанімація ножем', 'ножове поранення', 'тяжкі ушкодження'],
       [('КК', '121', 'умисне тяжке тілесне ушкодження'), ('КК', '122', 'середньої тяжкості'), ('КК', '115', 'якщо був намір убити')],
       ['Чи є висновок судмедекспертизи про тяжкість? Чи був умисел убити?']),
    _c('homicide', 'позбавлення життя', ['вбив', 'убив', 'задушив', 'отруїв', 'застрелив', 'вбивство'],
       [('КК', '115', 'умисне вбивство')], ['Чи був умисел, і за яких обставин (самооборона, ексцес, ревнощі, з корисливих мотивів)?']),
    _c('threat', 'погроза вбивством / насильством', ['погрожує вбити', 'погрожував вбити', 'погрози вбивством', 'погрожував розправою'],
       [('КК', '129', 'погроза вбивством'), ('КК', '126-1', 'якщо в сім\'ї')], ['Чи є підстави реально побоюватися здійснення погрози?']),
    _c('domestic_violence', 'домашнє насильство', ['чоловік принижує дружину', 'принижує дружину погрожує', 'домашнє насильство', 'чоловік б\'є дружину', 'співмешканка насильство', 'побив дружину'],
       [('КУпАП', '173-2', 'вчинення домашнього насильства'), ('КК', '126-1', 'домашнє насильство (систематичне)')],
       ['Це сталося один раз чи систематично?', 'Чи є захисний припис або звернення до поліції раніше?']),
    _c('petty_hooligan', 'дрібне хуліганство', ['лаявся матом', 'нецензурна лайка', 'чіплявся до людей', 'порушував громадський порядок', 'кричав у громадському місці'],
       [('КУпАП', '173', 'дрібне хуліганство')], ['Чи були тілесні ушкодження або пошкодження майна?']),
    _c('public_alcohol', 'розпиття алкоголю в забороненому місці', ['пили горілку під\'їзд', 'розпивали пиво майданчик', 'пив алкоголь громадському місці', 'розпивав пиво', 'пили алкоголь двір'],
       [('КУпАП', '178', 'розпивання алкогольних напоїв у громадських місцях')], []),
    _c('child_truancy', 'неналежне виконання батьками обов\'язків щодо дітей', ['батьки не стежать дитина', 'прогулює школу', 'дитина не ходить школа', 'батьки не виховують'],
       [('КУпАП', '184', 'невиконання батьками обов\'язків щодо виховання дітей')], ['Скільки триває проблема й чи були попередні попередження від школи / служби у справах дітей?']),
    _c('bribery', 'хабар / неправомірна вигода', ['запропонував хабар', 'дав хабар поліцейському', 'хабар щоб не складав протокол', 'передав гроші посадовцю', 'вимагав гроші посадовець'],
       [('КК', '369', 'пропозиція чи давання хабаря'), ('КК', '368', 'прийняття хабаря посадовою особою')], ['Хто запропонував / вимагав гроші: ви чи посадова особа?']),
    _c('alimony', 'несплата аліментів', ['не платить аліменти', 'ухиляється аліменти', 'аліменти заборгованість', 'колишній чоловік не платить аліменти'],
       [('КК', '164', 'злісне ухилення від сплати аліментів'), ('СК', '180', 'обов\'язок утримувати дитину')], ['Як довго не сплачуються аліменти й чи відкрите виконавче провадження?']),
    _c('arson', 'умисне знищення чужого майна', ['підпалив машину', 'підпал', 'знищив майно', 'пошкодив чуже майно', 'розбив вікна'],
       [('КК', '194', 'умисне знищення або пошкодження майна')], ['Яка приблизна вартість заподіяної шкоди?']),
    _c('drugs', 'наркотичні засоби', ['наркотики зберігав', 'марихуана', 'знайшли наркотики', 'зберігання наркотиків', 'збув наркотики'],
       [('КК', '309', 'незаконне виготовлення / зберігання без мети збуту'), ('КК', '307', 'збут'), ('КУпАП', '44', 'малі розміри')],
       ['Яка кількість? Чи було призначення для збуту?']),
    _c('mobilization', 'порушення правил військового обліку / ухилення від мобілізації', ['не з\'явився тцк', 'повістка тцк', 'ухиляється мобілізація', 'порушення військового обліку', 'не став на військовий облік'],
       [('КУпАП', '210', 'порушення правил військового обліку'), ('КУпАП', '210-1', 'порушення під час мобілізації')], ['Чи отримували ви повістку особисто? Чи є підстави для відстрочки?']),
    _c('debt_loan', 'борг за позикою / розпискою', ['позичив гроші не віддає', 'розписка борг', 'не повертає борг', 'не повернув гроші', 'позика не повернули'],
       [('ЦК', '625', 'відповідальність за порушення грошового зобов\'язання'), ('ЦК', '1046', 'договір позики')], ['Чи є письмова розписка або договір? Який строк повернення?']),
    _c('divorce', 'розірвання шлюбу', ['розлучення', 'розірвати шлюб', 'хочу розлучитись', 'розлучитися з чоловіком'],
       [('СК', '104', 'розірвання шлюбу'), ('СК', '110', 'позов про розірвання шлюбу')], ['Чи є неповнолітні діти? Чи є спір про майно?']),
]


# ═══════════════════════ V24.1: мова, заперечення, тип твердження, ролі, явні статті, діалог ═══════════════════════
_RU_CHARS = re.compile(r'[ыэъё]')
# Прозорий словник «російське слово → українське» лише для ключової побутової лексики правових ситуацій (не машинний переклад).
RU_UK = {
    'пьяный': "п'яний", 'пьяная': "п'яна", 'пьяным': "п'яним", 'пьяной': "п'яною", 'выпил': 'випив', 'нетрезвый': 'нетверезий',
    'руль': 'кермо', 'рулем': 'кермом', 'рулём': 'кермом', 'за рулем': 'за кермом', 'водитель': 'водій', 'отказался': 'відмовився',
    'освидетельствования': 'огляду', 'освидетельствование': 'огляд', 'алкоголя': 'алкоголю', 'запах': 'запах', 'прав': 'прав',
    'без прав': 'без прав', 'украл': 'вкрав', 'украли': 'вкрали', 'кража': 'крадіжка', 'магазине': 'магазині', 'магазин': 'магазин',
    'вырвал': 'вирвав', 'выхватил': 'вихопив', 'рук': 'рук', 'сумку': 'сумку', 'телефон': 'телефон', 'кошелек': 'гаманець',
    'кошелёк': 'гаманець', 'ножом': 'ножем', 'нож': 'ніж', 'угрожая': 'погрожуючи', 'угрожал': 'погрожував', 'угрожает': 'погрожує',
    'убить': 'вбити', 'убил': 'вбив', 'избил': 'побив', 'ударил': 'вдарив', 'лицу': 'обличчю', 'синяк': 'синяк', 'драка': 'бійка',
    'муж': 'чоловік', 'жену': 'дружину', 'жена': 'дружина', 'бьет': "б'є", 'бьёт': "б'є", 'унижает': 'принижує', 'дома': 'вдома',
    'алименты': 'аліменти', 'платит': 'платить', 'не платит': 'не платить', 'бывший': 'колишній', 'взятку': 'хабар',
    'взятка': 'хабар', 'полицейскому': 'поліцейському', 'наркотики': 'наркотики', 'нашли': 'знайшли', 'мошенники': 'шахраї',
    'код': 'код', 'смс': 'смс', 'пропали': 'зникли', 'деньги': 'гроші', 'долг': 'борг', 'одолжил': 'позичив', 'не отдает': 'не віддає',
    'не отдаёт': 'не віддає', 'развод': 'розлучення', 'поджег': 'підпалив', 'поджёг': 'підпалив', 'машину': 'машину',
    'меня': 'мене', 'я': 'я', 'не': 'не', 'был': 'був', 'была': 'була', 'обвиняют': 'звинувачують', 'подозреваю': 'підозрюю',
    'наверное': 'мабуть', 'кажется': 'здається', 'возможно': 'можливо', 'статья': 'стаття', 'статье': 'статті', 'ст': 'ст',
}
RU_CODES = {'УК': 'КК', 'УК Украины': 'КК', 'КоАП': 'КУпАП', 'КУоАП': 'КУпАП', 'ГК': 'ЦК', 'СК': 'СК'}


def detect_language(text: str) -> str:
    t = (text or '').casefold()
    if _RU_CHARS.search(t) or re.search(r'\b(?:что|меня|был|была|который|если|потому|отказался|украл)\b', t):
        return 'ru'
    return 'uk'


def to_ukrainian(text: str) -> str:
    """Пословна заміна за словником RU_UK (прозоро; невідомі слова лишаються як є)."""
    t = normalize(text)
    for ru in sorted(RU_UK, key=len, reverse=True):
        t = re.sub(rf'(?<![\w\']){re.escape(ru)}(?![\w\'])', RU_UK[ru], t)
    return t


# явні посилання на норми: «ч. 1 ст. 130 КУпАП», «ст.185 КК», «статья 185 УК», «130 КУпАП»
_CODE_ALIASES = {'кк': 'КК', 'кку': 'КК', 'ук': 'КК', 'купап': 'КУпАП', 'кпап': 'КУпАП', 'коап': 'КУпАП', 'куоап': 'КУпАП',
                 'цк': 'ЦК', 'гк': 'ЦК', 'ск': 'СК', 'кзпп': 'КЗпП', 'кпк': 'КПК', 'упк': 'КПК', 'цпк': 'ЦПК', 'кас': 'КАС'}
_EXPLICIT = re.compile(
    r"(?:(?:ч\.?|частин[аиіу]?|частью|часть)\s*(?P<part>\d{1,2})\s*)?(?:ст\.?|статт?[яіеюи]|статья|статьи|статье)\s*"
    r"(?P<art>\d{1,4}(?:[-–]\d{1,3})?)\s*(?:(?:ч\.?|частин[аиіу]?)\s*(?P<part2>\d{1,2})\s*)?"
    r"(?P<code>кк(?:у)?|ук|купап|кпап|коап|куоап|цк|гк|ск|кзпп|кпк|упк|цпк|кас)?\b", re.I)


def explicit_refs(text: str) -> list[dict]:
    out, seen = [], set()
    for m in _EXPLICIT.finditer((text or '').translate(_APOS)):
        code = _CODE_ALIASES.get((m.group('code') or '').casefold())
        art = m.group('art').replace('–', '-')
        part = m.group('part') or m.group('part2') or ''
        key = (code, art, part)
        if key in seen:
            continue
        seen.add(key)
        out.append({'act': code, 'article': art, 'part': part, 'raw': m.group(0).strip(),
                    'note': None if code else 'кодекс не зазначено — уточніть (КК чи КУпАП?)'})
    return out


_NEG = re.compile(r"(?<![\w'])(?:не|ні|ніколи|жодн\w*|нікого|нічого|нет|никогда|ничего)(?![\w'])", re.I)
_SUPPOSE = re.compile(r"(?<![\w'])(?:можливо|мабуть|здається|ймовірно|напевно|підозрюю|припускаю|схоже|наверное|кажется|возможно|подозреваю)(?![\w'])", re.I)
_ACCUSE = re.compile(r"(?<![\w'])(?:звинувачу\w*|обвинувачу\w*|інкриміну\w*|склали\s+протокол\w*|протокол\w*\s+на\s+мене|"
                     r"кажуть,?\s+що\s+я|обвиняют|обвинили)(?![\w'])", re.I)
_DENY = re.compile(r"(?<![\w'])(?:заперечую|неправда|я\s+не\s+\w+|не\s+вчиняв\w*|не\s+робив\w*|не\s+винен|не\s+винна|"
                   r"это\s+неправда|я\s+не\s+виноват\w*)(?![\w'])", re.I)
_FIRST_ACTOR = re.compile(r"(?<![\w'])я\s+(?!не\b)\w+", re.I)
_FIRST_VICTIM = re.compile(r"(?<![\w'])(?:мене|мені|у\s+мене|в\s+мене|мій|моя|моє|мої|моєму|моєї)(?![\w'])", re.I)
_CLAUSES = re.compile(r"[.;!?\n]+|,\s*(?=(?:але|проте|однак|а|хоча|но|однако)\b)|\s+(?:але|проте|однак|хоча|но|однако)\s+", re.I)


def assertion_type(text: str) -> str:
    """факт (зі слів користувача) / припущення / звинувачення / заперечення — для кожного фрагмента окремо."""
    t = text or ''
    if _DENY.search(t):
        return 'заперечення'
    if _ACCUSE.search(t):
        return 'звинувачення'
    if _SUPPOSE.search(t):
        return 'припущення'
    return 'факт (зі слів користувача)'


def user_role(text: str) -> str:
    t = text or ''
    actor, victim = bool(_FIRST_ACTOR.search(t)), bool(_FIRST_VICTIM.search(t))
    if victim and not actor:
        return 'користувач — потерпілий / об\'єкт дії'
    if actor and not victim:
        return 'користувач — особа, що вчинила дію (суб\'єкт)'
    if actor and victim:
        return 'роль користувача неоднозначна'
    return 'дію описано щодо третіх осіб'


def detect_concepts(text: str) -> list[dict]:
    """Спрацювання лексикону по фрагментах тексту: поняття, сила збігу, заперечення, тип твердження фрагмента."""
    lang = detect_language(text)
    src = to_ukrainian(text) if lang == 'ru' else normalize(text)
    clauses = [c.strip() for c in _CLAUSES.split(src) if c and c.strip()] or [src]
    best: dict[str, dict] = {}
    for cl in clauses:
        stems = set(stems_of(cl))
        neg_in_clause = len(_NEG.findall(cl))
        for c in LEXICON:
            for g, raw in zip(c._compiled, c.triggers):
                if not g or not g <= stems:
                    continue
                strength = min(1.0, 0.5 + 0.2 * len(g))
                negated = neg_in_clause - len(_NEG.findall(raw)) > 0
                cur = best.get(c.id)
                cand = {'concept': c.id, 'label': c.label, 'strength': round(strength, 2), 'matched': raw, 'norms': c.norms,
                        'negated': negated, 'assertion': assertion_type(cl), 'clause': cl[:160]}
                # стверджувальне спрацювання важливіше за заперечене; далі — сильніше
                if cur is None or (cur['negated'] and not negated) or (cur['negated'] == negated and strength > cur['strength']):
                    best[c.id] = cand
    return sorted(best.values(), key=lambda h: (h['negated'], -h['strength']))


def rank_norms(lex_hits: list[dict], model_candidates: list[dict] | None = None, *, explicit: list[dict] | None = None,
               w_lex: float = 1.0, w_model: float = 0.8, w_explicit: float = 3.0, k: int = 60, top: int = 8) -> list[dict]:
    """Гібридне ранжування (Reciprocal Rank Fusion, Cormack et al. 2009) гіпотез норм із незалежних джерел:
    явно названі користувачем статті, лексикон (лише НЕзаперечені факти), активна JM-FactLaw. Кожна норма має джерела."""
    info: dict[str, dict] = {}
    ranks: dict[str, dict[str, int]] = {'explicit': {}, 'lex': {}, 'model': {}}

    def slot(key, act, article, label=''):
        return info.setdefault(key, {'norm': f'{act} ст. {article}' if act else f'ст. {article} (кодекс не зазначено)', 'label': label,
                                     'act': act, 'article': article, 'sources': [], 'concepts': []})
    for i, e in enumerate(explicit or [], start=1):
        key = f'{(e.get("act") or "?").casefold()}:{e["article"]}'
        slot(key, e.get('act'), e['article'], 'явно зазначено користувачем')
        ranks['explicit'].setdefault(key, i)
    r = 0
    for h in lex_hits:
        if h.get('negated'):
            continue
        for n in h['norms']:
            if n.key not in ranks['lex']:
                r += 1
                ranks['lex'][n.key] = r
            slot(n.key, n.act, n.article, n.label)['concepts'].append(h['label'])
    for i, m in enumerate(model_candidates or [], start=1):
        key = f'{str(m.get("code", "")).casefold()}:{m.get("article")}'
        ranks['model'][key] = i
        slot(key, m.get('code'), m.get('article'))['model_p'] = m.get('p')
    names = {'explicit': 'явно зазначено', 'lex': 'лексикон', 'model': 'JM-FactLaw'}
    weights = {'explicit': w_explicit, 'lex': w_lex, 'model': w_model}
    out = []
    for key, d in info.items():
        d['score'] = 0.0
        for src in ('explicit', 'lex', 'model'):
            if key in ranks[src]:
                d['score'] += weights[src] / (k + ranks[src][key])
                d['sources'].append(names[src])
        d['score'] = round(d['score'], 6)
        d['agreement'] = len(d['sources']) >= 2
        out.append(d)
    out.sort(key=lambda d: (-d['score'], d['norm']))
    return out[:top]


def clarifying_questions(text: str, hits: list[dict], *, explicit=None, assertion: str = '', max_q: int = 4) -> list[str]:
    qs: list[str] = []
    src = to_ukrainian(text) if detect_language(text) == 'ru' else normalize(text)
    if len(stems_of(src)) < 6 and not explicit:
        qs.append('Опишіть докладніше, що саме сталося: хто що зробив, де, коли і які були наслідки.')
    for e in explicit or []:
        if e.get('note'):
            qs.append(f'«{e["raw"]}»: {e["note"]}')
    pos = [h for h in hits if not h.get('negated')]
    neg = [h for h in hits if h.get('negated')]
    if neg and not pos:
        qs.append(f'Ви заперечуєте «{neg[0]["label"]}». Що тоді відбулося насправді, і чому виникло питання?')
    if not hits and not explicit:
        qs.append('Не знайдено ознак відомих правових ситуацій. Вкажіть дії (що зроблено), потерпілого / сторону й наслідки; чи це '
                  'стосується порушення правил, майна, здоров\'я, сім\'ї чи боргів?')
        return qs[:max_q]
    if assertion == 'припущення':
        qs.append('Ви описуєте припущення. Які факти чи докази на це вказують (свідки, відео, документи)?')
    if len(pos) >= 2 and abs(pos[0]['strength'] - pos[1]['strength']) < 0.2:
        qs.append(f'Є кілька можливих ситуацій: «{pos[0]["label"]}» та «{pos[1]["label"]}». Що з цього ближче до вашого випадку?')
    by_id = {c.id: c for c in LEXICON}
    for h in pos[:3]:
        for q in by_id[h['concept']].clarify:
            if q not in qs:
                qs.append(q)
    return qs[:max_q]


class DialogContext:
    """Контекст багатокрокового діалогу: факти накопичуються між репліками; заперечення в новій репліці («ні, він не був
    п'яний») прибирає відповідне поняття; явні статті з попередніх реплік зберігаються."""

    def __init__(self):
        self.turns: list[str] = []
        self.facts: dict[str, dict] = {}
        self.explicit: list[dict] = []

    def update(self, text: str, hits: list[dict], explicit: list[dict]) -> None:
        self.turns.append(text)
        for h in hits:
            if h.get('negated'):
                self.facts.pop(h['concept'], None)
                self.facts[h['concept'] + ':neg'] = h
            else:
                self.facts.pop(h['concept'] + ':neg', None)
                self.facts[h['concept']] = h
        for e in explicit:
            if e not in self.explicit:
                self.explicit.append(e)

    def merged_hits(self) -> list[dict]:
        return sorted(self.facts.values(), key=lambda h: (h['negated'], -h['strength']))


def analyze_query(text: str, *, model_candidates: list[dict] | None = None, context: DialogContext | None = None,
                  model_state: dict | None = None) -> dict:
    """Розбір запиту простою мовою → факти (із запереченням і типом твердження), явні статті, гіпотези норм із джерелами,
    уточнювальні запитання. Нічого не вигадує: без ознак гіпотез немає. ``model_state`` — реальний стан JM-FactLaw
    (legal24.model_state); якщо модель не виконує inference, це показується прямо, без прихованого перемикання режиму."""
    lang = detect_language(text)
    src = to_ukrainian(text) if lang == 'ru' else normalize(text)
    hits = detect_concepts(text)
    expl = explicit_refs(text)
    if context is not None:
        context.update(text, hits, expl)
        hits, expl = context.merged_hits(), list(context.explicit)
    assertion = assertion_type(src)
    ranked = rank_norms(hits, model_candidates, explicit=expl)
    pos = [h for h in hits if not h.get('negated')]
    refusal = None
    if not ranked:
        refusal = ('Підстав для правової гіпотези немає: ' +
                   ('усі розпізнані обставини ви заперечуєте.' if hits and not pos else 'не розпізнано юридично значущих обставин.'))
    ms = model_state or {'state': 'unknown', 'label': 'стан JM-FactLaw не перевірявся'}
    return {'lexicon_version': LEXICON_VERSION, 'language': lang, 'normalized': src, 'n_stems': len(stems_of(src)),
            'assertion': assertion, 'role': user_role(src), 'facts': hits, 'explicit_refs': expl, 'norm_hypotheses': ranked,
            'refusal': refusal, 'clarifying_questions': clarifying_questions(text, hits, explicit=expl, assertion=assertion),
            'needs_clarification': (not pos and not expl) or len(stems_of(src)) < 6 or assertion == 'припущення',
            'context_turns': len(context.turns) if context is not None else 1,
            'model': ms, 'model_used': bool(model_candidates), 'hypothesis_engine': 'лексикон + JM-FactLaw' if model_candidates else
            'лише експертний лексикон (НЕ нейромережа)', 'expert_review': 'pending', 'disclaimer': DISCLAIMER}


def find_cases(db, hypotheses: list[dict], *, per_norm: int = 5) -> list[dict]:
    """Реальні рішення для гіпотез: лише записи з офіційними метаданими й числовим ID ЄДРСР; кожне — з посиланням на
    першоджерело та позначкою, чи текст рішення має підтверджене походження (legal24.provenance)."""
    from jurimetrics_ai.legal22.opendata import review_url
    from jurimetrics_ai.legal23.analyst23 import decisions_for_ref
    from jurimetrics_ai.legal23.lawbase import ABBR_TO_NREG
    from jurimetrics_ai.legal24.provenance import verified_texts
    out = []
    for h in hypotheses:
        nreg = ABBR_TO_NREG.get(h.get('act') or '')
        if not nreg:
            h['n_text'] = h['n_meta'] = None
            continue
        d = decisions_for_ref(db, nreg, h['article'])
        h['n_text'], h['n_meta'] = d['text_confirmed'], d['metadata_potential']
        ids = d['text_ids'][:per_norm * 3]
        if not ids:
            continue
        rows = db.rows(f"SELECT d.id, d.doc_id, d.data_level, d.adjudication_date, d.cause_num, c.name AS court FROM decisions d "
                       f"LEFT JOIN courts c ON c.id=d.court_id WHERE d.id IN ({','.join('?' * len(ids))})", ids)
        ver = verified_texts(db, [r['id'] for r in rows])
        k = 0
        for r in rows:
            url = review_url(r['doc_id'], r['data_level'])
            if not url or r['data_level'] != 'official_metadata':
                continue                                   # без підтвердженого ID / першоджерела рішення не показується
            out.append({'norm': h['norm'], 'doc_id': r['doc_id'], 'url': url, 'court': r['court'], 'date': r['adjudication_date'],
                        'cause_num': r['cause_num'], 'text_provenance_verified': r['id'] in ver})
            k += 1
            if k >= per_norm:
                break
    return out
