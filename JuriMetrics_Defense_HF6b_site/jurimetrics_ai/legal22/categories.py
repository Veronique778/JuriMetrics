"""JuriMetrics 22.0 — модульні класифікатори категорій судочинства.

Кожна категорія має ВЛАСНУ таксономію результатів, власні групи для статистики та власні юридичні ознаки.
Універсального переліку результатів немає. Нову категорію можна додати без переписування програми:

    from jurimetrics_ai.legal22.categories import CategoryModule, register
    register(MyCategory())

Визначення результату — лише за резолютивною частиною (якщо її передано). Правила прозорі (регулярні вирази);
це НЕ нейромережа. Невпізнаний результат = 'unknown' (а не здогадка).
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

CAT_VERSION = 'cat-22.0.1'
_FLAGS = re.I | re.U


def _rx(p: str) -> re.Pattern:
    return re.compile(p, _FLAGS)


def _norm(text: str) -> str:
    return re.sub(r'\s+', ' ', (text or '').replace('’', "'").replace('ʼ', "'").replace('`', "'"))


# V27.0.1-hf6: нові шаблони (трудовий спір, залиття житла). Вони НЕ дають «опорних слів» для анафори
# (assertions._build_heads): інакше одне слово «звільнено» («звільнено від відповідальності») чи «квартира» відновлювало б
# поняття без повного шаблону.
_HF6_DISMISS = 'звільнив|звільнила|звільнили|звільнено|звільнити ~3 працівник*|працівниц*|робітник*|позивач*|мене|роботи|посади'
_HF6_WAGE = ('не ~2 виплатив*|виплатила|виплатили|виплачує|виплачено|виплачена ~4 заробітн*|зарплат*|розрахун*',
             'невиплат* ~3 заробітн*|зарплат*|розрахун*', 'заборгован* ~4 заробітн*|зарплат*',
             'затримк* ~4 виплат* ~3 заробітн*|зарплат*|розрахун*')
_HF6_FLOOD = 'залит*|залитт*|затоп*|затопл* ~4 квартир*|приміщен*|житл*|будин*|стел*'
HEADLESS_PATTERNS = frozenset((_HF6_DISMISS, _HF6_FLOOD) + _HF6_WAGE)


@dataclass
class OutcomeResult:
    category: str
    code: str = 'unknown'
    label: str = 'не визначено'
    group: str = 'unknown'          # група для статистики (своя в кожній категорії)
    final: bool | None = None       # True — розгляд по суті / перегляд; False — проміжна (процесуальна) ухвала
    confidence: str = 'none'        # high | medium | low | none (евристичний рівень, НЕ ймовірність)
    details: dict = field(default_factory=dict)
    start: int = 0
    end: int = 0
    quote: str = ''
    basis: str = ''

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Rule:
    code: str
    pattern: re.Pattern
    confidence: str = 'high'


APPELLATE = [
    Rule('remanded', _rx(r"(?:призначити|направити)\s+(?:\S+\s+){0,4}?нов\w+\s+розгляд")),
    Rule('overturned', _rx(r"скасувати\s+(?:\S+\s+){0,5}?(?:вирок|ухвал\w*|постанов\w*|рішення)(?:\s+\S+){0,12}?\s+(?:та|і|й)\s+"
                           r"(?:ухвалити|постановити)\s+нов\w+")),
    Rule('overturned', _rx(r"скасувати\s+(?:\S+\s+){0,5}?(?:вирок|ухвал\w*|постанов\w*|рішення)"), 'medium'),
    Rule('changed', _rx(r"змінити\s+(?:\S+\s+){0,4}?(?:вирок|ухвал\w*|постанов\w*|рішення)")),
    Rule('upheld', _rx(r"(?:вирок|ухвал\w*|постанов\w*|рішення)\s+(?:\S+\s+){0,10}?залишити\s+без\s+змін"
                       r"|залишити\s+без\s+змін")),
    Rule('upheld', _rx(r"(?:апеляційн\w+|касаційн\w+)\s+скарг\w*\s+(?:\S+\s+){0,6}?залишити\s+без\s+задоволення"), 'medium'),
]
APPELLATE_UK = {'upheld': 'рішення залишено без змін', 'changed': 'рішення змінено', 'overturned': 'рішення скасовано',
                'remanded': 'направлено на новий розгляд'}


class CategoryModule:
    """Базовий клас категорії судочинства."""
    key = 'base'
    title = 'Категорія'
    justice_kind_markers: tuple = ()      # фрагменти назви виду судочинства в довіднику justice_kinds
    norm_codes: tuple = ()                # кодекси, що вказують на категорію (резервне визначення)
    court_markers: tuple = ()             # фрагменти назви суду
    outcomes: dict = {}                   # code → підпис
    groups: dict = {}                     # code → група для статистики
    group_labels: dict = {}
    first_rules: list = []
    interim_rules: list = []
    concepts: list = []                   # специфічні юридичні ознаки (формат онтології v20)
    table_fields: tuple = ()

    # --- результат ---
    def classify(self, dispositive: str, *, instance: str = '', form: str = '', offset: int = 0) -> OutcomeResult:
        text = _norm(dispositive)
        res = OutcomeResult(self.key)
        if not text.strip():
            res.basis = 'резолютивну частину не передано — результат не визначається'
            return res
        appellate = instance in ('appeal', 'cassation') or bool(re.search(r'апеляційн\w+\s+скарг|касаційн\w+\s+скарг', text, _FLAGS))
        ordered = (APPELLATE + self.first_rules) if appellate else (self.first_rules + APPELLATE)
        for rule in ordered:
            m = rule.pattern.search(text)
            if m:
                label = self.outcomes.get(rule.code) or APPELLATE_UK.get(rule.code, rule.code)
                res.code, res.label, res.confidence = rule.code, label, rule.confidence
                res.group = self.groups.get(rule.code, 'appeal_' + rule.code if rule.code in APPELLATE_UK else 'other')
                res.final = True
                res.start, res.end, res.quote = offset + m.start(), offset + m.end(), text[m.start():m.end()]
                res.basis = 'правило «' + rule.code + '» у резолютивній частині'
                break
        else:
            for rule in self.interim_rules:
                m = rule.pattern.search(text)
                if m:
                    res.code, res.label, res.group, res.final = 'interim', 'проміжна процесуальна ухвала', 'interim', False
                    res.confidence = 'medium'
                    res.details['interim_kind'] = rule.code
                    res.start, res.end, res.quote = offset + m.start(), offset + m.end(), text[m.start():m.end()]
                    res.basis = 'процесуальне рішення без вирішення справи по суті'
                    break
            else:
                res.basis = 'жодне правило не спрацювало — потрібна ручна перевірка'
        if res.code not in ('unknown', 'interim'):
            res.details.update(self.details(text))
        return res

    def details(self, text: str) -> dict:
        return {}

    def to_dict(self) -> dict:
        return {'key': self.key, 'title': self.title, 'outcomes': dict(self.outcomes), 'groups': dict(self.groups),
                'group_labels': dict(self.group_labels), 'features': [c['id'] for c in self.concepts],
                'table_fields': list(self.table_fields)}


def _money(text: str) -> list[float]:
    out = []
    for m in re.finditer(r'(\d[\d\s]{0,12}(?:[.,]\d{1,2})?)\s*(?:грн|гривень|гривні|гривня)', text, _FLAGS):
        try:
            out.append(float(m.group(1).replace(' ', '').replace(' ', '').replace(',', '.')))
        except ValueError:
            continue
    return out


def _term(text: str, anchor: str) -> dict | None:
    m = re.search(anchor + r"(?:\s+\S+){0,4}?\s+(?:на\s+)?строк(?:ом)?\s+(?:на\s+)?(\d+|\w+)\s+(рок\w*|міс\w*|год\w*|діб|днів|доб\w*)"
                  r"(?:\s+(\d+|\w+)\s+(міс\w*))?", text, _FLAGS)
    if not m:
        return None
    words = {'один': 1, 'одного': 1, 'одну': 1, 'два': 2, 'двох': 2, 'дві': 2, 'три': 3, 'трьох': 3, 'чотири': 4, 'п\'ять': 5,
             'шість': 6, 'сім': 7, 'вісім': 8, 'дев\'ять': 9, 'десять': 10, 'шість місяців': 6}

    def num(x):
        return int(x) if x and x.isdigit() else words.get((x or '').casefold())
    unit = m.group(2).casefold()
    out = {'value': num(m.group(1)), 'unit': 'years' if unit.startswith('рок') else 'months' if unit.startswith('міс') else
           'hours' if unit.startswith('год') else 'days', 'text': m.group(0)}
    if m.group(3):
        out['extra_months'] = num(m.group(3))
    return out


# ═════════════════════════════ кримінальне судочинство ═════════════════════════════
class Criminal(CategoryModule):
    key, title = 'criminal', 'Кримінальне судочинство'
    justice_kind_markers = ('кримінал',)
    norm_codes = ('КК', 'КПК')
    outcomes = {'conviction': 'обвинувальний вирок (визнано винуватим)', 'acquittal': 'виправдувальний вирок',
                'closed': 'кримінальне провадження закрито', 'released': 'звільнено від кримінальної відповідальності',
                'returned_indictment': 'обвинувальний акт повернуто прокурору', 'unknown': 'не визначено'}
    groups = {'conviction': 'accusation_upheld', 'acquittal': 'accusation_not_upheld', 'closed': 'accusation_not_upheld',
              'released': 'released_from_liability', 'returned_indictment': 'not_on_merits'}
    group_labels = {'accusation_upheld': 'обвинувачення підтримано судом', 'accusation_not_upheld': 'обвинувачення не підтримано',
                    'released_from_liability': 'звільнення від відповідальності', 'not_on_merits': 'не по суті',
                    'appeal_upheld': 'без змін (перегляд)', 'appeal_changed': 'змінено (перегляд)',
                    'appeal_overturned': 'скасовано (перегляд)', 'appeal_remanded': 'новий розгляд'}
    first_rules = [
        Rule('acquittal', _rx(r"визнати\s+(?:\S+\s+){0,6}?невинуват\w*|виправдати\b|виправдувальн\w+\s+вирок")),
        Rule('released', _rx(r"звільнити\s+(?:\S+\s+){0,6}?від\s+кримінальн\w+\s+відповідальн")),
        Rule('closed', _rx(r"кримінальн\w+\s+провадженн\w+\s+(?:\S+\s+){0,8}?закрити|закрити\s+(?:\S+\s+){0,2}кримінальн\w+\s+провадженн")),
        Rule('returned_indictment', _rx(r"повернути\s+(?:\S+\s+){0,3}обвинувальн\w+\s+акт")),
        Rule('conviction', _rx(r"визнати\s+(?:\S+\s+){0,6}?(?:винуват|винн)\w*\s+у\s+(?:вчиненні|скоєнні)\s+(?:\S+\s+){0,3}"
                               r"(?:кримінальн|злочин)")),
        Rule('conviction', _rx(r"визнати\s+(?:\S+\s+){0,6}?(?:винуват|винн)\w*"), 'medium'),
    ]
    interim_rules = [
        Rule('trial_scheduled', _rx(r"призначити\s+(?:\S+\s+){0,3}судов\w+\s+розгляд")),
        Rule('preventive_measure', _rx(r"(?:застосувати|обрати|продовжити)\s+(?:\S+\s+){0,6}?запобіжн\w+\s+зах")),
        Rule('detention_extended', _rx(r"продовжити\s+строк\s+(?:\S+\s+){0,3}тримання")),
        Rule('search_arrest', _rx(r"надати\s+дозвіл\s+на\s+(?:проведення\s+)?обшук|накласти\s+арешт\s+на\s+майно")),
    ]
    concepts = [
        dict(id='guilt', label='Вина особи у кримінальному правопорушенні', role='fact',
             patterns=['винуват*|вина|вину|вини|винним|винною|винний', 'вчинив*|вчинила ~3 кримінальн* ~2 правопоруш*|злочин*'],
             weight=0.6, domain='criminal'),
        dict(id='guilt_admitted', label='Визнання вини обвинуваченим', role='fact',
             patterns=['вину ~2 визнав*|визнала|визнає', 'визнав* ~2 вину', 'щиро ~2 кається|розкаял*'], weight=0.7,
             domain='criminal'),
        dict(id='plea_agreement', label='Угода (про визнання винуватості / примирення)', role='procedure',
             patterns=['угод* ~3 визнання ~2 винуват*', 'угод* ~2 примирення', 'затвердити ~2 угоду'], weight=0.8,
             domain='criminal'),
        dict(id='victim_damage', label='Шкода потерпілому', role='fact',
             patterns=['завдав* ~4 шкоду|збитк*', 'матеріальн* ~2 шкод*', 'моральн* ~2 шкод*'], weight=0.6,
             domain='criminal'),
        dict(id='damage_compensated', label='Відшкодування шкоди', role='fact',
             patterns=['відшкодував* ~4 шкоду|збитк*', 'шкод* ~4 відшкодован*|відшкодовано'], weight=0.7, domain='criminal'),
        dict(id='repeat_offence', label='Повторність / попередня судимість', role='fact',
             patterns=['раніше ~2 судим*', 'повторно ~3 вчинив*', 'судимість|судимості|рецидив*'], weight=0.6,
             domain='criminal'),
    ]
    table_fields = ('sanction_type', 'sanction_term', 'fine_uah', 'probation', 'plea_agreement')

    def details(self, text):
        d = {}
        kinds = [('imprisonment', r"позбавленн\w+\s+волі"), ('restriction_of_liberty', r"обмеженн\w+\s+волі"),
                 ('fine', r"штраф\w*"), ('community_service', r"громадськ\w+\s+робіт|громадські\s+роботи"),
                 ('correctional_labour', r"виправн\w+\s+робіт|виправні\s+роботи"), ('arrest', r"\bарешт\w*\s+на\s+строк"),
                 ('deprivation_of_right', r"позбавленн\w+\s+права\s+(?:обіймати|займатися|керувати)")]
        found = [k for k, p in kinds if re.search(p, text, _FLAGS)]
        if found:
            d['sanction_types'] = found
            d['sanction_type'] = found[0]
        t = _term(text, r"позбавленн\w+\s+волі") or _term(text, r"обмеженн\w+\s+волі")
        if t:
            d['sanction_term'] = t
        if re.search(r"звільнити\s+(?:\S+\s+){0,4}?від\s+відбування\s+(?:\S+\s+){0,2}покарання\s+з\s+випробуванням|ст\.\s*75\s+КК",
                     text, _FLAGS):
            d['probation'] = True
            pt = _term(text, r"іспитов\w+")
            if pt:
                d['probation_term'] = pt
        money = _money(text)
        if money and 'fine' in found:
            d['fine_uah'] = money[0]
        if re.search(r"затвердити\s+угоду", text, _FLAGS):
            d['plea_agreement'] = True
        return d


# ═════════════════════════════ справи про адміністративні правопорушення ═════════════════════════════
class AdminOffence(CategoryModule):
    key, title = 'admin_offence', 'Справи про адміністративні правопорушення'
    justice_kind_markers = ('адмінправопоруш', 'адміністративні правопорушення', 'правопорушен')
    norm_codes = ('КУпАП',)
    outcomes = {'liable': 'притягнуто до адміністративної відповідальності', 'closed_no_offence':
                'закрито: відсутність події / складу правопорушення', 'closed_limitation': 'закрито: закінчення строків накладення стягнення',
                'minor': 'звільнено через малозначність (усне зауваження)', 'returned': 'матеріали повернуто для доопрацювання',
                'closed_other': 'провадження закрито (інша підстава)'}
    groups = {'liable': 'accusation_upheld', 'closed_no_offence': 'accusation_not_upheld', 'closed_limitation': 'not_on_merits',
              'minor': 'released_from_liability', 'returned': 'not_on_merits', 'closed_other': 'not_on_merits'}
    group_labels = Criminal.group_labels
    first_rules = [
        Rule('closed_limitation', _rx(r"закри\w+\s+(?:\S+\s+){0,10}?(?:закінченн\w+|сплив\w*)\s+(?:\S+\s+){0,2}строк|ст\.\s*38\s+КУпАП"
                                      r"(?:\s+\S+){0,6}?\s+закрити|провадження\s+(?:\S+\s+){0,8}?закрити\s+(?:\S+\s+){0,6}?ст\.\s*38")),
        Rule('closed_no_offence', _rx(r"закри\w+\s+(?:\S+\s+){0,12}?відсутн\w+\s+(?:\S+\s+){0,4}(?:події|складу)"
                                      r"|відсутн\w+\s+(?:\S+\s+){0,2}(?:події|складу)\s+(?:\S+\s+){0,8}?закрити")),
        Rule('minor', _rx(r"малозначн\w+|обмежитися\s+усним\s+зауваженням|оголосити\s+усне\s+зауваження")),
        Rule('returned', _rx(r"повернути\s+(?:\S+\s+){0,8}?(?:для\s+)?(?:належного\s+оформлення|доопрацювання|дооформлення)")),
        Rule('liable', _rx(r"визнати\s+(?:\S+\s+){0,6}?винн\w*\s+у\s+вчиненні\s+(?:\S+\s+){0,2}адміністративн\w+\s+правопорушен"
                           r"|накласти\s+(?:\S+\s+){0,3}адміністративн\w+\s+стягнення|притягнути\s+(?:\S+\s+){0,4}до\s+адміністративн")),
        Rule('closed_other', _rx(r"провадженн\w+\s+(?:\S+\s+){0,6}?закрити|закрити\s+провадженн"), 'low'),
    ]
    interim_rules = [Rule('appeal_term_restored', _rx(r"поновити\s+строк\s+(?:на\s+)?апеляційн")),
                     Rule('case_transferred', _rx(r"направити\s+(?:\S+\s+){0,6}?за\s+підсудністю|передати\s+(?:\S+\s+){0,6}за\s+підсудністю"))]
    concepts = []          # ознаки ст. 130 та ін. — у базовій онтології v20 (відмова від огляду, сп'яніння, відеозапис …)
    table_fields = ('penalty_type', 'fine_uah', 'license_suspension')

    def details(self, text):
        d = {}
        kinds = [('fine', r"штраф\w*"), ('license_suspension', r"позбавленн\w+\s+права\s+керування"),
                 ('admin_arrest', r"адміністративн\w+\s+арешт"), ('community_service', r"громадські\s+роботи|громадських\s+робіт"),
                 ('confiscation', r"конфіскац\w+"), ('warning', r"попередженн\w+")]
        found = [k for k, p in kinds if re.search(p, text, _FLAGS)]
        if found:
            d['penalty_types'] = found
            d['penalty_type'] = found[0]
        money = _money(text)
        if money and 'fine' in found:
            d['fine_uah'] = money[0]
        t = _term(text, r"позбавленн\w+\s+права\s+керування(?:\s+\S+){0,3}")
        if t:
            d['license_suspension'] = t
        return d


# ═════════════════════════════ цивільне / господарське / адміністративне ═════════════════════════════
_CLAIM_RULES = [
    Rule('settlement', _rx(r"(?:затвердити|визнати)\s+мирову\s+угоду")),
    Rule('without_consideration', _rx(r"залишити\s+без\s+розгляду")),
    Rule('partially_granted', _rx(r"задовольнити\s+частково|частково\s+задовольнити")),
    Rule('dismissed', _rx(r"(?:у|в)\s+задоволенні\s+(?:\S+\s+){0,8}?відмовити|відмовити\s+(?:\S+\s+){0,4}?(?:у|в)\s+задоволенні")),
    Rule('closed', _rx(r"провадженн\w+\s+(?:у|в)\s+справі\s+(?:\S+\s+){0,4}?закрити|закрити\s+провадженн\w+\s+(?:у|в)\s+справі")),
    Rule('returned', _rx(r"(?:позовну|адміністративн\w+\s+позовну)\s+заяв\w*\s+(?:\S+\s+){0,4}?повернути|повернути\s+(?:\S+\s+){0,3}позовну\s+заяву")),
    Rule('granted', _rx(r"(?:позов\w*|позовн\w+\s+вимог\w*|заяв\w*)\s+(?:\S+\s+){0,6}?задовольнити|задовольнити\s+(?:\S+\s+){0,2}"
                        r"(?:позов|позовн\w+\s+вимог|адміністративн\w+\s+позов|заяв)")),
]
_CLAIM_INTERIM = [
    Rule('proceedings_opened', _rx(r"відкрити\s+(?:\S+\s+){0,3}провадженн")),
    Rule('hearing_scheduled', _rx(r"призначити\s+(?:\S+\s+){0,4}(?:до\s+)?(?:судового\s+)?розгляд|підготовче\s+засідання")),
    Rule('claim_secured', _rx(r"забезпечити\s+позов|заходи\s+забезпечення\s+позову")),
    Rule('suspended', _rx(r"зупинити\s+провадженн")),
    Rule('expertise', _rx(r"призначити\s+(?:\S+\s+){0,3}експертиз")),
    Rule('left_without_motion', _rx(r"залишити\s+без\s+руху")),
]
_CLAIM_GROUPS = {'granted': 'claim_granted', 'partially_granted': 'claim_partly_granted', 'dismissed': 'claim_refused',
                 'closed': 'not_on_merits', 'without_consideration': 'not_on_merits', 'returned': 'not_on_merits',
                 'settlement': 'settlement', 'court_order': 'claim_granted'}
_CLAIM_GROUP_LABELS = {'claim_granted': 'вимоги задоволено', 'claim_partly_granted': 'вимоги задоволено частково',
                       'claim_refused': 'у задоволенні відмовлено', 'not_on_merits': 'не по суті', 'settlement': 'мирова угода',
                       'appeal_upheld': 'без змін (перегляд)', 'appeal_changed': 'змінено (перегляд)',
                       'appeal_overturned': 'скасовано (перегляд)', 'appeal_remanded': 'новий розгляд'}
_CLAIM_UK = {'granted': 'позов задоволено', 'partially_granted': 'позов задоволено частково', 'dismissed': 'у задоволенні позову відмовлено',
             'closed': 'провадження закрито', 'without_consideration': 'позов залишено без розгляду',
             'returned': 'позовну заяву повернуто', 'settlement': 'затверджено мирову угоду', 'court_order': 'видано судовий наказ'}


class Civil(CategoryModule):
    key, title = 'civil', 'Цивільне судочинство'
    justice_kind_markers = ('цивіл',)
    norm_codes = ('ЦК', 'ЦПК', 'СК', 'ЗК', 'ЖК', 'КЗпП')
    outcomes = dict(_CLAIM_UK)
    groups = dict(_CLAIM_GROUPS)
    group_labels = dict(_CLAIM_GROUP_LABELS)
    first_rules = [Rule('court_order', _rx(r"видати\s+судовий\s+наказ"))] + _CLAIM_RULES
    interim_rules = _CLAIM_INTERIM
    concepts = [
        dict(id='debt_unpaid', label='Неповернення боргу / неналежне виконання грошового зобов\'язання', role='fact',
             patterns=['не ~2 повернув*|сплатив*|виконав* ~4 борг*|кошт*|зобов*', 'заборгованіст*', 'борг* ~3 не ~2 повернут*'],
             weight=0.7, domain='civil'),
        dict(id='contract_concluded', label='Укладення договору', role='fact',
             patterns=['уклали|уклав|укладено|укладений ~3 договір*|угод*', 'договір* ~4 укладен*'], weight=0.5, domain='civil'),
        dict(id='damage_caused', label='Заподіяння шкоди', role='fact',
             patterns=['завдан* ~3 шкод*|збитк*', 'заподіян* ~3 шкод*', 'відшкодуванн* ~3 шкод*'], weight=0.6, domain='civil'),
        dict(id='alimony', label='Аліменти / утримання дитини', role='fact', patterns=['алімент*', 'утриманн* ~3 дитин*'],
             weight=0.8, domain='civil'),
        dict(id='dismissal_employment', label='Звільнення з роботи (трудовий спір)', role='fact',
             # V27.0.1-hf6: також «звільнив / звільнили працівника» (раніше лише «звільнення з роботи / посади»)
             patterns=['звільнен* ~3 з ~2 роботи|посади', 'поновлен* ~3 на ~2 роботі|посаді', _HF6_DISMISS],
             weight=0.8, domain='civil'),
        # V27.0.1-hf6: невиплата заробітної плати / розрахунку (трудовий спір або ст. 41 КУпАП)
        dict(id='wage_unpaid', label='Невиплата заробітної плати / розрахунку', role='fact',
             patterns=list(_HF6_WAGE),
             weight=0.8, domain='civil'),
        # V27.0.1-hf6: залиття / затоплення житла (спір про відшкодування шкоди)
        dict(id='premises_flooding', label='Залиття / затоплення житла', role='fact',
             patterns=[_HF6_FLOOD],
             weight=0.8, domain='civil'),
        dict(id='limitation_period_missed', label='Пропуск позовної давності', role='argument',
             patterns=['позовн* ~2 давн* ~4 спли*|пропущен*|застосувати', 'застосувати ~3 позовну ~2 давність'], weight=0.8,
             domain='civil'),
        dict(id='claim_recognized', label='Визнання позову відповідачем', role='fact',
             patterns=['визнав* ~2 позов*', 'позов ~2 визнав*|визнала|визнає'], weight=0.7, domain='civil'),
    ]
    table_fields = ('amount_awarded_uah',)

    def details(self, text):
        m = re.search(r"стягнути\s+(?:\S+\s+){0,30}?(\d[\d\s]{0,12}(?:[.,]\d{1,2})?)\s*(?:грн|гривень)", text, _FLAGS)
        if m:
            try:
                return {'amount_awarded_uah': float(m.group(1).replace(' ', '').replace(',', '.'))}
            except ValueError:
                return {}
        return {}


class Commercial(Civil):
    key, title = 'commercial', 'Господарське судочинство'
    justice_kind_markers = ('господар',)
    norm_codes = ('ГК', 'ГПК', 'КУзПБ')
    court_markers = ('господарськ',)
    outcomes = dict(_CLAIM_UK, bankruptcy='визнано банкрутом / відкрито ліквідаційну процедуру')
    groups = dict(_CLAIM_GROUPS, bankruptcy='bankruptcy')
    group_labels = dict(_CLAIM_GROUP_LABELS, bankruptcy='банкрутство')
    first_rules = [Rule('bankruptcy', _rx(r"визнати\s+(?:\S+\s+){0,6}?банкрутом|відкрити\s+ліквідаційн\w+\s+процедур"))] + _CLAIM_RULES
    interim_rules = _CLAIM_INTERIM + [Rule('bankruptcy_opened', _rx(r"відкрити\s+провадженн\w+\s+у\s+справі\s+про\s+банкрутство"))]
    concepts = [
        dict(id='supply_unpaid', label='Неоплата поставленого товару / виконаних робіт', role='fact',
             patterns=['не ~2 оплатив*|сплатив*|розрахувал* ~4 товар*|робіт*|послуг*|поставк*', 'заборгованіст* ~4 поставк*|оплат*'],
             weight=0.7, domain='commercial'),
        dict(id='penalty_claim', label='Стягнення пені / штрафу / 3 % річних', role='fact',
             patterns=['пеня|пені|пеню', '3 ~1 % ~1 річних', 'інфляційн* ~2 втрат*|збільшен*'], weight=0.6, domain='commercial'),
        dict(id='contract_concluded', label='Укладення договору', role='fact',
             patterns=['уклали|уклав|укладено|укладений ~3 договір*|угод*', 'договір* ~4 укладен*'], weight=0.5, domain='commercial'),
    ]


class Administrative(Civil):
    key, title = 'administrative', 'Адміністративне судочинство'
    justice_kind_markers = ('адміністратив',)
    norm_codes = ('КАС', 'ПК', 'МК')
    court_markers = ('окружн', 'адміністративн')
    outcomes = dict(_CLAIM_UK, granted='адміністративний позов задоволено', partially_granted='адміністративний позов задоволено частково')
    first_rules = list(_CLAIM_RULES)
    concepts = [
        dict(id='authority_decision_unlawful', label='Протиправність рішення / дії суб\'єкта владних повноважень', role='fact',
             patterns=['визнати ~2 протиправн* ~4 рішенн*|дії|бездіяльн*|наказ*|постанов*', 'протиправн* ~3 бездіяльн*'],
             weight=0.7, domain='administrative'),
        dict(id='tax_notice', label='Податкове повідомлення-рішення', role='fact',
             patterns=['податков* ~2 повідомлен* ~2 рішен*'], weight=0.8, domain='administrative'),
        dict(id='obligation_to_act', label='Зобов\'язання вчинити дії', role='fact', patterns=['зобов\'язати|зобовязати ~4 вчинити|прийняти|нарахувати|виплатити|здійснити'],
             weight=0.6, domain='administrative'),
        dict(id='pension_social', label='Пенсійні / соціальні виплати', role='fact', patterns=['пенсі*', 'соціальн* ~2 виплат*|допомог*'],
             weight=0.6, domain='administrative'),
    ]
    table_fields = ()

    def details(self, text):
        d = {}
        if re.search(r"визнати\s+(?:\S+\s+){0,3}протиправн", text, _FLAGS):
            d['declared_unlawful'] = True
        if re.search(r"зобов['’]?язати", text, _FLAGS):
            d['obligation_imposed'] = True
        return d


# ═════════════════════════════ реєстр ═════════════════════════════
REGISTRY: dict[str, CategoryModule] = {}


def register(module: CategoryModule) -> None:
    REGISTRY[module.key] = module


for _m in (Criminal(), AdminOffence(), Civil(), Commercial(), Administrative()):
    register(_m)

ORDER = ('criminal', 'civil', 'commercial', 'administrative', 'admin_offence')


def get(key: str) -> CategoryModule | None:
    return REGISTRY.get(key)


def from_justice_kind_name(name: str) -> str:
    """Категорія за назвою виду судочинства з офіційного довідника justice_kinds.csv (порівняння за назвою, а не
    кодом: коди довідника беруться з архіву й не «вшиваються» в програму)."""
    n = (name or '').casefold()
    if not n:
        return ''
    if 'правопоруш' in n or 'адмінправопоруш' in n:          # раніше за «адміністратив»
        return 'admin_offence'
    for key in ('criminal', 'civil', 'commercial', 'administrative'):
        if any(mk in n for mk in REGISTRY[key].justice_kind_markers):
            return key
    for key, mod in REGISTRY.items():                        # зареєстровані розширення
        if key not in ORDER and any(mk in n for mk in mod.justice_kind_markers):
            return key
    return ''


def from_norm_code(code: str) -> str:
    c = (code or '').strip()
    for key in ('admin_offence', 'criminal', 'commercial', 'administrative', 'civil'):
        if c in REGISTRY[key].norm_codes:
            return key
    return ''


def detect(*, justice_kind_name: str = '', primary_code: str = '', court_name: str = '') -> tuple[str, str]:
    """(категорія, підстава). Пріоритет: офіційний довідник → кодекс основної норми → назва суду."""
    k = from_justice_kind_name(justice_kind_name)
    if k:
        return k, 'офіційний довідник видів судочинства'
    k = from_norm_code(primary_code)
    if k:
        return k, f'кодекс основної норми ({primary_code})'
    cn = (court_name or '').casefold()
    if 'господарськ' in cn:
        return 'commercial', 'назва суду'
    if 'адміністративн' in cn and 'окружн' in cn:
        return 'administrative', 'назва суду'
    return '', 'категорію не визначено'


def all_concepts() -> list[dict]:
    seen, out = set(), []
    for m in REGISTRY.values():
        for c in m.concepts:
            if c['id'] not in seen:
                seen.add(c['id'])
                out.append(dict(c))
    return out
