"""Результат розгляду (лише для фільтрів, статистики й порівняння — НІКОЛИ як ознака схожості фактів).

Класифікатор читає резолютивну частину рішення (після «ПОСТАНОВИВ/УХВАЛИВ/ВИРІШИВ»). Якщо її
не знайдено — рівень впевненості знижується і це показується користувачу.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .matcher import Lexicon
from .text import clean_text

OUTCOME_LABELS = {
    'closed': 'Провадження закрито',
    'guilty': 'Притягнуто до відповідальності / визнано винним',
    'acquittal': 'Виправдано',
    'released': 'Звільнено від відповідальності (малозначність тощо)',
    'returned': 'Матеріали повернуто',
    'upheld': 'Скаргу відхилено, рішення без змін',
    'overturned': 'Рішення скасовано або змінено',
    'remanded': 'Направлено на новий розгляд',
    'other': 'Інше (потрібна ручна перевірка)',
    'unknown': 'Результат не визначено',
}
GROUND_LABELS = {
    'no_corpus': 'відсутність події / складу правопорушення', 'limitation': 'закінчення строків',
    'minor': 'малозначність', 'evidence': 'недоведеність / недопустимість доказів', 'other': 'інша підстава',
}
FIRST_INSTANCE = ('closed', 'guilty', 'acquittal', 'released', 'returned')
REVIEW = ('upheld', 'overturned', 'remanded')

_OUTCOME_CONCEPTS = {
    'closed': ['провадженн* ~18 закрити|закрито', 'справ* ~12 закрити|закрито', 'провадженн* ~4 закри*', 'закри* ~4 провадженн*', 'справ* ~3 закри*', 'закри* ~3 справ*',
               'закриття ~2 провадженн*|справ*', 'производств* ~3 прекрат*|закрыт*', 'прекрат* ~3 производств*',
               'закрыт* ~3 производств*|дел*', 'proceedings ~3 closed|dismissed'],
    'guilty': ['визна* ~3 винн*|винуват*', 'накла* ~4 стягнен*|штраф*', 'піддати ~4 стягнен*|штраф*',
               'притягнут* ~4 відповідальн*', 'притягн* ~4 до ~3 відповідальн*', 'стягнення ~3 у ~2 вигляді',
               'призначи* ~3 покаранн*', 'штраф* ~3 у ~2 розмір*', 'признать ~3 виновн*', 'наложить ~3 взыскан*|штраф*',
               'засуди*', 'обвинувальн* ~2 вирок*', 'found ~2 guilty'],
    'acquittal': ['виправда*', 'оправда*', 'виправдувальн* ~2 вирок*', 'визна* ~3 невинуват*', 'acquit*'],
    'released': ['звільни* ~4 від ~3 відповідальн*', 'усн* ~2 зауважен*', 'малозначн*', 'освобод* ~3 от ~3 ответственност*'],
    'returned': ['поверну* ~4 протокол*|матеріал*', 'повернути ~3 для ~3 доопрацюван*|оформлен*', 'возврат* ~3 протокол*|материал*'],
    'upheld': ['залиш* ~4 без ~2 змін*', 'скарг* ~4 залиш* ~3 без ~2 задоволен*', 'залиш* ~3 без ~2 задоволення',
               'оставить ~3 без ~2 изменени*|удовлетворени*', 'відмови* ~3 у ~2 задоволенн* ~3 скарг*'],
    'overturned': ['скасува* ~4 постанов*|рішенн*|вирок*|ухвал*', 'скасувати', 'скасовано', 'змінит* ~3 постанов*|рішенн*|вирок*',
                   'отменить', 'отменен*', 'скарг* ~3 задовольнити', 'задовольнити ~3 скарг*', 'скаргу ~3 задоволено'],
    'remanded': ['новий ~2 розгляд*', 'повторн* ~2 розгляд*', 'направ* ~4 на ~2 новий', 'новое ~2 рассмотрени*'],
}
_GROUND_CONCEPTS = {
    'no_corpus': ['відсутн* ~3 події|складу', 'відсутність ~4 складу', 'п|пункт* ~2 1 ~4 ст|стат* ~2 247', 'отсутств* ~3 состав*|событи*'],
    'limitation': ['закінчен* ~3 строк*', 'сплив* ~3 строк*', 'п|пункт* ~2 7 ~4 ст|стат* ~2 247', 'ст|стат* ~2 38 ~3 купап',
                   'истечени* ~3 срок*'],
    'minor': ['малозначн*', 'ст|стат* ~2 22 ~3 купап'],
    'evidence': ['недоведен*', 'не ~2 доведен*', 'недопустим* ~3 доказ*', 'недостатн* ~3 доказ*', 'сумнів* ~5 на ~3 користь'],
}


def _lex(spec: dict[str, list[str]]) -> Lexicon:
    # «закрити за відсутністю складу» — «відсутність» тут підстава, а не заперечення; заперечення лише дієслівні
    return Lexicon({k: {'patterns': v, 'priority': 1} for k, v in spec.items()},
                   cue_kinds=frozenset({'neg_pre_weak', 'neg_grounds', 'hedge', 'ask'}))


_OUT_LEX = _lex(_OUTCOME_CONCEPTS)
_GROUND_LEX = _lex(_GROUND_CONCEPTS)

_PENALTY_FINE = re.compile(r'(?:штраф\w*)[^.;]{0,80}?(\d[\d\s ]{1,9}(?:[.,]\d{1,2})?)\s*(?:грн|гривень|гривні|гривня)', re.I)
_PENALTY_LICENSE = re.compile(
    r"позбавлен\w*\s+права\s+керування[^.;]{0,60}?строком\s+на\s+(\d+|один|одного|два|три|чотири|п'ять|десять)\s+(рок\w*|рік|років|місяц\w*)",
    re.I)
_WORDNUM = {'один': 1, 'одного': 1, 'два': 2, 'три': 3, 'чотири': 4, "п'ять": 5, 'десять': 10}


@dataclass
class Outcome:
    code: str = 'unknown'                 # основний результат цього рішення
    effect: str = ''                      # кінцевий наслідок для особи (для перегляду: closed/guilty…)
    ground: str = ''                      # підстава закриття
    penalties: list[str] = field(default_factory=list)
    confidence: str = 'low'               # high | medium | low
    evidence: str = ''                    # фрагмент, на якому ґрунтується висновок
    source: str = 'text'                  # text | field

    @property
    def label(self) -> str:
        base = OUTCOME_LABELS.get(self.code, self.code)
        if self.code in REVIEW and self.effect and self.effect != self.code:
            base += f' → {OUTCOME_LABELS.get(self.effect, self.effect).lower()}'
        if self.ground:
            base += f' ({GROUND_LABELS.get(self.ground, self.ground)})'
        return base

    @property
    def stat_group(self) -> str:
        """Група для статистики: кінцевий наслідок (closed/guilty/…), а для перегляду — сам результат."""
        return self.effect or self.code

    def to_dict(self) -> dict:
        return {'code': self.code, 'effect': self.effect, 'ground': self.ground, 'penalties': self.penalties,
                'confidence': self.confidence, 'evidence': self.evidence, 'source': self.source, 'label': self.label}


def _found(lex: Lexicon, text: str) -> dict[str, str]:
    """concept → фрагмент (лише стверджені згадки, без «не вбачає підстав для закриття»)."""
    _, ms = lex.find(text)
    out: dict[str, str] = {}
    for m in ms:
        if m.status == 'asserted' and m.concept not in out:
            out[m.concept] = m.text
    return out


def classify_text(dispositive: str, *, before: str = '', instance: str = 'first', confidence: str = 'high') -> Outcome:
    """Класифікувати результат за резолютивною частиною. before — текст до неї (для визначення рішення 1-ї інстанції)."""
    dispositive = clean_text(dispositive)[:6000]
    if not dispositive.strip():
        return Outcome()
    hits = _found(_OUT_LEX, dispositive)
    _pos = {c: dispositive.find(t) for c, t in hits.items()}
    grounds = _found(_GROUND_LEX, dispositive)
    out = Outcome(confidence=confidence)
    review_hit = next((c for c in ('remanded', 'overturned', 'upheld') if c in hits), None)
    firsts = [c for c in ('acquittal', 'closed', 'released', 'returned', 'guilty') if c in hits]
    if 'acquittal' in firsts:
        first_hit = 'acquittal'
    else:  # найперший за текстом (при кількох статтях першою зазвичай іде основна)
        first_hit = min(firsts, key=lambda c: _pos[c]) if firsts else None
    if instance in ('appeal', 'cassation') or (review_hit and not first_hit) or (review_hit and 'скарг' in dispositive.casefold()):
        if review_hit:
            out.code = review_hit
            out.evidence = hits[review_hit]
            if review_hit == 'overturned' and first_hit:
                out.effect = first_hit
            elif review_hit == 'upheld' and before:
                prev = _found(_OUT_LEX, clean_text(before)[:8000])
                out.effect = next((c for c in ('closed', 'acquittal', 'released', 'returned', 'guilty') if c in prev), '')
        elif first_hit:
            out.code = first_hit
            out.evidence = hits[first_hit]
    elif first_hit:
        out.code = first_hit
        out.evidence = hits[first_hit]
    if out.code == 'unknown':
        out.code = 'other' if dispositive.strip() else 'unknown'
        out.confidence = 'low'
    if (out.code == 'closed' or out.effect == 'closed') and grounds:
        out.ground = next(g for g in ('limitation', 'no_corpus', 'minor', 'evidence') if g in grounds)
    if out.code == 'guilty' or out.effect == 'guilty':
        for m in _PENALTY_FINE.finditer(dispositive):
            out.penalties.append('штраф ' + re.sub(r'\s+', '', m.group(1)) + ' грн')
        for m in _PENALTY_LICENSE.finditer(dispositive):
            n = m.group(1)
            n = _WORDNUM.get(n.casefold(), n)
            out.penalties.append(f'позбавлення права керування: {n} {m.group(2)}')
    return out


def classify_field(value: str) -> Outcome:
    """Класифікувати структуроване поле «результат» з імпортованих даних."""
    value = clean_text(value or '')
    if not value.strip():
        return Outcome()
    o = classify_text(value, confidence='medium')
    o.source = 'field'
    if o.code == 'other':
        low = value.casefold()
        if 'штраф' in low or 'позбавлен' in low:
            o.code, o.confidence = 'guilty', 'medium'
    return o


def desired_outcomes(request_text: str) -> list[str]:
    """Які результати користувач хоче бачити у знайдених справах (фільтр, не схожість)."""
    hits = _found(_OUT_LEX, request_text)
    order = ('closed', 'acquittal', 'released', 'returned', 'guilty', 'overturned', 'upheld', 'remanded')
    return [c for c in order if c in hits]


def desired_grounds(request_text: str) -> list[str]:
    g = _found(_GROUND_LEX, request_text)
    return [k for k in ('limitation', 'no_corpus', 'minor', 'evidence') if k in g]
