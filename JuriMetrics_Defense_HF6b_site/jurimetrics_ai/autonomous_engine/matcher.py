"""Матчер понять: мова шаблонів + оцінка статусу згадки (ствердження / заперечення / невідомо / питання).

Це не «regex по рядку». Кожен шаблон — послідовність атомів (точне слово, префікс, варіанти) з
дозволеними розривами у словах; пошук іде по реченнях і по ЗГОРНУТИХ словоформах (uk/ru). Далі
для кожної згадки окремо оцінюється контекст (ConText-подібний алгоритм):

    asserted  — подано як факт («керував автомобілем»)
    negated   — заперечується / відсутнє («відеозапис відсутній», «не було понятих»)
    uncertain — припущення, умовність, невідомо («можливо», «якщо», «невідомо, чи»)
    asked     — питання («чи був відеозапис?»)

Заперечення «зменшує» область дії на розділових словах (але, проте, однак…), на розділових
знаках і на дієсловах, що не належать до дієслів наявності/дії («не погодився з протоколом» НЕ
означає «протоколу немає»). Відсутність згадки взагалі не є запереченням — це робить шар вище.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

from .text import TOKEN_RE, clean_text, fold_word, split_sentences

_GAP_DEFAULT = 4

# ───────────────────────────── шаблони ─────────────────────────────


class Atom:
    __slots__ = ('exact', 'prefixes')

    def __init__(self, exact: frozenset, prefixes: tuple):
        self.exact = exact
        self.prefixes = prefixes

    def match(self, w: str) -> bool:
        if w in self.exact:
            return True
        for p in self.prefixes:
            if w.startswith(p):
                return True
        return False


def _parse_atom(spec: str) -> Atom:
    exact: set[str] = set()
    prefixes: list[str] = []
    for alt in spec.split('|'):
        alt = alt.strip()
        if not alt:
            continue
        if alt.endswith('*'):
            p = fold_word(alt[:-1])
            if p:
                prefixes.append(p)
        else:
            w = fold_word(alt)
            if w:
                exact.add(w)
    if not exact and not prefixes:
        raise ValueError(f'порожній атом у шаблоні: {spec!r}')
    return Atom(frozenset(exact), tuple(sorted(set(prefixes), key=len)))


class Pattern:
    __slots__ = ('key', 'atoms', 'gaps', 'raw', 'priority', 'meta')

    def __init__(self, key: str, raw: str, priority: int = 1, meta=None):
        self.key = key
        self.raw = raw
        self.priority = priority
        self.meta = meta
        atoms: list[Atom] = []
        gaps: list[int] = []
        pending = 0
        for part in raw.split():
            m = re.fullmatch(r'~(\d*)', part)
            if m:
                pending = int(m.group(1) or _GAP_DEFAULT)
                continue
            if atoms:
                gaps.append(pending)
            pending = 0
            atoms.append(_parse_atom(part))
        if not atoms:
            raise ValueError(f'порожній шаблон: {raw!r}')
        self.atoms = atoms
        self.gaps = gaps


class RawMatch:
    __slots__ = ('pattern', 'positions')

    def __init__(self, pattern: Pattern, positions: list[int]):
        self.pattern = pattern
        self.positions = positions

    @property
    def first(self) -> int:
        return self.positions[0]

    @property
    def last(self) -> int:
        return self.positions[-1]


class PatternSet:
    """Набір шаблонів з індексом за першим атомом (швидкий пошук у великих текстах)."""

    def __init__(self):
        self.patterns: list[Pattern] = []
        self._exact: dict[str, list[int]] = {}
        self._prefix: dict[str, list[int]] = {}
        self._max_prefix = 0

    def add(self, pat: Pattern) -> None:
        idx = len(self.patterns)
        self.patterns.append(pat)
        a0 = pat.atoms[0]
        for w in a0.exact:
            self._exact.setdefault(w, []).append(idx)
        for p in a0.prefixes:
            self._prefix.setdefault(p, []).append(idx)
            self._max_prefix = max(self._max_prefix, len(p))

    def _candidates(self, w: str) -> Iterable[int]:
        got = self._exact.get(w)
        if got:
            yield from got
        top = min(len(w), self._max_prefix)
        for k in range(1, top + 1):
            got = self._prefix.get(w[:k])
            if got:
                yield from got

    def find(self, words: list[str], lo: int, hi: int, hardcum: list[int]) -> list[RawMatch]:
        out: list[RawMatch] = []
        for i in range(lo, hi):
            for pi in self._candidates(words[i]):
                pat = self.patterns[pi]
                pos = _extend(pat, words, [i], 1, i, hi, hardcum)
                if pos is not None:
                    out.append(RawMatch(pat, pos))
        return out


def _extend(pat: Pattern, words: list[str], acc: list[int], ai: int, pos: int, hi: int,
            hardcum: list[int]) -> list[int] | None:
    if ai == len(pat.atoms):
        return acc
    gap = pat.gaps[ai - 1]
    atom = pat.atoms[ai]
    top = min(pos + 1 + gap + 1, hi)
    for j in range(pos + 1, top):
        if hardcum[j] != hardcum[pos]:
            break  # не перетинаємо «але/проте/;/:» усередині одного шаблону
        if atom.match(words[j]):
            res = _extend(pat, words, acc + [j], ai + 1, j, hi, hardcum)
            if res is not None:
                return res
    return None


# ───────────────────────────── контекстні сигнали ─────────────────────────────
# (мова шаблонів та сама)
_NEG_BOTH = ['відсутн*', 'відсутність', 'немає', 'нема', 'нет', 'отсутств*', 'absent', 'missing', 'lacking',
             'не ~1 наявн*', 'не ~1 існує|існувало|існувала']
_NEG_PRE_STRONG = ['без', 'жодн*', 'ніяк*', 'ніякого', 'no', 'without', 'ані']
_NEG_GROUNDS = ['не ~2 вбача*|вбачається|знаходить|знайшов|встановив|встановлено|убедил* ~3 підстав*|основани*',
                'відсутні|немає ~2 підстав*', 'безпідставн*']
_COORD = frozenset({'і', 'i', 'й', 'та', 'а', 'але', 'проте', 'и', ',', ';'})
_NEG_PRE_WEAK = ['не', 'ні', 'ніколи', 'not', 'never', 'нет']
_NEG_INTENT = ['відмов*', 'отказ*', 'refus*']
_NEG_POST = ['не ~1 було|був|була|були|встановлен*|виявлен*|надан*|зафіксован*|підтверджен*|доведен*|долучен*|'
             'збережен*|знайден*|проведен*|складен*|надійшл*|здійснен*|роз\'яснен*|вручен*|направлен*|відображен*|'
             'здійснювал*|проводил*|складал*|проводилос*|проводилась|велося|велась|залуч*|запрош*|допит*|виклик*|'
             'вилуч*|досліджувал*|досліджен*|оглянут*|переглянут*|вручал*|використовувал*|використан*|застосовувал*|'
             'проводив*|вівся|ознайомл*|пред\'явл*|відібран*|відбирал*|фіксувал*|фіксувалос*|встановлювал*',
             'не ~1 мають|має|мав|мала|мали', 'не ~1 вбача*|вбачається|знаходить|знайшов', 'не ~1 вбачає ~2 суд',
             'не ~1 было|был|была|были|установлен*|обнаружен*|предоставлен*|зафиксирован*|составлен*|проводил*|имеется|'
             'допраш*|допрош*|исследова*|просматрива*|просмотрен*|привлека*|приглаша*|вызыва*|разъясня*|изыма*|изъят*|'
             'приобщ*|осматрива*|вручал*|вручен*|велась|велось|производил*']
_HEDGE = ['можливо', 'ймовірно', 'імовірно', 'вірогідно', 'мабуть', 'нібито', 'начебто', 'припуска*', 'здається',
          'схоже', 'невідомо', 'невідома', 'невідомий', 'невідомі', 'не ~2 відомо|знаю|впевнений|впевнена|певен|певна|зрозуміло',
          'сумніва*', 'якщо', 'якби', 'припустимо', 'припустим*', 'гіпотетично', 'perhaps', 'maybe', 'possibly',
          'probably', 'unclear', 'unknown', 'if', 'ймовірн*', 'можливо', 'невизначен*', 'неясно', 'незрозуміло',
          'чи ~1 не']
_ASK = ['чи']
_PARTY = ['стверджу*', 'заявля*', 'зазнача*', 'вказу*', 'наголошу*', 'посилає*', 'вважа*', 'просить', 'просять',
          'заперечу*', 'пояснив*', 'пояснюва*', 'зауважу*', 'доводить', 'доводять', 'claims', 'argues', 'alleges',
          'стверджував*', 'заявив*', 'зазначив*', 'доводи', 'скарг*', 'клопоч*']
_PARTY_SUBJECT = ['захисник*', 'адвокат*', 'особа', 'позивач*', 'відповідач*', 'апелянт*', 'заявник*', 'прокурор*',
                  'представник*', 'скаржник*', 'обвинувач*', 'захист', 'сторона', 'сторони', 'потерпіл*', 'свідок',
                  'поліцейськ*', 'інспектор*', 'відповідальн*', 'притягнут*', 'водій', 'он', 'она', 'user', 'я']
_COURT = ['суд ~3 встановив*|з\'ясував*|дійшов*|вважає|зазнача*|вказує|констатує|констатував*|оцінив*|перевірив*',
          'судом ~3 встановлен*|з\'ясован*|перевірен*|оцінен*', 'встановлено', 'з\'ясовано', 'вбачається', 'доведено',
          'підтверджується', 'матеріал* ~3 справи ~3 свідчать|вбачається', 'за ~2 результатами ~3 розгляду']

# Дозволені слова між слабким запереченням («не») та згадкою — дієслова наявності/дії та службові слова.
_TRANSPARENT = _parse_atom(
    'було|був|була|були|буде|бути|є|мав*|має|мають|мала|мали|наявн*|присутн*|складен*|складав*|склали|складал*|'
    'проведен*|проводил*|проводився|здійснен*|здійснюва*|здійснювал*|зафіксован*|зафіксував*|надан*|надав*|надал*|надійш*|'
    'долучен*|долуча*|долучал*|встановлен*|встановл*|виявлен*|виявил*|виявл*|знайден*|знайшл*|знайшо*|збережен*|збереглас*|'
    'збереглос*|існує|існувал*|вручен*|вруча*|роз\'ясн*|пред\'явлен*|пред\'явил*|пред\'являл*|ведеться|велас*|велос*|вівся|'
    'залучен*|залуча*|допитан*|допитал*|жодн*|ніяк*|такого|такої|такі|таких|відповідн*|належн*|необхідн*|достатн*|'
    'у|в|на|справі|матеріалах|матеріали|справи|суду|судом|жодного|жодної|жодних|ним|нею|ними|йому|їй|йому|складено|'
    'здійснювалось|здійснювалась|проводилось|проводилась|вели|вести|вів|вона|воно|вони|він|ні|ані|були|будь-який|будь-яких|'
    'якого|якої|яких|вказан*|зазначен*|прописан*|оформлен*|відображен*|відображал*|вноси*|внесен*|фіксувал*|фіксувалос*'
    .replace('вівся|', 'вівся|'))

_BREAK_WORDS = frozenset(fold_word(w) for w in 'але проте однак хоча крім окрім натомість зате тоді оскільки бо '
                         'однак тільки лише але'.split())
_BREAK_CHARS = ';:—–'
_CLAUSE_CHARS = ',;:()—–"«»'

_VERB_RE = re.compile(
    r'(?:(?:ав|ив|ув|яв|юв|ов|ев|ал|ел|ил|ыл|ул)(?:ся)?|[аяиіуеы]л[аои](?:ся|сь)?|(?:ено|ано|яно|єно|ото|ито)'
    r'|(?:ає|яє|ює|ує|ить|ать|ять|ють|ують)(?:ся)?|ться|ся|сь|ючи|учи|ачи|ячи|вши|вшись)$')
_INFINITIVE_RE = re.compile(r'(?:ати|яти|ити|іти|ути|йти|сти|ться|тися)$')
_PAST_IV = frozenset('захотів хотів сів привів вів з\'їв їв відвів завів'.replace("\\'", '').split())
_NOT_VERBS = frozenset('матеріал материал канал капітал капитал сигнал персонал оригінал оригинал журнал інтервал '
                       'интервал арсенал вокзал фінал финал криминал трибунал ідеал идеал'.split())


def _is_contrast_a(words: list[str], i: int, hi: int | None = None) -> bool:
    """Протиставне «а» («відеозапис відсутній, а протокол є») — межа; «а також» — ні."""
    if words[i] != 'а':
        return False
    top = len(words) if hi is None else hi
    return not (i + 1 < top and words[i + 1] == 'також')


def _is_verbish(lower_word: str) -> bool:
    if len(lower_word) <= 3 or lower_word in _NOT_VERBS:
        return False
    if lower_word in _PAST_IV:
        return True
    return bool(_VERB_RE.search(lower_word)) or (len(lower_word) >= 6 and bool(_INFINITIVE_RE.search(lower_word)))

_STATUS_UK = {
    'asserted': 'зазначено', 'negated': 'відсутнє / заперечується', 'uncertain': 'не підтверджено',
    'asked': 'уточнюється',
}


def status_label(status: str) -> str:
    return _STATUS_UK.get(status, status)


def _build(cue_lists: dict[str, list[str]]) -> PatternSet:
    ps = PatternSet()
    for kind, raws in cue_lists.items():
        for raw in raws:
            ps.add(Pattern(kind, raw))
    return ps


_CUE_SET = _build({
    'neg_both': _NEG_BOTH, 'neg_pre_strong': _NEG_PRE_STRONG, 'neg_grounds': _NEG_GROUNDS, 'neg_pre_weak': _NEG_PRE_WEAK,
    'neg_intent': _NEG_INTENT,
    'neg_post': _NEG_POST, 'hedge': _HEDGE, 'ask': _ASK, 'party': _PARTY, 'court': _COURT, 'party_subject': _PARTY_SUBJECT,
})

# ───────────────────────────── результат ─────────────────────────────


@dataclass
class Mention:
    concept: str
    start: int            # зміщення в clean_text(text)
    end: int
    sent: int             # номер речення
    status: str = 'asserted'
    polarity: int = 1     # +1 / −1 (для uncertain/asked — полярність у гіпотетичному контексті)
    cue: str = ''
    attribution: str = ''  # '' | 'party' | 'court'
    priority: int = 1
    text: str = ''
    subsumed_by: str = ''
    pattern: str = ''

    def to_dict(self) -> dict:
        return {'concept': self.concept, 'start': self.start, 'end': self.end, 'sent': self.sent,
                'status': self.status, 'polarity': self.polarity, 'cue': self.cue,
                'attribution': self.attribution, 'text': self.text, 'subsumed_by': self.subsumed_by}


@dataclass
class _Cue:
    kind: str
    first: int
    last: int
    text: str


def _sentence_tokens(clean: str):
    """Токени з прив'язкою до речень: (words, spans, sent_ranges)."""
    words: list[str] = []
    lower: list[str] = []
    spans: list[tuple[int, int]] = []
    for m in TOKEN_RE.finditer(clean):
        raw = m.group(0)
        words.append(fold_word(raw))
        lower.append(raw.casefold().replace("'", ''))
        spans.append((m.start(), m.end()))
    sent_bounds = split_sentences(clean)
    ranges: list[tuple[int, int, int, int]] = []  # (lo_tok, hi_tok, char_start, char_end)
    ti = 0
    n = len(words)
    for (cs, ce) in sent_bounds:
        while ti < n and spans[ti][0] < cs:
            ti += 1
        lo = ti
        while ti < n and spans[ti][0] < ce:
            ti += 1
        if ti > lo:
            ranges.append((lo, ti, cs, ce))
    return words, lower, spans, ranges


class Lexicon:
    """Скомпільований набір понять: concept_id → шаблони; пошук згадок із оцінкою статусу."""

    def __init__(self, concepts: dict[str, dict], *, cue_kinds: frozenset | None = None):
        """cue_kinds — які види контекстних сигналів застосовувати (None — усі)."""
        self.concepts = concepts
        self.cue_kinds = cue_kinds
        self.patterns = PatternSet()
        for cid, c in concepts.items():
            for raw in c.get('patterns', []):
                self.patterns.add(Pattern(cid, raw, c.get('priority', 1)))

    # --- публічний API -----------------------------------------------------
    def find(self, text: str, *, default_attribution: str = '') -> tuple[str, list[Mention]]:
        clean = clean_text(text)
        words, lower, spans, ranges = _sentence_tokens(clean)
        self._lower = lower
        mentions: list[Mention] = []
        for sent_idx, (lo, hi, cs, ce) in enumerate(ranges):
            mentions.extend(self._sentence(clean, words, spans, lo, hi, sent_idx, default_attribution))
        return clean, mentions

    # --- речення -------------------------------------------------------------
    def _sentence(self, clean, words, spans, lo, hi, sent_idx, default_attr) -> list[Mention]:
        hardcum = self._hardcum(clean, words, spans, lo, hi)
        raws = self.patterns.find(words, lo, hi, hardcum)
        if not raws:
            return []
        raws = self._dedupe(raws)
        cues = [_Cue(m.pattern.key, m.first, m.last, ' '.join(words[m.first:m.last + 1]))
                for m in _CUE_SET.find(words, lo, hi, hardcum)
                if self.cue_kinds is None or m.pattern.key in self.cue_kinds]
        out: list[Mention] = []
        for m in raws:
            atom_pos = set(m.positions)
            status, pol, cue_text = self._assess(m, atom_pos, cues, words, spans, clean, lo, hi, hardcum)
            attribution = self._attribution(m, cues, lo) or default_attr
            out.append(Mention(
                concept=m.pattern.key, start=spans[m.first][0], end=spans[m.last][1], sent=sent_idx,
                status=status, polarity=pol, cue=cue_text, attribution=attribution,
                priority=m.pattern.priority, text=clean[spans[m.first][0]:spans[m.last][1]],
                pattern=m.pattern.raw))
        return self._resolve(out)

    @staticmethod
    def _hardcum(clean, words, spans, lo, hi) -> list[int]:
        """hardcum[i] — кількість «жорстких» меж між початком речення та токеном i (масив у глобальних індексах)."""
        n = len(words)
        cum = [0] * n
        c = 0
        for i in range(lo, hi):
            if i > lo:
                sep = clean[spans[i - 1][1]:spans[i][0]]
                if any(ch in sep for ch in _BREAK_CHARS) or words[i] in _BREAK_WORDS or _is_contrast_a(words, i, hi):
                    c += 1
            cum[i] = c
        return cum

    @staticmethod
    def _dedupe(raws: list[RawMatch]) -> list[RawMatch]:
        by_concept: dict[str, list[RawMatch]] = {}
        for m in raws:
            by_concept.setdefault(m.pattern.key, []).append(m)
        out: list[RawMatch] = []
        for key, items in by_concept.items():
            items.sort(key=lambda r: (r.first, -(r.last - r.first)))
            kept: list[RawMatch] = []
            for r in items:
                if any(not (r.last < k.first or r.first > k.last) for k in kept):
                    # перекриття однакового поняття: лишаємо довший
                    for idx, k in enumerate(kept):
                        if not (r.last < k.first or r.first > k.last):
                            if (len(r.positions), -(r.last - r.first)) > (len(k.positions), -(k.last - k.first)):
                                kept[idx] = r
                            break
                    continue
                kept.append(r)
            out.extend(kept)
        out.sort(key=lambda r: (r.first, r.last))
        return out

    # --- статус -----------------------------------------------------------------
    def _clause_break(self, clean, spans, words, a: int, b: int, chars=_CLAUSE_CHARS) -> bool:
        """Є розділовий знак або розділове слово між токенами a<b (виключно)?"""
        for i in range(a + 1, b + 1):
            sep = clean[spans[i - 1][1]:spans[i][0]]
            if any(ch in sep for ch in chars):
                return True
            if (words[i] in _BREAK_WORDS or _is_contrast_a(words, i)) and i < b:
                return True
        return False

    def _enumeration_ok(self, clean, spans, words, a: int, b: int) -> bool:
        """Чи є проміжок (a,b) переліком іменників (без дієслів і розділових слів)? Тоді кома не ріже сферу дії."""
        for i in range(a + 1, b):
            if words[i] in _BREAK_WORDS or _is_contrast_a(words, i):
                return False
            if _is_verbish(self._lower[i]):
                return False
        for i in range(a + 1, b + 1):
            sep = clean[spans[i - 1][1]:spans[i][0]]
            if any(ch in sep for ch in _BREAK_CHARS) or '(' in sep or ')' in sep:
                return False
        return True

    def _clause_has_verb(self, clean, spans, words, m: RawMatch, atom_pos: set, lo: int, hi: int) -> bool:
        i = m.first - 1
        while i >= lo and not any(ch in clean[spans[i][1]:spans[i + 1][0]] for ch in _CLAUSE_CHARS):
            if i not in atom_pos and i not in self._skip and _is_verbish(self._lower[i]):
                return True
            i -= 1
        j = m.last + 1
        while j < hi and not any(ch in clean[spans[j - 1][1]:spans[j][0]] for ch in _CLAUSE_CHARS):
            if j not in atom_pos and j not in self._skip and _is_verbish(self._lower[j]):
                return True
            j += 1
        return False

    def _can_cross(self, clean, spans, words, a: int, b: int, m: RawMatch, atom_pos: set, lo: int, hi: int) -> bool:
        """Заперечення переходить через кому лише в переліку іменників («відсутні відеозапис, свідки, поняті»)."""
        if any(_is_verbish(self._lower[p]) for p in m.positions):
            return False
        return (self._enumeration_ok(clean, spans, words, a, b)
                and not self._clause_has_verb(clean, spans, words, m, atom_pos, lo, hi))

    def _assess(self, m: RawMatch, atom_pos: set, cues: list[_Cue], words, spans, clean, lo, hi, hardcum):
        first, last = m.first, m.last
        self._skip = {p for c in cues if c.kind in ('neg_post', 'neg_both', 'neg_pre_weak', 'neg_pre_strong', 'neg_grounds')
                      for p in range(c.first, c.last + 1)}
        neg_votes: list[str] = []
        hedge: str = ''
        ask: str = ''
        for c in cues:
            # сигнал, що збігається з атомами самого шаблону, споживається цим шаблоном
            if any(p in atom_pos for p in range(c.first, c.last + 1)):
                continue
            if c.kind in ('neg_both', 'neg_pre_strong', 'neg_grounds', 'neg_pre_weak', 'neg_intent', 'neg_post'):
                inside = first < c.first and c.last < last
                if inside:
                    neg_votes.append(c.text)   # «права не роз'яснювали»: не лежить у проміжку шаблону
                    continue
                if c.last < first:  # перед згадкою
                    between = first - c.last - 1
                    if c.kind == 'neg_post':
                        continue
                    if c.kind == 'neg_pre_weak':
                        if between > 3 or hardcum[c.last] != hardcum[first]:
                            continue
                        if self._clause_break(clean, spans, words, c.last, first):
                            continue
                        if not all(_TRANSPARENT.match(words[i]) for i in range(c.last + 1, first)):
                            continue
                        neg_votes.append(c.text)
                    elif c.kind == 'neg_intent':
                        if between > 1 or self._clause_break(clean, spans, words, c.last, first):
                            continue
                        neg_votes.append(c.text)
                    else:  # strong: neg_both / neg_pre_strong / neg_grounds
                        if hardcum[c.last] != hardcum[first]:
                            continue
                        # V27.0.1-hf6: прийменник «без» керує іменником, а не окремим дієсловом: у «без попередження і не
                        # виплатив зарплату» другу частину раніше позначало як заперечену (подвійне заперечення → DENIED).
                        # Пропускаємо, лише якщо шаблон сам починається з «не» і між ними є сполучник / кома.
                        if (c.kind == 'neg_pre_strong' and words[first].lower() in ('не', 'ні')
                                and any(words[i].lower() in _COORD for i in range(c.last + 1, first))):
                            continue
                        limit = 8
                        if between > limit:
                            continue
                        if self._clause_break(clean, spans, words, c.last, first):
                            if between > 6 or not self._can_cross(clean, spans, words, c.last, first, m, atom_pos, lo, hi):
                                continue
                        elif between > 5:
                            continue
                        neg_votes.append(c.text)
                elif c.first > last:  # після згадки
                    between = c.first - last - 1
                    if c.kind in ('neg_pre_strong', 'neg_grounds', 'neg_pre_weak', 'neg_intent'):
                        continue
                    if between > 5 or hardcum[c.first] != hardcum[last]:
                        continue
                    if self._clause_break(clean, spans, words, last, c.first):
                        if between > 5 or not self._can_cross(clean, spans, words, last, c.first, m, atom_pos, lo, hi):
                            continue
                    neg_votes.append(c.text)
            elif c.kind == 'hedge':
                if c.last < first:
                    between = first - c.last - 1
                    sentence_initial = c.first - lo <= 1
                    if between > (10 if sentence_initial else 5):
                        continue
                    if hardcum[c.last] != hardcum[first]:
                        continue
                    if self._clause_break(clean, spans, words, c.last, first) and not sentence_initial:
                        continue
                    hedge = hedge or c.text
                elif c.first > last and c.text.startswith(('невідом', 'неясно', 'незрозуміло', 'не ')):
                    continue
            elif c.kind == 'ask':
                if c.last < first and first - c.last - 1 <= 8 and not self._clause_break(clean, spans, words, c.last, first):
                    ask = ask or c.text
        polarity = -1 if neg_votes else 1
        cue_text = ', '.join(dict.fromkeys(neg_votes))[:60] or hedge or ask
        if ask and not hedge:
            return 'asked', polarity, cue_text
        if hedge:
            return 'uncertain', polarity, cue_text
        if polarity == -1:
            return 'negated', polarity, cue_text
        return 'asserted', polarity, cue_text

    def _attribution(self, m: RawMatch, cues: list[_Cue], lo: int) -> str:
        court = party = False
        for c in cues:
            if c.last < m.first and m.first - c.last <= 14:
                if c.kind == 'court':
                    court = True
                elif c.kind in ('party',):
                    party = True
        if party and not court:
            return 'party'
        if court:
            return 'court'
        return ''

    # --- розв'язання перекриттів ---------------------------------------------------
    def _resolve(self, ms: list[Mention]) -> list[Mention]:
        if len(ms) < 2:
            return ms
        drop: set[int] = set()
        for i, a in enumerate(ms):
            ca = self.concepts[a.concept]
            ga = ca.get('excl')
            for j, b in enumerate(ms):
                if j <= i or i in drop or j in drop:
                    continue
                if a.end <= b.start or b.end <= a.start:
                    continue
                cb = self.concepts[b.concept]
                if ga and ga == cb.get('excl') and a.concept != b.concept:
                    ka = (a.priority, a.end - a.start, ca.get('weight', 0))
                    kb = (b.priority, b.end - b.start, cb.get('weight', 0))
                    drop.add(j if ka >= kb else i)
        kept = [m for k, m in enumerate(ms) if k not in drop]
        # ієрархія: «нагрудна камера» ⊂ «відеозапис» на тому самому місці — батьківське позначаємо як підпорядковане
        for a in kept:
            pa = self.concepts[a.concept].get('parent')
            if not pa:
                continue
            for b in kept:
                if b is not a and b.concept == pa and not (a.end <= b.start or b.end <= a.start):
                    b.subsumed_by = a.concept
        return kept


def mention_summary(mentions: Iterable[Mention]) -> list[tuple[str, str, str]]:
    return [(m.concept, m.status, m.text) for m in mentions]
