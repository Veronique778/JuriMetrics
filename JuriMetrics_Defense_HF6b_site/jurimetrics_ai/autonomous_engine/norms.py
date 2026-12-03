"""Розпізнавання правових норм (кодекс, стаття, частина, пункт) у довільному тексті.

Правило чесності: норма вважається *явною*, лише якщо вона названа в тексті. Нічого не
«вгадується» за описом події. Кодекс може бути невідомим (code == '') — тоді фільтри
порівнюють лише номер статті й частину, а інтерфейс просить уточнити кодекс.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict

from .text import clean_text, fold_word

CODE_NAMES = {
    'КУпАП': 'Кодекс України про адміністративні правопорушення',
    'КК': 'Кримінальний кодекс України',
    'КПК': 'Кримінальний процесуальний кодекс України',
    'ЦПК': 'Цивільний процесуальний кодекс України',
    'ГПК': 'Господарський процесуальний кодекс України',
    'КАС': 'Кодекс адміністративного судочинства України',
    'ЦК': 'Цивільний кодекс України',
    'СК': 'Сімейний кодекс України',
    'КЗпП': 'Кодекс законів про працю України',
    'ПК': 'Податковий кодекс України',
    'ЗК': 'Земельний кодекс України',
    'МК': 'Митний кодекс України',
}

# Порядок важливий: довші/специфічніші назви перед скороченнями.
_CODE_PATTERNS: list[tuple[str, str]] = [
    ('КУпАП', r'кодекс\w*\s+україни\s+про\s+адміністративн\w+\s+правопорушен\w+|кодекс\w*\s+об\s+административн\w+\s+правонарушен\w+|ку\s*п\s*а\s*п|куп\.?\s*а\.?\s*п|коап|куоап|кпап|code\s+of\s+administrative\s+offen[cs]es'),
    ('КПК', r'кримінальн\w+\s+процесуальн\w+\s+кодекс\w*|уголовно-процессуальн\w+\s+кодекс\w*|кпк'),
    ('КК', r'кримінальн\w+\s+кодекс\w*|уголовн\w+\s+кодекс\w*|criminal\s+code|\bкку\b|\bкк\b|\bук\b(?=\s*(?:україни|украины|рф)?\b)'),
    ('ЦПК', r'цивільн\w+\s+процесуальн\w+\s+кодекс\w*|цпк'),
    ('ГПК', r'господарськ\w+\s+процесуальн\w+\s+кодекс\w*|гпк'),
    ('КАС', r'кодекс\w*\s+адміністративного\s+судочинства|\bкас\b'),
    ('КЗпП', r'кодекс\w*\s+законів\s+про\s+працю|кзпп'),
    ('СК', r'сімейн\w+\s+кодекс\w*|\bск\s+україни'),
    ('ПК', r'податков\w+\s+кодекс\w*'),           # v23.1: лише повні назви (скорочення «ПК» неоднозначне)
    ('ЗК', r'земельн\w+\s+кодекс\w*'),
    ('МК', r'митн\w+\s+кодекс\w*'),
    ('ЦК', r'цивільн\w+\s+кодекс\w*|\bцк\b'),
]
_CODE_RES = [(code, re.compile(pat, re.I | re.U)) for code, pat in _CODE_PATTERNS]

_ORD = {
    'перш': 1, 'друг': 2, 'трет': 3, 'четверт': 4, "п'ят": 5, 'пят': 5, 'шост': 6,
    'сьом': 7, 'восьм': 8, "дев'ят": 9, 'десят': 10,
    # російські порядкові (часть первая / вторая …)
    'перв': 1, 'втор': 2, 'шест': 6, 'седьм': 7, 'девят': 9,
}
_ORD_RE = "|".join(sorted((re.escape(k) for k in _ORD), key=len, reverse=True))

_ART_RE = re.compile(
    r"(?<![^\W_])(?:ст\s*\.\s*ст\s*\.|ст\s*\.\s*|ст\s+|стат(?:тя|ті|тею|тей|тю)\s*|стат(?:ья|ьи|ье|ью|ьей|ьёй)\s*|art(?:icle|\.)?\s*)"
    r"№?\s*(\d{1,4}(?:\s*[-‐‑–]\s*\d{1,2}(?!\d))?)(?P<rng>\s*[-‐‑–]\s*\d{3,4}(?!\d))?"
    r"(?P<more>(?:\s*(?:,|та|і|й|и|and)\s*\d{1,4}(?:\s*[-‐‑–]\s*\d{1,4}(?!\d))?)*)",
    re.I | re.U)
_NUM_RE = re.compile(r'\d{1,4}(?:\s*[-‐‑–]\s*\d{1,2})?')
_PART_RE = re.compile(
    r"(?:\bч\s*\.\s*|\bч\s+|част(?:ина|ини|ині|ину|иною|ь|и|ью)\s*)(\d{1,2})\b", re.I | re.U)
_PART_WORD_RE = re.compile(
    rf"\b({_ORD_RE})\w*\s+част(?:ин|ь|и)\w*", re.I | re.U)
_PART_WORD2_RE = re.compile(
    rf"част(?:ина|ини|ині|ину|иною|ь|и|ью)\s+({_ORD_RE})\w*", re.I | re.U)
_POINT_RE = re.compile(r"(?:\bп\s*\.\s*|\bпункт\w*\s*)(\d{1,2})\b", re.I | re.U)

# Структура КУпАП: Особлива частина (матеріальні норми) vs Розділ IV (процесуальні).
def norm_kind(code: str, article: str) -> str:
    """'substantive' | 'procedural' | 'general' | 'unknown' (довідково, для вибору основної норми)."""
    m = re.match(r'\d+', article or '')
    if not m:
        return 'unknown'
    n = int(m.group(0))
    if code == 'КУпАП':
        if n < 41:
            return 'general'
        if n <= 212:
            return 'substantive'
        return 'procedural'
    if code == 'КК':
        if n < 109:
            return 'general'
        return 'substantive'
    if code in {'КПК', 'ЦПК', 'ГПК', 'КАС'}:
        return 'procedural'
    return 'unknown'


# Довідкові теми статей: ЛИШЕ орієнтир для інтерфейсу, не текст закону й не кваліфікація.
ARTICLE_TOPICS = {
    ('КУпАП', '130'): 'керування в стані сп’яніння / відмова від огляду',
    ('КУпАП', '122-4'): 'залишення місця ДТП',
    ('КУпАП', '124'): 'порушення ПДР, що спричинило ДТП (майнова шкода)',
    ('КУпАП', '126'): 'керування без права керування / без документів',
    ('КУпАП', '173'): 'дрібне хуліганство',
    ('КУпАП', '185'): 'злісна непокора законній вимозі поліцейського',
    ('КУпАП', '44'): 'наркотичні засоби без мети збуту',
    ('КУпАП', '51'): 'дрібне викрадення чужого майна',
    ('КУпАП', '38'): 'строки накладення адміністративного стягнення',
    ('КУпАП', '247'): 'обставини, що виключають провадження у справі',
    ('КК', '185'): 'крадіжка',
    ('КК', '186'): 'грабіж',
    ('КК', '187'): 'розбій',
    ('КК', '190'): 'шахрайство',
    ('КК', '286'): 'порушення ПДР, що спричинило тяжкі наслідки',
    ('КК', '286-1'): 'керування ТЗ у стані сп’яніння (кримінальна відповідальність)',
    ('КК', '307'): 'збут наркотичних засобів',
    ('КК', '309'): 'наркотики без мети збуту',
    ('КК', '368'): 'одержання неправомірної вигоди службовою особою',
    ('КК', '369'): 'пропозиція чи давання неправомірної вигоди',
}


@dataclass
class NormRef:
    code: str = ''
    article: str = ''
    part: str = ''
    point: str = ''
    explicit: bool = True
    start: int = 0
    end: int = 0
    text: str = ''

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.code, self.article, self.part)

    def label(self) -> str:
        bits = []
        if self.point:
            bits.append(f'п. {self.point}')
        if self.part:
            bits.append(f'ч. {self.part}')
        bits.append(f'ст. {self.article}')
        if self.code:
            bits.append(self.code)
        return ' '.join(bits)

    def to_dict(self) -> dict:
        return asdict(self)


def normalize_article(value: str) -> str:
    """'ст. 130', '130 КУпАП', '286‑1', 'ч. 1 ст. 130' -> '130' / '286-1'. Порожній рядок, якщо номера немає.

    v20.2: номер після «ст.» має пріоритет (раніше 'ч. 1 ст. 130' давало '1').
    """
    value = clean_text(value or '')
    m = _ART_RE.search(value)
    if m:
        return re.sub(r'\s*[‐‑—–-]\s*', '-', m.group(1).strip())
    cleaned = _PART_RE.sub(' ', value)
    cleaned = _POINT_RE.sub(' ', cleaned)
    m = _NUM_RE.search(cleaned) or _NUM_RE.search(value)
    if not m:
        return ''
    return re.sub(r'\s*[‐‑—–-]\s*', '-', m.group(0).strip())


def _code_in(window: str, *, last: bool = False) -> str:
    """Кодекс, найближчий до статті: перший у вікні після неї (або останній — у вікні перед нею).

    Фінальний аудит 2026-11-09 (D6): раніше повертався перший кодекс за порядком списку шаблонів, тож у
    «ст. 1046, 1049 ЦК України, ст. 263-265 ЦПК України» статті ЦК отримували код ЦПК."""
    w = window.casefold()
    best = None
    for rank, (code, rx) in enumerate(_CODE_RES):
        hits = list(rx.finditer(w))
        if not hits:
            continue
        pos = hits[-1].start() if last else hits[0].start()
        key = (-pos if last else pos, rank)
        if best is None or key < best[0]:
            best = (key, code)
    return best[1] if best else ''


_MORE_NUM_RE = re.compile(r'\d{1,4}(?:\s*[-‐‑–]\s*\d{1,4}(?!\d))?')
_ART_MARK_RE = re.compile(r"(?<![^\W_])(?:ст\s*\.|ст\s+(?=\d)|стат(?:тя|ті|тею|тей|тю|ья|ьи|ье|ью|ьей|ьёй))", re.I | re.U)


def _numbers_of(item: str) -> list[str]:
    """«40-1» → підстаття; «263-265» (друге число ≥ 3 цифр і більше за перше) → діапазон статей 263, 264, 265."""
    item = re.sub(r'\s*[‐‑–-]\s*', '-', item.strip())
    m = re.fullmatch(r'(\d{1,4})-(\d{3,4})', item)
    if m and int(m.group(2)) > int(m.group(1)):
        a, b = int(m.group(1)), int(m.group(2))
        return [str(x) for x in range(a, b + 1)] if b - a <= 30 else [str(a), str(b)]
    return [item]


def _part_in(window: str) -> str:
    m = _PART_RE.search(window)
    if m:
        return m.group(1)
    m = _PART_WORD_RE.search(window) or _PART_WORD2_RE.search(window)
    if m:
        key = fold_word(m.group(1))
        for k, v in _ORD.items():
            if key.startswith(fold_word(k)):
                return str(v)
    return ''



_ABBR_BEFORE_DOT = frozenset('ч п пп ст стст р рр с м вул ім грн абз'.split())


def _is_real_boundary(text: str, idx: int) -> bool:
    """text[idx] — крапка/;/!/? ; чи це справжня межа речення (а не «ч.», «ст.», цифра)?"""
    if text[idx] != '.':
        return True
    m = re.search(r'([^\W_]+)$', text[max(0, idx - 8):idx])
    word = m.group(1).casefold() if m else ''
    return not (word in _ABBR_BEFORE_DOT or word.isdigit() or len(word) == 1)


def _local_before(before: str) -> str:
    cut = 0
    for m in re.finditer(r'[.;!?](?=\s)', before):
        if _is_real_boundary(before, m.start()):
            cut = m.end()
    return before[cut:]


def _local_after(after: str) -> str:
    for m in re.finditer(r'[.;!?](?=\s|$)', after):
        if _is_real_boundary(after, m.start()):
            return after[:m.start()]
    return after


def extract_norms(text: str) -> list[NormRef]:
    """Усі явні посилання на норми. Для переліку «ст. 130, 124 КУпАП» повертає по запису на статтю."""
    text = clean_text(text)
    found: list[NormRef] = []
    for m in _ART_RE.finditer(text):
        first = re.sub(r'\s*[‐‑–-]\s*', '-', m.group(1).strip())
        numbers = [first]
        if m.group('rng'):
            numbers = _numbers_of(first + m.group('rng'))
        more = m.group('more') or ''
        if more:
            for x in _MORE_NUM_RE.findall(more):
                numbers += _numbers_of(x)
        before = text[max(0, m.start() - 60):m.start()]
        after = text[m.end():m.end() + 70]
        # частина/пункт: ближче до статті (до або після), але не за межею іншого речення
        before_local = _local_before(before)
        # D6: «ч. 1 ст. 130 КУпАП та ст. 40-1» — частина попередньої статті не переноситься на наступну
        prev = list(_ART_RE.finditer(before_local))
        if prev:
            before_local = before_local[prev[-1].end():]
        after_local = _local_after(after)
        part = _part_in(before_local[-40:]) or _part_in(after_local[:30])
        point = ''
        pm = _POINT_RE.search(before_local[-30:]) or None
        if pm:
            point = pm.group(1)
        # D6: спершу кодекс до наступного посилання на статтю («ст. 16 ЦК України та ст. 4 ЦПК»), далі — найближчий
        nxt = _ART_MARK_RE.search(after_local)
        own = after_local[:nxt.start()] if nxt else after_local
        code = _code_in(own) or _code_in(after_local) or _code_in(before_local[-60:], last=True)
        if not code:
            # «КУпАП» іноді стоїть далі в тому ж реченні: «ст. 130 ч. 1 КУпАП»
            code = _code_in(text[m.end():m.end() + 140].split('.')[0]) if re.search(r'\bч\b', after_local) else ''
        for num in numbers:
            found.append(NormRef(code=code, article=num, part=part if num == first else '', point=point,
                                 explicit=True, start=m.start(), end=m.end(), text=m.group(0).strip()))
    return found


def choose_primary_norm(norms: list[NormRef]) -> NormRef | None:
    """Основна норма рішення: перша матеріальна, найчастіша; процесуальні — лише якщо інших немає."""
    if not norms:
        return None
    ranked: dict[tuple[str, str, str], list] = {}
    for pos, n in enumerate(norms):
        entry = ranked.setdefault(n.key, [0, pos, n])
        entry[0] += 1
    kind_rank = {'substantive': 0, 'general': 1, 'unknown': 2, 'procedural': 3}
    best = min(ranked.values(), key=lambda e: (kind_rank.get(norm_kind(e[2].code, e[2].article), 2), -e[0], e[1]))
    return best[2]


def parse_case_number(text: str) -> list[str]:
    """Номери справ ЄДРСР: 754/1234/23, 3/754/12/24, 910/1234/22, 2-1234/2011, 33-123/2020."""
    text = clean_text(text)
    out = []
    for m in re.finditer(r'(?<![\d/])(\d{1,3}(?:-\d{1,4})?(?:/\d{1,7}){1,3}(?:-[а-яa-z]{1,3})?)(?![\d/])', text, re.I):
        out.append(normalize_case_number(m.group(1)))
    return list(dict.fromkeys(out))


def normalize_case_number(value: str) -> str:
    value = clean_text(value or '').casefold()
    value = re.sub(r'[№#]|\bсправа\b|\bn\b|\bno\b', ' ', value)
    value = value.replace('\\', '/').replace('–', '-').replace('‑', '-')
    value = re.sub(r'\s+', '', value)
    return value.strip('.,;:')


def article_matches(record_article: str, wanted_article: str) -> bool:
    """Структурований збіг норми: 130 ≠ 130-1 ≠ 1130; ст. 130 КК ≠ ст. 130 КУпАП; ч. 1 ≠ ч. 2.

    Невідомий кодекс або частина в одному з рядків не вважається розбіжністю (але й не «точним» збігом —
    рівень визначеності повертає :func:`match_norm`).
    """
    return match_norm(parse_norm(record_article), parse_norm(wanted_article)).ok


def part_compat(record_part: str, wanted_part: str) -> str:
    """'same' | 'unknown' | 'different'."""
    a, b = str(record_part or '').strip(), str(wanted_part or '').strip()
    if not a or not b:
        return 'unknown'
    return 'same' if a == b else 'different'


# ───────────────────────────── v20.2: структурована норма для фільтрів і пошуку ─────────────────────────────
_EDITION_RE = re.compile(r'редакц\w*\s*(?:від|от|станом\s+на|на)?\s*([0-3]?\d[./-][01]?\d[./-](?:19|20)\d\d|(?:19|20)\d\d-[01]\d-[0-3]\d)', re.I)
_BARE_NUM_RE = re.compile(r'(?<![\d/.])(\d{1,4}(?:\s*[-‐‑—–]\s*\d{1,2})?)(?![\d/])')

CODE_ALIASES_UK = {
    'КУпАП': 'КУпАП (адмінправопорушення)', 'КК': 'КК (кримінальний)', 'КПК': 'КПК', 'ЦК': 'ЦК (цивільний)',
    'ЦПК': 'ЦПК', 'ГПК': 'ГПК', 'КАС': 'КАС', 'СК': 'СК (сімейний)', 'КЗпП': 'КЗпП (трудовий)',
}


@dataclass
class NormSpec:
    """Структуроване представлення норми для фільтрів: кодекс, стаття, частина, пункт, редакція.

    Порожнє поле = «не вказано / невідомо», а НЕ «будь-яке значення збігається точно».
    """
    code: str = ''
    article: str = ''
    part: str = ''
    paragraph: str = ''
    edition_date: str = ''
    code_explicit: bool = True      # False — кодекс визначено автоматично (за текстом), не названо явно
    source: str = ''

    @property
    def empty(self) -> bool:
        return not (self.article or self.code)

    def label(self) -> str:
        if not self.article and not self.code:
            return ''
        bits = []
        if self.paragraph:
            bits.append(f'п. {self.paragraph}')
        if self.part:
            bits.append(f'ч. {self.part}')
        if self.article:
            bits.append(f'ст. {self.article}')
        if self.code:
            bits.append(self.code)
        out = ' '.join(bits)
        if self.edition_date:
            out += f' (ред. на {self.edition_date})'
        return out

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class NormMatch:
    ok: bool
    level: str          # exact | article_only_query | code_unknown | part_unknown | mismatch_code | mismatch_part | mismatch_article | no_filter | case_norm_unknown
    reason: str

    @property
    def certain(self) -> bool:
        return self.ok and self.level in ('exact', 'no_filter')


def code_from_text(text: str) -> str:
    """Кодекс, названий у рядку (КУпАП / КК / ЦК …), або ''."""
    return _code_in(clean_text(text or ''))


def parse_norm(value, *, code: str = '', part: str = '') -> NormSpec:
    """Розбір довільного запису норми (uk/ru): «130», «ст. 130 КУпАП», «ч. 1 ст. 130», «частина перша статті 130»,
    «286-1», «часть первая статьи 130 КоАП», «ч.2 ст.286-1 ККУ». Додаткові поля code/part мають пріоритет.
    Нічого не вигадує: якщо кодекс не названо, ``code`` лишається порожнім.
    """
    if isinstance(value, NormSpec):
        spec = NormSpec(**value.to_dict())
    elif isinstance(value, dict):
        spec = NormSpec(code=str(value.get('code') or ''), article=normalize_article(str(value.get('article') or '')),
                        part=str(value.get('part') or ''), paragraph=str(value.get('point') or value.get('paragraph') or ''),
                        code_explicit=bool(value.get('explicit', True)))
    else:
        text = clean_text(str(value or '')).strip()
        spec = NormSpec(source=text)
        if text:
            found = extract_norms(text)
            if found:
                n = found[0]
                spec.code, spec.article, spec.part, spec.paragraph = n.code, n.article, n.part, n.point
            else:
                spec.article = normalize_article(text) if _BARE_NUM_RE.search(_PART_RE.sub(' ', text)) else ''
                spec.part = _part_in(text)
                if spec.article and spec.part == spec.article:
                    spec.part = ''
                spec.code = _code_in(text)
            if not spec.code:
                spec.code = _code_in(text)
            m = _EDITION_RE.search(text)
            if m:
                from .dates import parse_date
                d = parse_date(m.group(1))
                spec.edition_date = d.isoformat() if d else ''
    if code:
        c = canonical_code(code)
        if c:
            spec.code = c
    if part and re.fullmatch(r'\s*\d{1,2}\s*', str(part)):
        spec.part = str(part).strip()
    spec.part = spec.part if re.fullmatch(r'\d{1,2}', spec.part or '') else ''
    return spec


def canonical_code(value: str) -> str:
    """'купап' / 'КоАП' / 'кку' / 'КК України' -> канонічна назва кодексу або ''."""
    value = str(value or '').strip()
    if not value:
        return ''
    for c in CODE_NAMES:
        if value.casefold() == c.casefold():
            return c
    return _code_in(value)


def match_norm(case: NormSpec | dict | str | None, wanted: NormSpec | dict | str | None) -> NormMatch:
    """Чи відповідає норма справи шуканій. Різні відомі кодекси / частини — ніколи не збіг.

    Невідоме (кодекс чи частина) включається з позначкою рівня визначеності, а не видається за точний збіг.
    """
    w = wanted if isinstance(wanted, NormSpec) else parse_norm(wanted or '')
    if w.empty:
        return NormMatch(True, 'no_filter', '')
    c = case if isinstance(case, NormSpec) else parse_norm(case or '')
    if not c.article:
        return NormMatch(False, 'case_norm_unknown', 'норму справи не визначено')
    if w.article and c.article != w.article:
        return NormMatch(False, 'mismatch_article', f'інша стаття (ст. {c.article})')
    if w.code and c.code and w.code != c.code:
        return NormMatch(False, 'mismatch_code', f'інший кодекс ({c.code})')
    if w.part and c.part and w.part != c.part:
        return NormMatch(False, 'mismatch_part', f'інша частина (ч. {c.part})')
    unsure = []
    if w.code and not c.code:
        unsure.append(('code_unknown', 'кодекс у рішенні не визначено'))
    if w.part and not c.part:
        unsure.append(('part_unknown', 'частину в рішенні не визначено'))
    if unsure:
        return NormMatch(True, unsure[0][0], f'ст. {c.article} {c.code}'.strip() + ': ' + '; '.join(x[1] for x in unsure) + ' — перевірте')
    if not w.code and c.code:
        return NormMatch(True, 'article_only_query', f'{c.label()} — кодекс у запиті не вказано')
    if c.code and not c.code_explicit:
        return NormMatch(True, 'exact', c.label() + ' (кодекс визначено автоматично за текстом)')
    return NormMatch(True, 'exact', c.label())


NORM_LEVEL_UK = {
    'exact': 'точний збіг норми', 'no_filter': '', 'article_only_query': 'кодекс не вказано в запиті',
    'code_unknown': 'кодекс справи невідомий', 'part_unknown': 'частина справи невідома',
    'case_norm_unknown': 'норму справи не визначено', 'mismatch_code': 'інший кодекс', 'mismatch_part': 'інша частина',
    'mismatch_article': 'інша стаття',
}
