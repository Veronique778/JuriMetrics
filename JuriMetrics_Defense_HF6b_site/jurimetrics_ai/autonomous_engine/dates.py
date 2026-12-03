"""Дати та часові обмеження (uk/ru/en) — без зовнішніх бібліотек.

extract_dates(text)      — усі дати в тексті (12.03.2023, 2023-03-12, «12 березня 2023 року»)
extract_period(text)     — часове обмеження запиту («за 2023 рік», «з 2021 по 2023», «за останні 3 роки», «після 2022»)
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

from .text import clean_text

_MONTHS = [
    (('січ', 'янв', 'jan'), 1), (('лют', 'фев', 'feb'), 2), (('берез', 'март', 'мар', 'mar'), 3),
    (('квіт', 'апр', 'apr'), 4), (('трав', 'мая', 'май', 'may'), 5), (('черв', 'июн', 'jun'), 6),
    (('лип', 'июл', 'jul'), 7), (('серп', 'авг', 'aug'), 8), (('верес', 'сент', 'sep'), 9),
    (('жовт', 'окт', 'oct'), 10), (('листоп', 'нояб', 'nov'), 11), (('груд', 'дек', 'dec'), 12),
]


def month_from_word(word: str) -> int | None:
    w = word.casefold()
    for prefixes, num in _MONTHS:
        for p in prefixes:
            if w.startswith(p):
                if p == 'мар' and not w.startswith('март'):
                    continue
                return num
    return None


@dataclass
class DateRef:
    value: date
    start: int
    end: int
    text: str

    def iso(self) -> str:
        return self.value.isoformat()


@dataclass
class Period:
    date_from: date | None
    date_to: date | None
    text: str
    kind: str = 'explicit'   # explicit | relative

    def contains(self, d: date | None) -> bool:
        if d is None:
            return False
        if self.date_from and d < self.date_from:
            return False
        if self.date_to and d > self.date_to:
            return False
        return True

    def label(self) -> str:
        a = self.date_from.strftime('%d.%m.%Y') if self.date_from else '…'
        b = self.date_to.strftime('%d.%m.%Y') if self.date_to else '…'
        return f'{a} – {b}'

    def to_dict(self) -> dict:
        return {'from': self.date_from.isoformat() if self.date_from else None,
                'to': self.date_to.isoformat() if self.date_to else None, 'text': self.text, 'kind': self.kind}


_NUM_DATE = re.compile(r'(?<![\d/.\-])(\d{1,2})[./](\d{1,2})[./](\d{4}|\d{2})(?![\d/])')
_ISO_DATE = re.compile(r'(?<![\d/])(\d{4})-(\d{2})-(\d{2})(?![\d/])')
_WORD_DATE = re.compile(r"(?<!\d)(\d{1,2})\s+([^\W\d_]{3,12})\s+(\d{4})(?!\d)")


def _mk(y: int, m: int, d: int) -> date | None:
    if y < 100:
        y += 2000 if y < 50 else 1900
    if not (1950 <= y <= 2100):
        return None
    try:
        return date(y, m, d)
    except ValueError:
        return None


def extract_dates(text: str, limit: int = 400) -> list[DateRef]:
    text = clean_text(text)
    out: list[DateRef] = []
    taken: list[tuple[int, int]] = []

    def add(dv, m):
        if dv and not any(a <= m.start() < b for a, b in taken):
            out.append(DateRef(dv, m.start(), m.end(), m.group(0)))
            taken.append((m.start(), m.end()))

    for m in _ISO_DATE.finditer(text):
        add(_mk(int(m.group(1)), int(m.group(2)), int(m.group(3))), m)
    for m in _NUM_DATE.finditer(text):
        add(_mk(int(m.group(3)), int(m.group(2)), int(m.group(1))), m)
    for m in _WORD_DATE.finditer(text):
        mon = month_from_word(m.group(2))
        if mon:
            add(_mk(int(m.group(3)), mon, int(m.group(1))), m)
        if len(out) >= limit:
            break
    out.sort(key=lambda r: r.start)
    return out


def parse_date(value) -> date | None:
    """Дата з рядка будь-якого поширеного формату (для полів записів)."""
    if isinstance(value, date):
        return value
    if not value:
        return None
    s = str(value).strip()
    m = re.match(r'^(\d{4})-(\d{2})-(\d{2})', s)
    if m:
        return _mk(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    found = extract_dates(s, limit=1)
    if found:
        return found[0].value
    m = re.match(r'^(\d{4})$', s)
    if m:
        return _mk(int(m.group(1)), 1, 1)
    return None


# --- періоди в запиті ------------------------------------------------------------
_Y = r'(19[5-9]\d|20[0-9]\d)'
_YR_WORD = r"(?:\s*(?:р\.|рр\.?|рік|року|роках|роки|році|год[ау]?|годах|г\.|year|years))?"
_RANGE_RE = re.compile(
    r"(?:\b(?:з|із|від|с|from|between|у|в|за)\s*)?" + _Y + _YR_WORD + r"\s*(?:по|до|[-–—]|and|to|till|until|і)\s*" + _Y + _YR_WORD,
    re.I)
_AFTER_RE = re.compile(r"\b(?:після|починаючи\s+з|починаючи\s+із|з|із|после|начиная\s+с|since|after|from)\s+" + _Y + _YR_WORD, re.I)
_BEFORE_RE = re.compile(r"\b(?:до|раніше|перед|before|prior\s+to|ранее)\s+" + _Y + _YR_WORD, re.I)
_SINGLE_RE = re.compile(r"\b(?:за|у|в|in|during|протягом|впродовж)\s+" + _Y + r"(?:\s*(?:р\.|рік|році|року|году|год|year))", re.I)
_YEAR_ANY_RE = re.compile(r"(?<!\d)" + _Y + r"\s*(?:р\.|року|рік|году|год)(?!\w)", re.I)
_SINGLE_BARE_RE = re.compile(r"\b(?:рішення|справи|практика|постанови|вироки|decisions|cases|решения|дела)\s+(?:за\s+|у\s+|в\s+)?" + _Y + r"(?!\d)", re.I)
_LAST_RE = re.compile(
    r"(?:за|протягом|впродовж|за\s+період|for|in|за\s+последние|за\s+последний)\s+(?:останні|останній|останніх|последние|последний|the\s+last|last|past)\s*"
    r"(\d{1,2}|два|дві|три|чотири|п'ять|пять|шість|десять|two|three|five|ten)?\s*"
    r"(рок\w*|рік|рр|років|лет|год\w*|years?|місяц\w*|месяц\w*|months?)", re.I)
_DATE_RANGE_RE = re.compile(
    r"(?:з|із|від|с|from)\s+(\d{1,2}[./]\d{1,2}[./]\d{2,4})\s*(?:по|до|[-–—]|to|till)\s*(\d{1,2}[./]\d{1,2}[./]\d{2,4})", re.I)
_WORDNUM = {'два': 2, 'дві': 2, 'три': 3, 'чотири': 4, "п'ять": 5, 'пять': 5, 'шість': 6, 'десять': 10,
            'two': 2, 'three': 3, 'five': 5, 'ten': 10}


def _shift_years(d: date, years: int) -> date:
    try:
        return d.replace(year=d.year - years)
    except ValueError:
        return d.replace(year=d.year - years, day=28)


def _shift_months(d: date, months: int) -> date:
    y, m = d.year, d.month - months
    while m <= 0:
        m += 12
        y -= 1
    return date(y, m, min(d.day, 28))


def extract_period(text: str, *, today: date | None = None) -> Period | None:
    """Часове обмеження в запиті. Повертає None, якщо обмеження немає."""
    text = clean_text(text)
    today = today or date.today()
    m = _DATE_RANGE_RE.search(text)
    if m:
        a, b = parse_date(m.group(1)), parse_date(m.group(2))
        if a and b:
            return Period(min(a, b), max(a, b), m.group(0).strip())
    m = _LAST_RE.search(text)
    if m:
        raw_n = (m.group(1) or '1').casefold()
        n = int(raw_n) if raw_n.isdigit() else _WORDNUM.get(raw_n, 1)
        unit = m.group(2).casefold()
        if unit.startswith(('міс', 'мес', 'mon')):
            return Period(_shift_months(today, n), today, m.group(0).strip(), 'relative')
        return Period(_shift_years(today, n), today, m.group(0).strip(), 'relative')
    m = _RANGE_RE.search(text)
    if m:
        y1, y2 = sorted((int(m.group(1)), int(m.group(2))))
        if y2 - y1 <= 60:
            return Period(date(y1, 1, 1), date(y2, 12, 31), m.group(0).strip())
    m = _AFTER_RE.search(text)
    if m:
        y = int(m.group(1))
        start = date(y + 1, 1, 1) if m.group(0).casefold().startswith(('після', 'после', 'after')) else date(y, 1, 1)
        return Period(start, None, m.group(0).strip())
    m = _BEFORE_RE.search(text)
    if m:
        return Period(None, date(int(m.group(1)) - 1, 12, 31), m.group(0).strip())
    m = _SINGLE_RE.search(text) or _SINGLE_BARE_RE.search(text) or _YEAR_ANY_RE.search(text)
    if m:
        y = int(m.group(1))
        return Period(date(y, 1, 1), date(y, 12, 31), m.group(0).strip())
    return None
