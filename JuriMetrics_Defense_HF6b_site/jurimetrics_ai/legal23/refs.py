"""JuriMetrics 23.0 — універсальний парсер посилань на норми права.

Розпізнає посилання на будь-яку статтю будь-якого акта без правил під окремі статті:
  «ч. 1 ст. 130 КУпАП», «стаття 130 Кодексу України про адміністративні правопорушення», «ч. 3 ст. 190 КК України»,
  «п. 2 ч. 1 ст. 255 ЦПК України», «статті 77–79 КАС України», «ст. 41 Конституції України», «ст.ст. 283, 284 КУпАП»,
  «130 ч.1 КУпАП», «частиною першою статті 286 КК», «ст. 173² КУпАП», «статтею 38 цього Кодексу», «ст. 2 Закону України
  «Про Національну поліцію»».

Акт визначається (1) за скороченням із довідника скорочень кодексів, (2) за назвою акта, що йде після номера статті —
порівнянням послідовності основ слів із назвами актів у нормативній базі (будь-який закон, що є в базі), (3) за
контекстом документа («цього Кодексу»). Невідомий акт не «вгадується»: посилання зберігається з resolution='unknown_act'.
Номери справ (123/456/24), дати та суми не плутаються з номерами статей: стаття вимагає слова «ст./стаття/статті».
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from jurimetrics_ai.autonomous_engine.text import fold_word, stem

ORDINALS = {'перш': 1, 'друг': 2, 'трет': 3, 'четверт': 4, "п'ят": 5, 'пят': 5, 'шост': 6, "сьом": 7, 'восьм': 8, "дев'ят": 9,
            'девят': 9, 'десят': 10, 'одинадцят': 11, 'дванадцят': 12, 'тринадцят': 13, 'чотирнадцят': 14, "п'ятнадцят": 15,
            'пятнадцят': 15, 'шістнадцят': 16, 'сімнадцят': 17, 'вісімнадцят': 18, "дев'ятнадцят": 19, 'двадцят': 20}
SUP = str.maketrans({'¹': '1', '²': '2', '³': '3', '⁴': '4', '⁵': '5', '⁶': '6', '⁷': '7', '⁸': '8', '⁹': '9', '⁰': '0'})
_NUM = r"(?:\d{1,4}(?:[¹²³⁴⁵⁶⁷⁸⁹⁰]{1,3}|\s?[-–]\s?\d{1,3}(?:[-–]\d{1,2}(?![\d/]))?(?!\s?[-–]?\s?\d{2,}\b(?!\s*(?:КК|КУпАП))))?)"
_ORD = r"(?:перш\w*|друг\w*|трет\w*|четверт\w*|п[''ʼ]?ят\w*|шост\w*|сьом\w*|восьм\w*|дев[''ʼ]?ят\w*|десят\w*|одинадцят\w*|" \
       r"дванадцят\w*|тринадцят\w*|чотирнадцят\w*|п[''ʼ]?ятнадцят\w*|шістнадцят\w*|сімнадцят\w*|вісімнадцят\w*|двадцят\w*)"
_PART = rf"(?:ч\.?\s*ч?\.?|частин\w*)\s*(?P<parts>(?:{_NUM}|{_ORD})(?:\s*(?:,|і|та|й|–|-)\s*(?:{_NUM}|{_ORD}))*)"
_POINT = rf"(?:п\.?\s*п?\.?|пункт\w*)\s*(?P<points>\d{{1,3}}(?:[¹²³]|-\d{{1,2}})?(?:\s*(?:,|і|та)\s*\d{{1,3}})*)"
_SUBP = r"(?:пп\.?|підпункт\w*)\s*[«\"]?(?P<subp>[а-яієїґ]|\d{1,3})[»\"]?"
_ART = rf"(?:ст\.\s*ст\.|ст\.?ст\.?|ст\.|ст\s|статей|стат(?:тя|ті|тю|тею|тям|тях|тями))\s*(?P<arts>{_NUM}(?:\s*(?:,|і|та|й|–|—|-|по)\s*{_NUM})*)"
REF_RE = re.compile(rf"(?:(?:{_SUBP})\s*)?(?:(?:{_POINT})\s*)?(?:(?:{_PART})\s*)?{_ART}"
                    rf"(?:\s*(?:{_PART.replace('parts', 'parts2')}))?", re.I | re.U)
# «130 ч.1 КУпАП» (номер перед частиною, без «ст.») — лише якщо далі відразу скорочення кодексу
REF_BARE = re.compile(rf"(?<![\w/.])(?P<arts>\d{{1,4}}(?:-\d{{1,3}})?)\s*(?:ч\.?|частин\w*)\s*(?P<parts>\d{{1,2}})\s+(?=[А-ЯІЇЄҐA-Z][А-Яа-яІіЇїЄєҐґ]{{1,5}}\b)", re.U)
_CONTEXT = re.compile(r"^\s*(?:цього|даного|зазначеного|вказаного|цим|цією|цієї)\s+(?:кодекс\w*|закон\w*|акт\w*)", re.I)
_LAW_TITLE = re.compile(r"^\s*(?:Закон\w*\s+(?:України|УРСР)\s*)[«\"„“]([^»\"”“]{3,200})[»\"”“]", re.I)
_LAW_OF = re.compile(r"^\s*(?:Закон\w*\s+(?:України|УРСР))\b", re.I)


@dataclass
class Ref:
    act_key: str            # nreg акта або '' (невідомий)
    article: str            # канонічний номер «173-2»
    part: str = ''
    point: str = ''
    subpoint: str = ''
    act_label: str = ''
    resolution: str = 'resolved'        # resolved | context | unknown_act | unregistered_act
    raw: str = ''
    start: int = 0
    end: int = 0
    raw_act: str = ''

    @property
    def label(self) -> str:
        bits = []
        if self.subpoint:
            bits.append(f'пп. «{self.subpoint}»')
        if self.point:
            bits.append(f'п. {self.point}')
        if self.part:
            bits.append(f'ч. {self.part}')
        bits.append(f'ст. {self.article}')
        if self.act_label:
            bits.append(self.act_label)
        return ' '.join(bits)

    def key(self) -> tuple:
        return (self.act_key, self.article, self.part, self.point, self.subpoint)


def _canon_article(tok: str) -> str:
    t = tok.strip().translate(str.maketrans({'–': '-', '—': '-'}))
    m = re.match(r'^(\d+)([¹²³⁴⁵⁶⁷⁸⁹⁰]+)$', t)
    if m:
        return f'{m.group(1)}-{m.group(2).translate(SUP)}'
    return re.sub(r'\s*-\s*', '-', t)


def _ordinal(tok: str) -> str:
    t = tok.strip().lower().replace('’', "'").replace('ʼ', "'")
    if t.isdigit():
        return t
    for k, v in ORDINALS.items():
        if t.startswith(k):
            return str(v)
    return t


def _split_numbers(s: str, *, ordinal=False, allow_ranges=True) -> list[str]:
    out = []
    s = s.replace('—', '–')
    for chunk in re.split(r'\s*(?:,|\bі\b|\bта\b|\bй\b)\s*', s):
        chunk = chunk.strip()
        if not chunk:
            continue
        m = re.match(r'^(\d{1,4})\s*(?:–|по|-)\s*(\d{1,4})$', chunk)
        if allow_ranges and m and ('–' in chunk or 'по' in chunk or int(m.group(2)) - int(m.group(1)) > 9 or
                                   len(m.group(2)) >= len(m.group(1))):
            a, b = int(m.group(1)), int(m.group(2))
            if 0 < b - a <= 30:                      # «статті 77–79»: діапазон; «173-2» (індекс) обробляє _NUM
                out += [str(x) for x in range(a, b + 1)]
                continue
        out.append(_ordinal(chunk) if ordinal else _canon_article(chunk))
    return out


class ReferenceParser:
    def __init__(self, abbreviations: dict[str, str], titles: dict[str, tuple[str, list[str]]]):
        """abbreviations: скорочення → nreg; titles: nreg → (назва, основи слів назви)."""
        self.abbr = {self._fold(k): v for k, v in abbreviations.items()}
        self.titles = titles
        # індекс за першою основою назви для швидкого пошуку
        self.by_first: dict[str, list[str]] = {}
        for nreg, (_t, st) in titles.items():
            if st:
                self.by_first.setdefault(st[0], []).append(nreg)
        self.short = {}

    @staticmethod
    def _fold(s: str) -> str:
        return re.sub(r'\s+', ' ', s.strip().replace('.', '')).casefold()

    @classmethod
    def from_db(cls, db=None):
        from .lawbase import CODE_ABBREVIATIONS, REGISTRY_TITLES
        abbr = {}
        for nreg, (short, alts) in CODE_ABBREVIATIONS.items():
            for a in [short] + alts:
                if '(' not in a:
                    abbr[a] = nreg
        titles = {n: (t, cls._title_stems(t)) for n, t in REGISTRY_TITLES.items()}
        if db is not None:
            try:
                for r in db.rows("SELECT nreg, title FROM legal_acts WHERE kind IN ('code','constitution','law')"):
                    titles[r['nreg']] = (r['title'], cls._title_stems(r['title']))
            except Exception:  # noqa: BLE001 — база без нормативних таблиць
                pass
        p = cls(abbr, titles)
        p.short = {n: s for n, (s, _a) in CODE_ABBREVIATIONS.items()}
        return p

    @staticmethod
    def _title_stems(title: str) -> list[str]:
        words = re.findall(r"[А-Яа-яІіЇїЄєҐґA-Za-z'’ʼ-]+", title or '')
        return [stem(fold_word(w)) for w in words if len(w) > 1 or w.isupper()]

    def _resolve_act(self, tail: str, context_act: str | None) -> tuple[str, str, str, str]:
        """Що стоїть ПІСЛЯ номера статті: скорочення, назва кодексу / закону, «цього Кодексу». → (nreg, підпис, тип, сирий)."""
        t = tail[:260]
        m = _CONTEXT.match(t)
        if m:
            if context_act:
                return context_act, self.short.get(context_act, ''), 'context', m.group(0).strip()
            return '', '', 'unknown_act', m.group(0).strip()
        m = re.match(r"^\s*([A-ZА-ЯІЇЄҐ][A-Za-zА-Яа-яІіЇїЄєҐґ'’ʼ]{1,20})(?:\s+(України|УРСР|РФ))?(?![A-Za-zА-Яа-яІіЇїЄєҐґ])", t)
        if m:
            cand = [m.group(0)] + [m.group(1)]
            for c in cand:
                k = self._fold(c)
                if k in self.abbr:
                    n = self.abbr[k]
                    return n, self.short.get(n, m.group(1)), 'resolved', m.group(0).strip()
        # назва акта: порівнюємо основи слів, що йдуть далі, з назвами актів
        lt = _LAW_TITLE.match(t)
        if lt:
            st = self._title_stems('Про ' + lt.group(1).split('Про', 1)[-1] if not lt.group(1).lower().startswith('про') else lt.group(1))
            best = self._match_title(st, exact_len=True)
            if best:
                return best, self.titles[best][0], 'resolved', lt.group(0).strip()
            return '', 'Закон України «' + lt.group(1).strip() + '»', 'unregistered_act', lt.group(0).strip()
        words = re.findall(r"[А-Яа-яІіЇїЄєҐґA-Za-z'’ʼ-]+", t)[:14]
        st = [stem(fold_word(w)) for w in words]
        best = self._match_title(st)
        if best:
            n = len(self.titles[best][1])
            raw = ' '.join(words[:n])
            return best, self.short.get(best) or self.titles[best][0], 'resolved', raw
        if _LAW_OF.match(t):
            return '', 'закон (назву не розпізнано)', 'unregistered_act', t[:60].strip()
        return '', '', 'unknown_act', ''

    def _match_title(self, st: list[str], exact_len: bool = False) -> str:
        best, best_len = '', 0
        if not st:
            return ''
        for nreg in self.by_first.get(st[0], []):
            tst = self.titles[nreg][1]
            if len(tst) <= len(st) and st[:len(tst)] == tst and len(tst) > best_len and (not exact_len or len(tst) == len(st)):
                best, best_len = nreg, len(tst)
        if best:
            return best
        # «Кримінального кодексу» без «України» тощо: допускаємо пропуск останньої основи «україн»
        for nreg, (_t, tst) in self.titles.items():
            core = [x for x in tst if x not in ('україн', 'урср')]
            if len(core) >= 2 and st[:len(core)] == core and len(core) > best_len:
                best, best_len = nreg, len(core)
        return best

    def parse(self, text: str, *, context_act: str | None = None) -> list[Ref]:
        out: list[Ref] = []
        taken = []
        for m in REF_RE.finditer(text or ''):
            if any(a <= m.start() < b for a, b in taken):
                continue
            arts = _split_numbers(m.group('arts'))
            parts = _split_numbers(m.group('parts') or m.group('parts2') or '', ordinal=True, allow_ranges=True)
            points = _split_numbers(m.group('points') or '', allow_ranges=False)
            subp = (m.group('subp') or '').strip()
            tail = text[m.end():]
            act, label, res, raw_act = self._resolve_act(tail, context_act)
            end = m.end() + (len(tail) - len(tail.lstrip()) + len(raw_act) if raw_act else 0)
            if res == 'unknown_act' and not context_act and not raw_act:
                res = 'unknown_act'
            for i, a in enumerate(arts):
                # частина/пункт стосуються першої статті, якщо статей декілька («ч. 1 ст. 130, ст. 266 КУпАП»)
                ps = parts if i == 0 else ['']
                for prt in ps or ['']:
                    for pt in (points if i == 0 else ['']) or ['']:
                        out.append(Ref(act_key=act, article=a, part=prt, point=pt, subpoint=subp if i == 0 else '',
                                       act_label=label, resolution=res, raw=text[m.start():end], start=m.start(), end=end,
                                       raw_act=raw_act))
            taken.append((m.start(), end))
        for m in REF_BARE.finditer(text or ''):
            if any(a <= m.start() < b for a, b in taken):
                continue
            tail = text[m.end():]
            act, label, res, raw_act = self._resolve_act(tail, context_act)
            if res != 'resolved':
                continue
            out.append(Ref(act_key=act, article=_canon_article(m.group('arts')), part=m.group('parts'), act_label=label,
                           resolution=res, raw=text[m.start():m.end() + len(raw_act) + 1], start=m.start(), end=m.end()))
        # «у застосуванні до одного й того самого акта» — посилання без акта, що йдуть списком перед посиланням з актом
        for i, r in enumerate(out):
            if r.resolution == 'unknown_act' and not r.raw_act:
                for nxt in out[i + 1:i + 6]:
                    if nxt.resolution in ('resolved', 'context') and nxt.start - r.end < 40 and re.fullmatch(r'[\s,;]*(?:та|і|й)?[\s,;]*',
                                                                                                           text[r.end:nxt.start] or ' '):
                        r.act_key, r.act_label, r.resolution = nxt.act_key, nxt.act_label, nxt.resolution
                        break
        seen, uniq = set(), []
        for r in sorted(out, key=lambda x: x.start):
            k = (r.key(), r.start)
            if k not in seen:
                seen.add(k)
                uniq.append(r)
        return uniq

    def primary(self, refs: list[Ref], dispositive_start: int | None = None) -> Ref | None:
        """Основна норма: найчастіша стаття матеріального закону; посилання в резолютивній частині мають пріоритет."""
        from collections import Counter
        proc = {'4651-17', '1618-15', '1798-12', '2747-15'}
        cand = [r for r in refs if r.act_key and r.act_key not in proc]
        if not cand:
            return None
        if dispositive_start is not None:
            disp = [r for r in cand if r.start >= dispositive_start]
            if disp:
                cand = disp
        cnt = Counter((r.act_key, r.article) for r in cand)
        (act, art), _n = cnt.most_common(1)[0]
        with_part = [r for r in cand if (r.act_key, r.article) == (act, art) and r.part]
        return with_part[0] if with_part else next(r for r in cand if (r.act_key, r.article) == (act, art))


_DEFAULT: ReferenceParser | None = None


def default_parser() -> ReferenceParser:
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = ReferenceParser.from_db(None)
    return _DEFAULT


def parse(text: str, *, context_act: str | None = None, db=None) -> list[Ref]:
    p = ReferenceParser.from_db(db) if db is not None else default_parser()
    return p.parse(text, context_act=context_act)
