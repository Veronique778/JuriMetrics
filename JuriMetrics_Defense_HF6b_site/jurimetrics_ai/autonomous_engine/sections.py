"""Розбиття тексту судового рішення на частини та ролі речень.

Частини: header (вступ), facts (встановив / обставини), positions (позиції сторін), reasoning (мотиви),
dispositive (резолютивна). Ролі речень: fact | party | law | outcome | court | procedural.
Резолютивна частина і речення-результати НЕ потрапляють у канал «факти» — так результат справи не
впливає на оцінку фактичної схожості.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .text import clean_text, split_sentences
from .norms import parse_case_number


def _spaced(word: str) -> str:
    return r'\s?'.join(re.escape(ch) for ch in word)


_DISPOSITIVE_UP = re.compile(r'(?<![А-ЯІЇЄҐа-яіїєґ])(?:' + '|'.join(_spaced(w) for w in (
    'ПОСТАНОВИВ', 'ПОСТАНОВИЛА', 'ПОСТАНОВИЛИ', 'УХВАЛИВ', 'УХВАЛИЛА', 'УХВАЛИЛИ', 'ВИРІШИВ', 'ВИРІШИЛА', 'ВИРІШИЛИ',
    'ЗАСУДИВ', 'ПОСТАНОВИЛ', 'РЕШИЛ', 'ОПРЕДЕЛИЛ', 'ПРИГОВОРИЛ')) + r')\s*:?')
_DISPOSITIVE_LOW = re.compile(r'(?:постановив|постановила|ухвалив|ухвалила|вирішив|вирішила|постановили|ухвалили|вирішили)\s*:',
                              re.I)
_FACTS_RE = re.compile(r'(?<![А-ЯІЇЄҐа-яіїєґ])(?:' + '|'.join(_spaced(w) for w in (
    'ВСТАНОВИВ', 'ВСТАНОВИЛА', 'ВСТАНОВИЛИ', 'УСТАНОВИВ', 'УСТАНОВИЛ', 'УСТАНОВИЛА')) + r')\s*:?|встановив\s*:', )
_REASONING_RE = re.compile(
    r"(?:заслухавши|дослідивши|вивчивши|перевіривши|оцінивши|проаналізувавши|розглянувши|дослідив|вислухавши)\s+(?:[\w'’,-]+\s+){0,6}?"
    r"(?:матеріал|доказ|доводи|апеляційн|справ|пояснен|учасник)"
    r"|суд\w*\s+(?:дійшов|приходить|прийшов|доходить)\s+(?:до\s+)?(?:такого\s+|наступного\s+)?висновку"
    r"|мотиви\s+(?:суду|ухвалення)|позиція\s+(?:апеляційного\s+|касаційного\s+)?суду|оцінка\s+суду|висновки\s+суду"
    r"|мотивувальна\s+частина|застосовані\s+норми\s+права|норми\s+права,\s+які\s+застосував",
    re.I)
_POSITIONS_RE = re.compile(
    r"доводи\s+апеляційн\w+\s+скарг\w*|не\s+погоджуючись\s+(?:з|із)|в\s+апеляційній\s+скарзі|у\s+апеляційній\s+скарзі"
    r"|позиція\s+(?:сторін|учасників|захисту|сторони\s+захисту)|аргументи\s+(?:учасників|сторін)|узагальнені\s+доводи"
    r"|у\s+судовому\s+засіданні\s+(?:захисник|адвокат|особа|представник)",
    re.I)

_LAW_START = re.compile(
    r"^(?:(?:відповідно\s+до|згідно\s+(?:з|із)?|у\s+відповідності\s+до|на\s+підставі)\s+(?:вимог\w*\s+|положен\w*\s+|приписів\s+|норм\w*\s+)?"
    r"(?:ч\.|ст\.|ст\s|статт|частин|пункт|п\.|вимог|положен|закон|кодекс|інструкці|правил|порядк|постанов\w*\s+пленуму|правов\w+\s+позиці|"
    r"конституці|купап|кк\s|кпк|цпк|кас\s)|за\s+змістом|статтею|частиною|положеннями|пунктом|як\s+(?:зазначено|роз'яснено|визначено|"
    r"вбачається\s+з\s+положень)|у\s+(?:пункті|статті|частині)|в\s+(?:пункті|статті|частині)|так,\s+(?:відповідно|згідно)|диспозиці|"
    r"обов'язковою\s+ознакою|об'єктивн\w+\s+сторон|суб'єктивн\w+\s+сторон|за\s+правилами\s+ст|приписами\s+ст|нормами\s+ст|"
    r"завданнями\s+провадження|в\s+силу\s+(?:ст|вимог|положень)|"
    r"европейський\s+суд|європейський\s+суд|в\s+рішенні\s+європейського)",
    re.I)
_PARTY_START = re.compile(
    r"^(?:(?:в|у)\s+(?:апеляційній|касаційній)\s+скарзі|не\s+погоджуючись|апелянт|скаржник|захисник|адвокат|представник|"
    r"особа,?\s+(?:яка|що)\s+притяга|(?:в|у)\s+судовому\s+засіданні\s+(?:захисник|адвокат|особа|представник|прокурор)|"
    r"прокурор|потерпіл|свідок|допитан\w*\s+(?:в|у)\s+судовому\s+засіданні|позивач|відповідач|"
    r"(?:в|у)\s+своїх\s+поясненнях|в\s+обґрунтування\s+(?:скарги|позову|своїх\s+вимог))",
    re.I)
_PROCEDURAL_START = re.compile(
    r"^(?:справа\s+(?:надійшла|розглядається|призначена)|судове\s+засідання|розгляд\s+справи|ухвалою|про\s+дату|"
    r"(?:в|у)\s+судове\s+засідання\s+(?:не\s+)?з'яви|повістк|про\s+час\s+і\s+місце)",
    re.I)
_COURT_START = re.compile(
    r"^(?:суд\s+(?:вважає|зазначає|констатує|звертає|бере\s+до\s+уваги|критично|не\s+бере|відхиляє|погоджується)|"
    r"з\s+урахуванням|враховуючи|таким\s+чином|отже|за\s+таких\s+обставин|оцінюючи|проаналізувавши|"
    r"судом\s+встановлено|з\s+матеріалів\s+справи\s+вбачається|дослідивши)",
    re.I)
_PRECEDENT_RE = re.compile(
    r"(?:постанов\w*|ухвал\w*|рішенн\w*)\s+(?:Великої\s+Палати\s+)?Верховного\s+Суду[^;\n]{0,200}?справ\w*\s+№\s*([0-9][0-9/\-а-яА-Яa-zA-Z.]{3,30})",
    re.I)
_OUTCOME_WORDS = re.compile(
    r"провадженн\w*\s+(?:у\s+справі\s+)?(?:підлягає\s+)?закрит|закрити\s+провадж|підлягає\s+закриттю|визнати\s+винн|накласти\s+стягнен|"
    r"піддати\s+стягнен|залишити\s+без\s+(?:змін|задоволення)|скасувати\s+постанов|притягнути\s+до\s+відповідальн|"
    r"винуватість\s+\S+\s+(?:доведена|не\s+доведена)|вина\s+\S+\s+(?:доведена|повністю\s+доведена|знайшла)|"
    r"наявн\w+\s+склад\w*\s+(?:адміністративного\s+)?правопорушен|відсутн\w+\s+склад\w*\s+(?:адміністративного\s+)?правопорушен|"
    r"наклад\w*\s+(?:на\s+\S+\s+)?(?:адміністративн\w+\s+)?стягнен|визнано\s+винн|притягнуто\s+до|"
    r"позбавлен\w+\s+права\s+керування\s+(?:транспортними\s+засобами\s+)?строком|призначено\s+покарання",
    re.I)


@dataclass
class Sentence:
    start: int
    end: int
    section: str
    role: str
    text: str


@dataclass
class Segmented:
    clean: str
    spans: dict = field(default_factory=dict)   # section -> (start, end)
    sentences: list[Sentence] = field(default_factory=list)
    cited_cases: list[str] = field(default_factory=list)
    dispositive_found: bool = False

    def section_text(self, name: str) -> str:
        a, b = self.spans.get(name, (0, 0))
        return self.clean[a:b]

    def text_by_roles(self, roles: tuple, sections: tuple | None = None) -> str:
        return '\n'.join(s.text for s in self.sentences if s.role in roles and (sections is None or s.section in sections))


def segment(text: str) -> Segmented:
    clean = clean_text(text)
    n = len(clean)
    seg = Segmented(clean=clean)
    if not clean.strip():
        return seg
    disp = None
    ups = [m for m in _DISPOSITIVE_UP.finditer(clean) if m.start() > n * 0.25]
    if ups:
        disp = ups[-1].start()
    else:
        lows = [m for m in _DISPOSITIVE_LOW.finditer(clean) if m.start() > n * 0.25]
        if lows:
            disp = lows[-1].start()
    seg.dispositive_found = disp is not None
    end_main = disp if disp is not None else n
    fm = _FACTS_RE.search(clean, 0, end_main)
    facts_start = fm.end() if fm else 0
    rm = _REASONING_RE.search(clean, facts_start, end_main)
    reasoning_start = rm.start() if rm and rm.start() > facts_start else end_main
    pm = _POSITIONS_RE.search(clean, facts_start, reasoning_start)
    positions_start = pm.start() if pm else reasoning_start
    seg.spans = {'header': (0, facts_start), 'facts': (facts_start, positions_start),
                 'positions': (positions_start, reasoning_start), 'reasoning': (reasoning_start, end_main),
                 'dispositive': (end_main, n)}
    for a, b in split_sentences(clean):
        s_text = clean[a:b].strip()
        if not s_text:
            continue
        mid = a + (len(clean[a:b]) - len(clean[a:b].lstrip()))
        section = next((k for k, (x, y) in seg.spans.items() if x <= mid < y and y > x), 'facts')
        if section == 'dispositive':
            role = 'outcome'
        else:
            role = _sentence_role(s_text, section)
        seg.sentences.append(Sentence(a, b, section, role, s_text))
    seen = set()
    for m in _PRECEDENT_RE.finditer(clean):
        cns = parse_case_number(m.group(1))
        key = cns[0] if cns else m.group(1).strip(' .')
        if key and key not in seen:
            seen.add(key)
            seg.cited_cases.append(key)
    return seg


def _sentence_role(s: str, section: str) -> str:
    head = s[:160].lstrip('—–-•* \t')
    if _OUTCOME_WORDS.search(s):
        return 'outcome'
    if _LAW_START.match(head):
        return 'law'
    if _PARTY_START.match(head) or section == 'positions':
        return 'party'
    if _PROCEDURAL_START.match(head):
        return 'procedural'
    if _COURT_START.match(head) or section == 'reasoning':
        return 'court'
    if section == 'header':
        return 'header'
    return 'fact'
