"""JuriMetrics 23.0 — універсальна нормативна база України (Universal Legal Acts Connector).

Джерела (законні способи отримання, жодного обходу захисту):
  * відкриті дані Верховної Ради України — текст акта: https://data.rada.gov.ua/laws/show/<nreg>.txt (анонімний доступ:
    User-Agent «OpenData», один запит / 5–7 с, ≤ 200 МБ на добу, без переходів за переадресацією; лише за дією користувача);
    картки документів: https://data.rada.gov.ua/ogd/zak/laws/data/csv/doc.zip (doc.txt, TSV, cp1251) — усі акти, зокрема ті,
    що втратили чинність, зі статусами;
  * знімок LawCodex/ua (https://github.com/LawCodex/ua) — ті самі тексти з відкритих даних ВР у Markdown, CC BY 4.0;
  * файли, які користувач зберіг сам (TXT / HTML / MD).
  https://zakon.rada.gov.ua/ відкривається лише в браузері: його robots.txt закриває автоматичний доступ.

Що розпізнається в тексті: заголовки розділів / глав, статті (зокрема з надрядковими номерами, які у TXT «сплющені»:
«Стаття 141» між 14 і 15 = ст. 14¹ → «14-1»; номер відновлюється динамічним програмуванням за монотонністю нумерації),
частини (нумеровані «1.» або — у КУпАП — абзаци диспозиції з санкцією «тягне / тягнуть…»), пункти «1)», підпункти «а)»,
виключені статті, редакційні примітки «{… згідно із Законом № … від …}» → зміни з датами.

Редакції: кожен імпортований текст — окрема редакція акта (дата «last_amended»). Для дати рішення повертається редакція,
чинна на цю дату, а якщо її не завантажено — це прямо вказується (застосовність «невідома» або «текст статті не змінювався
після дати останнього закону-зміни»).
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import zlib
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from jurimetrics_ai.autonomous_engine.text import content_stems

ATTRIBUTION = ('Джерело нормативних текстів: Верховна Рада України, база даних «Законодавство України» (zakon.rada.gov.ua), '
               'портал відкритих даних data.rada.gov.ua (CC BY 4.0)')
RADA_TXT = 'https://data.rada.gov.ua/laws/show/{nreg}.txt'
RADA_CARDS = 'https://data.rada.gov.ua/ogd/zak/laws/data/csv/doc.zip'
ZAKON_PAGE = 'https://zakon.rada.gov.ua/laws/show/{nreg}'
STATUS_NAMES = {0: 'Не визначено', 1: 'Втратив чинність', 2: 'Набирає чинності', 3: 'Дію зупинено', 4: 'Дію відновлено',
                5: 'Чинний', 6: 'Не набрав чинності', 7: 'Не застосовується на території України', 8: 'Частково набрав чинності',
                9: 'Втратив чинність крім окремих положень'}

# Скорочення кодексів, якими користуються суди. Номери nreg перевірено за відкритими даними ВР (знімок LawCodex 2026-10).
# Це довідник СКОРОЧЕНЬ для парсера, а не перелік підтримуваних статей: статті беруться з імпортованих текстів.
CODE_ABBREVIATIONS = {
    '254к/96-вр': ('Конституція', ['Конституція України', 'КУ']),
    '8073-10': ('КУпАП', ['КУпАП', 'КпАП', 'КоАП', 'КУАП', 'КпАП України', 'КУпАП України']),
    '2341-14': ('КК', ['КК', 'КК України', 'ККУ']),
    '4651-17': ('КПК', ['КПК', 'КПК України', 'КПКУ']),
    '435-15': ('ЦК', ['ЦК', 'ЦК України', 'ЦКУ']),
    '1618-15': ('ЦПК', ['ЦПК', 'ЦПК України', 'ЦПКУ']),
    '1798-12': ('ГПК', ['ГПК', 'ГПК України', 'ГПКУ']),
    '436-15': ('ГК', ['ГК', 'ГК України', 'ГКУ']),
    '2747-15': ('КАС', ['КАС', 'КАС України', 'КАСУ']),
    '2755-17': ('ПК', ['ПК України', 'ПКУ', 'ПК']),
    '2768-14': ('ЗК', ['ЗК', 'ЗК України', 'ЗКУ']),
    '2947-14': ('СК', ['СК', 'СК України', 'СКУ']),
    '322-08': ('КЗпП', ['КЗпП', 'КЗпП України', 'КЗПП']),
    '4495-17': ('МК', ['МК', 'МК України', 'МКУ']),
    '5464-10': ('ЖК', ['ЖК', 'ЖК України', 'ЖК УРСР']),
    '2456-17': ('БК', ['БК', 'БК України', 'БКУ']),
    '2597-19': ('КУзПБ', ['КУзПБ', 'КзПБ', 'КУПБ']),
    '5403-17': ('КЦЗ', ['КЦЗ', 'КЦЗ України']),
    '1129-15': ('КВК', ['КВК', 'КВК України']),
    '176/95-вр': ('КТМ', ['КТМ', 'КТМУ', 'КТМ України']),
    '3393-17': ('ПовК', ['ПК України (повітряний)']),
    '3852-12': ('ЛК', ['ЛК', 'ЛК України']),
    '213/95-вр': ('ВодК', ['ВК України (водний)']),
    '132/94-вр': ('КпН', ['КпН', 'Кодекс про надра']),
    '396-20': ('ВибК', ['ВК України (виборчий)']),
}
ABBR_TO_NREG = {v[0]: k for k, v in CODE_ABBREVIATIONS.items()}
# Відомі нормативні назви кодексів для карток, яких ще немає в базі (повна назва тягнеться з імпортованого тексту)
REGISTRY_TITLES = {
    '254к/96-вр': 'Конституція України', '8073-10': 'Кодекс України про адміністративні правопорушення',
    '2341-14': 'Кримінальний кодекс України', '4651-17': 'Кримінальний процесуальний кодекс України',
    '435-15': 'Цивільний кодекс України', '1618-15': 'Цивільний процесуальний кодекс України',
    '1798-12': 'Господарський процесуальний кодекс України', '436-15': 'Господарський кодекс України',
    '2747-15': 'Кодекс адміністративного судочинства України', '2755-17': 'Податковий кодекс України',
    '2768-14': 'Земельний кодекс України', '2947-14': 'Сімейний кодекс України', '322-08': 'Кодекс законів про працю України',
    '4495-17': 'Митний кодекс України', '5464-10': 'Житловий кодекс Української РСР', '2456-17': 'Бюджетний кодекс України',
    '2597-19': 'Кодекс України з процедур банкрутства', '5403-17': 'Кодекс цивільного захисту України',
    '1129-15': 'Кримінально-виконавчий кодекс України', '176/95-вр': 'Кодекс торговельного мореплавства України',
    '3393-17': 'Повітряний кодекс України', '3852-12': 'Лісовий кодекс України', '213/95-вр': 'Водний кодекс України',
    '132/94-вр': 'Кодекс України про надра', '396-20': 'Виборчий кодекс України',
}

_ART_HEAD = re.compile(r"^\s*(?:#{1,6}\s*|\*\*)?\s*Стаття\s+(\d+(?:\s*[-–]\s*\d+)?)\s*\.?\s*(.*?)(?:\*\*)?\s*$")
_STRUCT_HEAD = re.compile(r"^\s*(?:#{1,6}\s*)?((?:КНИГА|Книга|РОЗДІЛ|Розділ|ПІДРОЗДІЛ|Підрозділ|ГЛАВА|Глава|ЧАСТИНА|Частина|§)\b.*)$")
_PART_NUM = re.compile(r"^(\d+)\\?\.\s+(.*)$")
_POINT = re.compile(r"^(\d+)\\?\)\s+(.*)$")
_SUBPOINT = re.compile(r"^([а-яєіїґ])\\?\)\s+(.*)$")
_SANCTION = re.compile(r"^(?:тягне|тягнуть|карається|караються)\b", re.I)
_NOTE = re.compile(r"^\{(.*)\}\s*$", re.S)
_AMEND = re.compile(r"(?:Закон(?:ом|ами|ів)?|Указ(?:ом|ами)?(?:\s+ПВР)?|Кодекс(?:ом)?)\s*(?:№|N)\s*([0-9A-Za-zА-Яа-яІіЇїЄєҐґ/\-]+)\s+від\s+(\d{2})\.(\d{2})\.(\d{2,4})")
_AMEND_ANY = re.compile(r"(?:№|N)\s*([0-9A-Za-zА-Яа-яІіЇїЄєҐґ/\-]+)\s+від\s+(\d{2})\.(\d{2})\.(\d{2,4})")
_DATE = re.compile(r"(\d{2})\.(\d{2})\.(\d{4})")


def _y4(y: str) -> int:
    y = int(y)
    return y if y > 99 else (1900 + y if y > 30 else 2000 + y)


def _iso(d: str, m: str, y: str) -> str | None:
    try:
        return date(_y4(y), int(m), int(d)).isoformat()
    except ValueError:
        return None


def now() -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%S')


def stems_text(text: str) -> str:
    return ' '.join(content_stems(text or ''))


# ───────────────────────────── відновлення надрядкових номерів статей ─────────────────────────────
def resolve_article_numbers(tokens: list[str]) -> list[tuple[int, int, int]]:
    """«Сплющені» номери статей TXT (14, 141, 142, 15 → 14, 14¹, 14², 15; 1729-1 → 172⁹⁻¹) → (основа, індекс, підіндекс).

    Динамічне програмування: кожен токен має варіанти «ціле число» або «основа + надрядковий індекс» (для токенів із
    дефісом «A-B» — також «основа + індекс з A, підіндекс B»); обирається послідовність, що зростає й має найменшу суму
    стрибків основи (надрядковий індекс трохи штрафується). Порушення монотонності допускається з великим штрафом."""
    INF = float('inf')
    options: list[list[tuple[int, int, int]]] = []
    for t in tokens:
        t = t.replace(' ', '').replace('–', '-')
        if '-' in t:
            a, b2 = t.split('-', 1)
            b2 = int(re.sub(r'\D', '', b2) or 0)
            opts = [(int(a), b2, 0)]
            for k in range(1, len(a)):
                if a[k] != '0':
                    opts.append((int(a[:k]), int(a[k:]), b2))
            options.append(opts)
            continue
        opts = [(int(t), 0, 0)]
        for k in range(1, len(t)):
            if t[k] != '0':
                opts.append((int(t[:k]), int(t[k:]), 0))
        options.append(opts)
    n = len(tokens)
    if not n:
        return []
    cost = [[INF] * len(o) for o in options]
    back = [[-1] * len(o) for o in options]
    for j, (b, s, u) in enumerate(options[0]):
        cost[0][j] = max(0, b - 1) * 0.01 + (2 if s else 0) + (2 if u else 0)
    for i in range(1, n):
        for j, (b, s, u) in enumerate(options[i]):
            for k, (pb, ps, pu) in enumerate(options[i - 1]):
                if cost[i - 1][k] == INF:
                    continue
                step = (b - pb) if (b, s, u) > (pb, ps, pu) else 1000 + abs(b - pb)
                gap = 0 if (s <= ps + 1 or b != pb) else (s - ps - 1) * 0.5
                c = cost[i - 1][k] + step + (2 if s else 0) + (2 if u else 0) + gap
                if c < cost[i][j]:
                    cost[i][j], back[i][j] = c, k
    j = min(range(len(cost[-1])), key=lambda x: cost[-1][x])
    out = [None] * n
    for i in range(n - 1, -1, -1):
        out[i] = options[i][j]
        j = back[i][j]
    return out


def article_id(base: int, sup: int, sub: int = 0) -> str:
    return f'{base}-{sup}-{sub}' if sub else (f'{base}-{sup}' if sup else str(base))


def sort_key(base: int, sup: int, sub: int = 0) -> int:
    return base * 1_000_000 + sup * 1000 + sub


# ───────────────────────────── розбір тексту акта ─────────────────────────────
@dataclass
class Provision:
    part: str = ''
    point: str = ''
    subpoint: str = ''
    text: str = ''


@dataclass
class Article:
    token: str
    title: str
    path: str
    lines: list = field(default_factory=list)
    article: str = ''
    sort_key: int = 0
    excluded: bool = False
    provisions: list = field(default_factory=list)
    amendments: list = field(default_factory=list)
    n_parts: int = 0

    @property
    def text(self) -> str:
        return '\n'.join(self.lines).strip()


@dataclass
class ParsedAct:
    meta: dict
    title: str
    articles: list
    preamble: str
    act_notes: list


def parse_front_matter(text: str) -> tuple[dict, str]:
    meta = {}
    if text.startswith('---'):
        end = text.find('\n---', 3)
        if end > 0:
            for line in text[3:end].splitlines():
                m = re.match(r'^\s*([A-Za-z_]+)\s*:\s*(.*?)\s*(?:#.*)?$', line)
                if m:
                    v = m.group(2).strip()
                    if len(v) >= 2 and v[0] == v[-1] == '"':
                        v = v[1:-1]
                    meta[m.group(1)] = v
            text = text[end + 4:]
    return meta, text


def _clean(line: str) -> str:
    line = line.replace('\\.', '.').replace('\\)', ')').replace('\\-', '-').replace('\\*', '*').replace('\\', '')
    return line.strip()


def _amendments_of(note: str) -> list[dict]:
    out = []
    kind = 'excluded' if re.search(r'виключено', note, re.I) else ('new_edition' if re.search(r'в редакції', note, re.I) else
                                                                     ('added' if re.search(r'доповнено', note, re.I) else 'changes'))
    for m in _AMEND_ANY.finditer(note):          # «Законами № 2617-VIII від 22.11.2018, № 1231-IX від 16.02.2021»
        out.append({'number': m.group(1).rstrip('.,;'), 'date': _iso(m.group(2), m.group(3), m.group(4)), 'kind': kind})
    if not out:
        for m in _DATE.finditer(note):
            out.append({'number': '', 'date': _iso(*m.groups()), 'kind': kind})
    return out


def parse_act_text(text: str, *, fmt: str = 'auto') -> ParsedAct:
    """Розбір тексту акта (Markdown знімка LawCodex або TXT відкритих даних ВР)."""
    meta, body = parse_front_matter(text)
    if fmt == 'auto':
        fmt = 'md' if (meta or re.search(r'^#{1,6}\s', body, re.M)) else 'txt'
    raw_lines = body.splitlines()
    title = meta.get('title', '')
    path: list[str] = []
    arts: list[Article] = []
    pre: list[str] = []
    act_notes: list[str] = []
    cur: Article | None = None
    for raw in raw_lines:
        line = raw.rstrip()
        if not line.strip():
            continue
        if not title and line.lstrip().startswith('# '):
            title = line.lstrip('# ').strip()
            continue
        m = _ART_HEAD.match(line)
        if m and (line.lstrip().startswith(('#', '**')) if fmt == 'md' else line.lstrip().startswith('Стаття')):
            # у TXT заголовок статті — окремий рядок «Стаття N. Назва»; у тексті «стаття N цього Кодексу» — з малої літери
            cur = Article(token=m.group(1), title=_clean(m.group(2)).strip('*').strip(), path=' / '.join(path))
            cur.excluded = bool(re.match(r'^\{?\s*Стат\w+\s+\S+\s+виключено', cur.title))
            arts.append(cur)
            continue
        s = _STRUCT_HEAD.match(line)
        if s:
            head = _clean(s.group(1))
            level = head.split()[0].lower()
            order = ['книга', 'частина', 'розділ', 'підрозділ', 'глава', '§']
            lv = order.index(level) if level in order else len(order)
            path = [p for p in path if (order.index(p.split()[0].lower()) if p.split()[0].lower() in order else 99) < lv] + [head]
            cur = None if not arts else cur
            continue
        if line.lstrip().startswith('#') and not arts:
            title = title or line.lstrip('# ').strip()
            continue
        cl = _clean(line)
        if cur is None:
            (act_notes if _NOTE.match(cl) else pre).append(cl)
        else:
            cur.lines.append(cl)
    tokens = [a.token for a in arts]
    for a, (b, sup, sub) in zip(arts, resolve_article_numbers(tokens)):
        a.article, a.sort_key = article_id(b, sup, sub), sort_key(b, sup, sub)
        _structure_article(a)
    # повтори номера (цитовані статті в законах про зміни) — лишається перше входження
    seen, uniq = set(), []
    for a in arts:
        if a.article in seen:
            continue
        seen.add(a.article)
        uniq.append(a)
    return ParsedAct(meta=meta, title=title.strip(), articles=uniq, preamble='\n'.join(pre[:40]), act_notes=act_notes)


def _structure_article(a: Article) -> None:
    body = []
    for line in a.lines:
        n = _NOTE.match(line)
        if n:
            a.amendments += [dict(x, raw=line[:600]) for x in _amendments_of(n.group(1))]
            if re.search(r'виключено', n.group(1)) and not body:
                a.excluded = True
            continue
        body.append(line)
    a.lines = body
    numbered = [l for l in body if _PART_NUM.match(l)]
    provs: list[Provision] = []
    part = ''
    if numbered and _PART_NUM.match(body[0]):
        in_note = False
        for l in body:
            pm, po, sp = _PART_NUM.match(l), _POINT.match(l), _SUBPOINT.match(l)
            if re.match(r'^Примітк', l):
                in_note = True
                provs.append(Provision(part='примітка', text=l))
                continue
            if in_note:
                provs[-1].text += '\n' + l
                continue
            if pm:
                part = pm.group(1)
                provs.append(Provision(part=part, text=l))
            elif po:
                provs.append(Provision(part=part, point=po.group(1), text=l))
            elif sp and provs:
                provs.append(Provision(part=part, point=provs[-1].point, subpoint=sp.group(1), text=l))
            elif provs:
                provs[-1].text += '\n' + l
        a.n_parts = len({p.part for p in provs if p.part and p.part != 'примітка'})
    else:
        # ненумеровані частини (КУпАП, частина статей КК): диспозиція + санкція «тягне / карається …» = одна частина
        k, buf = 1, []
        has_sanction = any(_SANCTION.match(l) for l in body)
        point_mode = False
        for l in body:
            po = _POINT.match(l)
            if po and not has_sanction:
                point_mode = True
                provs.append(Provision(part='', point=po.group(1), text=l))
                continue
            if point_mode and provs and not po:
                provs[-1].text += '\n' + l
                continue
            buf.append(l)
            if has_sanction and _SANCTION.match(l):
                provs.append(Provision(part=str(k), text='\n'.join(buf)))
                k, buf = k + 1, []
        if buf:
            if has_sanction and provs and not re.match(r'^Примітк', buf[0]):
                provs[-1].text += '\n' + '\n'.join(buf)
            elif not provs:
                provs.append(Provision(part='', text='\n'.join(buf)))
        a.n_parts = len({p.part for p in provs if p.part}) if has_sanction else 0
    a.provisions = provs


# ───────────────────────────── імпорт у базу ─────────────────────────────
def _kind_of(meta: dict, title: str) -> str:
    t = (meta.get('type') or '').lower()
    if t in ('constitution', 'code'):
        return t
    if t == 'act':
        return 'law'
    tl = title.casefold()
    if tl.startswith('конституція'):
        return 'constitution'
    if 'кодекс' in tl.split(' ')[0:3] or tl.startswith(('кодекс', 'цивільний кодекс', 'кримінальний')) or ' кодекс ' in f' {tl} ':
        return 'code'
    return 'law' if tl.startswith('про ') else 'other'


def ensure_act(c, nreg: str, *, title: str, source: str, kind: str = 'other', meta: dict | None = None, status: str | None = None,
               status_code: int | None = None) -> int:
    meta = meta or {}
    short = CODE_ABBREVIATIONS.get(nreg, (None,))[0]
    row = c.execute('SELECT id, source FROM legal_acts WHERE nreg=?', (nreg,)).fetchone()
    vals = dict(title=title, short_name=short, kind=kind, number=meta.get('number'), adoption_date=meta.get('date'),
                status=status or meta.get('status_detail'), status_code=status_code, dokid=int(meta['dokid']) if str(
                    meta.get('dokid', '')).isdigit() else None, source_url=meta.get('source') or ZAKON_PAGE.format(nreg=nreg),
                title_stems=stems_text(title))
    if row:
        sets = ', '.join(f'{k}=coalesce(?, {k})' for k in vals) + ', updated_at=?'
        c.execute(f'UPDATE legal_acts SET {sets} WHERE id=?', (*vals.values(), now(), row[0]))
        if row[1] in ('registry', 'rada_cards') and source not in ('registry', 'rada_cards'):
            c.execute('UPDATE legal_acts SET source=? WHERE id=?', (source, row[0]))
        return row[0]
    return c.execute(f'INSERT INTO legal_acts(nreg, source, added_at, {", ".join(vals)}) VALUES(?,?,?,{",".join("?" * len(vals))})',
                     (nreg, source, now(), *vals.values())).lastrowid


def import_act_text(db, text: str, *, nreg: str | None = None, source: str, source_url: str = '', source_file: str = '',
                    retrieved_at: str | None = None, edition_date: str | None = None, expected_title: str | None = None) -> dict:
    """Імпорт одного тексту акта як редакції. Ідемпотентний: той самий текст (SHA-256) повторно не записується."""
    raw = text.encode('utf-8')
    sha = hashlib.sha256(raw).hexdigest()
    pa = parse_act_text(text)
    nreg = (pa.meta.get('identifier') or nreg or '').strip()
    if not nreg:
        raise ValueError('Не визначено системний номер акта (nreg): передайте його явно або використайте файл із карткою.')
    title = pa.title or REGISTRY_TITLES.get(nreg, nreg)
    if expected_title and stems_text(expected_title)[:40] != stems_text(title)[:40]:
        raise ValueError(f'Назва в тексті («{title[:80]}») не відповідає очікуваному акту «{expected_title[:80]}» — імпорт зупинено.')
    edition = edition_date or pa.meta.get('last_amended') or None
    kind = _kind_of(pa.meta, title)
    with db.write() as c:
        act_id = ensure_act(c, nreg, title=title, source=source, kind=kind, meta=pa.meta, status=pa.meta.get('status_detail'))
        old = c.execute('SELECT id FROM legal_act_versions WHERE act_id=? AND sha256=?', (act_id, sha)).fetchone()
        if old:
            return {'nreg': nreg, 'title': title, 'status': 'unchanged', 'version_id': old[0], 'articles': len(pa.articles)}
        vid = c.execute('INSERT INTO legal_act_versions(act_id, edition_date, valid_from, retrieved_at, source_url, source_file, '
                        'sha256, size, content, n_articles, imported_at, provenance) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',
                        (act_id, edition, edition, retrieved_at or pa.meta.get('retrieved'), source_url or pa.meta.get('source'),
                         source_file, sha, len(raw), zlib.compress(raw, 6), len(pa.articles), now(),
                         json.dumps({'source': source, 'attribution': ATTRIBUTION}, ensure_ascii=False))).lastrowid
        _recompute_validity(c, act_id)
        for n in pa.act_notes:
            for am in _amendments_of(n[1:-1]):
                c.execute('INSERT INTO legal_amendments(act_id, act_version_id, amending_number, amending_date, kind, raw) '
                          'VALUES(?,?,?,?,?,?)', (act_id, vid, am['number'], am['date'], am['kind'], n[:600]))
        n_prov = 0
        for a in pa.articles:
            aid = c.execute('INSERT INTO legal_articles(act_id, article, sort_key, title, path) VALUES(?,?,?,?,?) '
                            'ON CONFLICT(act_id, article) DO UPDATE SET title=excluded.title, path=excluded.path, '
                            'sort_key=excluded.sort_key RETURNING id', (act_id, a.article, a.sort_key, a.title, a.path)).fetchone()[0]
            dates = sorted(x['date'] for x in a.amendments if x.get('date'))
            last = max((x for x in a.amendments if x.get('date')), key=lambda x: x['date'], default=None)
            avid = c.execute('INSERT INTO article_versions(article_id, act_version_id, title, text, sha256, status, last_amended_by, '
                             'last_amended_date, n_parts) VALUES(?,?,?,?,?,?,?,?,?) RETURNING id',
                             (aid, vid, a.title, a.text, hashlib.sha256(a.text.encode('utf-8')).hexdigest(),
                              'excluded' if a.excluded else 'active', last['number'] if last else None, dates[-1] if dates else None,
                              a.n_parts)).fetchone()[0]
            for am in a.amendments:
                c.execute('INSERT INTO legal_amendments(act_id, article_id, act_version_id, amending_number, amending_date, kind, raw) '
                          'VALUES(?,?,?,?,?,?,?)', (act_id, aid, vid, am['number'], am['date'], am['kind'], am['raw']))
            for p in a.provisions:
                if not (p.part or p.point):
                    continue
                pid = c.execute('INSERT INTO legal_provisions(article_id, part, point, subpoint, label) VALUES(?,?,?,?,?) '
                                'ON CONFLICT(article_id, part, point, subpoint) DO UPDATE SET label=excluded.label RETURNING id',
                                (aid, p.part, p.point, p.subpoint, _prov_label(a.article, p))).fetchone()[0]
                c.execute('INSERT OR REPLACE INTO provision_versions(provision_id, article_version_id, text, sha256) VALUES(?,?,?,?)',
                          (pid, avid, p.text[:20000], hashlib.sha256(p.text.encode('utf-8')).hexdigest()))
                n_prov += 1
            if db.fts:
                c.execute('DELETE FROM legal_articles_fts WHERE rowid=?', (aid,))
                disp = (a.provisions[0].text if a.provisions else a.text)[:1500]
                c.execute('INSERT INTO legal_articles_fts(rowid, title_stems, disp_stems, text_stems) VALUES(?,?,?,?)',
                          (aid, stems_text(a.title), stems_text(disp), stems_text(a.text[:20000])))
        c.execute('UPDATE legal_acts SET has_text=1, updated_at=? WHERE id=?', (now(), act_id))
        db.audit('lawbase_import', target=nreg, details={'title': title[:200], 'articles': len(pa.articles), 'provisions': n_prov,
                                                          'edition': edition, 'source': source}, c=c)
    return {'nreg': nreg, 'title': title, 'status': 'imported', 'version_id': vid, 'articles': len(pa.articles),
            'provisions': n_prov, 'edition_date': edition, 'kind': kind}


def _prov_label(article: str, p: Provision) -> str:
    bits = []
    if p.subpoint:
        bits.append(f'пп. «{p.subpoint}»')
    if p.point:
        bits.append(f'п. {p.point}')
    if p.part:
        bits.append(f'ч. {p.part}')
    return ' '.join(bits + [f'ст. {article}'])


def _recompute_validity(c, act_id: int) -> None:
    vs = c.execute('SELECT id, edition_date FROM legal_act_versions WHERE act_id=? ORDER BY coalesce(edition_date, ""), id',
                   (act_id,)).fetchall()
    for i, (vid, ed) in enumerate(vs):
        nxt = vs[i + 1][1] if i + 1 < len(vs) else None
        c.execute('UPDATE legal_act_versions SET valid_from=?, valid_to=?, is_current=? WHERE id=?',
                  (ed, nxt, 1 if i == len(vs) - 1 else 0, vid))


class _ZipMember:
    def __init__(self, z, info):
        self.z, self.info = z, info
        self.name = info.filename.rsplit('/', 1)[-1]

    def read_text(self, encoding='utf-8'):
        return self.z.read(self.info).decode(encoding)

    def relative_to(self, _root):
        return self.info.filename


def import_lawcodex_dir(db, root, *, kinds=('konstytutsiia', 'kodeksy', 'zakony'), progress=None, cancel=None,
                        limit: int | None = None, only: list[str] | None = None) -> dict:
    """Імпорт знімка LawCodex/ua: тека з підтеками konstytutsiia / kodeksy / zakony (*.md) або ZIP-архів із ними.
    ``only`` — перелік префіксів nreg у назвах файлів (напр. ['8073-10', '2341-14'])."""
    import zipfile
    root = Path(root)
    files = []
    zf = None
    if root.is_file() and root.suffix.lower() == '.zip':
        zf = zipfile.ZipFile(root)
        for info in zf.infolist():
            parts = info.filename.split('/')
            if info.filename.endswith('.md') and any(k in parts for k in kinds) and '..' not in parts:
                files.append(_ZipMember(zf, info))
        files.sort(key=lambda f: f.info.filename)
    else:
        for k in kinds:
            d = root / k
            if d.is_dir():
                files += sorted(d.rglob('*.md'))
    if only:
        pref = [o.replace('/', '-') for o in only]
        files = [f for f in files if any(f.name.startswith(x + '-') for x in pref)]
    if limit:
        files = files[:limit]
    out = Counter()
    errors = []
    t0 = time.perf_counter()
    for i, f in enumerate(files, 1):
        if cancel and cancel():
            out['cancelled'] = 1
            break
        try:
            r = import_act_text(db, f.read_text(encoding='utf-8'), source='lawcodex_snapshot', source_file=str(f.relative_to(root)))
            out[r['status']] += 1
            out['articles'] += r['articles'] if r['status'] == 'imported' else 0
        except Exception as exc:  # noqa: BLE001 — помилка одного файлу не зупиняє імпорт
            errors.append({'file': f.name, 'error': f'{type(exc).__name__}: {exc}'})
        if progress and (i % 25 == 0 or i == len(files)):
            progress({'stage': 'lawbase', 'done': i, 'total': len(files)})
    if zf is not None:
        zf.close()
    if out['imported']:
        try:
            build_relationships(db)
        except Exception as exc:  # noqa: BLE001
            errors.append({'file': '(зв\'язки між нормами)', 'error': str(exc)})
    return {'files': len(files), 'imported': out['imported'], 'unchanged': out['unchanged'], 'articles': out['articles'],
            'errors': errors[:50], 'n_errors': len(errors), 'cancelled': bool(out['cancelled']),
            'seconds': round(time.perf_counter() - t0, 1)}


def bundled_pack() -> Path | None:
    """Знімок кодексів і Конституції, що постачається з програмою (legal_base/lawcodex_codes.zip)."""
    here = Path(__file__).resolve().parents[2] / 'legal_base'
    for name in ('lawcodex_codes.zip',):
        if (here / name).is_file():
            return here / name
    return None


def ensure_bundled(db, *, progress=None, cancel=None) -> dict:
    """Імпортувати вбудований знімок, якщо в базі ще немає жодного акта з текстом (ідемпотентно)."""
    if int(db.scalar('SELECT count(*) FROM legal_acts WHERE has_text=1') or 0):
        return {'status': 'present'}
    pack = bundled_pack()
    if pack is None:
        return {'status': 'no_pack', 'note': 'вбудований знімок нормативної бази не знайдено (legal_base/lawcodex_codes.zip)'}
    r = import_lawcodex_dir(db, pack, kinds=('konstytutsiia', 'kodeksy'), progress=progress, cancel=cancel)
    return dict(r, status='imported', pack=str(pack))


def import_cards(db, path, *, progress=None) -> dict:
    """Картки документів відкритих даних ВР (doc.zip / doc.txt: TSV, cp1251): реєстр УСІХ актів зі статусами,
    зокрема тих, що втратили чинність. Тексти при цьому не завантажуються."""
    import io
    import zipfile
    p = Path(path)
    if p.suffix.lower() == '.zip':
        with zipfile.ZipFile(p) as z:
            data = z.read('doc.txt')
    else:
        data = p.read_bytes()
    n = Counter()
    with db.write() as c:
        for line in io.StringIO(data.decode('cp1251', errors='replace')):
            q = line.rstrip('\r\n').split('\t')
            if len(q) < 9:
                continue
            dokid, nreg, title, status, types, organs = q[:6]
            types = types.split('|')
            kind = 'constitution' if '216' in types else 'code' if '21' in types else 'law' if '1' in types else 'other'
            if kind == 'other':
                n['skipped_other_types'] += 1
                continue
            st = int(status or 0)
            m = re.search(r':([0-9]{8})', organs or '')
            adoption = f'{m.group(1)[:4]}-{m.group(1)[4:6]}-{m.group(1)[6:]}' if m else None
            ensure_act(c, nreg.strip(), title=title.strip(), source='rada_cards', kind=kind, status=STATUS_NAMES.get(st),
                       status_code=st, meta={'dokid': dokid, 'date': adoption})
            n[kind] += 1
    return dict(n)


def seed_registry(db) -> int:
    """Картки кодексів (без текстів) — щоб парсер упізнавав скорочення ще до імпорту текстів."""
    with db.write() as c:
        for nreg, title in REGISTRY_TITLES.items():
            kind = 'constitution' if nreg.startswith('254к') else 'code'
            if not c.execute('SELECT 1 FROM legal_acts WHERE nreg=?', (nreg,)).fetchone():
                ensure_act(c, nreg, title=title, source='registry', kind=kind)
    return len(REGISTRY_TITLES)


# ───────────────────────────── запити ─────────────────────────────
def find_article(db, nreg: str, article: str, *, on_date: str | None = None) -> dict | None:
    """Стаття акта й редакція, застосовна на дату. Ніколи не підставляє «поточну» редакцію мовчки."""
    rows = db.rows('SELECT a.id, a.title, a.path, l.title AS act_title, l.id AS act_id FROM legal_articles a JOIN legal_acts l '
                   'ON l.id=a.act_id WHERE l.nreg=? AND a.article=?', (nreg, article))
    if not rows:
        return None
    a = rows[0]
    vers = db.rows('SELECT av.id, av.title, av.text, av.status, av.last_amended_date, av.last_amended_by, v.edition_date, v.valid_to, '
                   'v.is_current, v.id AS act_version_id FROM article_versions av JOIN legal_act_versions v ON v.id=av.act_version_id '
                   'WHERE av.article_id=? ORDER BY coalesce(v.edition_date, "")', (a['id'],))
    if not vers:
        return dict(a, version=None, applicability='unknown', note='тексту статті немає')
    pick, applic, note = vers[-1], 'current', 'чинна (остання завантажена) редакція'
    if on_date:
        cover = [v for v in vers if (v['edition_date'] or '') <= on_date and (not v['valid_to'] or on_date < v['valid_to'])]
        if cover:
            pick, applic, note = cover[-1], 'exact', f'редакція від {cover[-1]["edition_date"]} діяла на {on_date}'
        else:
            later = [v for v in vers if (v['edition_date'] or '9999') > on_date]
            pick = later[0] if later else vers[-1]
            if pick['last_amended_date'] and pick['last_amended_date'] <= on_date:
                applic = 'unchanged_since_amendment'
                note = (f'редакції акта на {on_date} не завантажено; за приміткою офіційного тексту статтю востаннє змінено законом '
                        f'від {pick["last_amended_date"]} (дата ухвалення; дата набрання чинності не встановлена) — текст, імовірно, '
                        f'той самий, але це потрібно перевірити')
            else:
                applic = 'unknown'
                note = (f'редакції акта, чинної на {on_date}, у базі немає; показано редакцію від {pick["edition_date"]} — '
                        f'вона могла не діяти на дату рішення')
    provs = db.rows('SELECT p.part, p.point, p.subpoint, p.label, pv.text FROM legal_provisions p JOIN provision_versions pv '
                    'ON pv.provision_id=p.id WHERE pv.article_version_id=? ORDER BY p.id', (pick['id'],))
    return dict(a, version=pick, applicability=applic, note=note, provisions=provs, n_versions=len(vers))


def search_articles(db, query: str, *, acts: list[str] | None = None, limit: int = 20, titles_only: bool = False,
                    expand: bool = True) -> list[dict]:
    """Пошук статей за правовою проблемою: BM25 по основах слів назв (вага 3), диспозицій перших частин (вага 3) і повних
    текстів (0,4); побутові слова запиту доповнюються нормативними термінами (лексикон qualify.LEXICON). Це підбір
    КАНДИДАТІВ норм для перевірки дослідником, а не юридична кваліфікація."""
    from .qualify import expand_query
    stems = list(dict.fromkeys(content_stems(query)))
    extra = expand_query(query) if expand else []
    allst = list(dict.fromkeys(stems + extra))
    if not allst or not db.fts:
        return []
    match = ' OR '.join(f'"{s}"*' for s in allst[:40])
    if titles_only:
        match = 'title_stems : (' + match + ')'
    hits = db.rows("SELECT rowid AS id, bm25(legal_articles_fts, 3.0, 3.0, 0.4) AS score FROM legal_articles_fts "
                   "WHERE legal_articles_fts MATCH ? ORDER BY score LIMIT ?", (match, max(limit * 8, 80)))
    if not hits:
        return []
    ids = [h['id'] for h in hits]
    meta = {r['id']: r for r in db.rows(
        f"SELECT a.id, a.article, a.title, l.nreg, l.title AS act_title, l.short_name, l.kind, l.status, f.title_stems, f.disp_stems "
        f"FROM legal_articles a JOIN legal_acts l ON l.id=a.act_id JOIN legal_articles_fts f ON f.rowid=a.id "
        f"WHERE a.id IN ({','.join('?' * len(ids))})", ids)}
    out = []
    qset = set(allst)
    for h in hits:
        m = meta.get(h['id'])
        if not m or (acts and m['nreg'] not in acts):
            continue
        tset = set((m['title_stems'] or '').split())
        dset = set((m['disp_stems'] or '').split())
        matched = sorted(x for x in qset if any(t.startswith(x) for t in tset | dset))
        cover = len(matched) / max(1, len(qset))
        m = {k: v for k, v in m.items() if k not in ('title_stems', 'disp_stems')}
        out.append(dict(m, bm25=round(-h['score'], 4), coverage=round(cover, 3), matched_stems=matched,
                        score=round(0.6 * cover + 0.4 * min(1.0, -h['score'] / 25.0), 4)))
    out.sort(key=lambda x: -x['score'])
    return out[:limit]


def coverage(db) -> dict:
    q = db.scalar
    by_kind = {r['kind']: {'acts': r['n'], 'with_text': r['t']} for r in db.rows(
        'SELECT kind, count(*) n, sum(has_text) t FROM legal_acts GROUP BY kind')}
    return {'acts': int(q('SELECT count(*) FROM legal_acts') or 0), 'acts_with_text': int(q('SELECT count(*) FROM legal_acts WHERE has_text=1') or 0),
            'versions': int(q('SELECT count(*) FROM legal_act_versions') or 0),
            'acts_with_several_versions': int(q('SELECT count(*) FROM (SELECT act_id FROM legal_act_versions GROUP BY act_id HAVING count(*)>1)') or 0),
            'articles': int(q('SELECT count(*) FROM legal_articles') or 0),
            'provisions': int(q('SELECT count(*) FROM legal_provisions') or 0),
            'amendments': int(q('SELECT count(*) FROM legal_amendments') or 0),
            'relationships': int(q('SELECT count(*) FROM legal_relationships') or 0),
            'repealed_acts_registered': int(q("SELECT count(*) FROM legal_acts WHERE status_code IN (1, 9) OR status LIKE 'Втратив%'") or 0),
            'by_kind': by_kind,
            'editions_range': db.rows('SELECT min(edition_date) AS first, max(edition_date) AS last FROM legal_act_versions')[0],
            'note': 'Завантажено лише ті редакції, які імпортовано; для дат до найранішої редакції застосовність норми позначається '
                    'як невідома.'}


def build_relationships(db, *, nregs: list[str] | None = None) -> int:
    """Зв'язки між нормами: посилання в тексті статті на інші статті («статтею 38 цього Кодексу», «ч. 2 ст. 185 КК»)."""
    from .refs import ReferenceParser
    parser = ReferenceParser.from_db(db)
    q = ('SELECT a.id, a.article, l.nreg, av.text, av.act_version_id FROM legal_articles a JOIN legal_acts l ON l.id=a.act_id '
         'JOIN article_versions av ON av.article_id=a.id JOIN legal_act_versions v ON v.id=av.act_version_id AND v.is_current=1')
    args = []
    if nregs:
        q += f' WHERE l.nreg IN ({",".join("?" * len(nregs))})'
        args = list(nregs)
    n = 0
    with db.write() as c:
        for r in c.execute(q, args).fetchall():
            for ref in parser.parse(r['text'] or '', context_act=r['nreg']):
                if not ref.act_key or (ref.act_key == r['nreg'] and ref.article == r['article']):
                    continue
                c.execute('INSERT OR IGNORE INTO legal_relationships(from_article_id, to_act_key, to_article, to_part, kind, act_version_id, raw) '
                          'VALUES(?,?,?,?,?,?,?)', (r['id'], ref.act_key, ref.article, ref.part, 'references', r['act_version_id'],
                                                    ref.raw[:200]))
                n += 1
    return n


# ───────────────────────────── офіційне джерело: відкриті дані ВР (лише за дією користувача) ─────────────────────────────


def __getattr__(name):
    if name == 'RadaOpenData':          # мережевий конектор — в окремому модулі (лише за дією користувача)
        from .rada_fetch import RadaOpenData
        return RadaOpenData
    raise AttributeError(name)
