"""JuriMetrics 23.0 — Full-Text Document Acquisition & Linking (універсальний імпорт повних текстів).

Приймає файл, теку або ZIP; формати TXT, RTF, HTML/HTM, DOCX, PDF (з текстовим шаром), XML, JSON/JSONL (у контейнерах
може бути багато документів). Кожен документ:
  1. декодується (UTF-8 / cp1251 / RTF \\'hh / \\uN), технічна розмітка прибирається;
  2. з тексту витягуються реквізити: номер справи, ID документа (якщо є), дата, суд, форма (вирок / рішення / постанова /
     ухвала / судовий наказ);
  3. зіставляється із записом ЄДРСР:
       • за ID документа (з назви файлу, поля контейнера або тексту) — і перевіряється узгодженість реквізитів;
       • без ID — лише за номером справи + датою (+ формою / судом); якщо кандидатів кілька або жодного — НЕ прив'язується;
  4. зберігається оригінал (байти, SHA-256) і нормалізований текст; той самий файл повторно не записується; інший текст для
     рішення, яке вже має текст, — конфлікт (не перезаписується без явного дозволу);
  5. оцінюється якість розпізнавання (обсяг, частка кирилиці, замінені символи, наявність резолютивної частини);
  6. результат кожного документа записується до журналу (import_errors) з причиною, чому його НЕ прив'язано, якщо так.

Статус перевірки прив'язки (text_link_checks.status):
  verified    — ID збігся І номер справи (та дата / форма, якщо є в тексті) узгоджуються з метаданими;
  partial     — ID збігся, але частину реквізитів у тексті не знайдено;
  mismatch    — реквізити суперечать метаданим (текст НЕ прив'язується);
  unverifiable— ні ID, ні однозначних реквізитів.
Тип джерела тексту: OFFICIAL_FULLTEXT (завантажено програмою з doc_url офіційних метаданих і перевірено),
VERIFIED_LOCAL_DOCUMENT (файл користувача, прив'язку перевірено), LOCAL_DOCUMENT (файл користувача, перевірка часткова).
"""
from __future__ import annotations

import hashlib
import io
import json
import random
import re
import zipfile
from pathlib import Path

from jurimetrics_ai.autonomous_engine.dates import extract_dates
from jurimetrics_ai.autonomous_engine.norms import parse_case_number

from .lawbase import now

TEXT_EXT = {'txt', 'rtf', 'html', 'htm', 'docx', 'pdf', 'xml', 'json', 'jsonl'}
MAX_MEMBER_BYTES = 64 * 1024 * 1024      # один документ / член архіву після розпакування
MAX_TOTAL_BYTES = 512 * 1024 * 1024      # усі документи одного імпорту з архівів (тримаються в пам'яті)
MAX_ZIP_DEPTH = 2                        # ZIP → ZIP → документи
_FORM_RE = re.compile(r"\b(ВИРОК|РІШЕННЯ|ПОСТАНОВА|УХВАЛА|ОКРЕМА\s+УХВАЛА|СУДОВИЙ\s+НАКАЗ|ДОДАТКОВЕ\s+РІШЕННЯ)\b")
_SPACED_FORM = re.compile(r"\b((?:В\s+И\s+Р\s+О\s+К)|(?:Р\s+І\s+Ш\s+Е\s+Н\s+Н\s+Я)|(?:П\s+О\s+С\s+Т\s+А\s+Н\s+О\s+В\s+А)|(?:У\s+Х\s+В\s+А\s+Л\s+А))\b")
_DOCID_TXT = re.compile(r"(?:ID|Id|id|ідентифікатор|реєстраційн\w+\s+номер)\s*(?:документа|рішення)?\s*[:№]?\s*(\d{6,10})")
_COURT_RE = re.compile(r"((?:[А-ЯІЇЄҐ][\w'’-]+\s+){0,4}(?:районн\w+|міськ\w+|міськрайонн\w+|окружн\w+|апеляційн\w+|господарськ\w+|"
                       r"адміністративн\w+|Верховн\w+|Вищ\w+|касаційн\w+)\s+(?:[\w'’-]+\s+){0,4}?суд\w*(?:\s+(?:міста|м\.|області|"
                       r"[А-ЯІЇЄҐ][\w'’-]+)){0,3})", re.U)
FORM_CANON = {'вирок': 'вирок', 'рішення': 'рішення', 'додаткове рішення': 'рішення', 'постанова': 'постанова', 'ухвала': 'ухвала',
              'окрема ухвала': 'ухвала', 'судовий наказ': 'судовий наказ'}
SOURCE_TYPES = {'official_metadata': 'OFFICIAL_METADATA', 'official_text': 'OFFICIAL_FULLTEXT', 'verified_local': 'VERIFIED_LOCAL_DOCUMENT',
                'user_text': 'LOCAL_DOCUMENT', 'legacy': 'LEGACY', 'synthetic': 'SYNTHETIC', 'manual': 'MANUAL'}


def source_type(data_level: str, text_level: str, link_status: str | None = None) -> str:
    """Видимий тип джерела запису (для інтерфейсу й експорту)."""
    if data_level == 'synthetic' or text_level == 'synthetic':
        return 'SYNTHETIC'
    if data_level == 'legacy' or text_level == 'legacy':
        return 'LEGACY'
    if text_level == 'official_text':
        # Аудит 2026-11-09: «офіційний» текст лише для запису з ОФІЦІЙНИМИ метаданими. Посилання od.reyestr у
        # неперевірених (manual) метаданих не робить документ офіційним — тип джерела визначає походження запису.
        return 'OFFICIAL_FULLTEXT' if data_level == 'official_metadata' else 'LOCAL_DOCUMENT'
    if text_level == 'user_text':
        return 'VERIFIED_LOCAL_DOCUMENT' if link_status in ('verified', 'manual_confirmed') else 'LOCAL_DOCUMENT'
    if data_level == 'official_metadata':
        return 'OFFICIAL_METADATA'
    return 'MANUAL'


def form_of(name: str | None) -> str:
    t = re.sub(r'\s+', ' ', (name or '').strip()).casefold()
    for k, v in FORM_CANON.items():
        if t.startswith(k):
            return v
    return t


_CASE_LABEL = re.compile(r'(?<![\w])[Сс]прав[аиі]\s*№\s*([0-9][0-9/\-.]*[0-9])')
_QUOTED_DAY = re.compile(r'[«"“”„]\s*(\d{1,2})\s*[»"“”]')


def extract_requisites(text: str) -> dict:
    head = (text or '')[:6000]
    out = {}
    # V25.1: номер СПРАВИ береться з явного «Справа №»; раніше перший знайдений номер у шапці (часто номер ПРОВАДЖЕННЯ,
    # якщо «Провадження № … Справа № …» стоять в одному рядку) хибно давав «mismatch» для справжнього тексту.
    lab = _CASE_LABEL.search(head)
    nums = parse_case_number(lab.group(1)) if lab else []
    nums = nums or parse_case_number(head)
    if nums:
        out['cause_num'] = nums[0]
    # V25.1: дата у форматі «"31" жовтня 2026 р.» (день у лапках) раніше не розпізнавалась
    head = _QUOTED_DAY.sub(r'\1', head)
    m = _DOCID_TXT.search(head)
    if m:
        out['doc_id'] = m.group(1)
    m = _FORM_RE.search(head) or _SPACED_FORM.search(head)
    if m:
        out['form'] = form_of(re.sub(r'\s+', '' if ' ' in m.group(1)[:3] else ' ', m.group(1)))
    ds = extract_dates(head[:2500], limit=5)
    if ds:
        out['date'] = ds[0].iso()
        out['dates'] = [d.iso() for d in ds]
    m = _COURT_RE.search(head)
    if m:
        out['court'] = re.sub(r'\s+', ' ', m.group(1)).strip()
    return out


def quality(text: str) -> dict:
    n = len(text or '')
    if not n:
        return {'score': 0.0, 'flags': ['порожній текст']}
    letters = sum(ch.isalpha() for ch in text)
    cyr = sum('Ѐ' <= ch <= 'ӿ' for ch in text)
    bad = text.count('�')
    flags = []
    if n < 400:
        flags.append('дуже короткий текст (<400 символів)')
    if letters and cyr / letters < 0.6:
        flags.append('мало кириличних літер — можливо, неправильне кодування або сканований PDF')
    if bad > 5:
        flags.append(f'замінені нерозпізнані символи: {bad}')
    if not re.search(r'(?:П\s*О\s*С\s*Т\s*А\s*Н\s*О\s*В\s*И\s*В|У\s*Х\s*В\s*А\s*Л\s*И\s*В|В\s*И\s*Р\s*І\s*Ш\s*И\s*В|ЗАСУДИВ|ПОСТАНОВИЛ|ВИРІШИЛ)',
                     text[-max(3000, n // 2):], re.I):
        flags.append('резолютивну частину не знайдено')
    score = max(0.0, 1.0 - 0.3 * len(flags))
    return {'score': round(score, 2), 'flags': flags, 'chars': n, 'cyrillic_share': round(cyr / letters, 3) if letters else 0}


def check_link(meta: dict, req: dict, *, by: str) -> dict:
    """Узгодженість реквізитів тексту з метаданими запису ЄДРСР (спільна для всіх шляхів прив'язки текстів)."""
    from jurimetrics_ai.legal22.opendata import norm_cause
    checks = {}
    if req.get('cause_num') and meta.get('cause_num'):
        checks['cause_num'] = norm_cause(req['cause_num']) == norm_cause(meta['cause_num'])
    if req.get('dates') and meta.get('adjudication_date'):
        checks['date'] = meta['adjudication_date'] in req['dates']
    if req.get('form') and meta.get('form'):
        checks['form'] = form_of(meta['form']) == req['form']
    if req.get('court') and meta.get('court'):
        # V25.1: порівняння основ (перші 6 літер), бо в тексті назва суду у родовому відмінку («Чернівецького апеляційного суду»)
        a = {w[:6] for w in re.findall(r'[А-ЯІЇЄҐа-яіїєґ]{5,}', req['court'].casefold())} - {'суддя', 'судді', 'складі'}
        b = {w[:6] for w in re.findall(r'[А-ЯІЇЄҐа-яіїєґ]{5,}', meta['court'].casefold())}
        checks['court'] = bool(a & b)
    if checks.get('cause_num') is False:
        status = 'mismatch'
    elif checks.get('date') is False:
        # Доопрацювання 2026-11-09: дата рішення в тексті суперечить офіційним метаданим → mismatch НЕЗАЛЕЖНО від збігу
        # номера справи чи форми (у справі буває кілька документів: інша дата = інший документ). Підтвердити такий текст
        # можна лише вручну (legal23.quarantine.review) із записом у журналі.
        status = 'mismatch'
    elif by == 'doc_id':
        if checks.get('cause_num') and checks.get('date', True) and checks.get('form', True):
            status = 'verified'
        elif not checks.get('cause_num') and checks.get('form') is False:
            # Аудит 2026-11-09: жодного реквізиту, що ПІДТВЕРДЖУЄ ідентичність (номера справи в тексті немає), і є
            # суперечність (дата або форма) — це не «частково перевірено», а ознака чужого тексту під цим ID.
            status = 'mismatch'
        else:
            status = 'partial'
    else:
        status = 'verified' if checks.get('cause_num') and checks.get('date') else 'unverifiable'
    return {'status': status, 'checks': checks}


def _decode(name: str, data: bytes) -> tuple[str, str]:
    from jurimetrics_ai.legal22.opendata import decode_document
    ext = name.rsplit('.', 1)[-1].casefold() if '.' in name else ''
    if ext == 'xml':
        try:
            import xml.etree.ElementTree as ET
            root = ET.fromstring(data)
            return ' '.join(t.strip() for t in root.itertext() if t.strip()), 'xml'
        except Exception:  # noqa: BLE001
            pass
    return decode_document(name, data)


def iter_documents(path) -> list[dict]:
    """Документи з файлу / теки / ZIP. Контейнери JSON / JSONL / XML можуть містити багато документів із полями ID."""
    p = Path(path)
    out = []

    def add_bytes(name: str, data: bytes, origin: str):
        ext = name.rsplit('.', 1)[-1].casefold() if '.' in name else ''
        if ext in ('json', 'jsonl'):
            try:
                txt = data.decode('utf-8-sig')
                items = [json.loads(x) for x in txt.splitlines() if x.strip()] if ext == 'jsonl' else json.loads(txt)
                items = items if isinstance(items, list) else items.get('documents') or items.get('items') or [items]
                for k, it in enumerate(items):
                    if not isinstance(it, dict):
                        continue
                    body = it.get('text') or it.get('content') or it.get('body') or it.get('full_text') or ''
                    if isinstance(body, str) and body.strip():
                        out.append({'name': f'{name}#{k}', 'origin': origin, 'data': body.encode('utf-8'), 'text': body,
                                    'hint': {kk: str(it[kk]) for kk in ('doc_id', 'id', 'cause_num', 'case_number', 'court',
                                                                         'adjudication_date', 'date') if it.get(kk)}})
                return
            except (ValueError, AttributeError):
                out.append({'name': name, 'origin': origin, 'data': data, 'error': 'неможливо розібрати JSON'})
                return
        if ext not in TEXT_EXT:
            out.append({'name': name, 'origin': origin, 'data': b'', 'error': f'формат .{ext or "?"} не підтримується (TXT, RTF, '
                                                                             f'HTML, DOCX, PDF, XML, JSON)'})
            return
        out.append({'name': name, 'origin': origin, 'data': data})

    budget = {'bytes': 0}

    def add_zip(zp: Path, data: bytes | None = None, depth: int = 0, label: str = ''):
        # Аудит 2026-11-09: архів читається в пам'ять, тому потрібні межі — інакше ZIP на 1 КБ із вкладеними архівами
        # розгортався в сотні МБ (ZIP-бомба) і міг вивести з ладу вікно програми. Пошкоджений / зашифрований архів —
        # зрозумілий запис у журналі, а не аварійне завершення всього імпорту.
        label = label or zp.name
        try:
            z = zipfile.ZipFile(io.BytesIO(data) if data is not None else zp)
        except (zipfile.BadZipFile, OSError, ValueError) as exc:
            out.append({'name': label, 'origin': label, 'data': b'', 'error': f'пошкоджений або непідтримуваний ZIP: {exc}'})
            return
        with z:
            for info in z.infolist():
                n = info.filename
                nn = n.replace('\\', '/')
                if info.is_dir() or nn.startswith('/') or re.match(r'^[A-Za-z]:', nn) or '..' in nn.split('/'):
                    continue
                origin = f'{label}/{n}'
                if info.flag_bits & 0x1:
                    out.append({'name': Path(nn).name, 'origin': origin, 'data': b'', 'error': 'зашифрований член архіву — пропущено'})
                    continue
                if info.file_size > MAX_MEMBER_BYTES:
                    out.append({'name': Path(nn).name, 'origin': origin, 'data': b'',
                                'error': f'член архіву {info.file_size / 2**20:.0f} МБ перевищує ліміт {MAX_MEMBER_BYTES // 2**20} МБ'})
                    continue
                if budget['bytes'] + info.file_size > MAX_TOTAL_BYTES:
                    out.append({'name': Path(nn).name, 'origin': origin, 'data': b'',
                                'error': f'перевищено загальний ліміт {MAX_TOTAL_BYTES // 2**20} МБ на один імпорт — решту '
                                         f'документів імпортуйте окремими частинами'})
                    continue
                if nn.lower().endswith('.zip'):
                    if depth >= MAX_ZIP_DEPTH:
                        out.append({'name': Path(nn).name, 'origin': origin, 'data': b'',
                                    'error': 'забагато вкладених ZIP-архівів — розпакуйте вручну'})
                        continue
                    try:
                        inner = z.read(info)
                    except (zipfile.BadZipFile, RuntimeError, OSError, ValueError) as exc:
                        out.append({'name': Path(nn).name, 'origin': origin, 'data': b'', 'error': f'член архіву не прочитано: {exc}'})
                        continue
                    add_zip(zp, inner, depth + 1, origin)
                    continue
                try:
                    payload = z.read(info)
                except (zipfile.BadZipFile, RuntimeError, OSError, ValueError) as exc:
                    out.append({'name': Path(nn).name, 'origin': origin, 'data': b'', 'error': f'член архіву не прочитано: {exc}'})
                    continue
                budget['bytes'] += len(payload)
                add_bytes(Path(nn).name, payload, origin)
    def add_file(f: Path):
        size = f.stat().st_size
        if size > MAX_MEMBER_BYTES:
            out.append({'name': f.name, 'origin': str(f), 'data': b'',
                        'error': f'файл {size / 2**20:.0f} МБ перевищує ліміт {MAX_MEMBER_BYTES // 2**20} МБ на один документ'})
            return
        if budget['bytes'] + size > MAX_TOTAL_BYTES:
            out.append({'name': f.name, 'origin': str(f), 'data': b'',
                        'error': f'перевищено загальний ліміт {MAX_TOTAL_BYTES // 2**20} МБ на один імпорт — решту документів '
                                 f'імпортуйте окремими частинами'})
            return
        data = f.read_bytes()
        budget['bytes'] += len(data)
        add_bytes(f.name, data, str(f))

    if p.is_dir():
        for f in sorted(p.rglob('*')):
            if f.is_file():
                if f.suffix.lower() == '.zip':
                    add_zip(f)
                else:
                    add_file(f)
    elif p.suffix.lower() == '.zip':
        add_zip(p)
    elif p.is_file():
        add_file(p)
    return out


class FullTextImporter:
    def __init__(self, corpus):
        self.corpus = corpus
        self.db = corpus.db

    def _candidates_by_requisites(self, req: dict) -> list[dict]:
        from jurimetrics_ai.legal22.opendata import norm_cause
        # Аудит 2026-11-09: без ID — лише номер справи + ДАТА. Самого номера справи недостатньо: у справі буває кілька
        # документів (ухвали, рішення, постанови), а в базі може бути лише один із них — тоді текст іншого документа
        # прив'язувався до чужого ID зі статусом «unverifiable».
        if not req.get('cause_num') or not req.get('date'):
            return []
        rows = self.db.rows('SELECT d.id, d.doc_id, d.cause_num, d.adjudication_date, d.has_text, d.data_level, jf.name AS form, '
                            'ct.name AS court FROM decisions d JOIN cases cs ON cs.id=d.case_id LEFT JOIN courts ct ON ct.id=d.court_id '
                            "LEFT JOIN dictionaries jf ON jf.kind='judgment_forms' AND jf.code=d.judgment_code "
                            'WHERE cs.cause_num_norm=?', (norm_cause(req['cause_num']),))
        if req.get('date'):
            same_day = [r for r in rows if r['adjudication_date'] == req['date']]
            rows = same_day
        if req.get('form') and len(rows) > 1:
            f = [r for r in rows if form_of(r['form']) == req['form']]
            rows = f or rows
        return rows

    def check_link(self, meta: dict, req: dict, *, by: str) -> dict:
        return check_link(meta, req, by=by)

    def run(self, path, *, replace: bool = False, official_download: bool = False, process: bool = True, cancel=None,
            progress=None, owner_id=None) -> dict:
        from jurimetrics_ai.legal22.opendata import store_text
        docs = iter_documents(path)
        rep = {'path': str(path), 'documents': len(docs), 'linked': 0, 'verified': 0, 'partial': 0, 'duplicates': 0,
               'conflicts': 0, 'mismatch': 0, 'ambiguous': 0, 'unmatched': 0, 'unsupported': 0, 'empty': 0, 'low_quality': 0,
               'items': []}
        with self.db.write() as c:
            job = c.execute("INSERT INTO import_jobs(kind, source_path, status, started_at, owner_id, note) VALUES(?,?,?,?,?,?)",
                            ('fulltext', str(path), 'running', now(), owner_id, 'імпорт повних текстів')).lastrowid
        linked_ids = []
        for i, d in enumerate(docs, 1):
            if cancel and cancel():
                rep['cancelled'] = True
                break
            item = {'file': d['name'], 'origin': d['origin']}
            if d.get('error'):
                item.update(result='unsupported', reason=d['error'])
                rep['unsupported'] += 1
                self._log(job, d, 'error', d['error'])
                rep['items'].append(item)
                continue
            text, enc = (d['text'], 'utf-8') if d.get('text') else _decode(d['name'], d['data'])
            if not text.strip():
                item.update(result='empty', reason='текст не видобуто (порожній або сканований без текстового шару)')
                rep['empty'] += 1
                self._log(job, d, 'error', item['reason'])
                rep['items'].append(item)
                continue
            req = extract_requisites(text)
            hint = d.get('hint') or {}
            ids = re.findall(r'(?<!\d)(\d{6,10})(?!\d)', Path(d['name'].split('#')[0]).stem)
            doc_id = hint.get('doc_id') or hint.get('id') or (ids[-1] if ids else None) or req.get('doc_id')
            if hint.get('cause_num') or hint.get('case_number'):
                req.setdefault('cause_num', hint.get('cause_num') or hint.get('case_number'))
            q = quality(text)
            item.update(requisites={k: v for k, v in req.items() if k != 'dates'}, quality=q)
            meta, by = None, ''
            if doc_id:
                rows = self.db.rows('SELECT d.id, d.doc_id, d.cause_num, d.adjudication_date, d.has_text, d.text_sha256, d.data_level, '
                                    'jf.name AS form, ct.name AS court FROM decisions d LEFT JOIN courts ct ON ct.id=d.court_id '
                                    "LEFT JOIN dictionaries jf ON jf.kind='judgment_forms' AND jf.code=d.judgment_code WHERE d.doc_id=?",
                                    (str(doc_id),))
                if rows:
                    meta, by = rows[0], 'doc_id'
            if meta is None:
                cands = self._candidates_by_requisites(req)
                if len(cands) == 1:
                    meta, by = cands[0], 'requisites'
                elif len(cands) > 1:
                    item.update(result='ambiguous', reason=f'за номером справи {req.get("cause_num")} і датою {req.get("date")} '
                                                           f'знайдено {len(cands)} рішень — документ не прив\'язано навмання',
                                candidates=[x['doc_id'] for x in cands[:10]])
                    rep['ambiguous'] += 1
                    self._log(job, d, 'warning', item['reason'])
                    rep['items'].append(item)
                    continue
            if meta is None:
                why = ('ID документа ' + str(doc_id) + ' відсутній у базі метаданих' if doc_id else
                       f'у назві файлу / тексті немає ID документа, а в тексті не знайдено дати рішення — за самим номером справи '
                       f'{req["cause_num"]} документ не прив\'язується (у справі може бути кілька документів)'
                       if req.get('cause_num') and not req.get('date') else
                       'у назві файлу / тексті немає ID документа, а номер справи й дата не дали однозначного збігу')
                item.update(result='unmatched', reason=why)
                rep['unmatched'] += 1
                self._log(job, d, 'warning', why)
                rep['items'].append(item)
                continue
            link = self.check_link(meta, req, by=by)
            item.update(decision_id=meta['id'], doc_id=meta['doc_id'], matched_by=by, link=link)
            if link['status'] == 'mismatch':
                item.update(result='mismatch', reason='реквізити тексту суперечать метаданим: ' + ', '.join(
                    k for k, v in link['checks'].items() if v is False))
                rep['mismatch'] += 1
                # доопрацювання 2026-11-09: файл не губиться — він у карантині до ручного рішення з обґрунтуванням
                from .quarantine import put
                with self.db.write() as c:
                    qid = put(c, meta['id'], d['data'], text, source='local_file', origin=d['origin'], encoding=enc,
                              mime=d['name'].rsplit('.', 1)[-1].casefold(),
                              intended_level='synthetic' if meta['data_level'] == 'synthetic' else 'user_text',
                              reason=item['reason'], checks=link['checks'], job_id=job,
                              provenance={'file': d['origin'], 'matched_by': by, 'imported_at': now()})
                item['quarantine_id'] = qid
                rep['quarantined'] = rep.get('quarantined', 0) + 1
                self._log(job, d, 'error', item['reason'] + f' — текст у карантині №{qid} (ручна перевірка)')
                self._record_check(meta['id'], None, link, item['reason'] + f'; карантин №{qid}')
                rep['items'].append(item)
                continue
            sha = hashlib.sha256(d['data']).hexdigest()
            if meta['has_text'] and meta.get('text_sha256') and meta['text_sha256'] != sha and not replace:
                item.update(result='conflict', reason='рішення вже має інший текст — не перезаписано (дозвольте заміну явно)')
                rep['conflicts'] += 1
                self._log(job, d, 'warning', item['reason'])
                rep['items'].append(item)
                continue
            level = 'synthetic' if meta['data_level'] == 'synthetic' else ('official_text' if official_download else 'user_text')
            with self.db.write() as c:
                new = store_text(c, meta['id'], d['data'], text, kind='full_text', origin=d['origin'], encoding=enc,
                                 mime=d['name'].rsplit('.', 1)[-1].casefold(), job_id=job, text_level=level,
                                 provenance={'file': d['origin'], 'matched_by': by, 'link_status': link['status'],
                                             'quality': q, 'imported_at': now()})
                sid = c.execute('SELECT id FROM source_documents WHERE decision_id=? AND sha256=?', (meta['id'], sha)).fetchone()
            if not new:
                item.update(result='duplicate', reason='той самий файл уже імпортовано')
                rep['duplicates'] += 1
                rep['items'].append(item)
                continue
            self._record_check(meta['id'], sid[0] if sid else None, link, f'прив\'язано за {by}')
            rep['linked'] += 1
            rep[link['status'] if link['status'] in ('verified', 'partial') else 'partial'] += 1
            if q['flags']:
                rep['low_quality'] += 1
            item.update(result='linked', source_type=source_type(meta['data_level'], level, link['status']))
            linked_ids.append(meta['id'])
            rep['items'].append(item)
            if progress and (i % 20 == 0 or i == len(docs)):
                progress({'stage': 'fulltext', 'done': i, 'total': len(docs)})
        with self.db.write() as c:
            c.execute("UPDATE import_jobs SET status=?, finished_at=?, inserted=?, duplicates=?, errors=?, warnings=? WHERE id=?",
                      ('cancelled' if rep.get('cancelled') else 'done', now(), rep['linked'], rep['duplicates'],
                       rep['mismatch'] + rep['unsupported'] + rep['empty'], rep['ambiguous'] + rep['unmatched'] + rep['conflicts'], job))
        rep['job_id'] = job
        if process and linked_ids:
            rep['pipeline'] = self.corpus.process(ids=linked_ids, workers=0)
        return rep

    def _log(self, job, d, severity, error):
        with self.db.write() as c:
            c.execute('INSERT INTO import_errors(job_id, severity, member, record_no, field, error, raw) VALUES(?,?,?,?,?,?,?)',
                      (job, severity, d['origin'][:300], None, 'fulltext', error[:1000], d['name'][:200]))

    def _record_check(self, did, sid, link, note):
        with self.db.write() as c:
            c.execute('INSERT INTO text_link_checks(decision_id, source_document_id, checked_at, status, checks, note) VALUES(?,?,?,?,?,?)',
                      (did, sid, now(), link['status'], json.dumps(link['checks'], ensure_ascii=False), note))


# ───────────────────────────── дослідницька вибірка для отримання текстів ─────────────────────────────
def make_sample(corpus, *, owner_id=None, categories=None, category_codes=None, years=None, courts=None, n: int = 50,
                seed: int = 23, strata: str = 'category', judgment_codes=None) -> dict:
    """Випадкова стратифікована вибірка рішень БЕЗ тексту з офіційним doc_url (для дозволеного отримання текстів
    або ручного пошуку). Визначення, зерно й склад вибірки зберігаються — експеримент відтворюваний."""
    where = ["d.data_level='official_metadata'", 'd.has_text=0', "d.doc_url IS NOT NULL", "d.doc_url != ''",
             "coalesce(d.reg_status,'active') != 'removed'"]
    args: list = []
    if categories:
        where.append(f'd.category IN ({",".join("?" * len(categories))})')
        args += list(categories)
    if category_codes:
        where.append(f'd.category_code IN ({",".join("?" * len(category_codes))})')
        args += list(category_codes)
    if years:
        where.append(f"substr(d.adjudication_date,1,4) IN ({','.join('?' * len(years))})")
        args += [str(y) for y in years]
    if courts:
        where.append(f'd.court_code IN ({",".join("?" * len(courts))})')
        args += list(courts)
    if judgment_codes:      # v23.1: лише вказані форми документів (напр. вирок / постанова / рішення для JM-Neural)
        where.append(f'd.judgment_code IN ({",".join("?" * len(judgment_codes))})')
        args += [str(x) for x in judgment_codes]
    w = ' AND '.join(where)
    pop = int(corpus.db.scalar(f'SELECT count(*) FROM decisions d WHERE {w}', args) or 0)
    col = {'category': 'd.category', 'year': "substr(d.adjudication_date,1,4)", 'court': 'd.court_code'}.get(strata, 'd.category')
    groups = corpus.db.rows(f'SELECT {col} AS g, count(*) AS k FROM decisions d WHERE {w} GROUP BY 1', args)
    rng = random.Random(seed)
    picked = []
    for g in groups:
        quota = max(1, round(n * g['k'] / pop)) if pop else 0
        # пропорційна квота; випадковий відбір через ROWID-зсуви без завантаження всієї множини в пам'ять
        ids = [r['id'] for r in corpus.db.rows(f'SELECT d.id FROM decisions d WHERE {w} AND {col} IS ? ORDER BY d.id', args + [g['g']])]
        picked += rng.sample(ids, min(quota, len(ids)))
    picked = picked[:n]
    key = [categories, category_codes, years, courts, n, seed, strata] + ([sorted(map(str, judgment_codes))] if judgment_codes else [])
    sid = 'TXT-' + hashlib.sha256(json.dumps(key, ensure_ascii=False, default=str).encode()).hexdigest()[:10]
    with corpus.db.write() as c:
        c.execute('INSERT OR REPLACE INTO research_samples(id, owner_id, created_at, definition, seed, n_population, n_sample, strata, note) '
                  'VALUES(?,?,?,?,?,?,?,?,?)', (sid, owner_id, now(), json.dumps({'categories': categories, 'category_codes': category_codes,
                                                                                   'years': years, 'courts': courts,
                                                                                   'judgment_codes': judgment_codes}, ensure_ascii=False),
                                                seed, pop, len(picked), strata, 'вибірка рішень без тексту для отримання повних текстів'))
        for did in picked:
            url = c.execute('SELECT doc_url FROM decisions WHERE id=?', (did,)).fetchone()[0]
            c.execute('INSERT OR IGNORE INTO text_acquisition_queue(sample_id, decision_id, doc_url, status, queued_at, owner_id) '
                      'VALUES(?,?,?,?,?,?)', (sid, did, url, 'queued', now(), owner_id))
    return {'sample_id': sid, 'population': pop, 'n': len(picked), 'seed': seed, 'strata': strata,
            'groups': {str(g['g']): g['k'] for g in groups}}


def run_queue(corpus, sample_id: str, *, limit: int = 100, opener=None, sleep=None, cancel=None, progress=None) -> dict:
    """Отримання текстів вибірки з офіційного сервера відкритих даних (doc_url) — лише за явною дією користувача:
    послідовно, пауза між запитами, зупинка на першій відмові (403 / 429 / CAPTCHA), без повторів і обходів.
    Після отримання — перевірка прив'язки реквізитів і обробка."""
    import time as _t

    from jurimetrics_ai.legal22.fetch import TextFetcher
    rows = corpus.db.rows("SELECT q.id, q.decision_id FROM text_acquisition_queue q JOIN decisions d ON d.id=q.decision_id "
                          "WHERE q.sample_id=? AND q.status IN ('queued','failed') AND d.has_text=0 ORDER BY q.id LIMIT ?",
                          (sample_id, limit))
    ids = [r['decision_id'] for r in rows]
    if not ids:
        return {'requested': 0, 'fetched': 0, 'note': 'черга порожня або всі тексти вже отримано'}
    kw = {'opener': opener} if opener is not None else {}
    if sleep is not None:
        kw['sleep'] = sleep
    rep = TextFetcher(corpus.db, **kw).run(ids, limit=limit, cancel=cancel, progress=progress)
    # Доопрацювання 2026-11-09: перевірка реквізитів виконується ДО збереження (TextFetcher); mismatch → карантин, а не
    # «офіційний текст із позначкою». Тут лише оновлюється стан черги.
    quarantined = {x['decision_id'] for x in rep.quarantined}
    verified = 0
    for did in ids:
        has_text = corpus.db.scalar('SELECT has_text FROM decisions WHERE id=?', (did,))
        with corpus.db.write() as c:
            if did in quarantined:
                c.execute("UPDATE text_acquisition_queue SET status='quarantined', done_at=?, link_status='mismatch' "
                          "WHERE sample_id=? AND decision_id=?", (now(), sample_id, did))
            elif has_text:
                st = rep.links.get(did, '')
                verified += st == 'verified'
                c.execute("UPDATE text_acquisition_queue SET status='done', done_at=?, link_status=? WHERE sample_id=? AND decision_id=?",
                          (now(), st, sample_id, did))
            else:
                c.execute("UPDATE text_acquisition_queue SET status='failed', attempts=attempts+1, error=? WHERE sample_id=? AND decision_id=?",
                          (rep.stopped or 'не отримано', sample_id, did))
    proc = corpus.process(ids=[i for i in ids], workers=0) if rep.fetched else None
    return {'requested': rep.requested, 'fetched': rep.fetched, 'verified_links': verified, 'quarantined': len(quarantined),
            'stopped': rep.stopped, 'failed': rep.failed[:20], 'pipeline': proc, 'at': _t.strftime('%Y-%m-%dT%H:%M:%S')}
