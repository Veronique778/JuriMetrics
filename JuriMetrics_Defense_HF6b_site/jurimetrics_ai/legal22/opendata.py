"""JuriMetrics 22.0 — імпорт офіційних відкритих даних ЄДРСР (ДСА України / data.gov.ua).

Фактична структура офіційного архіву (опис набору «Єдиний державний реєстр судових рішень», ДСА):
  edrsr_data_<рік>.zip →
    documents.csv          — метадані рішень: doc_id, court_code, judgment_code, justice_kind, category_code,
                             cause_num, adjudication_date, receipt_date, judge, doc_url, status, date_publ
                             (розділювач — табуляція, рядки в лапках, UTF-8);
    cause_categories.csv, courts.csv, instances.csv, judgment_forms.csv, justice_kinds.csv, regions.csv — довідники.
  Повні тексти в архіві НЕ містяться: ``doc_url`` вказує на файл тексту на сервері відкритих даних. Результат справи
  в метаданих відсутній — його можна визначити лише з тексту (резолютивної частини).

Імпорт: потоковий (без завантаження файлу в пам'ять), перевірка кодування, усунення повторів за ID документа і
контрольною сумою рядка, версії змінених записів, позначення вилучених (status=0) без видалення, журнал помилок,
прогрес, скасування, відновлення перерваного імпорту з місця зупинки (номер запису фіксується в тій самій транзакції,
що й дані), транзакційні пакети. Також: JSON / JSON Lines / XML із тими самими полями й текстові документи
(TXT / HTML / RTF / DOCX / PDF) для ручного додавання.

Нічого не генерується: відсутнє поле → NULL; некоректна дата → NULL + попередження в журналі імпорту.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import sys
import zipfile
import zlib
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Callable, Iterator

from . import categories as cats
from .schema import CorpusDB, now

csv.field_size_limit(min(sys.maxsize, 2 ** 31 - 1))

OFFICIAL_FIELDS = ('doc_id', 'court_code', 'judgment_code', 'justice_kind', 'category_code', 'cause_num', 'adjudication_date',
                   'receipt_date', 'judge', 'doc_url', 'status', 'date_publ')
DICTIONARY_FILES = {'cause_categories': 'cause_categories', 'courts': 'courts', 'instances': 'instances',
                    'judgment_forms': 'judgment_forms', 'justice_kinds': 'justice_kinds', 'regions': 'regions'}
SYNTHETIC_MARKER = 'SYNTHETIC_TEST_DATA'
REVIEW_URL = 'https://reyestr.court.gov.ua/Review/{doc_id}'
BATCH = 2000

ALIASES = {
    'doc_id': ('doc_id', 'document_id', 'docid', 'id_doc', 'id', 'reg_num', 'номер_документа', 'ідентифікатор'),
    'cause_num': ('cause_num', 'case_number', 'case_num', 'номер_справи', 'справа'),
    'court_code': ('court_code', 'court_id', 'код_суду'),
    'court_name': ('court_name', 'court', 'суд', 'назва_суду'),
    'judgment_code': ('judgment_code', 'judgment_form_code', 'form_code'),
    'judgment_name': ('judgment_form', 'judgment', 'форма_рішення', 'form'),
    'justice_kind': ('justice_kind', 'justice_kind_code'),
    'justice_kind_name': ('justice_kind_name', 'вид_судочинства', 'proceeding_type'),
    'category_code': ('category_code', 'cause_category', 'категорія_код'),
    'category_name': ('category_name', 'category', 'категорія'),
    'adjudication_date': ('adjudication_date', 'decision_date', 'date', 'дата_рішення', 'дата_ухвалення'),
    'receipt_date': ('receipt_date', 'дата_надходження'),
    'date_publ': ('date_publ', 'publication_date', 'дата_оприлюднення'),
    'judge': ('judge', 'суддя'),
    'doc_url': ('doc_url', 'url', 'link', 'посилання'),
    'status': ('status', 'статус'),
    'text': ('text', 'full_text', 'content', 'текст'),
    'instance_name': ('instance', 'instance_name', 'інстанція'),
}
_ALIAS_OF = {a: canon for canon, al in ALIASES.items() for a in al}


def _canon(name: str) -> str:
    n = (name or '').strip().strip('﻿').strip('"').casefold().replace(' ', '_').replace('-', '_')
    return _ALIAS_OF.get(n, n)


# ───────────────────────────── нормалізація значень ─────────────────────────────
_DATE_ISO = re.compile(r'^(\d{4})-(\d{2})-(\d{2})')
_DATE_UA = re.compile(r'^(\d{1,2})\.(\d{1,2})\.(\d{4})')


def parse_date(value: str) -> tuple[str | None, str]:
    """('YYYY-MM-DD' | None, проблема). Діапазон правдоподібності: 1991-01-01 … сьогодні + 1 рік."""
    v = (value or '').strip().strip('"')
    if not v:
        return None, ''
    m = _DATE_ISO.match(v)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    else:
        m = _DATE_UA.match(v)
        if not m:
            return None, f'нерозпізнаний формат дати «{v[:30]}»'
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
    try:
        dt = date(y, mo, d)
    except ValueError:
        return None, f'неіснуюча дата «{v[:30]}»'
    if dt < date(1991, 1, 1) or dt > date(date.today().year + 1, 12, 31):
        return None, f'неправдоподібна дата «{v[:30]}»'
    return dt.isoformat(), ''


def norm_cause(value: str) -> str:
    v = re.sub(r'\s+', '', (value or '').strip().strip('"'))
    v = v.replace('\\', '/').replace('–', '-').replace('—', '-')
    return v.casefold()


def instance_from_name(name: str) -> str | None:
    v = (name or '').casefold()
    if not v:
        return None
    if 'апеляц' in v:
        return 'appeal'
    if 'касац' in v or 'верховн' in v:
        return 'cassation'
    if 'перш' in v or 'місцев' in v:
        return 'first'
    return None


def row_checksum(values: dict) -> str:
    return hashlib.sha256('\x1f'.join(str(values.get(k) or '') for k in OFFICIAL_FIELDS).encode('utf-8')).hexdigest()


def review_url(doc_id: str, data_level: str | None = None) -> str | None:
    """Посилання на сторінку рішення в ЄДРСР — лише для справжнього числового ID і не для синтетичних / ручних записів
    (інакше синтетичний ID міг би вказати на чуже реальне рішення)."""
    if data_level in ('synthetic', 'manual'):
        return None
    return REVIEW_URL.format(doc_id=doc_id) if re.fullmatch(r'\d{5,12}', str(doc_id or '')) else None


# ───────────────────────────── джерело (ZIP / тека / файл) ─────────────────────────────
class Source:
    """Уніфікований доступ до членів архіву / файлів теки / одного файлу. Без розпакування на диск."""

    def __init__(self, path):
        self.path = Path(path)
        self.zip: zipfile.ZipFile | None = None
        if self.path.is_file() and zipfile.is_zipfile(self.path):
            self.zip = zipfile.ZipFile(self.path)
            self.members = sorted(i.filename for i in self.zip.infolist() if not i.is_dir() and not _unsafe(i.filename))
            self.unsafe = sorted(i.filename for i in self.zip.infolist() if _unsafe(i.filename))
        elif self.path.is_dir():
            self.members = sorted(str(p.relative_to(self.path)).replace('\\', '/') for p in self.path.rglob('*') if p.is_file())
            self.unsafe = []
        elif self.path.is_file():
            self.members = [self.path.name]
            self.unsafe = []
        else:
            raise FileNotFoundError(f'Файл або теку не знайдено: {self.path}')

    def close(self):
        if self.zip is not None:
            self.zip.close()
            self.zip = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def open(self, member: str):
        if self.zip is not None:
            return self.zip.open(member)
        if self.path.is_dir():
            return open(self.path / member, 'rb')
        return open(self.path, 'rb')

    def size(self, member: str) -> int:
        if self.zip is not None:
            return self.zip.getinfo(member).file_size
        p = self.path / member if self.path.is_dir() else self.path
        return p.stat().st_size

    def head(self, member: str, n: int = 65536) -> bytes:
        with self.open(member) as fh:
            return fh.read(n)


def _unsafe(name: str) -> bool:
    n = (name or '').replace('\\', '/')
    return n.startswith('/') or bool(re.match(r'^[A-Za-z]:', n)) or any(part == '..' for part in n.split('/'))


def detect_encoding(sample: bytes) -> str:
    if sample.startswith(b'\xef\xbb\xbf'):
        return 'utf-8-sig'
    try:
        sample.decode('utf-8')
        return 'utf-8'
    except UnicodeDecodeError as exc:
        # обрізаний багатобайтовий символ наприкінці вибірки — не помилка кодування
        if exc.start >= len(sample) - 3:
            return 'utf-8'
    try:
        txt = sample.decode('cp1251')
        if re.search('[А-Яа-яІіЇїЄєҐґ]', txt):
            return 'cp1251'
    except UnicodeDecodeError:
        pass
    return 'utf-8'


def sniff_delimiter(header_line: str) -> str:
    counts = {d: header_line.count(d) for d in ('\t', ';', ',', '|')}
    best = max(counts, key=counts.get)
    return best if counts[best] else ','


def _member_kind(member: str) -> str:
    base = Path(member).name.casefold()
    stem = base.rsplit('.', 1)[0]
    ext = base.rsplit('.', 1)[-1] if '.' in base else ''
    if SYNTHETIC_MARKER.casefold() in base.upper().casefold():
        return 'marker'
    if ext in ('csv', 'tsv', 'txt') and stem in DICTIONARY_FILES:
        return 'dict:' + DICTIONARY_FILES[stem]
    if ext in ('csv', 'tsv') and (stem.startswith('documents') or stem.startswith('edrsr')):
        return 'documents'
    if ext in ('csv', 'tsv'):
        return 'csv'
    if ext in ('json', 'jsonl', 'ndjson'):
        return 'json'
    if ext == 'xml':
        return 'xml'
    if ext in ('rtf', 'html', 'htm', 'doc', 'docx', 'pdf') or (ext == 'txt' and re.search(r'\d{5,12}', stem)):
        return 'text'
    if ext == 'zip':
        return 'nested_zip'
    return 'other'


@dataclass
class MemberInfo:
    member: str
    kind: str
    size: int
    encoding: str = ''
    delimiter: str = ''
    header: list = field(default_factory=list)
    canonical: list = field(default_factory=list)
    missing_official: list = field(default_factory=list)
    extra_fields: list = field(default_factory=list)
    sample: list = field(default_factory=list)
    note: str = ''


def fixtures_allowed() -> bool:
    """Тестові фікстури дозволені ЛИШЕ в ізольованому середовищі pytest.

    Потрібні одночасно: (1) змінна середовища ``JM_TEST_FIXTURES=1`` (її виставляє тільки ``conftest.py``)
    і (2) завантажений модуль ``pytest``. У релізі й у збірці EXE pytest відсутній, тому синтетичні архіви
    там неможливо імпортувати за жодних налаштувань користувача. Записи рівня ``synthetic`` усе одно
    виключаються з усіх дослідницьких вибірок (див. tests_verified_only)."""
    import os, sys
    return os.environ.get('JM_TEST_FIXTURES') == '1' and 'pytest' in sys.modules


def inspect_source(path) -> dict:
    """Структура джерела БЕЗ імпорту: члени, типи, кодування, розділювачі, заголовки, відсутні офіційні поля, зразки."""
    out = {'path': str(path), 'members': [], 'documents': [], 'dictionaries': [], 'texts': 0, 'synthetic': False,
           'official_format': False, 'warnings': []}
    with Source(path) as src:
        if src.unsafe:
            out['warnings'].append('Небезпечні шляхи в архіві пропущено: ' + ', '.join(src.unsafe[:5]))
        for m in src.members:
            kind = _member_kind(m)
            info = MemberInfo(m, kind, src.size(m))
            if kind == 'marker':
                out['synthetic'] = True
            elif kind in ('documents', 'csv') or kind.startswith('dict:'):
                head = src.head(m)
                info.encoding = detect_encoding(head)
                txt = head.decode(info.encoding, errors='replace')
                first = txt.splitlines()[0] if txt else ''
                info.delimiter = sniff_delimiter(first)
                rows = list(csv.reader(io.StringIO(txt), delimiter=info.delimiter, quotechar='"'))
                if rows:
                    info.header = [h.strip().strip('﻿') for h in rows[0]]
                    info.canonical = [_canon(h) for h in info.header]
                    info.sample = [dict(zip(info.header, r)) for r in rows[1:4] if len(r) == len(info.header)]
                if kind in ('documents', 'csv'):
                    info.missing_official = [f for f in OFFICIAL_FIELDS if f not in info.canonical]
                    info.extra_fields = [h for h, c in zip(info.header, info.canonical) if c not in OFFICIAL_FIELDS]
                    if kind == 'csv' and 'doc_id' in info.canonical:
                        info.kind = kind = 'documents'
                    if kind == 'documents':
                        out['documents'].append(m)
                else:
                    out['dictionaries'].append(m)
            elif kind == 'text':
                out['texts'] += 1
                continue
            elif kind == 'nested_zip':
                info.note = 'вкладений ZIP — розпакуйте його окремо й імпортуйте'
            out['members'].append(asdict(info))
    docs = [mi for mi in out['members'] if mi['kind'] == 'documents']
    out['official_format'] = bool(docs) and all(not mi['missing_official'] for mi in docs)
    if not docs and not out['dictionaries'] and not out['texts']:
        out['warnings'].append('Не знайдено файлів метаданих (documents.csv), довідників чи текстів рішень.')
    if docs and not out['official_format']:
        out['warnings'].append('Файл метаданих не містить усіх полів офіційного формату: ' +
                               ', '.join(sorted({f for mi in docs for f in mi['missing_official']})))
    return out


# ───────────────────────────── читання записів ─────────────────────────────
def _iter_csv(src: Source, member: str, *, encoding: str = '', counter: dict | None = None) -> Iterator[tuple[int, list, dict]]:
    """(номер запису від 1, оригінальні значення, {канонічне поле: значення}). Потоково."""
    enc = encoding or detect_encoding(src.head(member))
    raw = src.open(member)
    fh = io.TextIOWrapper(raw, encoding=enc, errors='replace', newline='')
    try:
        first = fh.readline()
        delim = sniff_delimiter(first)
        header = next(csv.reader([first], delimiter=delim, quotechar='"'))
        header = [h.strip().strip('﻿') for h in header]
        canon = [_canon(h) for h in header]
        reader = csv.reader(fh, delimiter=delim, quotechar='"')
        for i, row in enumerate(reader, 1):
            if not row or (len(row) == 1 and not row[0].strip()):
                continue
            if counter is not None:
                counter['bad_chars'] = sum(v.count('�') for v in row)
                counter['width'] = (len(row), len(header))
            yield i, row, {c: (row[j].strip() if j < len(row) else '') for j, c in enumerate(canon)}
    finally:
        fh.close()


def _iter_json(src: Source, member: str) -> Iterator[tuple[int, list, dict]]:
    head = src.head(member, 4096).lstrip()
    if member.lower().endswith(('.jsonl', '.ndjson')) or (head[:1] == b'{' and b'\n{' in src.head(member, 1 << 20)):
        fh = io.TextIOWrapper(src.open(member), encoding='utf-8', errors='replace')
        try:
            for i, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                yield i, [line], {_canon(k): ('' if v is None else str(v)) for k, v in obj.items()}
        finally:
            fh.close()
        return
    if src.size(member) > 300 * 1024 * 1024:
        raise ValueError('JSON-масив понад 300 МБ — збережіть дані як JSON Lines або CSV для потокового імпорту.')
    with src.open(member) as fh:
        data = json.loads(fh.read().decode('utf-8-sig', errors='replace'))
    if isinstance(data, dict):
        data = next((v for v in data.values() if isinstance(v, list)), [data])
    for i, obj in enumerate(data, 1):
        if isinstance(obj, dict):
            yield i, [json.dumps(obj, ensure_ascii=False)[:4000]], {_canon(k): ('' if v is None else str(v)) for k, v in obj.items()}


def _iter_xml(src: Source, member: str) -> Iterator[tuple[int, list, dict]]:
    import xml.etree.ElementTree as ET
    with src.open(member) as fh:
        depth, i = 0, 0
        for ev, el in ET.iterparse(fh, events=('start', 'end')):
            if ev == 'start':
                depth += 1
                continue
            depth -= 1
            if depth == 1:              # дочірній елемент кореня = запис
                rec = {_canon(k): v for k, v in el.attrib.items()}
                for ch in el:
                    rec[_canon(ch.tag)] = (ch.text or '').strip()
                i += 1
                yield i, [ET.tostring(el, encoding='unicode')[:4000]], rec
                el.clear()


# ───────────────────────────── результат ─────────────────────────────
@dataclass
class ImportResult:
    job_id: int = 0
    status: str = ''
    rows_done: int = 0
    inserted: int = 0
    updated: int = 0
    duplicates: int = 0
    removed: int = 0
    errors: int = 0
    warnings: int = 0
    dictionaries: dict = field(default_factory=dict)
    texts_attached: int = 0
    data_level: str = ''
    seconds: float = 0.0
    resumed_from: int = 0
    notes: list = field(default_factory=list)
    rows_read: int = 0                 # v22.1: прочитано рядків метаданих (включно з відфільтрованими)
    skipped_filter: int = 0            # v22.1: пропущено фільтром імпорту (вид судочинства / роки / категорії)
    filters: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class Cancelled(Exception):
    pass


def make_row_filter(filters: dict | None):
    """Фільтр рядків documents.csv за ОФІЦІЙНИМИ полями (justice_kind, adjudication_date, category_code)."""
    if not filters:
        return None
    jk = {str(x) for x in (filters.get('justice_kinds') or [])}
    years = {str(x) for x in (filters.get('years') or [])}
    cc = {str(x) for x in (filters.get('category_codes') or [])}
    if not (jk or years or cc):
        return None

    def ok(rec: dict) -> bool:
        if jk and (rec.get('justice_kind') or '').strip() not in jk:
            return False
        if cc and (rec.get('category_code') or '').strip() not in cc:
            return False
        if years:
            m = re.search(r'(?<!\d)((?:19|20)\d\d)(?!\d)', rec.get('adjudication_date') or '')   # ISO або ДД.ММ.РРРР
            if not m or m.group(1) not in years:
                return False
        return True
    return ok


def file_sha256(path: Path, progress=None) -> tuple[str, int]:
    h = hashlib.sha256()
    n = 0
    total = path.stat().st_size
    with open(path, 'rb') as fh:
        while True:
            b = fh.read(4 * 1024 * 1024)
            if not b:
                break
            h.update(b)
            n += len(b)
            if progress and total > 64 * 1024 * 1024:
                progress({'stage': 'checksum', 'done': n, 'total': total})
    return h.hexdigest(), n


def dir_sha256(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    n = 0
    for p in sorted(path.rglob('*')):
        if p.is_file():
            h.update(str(p.relative_to(path)).encode('utf-8'))
            st = p.stat()
            h.update(f'{st.st_size}:{int(st.st_mtime)}'.encode())
            n += st.st_size
    return h.hexdigest(), n


# ───────────────────────────── імпортер ─────────────────────────────
class OpenDataImporter:
    def __init__(self, db: CorpusDB):
        self.db = db

    # --- допоміжні ---
    def _job(self, job_id: int) -> dict | None:
        rows = self.db.rows('SELECT * FROM import_jobs WHERE id=?', (job_id,))
        return rows[0] if rows else None

    def resumable_jobs(self) -> list[dict]:
        return self.db.rows("SELECT * FROM import_jobs WHERE status IN ('running','cancelled','failed','interrupted') "
                            "ORDER BY id DESC LIMIT 20")

    def mark_interrupted(self) -> int:
        """Після аварійного завершення: задачі зі статусом running позначаються interrupted (їх можна продовжити)."""
        with self.db.write() as c:
            return c.execute("UPDATE import_jobs SET status='interrupted', note='процес було перервано (збій або закриття)' "
                             "WHERE status='running'").rowcount

    def run(self, path, *, resume_job: int | None = None, cancel: Callable[[], bool] | None = None,
            progress: Callable[[dict], None] | None = None, data_level: str | None = None, owner_id: int | None = None,
            source_url: str = '', batch: int = BATCH, keep_raw: bool = True, fail_after: int | None = None,
            filters: dict | None = None) -> ImportResult:
        """Імпорт джерела. ``fail_after`` — лише для тестів відновлення (штучний збій після N пакетів).

        ``filters`` (v22.1) — відбір рядків великого архіву: {'justice_kinds': [коди], 'years': [роки],
        'category_codes': [коди]}. Відфільтровані рядки не записуються й рахуються окремо (skipped_filter)."""
        import time
        t0 = time.perf_counter()
        path = Path(path)
        cancel = cancel or (lambda: False)
        res = ImportResult()
        structure = inspect_source(path)
        if (structure['synthetic'] or data_level == 'synthetic') and not fixtures_allowed():
            raise ValueError('Синтетичні архіви заборонені в робочому JuriMetrics. Використовуйте лише офіційні джерела.')
        # A matching CSV schema is NOT evidence of publisher provenance. A local ZIP can have
        # any columns; only a complete manifest produced during a user-initiated official download
        # may justify the `official_metadata` label. Direct importer calls obey this too.
        from .provenance import check_download_provenance
        evidence = check_download_provenance(path, source_url=source_url)
        level = 'synthetic' if structure['synthetic'] else ('official_metadata' if evidence['verified'] else 'manual')
        if data_level == 'synthetic':
            level = 'synthetic'
        elif data_level == 'official_metadata' and not evidence['verified']:
            level = 'manual'
        if level == 'official_metadata' and not structure['official_format']:
            level = 'manual'
        res.data_level = level
        sha, size = (dir_sha256(path) if path.is_dir() else file_sha256(path, progress))
        job = None
        if resume_job:
            job = self._job(resume_job)
            if job is None:
                raise ValueError(f'Задачу імпорту №{resume_job} не знайдено.')
            if job['source_sha256'] != sha:
                raise ValueError('Файл змінився після перерваного імпорту (інша контрольна сума) — почніть новий імпорт.')
            res.resumed_from = int(job['next_record'] or 0)
            try:
                filters = filters or json.loads(job['options'] or '{}').get('filters') or None
            except (TypeError, ValueError):
                pass
        res.filters = dict(filters or {})
        row_filter = make_row_filter(filters)
        provenance = {'file': str(path), 'sha256': sha, 'size': size, 'source_url': source_url,
                      'downloaded_by_program': bool(source_url), 'official_format': structure['official_format']}
        with self.db.write() as c:
            if job is None:
                cur = c.execute('INSERT INTO import_jobs(kind, source_path, source_sha256, source_size, status, started_at, structure, '
                                'options, owner_id) VALUES(?,?,?,?,?,?,?,?,?)',
                                ('opendata', str(path), sha, size, 'running', now(),
                                 json.dumps(structure, ensure_ascii=False)[:200000],
                                 json.dumps({'data_level': level, 'provenance': provenance, 'filters': res.filters},
                                            ensure_ascii=False), owner_id))
                job_id = cur.lastrowid
            else:
                job_id = job['id']
                c.execute("UPDATE import_jobs SET status='running', note=NULL WHERE id=?", (job_id,))
            self.db.audit('import_start', target=str(path), details={'job': job_id, 'resume': bool(job), 'level': level}, c=c)
        res.job_id = job_id
        if structure['synthetic']:
            res.notes.append('Джерело позначене як СИНТЕТИЧНЕ (файл-маркер) — записи матимуть рівень «synthetic».')
        if level == 'manual' and structure['documents']:
            res.notes.append('Структура CSV сама по собі НЕ підтверджує джерело: ' + evidence['reason'] +
                             '. Записи імпортовано як неперевірені локальні метадані, не як офіційні дані ДСА.')
        if not structure['official_format'] and structure['documents']:
            res.notes.append('Структура файлу метаданих відрізняється від офіційної: ' + '; '.join(structure['warnings']))
        try:
            with Source(path) as src:
                # 1. довідники (ідемпотентно, щоразу)
                for m in [mi['member'] for mi in structure['members'] if mi['kind'].startswith('dict:')]:
                    kind = _member_kind(m)[5:]
                    res.dictionaries[kind] = self._load_dictionary(src, m, kind, level)
                if res.dictionaries:
                    self._refresh_categories()
                # 2. метадані
                state = {'member': job['member'] if job else '', 'next': int(job['next_record'] or 0) if job else 0,
                         'batches': 0}
                docs = [mi['member'] for mi in structure['members'] if mi['kind'] == 'documents']
                plan = ([(m, _iter_csv) for m in docs] + [(m, _iter_json) for m in src.members if _member_kind(m) == 'json'] +
                        [(m, _iter_xml) for m in src.members if _member_kind(m) == 'xml'])
                start = 0
                if state['member']:
                    names = [m for m, _r in plan]
                    start = names.index(state['member']) if state['member'] in names else 0
                for idx, (m, reader) in enumerate(plan):
                    if idx < start:
                        continue            # уже повністю імпортовано в перерваній задачі
                    skip = state['next'] if m == state['member'] else 0
                    self._import_member(src, m, reader, job_id, level, owner_id, res, skip=skip, cancel=cancel,
                                        progress=progress, batch=batch, keep_raw=keep_raw, fail_after=fail_after, state=state,
                                        row_filter=row_filter)
                    state['member'], state['next'] = '', 0
                # 3. тексти рішень у тому самому джерелі
                text_members = [m for m in src.members if _member_kind(m) == 'text']
                if text_members:
                    att = TextAttacher(self.db).attach_members(src, text_members, job_id=job_id, cancel=cancel,
                                                               progress=progress, level_hint=level)
                    res.texts_attached = att['attached']
                    if att.get('mismatch') or att.get('conflicts') or att.get('too_large'):
                        res.notes.append(f'Тексти НЕ прив\'язано: реквізити суперечать метаданим — {len(att["mismatch"])}; '
                                         f'рішення вже має інший текст — {len(att["conflicts"])}; завеликі — {len(att["too_large"])}.')
            status = 'done'
        except Cancelled:
            status = 'cancelled'
            res.notes.append('Імпорт скасовано користувачем. Уже збережені пакети залишаються; імпорт можна продовжити.')
        except Exception as exc:  # noqa: BLE001 — фіксуємо у журналі задачі, піднімаємо далі
            with self.db.write() as c:
                c.execute("UPDATE import_jobs SET status='failed', finished_at=?, note=? WHERE id=?", (now(), str(exc)[:500], job_id))
                self.db.audit('import_failed', target=str(path), details={'job': job_id, 'error': str(exc)}, c=c)
            raise
        res.status = status
        res.seconds = round(time.perf_counter() - t0, 3)
        with self.db.write() as c:
            c.execute('UPDATE import_jobs SET status=?, finished_at=? WHERE id=?', (status, now(), job_id))
            j = dict(c.execute('SELECT * FROM import_jobs WHERE id=?', (job_id,)).fetchone())
            self.db.audit('import_' + status, target=str(path), details={'job': job_id, **{k: j[k] for k in (
                'rows_done', 'inserted', 'updated', 'duplicates', 'removed', 'errors', 'warnings')}}, c=c)
        for k in ('rows_done', 'inserted', 'updated', 'duplicates', 'removed', 'errors', 'warnings'):
            setattr(res, k, int(j[k] or 0))
        return res

    # --- довідники ---
    def _load_dictionary(self, src: Source, member: str, kind: str, level: str) -> int:
        rows, courts = [], []
        for _i, raw, rec in _iter_csv(src, member):
            if not raw:
                continue
            code = (raw[0] or '').strip()
            name = (rec.get('name') or (raw[1] if len(raw) > 1 else '') or '').strip()
            if not code:
                continue
            extra = {k: v for k, v in rec.items() if k not in ('name',) and v and v != code}
            rows.append((kind, code, name, json.dumps(extra, ensure_ascii=False) if extra else None, level))
            if kind == 'courts':
                # courts.csv: court_code, name, instance_code, region_code (за описом набору; спершу — за заголовком)
                inst = rec.get('instance_code') or (raw[2] if len(raw) > 2 else '')
                reg = rec.get('region_code') or (raw[3] if len(raw) > 3 else '')
                courts.append((code, name or None, (inst or '').strip() or None, (reg or '').strip() or None, level))
        with self.db.write() as c:
            c.executemany('INSERT INTO dictionaries(kind, code, name, extra, source) VALUES(?,?,?,?,?) ON CONFLICT(kind, code) '
                          'DO UPDATE SET name=excluded.name, extra=excluded.extra, source=excluded.source', rows)
            if courts:
                c.executemany('INSERT INTO courts(court_code, name, instance_code, region_code, source) VALUES(?,?,?,?,?) '
                              'ON CONFLICT(court_code) DO UPDATE SET name=excluded.name, instance_code=excluded.instance_code, '
                              'region_code=excluded.region_code, source=excluded.source', courts)
            if kind == 'cause_categories':
                c.executemany('INSERT INTO case_categories(category_code, name, source) VALUES(?,?,?) ON CONFLICT(category_code) '
                              'DO UPDATE SET name=excluded.name, source=excluded.source', [(r[1], r[2] or None, r[4]) for r in rows])
        return len(rows)

    def _refresh_categories(self) -> None:
        """Категорія (модуль) визначається за назвою виду судочинства з довідника, а інстанція — за довідником судів."""
        with self.db.write() as c:
            jk = {r['code']: r['name'] for r in c.execute("SELECT code, name FROM dictionaries WHERE kind='justice_kinds'")}
            for code, name in jk.items():
                key = cats.from_justice_kind_name(name)
                if key:
                    c.execute("UPDATE decisions SET category=?, category_basis=CASE WHEN data_level='official_metadata' "
                              "THEN 'офіційний довідник видів судочинства' ELSE 'довідник імпортованого набору' END "
                              "WHERE justice_kind_code=? AND (category IS NULL OR category_basis LIKE 'кодекс%' "
                              "OR category_basis LIKE 'назва%')", (key, code))
            inst = {r['code']: instance_from_name(r['name']) for r in
                    c.execute("SELECT code, name FROM dictionaries WHERE kind='instances'")}
            for code, val in inst.items():
                if val:
                    c.execute('UPDATE decisions SET instance=? WHERE instance IS NULL AND court_id IN '
                              '(SELECT id FROM courts WHERE instance_code=?)', (val, code))

    # --- метадані ---
    def _import_member(self, src, member, reader, job_id, level, owner_id, res, *, skip, cancel, progress, batch, keep_raw,
                       fail_after, state, row_filter=None):
        buf: list[tuple[int, list, dict]] = []
        counter: dict = {}
        it = reader(src, member, counter=counter) if reader is _iter_csv else reader(src, member)
        last_no = skip
        for rec_no, raw, rec in it:
            if rec_no <= skip:
                continue
            res.rows_read += 1
            if row_filter is not None and not row_filter(rec):
                res.skipped_filter += 1
                last_no = rec_no
                if res.skipped_filter % 50000 == 0:
                    if progress:
                        progress({'stage': 'metadata', 'member': member, 'record': last_no, 'skipped_filter': res.skipped_filter})
                    if cancel():
                        raise Cancelled()
                continue
            if counter.get('bad_chars'):
                rec['_bad_chars'] = counter['bad_chars']
            if counter.get('width') and counter['width'][0] != counter['width'][1]:
                rec['_width'] = counter['width']
            buf.append((rec_no, raw, rec))
            last_no = rec_no
            if len(buf) >= batch:
                self._flush(buf, member, job_id, level, owner_id, keep_raw)
                state['batches'] += 1
                buf = []
                if progress:
                    j = self._job(job_id)
                    progress({'stage': 'metadata', 'member': member, 'record': last_no, 'inserted': j['inserted'],
                              'duplicates': j['duplicates'], 'updated': j['updated'], 'errors': j['errors'],
                              'read': res.rows_read, 'skipped_filter': res.skipped_filter})
                if fail_after is not None and state['batches'] >= fail_after:
                    raise RuntimeError('штучний збій для перевірки відновлення імпорту')
                if cancel():
                    raise Cancelled()
        if buf:
            self._flush(buf, member, job_id, level, owner_id, keep_raw)
        if progress:
            progress({'stage': 'metadata_done', 'member': member, 'record': last_no})

    def _flush(self, buf, member, job_id, level, owner_id, keep_raw) -> None:
        ts = now()
        errors: list[tuple] = []
        prepared = []
        for rec_no, raw, rec in buf:
            doc_id = re.sub(r'\s+', '', rec.get('doc_id') or '')
            if rec.get('_width'):
                errors.append((job_id, 'warning', member, rec_no, '', f'кількість полів {rec["_width"][0]} ≠ заголовку '
                                                                       f'{rec["_width"][1]}', '\t'.join(raw)[:1000]))
            if rec.get('_bad_chars'):
                errors.append((job_id, 'warning', member, rec_no, '', f'некоректне кодування: {rec["_bad_chars"]} символ(ів) '
                                                                       'замінено', '\t'.join(raw)[:1000]))
            if not doc_id:
                text = rec.get('text') or ''
                if text.strip():
                    doc_id = 'manual:' + hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]
                else:
                    errors.append((job_id, 'error', member, rec_no, 'doc_id', 'відсутній ідентифікатор документа — запис пропущено',
                                   '\t'.join(raw)[:1000]))
                    continue
            vals = {k: (rec.get(k) or '').strip() for k in OFFICIAL_FIELDS}
            vals['doc_id'] = doc_id
            dates = {}
            for f in ('adjudication_date', 'receipt_date', 'date_publ'):
                d, problem = parse_date(vals[f])
                dates[f] = d
                if problem:
                    errors.append((job_id, 'warning', member, rec_no, f, problem, vals[f][:100]))
            st = vals['status']
            reg_status = 'removed' if st == '0' else ('active' if st == '1' else None)
            raw_blob = zlib.compress(json.dumps({'member': member, 'record': rec_no, 'values': raw},
                                                ensure_ascii=False).encode('utf-8'), 6) if keep_raw else None
            prepared.append((rec_no, doc_id, vals, dates, reg_status, row_checksum(vals), raw_blob, rec))
        with self.db.write() as c:
            ids = [p[1] for p in prepared]
            existing = {}
            for i in range(0, len(ids), 900):
                part = ids[i:i + 900]
                for r in c.execute(f'SELECT id, doc_id, row_checksum, version, raw_meta, data_level, reg_status, import_job_id, '
                                   f'has_text, text_sha256 FROM decisions WHERE doc_id IN ({",".join("?" * len(part))})', part):
                    existing[r['doc_id']] = dict(r)
            court_ids = self._ensure_courts(c, {(p[2]['court_code'] or None, (p[7].get('court_name') or '').strip() or None)
                                                for p in prepared})
            jk_names = {r['code']: r['name'] for r in c.execute("SELECT code, name FROM dictionaries WHERE kind='justice_kinds'")}
            inst_names = {r['court_code']: instance_from_name(r['iname'] or '') for r in c.execute(
                "SELECT courts.court_code, d.name AS iname FROM courts LEFT JOIN dictionaries d ON d.kind='instances' "
                "AND d.code=courts.instance_code")}
            case_ids = self._ensure_cases(c, {(norm_cause(p[2]['cause_num']), p[2]['cause_num']) for p in prepared
                                              if p[2]['cause_num']}, ts)
            ins, upd, dup, removed = [], 0, 0, 0
            seen_in_batch = set()
            # Аудит 2026-11-09: текст із поля запису можна прив'язувати ЛИШЕ до запису, рядок якого справді застосовано.
            # Раніше текст повторного рядка (той самий doc_id, інша справа) ставав поточним текстом першого запису.
            text_ok: set = set()
            for rec_no, doc_id, vals, dates, reg_status, chk, raw_blob, rec in prepared:
                old = existing.get(doc_id)
                if doc_id in seen_in_batch or (old is not None and old.get('import_job_id') == job_id
                                               and old['row_checksum'] != chk):
                    # повтор у межах того самого файлу / задачі імпорту (зокрема в іншому пакеті з BATCH рядків) — перший
                    # рядок лишається, повтор не змінює ні метаданих, ні тексту
                    dup += 1
                    errors.append((job_id, 'info', member, rec_no, 'doc_id', 'повтор ID документа в межах файлу — пропущено', doc_id))
                    continue
                seen_in_batch.add(doc_id)
                text_ok.add(rec_no)
                court_id = court_ids.get((vals['court_code'] or None, (rec.get('court_name') or '').strip() or None))
                jk = vals['justice_kind']
                cat = cats.from_justice_kind_name(jk_names.get(jk, '') or rec.get('justice_kind_name', ''))
                basis = ('офіційний довідник видів судочинства' if level == 'official_metadata' else 'довідник імпортованого набору') if cat else None
                instance = inst_names.get(vals['court_code']) or instance_from_name(rec.get('instance_name', ''))
                case_id = case_ids.get(norm_cause(vals['cause_num'])) if vals['cause_num'] else None
                row = (doc_id, case_id, court_id, vals['court_code'] or None, vals['judgment_code'] or None, jk or None,
                       vals['category_code'] or None, cat or None, basis, instance, vals['cause_num'] or None,
                       dates['adjudication_date'], dates['receipt_date'], dates['date_publ'], vals['judge'] or None,
                       vals['doc_url'] or None, reg_status, level, chk, raw_blob, job_id, ts, ts, owner_id)
                old = existing.get(doc_id)
                if old is None:
                    ins.append(row)
                    if reg_status == 'removed':
                        removed += 1
                    continue
                if old['row_checksum'] == chk:
                    # Only after an independently recorded official download + byte-for-byte matching
                    # metadata may an old manual import be promoted. Never replace its full text.
                    if level == 'official_metadata' and old['data_level'] == 'manual':
                        c.execute('INSERT INTO decision_versions(decision_id, version, row_checksum, raw_meta, fields, replaced_at, '
                                  'job_id, reason) VALUES(?,?,?,?,?,?,?,?)',
                                  (old['id'], old['version'], old['row_checksum'], old['raw_meta'], None, ts, job_id,
                                   'підтверджено походження ідентичних метаданих із відкритого ресурсу ДСА'))
                        c.execute("UPDATE decisions SET data_level='official_metadata', import_job_id=?, updated_at=?, "
                                  "category_basis=CASE WHEN category IS NOT NULL THEN 'офіційний довідник видів судочинства' "
                                  "ELSE category_basis END, version=version+1 WHERE id=?", (job_id, ts, old['id']))
                        upd += 1
                    else:
                        dup += 1
                    continue
                if old['data_level'] in ('manual', 'synthetic') and level == 'official_metadata':
                    errors.append((job_id, 'warning', member, rec_no, 'doc_id', f'ID {doc_id} уже належить запису рівня '
                                   f'«{old["data_level"]}» — офіційний рядок не перезаписує його мовчки; запис пропущено', ''))
                    text_ok.discard(rec_no)
                    continue
                # змінений запис: попередня версія зберігається, потім оновлення
                c.execute('INSERT INTO decision_versions(decision_id, version, row_checksum, raw_meta, fields, replaced_at, job_id, '
                          'reason) VALUES(?,?,?,?,?,?,?,?)', (old['id'], old['version'], old['row_checksum'], old['raw_meta'],
                                                             None, ts, job_id, 'оновлено новим рядком відкритих даних'))
                c.execute('UPDATE decisions SET case_id=?, court_id=?, court_code=?, judgment_code=?, justice_kind_code=?, '
                          'category_code=?, category=coalesce(?, category), category_basis=coalesce(?, category_basis), '
                          'instance=coalesce(?, instance), cause_num=?, adjudication_date=?, receipt_date=?, date_publ=?, judge=?, '
                          'doc_url=?, reg_status=?, row_checksum=?, raw_meta=?, import_job_id=?, updated_at=?, version=version+1 '
                          'WHERE id=?', (case_id, court_id, row[3], row[4], row[5], row[6], row[7], row[8], row[9], row[10],
                                         row[11], row[12], row[13], row[14], row[15], reg_status, chk, raw_blob, job_id, ts,
                                         old['id']))
                upd += 1
                if reg_status == 'removed' and old['reg_status'] != 'removed':
                    removed += 1
            if ins:
                c.executemany('INSERT INTO decisions(doc_id, case_id, court_id, court_code, judgment_code, justice_kind_code, '
                              'category_code, category, category_basis, instance, cause_num, adjudication_date, receipt_date, '
                              'date_publ, judge, doc_url, reg_status, data_level, row_checksum, raw_meta, import_job_id, imported_at, '
                              'updated_at, owner_id) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)', ins)
            # тексти, що прийшли в самому записі (JSON / XML / CSV з полем text)
            for rec_no, doc_id, vals, dates, reg_status, chk, raw_blob, rec in prepared:
                text = rec.get('text') or ''
                if text.strip() and rec_no in text_ok:
                    cur = c.execute('SELECT id, has_text, text_sha256 FROM decisions WHERE doc_id=?', (doc_id,)).fetchone()
                    did = cur[0]
                    sha = hashlib.sha256(text.encode('utf-8')).hexdigest()
                    if cur['has_text'] and cur['text_sha256'] != sha:
                        # інший текст уже прив'язано (напр. перевірений повний текст) — без явного дозволу не замінюємо
                        errors.append((job_id, 'warning', member, rec_no, 'text', 'рішення вже має інший повний текст — текст '
                                       'із цього рядка НЕ замінив його (конфлікт; замініть явно в «Повні тексти»)', doc_id))
                        continue
                    store_text(c, did, text.encode('utf-8'), text, kind='full_text', origin=f'{member}#{rec_no}', encoding='utf-8',
                               mime='text/plain', job_id=job_id, text_level='synthetic' if level == 'synthetic' else 'user_text',
                               provenance={'note': 'текст у полі запису імпортованого файлу'})
            if errors:
                c.executemany('INSERT INTO import_errors(job_id, severity, member, record_no, field, error, raw) '
                              'VALUES(?,?,?,?,?,?,?)', errors)
            n_err = sum(1 for e in errors if e[1] == 'error')
            n_warn = sum(1 for e in errors if e[1] == 'warning')
            c.execute('UPDATE import_jobs SET rows_done=rows_done+?, inserted=inserted+?, updated=updated+?, duplicates=duplicates+?, '
                      'removed=removed+?, errors=errors+?, warnings=warnings+?, member=?, next_record=? WHERE id=?',
                      (len(buf), len(ins), upd, dup, removed, n_err, n_warn, member, buf[-1][0], job_id))

    @staticmethod
    def _ensure_courts(c, keys: set) -> dict:
        out = {}
        for code, name in keys:
            if code:
                c.execute('INSERT OR IGNORE INTO courts(court_code, name, source) VALUES(?,?,?)', (code, name, 'decisions'))
                r = c.execute('SELECT id, name FROM courts WHERE court_code=?', (code,)).fetchone()
                if name and not r['name']:
                    c.execute('UPDATE courts SET name=? WHERE id=?', (name, r['id']))
                out[(code, name)] = r['id']
            elif name:
                r = c.execute('SELECT id FROM courts WHERE court_code IS NULL AND name=?', (name,)).fetchone()
                out[(code, name)] = r['id'] if r else c.execute('INSERT INTO courts(name, source) VALUES(?,?)',
                                                                (name, 'decisions')).lastrowid
        return out

    @staticmethod
    def _ensure_cases(c, keys: set, ts: str) -> dict:
        rows = sorted(keys)
        c.executemany('INSERT OR IGNORE INTO cases(cause_num_norm, cause_num, created_at) VALUES(?,?,?)',
                      [(k, v, ts) for k, v in rows])
        out = {}
        norms = [k for k, _ in rows]
        for i in range(0, len(norms), 900):
            part = norms[i:i + 900]
            for r in c.execute(f'SELECT id, cause_num_norm FROM cases WHERE cause_num_norm IN ({",".join("?" * len(part))})', part):
                out[r[1]] = r[0]
        return out


# ───────────────────────────── тексти ─────────────────────────────
def store_text(c, decision_id: int, raw: bytes, text: str, *, kind: str, origin: str, encoding: str, mime: str, job_id=None,
               text_level: str, provenance: dict | None = None) -> bool:
    """Зберегти первинний документ (оригінальні байти, zlib) і витягнутий текст. Повертає True, якщо це новий документ."""
    sha = hashlib.sha256(raw).hexdigest()
    exists = c.execute('SELECT id FROM source_documents WHERE decision_id=? AND sha256=?', (decision_id, sha)).fetchone()
    if exists:
        return False
    c.execute('INSERT INTO source_documents(decision_id, kind, origin, sha256, size, encoding, mime, content, compressed, text, '
              'retrieved_at, import_job_id, provenance) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)',
              (decision_id, kind, origin, sha, len(raw), encoding, mime, zlib.compress(raw, 6), 1, text, now(), job_id,
               json.dumps(provenance or {}, ensure_ascii=False)))
    c.execute("UPDATE decisions SET has_text=1, text_len=?, text_sha256=?, text_level=?, pipeline_state='pending', "
              "pipeline_version=NULL, updated_at=? WHERE id=?", (len(text), sha, text_level, now(), decision_id))
    return True


def original_bytes(db: CorpusDB, source_id: int) -> bytes:
    with db.read() as c:
        r = c.execute('SELECT content, compressed FROM source_documents WHERE id=?', (source_id,)).fetchone()
    if r is None:
        raise KeyError(source_id)
    return zlib.decompress(r['content']) if r['compressed'] else r['content']


_MIME = {'rtf': 'application/rtf', 'html': 'text/html', 'htm': 'text/html', 'txt': 'text/plain', 'docx':
         'application/vnd.openxmlformats-officedocument.wordprocessingml.document', 'pdf': 'application/pdf', 'doc': 'application/msword'}


def decode_document(name: str, data: bytes) -> tuple[str, str]:
    """(текст, кодування/спосіб). RTF (cp1251 \\'hh, \\uN), HTML, TXT (UTF-8 / cp1251), DOCX, PDF (якщо є pypdf)."""
    from jurimetrics_ai.autonomous_engine.importer import bytes_to_text
    ext = name.rsplit('.', 1)[-1].casefold() if '.' in name else ''
    if ext in ('txt', 'csv'):
        enc = detect_encoding(data[:65536])
        return data.decode(enc, errors='replace'), enc
    text = bytes_to_text(name, data)
    return text, {'rtf': 'rtf', 'html': 'html', 'htm': 'html', 'docx': 'docx', 'pdf': 'pdf'}.get(ext, 'auto')


class TextAttacher:
    """Прив'язка повних текстів (файли, названі за ID документа ЄДРСР) до наявних метаданих."""

    def __init__(self, db: CorpusDB):
        self.db = db

    def attach(self, path, *, cancel=None, progress=None, job_id=None) -> dict:
        with Source(path) as src:
            members = [m for m in src.members if _member_kind(m) == 'text']
            return self.attach_members(src, members, job_id=job_id, cancel=cancel, progress=progress)

    def attach_members(self, src: Source, members: list[str], *, job_id=None, cancel=None, progress=None,
                       level_hint: str = '') -> dict:
        # Аудит 2026-11-09: раніше текст прив'язувався лише за числом у назві файлу — без перевірки реквізитів і з мовчазною
        # заміною вже наявного (зокрема перевіреного) тексту. Тепер — та сама перевірка, що й у «Повних текстах» v23:
        # суперечність номера справи / дати / форми → не прив'язується; інший текст для рішення з текстом → конфлікт.
        from jurimetrics_ai.legal23.fulltext import MAX_MEMBER_BYTES, check_link, extract_requisites
        cancel = cancel or (lambda: False)
        out = {'attached': 0, 'same': 0, 'unmatched': [], 'empty': [], 'mismatch': [], 'conflicts': [], 'too_large': [],
               'total': len(members)}
        for i, m in enumerate(members, 1):
            if cancel():
                raise Cancelled()
            mid = re.findall(r'\d{5,12}', Path(m).stem)
            if not mid:
                out['unmatched'].append(m)
                continue
            doc_id = mid[-1]
            with self.db.read() as c:
                r = c.execute('SELECT d.id, d.doc_id, d.data_level, d.cause_num, d.adjudication_date, d.has_text, d.text_sha256, '
                              "jf.name AS form, ct.name AS court FROM decisions d LEFT JOIN courts ct ON ct.id=d.court_id "
                              "LEFT JOIN dictionaries jf ON jf.kind='judgment_forms' AND jf.code=d.judgment_code WHERE d.doc_id=?",
                              (doc_id,)).fetchone()
            if r is None:
                out['unmatched'].append(m)
                continue
            if src.size(m) > MAX_MEMBER_BYTES:
                out['too_large'].append(m)
                continue
            with src.open(m) as fh:
                data = fh.read()
            text, enc = decode_document(m, data)
            if not text.strip():
                out['empty'].append(m)
                continue
            link = check_link(dict(r), extract_requisites(text), by='doc_id')
            if link['status'] == 'mismatch':
                out['mismatch'].append(m)
                from jurimetrics_ai.legal23.quarantine import put as quarantine_put
                why = 'реквізити тексту суперечать метаданим: ' + ', '.join(k for k, v in link['checks'].items() if v is False)
                with self.db.write() as c:
                    qid = quarantine_put(c, r['id'], data, text, source='attach', origin=f'{src.path.name}/{m}', encoding=enc,
                                         mime=_MIME.get(m.rsplit('.', 1)[-1].casefold(), 'application/octet-stream'),
                                         intended_level='synthetic' if (r['data_level'] == 'synthetic' or level_hint == 'synthetic')
                                         else 'user_text', reason=why, checks=link['checks'], job_id=job_id,
                                         provenance={'file': str(src.path), 'member': m})
                    c.execute('INSERT INTO text_link_checks(decision_id, source_document_id, checked_at, status, checks, note) '
                              'VALUES(?,?,?,?,?,?)', (r['id'], None, now(), 'mismatch', json.dumps(link['checks'], ensure_ascii=False),
                                                      f'не прив\'язано: {why} ({m}); карантин №{qid}'))
                continue
            sha = hashlib.sha256(data).hexdigest()
            if r['has_text'] and r['text_sha256'] != sha:
                out['conflicts'].append(m)
                continue
            level = 'synthetic' if (r['data_level'] == 'synthetic' or level_hint == 'synthetic') else 'user_text'
            with self.db.write() as c:
                new = store_text(c, r['id'], data, text, kind='full_text', origin=f'{src.path.name}/{m}', encoding=enc,
                                 mime=_MIME.get(m.rsplit('.', 1)[-1].casefold(), 'application/octet-stream'), job_id=job_id,
                                 text_level=level, provenance={'file': str(src.path), 'member': m, 'link_status': link['status'],
                                                               'note': 'файл користувача; ID документа взято з назви файлу'})
                if new:
                    sid = c.execute('SELECT id FROM source_documents WHERE decision_id=? AND sha256=?', (r['id'], sha)).fetchone()
                    c.execute('INSERT INTO text_link_checks(decision_id, source_document_id, checked_at, status, checks, note) '
                              'VALUES(?,?,?,?,?,?)', (r['id'], sid[0] if sid else None, now(), link['status'],
                                                      json.dumps(link['checks'], ensure_ascii=False),
                                                      'прив\'язано за ID у назві файлу (TextAttacher)'))
            out['attached' if new else 'same'] += 1
            if progress and (i % 50 == 0 or i == len(members)):
                progress({'stage': 'texts', 'done': i, 'total': len(members)})
        return out


def import_documents(db: CorpusDB, files: list, *, owner_id: int | None, private: bool = True, synthetic: bool = False,
                     progress=None, cancel=None) -> dict:
    """Ручне додавання документів (TXT / RTF / HTML / DOCX / PDF). Реквізити згодом витягає конвеєр — з позначкою «auto»."""
    cancel = cancel or (lambda: False)
    out = {'added': 0, 'duplicates': 0, 'empty': [], 'ids': []}
    for i, f in enumerate(files, 1):
        if cancel():
            raise Cancelled()
        p = Path(f)
        data = p.read_bytes()
        text, enc = decode_document(p.name, data)
        if not text.strip():
            out['empty'].append(p.name)
            continue
        sha = hashlib.sha256(data).hexdigest()
        m = re.findall(r'\d{6,12}', p.stem)
        doc_id = ('synthetic:' if synthetic else 'manual:') + sha[:16]
        level = 'synthetic' if synthetic else 'manual'
        with db.write() as c:
            r = c.execute('SELECT id FROM decisions WHERE doc_id=?', (doc_id,)).fetchone()
            if r:
                out['duplicates'] += 1
                out['ids'].append(r[0])
                continue
            did = c.execute('INSERT INTO decisions(doc_id, data_level, text_level, imported_at, updated_at, owner_id, legacy_ref) '
                            'VALUES(?,?,?,?,?,?,?)', (doc_id, level, level, now(), now(), owner_id if private else None,
                                                     ('можливий ID ЄДРСР у назві файлу: ' + m[-1]) if m else None)).lastrowid
            store_text(c, did, data, text, kind='manual_upload', origin=str(p), encoding=enc,
                       mime=_MIME.get(p.suffix.lstrip('.').casefold(), 'application/octet-stream'), text_level=level,
                       provenance={'file': p.name, 'note': 'додано вручну'})
            db.audit('manual_document', user_id=owner_id, target=doc_id, details={'file': p.name, 'private': private}, c=c)
        out['added'] += 1
        out['ids'].append(did)
        if progress:
            progress({'stage': 'documents', 'done': i, 'total': len(files)})
    return out
