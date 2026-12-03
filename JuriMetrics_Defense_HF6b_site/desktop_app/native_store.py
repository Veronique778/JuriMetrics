"""Dependency-free, strictly local data access for the native Windows fallback.

Read an existing Django database using SQLite's read-only mode; NEVER run its
migrations, import data into its tables, or attempt to authenticate Django users.
Keep standalone records and Windows-user-local search history in a separate DB.
"""
from __future__ import annotations

from desktop_app.sqlite_session import transaction

import csv
import hashlib
from dataclasses import dataclass
from datetime import datetime
import io
import json
from pathlib import Path
import re
import sqlite3
import sys
from urllib.parse import urlsplit

from .runtime import profile_root, project_root

MAX_IMPORT_BYTES = 32 * 1024 * 1024
MAX_IMPORT_ROWS = 20_000
MAX_RESULT_ROWS = 5000
# The classic search must include a complete 20,000-row user import, not just
# the first 5,000 rows used for lightweight list previews.
MAX_SEARCH_ROWS = 50_000


@dataclass(frozen=True)
class Record:
    uid: str
    case_number: str = ''
    article: str = ''
    part: str = ''
    circumstances: str = ''
    outcome: str = ''
    date: str = ''
    court: str = ''
    url: str = ''
    verification: str = 'unverified'
    kind: str = 'import'
    # v20.2: поля спільного корпусу (autonomous_ai.sqlite3); для старих записів — порожні
    case_id: int = 0
    code: str = ''
    outcome_group: str = ''
    instance: str = ''
    doc_id: str = ''
    text_len: int = 0
    outcome_raw: str = ''

    @property
    def article_part(self) -> str:
        return self.part

    @property
    def court_name(self) -> str:
        return self.court


def safe_url(url: str) -> str:
    """Only allow plain public HTTP(S) references, not executable schemes."""
    if not url or len(url) > 1000 or any(ord(c) < 32 for c in url):
        return ''
    try:
        parsed = urlsplit(url)
        if parsed.scheme not in {'https', 'http'} or not parsed.hostname:
            return ''
        if parsed.username or parsed.password or parsed.port not in (None, 80, 443):
            return ''
        return url
    except ValueError:
        return ''


def value(row: dict, *names: str) -> str:
    lookup = {str(k).strip().lower(): v for k, v in row.items()}
    for key in names:
        x = lookup.get(key.lower())
        if x is not None and str(x).strip():
            return str(x).strip()[:12000]
    return ''


def parse_record(row: dict, index: int) -> Record:
    """Do not infer source verification from imported spreadsheet assertions."""
    return Record(
        uid=value(row, 'id', 'case_id', 'doc_id', 'source_identifier')[:160] or f'import-{index}',
        case_number=value(row, 'case_number', 'номер справи', 'справа', 'number')[:120],
        article=value(row, 'article', 'стаття', 'statute')[:100],
        part=value(row, 'article_part', 'part', 'частина')[:80],
        circumstances=value(row, 'circumstances', 'обставини', 'facts', 'text', 'опис')[:12000],
        outcome=value(row, 'outcome', 'result', 'результат', 'рішення')[:255],
        date=value(row, 'date', 'decision_date', 'adjudication_date', 'дата')[:32],
        court=value(row, 'court', 'court_name', 'суд')[:255],
        url=safe_url(value(row, 'url', 'link', 'source_url', 'doc_url', 'посилання')),
    )


def load_file(path: Path) -> list[Record]:
    path = Path(path)
    if not path.is_file() or path.stat().st_size > MAX_IMPORT_BYTES:
        raise ValueError('Файл не знайдено або він більший за 32 МБ.')
    extension = path.suffix.lower()
    if extension not in {'.csv', '.json', '.jsonl', '.xlsx'}:
        raise ValueError('Підтримуються CSV, JSON, JSONL або XLSX.')
    if extension == '.xlsx':
        try:
            from openpyxl import load_workbook
        except ImportError as exc:
            raise ValueError('Імпорт XLSX потребує openpyxl. Встанови додаткові desktop-залежності.') from exc
        book=load_workbook(path,read_only=True,data_only=True)
        try:
            sheet=book.active
            it=sheet.iter_rows(values_only=True)
            headings=[str(v or '').strip() for v in next(it, [])]
            if not headings: raise ValueError('У XLSX немає заголовків стовпців.')
            items=[]
            for index, values in enumerate(it,1):
                if index>MAX_IMPORT_ROWS: raise ValueError('Ліміт: 20 000 рядків.')
                record=parse_record(dict(zip(headings,values)),index)
                if record.case_number or record.article or record.circumstances: items.append(record)
            return items
        finally:
            book.close()
    try:
        content = path.read_text(encoding='utf-8-sig')
    except UnicodeDecodeError as exc:
        raise ValueError('Використовуй файл у кодуванні UTF-8.') from exc
    if extension == '.csv':
        try:
            dialect = csv.Sniffer().sniff(content[:8192], delimiters=',;\t')
            rows = csv.DictReader(io.StringIO(content), dialect=dialect)
        except csv.Error:
            rows = csv.DictReader(io.StringIO(content), delimiter=';')
    elif extension == '.jsonl':
        rows = (json.loads(line) for line in content.splitlines() if line.strip())
    else:
        payload = json.loads(content)
        rows = payload if isinstance(payload, list) else payload.get('records', []) if isinstance(payload, dict) else []
    records = []
    for i, row in enumerate(rows, start=1):
        if i > MAX_IMPORT_ROWS:
            raise ValueError('Максимум 20 000 записів за одне імпортування.')
        if not isinstance(row, dict):
            raise ValueError(f'Рядок {i} має бути об’єктом з полями.')
        record = parse_record(row, i)
        if record.case_number or record.article or record.circumstances:
            records.append(record)
    return records


from .native_workspace import WorkspaceMixin

class Store(WorkspaceMixin):
    def __init__(self, home: Path | None = None, root: Path | None = None):
        self.home = Path(home or profile_root())
        self.root = Path(root or project_root())
        self.home.mkdir(parents=True, exist_ok=True)
        self.local_db = self.home / 'native_records.sqlite3'
        self.django_db = self.home / 'db.sqlite3'
        with transaction(self.local_db) as db:
            db.execute('''CREATE TABLE IF NOT EXISTS standalone_records (
                id INTEGER PRIMARY KEY, collection TEXT NOT NULL, uid TEXT NOT NULL,
                case_number TEXT, article TEXT, part TEXT, circumstances TEXT,
                outcome TEXT, decision_date TEXT, court TEXT, source_url TEXT,
                UNIQUE(collection,uid))''')
            db.execute('''CREATE TABLE IF NOT EXISTS search_history (
                id INTEGER PRIMARY KEY, query TEXT NOT NULL, article TEXT NOT NULL,
                created_at TEXT NOT NULL, hit_count INTEGER NOT NULL)''')
            db.execute('CREATE INDEX IF NOT EXISTS history_created ON search_history(created_at DESC)')
        self._workspace_init()

    def import_records(self, path: Path) -> int:
        records = load_file(path)
        # (collection, uid) is unique in SQLite. Repeated source IDs previously
        # replaced one another with INSERT OR REPLACE while reporting an inflated
        # number of successfully imported decisions. Reject before modifying DB.
        seen: set[str] = set()
        for index, record in enumerate(records, 1):
            if record.uid in seen:
                raise ValueError(f'Дублікат ID «{record.uid}» у файлі (рядок даних {index}). '
                                 'Задайте окремий ID для кожного судового рішення.')
            seen.add(record.uid)
        collection = str(Path(path).resolve())
        with transaction(self.local_db) as db:
            # An import never touches or replaces the authoritative Django DB.
            db.execute('DELETE FROM standalone_records WHERE collection=?', (collection,))
            db.executemany('''INSERT OR REPLACE INTO standalone_records
                (collection,uid,case_number,article,part,circumstances,outcome,decision_date,court,source_url)
                VALUES(?,?,?,?,?,?,?,?,?,?)''', [
                (collection, r.uid, r.case_number, r.article, r.part, r.circumstances,
                 r.outcome, r.date, r.court, r.url) for r in records
            ])
        return len(records)

    def save_manual_record(self, *, case_number: str, article: str, circumstances: str,
                           outcome: str = '', date: str = '', court: str = '', url: str = '',
                           uid: str | None = None) -> str:
        """Manual CRUD operates only on standalone data; all records remain unverified."""
        if not circumstances.strip() or len(circumstances)>12000:
            raise ValueError('Потрібен опис обставин до 12 000 символів.')
        if not case_number.strip() and not article.strip():
            raise ValueError('Вкажи номер справи або статтю.')
        if date and not re.fullmatch(r'\d{4}-\d{2}-\d{2}', date):
            raise ValueError('Дата має бути у форматі РРРР-ММ-ДД.')
        from uuid import uuid4
        identifier = uid or str(uuid4())
        if not re.fullmatch(r'[a-zA-Z0-9-]{1,80}', identifier):
            raise ValueError('Некоректний ID.')
        with transaction(self.local_db) as db:
            db.execute("""INSERT INTO standalone_records(collection,uid,case_number,article,part,
                circumstances,outcome,decision_date,court,source_url) VALUES(?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(collection,uid) DO UPDATE SET case_number=excluded.case_number,
                article=excluded.article,circumstances=excluded.circumstances,outcome=excluded.outcome,
                decision_date=excluded.decision_date,court=excluded.court,source_url=excluded.source_url""",
                ('manual',identifier,case_number[:120],article[:100],'',circumstances.strip(),
                 outcome[:255],date[:32],court[:255],safe_url(url)))
        return identifier

    def delete_manual_record(self, uid: str):
        with transaction(self.local_db) as db:
            result=db.execute('DELETE FROM standalone_records WHERE collection=? AND uid=?', ('manual',uid))
            if not result.rowcount: raise ValueError('Не знайдено ручний запис (імпортовані і Django не видаляються).')

    def _local_records(self, *, max_rows: int | None = MAX_RESULT_ROWS) -> list[Record]:
        with transaction(self.local_db) as db:
            rows = db.execute('SELECT collection,uid,case_number,article,part,circumstances,'
                              'outcome,decision_date,court,source_url '
                              'FROM standalone_records ORDER BY id DESC'
                                + (' LIMIT ?' if max_rows is not None else ''),
                                (max_rows,) if max_rows is not None else ()).fetchall()
        return [Record(uid=f'local:{hashlib.sha256(r[0].encode()).hexdigest()[:12]}:{r[1]}', case_number=r[2] or '', article=r[3] or '',
                       part=r[4] or '', circumstances=r[5] or '', outcome=r[6] or '', date=r[7] or '',
                       court=r[8] or '', url=safe_url(r[9] or ''), kind='import')
                for idx, r in enumerate(rows)]

    def _django_records(self, *, max_rows: int | None = MAX_RESULT_ROWS) -> list[Record]:
        if not self.django_db.is_file():
            return []
        results: list[Record] = []
        try:
            with transaction(self.django_db.as_uri() + '?mode=ro', uri=True, timeout=1) as db:
                db.row_factory = sqlite3.Row
                tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                if 'decisions_courtdecision' in tables:
                    cols = {row[1] for row in db.execute('PRAGMA table_info(decisions_courtdecision)')}
                    required = {'id', 'case_number', 'article', 'article_part', 'circumstances',
                                'outcome', 'decision_date', 'court_name', 'source_url', 'verification_status'}
                    if required.issubset(cols):
                        extra_join = ''
                        extra_filter = ''
                        # Synthetic sources must not masquerade as real court records.
                        if 'sources_datasource' in tables and 'source_id' in cols:
                            source_cols = {row[1] for row in db.execute('PRAGMA table_info(sources_datasource)')}
                            if 'is_synthetic' in source_cols:
                                extra_join = ' LEFT JOIN sources_datasource src ON src.id=decisions_courtdecision.source_id '
                                extra_filter = ' WHERE COALESCE(src.is_synthetic, 0)=0 '
                        query = ("SELECT decisions_courtdecision.id,case_number,article,article_part,"
                                 "circumstances,outcome,decision_date,court_name,source_url,verification_status "
                                 "FROM decisions_courtdecision" + extra_join + extra_filter +
                                 " ORDER BY decision_date DESC" + (" LIMIT ?" if max_rows is not None else ""))
                        for row in db.execute(query, (max_rows,) if max_rows is not None else ()):
                            results.append(Record(uid=f'django:{row["id"]}', case_number=row['case_number'] or '',
                                article=row['article'] or '', part=row['article_part'] or '',
                                circumstances=row['circumstances'] or '', outcome=row['outcome'] or '',
                                date=row['decision_date'] or '', court=row['court_name'] or '',
                                url=safe_url(row['source_url'] or ''),
                                verification=row['verification_status'] or 'unverified', kind='django'))
                if 'legal_ai_legalrecord' in tables:
                    cols = {row[1] for row in db.execute('PRAGMA table_info(legal_ai_legalrecord)')}
                    needed = {'case_id','case_number','article','part','facts','outcome',
                              'decision_date','court','source_url','source_verified','is_synthetic'}
                    if needed.issubset(cols):
                        sql = ('SELECT case_id,case_number,article,part,facts,outcome,decision_date,'
                               'court,source_url,source_verified,is_synthetic FROM legal_ai_legalrecord '
                               'WHERE is_synthetic=0 ORDER BY decision_date DESC'
                               + (' LIMIT ?' if max_rows is not None else ''))
                        for row in db.execute(sql, (max_rows,) if max_rows is not None else ()):
                            results.append(Record(uid=f'legal:{row["case_id"]}', case_number=row['case_number'] or '',
                                article=row['article'] or '', part=row['part'] or '',
                                circumstances=row['facts'] or '', outcome=row['outcome'] or '',
                                date=row['decision_date'] or '', court=row['court'] or '',
                                url=safe_url(row['source_url'] or ''),
                                verification='source-checked' if row['source_verified'] else 'unverified',
                                kind='legal'))
        except (sqlite3.DatabaseError, OSError) as exc:
            raise RuntimeError('Неможливо прочитати наявну базу Django: ' + str(exc)) from exc
        return results

    def all_records(self, *, max_rows: int | None = MAX_RESULT_ROWS) -> list[Record]:
        return self._django_records(max_rows=max_rows) + self._local_records(max_rows=max_rows)

    def legacy_records_for_sync(self) -> list[Record]:
        """Read the complete legacy corpus without changing shared global limits.

        Synchronization runs in a worker thread; temporarily modifying a module
        global used by searches could lead to inconsistent results.
        """
        return self.all_records(max_rows=None)

    def legacy_fingerprint(self) -> str:
        """Відбиток старих джерел: змінюється після імпорту, ручного редагування чи видалення запису."""
        h = hashlib.sha256()
        with transaction(self.local_db) as db:
            # Hash the COMPLETE record, including text beyond the first 80 chars.
            # Previously a same-length edit in the middle of a decision left the
            # fingerprint unchanged, so AI could silently keep obsolete facts.
            for row in db.execute('SELECT collection,uid,case_number,article,part,circumstances,'
                                  'outcome,decision_date,court,source_url FROM standalone_records ORDER BY id'):
                payload = json.dumps(row, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
                h.update(len(payload).to_bytes(8, 'big'))
                h.update(payload)
        if self.django_db.is_file():
            # SQLite WAL transactions can change without changing the primary
            # database file until a checkpoint. Include live WAL bytes too.
            for name in (str(self.django_db), str(self.django_db) + '-wal'):
                path = Path(name)
                if path.is_file():
                    h.update(path.name.encode('utf-8'))
                    with path.open('rb') as source:
                        for chunk in iter(lambda: source.read(1024 * 1024), b''):
                            h.update(chunk)
        return h.hexdigest()

    def search(self, query: str = '', article: str = '', *, demo: bool = False, limit: int = 350) -> list[Record]:
        records = self.all_records(max_rows=MAX_SEARCH_ROWS)
        if demo:
            from jurimetrics_ai.legal24.synthetic_guard import forbid_synthetic
            forbid_synthetic(True, 'NativeStore.search(demo=True)')
            # Demo records are ONLY in-memory, never written to a real SQLite database.
            if str(self.root / 'apps') not in sys.path:
                sys.path.insert(0, str(self.root / 'apps'))
            from decisions.demo_v17 import DEMO_CASES
            records = [Record(uid=f'demo:{r.case_number}', case_number=r.case_number, article=r.article,
                              part=r.article_part, circumstances=r.circumstances, outcome=r.outcome,
                              date=str(r.decision_date), court=r.court_name, kind='DEMO') for r in DEMO_CASES]
        query = query.strip()[:2000]
        article = article.strip()[:100]
        if str(self.root / 'apps') not in sys.path:
            sys.path.insert(0, str(self.root / 'apps'))
        from decisions.preliminary_search import article_matches
        if query:
            # Reuse explainable Ukrainian/Russian search: synonym concepts, stems,
            # and fact-only similarity. Scores are NOT legal probabilities.
            from decisions.smart_search_v17 import rank_records
            results = rank_records(query, records, article=article, max_results=limit)
            return [hit.record for hit in results]
        filtered = [r for r in records if article_matches(r.article, article)]
        filtered.sort(key=lambda r: (r.date, r.case_number), reverse=True)
        return filtered[:limit]

    def save_history(self, query: str, article: str, count: int, user_id: int = 0) -> None:
        with transaction(self.local_db) as db:
            db.execute('INSERT INTO search_history(query,article,created_at,hit_count,user_id) VALUES(?,?,?,?,?)',
                       (query[:2000], article[:100], datetime.now().isoformat(timespec='seconds'), count, user_id))
            # v20.2: обмеження 300 записів — окремо для кожного акаунта (активність одного не стирає історію іншого)
            db.execute('DELETE FROM search_history WHERE user_id=? AND id NOT IN '
                       '(SELECT id FROM search_history WHERE user_id=? ORDER BY id DESC LIMIT 300)', (user_id, user_id))

    def history(self, user_id: int = 0) -> list[tuple]:
        with transaction(self.local_db) as db:
            return db.execute('SELECT created_at,query,article,hit_count FROM search_history WHERE user_id=? ORDER BY id DESC LIMIT 100', (user_id,)).fetchall()

    def clear_history(self, user_id: int = 0) -> None:
        with transaction(self.local_db) as db:
            db.execute('DELETE FROM search_history WHERE user_id=?', (user_id,))


def outcome_distribution(records: list[Record]) -> dict[str, int]:
    """Descriptive counts ONLY: not a legal inconsistency coefficient."""
    counts = {}
    for record in records:
        if record.kind == 'DEMO' or not record.outcome.strip():
            continue
        counts[record.outcome] = counts.get(record.outcome, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))
