"""Локальне сховище автономного AI (SQLite, лише стандартна бібліотека).

Окремий файл бази (autonomous_ai.sqlite3) у профілі користувача — старі таблиці програми не
змінюються. Таблиці:
  ae_cases            рішення (повний текст, метадані, профіль, статус перевірки, походження)
  ae_case_concepts    індекс понять (концепт → справи, зі статусом)
  ae_postings/ae_terms власний інвертований індекс для BM25
  ae_vectors / ae_ri  вектори семантичної моделі (Random Indexing)
  ae_import_batches / ae_import_events — історія імпорту
  ae_sessions / ae_messages / ae_saved — діалоги, історія і збережене (окремо для кожного акаунта)
  ae_annotations      експертна розмітка пар
  ae_models / ae_evaluations — версії навченої моделі та їх оцінки
"""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterable, Iterator

from .norms import normalize_case_number

SCHEMA_VERSION = 2  # v20.3: ae_migrations, ae_case_qualifiers, ae_sources (лише нові таблиці — наявні дані не змінюються)
VERIFICATION_LEVELS = ('unverified', 'source_linked', 'source_checked', 'expert_verified')
VERIFICATION_UK = {
    'unverified': 'не перевірено', 'source_linked': 'є посилання на першоджерело',
    'source_checked': 'звірено з першоджерелом', 'expert_verified': 'перевірено експертом', 'demo': 'ДЕМО (синтетичні)',
}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS ae_meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS ae_cases(
  id INTEGER PRIMARY KEY,
  doc_id TEXT, case_number TEXT NOT NULL DEFAULT '', case_number_norm TEXT NOT NULL DEFAULT '',
  court TEXT NOT NULL DEFAULT '', judge TEXT NOT NULL DEFAULT '', decision_date TEXT NOT NULL DEFAULT '',
  instance TEXT NOT NULL DEFAULT '', proceeding TEXT NOT NULL DEFAULT '', form TEXT NOT NULL DEFAULT '',
  primary_code TEXT NOT NULL DEFAULT '', primary_article TEXT NOT NULL DEFAULT '', primary_part TEXT NOT NULL DEFAULT '',
  articles_json TEXT NOT NULL DEFAULT '[]',
  outcome_code TEXT NOT NULL DEFAULT 'unknown', outcome_group TEXT NOT NULL DEFAULT 'unknown',
  outcome_ground TEXT NOT NULL DEFAULT '', outcome_confidence TEXT NOT NULL DEFAULT 'low', outcome_field TEXT NOT NULL DEFAULT '',
  source_url TEXT NOT NULL DEFAULT '', source_name TEXT NOT NULL DEFAULT '', license TEXT NOT NULL DEFAULT '',
  verification TEXT NOT NULL DEFAULT 'unverified', is_demo INTEGER NOT NULL DEFAULT 0,
  text TEXT NOT NULL DEFAULT '', text_sha TEXT NOT NULL DEFAULT '', text_len INTEGER NOT NULL DEFAULT 0,
  profile_json TEXT NOT NULL DEFAULT '{}', profile_version INTEGER NOT NULL DEFAULT 0,
  fact_len INTEGER NOT NULL DEFAULT 0, legacy_uid TEXT NOT NULL DEFAULT '', import_batch INTEGER,
  meta_json TEXT NOT NULL DEFAULT '{}',
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS ae_cases_docid ON ae_cases(doc_id) WHERE doc_id IS NOT NULL AND doc_id <> '';
CREATE INDEX IF NOT EXISTS ae_cases_num ON ae_cases(case_number_norm);
CREATE INDEX IF NOT EXISTS ae_cases_art ON ae_cases(primary_article, primary_part);
CREATE INDEX IF NOT EXISTS ae_cases_date ON ae_cases(decision_date);
CREATE INDEX IF NOT EXISTS ae_cases_sha ON ae_cases(text_sha);
CREATE INDEX IF NOT EXISTS ae_cases_url ON ae_cases(source_url);
CREATE INDEX IF NOT EXISTS ae_cases_legacy ON ae_cases(legacy_uid);
CREATE TABLE IF NOT EXISTS ae_case_concepts(case_id INTEGER NOT NULL, concept TEXT NOT NULL, polarity INTEGER NOT NULL,
  source TEXT NOT NULL DEFAULT '', PRIMARY KEY(case_id, concept)) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS ae_cc_concept ON ae_case_concepts(concept, polarity);
CREATE TABLE IF NOT EXISTS ae_postings(term TEXT NOT NULL, case_id INTEGER NOT NULL, tf INTEGER NOT NULL,
  PRIMARY KEY(term, case_id)) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS ae_post_case ON ae_postings(case_id);
CREATE TABLE IF NOT EXISTS ae_terms(term TEXT PRIMARY KEY, df INTEGER NOT NULL) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS ae_vectors(case_id INTEGER PRIMARY KEY, model TEXT NOT NULL, vec BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS ae_ri(term TEXT PRIMARY KEY, freq INTEGER NOT NULL, vec BLOB NOT NULL) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS ae_import_batches(id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL DEFAULT 0,
  source TEXT NOT NULL, kind TEXT NOT NULL, license TEXT NOT NULL DEFAULT '', notes TEXT NOT NULL DEFAULT '',
  started_at TEXT NOT NULL, finished_at TEXT, added INTEGER NOT NULL DEFAULT 0, updated INTEGER NOT NULL DEFAULT 0,
  duplicates INTEGER NOT NULL DEFAULT 0, skipped INTEGER NOT NULL DEFAULT 0, errors INTEGER NOT NULL DEFAULT 0,
  status TEXT NOT NULL DEFAULT 'running');
CREATE TABLE IF NOT EXISTS ae_import_events(id INTEGER PRIMARY KEY, batch_id INTEGER NOT NULL, case_id INTEGER,
  action TEXT NOT NULL, detail TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS ae_ie_batch ON ae_import_events(batch_id);
CREATE INDEX IF NOT EXISTS ae_ie_case ON ae_import_events(case_id);
CREATE TABLE IF NOT EXISTS ae_sessions(id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, title TEXT NOT NULL,
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL, archived INTEGER NOT NULL DEFAULT 0);
CREATE INDEX IF NOT EXISTS ae_sess_user ON ae_sessions(user_id, updated_at);
CREATE TABLE IF NOT EXISTS ae_messages(id INTEGER PRIMARY KEY, session_id INTEGER NOT NULL, user_id INTEGER NOT NULL,
  role TEXT NOT NULL, content TEXT NOT NULL, payload_json TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS ae_msg_sess ON ae_messages(session_id, id);
CREATE INDEX IF NOT EXISTS ae_msg_user ON ae_messages(user_id, id);
CREATE TABLE IF NOT EXISTS ae_saved(id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, kind TEXT NOT NULL,
  title TEXT NOT NULL, ref TEXT NOT NULL DEFAULT '', payload_json TEXT NOT NULL DEFAULT '{}', note TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS ae_saved_user ON ae_saved(user_id, kind, id);
CREATE TABLE IF NOT EXISTS ae_annotations(id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, case_a INTEGER NOT NULL,
  case_b INTEGER NOT NULL, comparability INTEGER NOT NULL, facts INTEGER, evidence INTEGER, procedure INTEGER,
  norm_same INTEGER, note TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
  UNIQUE(user_id, case_a, case_b));
CREATE TABLE IF NOT EXISTS ae_models(id INTEGER PRIMARY KEY, name TEXT NOT NULL, version TEXT NOT NULL,
  user_id INTEGER NOT NULL DEFAULT 0, status TEXT NOT NULL DEFAULT 'candidate', weights_json TEXT NOT NULL,
  metrics_json TEXT NOT NULL DEFAULT '{}', data_json TEXT NOT NULL DEFAULT '{}', notes TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS ae_evaluations(id INTEGER PRIMARY KEY, model_id INTEGER, kind TEXT NOT NULL,
  metrics_json TEXT NOT NULL, report TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS ae_migrations(id INTEGER PRIMARY KEY, kind TEXT NOT NULL, status TEXT NOT NULL,
  started_at TEXT NOT NULL, finished_at TEXT, app_version TEXT NOT NULL DEFAULT '', backups_json TEXT NOT NULL DEFAULT '[]',
  details_json TEXT NOT NULL DEFAULT '{}', error TEXT NOT NULL DEFAULT '');
CREATE TABLE IF NOT EXISTS ae_case_qualifiers(case_id INTEGER NOT NULL, concept TEXT NOT NULL, qualifier TEXT NOT NULL,
  PRIMARY KEY(case_id, concept)) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS ae_cq_concept ON ae_case_qualifiers(concept, qualifier);
CREATE TABLE IF NOT EXISTS ae_sources(id INTEGER PRIMARY KEY, batch_id INTEGER, kind TEXT NOT NULL, uri TEXT NOT NULL,
  sha256 TEXT NOT NULL DEFAULT '', size INTEGER NOT NULL DEFAULT 0, retrieved_at TEXT NOT NULL, license TEXT NOT NULL DEFAULT '',
  checks_json TEXT NOT NULL DEFAULT '{}');
CREATE INDEX IF NOT EXISTS ae_src_batch ON ae_sources(batch_id);
"""

CASE_COLUMNS = ('id', 'doc_id', 'case_number', 'case_number_norm', 'court', 'judge', 'decision_date', 'instance',
                'proceeding', 'form', 'primary_code', 'primary_article', 'primary_part', 'articles_json', 'outcome_code',
                'outcome_group', 'outcome_ground', 'outcome_confidence', 'outcome_field', 'source_url', 'source_name',
                'license', 'verification', 'is_demo', 'text_sha', 'text_len', 'profile_version', 'fact_len', 'legacy_uid',
                'import_batch', 'meta_json', 'created_at', 'updated_at')


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec='seconds')


class Storage:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.RLock()
        self._local = threading.local()
        with self._write_lock:
            self._conn().executescript(_SCHEMA)
        with self.tx() as db:
            row = db.execute("SELECT value FROM ae_meta WHERE key='schema_version'").fetchone()
            if row is None:
                db.execute("INSERT INTO ae_meta(key,value) VALUES('schema_version',?)", (str(SCHEMA_VERSION),))
            elif int(row[0] or 0) < SCHEMA_VERSION:
                # лише нові порожні таблиці (CREATE … IF NOT EXISTS вище) — наявні рядки не змінюються
                db.execute("UPDATE ae_meta SET value=? WHERE key='schema_version'", (str(SCHEMA_VERSION),))

    # --- з'єднання ------------------------------------------------------------------------------
    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, 'conn', None)
        if conn is None:
            conn = sqlite3.connect(str(self.path), timeout=30, check_same_thread=True, isolation_level=None)
            conn.row_factory = sqlite3.Row
            conn.execute('PRAGMA journal_mode=WAL')
            conn.execute('PRAGMA synchronous=NORMAL')
            conn.execute('PRAGMA foreign_keys=ON')
            conn.execute('PRAGMA busy_timeout=30000')
            self._local.conn = conn
        return conn

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        """Транзакція запису. Вкладена транзакція — SAVEPOINT (v20.3): помилка всередині відкочує лише її частину,
        тож у великій транзакції (міграція) не лишається напівзаписаних справ."""
        with self._write_lock:
            db = self._conn()
            depth = getattr(self._local, 'depth', 0)
            sp = f'jm_sp{depth}'
            db.execute('BEGIN IMMEDIATE' if depth == 0 else f'SAVEPOINT {sp}')
            self._local.depth = depth + 1
            try:
                yield db
            except BaseException:
                self._local.depth = depth
                if depth == 0:
                    db.execute('ROLLBACK')
                else:
                    db.execute(f'ROLLBACK TO {sp}')
                    db.execute(f'RELEASE {sp}')
                raise
            self._local.depth = depth
            db.execute('COMMIT' if depth == 0 else f'RELEASE {sp}')

    def read(self) -> sqlite3.Connection:
        return self._conn()

    def close(self) -> None:
        conn = getattr(self._local, 'conn', None)
        if conn is not None:
            conn.close()
            self._local.conn = None

    def get_meta(self, key: str, default: str = '') -> str:
        row = self.read().execute('SELECT value FROM ae_meta WHERE key=?', (key,)).fetchone()
        return row[0] if row else default

    def set_meta(self, key: str, value: str, db: sqlite3.Connection | None = None) -> None:
        sql = 'INSERT INTO ae_meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value'
        if db is not None:
            db.execute(sql, (key, value))
        else:
            with self.tx() as d:
                d.execute(sql, (key, value))

    # --- справи -----------------------------------------------------------------------------------
    def find_duplicate(self, db: sqlite3.Connection, *, doc_id: str, url: str, text_sha: str,
                       case_number_norm: str, decision_date: str, court: str) -> tuple[int, str] | None:
        if doc_id:
            row = db.execute("SELECT id FROM ae_cases WHERE doc_id=? AND doc_id <> ''", (doc_id,)).fetchone()
            if row:
                return row[0], 'однаковий ID рішення ЄДРСР'
        if url:
            row = db.execute('SELECT id FROM ae_cases WHERE source_url=?', (url,)).fetchone()
            if row:
                return row[0], 'однакове посилання на джерело'
        if text_sha:
            row = db.execute('SELECT id FROM ae_cases WHERE text_sha=?', (text_sha,)).fetchone()
            if row:
                return row[0], 'ідентичний текст'
        if case_number_norm and decision_date and court:
            row = db.execute('SELECT id FROM ae_cases WHERE case_number_norm=? AND decision_date=? AND lower(court)=lower(?)',
                             (case_number_norm, decision_date, court)).fetchone()
            if row:
                return row[0], 'однакові номер справи, дата і суд'
        return None

    def insert_case(self, db: sqlite3.Connection, fields: dict) -> int:
        fields = dict(fields)
        fields.setdefault('created_at', now())
        fields['updated_at'] = now()
        fields['case_number_norm'] = normalize_case_number(fields.get('case_number') or '')
        cols = ', '.join(fields)
        marks = ', '.join('?' for _ in fields)
        return db.execute(f'INSERT INTO ae_cases({cols}) VALUES({marks})', tuple(fields.values())).lastrowid

    def update_case(self, db: sqlite3.Connection, case_id: int, fields: dict) -> None:
        fields = dict(fields)
        fields['updated_at'] = now()
        if 'case_number' in fields:
            fields['case_number_norm'] = normalize_case_number(fields.get('case_number') or '')
        sets = ', '.join(f'{k}=?' for k in fields)
        db.execute(f'UPDATE ae_cases SET {sets} WHERE id=?', (*fields.values(), case_id))

    def get_case(self, case_id: int, *, with_text: bool = True) -> dict | None:
        cols = '*' if with_text else ', '.join(CASE_COLUMNS) + ', profile_json'
        row = self.read().execute(f'SELECT {cols} FROM ae_cases WHERE id=?', (case_id,)).fetchone()
        return dict(row) if row else None

    def get_cases(self, ids: Iterable[int], *, with_text: bool = False, light_profile: bool = False) -> dict[int, dict]:
        ids = [int(i) for i in ids]
        out: dict[int, dict] = {}
        prof = 'profile_json'
        if light_profile and self._json1():
            prof = ("json_remove(profile_json, '$.facts', '$.fact_text', '$.reasoning_text', '$.party_text') "
                    "AS profile_json")
        cols = '*' if with_text else ', '.join(CASE_COLUMNS) + ', ' + prof
        for i in range(0, len(ids), 400):
            chunk = ids[i:i + 400]
            q = f'SELECT {cols} FROM ae_cases WHERE id IN ({",".join("?" * len(chunk))})'
            for row in self.read().execute(q, chunk):
                out[row['id']] = dict(row)
        return out

    def _json1(self) -> bool:
        ok = getattr(self, '_json1_ok', None)
        if ok is None:
            try:
                self.read().execute("SELECT json_remove('{\"a\":1}', '$.a')").fetchone()
                ok = True
            except sqlite3.Error:
                ok = False          # SQLite без JSON1 — повний профіль (повільніше, але правильно)
            self._json1_ok = ok
        return ok

    def lookup_case_number(self, number: str) -> list[dict]:
        norm = normalize_case_number(number)
        if not norm:
            return []
        rows = self.read().execute('SELECT id FROM ae_cases WHERE case_number_norm=? ORDER BY decision_date', (norm,)).fetchall()
        return [self.get_case(r[0]) for r in rows]

    def lookup_doc_id(self, doc_id: str) -> dict | None:
        row = self.read().execute("SELECT id FROM ae_cases WHERE doc_id=? AND doc_id <> ''", (str(doc_id).strip(),)).fetchone()
        return self.get_case(row[0]) if row else None

    def case_ids(self, *, article: str = '', code: str = '', part: str = '', include_demo: bool = False, verified_only: bool = False,
                 date_from: str = '', date_to: str = '', instances: Iterable[str] = (), outcome_groups: Iterable[str] = (),
                 limit: int = 0) -> list[int]:
        q = 'SELECT id FROM ae_cases WHERE 1=1'
        args: list = []
        if not include_demo:
            q += ' AND is_demo=0'
        if article:
            q += ' AND primary_article=?'
            args.append(article)
        if code:
            # невідомий кодекс не виключається, але й не вважається точним збігом (див. norms.match_norm)
            q += " AND (primary_code=? OR primary_code='')"
            args.append(code)
        if part:
            q += " AND (primary_part=? OR primary_part='')"
            args.append(str(part))
        if verified_only:
            q += " AND verification IN ('source_checked','expert_verified')"
        if date_from:
            q += " AND decision_date>=? AND decision_date<>''"
            args.append(date_from)
        if date_to:
            q += " AND decision_date<=? AND decision_date<>''"
            args.append(date_to)
        inst = list(instances)
        if inst:
            q += f' AND instance IN ({",".join("?" * len(inst))})'
            args += inst
        og = list(outcome_groups)
        if og:
            q += f' AND outcome_group IN ({",".join("?" * len(og))})'
            args += og
        q += ' ORDER BY id'
        if limit:
            q += f' LIMIT {int(limit)}'
        return [r[0] for r in self.read().execute(q, args)]

    def count_cases(self, *, include_demo: bool = False) -> int:
        q = 'SELECT COUNT(*) FROM ae_cases' + ('' if include_demo else ' WHERE is_demo=0')
        return self.read().execute(q).fetchone()[0]

    def iter_cases(self, *, batch: int = 200, with_text: bool = True, ids: list[int] | None = None) -> Iterator[dict]:
        if ids is not None:
            for i in range(0, len(ids), batch):
                yield from self.get_cases(ids[i:i + batch], with_text=with_text).values()
            return
        last = 0
        cols = '*' if with_text else ', '.join(CASE_COLUMNS) + ', profile_json'
        while True:
            rows = self.read().execute(f'SELECT {cols} FROM ae_cases WHERE id>? ORDER BY id LIMIT ?', (last, batch)).fetchall()
            if not rows:
                return
            for r in rows:
                yield dict(r)
            last = rows[-1]['id']

    def delete_case(self, case_id: int) -> None:
        with self.tx() as db:
            for t in ('ae_case_concepts', 'ae_vectors', 'ae_case_qualifiers'):
                db.execute(f'DELETE FROM {t} WHERE case_id=?', (case_id,))
            self._remove_terms(db, case_id)
            db.execute('DELETE FROM ae_cases WHERE id=?', (case_id,))

    def set_verification(self, case_id: int, level: str) -> None:
        if level not in VERIFICATION_LEVELS:
            raise ValueError('Невідомий рівень перевірки.')
        with self.tx() as db:
            db.execute('UPDATE ae_cases SET verification=?, updated_at=? WHERE id=?', (level, now(), case_id))

    # --- поняття -------------------------------------------------------------------------------------
    def set_concepts(self, db: sqlite3.Connection, case_id: int, concepts: dict[str, dict]) -> None:
        db.execute('DELETE FROM ae_case_concepts WHERE case_id=?', (case_id,))
        rows = [(case_id, cid, 1 if st.get('status') == 'asserted' else -1, st.get('source', ''))
                for cid, st in concepts.items() if st.get('status') in ('asserted', 'negated')]
        db.executemany('INSERT INTO ae_case_concepts(case_id,concept,polarity,source) VALUES(?,?,?,?)', rows)

    def set_qualifiers(self, db: sqlite3.Connection, case_id: int, qualifiers: dict[str, str]) -> None:
        """v20.3: уточнення статусу доказу (not_examined — є, але не досліджено; inadmissible — визнано недопустимим)."""
        db.execute('DELETE FROM ae_case_qualifiers WHERE case_id=?', (case_id,))
        db.executemany('INSERT INTO ae_case_qualifiers(case_id,concept,qualifier) VALUES(?,?,?)',
                       [(case_id, c, q) for c, q in qualifiers.items() if q in ('not_examined', 'inadmissible')])

    def qualifier_map(self, case_ids: Iterable[int]) -> dict[int, dict[str, str]]:
        ids = list(case_ids)
        out: dict[int, dict[str, str]] = {}
        for i in range(0, len(ids), 500):
            chunk = ids[i:i + 500]
            q = f'SELECT case_id, concept, qualifier FROM ae_case_qualifiers WHERE case_id IN ({",".join("?" * len(chunk))})'
            for cid, concept, qual in self.read().execute(q, chunk):
                out.setdefault(cid, {})[concept] = qual
        return out

    def add_source(self, *, batch_id: int | None, kind: str, uri: str, sha256: str = '', size: int = 0, license: str = '',
                   checks: dict | None = None) -> int:
        with self.tx() as db:
            return db.execute('INSERT INTO ae_sources(batch_id,kind,uri,sha256,size,retrieved_at,license,checks_json) '
                              'VALUES(?,?,?,?,?,?,?,?)', (batch_id, kind, uri[:2000], sha256, int(size), now(), license[:300],
                                                          json.dumps(checks or {}, ensure_ascii=False))).lastrowid

    def sources_for_batch(self, batch_id: int) -> list[dict]:
        out = []
        for r in self.read().execute('SELECT * FROM ae_sources WHERE batch_id=? ORDER BY id', (batch_id,)):
            d = dict(r)
            d['checks'] = json.loads(d.pop('checks_json') or '{}')
            out.append(d)
        return out

    def case_provenance(self, case_id: int) -> dict:
        """Походження справи: пакет імпорту, джерело (файл / URL / стара база), усі події з цією справою."""
        row = self.read().execute('SELECT import_batch, source_name, license, legacy_uid, created_at, updated_at, verification, '
                                  'is_demo FROM ae_cases WHERE id=?', (case_id,)).fetchone()
        if not row:
            return {}
        out = dict(row)
        b = self.read().execute('SELECT * FROM ae_import_batches WHERE id=?', (row['import_batch'],)).fetchone() if row['import_batch'] else None
        out['batch'] = dict(b) if b else None
        out['sources'] = self.sources_for_batch(row['import_batch']) if row['import_batch'] else []
        out['events'] = self.case_history(case_id)
        return out

    def cases_with_concepts(self, concepts: Iterable[str]) -> dict[int, dict[str, int]]:
        concepts = list(concepts)
        out: dict[int, dict[str, int]] = {}
        if not concepts:
            return out
        q = f'SELECT case_id, concept, polarity FROM ae_case_concepts WHERE concept IN ({",".join("?" * len(concepts))})'
        for cid, concept, pol in self.read().execute(q, concepts):
            out.setdefault(cid, {})[concept] = pol
        return out

    def concept_map(self, case_ids: Iterable[int]) -> dict[int, dict[str, int]]:
        ids = list(case_ids)
        out: dict[int, dict[str, int]] = {i: {} for i in ids}
        for i in range(0, len(ids), 500):
            chunk = ids[i:i + 500]
            q = f'SELECT case_id, concept, polarity FROM ae_case_concepts WHERE case_id IN ({",".join("?" * len(chunk))})'
            for cid, concept, pol in self.read().execute(q, chunk):
                out[cid][concept] = pol
        return out

    # --- інвертований індекс (BM25) -------------------------------------------------------------
    def _remove_terms(self, db: sqlite3.Connection, case_id: int) -> None:
        old = db.execute('SELECT term FROM ae_postings WHERE case_id=?', (case_id,)).fetchall()
        if old:
            db.executemany('UPDATE ae_terms SET df=df-1 WHERE term=?', [(t[0],) for t in old])
            db.execute('DELETE FROM ae_postings WHERE case_id=?', (case_id,))

    def index_terms(self, db: sqlite3.Connection, case_id: int, counts: dict[str, int], length: int) -> None:
        self._remove_terms(db, case_id)
        db.executemany('INSERT INTO ae_postings(term,case_id,tf) VALUES(?,?,?)', [(t, case_id, c) for t, c in counts.items()])
        db.executemany('INSERT INTO ae_terms(term,df) VALUES(?,1) ON CONFLICT(term) DO UPDATE SET df=df+1',
                       [(t,) for t in counts])
        db.execute('UPDATE ae_cases SET fact_len=? WHERE id=?', (length, case_id))

    def postings(self, term: str) -> list[tuple[int, int]]:
        return self.read().execute('SELECT case_id, tf FROM ae_postings WHERE term=?', (term,)).fetchall()

    def term_df(self, terms: Iterable[str]) -> dict[str, int]:
        terms = list(dict.fromkeys(terms))
        out: dict[str, int] = {}
        for i in range(0, len(terms), 500):
            chunk = terms[i:i + 500]
            q = f'SELECT term, df FROM ae_terms WHERE term IN ({",".join("?" * len(chunk))})'
            out.update({t: d for t, d in self.read().execute(q, chunk)})
        return out

    def doc_lengths(self, ids: Iterable[int]) -> dict[int, int]:
        ids = list(ids)
        out: dict[int, int] = {}
        for i in range(0, len(ids), 500):
            chunk = ids[i:i + 500]
            out.update({r[0]: r[1] for r in self.read().execute(
                f'SELECT id, fact_len FROM ae_cases WHERE id IN ({",".join("?" * len(chunk))})', chunk)})
        return out

    def corpus_stats(self) -> tuple[int, float]:
        row = self.read().execute('SELECT COUNT(*), AVG(fact_len) FROM ae_cases WHERE fact_len>0').fetchone()
        return int(row[0] or 0), float(row[1] or 0.0)

    # --- вектори ------------------------------------------------------------------------------------
    def set_vector(self, db: sqlite3.Connection, case_id: int, model: str, blob: bytes) -> None:
        db.execute('INSERT INTO ae_vectors(case_id,model,vec) VALUES(?,?,?) ON CONFLICT(case_id) DO UPDATE SET '
                   'model=excluded.model, vec=excluded.vec', (case_id, model, blob))

    def get_vectors(self, ids: Iterable[int] | None = None, model: str = '') -> dict[int, bytes]:
        out: dict[int, bytes] = {}
        if ids is None:
            q = 'SELECT case_id, vec FROM ae_vectors' + (' WHERE model=?' if model else '')
            for cid, vec in self.read().execute(q, (model,) if model else ()):
                out[cid] = vec
            return out
        ids = list(ids)
        for i in range(0, len(ids), 500):
            chunk = ids[i:i + 500]
            q = f'SELECT case_id, vec FROM ae_vectors WHERE case_id IN ({",".join("?" * len(chunk))})' + (' AND model=?' if model else '')
            for cid, vec in self.read().execute(q, (*chunk, model) if model else chunk):
                out[cid] = vec
        return out

    def save_ri_terms(self, items: list[tuple[str, int, bytes]], *, replace: bool = True) -> None:
        with self.tx() as db:
            if replace:
                db.execute('DELETE FROM ae_ri')
            db.executemany('INSERT OR REPLACE INTO ae_ri(term,freq,vec) VALUES(?,?,?)', items)

    def load_ri_terms(self) -> list[tuple[str, int, bytes]]:
        return self.read().execute('SELECT term, freq, vec FROM ae_ri').fetchall()

    # --- імпорт -----------------------------------------------------------------------------------
    def start_batch(self, *, source: str, kind: str, user_id: int = 0, license: str = '', notes: str = '') -> int:
        with self.tx() as db:
            return db.execute('INSERT INTO ae_import_batches(user_id,source,kind,license,notes,started_at) VALUES(?,?,?,?,?,?)',
                              (user_id, source[:1000], kind, license[:300], notes[:2000], now())).lastrowid

    def finish_batch(self, batch_id: int, stats: dict, status: str = 'done') -> None:
        with self.tx() as db:
            db.execute('UPDATE ae_import_batches SET finished_at=?, added=?, updated=?, duplicates=?, skipped=?, errors=?, status=? '
                       'WHERE id=?', (now(), stats.get('added', 0), stats.get('updated', 0), stats.get('duplicates', 0),
                                      stats.get('skipped', 0), stats.get('errors', 0), status, batch_id))

    def log_event(self, db: sqlite3.Connection, batch_id: int, case_id: int | None, action: str, detail: str = '') -> None:
        db.execute('INSERT INTO ae_import_events(batch_id,case_id,action,detail,created_at) VALUES(?,?,?,?,?)',
                   (batch_id, case_id, action, detail[:1000], now()))

    def batches(self, limit: int = 100) -> list[dict]:
        return [dict(r) for r in self.read().execute('SELECT * FROM ae_import_batches ORDER BY id DESC LIMIT ?', (limit,))]

    def case_history(self, case_id: int) -> list[dict]:
        q = ('SELECT e.created_at, e.action, e.detail, b.source, b.kind FROM ae_import_events e '
             'LEFT JOIN ae_import_batches b ON b.id=e.batch_id WHERE e.case_id=? ORDER BY e.id')
        return [dict(r) for r in self.read().execute(q, (case_id,))]

    # --- діалоги, історія, збережене (ізоляція за user_id) ------------------------------------------
    def create_session(self, user_id: int, title: str) -> int:
        with self.tx() as db:
            return db.execute('INSERT INTO ae_sessions(user_id,title,created_at,updated_at) VALUES(?,?,?,?)',
                              (int(user_id), title[:200] or 'Новий діалог', now(), now())).lastrowid

    def sessions(self, user_id: int, limit: int = 200) -> list[dict]:
        return [dict(r) for r in self.read().execute(
            'SELECT id,title,created_at,updated_at FROM ae_sessions WHERE user_id=? AND archived=0 ORDER BY updated_at DESC, id DESC LIMIT ?',
            (int(user_id), limit))]

    def _own_session(self, db, session_id: int, user_id: int) -> bool:
        return db.execute('SELECT 1 FROM ae_sessions WHERE id=? AND user_id=?', (session_id, int(user_id))).fetchone() is not None

    def add_message(self, session_id: int, user_id: int, role: str, content: str, payload: dict | None = None) -> int:
        with self.tx() as db:
            if not self._own_session(db, session_id, user_id):
                raise PermissionError('Діалог належить іншому користувачу.')
            mid = db.execute('INSERT INTO ae_messages(session_id,user_id,role,content,payload_json,created_at) VALUES(?,?,?,?,?,?)',
                             (session_id, int(user_id), role, content[:100000],
                              json.dumps(payload or {}, ensure_ascii=False, default=str)[:4_000_000], now())).lastrowid
            db.execute('UPDATE ae_sessions SET updated_at=? WHERE id=?', (now(), session_id))
            return mid

    def messages(self, session_id: int, user_id: int) -> list[dict]:
        db = self.read()
        if not self._own_session(db, session_id, user_id):
            return []
        out = []
        for r in db.execute('SELECT id,role,content,payload_json,created_at FROM ae_messages WHERE session_id=? AND user_id=? ORDER BY id',
                            (session_id, int(user_id))):
            d = dict(r)
            d['payload'] = json.loads(d.pop('payload_json') or '{}')
            out.append(d)
        return out

    def rename_session(self, session_id: int, user_id: int, title: str) -> None:
        with self.tx() as db:
            db.execute('UPDATE ae_sessions SET title=? WHERE id=? AND user_id=?', (title[:200], session_id, int(user_id)))

    def archive_session(self, session_id: int, user_id: int) -> None:
        with self.tx() as db:
            db.execute('UPDATE ae_sessions SET archived=1 WHERE id=? AND user_id=?', (session_id, int(user_id)))

    def prompt_history(self, user_id: int, limit: int = 300) -> list[dict]:
        q = ('SELECT m.id, m.session_id, m.content, m.created_at, s.title FROM ae_messages m JOIN ae_sessions s ON s.id=m.session_id '
             "WHERE m.user_id=? AND s.user_id=? AND m.role='user' ORDER BY m.id DESC LIMIT ?")
        return [dict(r) for r in self.read().execute(q, (int(user_id), int(user_id), limit))]

    def save_item(self, user_id: int, kind: str, title: str, ref: str = '', payload: dict | None = None, note: str = '') -> int:
        if kind not in ('case', 'comparison', 'report', 'search', 'analysis'):
            raise ValueError('Невідомий тип збереженого елемента.')
        with self.tx() as db:
            return db.execute('INSERT INTO ae_saved(user_id,kind,title,ref,payload_json,note,created_at) VALUES(?,?,?,?,?,?,?)',
                              (int(user_id), kind, title[:300], ref[:500],
                               json.dumps(payload or {}, ensure_ascii=False, default=str)[:4_000_000], note[:5000], now())).lastrowid

    def saved_items(self, user_id: int, kind: str = '') -> list[dict]:
        q = 'SELECT id,kind,title,ref,note,created_at FROM ae_saved WHERE user_id=?' + (' AND kind=?' if kind else '') + ' ORDER BY id DESC LIMIT 500'
        return [dict(r) for r in self.read().execute(q, (int(user_id), kind) if kind else (int(user_id),))]

    def saved_item(self, user_id: int, item_id: int) -> dict | None:
        r = self.read().execute('SELECT * FROM ae_saved WHERE id=? AND user_id=?', (item_id, int(user_id))).fetchone()
        if not r:
            return None
        d = dict(r)
        d['payload'] = json.loads(d.pop('payload_json') or '{}')
        return d

    def delete_saved(self, user_id: int, item_id: int) -> bool:
        with self.tx() as db:
            return db.execute('DELETE FROM ae_saved WHERE id=? AND user_id=?', (item_id, int(user_id))).rowcount > 0

    # --- розмітка ----------------------------------------------------------------------------------
    def upsert_annotation(self, user_id: int, case_a: int, case_b: int, *, comparability: int, facts=None, evidence=None,
                          procedure=None, norm_same=None, note: str = '') -> int:
        if case_a == case_b:
            raise ValueError('Оберіть дві різні справи.')
        if comparability not in (0, 1, 2):
            raise ValueError('Порівнянність: 0 — непорівнянні, 1 — частково, 2 — порівнянні.')
        a, b = sorted((int(case_a), int(case_b)))
        with self.tx() as db:
            db.execute('INSERT INTO ae_annotations(user_id,case_a,case_b,comparability,facts,evidence,procedure,norm_same,note,created_at,updated_at) '
                       'VALUES(?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(user_id,case_a,case_b) DO UPDATE SET comparability=excluded.comparability, '
                       'facts=excluded.facts, evidence=excluded.evidence, procedure=excluded.procedure, norm_same=excluded.norm_same, '
                       'note=excluded.note, updated_at=excluded.updated_at',
                       (int(user_id), a, b, comparability, facts, evidence, procedure, norm_same, note[:3000], now(), now()))
            return db.execute('SELECT id FROM ae_annotations WHERE user_id=? AND case_a=? AND case_b=?', (int(user_id), a, b)).fetchone()[0]

    def annotations(self, user_id: int | None = None) -> list[dict]:
        if user_id is None:
            return [dict(r) for r in self.read().execute('SELECT * FROM ae_annotations ORDER BY id')]
        return [dict(r) for r in self.read().execute('SELECT * FROM ae_annotations WHERE user_id=? ORDER BY id', (int(user_id),))]

    def delete_annotation(self, user_id: int, ann_id: int) -> bool:
        with self.tx() as db:
            return db.execute('DELETE FROM ae_annotations WHERE id=? AND user_id=?', (ann_id, int(user_id))).rowcount > 0

    # --- моделі --------------------------------------------------------------------------------------
    def save_model(self, *, name: str, version: str, user_id: int, weights: dict, metrics: dict, data: dict,
                   status: str = 'candidate', notes: str = '') -> int:
        with self.tx() as db:
            return db.execute('INSERT INTO ae_models(name,version,user_id,status,weights_json,metrics_json,data_json,notes,created_at) '
                              'VALUES(?,?,?,?,?,?,?,?,?)', (name, version, int(user_id), status, json.dumps(weights),
                                                            json.dumps(metrics, ensure_ascii=False), json.dumps(data, ensure_ascii=False),
                                                            notes[:3000], now())).lastrowid

    def models(self) -> list[dict]:
        rows = self.read().execute('SELECT id,name,version,user_id,status,metrics_json,data_json,notes,created_at FROM ae_models ORDER BY id DESC')
        out = []
        for r in rows:
            d = dict(r)
            d['metrics'] = json.loads(d.pop('metrics_json') or '{}')
            d['data'] = json.loads(d.pop('data_json') or '{}')
            out.append(d)
        return out

    def model_weights(self, model_id: int) -> dict | None:
        r = self.read().execute('SELECT weights_json FROM ae_models WHERE id=?', (model_id,)).fetchone()
        return json.loads(r[0]) if r else None

    def set_model_status(self, model_id: int, status: str) -> None:
        if status not in ('candidate', 'active', 'rejected', 'retired'):
            raise ValueError('Невідомий статус моделі.')
        with self.tx() as db:
            if status == 'active':
                db.execute("UPDATE ae_models SET status='retired' WHERE status='active'")
            db.execute('UPDATE ae_models SET status=? WHERE id=?', (status, model_id))

    def active_model(self) -> dict | None:
        r = self.read().execute("SELECT id FROM ae_models WHERE status='active' ORDER BY id DESC LIMIT 1").fetchone()
        if not r:
            return None
        m = [x for x in self.models() if x['id'] == r[0]]
        return m[0] if m else None

    def save_evaluation(self, model_id: int | None, kind: str, metrics: dict, report: str = '') -> int:
        with self.tx() as db:
            return db.execute('INSERT INTO ae_evaluations(model_id,kind,metrics_json,report,created_at) VALUES(?,?,?,?,?)',
                              (model_id, kind, json.dumps(metrics, ensure_ascii=False), report[:200000], now())).lastrowid

    def evaluations(self, limit: int = 50) -> list[dict]:
        out = []
        for r in self.read().execute('SELECT * FROM ae_evaluations ORDER BY id DESC LIMIT ?', (limit,)):
            d = dict(r)
            d['metrics'] = json.loads(d.pop('metrics_json') or '{}')
            out.append(d)
        return out

    # --- зведення -----------------------------------------------------------------------------------
    def summary(self) -> dict:
        db = self.read()
        by_ver = {r[0]: r[1] for r in db.execute('SELECT verification, COUNT(*) FROM ae_cases WHERE is_demo=0 GROUP BY verification')}
        with_text = db.execute("SELECT COUNT(*) FROM ae_cases WHERE is_demo=0 AND text_len>=600").fetchone()[0]
        return {
            'cases': self.count_cases(), 'with_full_text': with_text, 'by_verification': by_ver,
            'indexed_terms': db.execute('SELECT COUNT(*) FROM ae_terms').fetchone()[0],
            'vectors': db.execute('SELECT COUNT(*) FROM ae_vectors').fetchone()[0],
            'annotations': db.execute('SELECT COUNT(*) FROM ae_annotations').fetchone()[0],
            'models': db.execute('SELECT COUNT(*) FROM ae_models').fetchone()[0],
            'import_batches': db.execute('SELECT COUNT(*) FROM ae_import_batches').fetchone()[0],
            'db_path': str(self.path),
        }
