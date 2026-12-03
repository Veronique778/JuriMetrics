"""JuriMetrics 21.0 — схема даних дослідницьких підсистем (окремі таблиці ``rx_*`` у тій самій базе SQLite).

Принципи:
  * наявні таблиці ``ae_*`` v20.x НЕ змінюються — нові підсистеми лише додають власні таблиці;
  * версія схеми зберігається в ``ae_meta`` під ключем ``rx_schema_version``;
  * якщо в базі вже є дані, створення / оновлення схеми виконується під ``MigrationGuard`` — спершу перевірена
    резервна копія (SQLite backup API + integrity_check), без неї зміна не починається.
"""
from __future__ import annotations

import sqlite3

RX_SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS rx_cards(
  id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL DEFAULT 0, case_id INTEGER, title TEXT NOT NULL DEFAULT '',
  source_json TEXT NOT NULL DEFAULT '{}', text TEXT NOT NULL, text_sha TEXT NOT NULL,
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS rx_cards_case ON rx_cards(case_id);
CREATE INDEX IF NOT EXISTS rx_cards_sha ON rx_cards(text_sha);
CREATE TABLE IF NOT EXISTS rx_card_auto(
  id INTEGER PRIMARY KEY, card_id INTEGER NOT NULL, algo_version TEXT NOT NULL, auto_json TEXT NOT NULL,
  created_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS rx_card_auto_card ON rx_card_auto(card_id, id);
CREATE TABLE IF NOT EXISTS rx_card_edits(
  id INTEGER PRIMARY KEY, card_id INTEGER NOT NULL, user_id INTEGER NOT NULL DEFAULT 0, op TEXT NOT NULL,
  path TEXT NOT NULL, old_json TEXT NOT NULL DEFAULT 'null', new_json TEXT NOT NULL DEFAULT 'null',
  note TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL, reverted INTEGER NOT NULL DEFAULT 0);
CREATE INDEX IF NOT EXISTS rx_card_edits_card ON rx_card_edits(card_id, id);

CREATE TABLE IF NOT EXISTS rx_fts_state(case_id INTEGER PRIMARY KEY, text_sha TEXT NOT NULL, indexed_at TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS rx_contexts(
  session_key TEXT PRIMARY KEY, user_id INTEGER NOT NULL DEFAULT 0, context_json TEXT NOT NULL, updated_at TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS rx_projects(
  id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL DEFAULT 0, title TEXT NOT NULL, question TEXT NOT NULL DEFAULT '',
  hypothesis TEXT NOT NULL DEFAULT '', notes TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
  archived INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS rx_cohorts(
  id INTEGER PRIMARY KEY, project_id INTEGER, user_id INTEGER NOT NULL DEFAULT 0, name TEXT NOT NULL,
  spec_json TEXT NOT NULL, case_ids_json TEXT NOT NULL, data_hash TEXT NOT NULL, n INTEGER NOT NULL,
  excluded_json TEXT NOT NULL DEFAULT '{}', algo_version TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS rx_cohorts_project ON rx_cohorts(project_id, id);
CREATE TABLE IF NOT EXISTS rx_experiments(
  id INTEGER PRIMARY KEY, project_id INTEGER, cohort_id INTEGER, user_id INTEGER NOT NULL DEFAULT 0, kind TEXT NOT NULL,
  params_json TEXT NOT NULL, data_hash TEXT NOT NULL, algo_version TEXT NOT NULL, seed INTEGER NOT NULL,
  result_json TEXT NOT NULL, result_hash TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS rx_exp_project ON rx_experiments(project_id, id);

CREATE TABLE IF NOT EXISTS rx_labels(
  id INTEGER PRIMARY KEY, annotator TEXT NOT NULL, case_a INTEGER NOT NULL, case_b INTEGER NOT NULL,
  comparable INTEGER NOT NULL, same_json TEXT NOT NULL DEFAULT '[]', diff_json TEXT NOT NULL DEFAULT '[]',
  evidence_ok INTEGER, ai_error TEXT NOT NULL DEFAULT '', explanation TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL, UNIQUE(annotator, case_a, case_b));
CREATE TABLE IF NOT EXISTS rx_adjudications(
  case_a INTEGER NOT NULL, case_b INTEGER NOT NULL, comparable INTEGER NOT NULL, adjudicator TEXT NOT NULL,
  note TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL, PRIMARY KEY(case_a, case_b));

CREATE TABLE IF NOT EXISTS rx_reports(
  id INTEGER PRIMARY KEY, project_id INTEGER, experiment_id INTEGER, user_id INTEGER NOT NULL DEFAULT 0,
  version INTEGER NOT NULL, title TEXT NOT NULL, report_json TEXT NOT NULL, edited_json TEXT NOT NULL DEFAULT '{}',
  created_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS rx_reports_exp ON rx_reports(experiment_id, version);
"""

FTS_SQL = ("CREATE VIRTUAL TABLE IF NOT EXISTS rx_fts USING fts5(stems, content='', contentless_delete=1, "
           "tokenize='unicode61 remove_diacritics 2')")
FTS_SQL_OLD = ("CREATE VIRTUAL TABLE IF NOT EXISTS rx_fts USING fts5(stems, "
               "tokenize='unicode61 remove_diacritics 2')")


def fts5_available() -> bool:
    try:
        con = sqlite3.connect(':memory:')
        con.execute("CREATE VIRTUAL TABLE t USING fts5(x)")
        con.close()
        return True
    except sqlite3.Error:
        return False


def current_version(storage) -> int:
    try:
        return int(storage.get_meta('rx_schema_version', '0') or 0)
    except (ValueError, sqlite3.Error):
        return 0


def ensure_schema(storage, *, app_version: str = '21.0') -> dict:
    """Створює / оновлює таблиці rx_*. Повертає {'version', 'created', 'backups', 'fts5'}."""
    from jurimetrics_ai.autonomous_engine.migration import MigrationGuard
    ver = current_version(storage)
    info = {'version': RX_SCHEMA_VERSION, 'created': False, 'backups': [], 'fts5': False, 'fts_mode': ''}
    if ver < RX_SCHEMA_VERSION:
        has_data = storage.read().execute('SELECT COUNT(*) FROM ae_cases').fetchone()[0] > 0
        if has_data:
            with MigrationGuard(storage, kind='rx_schema', app_version=app_version,
                                details={'from': ver, 'to': RX_SCHEMA_VERSION}) as guard:
                _create(storage)
            info['backups'] = list(guard.backups)
        else:
            _create(storage)
        info['created'] = True
    info['fts_mode'] = _ensure_fts(storage)
    info['fts5'] = bool(info['fts_mode'])
    return info


def _create(storage) -> None:
    with storage.tx() as db:
        for stmt in [s.strip() for s in _SCHEMA.split(';') if s.strip()]:
            db.execute(stmt)
        db.execute("INSERT INTO ae_meta(key,value) VALUES('rx_schema_version',?) "
                   "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (str(RX_SCHEMA_VERSION),))


def _ensure_fts(storage) -> str:
    """'' — FTS5 недоступний (пошук v2 використовує наявний BM25 як резерв)."""
    if not fts5_available():
        return ''
    try:
        with storage.tx() as db:
            db.execute(FTS_SQL)
        return 'contentless'
    except sqlite3.Error:
        try:
            with storage.tx() as db:
                db.execute(FTS_SQL_OLD)
            return 'content'
        except sqlite3.Error:
            return ''
