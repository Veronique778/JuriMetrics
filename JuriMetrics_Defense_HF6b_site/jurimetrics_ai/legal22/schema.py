"""JuriMetrics 22.0 — нормалізована база судових рішень (окремий файл ``corpus_v22.sqlite3``).

Принципи:
  * первинний документ зберігається без зміни змісту (оригінальні байти, стиснення без втрат zlib + SHA-256);
  * відсутні значення — NULL (нічого не вигадується);
  * рівні походження даних розділено й ніколи не підмінюються одне одним (DATA_LEVELS / TEXT_LEVELS);
  * автоматично витягнуті ознаки (verified='auto') відокремлено від експертно перевірених ('expert_*');
  * кожна зміна запису має версію (decision_versions) і запис у журналі (audit_logs) — без непомітного перезапису;
  * перед міграцією непорожньої бази — перевірена резервна копія (migration.verified_backup);
  * жодного перейменування / видалення відкритого файлу SQLite (WinError 32): усі з'єднання короткоживучі
    (``closing``), відновлення — через SQLite backup API у той самий файл, а не заміною файлу.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import closing, contextmanager
from datetime import datetime
from pathlib import Path

SCHEMA_VERSION = 5
ADDITIVE_MIGRATIONS = {5}          # міграції, що лише створюють нові таблиці / індекси
CORPUS_FILE = 'corpus_v22.sqlite3'

DATA_LEVELS = {
    'official_metadata': 'офіційні метадані ЄДРСР (відкриті дані ДСА / data.gov.ua)',
    'manual': 'документ, доданий користувачем вручну',
    'legacy': 'перенесено з бази попередньої версії (v20/v21)',
    'synthetic': 'СИНТЕТИЧНІ демонстраційні / тестові дані — не реальна судова практика',
}
TEXT_LEVELS = {
    'none': 'повного тексту немає',
    'official_text': 'повний текст отримано програмою з офіційного сервера відкритих даних (URL і час збережено)',
    'user_text': 'повний текст із локального файлу користувача (походження програмою не підтверджене)',
    'manual': 'текст документа, доданого вручну',
    'legacy': 'текст із бази попередньої версії',
    'synthetic': 'синтетичний текст',
}
VERIFICATION = {'unverified': 'не перевірено', 'auto': 'визначено автоматично', 'expert_confirmed': 'підтверджено експертом',
                'expert_corrected': 'виправлено експертом', 'expert_rejected': 'відхилено експертом'}

_DDL = [
    # ── довідники ──
    """CREATE TABLE IF NOT EXISTS schema_meta(key TEXT PRIMARY KEY, value TEXT)""",
    """CREATE TABLE IF NOT EXISTS schema_migrations(version INTEGER PRIMARY KEY, applied_at TEXT, app_version TEXT,
         backup TEXT, note TEXT)""",
    """CREATE TABLE IF NOT EXISTS dictionaries(kind TEXT NOT NULL, code TEXT NOT NULL, name TEXT, extra TEXT,
         source TEXT, PRIMARY KEY(kind, code))""",
    """CREATE TABLE IF NOT EXISTS courts(id INTEGER PRIMARY KEY, court_code TEXT UNIQUE, name TEXT, instance_code TEXT,
         region_code TEXT, source TEXT)""",
    """CREATE TABLE IF NOT EXISTS case_categories(id INTEGER PRIMARY KEY, category_code TEXT UNIQUE, name TEXT,
         justice_kind TEXT, source TEXT)""",
    # ── справи й рішення ──
    """CREATE TABLE IF NOT EXISTS cases(id INTEGER PRIMARY KEY, cause_num TEXT, cause_num_norm TEXT UNIQUE,
         first_court_id INTEGER REFERENCES courts(id), created_at TEXT)""",
    """CREATE TABLE IF NOT EXISTS decisions(
         id INTEGER PRIMARY KEY,
         doc_id TEXT NOT NULL UNIQUE,              -- справжній ID документа ЄДРСР; для ручних — 'manual:<sha12>'
         case_id INTEGER REFERENCES cases(id),
         court_id INTEGER REFERENCES courts(id),
         court_code TEXT, judgment_code TEXT, justice_kind_code TEXT, category_code TEXT,
         category TEXT,                            -- ключ модуля категорії (criminal / civil / …) або NULL
         category_basis TEXT,
         instance TEXT,                            -- first / appeal / cassation / NULL
         cause_num TEXT,
         adjudication_date TEXT, receipt_date TEXT, date_publ TEXT,
         judge TEXT, doc_url TEXT,
         reg_status TEXT,                          -- active / removed (status=0 у відкритих даних) / NULL
         data_level TEXT NOT NULL,                 -- DATA_LEVELS
         text_level TEXT NOT NULL DEFAULT 'none',  -- TEXT_LEVELS
         has_text INTEGER NOT NULL DEFAULT 0, text_len INTEGER, text_sha256 TEXT,
         row_checksum TEXT, raw_meta BLOB,         -- zlib(JSON) первинного рядка метаданих без змін
         import_job_id INTEGER, imported_at TEXT, updated_at TEXT, version INTEGER NOT NULL DEFAULT 1,
         pipeline_version TEXT, pipeline_state TEXT NOT NULL DEFAULT 'pending', pipeline_error TEXT, processed_at TEXT,
         verification TEXT NOT NULL DEFAULT 'unverified',
         owner_id INTEGER,                         -- NULL — спільний корпус; число — приватний документ користувача
         legacy_ref TEXT)""",
    """CREATE TABLE IF NOT EXISTS decision_versions(id INTEGER PRIMARY KEY, decision_id INTEGER NOT NULL, version INTEGER,
         row_checksum TEXT, raw_meta BLOB, fields TEXT, replaced_at TEXT, job_id INTEGER, reason TEXT)""",
    """CREATE TABLE IF NOT EXISTS source_documents(
         id INTEGER PRIMARY KEY, decision_id INTEGER NOT NULL REFERENCES decisions(id),
         kind TEXT NOT NULL,                       -- full_text / manual_upload / legacy_text / synthetic_text
         origin TEXT,                              -- URL / шлях до файлу / член архіву
         sha256 TEXT NOT NULL, size INTEGER, encoding TEXT, mime TEXT,
         content BLOB,                             -- zlib(оригінальні байти) — без зміни змісту
         compressed INTEGER NOT NULL DEFAULT 1,
         text TEXT,                                -- витягнутий текст (для аналізу; оригінал — у content)
         retrieved_at TEXT, import_job_id INTEGER, provenance TEXT,
         UNIQUE(decision_id, sha256))""",
    """CREATE TABLE IF NOT EXISTS decision_sections(decision_id INTEGER NOT NULL, section TEXT NOT NULL, start INTEGER,
         end_ INTEGER, PRIMARY KEY(decision_id, section))""",
    # ── норми ──
    """CREATE TABLE IF NOT EXISTS legal_norms(id INTEGER PRIMARY KEY, code TEXT NOT NULL DEFAULT '', article TEXT NOT NULL,
         part TEXT NOT NULL DEFAULT '', point TEXT NOT NULL DEFAULT '', title TEXT, UNIQUE(code, article, part, point))""",
    """CREATE TABLE IF NOT EXISTS legal_norm_versions(id INTEGER PRIMARY KEY, norm_id INTEGER NOT NULL REFERENCES legal_norms(id),
         label TEXT, valid_from TEXT, valid_to TEXT, source TEXT, note TEXT, owner_id INTEGER, created_at TEXT,
         UNIQUE(norm_id, valid_from))""",
    """CREATE TABLE IF NOT EXISTS decision_norms(decision_id INTEGER NOT NULL, norm_id INTEGER NOT NULL, role TEXT NOT NULL,
         mentions INTEGER NOT NULL DEFAULT 1, quote TEXT, start INTEGER, end_ INTEGER, section TEXT, version_id INTEGER,
         PRIMARY KEY(decision_id, norm_id))""",
    # ── зміст ──
    """CREATE TABLE IF NOT EXISTS factual_assertions(
         id INTEGER PRIMARY KEY, decision_id INTEGER NOT NULL, proposition TEXT NOT NULL, label TEXT,
         subject TEXT, action TEXT, object TEXT, negated INTEGER, source TEXT, source_role TEXT, procedural_role TEXT,
         kind TEXT, modality TEXT, temporal TEXT, legal_significance TEXT, proof_status TEXT NOT NULL,
         quote TEXT, start INTEGER, end_ INTEGER, confidence REAL, confidence_label TEXT, via TEXT, section TEXT,
         method TEXT, verified TEXT NOT NULL DEFAULT 'auto')""",
    """CREATE TABLE IF NOT EXISTS fact_states(decision_id INTEGER NOT NULL, proposition TEXT NOT NULL, label TEXT,
         status TEXT NOT NULL, positive_sources TEXT, negative_sources TEXT, court_finding TEXT, evidence_sufficiency TEXT,
         supporting_evidence TEXT, explanation TEXT, verified TEXT NOT NULL DEFAULT 'auto', auto_status TEXT,
         PRIMARY KEY(decision_id, proposition))""",
    """CREATE TABLE IF NOT EXISTS evidence_items(id INTEGER PRIMARY KEY, decision_id INTEGER NOT NULL, evidence_type TEXT NOT NULL,
         label TEXT, state TEXT NOT NULL, assessment TEXT, quote TEXT, start INTEGER, end_ INTEGER, confidence TEXT,
         verified TEXT NOT NULL DEFAULT 'auto', UNIQUE(decision_id, evidence_type))""",
    """CREATE TABLE IF NOT EXISTS proceedings(id INTEGER PRIMARY KEY, decision_id INTEGER NOT NULL, event_type TEXT,
         event_date TEXT, description TEXT, quote TEXT, start INTEGER, end_ INTEGER)""",
    """CREATE TABLE IF NOT EXISTS parties(id INTEGER PRIMARY KEY, decision_id INTEGER NOT NULL, role TEXT NOT NULL, mention TEXT,
         start INTEGER, end_ INTEGER)""",
    """CREATE TABLE IF NOT EXISTS outcomes(decision_id INTEGER PRIMARY KEY, category TEXT, code TEXT NOT NULL, label TEXT,
         group_code TEXT, final INTEGER, details TEXT, quote TEXT, start INTEGER, end_ INTEGER, confidence TEXT, basis TEXT,
         method TEXT, verified TEXT NOT NULL DEFAULT 'auto', auto_code TEXT, updated_at TEXT)""",
    """CREATE TABLE IF NOT EXISTS extracted_features(id INTEGER PRIMARY KEY, decision_id INTEGER NOT NULL, feature TEXT NOT NULL,
         value TEXT, value_num REAL, quote TEXT, start INTEGER, end_ INTEGER, method TEXT, confidence TEXT,
         verified TEXT NOT NULL DEFAULT 'auto', UNIQUE(decision_id, feature))""",
    """CREATE TABLE IF NOT EXISTS verification_records(id INTEGER PRIMARY KEY, decision_id INTEGER, target TEXT NOT NULL,
         field TEXT, old_value TEXT, new_value TEXT, verdict TEXT NOT NULL, user_id INTEGER, note TEXT, created_at TEXT)""",
    """CREATE TABLE IF NOT EXISTS embeddings(decision_id INTEGER NOT NULL, model TEXT NOT NULL, dim INTEGER, vector BLOB,
         created_at TEXT, PRIMARY KEY(decision_id, model))""",
    # ── дослідження (ізоляція акаунтів: owner_id обов'язковий) ──
    """CREATE TABLE IF NOT EXISTS research_projects(id INTEGER PRIMARY KEY, owner_id INTEGER NOT NULL, title TEXT NOT NULL,
         description TEXT, spec TEXT, created_at TEXT, updated_at TEXT)""",
    """CREATE TABLE IF NOT EXISTS analysis_results(id INTEGER PRIMARY KEY, owner_id INTEGER NOT NULL, project_id INTEGER,
         kind TEXT NOT NULL, title TEXT, params TEXT, result TEXT, sample_size INTEGER, data_version TEXT, code_version TEXT,
         created_at TEXT)""",
    """CREATE TABLE IF NOT EXISTS analyst_history(id INTEGER PRIMARY KEY, owner_id INTEGER NOT NULL, ts TEXT, question TEXT,
         answer TEXT, sample_id TEXT)""",
    """CREATE TABLE IF NOT EXISTS audit_logs(id INTEGER PRIMARY KEY, ts TEXT, user_id INTEGER, action TEXT NOT NULL, target TEXT,
         details TEXT)""",
    # ── імпорт ──
    """CREATE TABLE IF NOT EXISTS import_jobs(id INTEGER PRIMARY KEY, kind TEXT, source_path TEXT, source_sha256 TEXT,
         source_size INTEGER, status TEXT, started_at TEXT, finished_at TEXT, rows_done INTEGER DEFAULT 0, inserted INTEGER DEFAULT 0,
         updated INTEGER DEFAULT 0, duplicates INTEGER DEFAULT 0, removed INTEGER DEFAULT 0, errors INTEGER DEFAULT 0,
         warnings INTEGER DEFAULT 0, member TEXT, next_record INTEGER DEFAULT 0, structure TEXT, options TEXT, owner_id INTEGER,
         note TEXT)""",
    """CREATE TABLE IF NOT EXISTS import_errors(id INTEGER PRIMARY KEY, job_id INTEGER, severity TEXT, member TEXT,
         record_no INTEGER, field TEXT, error TEXT, raw TEXT)""",
    # ── розмітка, калібрування, версії ──
    """CREATE TABLE IF NOT EXISTS similarity_pairs(id INTEGER PRIMARY KEY, owner_id INTEGER NOT NULL, a_id INTEGER NOT NULL,
         b_id INTEGER NOT NULL, label TEXT NOT NULL, note TEXT, synthetic INTEGER NOT NULL DEFAULT 0, created_at TEXT,
         UNIQUE(owner_id, a_id, b_id))""",
    """CREATE TABLE IF NOT EXISTS expert_labels(id INTEGER PRIMARY KEY, owner_id INTEGER NOT NULL, kind TEXT NOT NULL,
         decision_id INTEGER NOT NULL, target TEXT NOT NULL DEFAULT '', value TEXT NOT NULL, note TEXT, created_at TEXT,
         UNIQUE(owner_id, kind, decision_id, target))""",
    """CREATE TABLE IF NOT EXISTS dataset_versions(id INTEGER PRIMARY KEY, owner_id INTEGER NOT NULL, name TEXT, kind TEXT,
         sha256 TEXT, n INTEGER, manifest TEXT, created_at TEXT)""",
    """CREATE TABLE IF NOT EXISTS model_versions(id INTEGER PRIMARY KEY, owner_id INTEGER NOT NULL, kind TEXT NOT NULL,
         version TEXT NOT NULL, params TEXT, metrics TEXT, dataset_version INTEGER, method TEXT, active INTEGER NOT NULL DEFAULT 0,
         created_at TEXT, note TEXT)""",
    # ── v22.1 (схема 4) ──
    """CREATE TABLE IF NOT EXISTS legal_categories(key TEXT PRIMARY KEY, title TEXT NOT NULL, justice_kind_markers TEXT,
         norm_codes TEXT, outcome_codes TEXT, table_fields TEXT, updated_at TEXT)""",
    """CREATE TABLE IF NOT EXISTS norm_category_map(id INTEGER PRIMARY KEY, norm_code TEXT NOT NULL DEFAULT '', article TEXT NOT NULL,
         category_code TEXT NOT NULL, category_name TEXT, method TEXT NOT NULL, confirmed INTEGER NOT NULL DEFAULT 0,
         confirmed_by INTEGER, created_at TEXT, note TEXT, UNIQUE(norm_code, article, category_code))""",
    """CREATE TABLE IF NOT EXISTS field_provenance(decision_id INTEGER NOT NULL, field TEXT NOT NULL,
         source TEXT NOT NULL,                     -- official_metadata | full_text | auto_classification | human_review | user_input
         method TEXT, confidence TEXT, quote TEXT, set_at TEXT, user_id INTEGER, PRIMARY KEY(decision_id, field))""",
    """CREATE TABLE IF NOT EXISTS research_results(id INTEGER PRIMARY KEY, owner_id INTEGER NOT NULL, created_at TEXT,
         question TEXT, sample_id TEXT, mode TEXT, funnel TEXT, n_exact INTEGER, n_potential INTEGER, n_incompatible INTEGER,
         n_stats INTEGER, stats TEXT, description_analysis TEXT, data_version TEXT, code_version TEXT)""",
]

# Подання (VIEW) схеми 4: обчислюються з основних таблиць, тому не можуть розсинхронізуватися з ними.
_VIEWS = [
    # Неексклюзивні статуси запису (рішення може мати кілька одночасно)
    """CREATE VIEW IF NOT EXISTS decision_status_flags AS SELECT d.id AS decision_id, d.doc_id,
         CASE WHEN d.data_level='official_metadata' THEN 1 ELSE 0 END AS VERIFIED_SOURCE,
         CASE WHEN d.has_text=0 THEN 1 ELSE 0 END AS METADATA_ONLY,
         CASE WHEN d.has_text=1 THEN 1 ELSE 0 END AS FULL_TEXT_AVAILABLE,
         CASE WHEN d.pipeline_state='done' THEN 1 ELSE 0 END AS AUTO_EXTRACTED,
         CASE WHEN d.verification LIKE 'expert%' OR EXISTS(SELECT 1 FROM verification_records v WHERE v.decision_id=d.id)
              OR EXISTS(SELECT 1 FROM outcomes o WHERE o.decision_id=d.id AND o.verified LIKE 'expert%') THEN 1 ELSE 0 END AS HUMAN_REVIEWED,
         CASE WHEN d.data_level='synthetic' THEN 1 ELSE 0 END AS SYNTHETIC
       FROM decisions d""",
    # Походження кожного поля (офіційні метадані / повний текст / автоматична класифікація / перевірка людиною);
    # ручні винятки — у таблиці field_provenance (мають пріоритет).
    """CREATE VIEW IF NOT EXISTS decision_field_provenance AS SELECT d.id AS decision_id, d.doc_id,
         coalesce((SELECT source FROM field_provenance p WHERE p.decision_id=d.id AND p.field='requisites'),
           CASE d.data_level WHEN 'official_metadata' THEN 'official_metadata' WHEN 'synthetic' THEN 'synthetic'
                WHEN 'legacy' THEN 'legacy_import' ELSE 'user_input' END) AS requisites_source,
         coalesce((SELECT source FROM field_provenance p WHERE p.decision_id=d.id AND p.field='category'),
           CASE WHEN d.category IS NULL THEN 'unknown' WHEN d.category_basis LIKE 'офіційний%' THEN 'official_metadata'
                ELSE 'auto_classification' END) AS category_source,
         CASE WHEN d.has_text=1 THEN d.text_level ELSE 'none' END AS text_source,
         coalesce((SELECT source FROM field_provenance p WHERE p.decision_id=d.id AND p.field='outcome'),
           CASE WHEN o.verified LIKE 'expert%' THEN 'human_review' WHEN o.code IS NOT NULL AND o.code != 'unknown'
                THEN 'auto_classification' ELSE 'unknown' END) AS outcome_source,
         CASE WHEN EXISTS(SELECT 1 FROM fact_states f WHERE f.decision_id=d.id AND f.verified LIKE 'expert%') THEN 'human_review'
              WHEN EXISTS(SELECT 1 FROM fact_states f WHERE f.decision_id=d.id) THEN 'auto_classification' ELSE 'unknown' END
           AS facts_source,
         CASE WHEN EXISTS(SELECT 1 FROM decision_norms n WHERE n.decision_id=d.id) THEN 'full_text' ELSE 'unknown' END AS norms_source
       FROM decisions d LEFT JOIN outcomes o ON o.decision_id=d.id""",
    """CREATE VIEW IF NOT EXISTS search_index_status AS SELECT d.id AS decision_id, d.doc_id, d.has_text, d.pipeline_state,
         d.pipeline_version, d.processed_at, d.pipeline_error,
         CASE WHEN d.pipeline_state='done' AND d.has_text=1 THEN 1 ELSE 0 END AS fts_indexed,
         (SELECT count(*) FROM decision_norms n WHERE n.decision_id=d.id) AS norms_n,
         (SELECT count(*) FROM fact_states f WHERE f.decision_id=d.id) AS facts_n,
         (SELECT count(*) FROM evidence_items e WHERE e.decision_id=d.id) AS evidence_n
       FROM decisions d""",
    """CREATE VIEW IF NOT EXISTS extracted_facts AS SELECT f.decision_id, f.proposition, f.label, f.status, f.auto_status,
         f.court_finding, f.evidence_sufficiency, f.positive_sources, f.negative_sources, f.supporting_evidence, f.explanation,
         f.verified FROM fact_states f""",
    # Дослідницькі таблиці за категоріями (спільні поля + специфічні ознаки з extracted_features)
    """CREATE VIEW IF NOT EXISTS research_admin_offence AS SELECT d.id, d.doc_id, d.cause_num, d.adjudication_date, c.name AS court,
         d.instance, d.data_level, d.text_level, o.code AS outcome, o.label AS outcome_label, o.verified AS outcome_verified,
         (SELECT group_concat(n.code||' '||n.article||CASE WHEN n.part!='' THEN ' ч.'||n.part ELSE '' END, '; ') FROM decision_norms dn
            JOIN legal_norms n ON n.id=dn.norm_id WHERE dn.decision_id=d.id AND dn.role='primary') AS primary_norm,
         (SELECT value FROM extracted_features x WHERE x.decision_id=d.id AND x.feature='penalty_type') AS penalty_type,
         (SELECT value FROM extracted_features x WHERE x.decision_id=d.id AND x.feature='fine_uah') AS fine_uah,
         (SELECT value FROM extracted_features x WHERE x.decision_id=d.id AND x.feature='license_suspension') AS license_suspension,
         (SELECT status FROM fact_states f WHERE f.decision_id=d.id AND f.proposition='refusal_exam') AS refusal_exam_status,
         (SELECT group_concat(e.evidence_type||':'||e.state, '; ') FROM evidence_items e WHERE e.decision_id=d.id) AS evidence
       FROM decisions d LEFT JOIN courts c ON c.id=d.court_id LEFT JOIN outcomes o ON o.decision_id=d.id
       WHERE d.category='admin_offence'""",
    """CREATE VIEW IF NOT EXISTS research_criminal AS SELECT d.id, d.doc_id, d.cause_num, d.adjudication_date, c.name AS court,
         d.instance, d.data_level, d.text_level, o.code AS outcome, o.label AS outcome_label, o.verified AS outcome_verified,
         (SELECT group_concat(n.code||' '||n.article||CASE WHEN n.part!='' THEN ' ч.'||n.part ELSE '' END, '; ') FROM decision_norms dn
            JOIN legal_norms n ON n.id=dn.norm_id WHERE dn.decision_id=d.id AND dn.role='primary') AS primary_norm,
         (SELECT value FROM extracted_features x WHERE x.decision_id=d.id AND x.feature='sanction_type') AS sanction_type,
         (SELECT value FROM extracted_features x WHERE x.decision_id=d.id AND x.feature='sanction_term') AS sanction_term,
         (SELECT value FROM extracted_features x WHERE x.decision_id=d.id AND x.feature='fine_uah') AS fine_uah,
         (SELECT value FROM extracted_features x WHERE x.decision_id=d.id AND x.feature='probation') AS probation,
         (SELECT value FROM extracted_features x WHERE x.decision_id=d.id AND x.feature='plea_agreement') AS plea_agreement
       FROM decisions d LEFT JOIN courts c ON c.id=d.court_id LEFT JOIN outcomes o ON o.decision_id=d.id
       WHERE d.category='criminal'""",
    """CREATE VIEW IF NOT EXISTS research_civil AS SELECT d.id, d.doc_id, d.cause_num, d.adjudication_date, c.name AS court,
         d.instance, d.data_level, d.text_level, o.code AS outcome, o.label AS outcome_label, o.verified AS outcome_verified,
         (SELECT value FROM extracted_features x WHERE x.decision_id=d.id AND x.feature='amount_awarded_uah') AS amount_awarded_uah,
         (SELECT name FROM dictionaries k WHERE k.kind='cause_categories' AND k.code=d.category_code) AS cause_category
       FROM decisions d LEFT JOIN courts c ON c.id=d.court_id LEFT JOIN outcomes o ON o.decision_id=d.id
       WHERE d.category='civil'""",
    """CREATE VIEW IF NOT EXISTS research_commercial AS SELECT d.id, d.doc_id, d.cause_num, d.adjudication_date, c.name AS court,
         d.instance, d.data_level, d.text_level, o.code AS outcome, o.label AS outcome_label, o.verified AS outcome_verified,
         (SELECT value FROM extracted_features x WHERE x.decision_id=d.id AND x.feature='amount_awarded_uah') AS amount_awarded_uah,
         (SELECT name FROM dictionaries k WHERE k.kind='cause_categories' AND k.code=d.category_code) AS cause_category
       FROM decisions d LEFT JOIN courts c ON c.id=d.court_id LEFT JOIN outcomes o ON o.decision_id=d.id
       WHERE d.category='commercial'""",
    """CREATE VIEW IF NOT EXISTS research_administrative AS SELECT d.id, d.doc_id, d.cause_num, d.adjudication_date,
         c.name AS court, d.instance, d.data_level, d.text_level, o.code AS outcome, o.label AS outcome_label,
         o.verified AS outcome_verified,
         (SELECT name FROM dictionaries k WHERE k.kind='cause_categories' AND k.code=d.category_code) AS cause_category
       FROM decisions d LEFT JOIN courts c ON c.id=d.court_id LEFT JOIN outcomes o ON o.decision_id=d.id
       WHERE d.category='administrative'""",
]

_INDEXES = [
    'CREATE INDEX IF NOT EXISTS ix_dec_date ON decisions(adjudication_date)',
    'CREATE INDEX IF NOT EXISTS ix_dec_court ON decisions(court_id)',
    'CREATE INDEX IF NOT EXISTS ix_dec_cat ON decisions(category, adjudication_date)',
    'CREATE INDEX IF NOT EXISTS ix_dec_catcode ON decisions(category_code)',
    'CREATE INDEX IF NOT EXISTS ix_dec_case ON decisions(case_id)',
    'CREATE INDEX IF NOT EXISTS ix_dec_text ON decisions(has_text, pipeline_state)',
    'CREATE INDEX IF NOT EXISTS ix_dec_level ON decisions(data_level)',
    'CREATE INDEX IF NOT EXISTS ix_dec_owner ON decisions(owner_id)',
    'CREATE INDEX IF NOT EXISTS ix_dec_cause ON decisions(cause_num)',
    'CREATE INDEX IF NOT EXISTS ix_src_dec ON source_documents(decision_id)',
    'CREATE INDEX IF NOT EXISTS ix_dn_norm ON decision_norms(norm_id, role)',
    'CREATE INDEX IF NOT EXISTS ix_fa_dec ON factual_assertions(decision_id)',
    'CREATE INDEX IF NOT EXISTS ix_fs_prop ON fact_states(proposition, status)',
    'CREATE INDEX IF NOT EXISTS ix_ev_type ON evidence_items(evidence_type, state)',
    'CREATE INDEX IF NOT EXISTS ix_out_code ON outcomes(category, code)',
    'CREATE INDEX IF NOT EXISTS ix_feat ON extracted_features(feature)',
    'CREATE INDEX IF NOT EXISTS ix_err_job ON import_errors(job_id)',
    'CREATE INDEX IF NOT EXISTS ix_hist_owner ON analyst_history(owner_id, id)',
    'CREATE INDEX IF NOT EXISTS ix_res_owner ON analysis_results(owner_id, id)',
    'CREATE INDEX IF NOT EXISTS ix_vers_dec ON decision_versions(decision_id)',
    'CREATE INDEX IF NOT EXISTS ix_parties_dec ON parties(decision_id)',
    'CREATE INDEX IF NOT EXISTS ix_proc_dec ON proceedings(decision_id)',
    'CREATE INDEX IF NOT EXISTS ix_ncm_art ON norm_category_map(article, norm_code)',
    'CREATE INDEX IF NOT EXISTS ix_dec_pipe ON decisions(pipeline_state)',
    'CREATE INDEX IF NOT EXISTS ix_rr_owner ON research_results(owner_id, id)',
]

FTS_DDL = ("CREATE VIRTUAL TABLE IF NOT EXISTS decisions_fts USING fts5(body, content='', contentless_delete=1, "
           "tokenize='unicode61 remove_diacritics 2')")
# старіші SQLite (< 3.43) не мають contentless_delete — тоді звичайна таблиця FTS5 (зберігає копію основ слів)
FTS_DDL_FALLBACK = "CREATE VIRTUAL TABLE IF NOT EXISTS decisions_fts USING fts5(body, tokenize='unicode61 remove_diacritics 2')"
FTS_VOCAB_DDL = "CREATE VIRTUAL TABLE IF NOT EXISTS decisions_fts_vocab USING fts5vocab(decisions_fts, 'row')"


def now() -> str:
    return datetime.now().isoformat(timespec='seconds')


def fts5_available() -> bool:
    try:
        with closing(sqlite3.connect(':memory:')) as c:
            c.execute("CREATE VIRTUAL TABLE t USING fts5(x)")
        return True
    except sqlite3.Error:
        return False


def _migration_v2(c: sqlite3.Connection) -> None:
    # v22.0.0-dev → додано колонку для збереження автоматичного результату поряд з експертним
    cols = {r[1] for r in c.execute('PRAGMA table_info(outcomes)')}
    if 'auto_code' not in cols:
        c.execute('ALTER TABLE outcomes ADD COLUMN auto_code TEXT')


def _migration_v3(c: sqlite3.Connection) -> None:
    cols = {r[1] for r in c.execute('PRAGMA table_info(similarity_pairs)')}
    if 'synthetic' not in cols:
        c.execute('ALTER TABLE similarity_pairs ADD COLUMN synthetic INTEGER NOT NULL DEFAULT 0')


def _seed_categories(c: sqlite3.Connection) -> None:
    import json as _json

    from . import categories as _cats
    for key in _cats.ORDER:
        m = _cats.get(key)
        if m is None:
            continue
        c.execute('INSERT OR REPLACE INTO legal_categories(key, title, justice_kind_markers, norm_codes, outcome_codes, table_fields, '
                  'updated_at) VALUES(?,?,?,?,?,?,?)', (key, m.title, _json.dumps(list(m.justice_kind_markers), ensure_ascii=False),
                                                       _json.dumps(list(m.norm_codes), ensure_ascii=False),
                                                       _json.dumps(m.outcomes, ensure_ascii=False),
                                                       _json.dumps(list(m.table_fields), ensure_ascii=False), now()))


def _migration_v4(c: sqlite3.Connection) -> None:
    # v22.1: нові таблиці / подання створюються в _DDL / _VIEWS (IF NOT EXISTS); дані користувача не змінюються.
    # Зіставлення «норма → категорія ЄДРСР» будується з уже завантаженого довідника cause_categories.
    pass


def _migration_v5(c: sqlite3.Connection) -> None:
    # v23.0: нормативна база, посилання рішень на норми, черга повних текстів, навчальні приклади —
    # нові таблиці створюються з LAW_DDL (IF NOT EXISTS); наявні дані рішень не змінюються.
    pass


MIGRATIONS = {2: _migration_v2, 3: _migration_v3, 4: _migration_v4, 5: _migration_v5}


class CorpusDB:
    """Доступ до бази корпусу. Короткоживучі з'єднання (thread-safe), запис серіалізовано блокуванням процесу,
    WAL дозволяє читати під час імпорту."""

    connection_factory = None      # лише для тестів, див. connect()

    def __init__(self, path, *, app_version: str = '22.0.0', backup_dir=None, create: bool = True):
        self.path = Path(path)
        self.app_version = app_version
        self.backup_dir = Path(backup_dir) if backup_dir else self.path.parent / 'backups'
        self._wlock = threading.RLock()
        self.fts = False
        self.last_backup: Path | None = None
        if create:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.migration_notes: list[str] = []
        self.migrate()

    # ── з'єднання ──
    def connect(self) -> sqlite3.Connection:
        # Єдина точка розширення для ТЕСТІВ: фабрика з'єднань задається лише з conftest.py (його немає в релізі) і діє
        # тільки за fixtures_allowed(). У production ``connection_factory`` = None, жодних підмін SQL не відбувається.
        from .opendata import fixtures_allowed
        fac = type(self).connection_factory if fixtures_allowed() else None
        kw = {'factory': fac} if fac is not None else {}
        c = sqlite3.connect(str(self.path), timeout=30, isolation_level=None, check_same_thread=False, **kw)
        c.row_factory = sqlite3.Row
        c.execute('PRAGMA busy_timeout=30000')
        c.execute('PRAGMA foreign_keys=ON')
        c.execute('PRAGMA synchronous=NORMAL')
        c.execute('PRAGMA cache_size=-32000')       # ≈32 МБ на з'єднання — обмеження пам'яті
        c.execute('PRAGMA temp_store=MEMORY')
        return c

    @contextmanager
    def read(self):
        with closing(self.connect()) as c:
            yield c

    @contextmanager
    def write(self):
        """Одна транзакція запису (BEGIN IMMEDIATE … COMMIT / ROLLBACK)."""
        with self._wlock, closing(self.connect()) as c:
            c.execute('BEGIN IMMEDIATE')
            try:
                yield c
            except BaseException:
                c.execute('ROLLBACK')
                raise
            else:
                c.execute('COMMIT')

    def scalar(self, sql: str, args=()):
        with self.read() as c:
            r = c.execute(sql, args).fetchone()
            return r[0] if r else None

    def rows(self, sql: str, args=()) -> list[dict]:
        with self.read() as c:
            return [dict(r) for r in c.execute(sql, args)]

    # ── схема / міграції ──
    def _version(self, c) -> int:
        try:
            r = c.execute("SELECT value FROM schema_meta WHERE key='schema_version'").fetchone()
            return int(r[0]) if r else 0
        except sqlite3.Error:
            return 0

    def migrate(self) -> None:
        existed = self.path.is_file() and self.path.stat().st_size > 0
        with closing(self.connect()) as c:
            cur = self._version(c)
            has_tables = bool(c.execute("SELECT count(*) FROM sqlite_master WHERE type='table'").fetchone()[0])
            try:
                c.execute('PRAGMA journal_mode=WAL')
            except sqlite3.Error:
                pass
        if cur > SCHEMA_VERSION:
            raise RuntimeError(f'База корпусу має новішу схему ({cur}) ніж ця програма ({SCHEMA_VERSION}). Оновіть JuriMetrics.')
        backup = ''
        # v23: міграція 4 → 5 лише ДОДАЄ нові таблиці (нормативна база, тексти, розмітка) в одній транзакції й не змінює
        # наявних рядків; повна копія багатогігабайтної бази (627 тис. записів) тут не потрібна. Для старіших схем —
        # як і раніше, перевірена резервна копія перед міграцією.
        additive_only = cur >= 4 and all(v in ADDITIVE_MIGRATIONS for v in range(cur + 1, SCHEMA_VERSION + 1))
        if additive_only and existed and has_tables and cur < SCHEMA_VERSION:
            self.migration_notes.append(f'Схему корпусу оновлено {cur}→{SCHEMA_VERSION}: додано таблиці нормативної бази й повних '
                                        'текстів (наявні дані не змінювалися).')
        if existed and has_tables and cur < SCHEMA_VERSION and not additive_only:
            from jurimetrics_ai.autonomous_engine.migration import verified_backup
            self.last_backup = verified_backup(self.path, self.backup_dir, label='before_corpus_migration',
                                               app_version=self.app_version)
            backup = str(self.last_backup)
            self.migration_notes.append(f'Перед оновленням схеми корпусу {cur}→{SCHEMA_VERSION} створено перевірену копію: '
                                        f'{self.last_backup.name}')
        self.fts = fts5_available()
        with self.write() as c:
            from jurimetrics_ai.legal23.ddl import LAW_DDL, LAW_FTS, LAW_INDEXES
            for ddl in _DDL + LAW_DDL:
                c.execute(ddl)
            for ddl in _INDEXES + LAW_INDEXES:
                c.execute(ddl)
            for ddl in _VIEWS:
                c.execute(ddl)
            _seed_categories(c)
            if self.fts:
                try:
                    c.execute(FTS_DDL)
                    mode = 'contentless_delete'
                except sqlite3.Error:
                    c.execute(FTS_DDL_FALLBACK)
                    mode = 'content'
                if c.execute("SELECT value FROM schema_meta WHERE key='fts_mode'").fetchone() is None:
                    c.execute("INSERT INTO schema_meta(key, value) VALUES('fts_mode', ?)", (mode,))
                c.execute(FTS_VOCAB_DDL)
                for ddl in LAW_FTS:
                    c.execute(ddl)
            v = self._version(c)
            if v == 0 and not existed:
                v = SCHEMA_VERSION            # нова база створена одразу в актуальній схемі
                c.execute('INSERT OR REPLACE INTO schema_migrations(version, applied_at, app_version, backup, note) '
                          'VALUES(?,?,?,?,?)', (SCHEMA_VERSION, now(), self.app_version, '', 'створено нову базу корпусу'))
            for target in sorted(MIGRATIONS):
                if v < target:
                    MIGRATIONS[target](c)
                    c.execute('INSERT OR REPLACE INTO schema_migrations(version, applied_at, app_version, backup, note) '
                              'VALUES(?,?,?,?,?)', (target, now(), self.app_version, backup, f'міграція до схеми {target}'))
                    v = target
            if v < SCHEMA_VERSION:
                v = SCHEMA_VERSION
            c.execute("INSERT OR REPLACE INTO schema_meta(key, value) VALUES('schema_version', ?)", (str(v),))
            c.execute("INSERT OR REPLACE INTO schema_meta(key, value) VALUES('fts5', ?)", ('1' if self.fts else '0',))
            c.execute("INSERT OR IGNORE INTO schema_meta(key, value) VALUES('created_at', ?)", (now(),))
            c.execute("INSERT OR REPLACE INTO schema_meta(key, value) VALUES('app_version', ?)", (self.app_version,))

    # ── журнал ──
    def audit(self, action: str, *, target: str = '', user_id: int | None = None, details: dict | None = None, c=None) -> None:
        args = (now(), user_id, action, target, json.dumps(details or {}, ensure_ascii=False, default=str)[:20000])
        sql = 'INSERT INTO audit_logs(ts, user_id, action, target, details) VALUES(?,?,?,?,?)'
        if c is not None:
            c.execute(sql, args)
        else:
            with self.write() as w:
                w.execute(sql, args)

    # ── надійність ──
    def integrity(self, *, quick: bool = False) -> dict:
        t0 = time.perf_counter()
        with self.read() as c:
            res = [r[0] for r in c.execute('PRAGMA quick_check' if quick else 'PRAGMA integrity_check')]
            fk = [dict(r) for r in c.execute('PRAGMA foreign_key_check').fetchmany(20)]
            counts = {t: c.execute(f'SELECT count(*) FROM {t}').fetchone()[0]
                      for t in ('decisions', 'source_documents', 'courts', 'cases', 'outcomes', 'factual_assertions',
                                'evidence_items', 'legal_norms', 'decision_norms', 'import_jobs', 'audit_logs')}
            sha_bad = 0
            if not quick:
                # вибіркова перевірка незмінності первинних документів (до 200 найновіших)
                import hashlib
                import zlib
                for r in c.execute('SELECT sha256, content, compressed FROM source_documents ORDER BY id DESC LIMIT 200'):
                    data = r['content'] or b''
                    try:
                        raw = zlib.decompress(data) if r['compressed'] else data
                    except zlib.error:
                        sha_bad += 1
                        continue
                    if hashlib.sha256(raw).hexdigest() != r['sha256']:
                        sha_bad += 1
        ok = res == ['ok'] and not fk and not sha_bad
        return {'ok': ok, 'integrity': res[:10], 'foreign_keys': fk, 'source_sha_mismatch': sha_bad, 'counts': counts,
                'seconds': round(time.perf_counter() - t0, 3), 'schema_version': SCHEMA_VERSION}

    def backup(self, *, label: str = 'manual', folder=None) -> Path:
        from jurimetrics_ai.autonomous_engine.migration import verified_backup
        with self._wlock:            # жодного запису під час копіювання
            p = verified_backup(self.path, Path(folder) if folder else self.backup_dir, label=label, app_version=self.app_version)
        self.audit('backup', target=str(p))
        return p

    def restore(self, backup_path) -> dict:
        """Відновлення з перевіреної копії БЕЗ перейменування/видалення відкритого файлу: копія перевіряється, поточний
        стан зберігається окремою копією, далі сторінки копії записуються в той самий файл через SQLite backup API."""
        backup_path = Path(backup_path)
        with closing(sqlite3.connect(f'file:{backup_path.as_posix()}?mode=ro', uri=True)) as src:
            chk = src.execute('PRAGMA integrity_check').fetchone()[0]
            if chk != 'ok':
                raise RuntimeError(f'Копія пошкоджена ({chk}) — відновлення скасовано, поточна база не змінена.')
            safety = self.backup(label='before_restore')
            with self._wlock, closing(self.connect()) as dst:
                src.backup(dst)
        self.migrate()
        self.audit('restore', target=str(backup_path), details={'safety_copy': str(safety)})
        return {'restored_from': str(backup_path), 'safety_copy': str(safety), 'integrity': self.integrity(quick=True)}

    def data_version(self) -> str:
        """Відбиток стану корпусу (для відтворюваності результатів аналізу)."""
        with self.read() as c:
            r = c.execute('SELECT count(*), coalesce(max(id),0), coalesce(max(updated_at),\'\') FROM decisions').fetchone()
            o = c.execute('SELECT count(*), coalesce(max(updated_at),\'\') FROM outcomes').fetchone()
        return f'd{r[0]}-{r[1]}-{r[2]}|o{o[0]}-{o[1]}'

    def size_info(self) -> dict:
        out = {'db_bytes': self.path.stat().st_size if self.path.is_file() else 0}
        wal = Path(str(self.path) + '-wal')
        out['wal_bytes'] = wal.stat().st_size if wal.is_file() else 0
        return out

    def checkpoint(self) -> None:
        with self._wlock, closing(self.connect()) as c:
            c.execute('PRAGMA wal_checkpoint(TRUNCATE)')


def default_path(profile_dir) -> Path:
    return Path(profile_dir) / CORPUS_FILE
