"""JuriMetrics 23.0 — схема 5 корпусу: нормативна база, посилання рішень на норми, отримання повних текстів,
навчені моделі. Модуль без імпортів (використовується схемою legal22 під час міграції)."""

LAW_DDL = [
    # Нормативно-правові акти (картки). nreg — системний номер документа в базі «Законодавство України».
    """CREATE TABLE IF NOT EXISTS legal_acts(id INTEGER PRIMARY KEY, nreg TEXT NOT NULL UNIQUE, title TEXT NOT NULL,
         short_name TEXT, kind TEXT NOT NULL DEFAULT 'other',           -- constitution | code | law | other
         number TEXT, adoption_date TEXT, status TEXT, status_code INTEGER, dokid INTEGER,
         source_url TEXT, source TEXT NOT NULL,                          -- rada_open_data | lawcodex_snapshot | rada_cards | registry | user_file
         has_text INTEGER NOT NULL DEFAULT 0, title_stems TEXT, added_at TEXT, updated_at TEXT)""",
    # Редакції акта (кожен імпортований текст = окрема редакція; той самий SHA-256 не дублюється)
    """CREATE TABLE IF NOT EXISTS legal_act_versions(id INTEGER PRIMARY KEY, act_id INTEGER NOT NULL REFERENCES legal_acts(id),
         edition_date TEXT, valid_from TEXT, valid_to TEXT, is_current INTEGER NOT NULL DEFAULT 0, retrieved_at TEXT,
         source_url TEXT, source_file TEXT, sha256 TEXT NOT NULL, size INTEGER, content BLOB, n_articles INTEGER,
         imported_at TEXT, provenance TEXT, UNIQUE(act_id, sha256))""",
    """CREATE TABLE IF NOT EXISTS legal_articles(id INTEGER PRIMARY KEY, act_id INTEGER NOT NULL REFERENCES legal_acts(id),
         article TEXT NOT NULL, sort_key INTEGER NOT NULL, title TEXT, path TEXT, UNIQUE(act_id, article))""",
    """CREATE TABLE IF NOT EXISTS article_versions(id INTEGER PRIMARY KEY, article_id INTEGER NOT NULL REFERENCES legal_articles(id),
         act_version_id INTEGER NOT NULL REFERENCES legal_act_versions(id), title TEXT, text TEXT, sha256 TEXT,
         status TEXT NOT NULL DEFAULT 'active',                          -- active | excluded
         last_amended_by TEXT, last_amended_date TEXT, n_parts INTEGER, UNIQUE(article_id, act_version_id))""",
    """CREATE TABLE IF NOT EXISTS legal_provisions(id INTEGER PRIMARY KEY, article_id INTEGER NOT NULL REFERENCES legal_articles(id),
         part TEXT NOT NULL DEFAULT '', point TEXT NOT NULL DEFAULT '', subpoint TEXT NOT NULL DEFAULT '', label TEXT,
         UNIQUE(article_id, part, point, subpoint))""",
    """CREATE TABLE IF NOT EXISTS provision_versions(id INTEGER PRIMARY KEY, provision_id INTEGER NOT NULL REFERENCES legal_provisions(id),
         article_version_id INTEGER NOT NULL REFERENCES article_versions(id), text TEXT, sha256 TEXT,
         UNIQUE(provision_id, article_version_id))""",
    # Зміни (з редакційних приміток «{Із змінами, внесеними згідно із Законом № … від …}» офіційного тексту)
    """CREATE TABLE IF NOT EXISTS legal_amendments(id INTEGER PRIMARY KEY, act_id INTEGER NOT NULL REFERENCES legal_acts(id),
         article_id INTEGER REFERENCES legal_articles(id), act_version_id INTEGER REFERENCES legal_act_versions(id),
         amending_number TEXT, amending_date TEXT, kind TEXT, raw TEXT)""",
    # Зв'язки між нормами (посилання в тексті статті на інші статті / акти)
    """CREATE TABLE IF NOT EXISTS legal_relationships(id INTEGER PRIMARY KEY, from_article_id INTEGER NOT NULL REFERENCES legal_articles(id),
         to_act_key TEXT NOT NULL, to_article TEXT NOT NULL, to_part TEXT NOT NULL DEFAULT '', kind TEXT NOT NULL DEFAULT 'references',
         act_version_id INTEGER, raw TEXT, UNIQUE(from_article_id, to_act_key, to_article, to_part, kind))""",
    # Нормалізовані посилання (довідник унікальних ключів «акт / стаття / частина / пункт / підпункт»)
    """CREATE TABLE IF NOT EXISTS legal_references(id INTEGER PRIMARY KEY, act_key TEXT NOT NULL, article TEXT NOT NULL,
         part TEXT NOT NULL DEFAULT '', point TEXT NOT NULL DEFAULT '', subpoint TEXT NOT NULL DEFAULT '',
         act_id INTEGER, article_id INTEGER, label TEXT, UNIQUE(act_key, article, part, point, subpoint))""",
    # Посилання рішень на норми (з повного тексту; resolution: resolved | context | unknown_act | unregistered_act)
    """CREATE TABLE IF NOT EXISTS decision_legal_references(decision_id INTEGER NOT NULL REFERENCES decisions(id) ON DELETE CASCADE,
         reference_id INTEGER NOT NULL REFERENCES legal_references(id), role TEXT NOT NULL DEFAULT 'mentioned',
         mentions INTEGER NOT NULL DEFAULT 1, quote TEXT, start INTEGER, section TEXT, resolution TEXT, raw_act TEXT,
         applicability TEXT, article_version_id INTEGER, PRIMARY KEY(decision_id, reference_id))""",
    # Черга отримання повних текстів (лише за явною дією користувача) і перевірка прив'язки текст ↔ метадані
    """CREATE TABLE IF NOT EXISTS text_acquisition_queue(id INTEGER PRIMARY KEY, sample_id TEXT NOT NULL,
         decision_id INTEGER NOT NULL REFERENCES decisions(id) ON DELETE CASCADE, doc_url TEXT, status TEXT NOT NULL DEFAULT 'queued',
         attempts INTEGER NOT NULL DEFAULT 0, error TEXT, link_status TEXT, queued_at TEXT, done_at TEXT, owner_id INTEGER,
         UNIQUE(sample_id, decision_id))""",
    """CREATE TABLE IF NOT EXISTS research_samples(id TEXT PRIMARY KEY, owner_id INTEGER, created_at TEXT, definition TEXT,
         seed INTEGER, n_population INTEGER, n_sample INTEGER, strata TEXT, note TEXT)""",
    """CREATE TABLE IF NOT EXISTS text_link_checks(id INTEGER PRIMARY KEY, decision_id INTEGER NOT NULL REFERENCES decisions(id) ON DELETE CASCADE,
         source_document_id INTEGER, checked_at TEXT, status TEXT NOT NULL,     -- verified | partial | mismatch | unverifiable
         checks TEXT, note TEXT)""",
    # Карантин текстів (доопрацювання 2026-11-09): текст, реквізити якого суперечать метаданим, НЕ стає текстом рішення.
    # Оригінальні байти зберігаються тут до ручного рішення (confirm / reject) з обов'язковим обґрунтуванням.
    """CREATE TABLE IF NOT EXISTS text_quarantine(id INTEGER PRIMARY KEY, decision_id INTEGER NOT NULL REFERENCES decisions(id) ON DELETE CASCADE,
         created_at TEXT NOT NULL, source TEXT NOT NULL,                  -- official_download | local_file | attach | legacy_link
         origin TEXT, kind TEXT, sha256 TEXT NOT NULL, size INTEGER, encoding TEXT, mime TEXT, content BLOB, compressed INTEGER NOT NULL DEFAULT 1,
         text TEXT, intended_level TEXT NOT NULL, reason TEXT, checks TEXT, job_id INTEGER, provenance TEXT,
         status TEXT NOT NULL DEFAULT 'pending',                          -- pending | confirmed | rejected
         reviewed_at TEXT, reviewed_by INTEGER, review_note TEXT, UNIQUE(decision_id, sha256))""",
    """CREATE TABLE IF NOT EXISTS text_review_log(id INTEGER PRIMARY KEY, at TEXT NOT NULL, quarantine_id INTEGER,
         decision_id INTEGER, action TEXT NOT NULL,                       -- quarantined | confirmed | rejected | refused | retro_backup
         actor_id INTEGER, note TEXT, details TEXT)""",
    """CREATE TABLE IF NOT EXISTS training_examples(id INTEGER PRIMARY KEY, owner_id INTEGER NOT NULL, task TEXT NOT NULL,
         decision_id INTEGER REFERENCES decisions(id) ON DELETE CASCADE, input_text TEXT, label TEXT NOT NULL, split TEXT,
         group_key TEXT NOT NULL DEFAULT '', source TEXT NOT NULL DEFAULT 'human', created_at TEXT, note TEXT,
         UNIQUE(owner_id, task, decision_id, group_key))""",
]
LAW_INDEXES = [
    'CREATE INDEX IF NOT EXISTS ix_la_kind ON legal_acts(kind)',
    'CREATE INDEX IF NOT EXISTS ix_lav_act ON legal_act_versions(act_id, edition_date)',
    'CREATE INDEX IF NOT EXISTS ix_lart_act ON legal_articles(act_id, sort_key)',
    'CREATE INDEX IF NOT EXISTS ix_av_art ON article_versions(article_id)',
    'CREATE INDEX IF NOT EXISTS ix_lam_act ON legal_amendments(act_id, article_id)',
    'CREATE INDEX IF NOT EXISTS ix_lref_art ON legal_references(act_key, article)',
    'CREATE INDEX IF NOT EXISTS ix_dlr_ref ON decision_legal_references(reference_id)',
    'CREATE INDEX IF NOT EXISTS ix_taq_status ON text_acquisition_queue(status, sample_id)',
    'CREATE INDEX IF NOT EXISTS ix_tlc_dec ON text_link_checks(decision_id)',
    # D9 (10.11.2026): «остання перевірка для документа» (quarantine._retro_candidates під час запуску) без цього індексу
    # перебирала всю таблицю для КОЖНОГО тексту — O(n²): 200 тис. текстів ≈ 10 хв до появи вікна.
    'CREATE INDEX IF NOT EXISTS ix_tlc_src ON text_link_checks(source_document_id, id)',
    'CREATE INDEX IF NOT EXISTS ix_te_task ON training_examples(owner_id, task)',
    'CREATE INDEX IF NOT EXISTS ix_tq_status ON text_quarantine(status, decision_id)',
    'CREATE INDEX IF NOT EXISTS ix_trl_q ON text_review_log(quarantine_id)',
]
# Повнотекстовий індекс статей (основи слів назв і текстів) — для пошуку норм за правовою проблемою
LAW_FTS = ["CREATE VIRTUAL TABLE IF NOT EXISTS legal_articles_fts USING fts5(title_stems, disp_stems, text_stems, tokenize='unicode61')"]

# ───────────── Швидкодія AI-аналітика на великому корпусі (GUI-тест 10.11.2026) ─────────────
# Lightweight-відповідь робить ~30 підрахунків по decisions. Без покривного індексу кожен — повний перегляд таблиці
# (з raw_meta): 1,5 млн записів → 13 с, на корпусі 5,4 ГБ — хвилини. Індекси створюються НЕ під час запуску (щоб не
# затримувати вікно), а один раз у фоновому потоці першого аналізу; ANALYZE з analysis_limit дає планувальнику статистику
# (без неї запит за нормами перебирав усі рішення замість 27 рядків довідника).
QUERY_INDEXES = (
    ('ix_dec_cov', 'CREATE INDEX IF NOT EXISTS ix_dec_cov ON decisions(data_level, has_text, pipeline_state, category, '
                   'category_code, owner_id, reg_status, text_level, adjudication_date, court_code, judgment_code)'),
    ('ix_dec_legacy', 'CREATE INDEX IF NOT EXISTS ix_dec_legacy ON decisions(legacy_ref) WHERE legacy_ref IS NOT NULL'),
)
_QUERY_INDEXES_OK: set = set()


def ensure_query_indexes(db) -> dict:
    """Створити індекси швидкодії та статистику планувальника (одноразово; найкраще зусилля — помилка не зриває аналіз)."""
    key = str(getattr(db, 'path', id(db)))
    if key in _QUERY_INDEXES_OK:
        return {'status': 'ok'}
    import time as _t
    t0 = _t.perf_counter()
    try:
        have = {r['name'] for r in db.rows("SELECT name FROM sqlite_master WHERE type IN ('index','table')")}
        missing = [sql for name, sql in QUERY_INDEXES if name not in have]
        if missing or 'sqlite_stat1' not in have:
            with db.write() as c:
                for sql in missing:
                    c.execute(sql)
                c.execute('PRAGMA analysis_limit=1000')
                c.execute('ANALYZE')
        _QUERY_INDEXES_OK.add(key)
        return {'status': 'created' if missing else 'ok', 'created': len(missing), 'seconds': round(_t.perf_counter() - t0, 2)}
    except Exception as exc:  # noqa: BLE001 — напр., база зайнята імпортом: спробуємо наступного разу
        return {'status': 'error', 'error': f'{type(exc).__name__}: {exc}'}
