"""V24.1: походження ТЕКСТУ перевіряється на рівні конкретного source_document, а не лише запису decisions.

Текст придатний для навчання / оцінювання / наукових метрик, лише якщо одночасно:
  1. рішення має офіційні метадані ЄДРСР (decisions.data_level = 'official_metadata'), не належить користувачу (owner_id IS NULL),
     не вилучене з реєстру;
  2. документ — офіційний повний текст (source_documents.kind = 'full_text'), а не manual_upload / legacy_text / synthetic_text;
  3. хеш документа збігається з поточним текстом рішення (source_documents.sha256 = decisions.text_sha256) — тобто це саме той
     текст, що пройшов імпорт / перевірку, а не стара чи підкладена версія;
  4. текст має рівень official_text АБО цей конкретний документ (source_document_id) пройшов перевірку прив'язки (status='verified');
  5. документ не перебуває в карантині (pending / rejected) і не має позначки синтетики у provenance;
  6. завдання імпорту (якщо записане) не позначене як синтетичне.
"""
from __future__ import annotations

from collections import Counter

VERIFIED_TEXT_WHERE = (
    "d.data_level='official_metadata' AND d.owner_id IS NULL AND d.has_text=1 AND coalesce(d.reg_status,'active') != 'removed' "
    "AND s.kind='full_text' AND s.text IS NOT NULL AND s.sha256 = d.text_sha256 "
    "AND (d.text_level='official_text' OR EXISTS (SELECT 1 FROM text_link_checks t WHERE t.decision_id=d.id "
    "     AND t.status='verified' AND (t.source_document_id IS NULL OR t.source_document_id=s.id))) "
    "AND NOT EXISTS (SELECT 1 FROM text_quarantine q WHERE q.decision_id=d.id AND q.sha256=s.sha256 AND q.status IN ('pending','rejected')) "
    + "{NEG}"
    "AND lower(coalesce(s.provenance,'')) NOT LIKE '%synthetic%' "
    "AND coalesce(s.provenance,'') NOT LIKE '%\"original_bytes\": false%' "
    "AND NOT EXISTS (SELECT 1 FROM import_jobs j WHERE j.id=s.import_job_id AND (lower(coalesce(j.structure,'')) LIKE '%\"synthetic\": true%' "
    "     OR lower(coalesce(j.options,'')) LIKE '%synthetic%')) "
    # V25.1.2: документ отримано САМЕ з офіційного doc_url цього запису (так пише TextFetcher); файли, імпортовані з диска
    # (TXT / RTF з downloads, verified_texts тощо), навіть із рівнем official_text чи перевіреними реквізитами — ні
    "AND replace(replace(lower(coalesce(s.origin,'')),'https://',''),'http://','') = "
    "replace(replace(lower(coalesce(d.doc_url,'#')),'https://',''),'http://','') "
    "AND lower(coalesce(d.doc_url,'')) LIKE '%://od.reyestr.court.gov.ua/files/%'"
)


# V25.1 hotfix: старі тексти, для яких ПЕРЕВІРКА реквізитів цього ж документа дала «частково» / «неможливо перевірити» /
# «розбіжність» і після неї не було підтвердження, НЕ вважаються підтвердженими (раніше рівень official_text їх «рятував»).
# Повторне отримання оригіналу з doc_url (TextFetcher reverify) додає перевірку «verified» — і текст підтверджується чесно.
NEG_LINK_CLAUSE = (
    "AND NOT EXISTS (SELECT 1 FROM text_link_checks tn WHERE tn.decision_id=d.id AND tn.source_document_id=s.id "
    "     AND tn.status IN ('partial','unverifiable','mismatch') AND NOT EXISTS (SELECT 1 FROM text_link_checks tv "
    "     WHERE tv.decision_id=d.id AND tv.source_document_id=s.id AND tv.status='verified' AND tv.id > tn.id)) ")
VERIFIED_TEXT_WHERE = VERIFIED_TEXT_WHERE.replace('{NEG}', NEG_LINK_CLAUSE)


def _has_tables(db, names) -> bool:
    have = {r['name'] for r in db.rows("SELECT name FROM sqlite_master WHERE type='table'")}
    return all(n in have for n in names)


def where_clause(db) -> str:
    """Предикат з урахуванням того, які таблиці є у старіших базах (відсутня таблиця → відповідна умова не потрібна)."""
    w = VERIFIED_TEXT_WHERE
    from jurimetrics_ai.legal22.opendata import fixtures_allowed
    if fixtures_allowed():
        # лише pytest з JM_TEST_FIXTURES=1: тестові архіви мають маркер синтетики в provenance; перевірки походження
        # самого тексту (kind, хеш, рівень, карантин) лишаються. Відсіювання за маркером тестується в production-режимі.
        w = w[:w.index("AND lower(coalesce(s.provenance,''))")]
    if not _has_tables(db, ['text_quarantine']):
        w = w.replace("AND NOT EXISTS (SELECT 1 FROM text_quarantine q WHERE q.decision_id=d.id AND q.sha256=s.sha256 AND q.status IN ('pending','rejected')) ", '')
    if not _has_tables(db, ['text_link_checks']):
        w = w.replace(NEG_LINK_CLAUSE, '')
        w = w.replace("OR EXISTS (SELECT 1 FROM text_link_checks t WHERE t.decision_id=d.id "
                      "     AND t.status='verified' AND (t.source_document_id IS NULL OR t.source_document_id=s.id))", '')
    return w


def verified_texts(db, ids: list[int], stats: Counter | None = None, *, chunk: int = 400) -> dict[int, str]:
    """{decision_id: текст} лише для документів, що пройшли всі 6 умов. ``stats['provenance_rejected']`` — скільки ids відкинуто."""
    out: dict[int, str] = {}
    w = where_clause(db)
    for i in range(0, len(ids), chunk):
        part = ids[i:i + chunk]
        for r in db.rows(f"SELECT s.decision_id, s.text FROM source_documents s JOIN decisions d ON d.id=s.decision_id "
                         f"WHERE s.decision_id IN ({','.join('?' * len(part))}) AND {w} ORDER BY s.id DESC", part):
            out.setdefault(r['decision_id'], r['text'])
    if stats is not None:
        stats['provenance_checked'] += len(ids)
        stats['provenance_rejected'] += len(set(ids) - set(out))
    return out


def audit_counts(db) -> dict:
    """Скільки текстів проходить / не проходить кожну умову (для звіту та Training Center)."""
    q = lambda sql: db.scalar(sql) or 0  # noqa: E731
    base = "FROM source_documents s JOIN decisions d ON d.id=s.decision_id"
    return {
        'source_documents': q('SELECT count(*) FROM source_documents'),
        'by_kind': {r['kind']: r['n'] for r in db.rows('SELECT kind, count(*) n FROM source_documents GROUP BY kind')},
        'full_text_on_official': q(f"SELECT count(*) {base} WHERE s.kind='full_text' AND d.data_level='official_metadata'"),
        'hash_mismatch': q(f"SELECT count(*) {base} WHERE s.kind='full_text' AND d.data_level='official_metadata' "
                           f"AND (d.text_sha256 IS NULL OR s.sha256 != d.text_sha256)"),
        'verified_texts': q(f"SELECT count(DISTINCT s.decision_id) {base} WHERE {where_clause(db)}"),
    }
