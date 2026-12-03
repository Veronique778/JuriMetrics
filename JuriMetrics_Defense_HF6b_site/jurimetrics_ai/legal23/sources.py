"""JuriMetrics 23.0 — політика джерел даних і архів legacy.

Правило: дослідницька вибірка, пошук, статистика й AI-аналітик за замовчуванням працюють ЛИШЕ з офіційними даними
(офіційні метадані ЄДРСР + повні тексти, прив'язані до них). Дані попередніх версій (legacy, v20/v21), синтетичні й
ручні документи ніколи не змішуються з ними мовчки: кожен запис має видимий тип джерела, а legacy-база переноситься до
окремого архівного сховища (перевірена копія), звідки її можна відкрити лише явно.

Архівування НЕ видаляє і НЕ перейменовує файл autonomous_ai.sqlite3 (на Windows відкриту базу SQLite перейменувати не можна —
WinError 32; крім того, це дані користувача). Створюється перевірена копія (SQLite backup API → integrity_check → однакова
кількість рядків у кожній таблиці → SHA-256 → маніфест), після чого політика «legacy_archived» вимикає автоматичне
перенесення legacy до корпусу, а записи legacy, уже перенесені раніше, виключаються з усіх розрахунків за замовчуванням.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
from pathlib import Path

from .lawbase import now

LEGACY_FILE = 'autonomous_ai.sqlite3'
SOURCE_LABELS = {
    'OFFICIAL_METADATA': 'Офіційні метадані ЄДРСР (без повного тексту)',
    'OFFICIAL_FULLTEXT': 'Офіційний повний текст (отримано з doc_url офіційних метаданих, прив\'язку перевірено)',
    'VERIFIED_LOCAL_DOCUMENT': 'Локальний файл, прив\'язку до запису ЄДРСР перевірено за реквізитами',
    'LOCAL_DOCUMENT': 'Локальний файл, прив\'язку перевірено частково',
    'LEGACY': 'Архів попередніх версій (v20/v21) — не використовується в розрахунках за замовчуванням',
    'SYNTHETIC': 'СИНТЕТИЧНІ тестові дані — не реальна судова практика',
    'MANUAL': 'Документ, доданий вручну (без офіційних метаданих)',
}


def _meta_get(db, key):
    v = db.scalar('SELECT value FROM schema_meta WHERE key=?', (key,))
    try:
        return json.loads(v) if v else None
    except ValueError:
        return v


def _meta_set(db, key, value):
    with db.write() as c:
        c.execute('INSERT OR REPLACE INTO schema_meta(key, value) VALUES(?,?)', (key, json.dumps(value, ensure_ascii=False)))


def _counts(path: Path) -> dict:
    con = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)
    try:
        names = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' "
                                           "AND sql NOT LIKE 'CREATE VIRTUAL%'")]
        out = {}
        for n in names:
            try:
                out[n] = con.execute(f'SELECT count(*) FROM "{n}"').fetchone()[0]
            except sqlite3.DatabaseError:
                out[n] = None
        return out
    finally:
        con.close()


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def legacy_status(corpus) -> dict:
    p = Path(corpus.profile_dir) / LEGACY_FILE
    st = {'path': str(p), 'exists': p.is_file(), 'archived': _meta_get(corpus.db, 'legacy_archived'),
          'in_corpus': int(corpus.db.scalar("SELECT count(*) FROM decisions WHERE data_level='legacy'") or 0)}
    if p.is_file():
        try:
            st['records'] = _counts(p).get('ae_cases', 0)
        except sqlite3.DatabaseError as exc:
            st['records'] = None
            st['error'] = str(exc)
    return st


def archive_legacy(corpus) -> dict:
    """Перевірена архівна копія legacy-бази + політика виключення legacy з розрахунків. Ідемпотентно."""
    src = Path(corpus.profile_dir) / LEGACY_FILE
    if not src.is_file():
        # The user may have moved the legacy DB after archiving it. Never
        # discard the pointer to an existing verified archive in that case.
        previous = _meta_get(corpus.db, 'legacy_archived')
        if isinstance(previous, dict) and previous.get('path') and Path(previous['path']).is_file():
            return {'status': 'archived', 'archive': previous['path'],
                    'note': 'Оригіналу legacy вже немає, попередня перевірена архівна копія збережена.'}
        if not previous:
            _meta_set(corpus.db, 'legacy_archived', {'at': now(), 'path': None, 'note': 'legacy-бази немає в профілі'})
        return {'status': 'absent', 'note': 'файлу autonomous_ai.sqlite3 у профілі немає — архівувати нічого'}
    stamp = now().replace(':', '').replace('-', '')[:15]
    archive_root = Path(corpus.profile_dir) / 'archive'
    archive_root.mkdir(parents=True, exist_ok=True)
    # Multiple exports in the same second must NEVER overwrite an earlier
    # verified backup. mkdtemp also prevents a race between two processes.
    dst_dir = Path(tempfile.mkdtemp(prefix=f'legacy_{stamp}_', dir=archive_root))
    dst = dst_dir / LEGACY_FILE
    s = sqlite3.connect(src.resolve().as_uri() + '?mode=ro', uri=True)
    d = sqlite3.connect(str(dst))
    try:
        s.backup(d)            # узгоджена копія навіть якщо базу відкрито іншим з'єднанням
    finally:
        d.close()
        s.close()
    con = sqlite3.connect(dst.resolve().as_uri() + '?mode=ro', uri=True)
    try:
        integrity = con.execute('PRAGMA integrity_check').fetchone()[0]
    finally:
        con.close()
    a, b = _counts(src), _counts(dst)
    ok = integrity == 'ok' and a == b
    manifest = {'created_at': now(), 'source': str(src), 'archive': str(dst), 'sha256': _sha(dst), 'size': dst.stat().st_size,
                'integrity_check': integrity, 'tables': b, 'counts_equal': a == b, 'verified': ok,
                'note': 'Архівна копія бази попередніх версій (v20/v21). Оригінал не змінено й не видалено.'}
    (dst_dir / 'MANIFEST.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    if not ok:
        return {'status': 'failed', 'manifest': manifest, 'note': 'копію не підтверджено — політику не змінено, оригінал не зачеплено'}
    _meta_set(corpus.db, 'legacy_archived', {'at': manifest['created_at'], 'path': str(dst), 'sha256': manifest['sha256'],
                                             'records': b.get('ae_cases', 0)})
    corpus.db.audit('legacy_archived', details={'archive': str(dst), 'records': b.get('ae_cases', 0)})
    return {'status': 'archived', 'manifest': manifest, 'records': b.get('ae_cases', 0),
            'note': 'legacy-записи більше не переносяться до корпусу й не входять до розрахунків за замовчуванням'}


def legacy_policy_active(corpus) -> bool:
    return bool(_meta_get(corpus.db, 'legacy_archived'))


def counters(corpus, *, sample_n: int | None = None) -> dict:
    """Окремі лічильники для панелі аналітики (ніколи не підсумовуються в одне «записів у базі»)."""
    q = corpus.db.scalar
    leg = legacy_status(corpus)
    out = {
        'official_metadata': int(q("SELECT count(*) FROM decisions WHERE data_level='official_metadata'") or 0),
        'official_fulltext': int(q("SELECT count(*) FROM decisions WHERE data_level='official_metadata' AND has_text=1 "
                                   "AND text_level='official_text'") or 0),
        'local_fulltext': int(q("SELECT count(*) FROM decisions WHERE data_level='official_metadata' AND has_text=1 "
                                "AND text_level='user_text'") or 0),
        'verified_links': int(q("SELECT count(DISTINCT decision_id) FROM text_link_checks WHERE status='verified'") or 0),
        'processed_texts': int(q("SELECT count(*) FROM decisions WHERE data_level='official_metadata' AND has_text=1 "
                                 "AND pipeline_state='done'") or 0),
        'with_outcome': int(q("SELECT count(*) FROM outcomes o JOIN decisions d ON d.id=o.decision_id WHERE "
                              "d.data_level='official_metadata' AND o.code NOT IN ('unknown','interim')") or 0),
        'expert_verified': int(q("SELECT count(*) FROM outcomes o JOIN decisions d ON d.id=o.decision_id WHERE "
                                 "d.data_level='official_metadata' AND o.verified LIKE 'expert%'") or 0),
        'legacy_in_corpus': leg['in_corpus'], 'legacy_archive_records': leg.get('records'),
        'legacy_archived': bool(leg['archived']),
        'synthetic': int(q("SELECT count(*) FROM decisions WHERE data_level='synthetic'") or 0),
        'manual': int(q("SELECT count(*) FROM decisions WHERE data_level='manual'") or 0),
        'legal_acts': int(q('SELECT count(*) FROM legal_acts WHERE has_text=1') or 0),
        'legal_articles': int(q('SELECT count(*) FROM legal_articles') or 0),
        'current_sample': sample_n,
        # доопрацювання 2026-11-09: тексти в карантині не використовуються в пошуку, статистиці й висновках AI
        'quarantined_texts': int(q("SELECT count(*) FROM text_quarantine WHERE status='pending'") or 0),
    }
    out['available_fulltext'] = out['official_fulltext'] + out['local_fulltext']
    return out


COUNTER_LABELS = [
    ('official_metadata', 'Офіційні метадані ЄДРСР'), ('available_fulltext', 'Доступні повні тексти'),
    ('verified_links', 'Тексти з перевіреною прив\'язкою'), ('processed_texts', 'Оброблені тексти'),
    ('with_outcome', 'Рішення з визначеним результатом'), ('expert_verified', 'Перевірено експертом'),
    ('current_sample', 'Поточна вибірка'), ('legacy_archive_records', 'Архів legacy (не в розрахунках)'),
    ('legal_articles', 'Статей у нормативній базі'),
    ('quarantined_texts', 'Тексти в карантині (не використовуються до ручної перевірки)'),
]
