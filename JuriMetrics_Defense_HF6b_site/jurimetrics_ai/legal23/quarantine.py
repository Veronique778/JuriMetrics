"""JuriMetrics 23.0 — карантин повних текстів і контрольована ручна перевірка (доопрацювання 2026-11-09).

Правило: текст, реквізити якого СУПЕРЕЧАТЬ офіційним метаданим запису (номер справи або дата рішення), не стає текстом
рішення — незалежно від того, звідки він: файл користувача, «Прив'язка текстів» чи завантаження з офіційного doc_url.
Такий текст не обробляється конвеєром і тому не потрапляє ні в пошук, ні в статистику, ні у висновки AI-аналітика.
Оригінальні байти зберігаються в ``text_quarantine`` до ручного рішення.

Ручна процедура (``review``):
  * лише для запису зі статусом ``pending``; повторний розгляд закритого запису заборонено;
  * обов'язкові ідентифікатор користувача й письмове обґрунтування (не коротше ``MIN_NOTE`` символів);
  * ``confirm`` → текст прив'язується зі статусом перевірки ``manual_confirmed`` (видно в типі джерела й журналі), рішення
    обробляється заново; якщо в рішення вже інший текст — лише з явним ``replace=True``;
  * ``reject`` → текст лишається в карантині як відхилений (для аудиту), рішення не змінюється;
  * КОЖНА дія, зокрема відмова через неповні реквізити, записується в ``text_review_log`` і в загальний журнал аудиту.

Тексти, прив'язані попередніми версіями всупереч цьому правилу (v23.0 зберігав офіційний текст і лише ЗАПИСУВАВ
``mismatch``), переносяться в карантин один раз під час відкриття бази (``retro_quarantine``) — тільки після перевіреної
резервної копії змінюваних рядків (``backup_rows``: integrity_check + рівність кількостей рядків; з 09.11.2026 — не повна
копія бази, щоб великий профіль не блокував запуск). Якщо переносити нічого — база не змінюється й копія не створюється.
"""
from __future__ import annotations

import hashlib
import json
import zlib

from .lawbase import now

MIN_NOTE = 15
RETRO_FLAG = 'quarantine_retro_done'


class _ReviewRace(RuntimeError):
    """Another reviewer has already disposed of the pending item."""
SOURCE_UK = {'official_download': 'завантажено з офіційного doc_url', 'local_file': 'файл користувача («Повні тексти»)',
             'attach': 'файл користувача («Прив\'язка текстів» за ID у назві)', 'legacy_link': 'прив\'язано попередньою версією'}


def _log(c, action: str, *, qid=None, did=None, actor=None, note: str = '', details: dict | None = None) -> None:
    c.execute('INSERT INTO text_review_log(at, quarantine_id, decision_id, action, actor_id, note, details) VALUES(?,?,?,?,?,?,?)',
              (now(), qid, did, action, actor, (note or '')[:2000], json.dumps(details or {}, ensure_ascii=False, default=str)[:20000]))


def put(c, decision_id: int, raw: bytes, text: str, *, source: str, origin: str = '', encoding: str = '', mime: str = '',
        intended_level: str = 'user_text', reason: str = '', checks: dict | None = None, job_id=None, provenance: dict | None = None,
        kind: str = 'full_text') -> int:
    """Покласти текст у карантин (у межах транзакції ``c``). Той самий файл для того самого рішення не дублюється."""
    sha = hashlib.sha256(raw).hexdigest()
    ex = c.execute('SELECT id FROM text_quarantine WHERE decision_id=? AND sha256=?', (decision_id, sha)).fetchone()
    if ex:
        return int(ex[0])
    qid = c.execute('INSERT INTO text_quarantine(decision_id, created_at, source, origin, kind, sha256, size, encoding, mime, content, '
                    'compressed, text, intended_level, reason, checks, job_id, provenance) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                    (decision_id, now(), source, (origin or '')[:1000], kind, sha, len(raw), encoding, mime, zlib.compress(raw, 6), 1,
                     text, intended_level, (reason or '')[:1000], json.dumps(checks or {}, ensure_ascii=False),
                     job_id, json.dumps(provenance or {}, ensure_ascii=False, default=str))).lastrowid
    _log(c, 'quarantined', qid=qid, did=decision_id, note=reason, details={'source': source, 'checks': checks or {}, 'sha256': sha})
    return int(qid)


def _clear_derived(c, did: int, fts: bool) -> None:
    """Усе, що конвеєр АВТОМАТИЧНО витягнув із тексту, видаляється (експертні позначки лишаються)."""
    c.execute("DELETE FROM factual_assertions WHERE decision_id=? AND verified='auto'", (did,))
    c.execute("DELETE FROM fact_states WHERE decision_id=? AND verified='auto'", (did,))
    c.execute("DELETE FROM evidence_items WHERE decision_id=? AND verified='auto'", (did,))
    c.execute("DELETE FROM extracted_features WHERE decision_id=? AND verified='auto'", (did,))
    c.execute("DELETE FROM outcomes WHERE decision_id=? AND verified NOT LIKE 'expert%'", (did,))
    for t in ('parties', 'proceedings', 'decision_norms', 'decision_sections', 'decision_legal_references'):
        c.execute(f'DELETE FROM {t} WHERE decision_id=?', (did,))
    c.execute("DELETE FROM embeddings WHERE decision_id=? AND model='tf-reasoning'", (did,))
    if fts:
        try:
            c.execute('DELETE FROM decisions_fts WHERE rowid=?', (did,))
        except Exception:  # noqa: BLE001 — індекс без запису для цього рішення
            pass


def _stored_bytes(content, compressed) -> tuple[bytes, str]:
    """(байти, опис пошкодження або ''). Пошкоджений / відсутній вміст повертається як є, без винятку."""
    if content is None:
        return b'', 'вміст відсутній'
    if isinstance(content, str):
        content = content.encode('utf-8')
    content = bytes(content)
    if not compressed:
        return content, ''
    try:
        return zlib.decompress(content), ''
    except zlib.error as exc:
        return content, f'zlib: {exc}'


def move_current_text(c, did: int, *, reason: str, checks: dict, source: str = 'legacy_link', fts: bool = True) -> int | None:
    """Перенести ПОТОЧНИЙ текст рішення в карантин: оригінальні байти → text_quarantine, похідні дані видаляються,
    рішення стає «лише метадані» (has_text=0)."""
    d = c.execute('SELECT has_text, text_sha256, text_level FROM decisions WHERE id=?', (did,)).fetchone()
    if not d or not d['has_text']:
        return None
    s = c.execute('SELECT id, origin, kind, encoding, mime, content, compressed, text, provenance, import_job_id FROM source_documents '
                  'WHERE decision_id=? AND sha256=? ORDER BY id DESC LIMIT 1', (did, d['text_sha256'])).fetchone()
    if s is None:
        return None
    raw, damaged = _stored_bytes(s['content'], s['compressed'])
    try:
        prov = json.loads(s['provenance'] or '{}')
    except ValueError:
        prov = {}
    if damaged:
        # D10 (10.11.2026): пошкоджені збережені байти більше не зривають перенесення. Вони зберігаються в карантині
        # БЕЗ ЗМІН (нічого не втрачається), запис позначається, а підтвердити такий текст не можна — лише відхилити.
        prov = dict(prov, content_damaged={'error': damaged, 'stored_compressed': int(bool(s['compressed'])),
                                           'note': 'збережені байти не розпаковуються; у карантині — точно як були в базі'})
        reason = f'{reason}; оригінальні байти пошкоджені ({damaged}) — підтвердження неможливе'
    qid = put(c, did, raw, s['text'] or '', source=source, origin=s['origin'] or '', encoding=s['encoding'] or '',
              mime=s['mime'] or '', intended_level=d['text_level'] or 'user_text', reason=reason, checks=checks,
              job_id=s['import_job_id'], provenance=prov, kind=s['kind'] or 'full_text')
    _clear_derived(c, did, fts)
    c.execute('DELETE FROM source_documents WHERE id=?', (s['id'],))
    c.execute("UPDATE decisions SET has_text=0, text_len=NULL, text_sha256=NULL, text_level='none', pipeline_state='pending', "
              "pipeline_version=NULL, updated_at=? WHERE id=?", (now(), did))
    return qid


def list_items(db, *, status: str | None = 'pending', limit: int = 500) -> list[dict]:
    where, args = ('WHERE q.status=?', [status]) if status else ('', [])
    rows = db.rows(f'SELECT q.id, q.decision_id, d.doc_id, d.cause_num, d.adjudication_date, q.source, q.reason, q.checks, q.status, '
                   f'q.created_at, q.reviewed_at, q.reviewed_by, q.review_note, q.size, substr(q.text, 1, 600) AS excerpt '
                   f'FROM text_quarantine q JOIN decisions d ON d.id=q.decision_id {where} ORDER BY q.id LIMIT ?', args + [int(limit)])
    out = []
    for r in rows:
        x = dict(r)
        try:
            x['checks'] = json.loads(x['checks'] or '{}')
        except ValueError:
            pass
        x['source_uk'] = SOURCE_UK.get(x['source'], x['source'])
        out.append(x)
    return out


def counts(db) -> dict:
    return {r['status']: r['n'] for r in db.rows('SELECT status, count(*) AS n FROM text_quarantine GROUP BY status')}


def review(corpus, qid: int, *, action: str, actor_id: int | None, note: str,
           username: str | None = None, password: str | None = None,
           replace: bool = False, process: bool = True) -> dict:
    """Ручне рішення щодо тексту в карантині тільки після перевірки пароля локального акаунта.

    ``actor_id`` — твердження клієнта, а НЕ підтвердження особи. Ця функція повторно звіряє його
    з результатом перевірки логіна/пароля у Native Store. Коли actor_id=None, ID береться з
    перевіреного логіна. Це необхідно і для GUI, і для CLI, і для програмного API.
    """
    db = corpus.db
    rows = db.rows('SELECT * FROM text_quarantine WHERE id=?', (int(qid),))
    if not rows:
        raise ValueError(f'Запису карантину №{qid} немає.')
    q = rows[0]
    did = q['decision_id']
    verified_actor = None

    def refuse(msg: str):
        with db.write() as c:
            _log(c, 'refused', qid=q['id'], did=did, actor=verified_actor, note=msg, details={'action': action, 'note': note or ''})
        raise ValueError(msg)

    if action not in ('confirm', 'reject'):
        refuse(f'Невідома дія «{action}» (дозволено: confirm / reject).')
    if q['status'] != 'pending':
        refuse(f'Запис карантину №{qid} уже розглянуто ({q["status"]}) — повторний розгляд заборонено.')
    if action == 'confirm':
        try:
            damaged = (json.loads(q['provenance'] or '{}') or {}).get('content_damaged')
        except (ValueError, AttributeError):
            damaged = None
        if damaged:
            refuse('Оригінальні байти цього тексту пошкоджені — його неможливо звірити з першоджерелом, тому підтвердження '
                   'заборонено. Можна лише відхилити запис або завантажити текст заново з офіційного джерела.')
    if not username or not password:
        refuse('Для ручного рішення потрібні логін і пароль локального облікового запису.')
    # Не довіряти actor_id, переданому з командного рядка чи віджета. Використовуємо
    # той самий PBKDF2/compare_digest-механізм, що й справжня форма входу застосунку.
    from desktop_app.native_store import Store
    verified_actor = Store(home=corpus.profile_dir).login_user(username, password)
    if not verified_actor or (actor_id is not None and int(actor_id) != int(verified_actor)):
        verified_actor = None
        refuse('Не вдалося перевірити особу: неправильний логін, пароль або ID користувача.')
    actor_id = int(verified_actor)
    if len((note or '').strip()) < MIN_NOTE:
        refuse(f'Потрібне письмове обґрунтування (щонайменше {MIN_NOTE} символів): що саме перевірено й за яким джерелом.')
    note = note.strip()
    if action == 'reject':
        try:
            with db.write() as c:
                changed = c.execute("UPDATE text_quarantine SET status='rejected', reviewed_at=?, reviewed_by=?, review_note=? "
                                    "WHERE id=? AND status='pending'", (now(), actor_id, note, q['id'])).rowcount
                if changed != 1:
                    raise _ReviewRace()
                _log(c, 'rejected', qid=q['id'], did=did, actor=actor_id, note=note)
                db.audit('text_quarantine_reject', user_id=actor_id, target=str(did), details={'quarantine_id': q['id'], 'note': note}, c=c)
        except _ReviewRace:
            refuse('Цей запис карантину вже розглянув інший користувач. Оновіть список.')
        return {'status': 'rejected', 'quarantine_id': q['id'], 'decision_id': did}
    d = db.rows('SELECT has_text, text_sha256 FROM decisions WHERE id=?', (did,))[0]
    if d['has_text'] and d['text_sha256'] != q['sha256'] and not replace:
        refuse('Рішення вже має інший текст — підтвердження з заміною лише явно (replace=True).')
    from jurimetrics_ai.legal22.opendata import store_text
    raw = zlib.decompress(q['content']) if q['compressed'] else q['content']
    try:
        prov = json.loads(q['provenance'] or '{}')
    except ValueError:
        prov = {}
    prov = dict(prov, manual_review={'actor_id': actor_id, 'at': now(), 'note': note, 'quarantine_id': q['id'],
                                     'original_checks': q['checks'], 'reason': q['reason']})
    try:
        with db.write() as c:
            # BEGIN IMMEDIATE serializes review transactions: stale UI/CLI snapshots cannot
            # confirm a text that another reviewer has already approved or rejected.
            state = c.execute('SELECT status FROM text_quarantine WHERE id=?', (q['id'],)).fetchone()
            if state is None or state['status'] != 'pending':
                raise _ReviewRace()
            new = store_text(c, did, raw, q['text'] or '', kind=q['kind'] or 'full_text', origin=q['origin'] or '',
                             encoding=q['encoding'] or '', mime=q['mime'] or '', job_id=q['job_id'], text_level=q['intended_level'],
                             provenance=prov)
            if not new:
                c.execute("UPDATE decisions SET has_text=1, text_sha256=?, text_level=?, pipeline_state='pending', pipeline_version=NULL, "
                          'updated_at=? WHERE id=?', (q['sha256'], q['intended_level'], now(), did))
            sid = c.execute('SELECT id FROM source_documents WHERE decision_id=? AND sha256=? ORDER BY id DESC LIMIT 1',
                            (did, q['sha256'])).fetchone()
            c.execute('INSERT INTO text_link_checks(decision_id, source_document_id, checked_at, status, checks, note) VALUES(?,?,?,?,?,?)',
                      (did, sid[0] if sid else None, now(), 'manual_confirmed', q['checks'],
                       f'ручне підтвердження (карантин №{q["id"]}, користувач #{actor_id}): {note}'))
            c.execute("UPDATE text_quarantine SET status='confirmed', reviewed_at=?, reviewed_by=?, review_note=? WHERE id=?",
                      (now(), actor_id, note, q['id']))
            _log(c, 'confirmed', qid=q['id'], did=did, actor=actor_id, note=note, details={'replace': bool(replace)})
            db.audit('text_quarantine_confirm', user_id=actor_id, target=str(did), details={'quarantine_id': q['id'], 'note': note}, c=c)
    except _ReviewRace:
        refuse('Цей запис карантину вже розглянув інший користувач. Оновіть список.')
    out = {'status': 'confirmed', 'quarantine_id': q['id'], 'decision_id': did}
    if process:
        out['pipeline'] = corpus.process(ids=[did], workers=0)
    return out


def _retro_candidates(db) -> list[tuple[int, dict, str]]:
    """Рішення, ПОТОЧНИЙ текст яких має останню перевірку прив'язки з суперечністю (за правилом 2026-11-09)."""
    rows = db.rows("SELECT t.decision_id, t.status, t.checks FROM text_link_checks t "
                   "JOIN source_documents s ON s.id=t.source_document_id JOIN decisions d ON d.id=t.decision_id "
                   "WHERE d.has_text=1 AND s.sha256=d.text_sha256 "
                   "AND t.id=(SELECT max(t2.id) FROM text_link_checks t2 WHERE t2.source_document_id=s.id)")
    out = []
    for r in rows:
        if r['status'] == 'manual_confirmed':
            continue
        try:
            ch = json.loads(r['checks'] or '{}')
        except ValueError:
            ch = {}
        if r['status'] == 'mismatch' or ch.get('date') is False or ch.get('cause_num') is False:
            out.append((r['decision_id'], ch, r['status']))
    return out


def _decision_tables(c) -> list[str]:
    out = []
    for (name,) in c.execute("SELECT name FROM sqlite_master WHERE type='table' AND sql NOT LIKE 'CREATE VIRTUAL%' "
                             "AND name NOT LIKE 'sqlite_%' ORDER BY name"):
        cols = {r[1] for r in c.execute(f'PRAGMA table_info("{name}")')}
        if 'decision_id' in cols:
            out.append(name)
    return out


def backup_rows(db, decision_ids, *, label: str = 'before_text_quarantine_rows'):
    """Перевірена копія ЛИШЕ рядків, пов'язаних із цими рішеннями: decisions + усі таблиці з decision_id.

    Розмір копії не залежить від розміру корпусу. Перевірка: integrity_check копії й рівність кількостей рядків.
    Результат — окремий файл SQLite і маніфест .json (SHA-256) у теці резервних копій бази."""
    import os
    import sqlite3
    from contextlib import closing
    from datetime import datetime
    from pathlib import Path
    ids = sorted({int(x) for x in decision_ids})
    folder = Path(db.backup_dir)
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    target = folder / f'{label}_{Path(db.path).stem}_{stamp}.sqlite3'
    tmp = target.with_suffix('.partial')
    counts = {}
    try:
        with db._wlock, closing(db.connect()) as src, closing(sqlite3.connect(tmp)) as dst:
            src.execute('BEGIN')
            tables = ['decisions'] + _decision_tables(src)
            for t in tables:
                ddl = src.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (t,)).fetchone()[0]
                dst.execute(ddl)
                key = 'id' if t == 'decisions' else 'decision_id'
                n = 0
                for i in range(0, len(ids), 500):
                    part = ids[i:i + 500]
                    rows = src.execute(f'SELECT * FROM "{t}" WHERE {key} IN ({",".join("?" * len(part))})', part).fetchall()
                    if rows:
                        dst.executemany(f'INSERT INTO "{t}" VALUES ({",".join("?" * len(rows[0]))})', [tuple(r) for r in rows])
                    n += len(rows)
                counts[t] = n
            src.execute('COMMIT')
            dst.commit()
            if dst.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                raise RuntimeError('копія рядків не пройшла integrity_check')
            got = {t: dst.execute(f'SELECT count(*) FROM "{t}"').fetchone()[0] for t in tables}
            if got != counts:
                raise RuntimeError(f'кількість рядків у копії не збігається: {counts} ≠ {got}')
        os.replace(tmp, target)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    sha = hashlib.sha256(target.read_bytes()).hexdigest()
    with open(target.with_suffix('.json'), 'w', encoding='utf-8') as fh:
        json.dump({'source': str(db.path), 'backup': str(target), 'created_at': now(), 'kind': 'rows_before_change',
                   'decision_ids': ids[:10000], 'counts': counts, 'integrity': 'ok', 'sha256': sha}, fh, ensure_ascii=False, indent=1)
        fh.flush()
        os.fsync(fh.fileno())
    return target


def retro_quarantine(corpus) -> dict:
    db = corpus.db
    if db.scalar('SELECT value FROM schema_meta WHERE key=?', (RETRO_FLAG,)):
        return {'status': 'done_before'}
    cands = _retro_candidates(db)
    if not cands:
        with db.write() as c:
            c.execute('INSERT OR REPLACE INTO schema_meta(key, value) VALUES(?,?)', (RETRO_FLAG, json.dumps({'at': now(), 'moved': 0})))
        return {'status': 'nothing', 'moved': 0}
    # Виправлення 09.11.2026 (D8): раніше тут робилася ПОВНА перевірена копія всієї бази (на реальному профілі 5,4 ГБ —
    # десятки хвилин без вікна програми). Тепер копіюються лише рядки, які буде змінено; копія перевіряється так само.
    backup = backup_rows(db, [did for did, _ch, _st in cands], label='before_text_quarantine_rows')
    moved, failed = [], []
    with db.write() as c:
        _log(c, 'retro_backup', note=str(backup), details={'candidates': len(cands)})
        for did, ch, st in cands:
            # D10 (10.11.2026): кожен текст — окрема точка збереження. Раніше одна помилка скасовувала ВСЕ перенесення,
            # прапорець не ставився, і кожен наступний запуск створював нову копію рядків і знову падав.
            c.execute('SAVEPOINT retro_one')
            try:
                qid = move_current_text(c, did, reason=f'перевірка прив\'язки попередньою версією: {st}; реквізити суперечать метаданим',
                                        checks=ch, source='legacy_link', fts=db.fts)
                c.execute('RELEASE retro_one')
            except Exception as exc:  # noqa: BLE001 — зміни цього рішення відкочено; решта переноситься
                c.execute('ROLLBACK TO retro_one')
                c.execute('RELEASE retro_one')
                err = f'{type(exc).__name__}: {exc}'[:500]
                failed.append({'decision_id': did, 'error': err})
                _log(c, 'retro_failed', did=did, note=err, details={'checks': ch, 'status': st})
                continue
            if qid:
                moved.append(did)
        # Прапорець ставиться і за наявності помилок: повтор при кожному запуску дав би ту саму помилку й нову копію.
        # Список невдалих рішень зберігається тут і в text_review_log (дія retro_failed).
        c.execute('INSERT OR REPLACE INTO schema_meta(key, value) VALUES(?,?)',
                  (RETRO_FLAG, json.dumps({'at': now(), 'moved': len(moved), 'failed': failed[:1000], 'backup': str(backup)},
                                          ensure_ascii=False)))
    db.audit('text_quarantine_retro', details={'moved': moved[:200], 'n': len(moved), 'failed': failed[:200], 'backup': str(backup)})
    return {'status': 'moved', 'moved': len(moved), 'failed': len(failed), 'failed_ids': [f['decision_id'] for f in failed[:200]],
            'backup': str(backup)}
