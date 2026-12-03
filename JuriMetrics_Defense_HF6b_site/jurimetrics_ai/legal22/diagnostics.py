"""JuriMetrics 22.1 — перевірка бази («Перевірити базу») і підготовка до пошуку.

``health()`` перевіряє ВСІ дев'ять можливих причин порожньої видачі, названих у технічному завданні v22.1, і для кожної
повертає фактичні числа з бази, а не припущення:
  1 немає записів у базі; 2 імпортовані дані не потрапили до основної бази (стара база v20/v21 не перенесена);
  3 порожній / неповний пошуковий індекс; 4 норми не нормалізовані (рішення без норм); 5 категорії не визначені;
  6 тексти неповні / не оброблені; 7 немає перевірених записів; 8 є лише синтетичні дані; 9 розрив «аналітик ↔ база ↔ пошук»
  (зіставлення норм із категоріями ЄДРСР відсутнє, тому метадані без тексту не можуть пройти фільтр норми).

``prepare()`` усуває те, що можна усунути автоматично й безпечно: переносить нові записи бази v20/v21 (стара база
відкривається лише для читання), будує зіставлення «норма → категорія» з довідника, обробляє ще не оброблені тексти
в межах часового бюджету. Нічого не видаляє і не перезаписує первинні дані.
"""
from __future__ import annotations

import json
import shutil
import threading
import time
from pathlib import Path

from .schema import now

_PROCESS_LOCK = threading.Lock()      # одна обробка текстів одночасно (фонова підготовка або запит)


def _meta_get(db, key: str):
    v = db.scalar('SELECT value FROM schema_meta WHERE key=?', (key,))
    try:
        return json.loads(v) if v else None
    except (TypeError, ValueError):
        return None


def _meta_set(db, key: str, value) -> None:
    with db.write() as c:
        c.execute('INSERT OR REPLACE INTO schema_meta(key, value) VALUES(?,?)', (key, json.dumps(value, ensure_ascii=False)))


def legacy_state(corpus) -> dict:
    from .legacy import legacy_count
    p = Path(corpus.profile_dir) / 'autonomous_ai.sqlite3'
    st = {'path': str(p), 'exists': p.is_file(), 'count': 0, 'stamp': None}
    if p.is_file():
        s = p.stat()
        st['count'] = legacy_count(p)
        st['stamp'] = [st['count'], int(s.st_size), int(s.st_mtime)]
    st['synced'] = _meta_get(corpus.db, 'legacy_synced')
    # Швидкодія 10.11.2026: діапазон замість LIKE — йде частковим індексом ix_dec_legacy, а не переглядом усієї таблиці
    # під час КОЖНОГО запитання AI-аналітику (те саме: усі рядки, що починаються з 'ae_cases:'; ';' — наступний символ після ':').
    st['migrated_rows'] = int(corpus.db.scalar("SELECT count(*) FROM decisions WHERE legacy_ref >= 'ae_cases:' "
                                               "AND legacy_ref < 'ae_cases;'") or 0)
    st['needs_sync'] = bool(st['count']) and (st['synced'] or {}).get('stamp') != st['stamp']
    return st


def health(corpus, owner_id: int | None = None) -> dict:
    db = corpus.db
    q = db.scalar
    total = int(q('SELECT count(*) FROM decisions') or 0)
    synthetic = int(q("SELECT count(*) FROM decisions WHERE data_level='synthetic'") or 0)
    legacy = int(q("SELECT count(*) FROM decisions WHERE data_level='legacy'") or 0)
    manual = int(q("SELECT count(*) FROM decisions WHERE data_level='manual'") or 0)
    official = int(q("SELECT count(*) FROM decisions WHERE data_level='official_metadata'") or 0)
    with_text = int(q('SELECT count(*) FROM decisions WHERE has_text=1') or 0)
    done = int(q("SELECT count(*) FROM decisions WHERE has_text=1 AND pipeline_state='done'") or 0)
    pending = int(q("SELECT count(*) FROM decisions WHERE has_text=1 AND pipeline_state!='done'") or 0)
    errors = int(q("SELECT count(*) FROM decisions WHERE pipeline_state='error'") or 0)
    from .pipeline import PIPELINE_VERSION
    old_rules = int(q("SELECT count(*) FROM decisions WHERE has_text=1 AND pipeline_state='done' AND pipeline_version!=?",
                      (PIPELINE_VERSION,)) or 0)
    fts_rows = int(q('SELECT count(*) FROM decisions_fts') or 0) if db.fts else None
    with_norms = int(q('SELECT count(DISTINCT decision_id) FROM decision_norms') or 0)
    no_cat = int(q('SELECT count(*) FROM decisions WHERE category IS NULL') or 0)
    meta_only = int(q('SELECT count(*) FROM decisions WHERE has_text=0') or 0)
    cat_dict = int(q("SELECT count(*) FROM dictionaries WHERE kind='cause_categories'") or 0)
    cat_map = int(q('SELECT count(*) FROM norm_category_map WHERE confirmed >= 0') or 0)
    known_out = int(q("SELECT count(*) FROM outcomes WHERE code NOT IN ('unknown','interim')") or 0)
    expert = int(q("SELECT count(*) FROM outcomes WHERE verified LIKE 'expert%'") or 0)
    leg = legacy_state(corpus)
    checks = []

    def chk(key, ok, title, detail, action='', severity='high'):
        checks.append({'key': key, 'ok': bool(ok), 'severity': 'ok' if ok else severity, 'title': title, 'detail': detail,
                       'action': '' if ok else action})
    chk('records', total > 0, '1. Записи в базі', f'рішень у корпусі v22: {total}',
        'Імпортуйте офіційний архів ЄДРСР або документи («Джерела та база даних»).')
    archived = _meta_get(db, 'legacy_archived')
    chk('legacy', bool(archived) or not leg['needs_sync'], '2. Дані попередніх версій (legacy)',
        (f'legacy-базу заархівовано ({(archived or {}).get("path") or "файлу немає"}); у розрахунках не використовується'
         if archived else (f'база v20/v21: {leg["count"]} записів; перенесено в корпус: {leg["migrated_rows"]}' if leg['exists']
                           else 'бази v20/v21 у профілі немає')),
        'Заархівуйте legacy-базу («Джерела, лічильники й архів» → «Архівувати legacy»), щоб вона не змішувалася з офіційними даними.',
        'medium')
    fts_ok = fts_rows is None or fts_rows >= done
    chk('fts', fts_ok and (with_text == 0 or done > 0), '3. Пошуковий індекс',
        f'FTS5: {"недоступний у цій збірці SQLite" if fts_rows is None else f"{fts_rows} документів"}; оброблених текстів: {done} з {with_text}',
        'Натисніть «Перебудувати індекс».')
    chk('norms', with_text == 0 or with_norms >= max(1, int(done * 0.5)), '4. Норми рішень',
        f'рішень із визначеними нормами: {with_norms}; оброблених текстів: {done}. Офіційні метадані норми не містять.',
        'Перебудуйте індекс; якщо норм немає в текстах — перевірте формат текстів.', 'medium')
    chk('categories', total == 0 or no_cat <= total * 0.2, '5. Вид судочинства (категорія)',
        f'без визначеного виду судочинства: {no_cat} з {total}', 'Перевірте довідник justice_kinds в архіві або обробіть тексти.',
        'medium')
    chk('texts', pending == 0, '6. Обробка повних текстів',
        f'з текстом: {with_text}; оброблено: {done}; очікують обробки: {pending}; помилки обробки: {errors}; '
        f'оброблено попередньою версією правил: {old_rules}', 'Натисніть «Перебудувати індекс».', 'medium')
    chk('verified', expert > 0 or known_out == 0, '7. Перевірені записи',
        f'визначених результатів: {known_out}; перевірено експертом: {expert}',
        'Для наукових висновків перевірте частину результатів вручну (картка рішення → «Підтвердити»).', 'low')
    chk('real', total == 0 or synthetic < total, '8. Реальні (не синтетичні) дані',
        f'синтетичних: {synthetic} з {total}; офіційних метаданих: {official}',
        'У базі лише синтетичні контрольні дані — імпортуйте реальні дані ЄДРСР.')
    link_ok = meta_only == 0 or (cat_dict > 0 and cat_map > 0)
    chk('link', link_ok, '9. Зв’язок «аналітик ↔ база ↔ пошук» для метаданих без тексту',
        f'записів без тексту: {meta_only}; категорій у довіднику: {cat_dict}; зіставлень «норма → категорія»: {cat_map}',
        'Довідник категорій відсутній або не містить назв статей — метадані без тексту не можна відібрати за нормою.', 'medium')
    try:
        du = shutil.disk_usage(str(Path(db.path).parent))
        disk = {'free_gb': round(du.free / 1e9, 2), 'total_gb': round(du.total / 1e9, 2)}
    except OSError:
        disk = {}
    last_import = db.rows("SELECT id, kind, source_path, status, finished_at, inserted, updated, duplicates, errors FROM import_jobs "
                          "ORDER BY id DESC LIMIT 1")
    return {'checks': checks, 'ok': all(c['ok'] for c in checks if c['severity'] in ('high', 'ok')),
            'counts': {'total': total, 'synthetic': synthetic, 'legacy': legacy, 'manual': manual,
                       'official_metadata': official, 'with_text': with_text,
                       'processed': done, 'pending': pending, 'old_rules': old_rules, 'errors': errors, 'fts_rows': fts_rows,
                       'with_norms': with_norms, 'no_category': no_cat, 'metadata_only': meta_only,
                       'category_dictionary': cat_dict, 'norm_category_map': cat_map, 'known_outcomes': known_out,
                       'expert_outcomes': expert},
            'legacy': leg, 'disk': disk, 'last_import': last_import[0] if last_import else None,
            'last_sync': _meta_get(db, 'official_last_sync'), 'checked_at': now()}


def prepare(corpus, *, budget_s: float = 40.0, focus_category: str = '', focus_codes: list | None = None,
            process: bool = True, include_legacy: bool = True, cancel=None, progress=None) -> dict:
    """Безпечна автоматична підготовка бази перед пошуком (див. опис модуля)."""
    t0 = time.perf_counter()
    db = corpus.db
    out = {'legacy': None, 'category_map': None, 'processed': 0, 'pending_left': 0, 'notes': []}
    leg = legacy_state(corpus)
    if _meta_get(db, 'legacy_archived'):      # v23: legacy перенесено до архіву — автоматично не переноситься
        include_legacy = False
        out['notes'].append('Дані попередніх версій (legacy) у архіві й до розрахунків не входять.')
    if leg['needs_sync'] and include_legacy:
        r = corpus.migrate_legacy(cancel=cancel, progress=progress)
        _meta_set(db, 'legacy_synced', {'stamp': leg['stamp'], 'at': now(), 'added': r.get('added', 0)})
        out['legacy'] = r
        if r.get('added') or r.get('texts_attached'):
            out['notes'].append(f'Перенесено з бази v20/v21: нових записів — {r.get("added", 0)}, текстів додано до наявних записів — '
                                f'{r.get("texts_attached", 0)} (стара база не змінювалася).')
    cat_dict = int(db.scalar("SELECT count(*) FROM dictionaries WHERE kind='cause_categories'") or 0)
    stamp = _meta_get(db, 'category_map_stamp')
    from .norms_map import map_stamp
    if cat_dict and stamp != map_stamp(cat_dict):
        # v23.1: штамп містить версію набору зіставлень — нові статті (ЦК, СК, КЗпП…) з'являються в наявних базах автоматично
        from .norms_map import refresh_category_map
        out['category_map'] = refresh_category_map(db)
        _meta_set(db, 'category_map_stamp', map_stamp(cat_dict))
    if process and not _PROCESS_LOCK.acquire(blocking=False):
        out['notes'].append('Обробка текстів уже триває у фоновому режимі — пошук виконано за поточним станом бази.')
        process = False
    elif process:
        _PROCESS_LOCK.release()
    if process:
        with _PROCESS_LOCK:
            _process_pending(corpus, out, t0, budget_s, focus_category, focus_codes, cancel, progress)
    out['seconds'] = round(time.perf_counter() - t0, 2)
    return out


def _process_pending(corpus, out, t0, budget_s, focus_category, focus_codes, cancel, progress) -> None:
    db = corpus.db
    if True:
        args, order = [], 'id'
        if focus_codes:
            order = f"CASE WHEN category_code IN ({','.join('?' * len(focus_codes))}) THEN 0 ELSE 1 END, id"
            args += list(focus_codes)
        if focus_category:
            order = 'CASE WHEN category=? THEN 0 ELSE 1 END, ' + order
            args = [focus_category] + args
        ids = [r['id'] for r in db.rows(f"SELECT id FROM decisions WHERE has_text=1 AND pipeline_state='pending' ORDER BY {order}",
                                     args)]
        done = 0
        for i in range(0, len(ids), 25):
            if (cancel and cancel()) or time.perf_counter() - t0 > budget_s:
                break
            r = corpus.pipeline.run(ids=ids[i:i + 25], workers=0)
            done += r.get('processed', 0)
            if progress:
                progress({'stage': 'pipeline', 'done': i + 25, 'total': len(ids)})
        out['processed'] = done
        out['pending_left'] = max(0, len(ids) - done)
        if done:
            corpus.search.invalidate()
            out['notes'].append(f'Оброблено тексти перед пошуком: {done}.')
        if out['pending_left']:
            out['notes'].append(f'Ще {out["pending_left"]} текстів очікують обробки (фонова обробка / «Перебудувати індекс»).')


def rebuild_index(corpus, *, cancel=None, progress=None) -> dict:
    """«Перебудувати індекс»: обробити всі тексти, що ще не оброблені або оброблені попередньою версією правил, оновити
    зіставлення «норма → категорія» і звірити кількість документів у FTS-індексі з обробленими текстами."""
    t0 = time.perf_counter()
    with _PROCESS_LOCK:
        cm = corpus.refresh_category_map()
        r = corpus.process(cancel=cancel, progress=progress)
    db = corpus.db
    done = int(db.scalar("SELECT count(*) FROM decisions WHERE has_text=1 AND pipeline_state='done'") or 0)
    fts = int(db.scalar('SELECT count(*) FROM decisions_fts') or 0) if db.fts else None
    return {'pipeline': r, 'category_map': cm, 'processed_total': done, 'fts_rows': fts,
            'fts_consistent': fts is None or fts >= done, 'seconds': round(time.perf_counter() - t0, 2)}
