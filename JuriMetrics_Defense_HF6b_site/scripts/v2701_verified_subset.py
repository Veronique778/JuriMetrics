"""V27.0.1-hf1 · ІЗОЛЬОВАНА КОПІЯ підтвердженого корпусу для перевірок (SELFTEST): лише читає робочу базу.

  python scripts/v2701_verified_subset.py --src <профіль>/corpus_v22.sqlite3 --dst <новий профіль> [--limit N]

Що копіюється:
- рішення з повним текстом ПІДТВЕРДЖЕНОГО походження (той самий SQL-предикат, що в production: VERIFIED_TEXT_WHERE);
- усі пов'язані з ними рядки: тексти й оригінальні байти, результати, норми, обставини, розділи;
- довідкові таблиці: суди, категорії, норми, нормативна база.

Історія, журнали досліджень, черги, навчальні приклади й експертні мітки НЕ копіюються. Повнотекстовий індекс копії
будується тим самим конвеєром legal22 з тих самих текстів. Джерело відкривається лише в режимі читання (mode=ro).
Після копіювання повторно перевіряється, що кожне скопійоване рішення проходить VERIFIED_TEXT_WHERE і що SHA-256
оригінальних байтів документа збігся з decisions.text_sha256. Коди завершення: 0 — готово; 20 — у джерелі немає підтверджених текстів; 1 — технічна помилка.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FULL_TABLES = ('courts', 'case_categories', 'legal_norms', 'legal_references', 'norm_category_map', 'dictionaries',
               'legal_categories', 'legal_acts', 'legal_act_versions', 'legal_articles', 'article_versions', 'legal_provisions',
               'provision_versions', 'legal_relationships', 'legal_amendments', 'legal_norm_versions')
DECISION_TABLES = ('source_documents', 'outcomes', 'decision_norms', 'fact_states', 'decision_sections',
                   'decision_legal_references', 'evidence_items', 'extracted_features', 'factual_assertions', 'parties',
                   'proceedings', 'text_link_checks', 'field_provenance', 'embeddings', 'verification_records', 'decision_versions')
NOT_COPIED = ('analyst_history', 'research_results', 'audit_logs', 'import_jobs', 'import_errors', 'sync_runs', 'sync_sources',
              'training_examples', 'expert_labels', 'text_acquisition_queue', 'text_review_log', 'similarity_pairs',
              'research_projects', 'research_samples', 'dataset_versions', 'model_versions', 'analysis_results', 'text_quarantine')


def _where() -> str:
    from jurimetrics_ai.legal22.opendata import fixtures_allowed
    from jurimetrics_ai.legal24 import provenance as P
    if fixtures_allowed():                      # лише ізольовані тести pytest (див. provenance.where_clause)
        w = P.VERIFIED_TEXT_WHERE
        return w[:w.index("AND lower(coalesce(s.provenance,''))")]
    return P.VERIFIED_TEXT_WHERE


def _cols(con, schema: str, table: str) -> list[str]:
    return [r[1] for r in con.execute(f'PRAGMA {schema}.table_info("{table}")')]


def check_copy(src_uri: str, copy_db: Path, ids: list) -> list:
    """Незалежна перевірка копії (три умови для кожного рішення):
     1) інваріант продукту: source_documents.sha256 = decisions.text_sha256 (так відбирає fetch.verified_texts);
     2) якщо є оригінальні байти (content, zlib) — SHA-256 розпакованих байтів = decisions.text_sha256;
     3) рядок копії побайтно збігається з рядком джерела (SHA-256 від text і content в обох базах).
    Повертає список id, що не пройшли. Обидві бази відкриваються ЛИШЕ для читання."""
    import zlib

    def _digest(conn, part):
        out = {}
        q = (f"SELECT d.id, d.text_sha256, s.sha256 AS s_sha, s.text, s.content FROM decisions d JOIN source_documents s "
             f"ON s.decision_id=d.id WHERE d.id IN ({','.join('?' * len(part))}) ORDER BY s.id")
        for r in conn.execute(q, part):
            did, dsha, ssha, txt, cont = r
            h = hashlib.sha256((txt or '').encode('utf-8') + b'\x00' + (bytes(cont) if cont is not None else b'')).hexdigest()
            raw_ok = None
            if cont is not None:
                try:
                    raw_ok = hashlib.sha256(zlib.decompress(cont)).hexdigest() == dsha
                except zlib.error:
                    raw_ok = False
            out.setdefault(did, []).append((dsha, ssha, h, raw_ok))
        return out
    bad = []
    srcc = sqlite3.connect(src_uri, uri=True)
    cpc = sqlite3.connect(Path(copy_db).resolve().as_uri() + '?mode=ro', uri=True)
    try:
        for k in range(0, len(ids), 500):
            part = ids[k:k + 500]
            cp, sr = _digest(cpc, part), _digest(srcc, part)
            for did in part:
                rows = cp.get(did) or []
                ok = bool(rows) and rows == sr.get(did) and any(dsha and dsha == ssha and raw_ok is not False
                                                               for dsha, ssha, _, raw_ok in rows)
                if not ok:
                    bad.append(did)
    finally:
        srcc.close()
        cpc.close()
    return bad


def verify_existing(src: Path, dst_profile: Path) -> dict:
    """V27.0.1-hf2: повторне використання ТІЄЇ САМОЇ ізольованої копії. Перевіряє: маніфест «ok»; склад копії (контрольна
    сума doc_id) збігається з маніфестом; кожен рядок копії побайтно збігається з реальною базою (лише читання)."""
    dst_profile = Path(dst_profile)
    out = {'copy': str(dst_profile), 'status': None}
    try:
        man = json.loads((dst_profile / 'verified_subset_manifest.json').read_text(encoding='utf-8'))
    except (OSError, ValueError) as e:
        return dict(out, status=f'немає маніфесту копії: {e}')
    if man.get('status') != 'ok':
        return dict(out, status=f'маніфест копії: {man.get("status")}')
    db = dst_profile / 'corpus_v22.sqlite3'
    if not db.is_file():
        return dict(out, status='немає бази копії')
    con = sqlite3.connect(db.resolve().as_uri() + '?mode=ro', uri=True)
    try:
        ids = [r[0] for r in con.execute('SELECT d.id FROM decisions d JOIN source_documents s ON s.decision_id=d.id '
                                         'GROUP BY d.id ORDER BY d.id')]
    finally:
        con.close()
    out['decisions_in_copy'] = len(ids)
    out['doc_ids_sha256'] = hashlib.sha256('\n'.join(str(i) for i in ids).encode()).hexdigest()
    if out['doc_ids_sha256'] != man.get('doc_ids_sha256'):
        return dict(out, status='склад копії не збігається з маніфестом')
    bad = check_copy(Path(src).resolve().as_uri() + '?mode=ro', db, ids)
    out['sha_mismatch'] = len(bad)
    out['manifest'] = {k: man.get(k) for k in ('verified_selected', 'verified_in_copy', 'doc_ids_sha256', 'status')}
    out['status'] = 'ok' if not bad else 'копія не збігається з реальною базою'
    return out


def find_reusable(root: Path, patterns=('jm2701hf1_*', 'jm2701hf2_*', 'jm2701hf3_*', 'jm2701hf4_*', 'jm2701hf5_*', 'jm2701hf6_*')) -> list:
    """Наявні ізольовані копії попередніх запусків SELFTEST (найновіші першими)."""
    root = Path(root)
    found = []
    for pat in patterns:
        found += [p / 'iso_corpus' for p in root.glob(pat) if (p / 'iso_corpus' / 'verified_subset_manifest.json').is_file()]
    return sorted(found, key=lambda p: (p / 'verified_subset_manifest.json').stat().st_mtime, reverse=True)


def build(src: Path, dst_profile: Path, *, limit: int | None = None, log=print) -> dict:
    t0 = time.time()
    src, dst_profile = Path(src), Path(dst_profile)
    src_uri = src.resolve().as_uri() + '?mode=ro'           # file:///C:/Users/... (пробіли кодуються) — лише читання
    ro = sqlite3.connect(src_uri, uri=True)
    ro.row_factory = sqlite3.Row
    w = _where()
    ids = [r[0] for r in ro.execute(f'SELECT DISTINCT d.id FROM decisions d JOIN source_documents s ON s.decision_id=d.id '
                                    f'WHERE {w} ORDER BY d.id' + (f' LIMIT {int(limit)}' if limit else ''))]
    ro.close()
    res = {'src': str(src), 'src_bytes': src.stat().st_size, 'dst_profile': str(dst_profile), 'verified_selected': len(ids),
           'not_copied_tables': list(NOT_COPIED), 'tables': {}}
    if not ids:
        res['status'] = 'у джерелі немає рішень з повним текстом підтвердженого походження'
        return res
    dst_profile.mkdir(parents=True, exist_ok=True)
    from jurimetrics_ai.legal22.corpus import LegalCorpus22
    c = LegalCorpus22(dst_profile)                   # схема й міграції тієї самої версії програми
    dst = Path(c.db.path)
    del c
    con = sqlite3.connect(dst.resolve().as_uri(), uri=True)
    con.execute('ATTACH DATABASE ? AS src', (src_uri,))
    con.execute('CREATE TEMP TABLE sel(id INTEGER PRIMARY KEY)')
    con.executemany('INSERT INTO sel(id) VALUES(?)', [(i,) for i in ids])
    dst_tables = {r[0] for r in con.execute("SELECT name FROM main.sqlite_master WHERE type='table'")}
    src_tables = {r[0] for r in con.execute("SELECT name FROM src.sqlite_master WHERE type='table'")}

    def copy(table: str, where: str = ''):
        if table not in dst_tables or table not in src_tables:
            return
        cols = [x for x in _cols(con, 'main', table) if x in set(_cols(con, 'src', table))]
        cl = ', '.join(f'"{x}"' for x in cols)
        con.execute(f'DELETE FROM main."{table}"')
        n = con.execute(f'INSERT INTO main."{table}"({cl}) SELECT {cl} FROM src."{table}" {where}').rowcount
        res['tables'][table] = n
    for t in FULL_TABLES:
        copy(t)
    copy('cases', 'WHERE id IN (SELECT case_id FROM src.decisions WHERE id IN (SELECT id FROM sel))')
    copy('decisions', 'WHERE id IN (SELECT id FROM sel)')
    for t in DECISION_TABLES:
        copy(t, 'WHERE decision_id IN (SELECT id FROM sel)')
    con.commit()
    con.execute('DETACH DATABASE src')
    con.close()
    # повнотекстовий індекс — тим самим конвеєром із тих самих текстів
    c = LegalCorpus22(dst_profile)
    from jurimetrics_ai.legal22.pipeline import Pipeline
    from jurimetrics_ai.legal24.provenance import verified_texts
    pl = Pipeline(c.db)
    texts = verified_texts(c.db, ids)
    n_fts = 0
    if getattr(c.db, 'fts', False):
        with c.db.write() as wc:
            for i, (did, t) in enumerate(texts.items()):
                wc.execute('DELETE FROM decisions_fts WHERE rowid=?', (did,))
                wc.execute('INSERT INTO decisions_fts(rowid, body) VALUES(?,?)', (did, pl.analyze(t)['stems']))
                n_fts += 1
                if i % 1000 == 999:
                    log(f'  індекс: {i + 1}/{len(texts)}')
    # незалежна перевірка копії (три умови для кожного рішення):
    #  1) інваріант продукту: source_documents.sha256 = decisions.text_sha256 (так відбирає fetch.verified_texts);
    #  2) якщо є оригінальні байти (content, zlib) — SHA-256 розпакованих байтів = decisions.text_sha256;
    #  3) рядок копії побайтно збігається з рядком джерела (SHA-256 від text і content в обох базах).
    bad_sha = check_copy(src_uri, Path(c.db.path), ids)
    res.update(verified_in_copy=len(texts), fts_indexed=n_fts, sha_mismatch=len(bad_sha),
               doc_ids_sha256=hashlib.sha256('\n'.join(str(i) for i in ids).encode()).hexdigest(),
               seconds=round(time.time() - t0, 1))
    res['status'] = 'ok' if len(texts) == len(ids) and not bad_sha else 'копія не збігається з джерелом'
    (dst_profile / 'verified_subset_manifest.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', type=Path, required=True)
    ap.add_argument('--dst', type=Path, required=True)
    ap.add_argument('--limit', type=int)
    ap.add_argument('--reuse-root', type=Path, help='шукати наявну копію попереднього SELFTEST тут (напр. %%TEMP%%)')
    ap.add_argument('--path-out', type=Path, help='записати сюди шлях до використаної копії')
    a = ap.parse_args(argv)
    if not a.src.is_file():
        print(json.dumps({'status': f'немає бази {a.src}'}, ensure_ascii=False))
        return 20
    if a.reuse_root:
        for cand in find_reusable(a.reuse_root):
            v = verify_existing(a.src, cand)
            print(json.dumps({'reuse_candidate': str(cand), **{k: v.get(k) for k in ('status', 'decisions_in_copy', 'sha_mismatch')}},
                             ensure_ascii=False))
            if v['status'] == 'ok':
                (cand / 'reuse_verification.json').write_text(json.dumps(v, ensure_ascii=False, indent=1), encoding='utf-8')
                if a.path_out:
                    a.path_out.write_text(str(cand), encoding='ascii', newline='')
                print(json.dumps({'reused': str(cand), 'verification': v}, ensure_ascii=False, indent=1))
                return 0
        print('придатної копії попереднього запуску немає — будується нова')
    if a.path_out:
        a.path_out.write_text(str(a.dst), encoding='ascii', newline='')
    try:
        r = build(a.src, a.dst, limit=a.limit)
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        print(json.dumps({'status': f'технічна помилка: {type(e).__name__}: {e}'}, ensure_ascii=False))
        return 1
    print(json.dumps({k: v for k, v in r.items() if k != 'not_copied_tables'}, ensure_ascii=False, indent=1))
    if not r.get('verified_selected'):
        return 20
    return 0 if r['status'] == 'ok' else 1


if __name__ == '__main__':
    sys.exit(main())
