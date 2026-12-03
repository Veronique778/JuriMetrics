"""JuriMetrics V25 Phase 1 — діагностика на комп'ютері користувача (запускає JURIMETRICS_V25_DIAGNOSTICS.bat).

Кроки:  1 залежності · 2 пошук бази · 3 READ-ONLY аудит (усі показники §2) · 4 походження старих моделей (4410 / 1747) ·
        5 перевірка офіційних джерел (реальні HTTP-запити, без обходу обмежень) · [6 синхронізація — за згодою, з резервною копією]
        · [7 навчання + inference — за окремою згодою] · 8 звіт.
Нічого не видаляє. Аудит відкриває базу лише для читання (mode=ro).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sqlite3
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
REPORT: dict = {'version': 'V25-phase1', 'started': time.strftime('%Y-%m-%dT%H:%M:%S'), 'steps': []}


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def step(name, status, **data):
    REPORT['steps'].append({'step': name, 'status': status, **data})
    log(f'[{status}] {name}', json.dumps({k: v for k, v in data.items() if not isinstance(v, (dict, list))}, ensure_ascii=False)[:300])


def ask(q: str, yes: bool) -> bool:
    if yes:
        return True
    try:
        return input(f'{q} [y/N] ').strip().lower() in ('y', 'yes', 'т', 'так')
    except EOFError:
        return False


# ───────────── 1 ─────────────
def deps():
    d = {'python': platform.python_version(), 'platform': platform.platform(), 'executable': sys.executable}
    for m in ('tkinter', 'numpy', 'psutil', 'pytest'):
        try:
            mod = __import__(m)
            d[m] = getattr(mod, '__version__', None) or getattr(mod, 'TkVersion', 'ok')
        except ImportError:
            d[m] = None
    c = sqlite3.connect(':memory:')
    d['sqlite'] = sqlite3.sqlite_version
    try:
        c.execute('CREATE VIRTUAL TABLE t USING fts5(x)')
        d['fts5'] = True
    except sqlite3.OperationalError:
        d['fts5'] = False
    step('Залежності', 'ok' if d['tkinter'] and sys.version_info >= (3, 11) else 'warn', **d)
    return d


# ───────────── 3 ─────────────
class RO:
    def __init__(self, path: Path):
        self.c = sqlite3.connect(f'file:{path.as_posix()}?mode=ro', uri=True, timeout=60)
        self.c.row_factory = sqlite3.Row
        self.c.execute('PRAGMA query_only=ON')

    def rows(self, sql, a=()):
        return [dict(r) for r in self.c.execute(sql, a).fetchall()]

    def scalar(self, sql, a=()):
        r = self.c.execute(sql, a).fetchone()
        return r[0] if r else None

    def kv(self, sql, a=()):
        return {str(r[0]): r[1] for r in self.c.execute(sql, a).fetchall()}


def audit(db: Path, out: Path, hash_sample: int) -> dict:
    from jurimetrics_ai.legal24.provenance import where_clause
    t0 = time.time()
    ro = RO(db)
    tables = {r['name'] for r in ro.rows("SELECT name FROM sqlite_master WHERE type='table'")}
    A: dict = {'db': str(db), 'size_gb': round(db.stat().st_size / 1e9, 2), 'mode': 'read-only (mode=ro, query_only)'}
    s = ro.scalar
    A['decisions_total'] = s('SELECT count(*) FROM decisions')
    A['unique_cases'] = s("SELECT count(DISTINCT cause_num) FROM decisions WHERE cause_num IS NOT NULL AND cause_num!=''")
    A['by_data_level'] = ro.kv('SELECT data_level, count(*) FROM decisions GROUP BY 1')
    A['official_metadata'] = A['by_data_level'].get('official_metadata', 0)
    A['synthetic_records'] = A['by_data_level'].get('synthetic', 0)
    A['unverified_records'] = sum(v for k, v in A['by_data_level'].items() if k != 'official_metadata')
    A['by_text_level'] = ro.kv("SELECT coalesce(text_level,'none'), count(*) FROM decisions GROUP BY 1")
    A['with_text'] = s('SELECT count(*) FROM decisions WHERE has_text=1')
    A['reg_status'] = ro.kv("SELECT coalesce(reg_status,'?'), count(*) FROM decisions GROUP BY 1")
    A['duplicate_doc_id'] = s("SELECT count(*) FROM (SELECT doc_id FROM decisions WHERE owner_id IS NULL GROUP BY doc_id HAVING count(*)>1)")
    A['duplicate_text_sha256'] = s("SELECT count(*) FROM (SELECT text_sha256 FROM decisions WHERE text_sha256 IS NOT NULL GROUP BY text_sha256 HAVING count(*)>1)")
    A['source_documents_by_kind'] = ro.kv('SELECT kind, count(*) FROM source_documents GROUP BY kind') if 'source_documents' in tables else {}
    A['source_documents_by_kind_level'] = [r for r in ro.rows(
        "SELECT s.kind, coalesce(d.text_level,'none') text_level, d.data_level, count(*) n FROM source_documents s JOIN decisions d "
        "ON d.id=s.decision_id GROUP BY 1,2,3 ORDER BY n DESC")] if 'source_documents' in tables else []
    base = 'FROM source_documents s JOIN decisions d ON d.id=s.decision_id'
    A['sha256_doc_vs_decision'] = {
        'full_text_official': s(f"SELECT count(*) {base} WHERE s.kind='full_text' AND d.data_level='official_metadata'"),
        'match': s(f"SELECT count(*) {base} WHERE s.kind='full_text' AND d.data_level='official_metadata' AND s.sha256=d.text_sha256"),
        'mismatch_or_missing': s(f"SELECT count(*) {base} WHERE s.kind='full_text' AND d.data_level='official_metadata' "
                                 f"AND (d.text_sha256 IS NULL OR s.sha256!=d.text_sha256)")}
    w = where_clause(ro)
    A['verified_official_full_texts'] = s(f'SELECT count(DISTINCT d.id) {base} WHERE {w}')
    A['neural_suitable'] = s(f"SELECT count(DISTINCT d.id) {base} WHERE {w} AND d.category_code IS NOT NULL AND d.category_code!='' "
                             f"AND d.judgment_code IN ('1','2','3')")
    # перерахунок SHA-256 самих текстів (вибірка) — виявляє пошкоджені документи
    bad, checked = [], 0
    import zlib
    for r in ro.c.execute("SELECT s.id, s.decision_id, s.sha256, s.content, s.compressed FROM source_documents s "
                          "WHERE s.kind='full_text' ORDER BY s.id LIMIT ?", (hash_sample,)):
        checked += 1
        try:
            raw = zlib.decompress(r['content']) if r['compressed'] else (r['content'] or b'')
        except zlib.error:
            raw = None
        if raw is None or hashlib.sha256(raw).hexdigest() != r['sha256']:
            bad.append(r['decision_id'])
    A['hash_recheck'] = {'checked': checked, 'corrupted_or_rehashed': len(bad), 'example_decision_ids': bad[:20],
                         'note': 'SHA-256 перераховано з оригінальних байтів (content, zlib); розбіжність або нерозпакування = пошкоджений документ'}
    A['quarantine'] = ro.kv('SELECT status, count(*) FROM text_quarantine GROUP BY 1') if 'text_quarantine' in tables else 'немає таблиці'
    A['link_checks'] = ro.kv('SELECT status, count(*) FROM text_link_checks GROUP BY 1') if 'text_link_checks' in tables else 'немає таблиці'
    A['by_justice_kind'] = ro.kv('SELECT justice_kind_code, count(*) FROM decisions GROUP BY 1')
    A['by_year'] = ro.kv("SELECT substr(adjudication_date,1,4), count(*) FROM decisions GROUP BY 1 ORDER BY 1")
    A['by_judgment_form'] = ro.kv('SELECT judgment_code, count(*) FROM decisions GROUP BY 1')
    A['top_courts'] = ro.rows("SELECT d.court_code, c.name, count(*) n FROM decisions d LEFT JOIN courts c ON c.id=d.court_id GROUP BY 1 ORDER BY n DESC LIMIT 25")
    A['top_categories_with_text'] = ro.rows("SELECT d.category_code, cc.name, count(*) n FROM decisions d LEFT JOIN case_categories cc "
                                            "ON cc.category_code=d.category_code WHERE d.has_text=1 GROUP BY 1 ORDER BY n DESC LIMIT 40")
    if 'decision_legal_references' in tables:
        A['top_articles_in_texts'] = ro.rows("SELECT r.act_key, r.article, count(DISTINCT x.decision_id) n FROM decision_legal_references x "
                                             "JOIN legal_references r ON r.id=x.reference_id GROUP BY 1,2 ORDER BY n DESC LIMIT 40")
    A['import_jobs'] = ro.rows('SELECT id, kind, status, started_at, finished_at, rows_done, inserted, updated, duplicates, removed, errors, '
                               'source_sha256 FROM import_jobs ORDER BY id') if 'import_jobs' in tables else []
    A['origin_hosts_of_texts'] = ro.kv("SELECT CASE WHEN origin LIKE 'http%' THEN substr(origin, 1, instr(substr(origin,9),'/')+8) "
                                       "ELSE coalesce(kind,'?') END h, count(*) FROM source_documents GROUP BY 1 ORDER BY 2 DESC LIMIT 20") \
        if 'source_documents' in tables else {}
    A['exclusion_reasons'] = {
        'metadata_only_no_text': s("SELECT count(*) FROM decisions WHERE data_level='official_metadata' AND coalesce(has_text,0)=0"),
        'restricted_status0': A['reg_status'].get('removed', 0),
        'text_hash_mismatch': A['sha256_doc_vs_decision']['mismatch_or_missing'],
        'text_not_official_kind': s(f"SELECT count(*) {base} WHERE s.kind!='full_text'"),
        'quarantine_pending_or_rejected': s("SELECT count(*) FROM text_quarantine WHERE status IN ('pending','rejected')") if 'text_quarantine' in tables else 0,
        'not_official_metadata': A['unverified_records'],
        'procedural_rulings (neural)': s(f"SELECT count(DISTINCT d.id) {base} WHERE {w} AND d.judgment_code NOT IN ('1','2','3')"),
    }
    A['integrity_quick_check'] = s('PRAGMA quick_check')
    A['seconds'] = round(time.time() - t0, 1)
    (out / 'audit_v25.json').write_text(json.dumps(A, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    step('Read-only аудит бази', 'ok' if A['integrity_quick_check'] == 'ok' else 'fail',
         decisions=A['decisions_total'], official=A['official_metadata'], with_text=A['with_text'],
         verified_texts=A['verified_official_full_texts'], neural_suitable=A['neural_suitable'], synthetic=A['synthetic_records'])
    return A


def factlaw_suitable(profile: Path, out: Path) -> dict:
    """Точне число документів, придатних для JM-FactLaw: справжній build_dataset (лише читання) і його статистика виключень."""
    from jurimetrics_ai.legal22.corpus import LegalCorpus22
    from jurimetrics_ai.legal23 import factlaw
    ds = factlaw.build_dataset(LegalCorpus22(profile))
    r = {'n_docs': len(ds['docs']), 'classes': len(ds['classes']), 'stats': ds.get('stats'), 'small_classes': len(ds.get('small_classes') or {})}
    step('Придатність для JM-FactLaw', 'ok', **{k: v for k, v in r.items() if k != 'stats'}, stats=r['stats'])
    return r


# ───────────── 4 ─────────────
def old_models(profile: Path, A: dict) -> dict:
    out = {}
    for kind, folder in (('neural', 'jm_neural23'), ('factlaw', 'jm_factlaw23')):
        root = profile / 'models' / folder
        vers = []
        for d in sorted(root.glob('*/meta.json')) if root.is_dir() else []:
            m = json.loads(d.read_text(encoding='utf-8'))
            vers.append({'model_id': m.get('model_id'), 'n_docs': (m.get('data') or {}).get('n_docs'), 'source_policy': m.get('source_policy'),
                         'has_dataset_manifest': (d.parent / 'dataset_manifest.json').is_file(),
                         'synthetic_docs': (m.get('data') or {}).get('synthetic_docs')})
        out[kind] = vers
    out['verdict'] = ('Старі моделі не мають переліку doc_id навчальних документів (dataset_manifest.json) і поля source_policy, тому '
                      'їхні 4410 / 1747 документів НЕ можна пов\'язати з конкретними текстами. За звітами навчання вони відбиралися '
                      'з офіційних метаданих і текстів рівня official_text або з перевіреною прив\'язкою, але відповідність хешів '
                      'документів не перевірялась. Статус verified НЕ присвоюється; придатна лише перевірена тепер підмножина '
                      f'(verified_official_full_texts = {A.get("verified_official_full_texts")}).')
    step('Походження старих моделей', 'warn', verdict=out['verdict'])
    return out


# ───────────── 5 ─────────────
def sources(profile: Path, ro_db: Path) -> dict:
    res = {'probes': []}
    man = sorted((profile / 'downloads' / 'edrsr').glob('*.provenance.json'))
    urls = [json.loads(m.read_text(encoding='utf-8')).get('url') for m in man]
    from jurimetrics_ai.legal22.fetch import probe_url
    res['not_probed'] = [{'label': 'reyestr.court.gov.ua', 'reason': 'вебінтерфейс захищено CAPTCHA — автоматизований доступ не виконується'}]
    targets = [('data.gov.ua (CKAN API, пошук наборів ЄДРСР)', 'https://data.gov.ua/api/3/action/package_search?q=%D1%81%D1%83%D0%B4%D0%BE%D0%B2%D0%B8%D1%85%20%D1%80%D1%96%D1%88%D0%B5%D0%BD%D1%8C&rows=5', 'GET', 'archive'),
               ('dsa.court.gov.ua (відкриті дані ДСА)', 'https://dsa.court.gov.ua/dsa/inshe/oddata/', 'HEAD', 'archive'),
               ('court.gov.ua (портал відкритих даних судової влади)', 'https://court.gov.ua/opendata/', 'HEAD', 'archive')]
    for u in urls:
        targets.append(('раніше завантажений офіційний архів (чи змінився на сервері?)', u, 'HEAD', 'archive'))
    try:
        ro = RO(ro_db)
        sample = ro.scalar("SELECT doc_url FROM decisions WHERE doc_url LIKE 'https://od.reyestr.court.gov.ua/%' ORDER BY id DESC LIMIT 1")
        if sample:
            targets.append(('od.reyestr.court.gov.ua (файл повного тексту за doc_url з офіційного набору)', sample, 'HEAD', 'text'))
    except sqlite3.Error:
        pass
    for label, u, m, purpose in targets:
        p = probe_url(u, purpose=purpose, method=m)
        p['label'] = label
        res['probes'].append(p)
        log(f'   {"OK " if p["ok"] else "ERR"} {p.get("status", "")} {label}: {u[:90]}')
    res['manifests'] = [json.loads(m.read_text(encoding='utf-8')) for m in man]
    step('Офіційні джерела (реальні запити)', 'ok' if any(p['ok'] for p in res['probes']) else 'fail',
         reachable=sum(p['ok'] for p in res['probes']), total=len(res['probes']))
    return res


# ───────────── 6 ─────────────
def backup_db(db: Path, profile: Path) -> Path | None:
    need = db.stat().st_size * 1.1
    free = shutil.disk_usage(profile).free
    if free < need:
        step('Резервна копія бази', 'skip', reason=f'мало місця: вільно {free/1e9:.1f} ГБ, потрібно {need/1e9:.1f} ГБ')
        return None
    dst = profile / 'backups' / f'corpus_v22_before_v25_sync_{time.strftime("%Y%m%d_%H%M%S")}.sqlite3'
    src = sqlite3.connect(f'file:{db.as_posix()}?mode=ro', uri=True)
    dc = sqlite3.connect(dst)
    src.backup(dc, pages=4096)
    dc.close()
    src.close()
    step('Резервна копія бази', 'ok', path=str(dst), gb=round(dst.stat().st_size / 1e9, 2))
    return dst


def sync(profile: Path, src_res: dict) -> dict:
    from jurimetrics_ai.jurisync.sync import JuriSync
    from jurimetrics_ai.legal22.corpus import LegalCorpus22
    js = JuriSync(LegalCorpus22(profile))
    out = []
    for m in src_res.get('manifests') or []:
        r = js.sync(url=m['url'])
        d = r.to_dict()
        out.append({k: d[k] for k in ('status', 'message', 'remote', 'seconds', 'archive_sha256')} | {'import': d['import_result']})
    step('JuriSync (інкрементальна синхронізація)', 'ok' if out and all(x['status'] in ('imported', 'up_to_date') for x in out) else 'warn',
         runs=len(out), statuses=[x['status'] for x in out])
    return {'runs': out, 'freshness': js.freshness()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--profile', type=Path, default=Path(os.environ.get('LOCALAPPDATA', '.')) / 'JuriMetricsDesktop')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--hash-sample', type=int, default=20000)
    ap.add_argument('--sync', action='store_true')
    ap.add_argument('--train', action='store_true')
    ap.add_argument('--yes', action='store_true')
    a = ap.parse_args(argv)
    out = a.out or (a.profile / 'v25_diagnostics' / time.strftime('%Y%m%d_%H%M%S'))
    out.mkdir(parents=True, exist_ok=True)
    REPORT['deps'] = deps()
    db = a.profile / 'corpus_v22.sqlite3'
    if not db.is_file():
        step('Пошук бази', 'fail', path=str(db))
    else:
        step('Пошук бази', 'ok', path=str(db), gb=round(db.stat().st_size / 1e9, 2))
        try:
            REPORT['audit'] = audit(db, out, a.hash_sample)
        except Exception as e:  # noqa: BLE001
            step('Read-only аудит бази', 'fail', error=f'{type(e).__name__}: {e}')
        try:
            REPORT['factlaw_suitable'] = factlaw_suitable(a.profile, out)
        except Exception as e:  # noqa: BLE001
            step('Придатність для JM-FactLaw', 'fail', error=str(e))
        REPORT['old_models'] = old_models(a.profile, REPORT.get('audit') or {})
        REPORT['sources'] = sources(a.profile, db)
        if a.sync and ask('Синхронізувати з офіційним набором (запис у базу; перед цим резервна копія, якщо вистачить місця)?', a.yes):
            if backup_db(db, a.profile) is not None:
                REPORT['sync'] = sync(a.profile, REPORT['sources'])
            else:
                step('JuriSync', 'skip', reason='без резервної копії база не змінюється')
        if a.train and ask('Запустити навчання JM-Neural і JM-FactLaw (10–30 хв, висока завантаженість CPU/RAM)?', a.yes):
            r = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'v241_real_run.py'), '--profile', str(a.profile), '--out',
                                str(out / 'training'), '--skip-tests'], timeout=6 * 3600)
            step('Навчання та inference', 'ok' if r.returncode == 0 else 'fail', returncode=r.returncode, results=str(out / 'training'))
        else:
            r = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'v241_real_run.py'), '--profile', str(a.profile), '--out',
                                str(out / 'inference'), '--only', 'inference'], timeout=3600)
            step('Inference наявних моделей (без навчання)', 'ok' if r.returncode == 0 else 'fail', results=str(out / 'inference'))
    REPORT['finished'] = time.strftime('%Y-%m-%dT%H:%M:%S')
    (out / 'diagnostics_v25.json').write_text(json.dumps(REPORT, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    L = ['# JuriMetrics V25 — діагностика', '', f'{REPORT["started"]} → {REPORT["finished"]} · {platform.platform()}', '',
         '| Крок | Статус | Дані |', '|---|---|---|']
    for s_ in REPORT['steps']:
        L.append(f'| {s_["step"]} | {s_["status"]} | ' + json.dumps({k: v for k, v in s_.items() if k not in ('step', 'status')},
                                                                     ensure_ascii=False, default=str)[:400].replace('|', '/') + ' |')
    (out / 'diagnostics_v25.md').write_text('\n'.join(L), encoding='utf-8')
    (a.profile / 'v25_diagnostics').mkdir(parents=True, exist_ok=True)
    (a.profile / 'v25_diagnostics' / 'LATEST.txt').write_text(str(out), encoding='utf-8')
    log('Звіт:', out / 'diagnostics_v25.md')
    return 0


if __name__ == '__main__':
    sys.exit(main())
