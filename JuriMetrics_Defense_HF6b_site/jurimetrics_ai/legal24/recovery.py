"""V25.1: відновлення й перевірка наявних повних текстів БЕЗ мережі (використовують і GUI «Повні тексти», і scripts/v251_fulltext.py).

scan — знайти бази й кеші текстів; audit_texts — перевірити кожен текст (SHA-256 байтів, формат, сторінки помилок, реквізити ↔
офіційні метадані); verified_files — перевірити downloads/verified_texts/*.txt; apply_recovery — імпорт TXT із підтвердженими
реквізитами як «відновлених» (original_bytes=false: не для навчання до отримання оригіналу за doc_url).
"""
from __future__ import annotations

import collections
import hashlib
import json
import re
import sqlite3
import time
import zlib
from pathlib import Path


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def save(out: Path, name: str, obj):
    out.mkdir(parents=True, exist_ok=True)
    (out / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), encoding='utf-8')


def ro(path: Path):
    c = sqlite3.connect(f'file:{path.as_posix()}?mode=ro', uri=True, timeout=60)
    c.row_factory = sqlite3.Row
    c.execute('PRAGMA query_only=ON')
    return c


def tables(c):
    return {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}


# ───────────────────────── scan ─────────────────────────
def scan(profile: Path, out: Path, extra_roots: list[Path]) -> dict:
    roots = [profile] + [p for p in extra_roots if p.is_dir()]
    dbs, files = [], collections.Counter()
    text_dirs = collections.Counter()
    for root in roots:
        for p in root.rglob('*'):
            try:
                if not p.is_file():
                    continue
                suf = p.suffix.lower()
                if suf in ('.sqlite3', '.sqlite', '.db') and not p.name.endswith(('-wal', '-shm')):
                    info = {'path': str(p), 'mb': round(p.stat().st_size / 1e6, 1)}
                    try:
                        c = ro(p)
                        t = tables(c)
                        big = p.stat().st_size > 200 * 1024 * 1024
                        for name in ('decisions', 'source_documents', 'records', 'documents', 'cases'):
                            if name in t:
                                # V25.1.2: для великих баз — max(rowid) (миттєво, за індексом), а не повний count(*)
                                info[name] = (c.execute(f'SELECT max(rowid) FROM "{name}"').fetchone()[0]
                                              if big and name != 'source_documents' else
                                              c.execute(f'SELECT count(*) FROM "{name}"').fetchone()[0])
                        if big:
                            info['counts_note'] = 'decisions / records / cases — max(rowid) (оцінка зверху); source_documents — точно'
                        if 'source_documents' in t:
                            info['source_documents_by_kind'] = {r[0]: r[1] for r in c.execute('SELECT kind, count(*) FROM source_documents GROUP BY 1')}
                        c.close()
                    except sqlite3.Error as e:
                        info['error'] = str(e)
                    dbs.append(info)
                elif suf in ('.rtf', '.html', '.htm', '.txt', '.doc', '.docx', '.jsonl'):
                    files[suf] += 1
                    text_dirs[str(p.parent)] += 1
            except OSError:
                continue
    res = {'roots': [str(r) for r in roots], 'databases': dbs, 'text_like_files': dict(files),
           'top_text_dirs': text_dirs.most_common(30)}
    save(out, 'scan.json', res)
    log(f'scan: баз {len(dbs)}, файлів-кандидатів {sum(files.values())}')
    return res


# ───────────────────────── audit-texts ─────────────────────────
def classify_text(meta: dict, raw: bytes | None, text: str | None, stored_sha: str):
    from jurimetrics_ai.legal22.fetch import _looks_like_block, document_format
    from jurimetrics_ai.legal23.fulltext import check_link, extract_requisites
    if raw is None:
        return 'corrupted', {'reason': 'оригінальні байти не розпаковуються'}
    if hashlib.sha256(raw).hexdigest() != stored_sha:
        return 'corrupted', {'reason': 'SHA-256 оригінальних байтів не збігається'}
    fmt = document_format(raw, '')
    if _looks_like_block(raw, 'text/html' if fmt == 'html' else ''):
        return 'block_page', {'format': fmt}
    if not text or len(text.strip()) < 100:
        return 'empty', {'format': fmt, 'chars': len((text or '').strip())}
    if fmt == 'html' and not re.search(r'[Сс]прав[аи]\s*№', text[:6000]):
        return 'error_page', {'format': fmt}
    link = check_link(meta, extract_requisites(text), by='doc_id')
    return {'verified': 'verified', 'mismatch': 'mismatch'}.get(link['status'], 'unconfirmed'), {'format': fmt, 'checks': link['checks']}


def audit_texts(db: Path, out: Path, limit: int | None) -> dict:
    from jurimetrics_ai.legal24.provenance import where_clause
    c = ro(db)
    cnt, by_kind_level, examples = collections.Counter(), collections.Counter(), collections.defaultdict(list)
    q = ("SELECT s.id sid, s.decision_id, s.kind, s.sha256, s.content, s.compressed, s.text, s.origin, d.doc_id, d.cause_num, "
         "d.adjudication_date, d.data_level, d.text_level, d.text_sha256, jf.name AS form, ct.name AS court FROM source_documents s "
         "JOIN decisions d ON d.id=s.decision_id LEFT JOIN courts ct ON ct.id=d.court_id LEFT JOIN dictionaries jf ON "
         "jf.kind='judgment_forms' AND jf.code=d.judgment_code ORDER BY s.id" + (f' LIMIT {int(limit)}' if limit else ''))
    t0, n = time.time(), 0
    per_doc = []
    for r in c.execute(q):
        n += 1
        try:
            raw = zlib.decompress(r['content']) if r['compressed'] else (r['content'] or b'')
        except zlib.error:
            raw = None
        meta = {'doc_id': r['doc_id'], 'cause_num': r['cause_num'], 'adjudication_date': (r['adjudication_date'] or '')[:10],
                'form': r['form'], 'court': r['court']}
        status, info = classify_text(meta, raw, r['text'], r['sha256'])
        current = r['sha256'] == r['text_sha256']
        key = f'{status}{"" if current else " (не поточна версія)"}'
        cnt[key] += 1
        by_kind_level[f'{r["kind"]} / {r["text_level"]} / {r["data_level"]}'] += 1
        if len(examples[key]) < 8:
            examples[key].append({'doc_id': r['doc_id'], **info})
        per_doc.append((r['doc_id'], r['decision_id'], status, current, r['kind'], r['data_level']))
        if n % 2000 == 0:
            log(f'  перевірено {n} текстів ({time.time() - t0:.0f} с)')
    w = where_clause(_RoWrap(c))
    strict = c.execute(f'SELECT count(DISTINCT d.id) FROM source_documents s JOIN decisions d ON d.id=s.decision_id WHERE {w}').fetchone()[0]
    res = {'texts_checked': n, 'by_status': dict(cnt), 'by_kind_level_data': dict(by_kind_level), 'examples': examples,
           'strict_provenance_verified_now': strict, 'seconds': round(time.time() - t0, 1),
           'status_meaning': {'verified': 'реквізити (номер справи, дата, форма) збігаються з офіційними метаданими, байти цілі',
                              'mismatch': 'реквізити суперечать — карантин', 'unconfirmed': 'реквізити не вдалося підтвердити',
                              'corrupted': 'байти пошкоджені або не збігаються з SHA-256', 'block_page': 'сторінка CAPTCHA / входу',
                              'error_page': 'HTML без реквізитів рішення', 'empty': 'порожній / дуже короткий'}}
    (out / 'texts_per_document.tsv').write_text('doc_id\tdecision_id\tstatus\tcurrent_version\tkind\tdata_level\n' +
                                               '\n'.join('\t'.join(str(x) for x in row) for row in per_doc), encoding='utf-8')
    res['old_corpora'] = reconstruct_old(c, {d for d, _i, s, cur, _k, dl in per_doc if s == 'verified' and cur and dl == 'official_metadata'})
    save(out, 'audit_texts.json', res)
    log('audit-texts:', json.dumps(res['by_status'], ensure_ascii=False), '| строго підтверджено:', strict)
    return res


class _RoWrap:
    def __init__(self, c):
        self.c = c

    def rows(self, sql, a=()):
        return [dict(r) for r in self.c.execute(sql, a)]


def reconstruct_old(c, verified_doc_ids: set) -> dict:
    """Старі корпуси (4410 JM-Neural / 1747 JM-FactLaw) не мають переліку doc_id. Відтворюємо ПРАВИЛО відбору V23 (офіційні
    метадані + текст official_text або перевірена прив'язка + офіційна категорія) і рахуємо, скільки таких документів є зараз
    і скільки з них проходять нову перевірку реквізитів."""
    rows = c.execute("SELECT d.doc_id, d.category_code, d.judgment_code FROM decisions d WHERE d.data_level='official_metadata' AND "
                     "d.has_text=1 AND (d.text_level='official_text' OR EXISTS (SELECT 1 FROM text_link_checks t WHERE t.decision_id=d.id "
                     "AND t.status='verified'))").fetchall() if 'text_link_checks' in tables(c) else []
    old_rule = len(rows)
    substantive = [r for r in rows if r['judgment_code'] in ('1', '2', '3') and r['category_code']]
    return {'old_rule_candidates_now': old_rule, 'old_rule_substantive_with_category': len(substantive),
            'of_them_verified_by_requisites': sum(1 for r in substantive if r['doc_id'] in verified_doc_ids),
            'note': 'точний склад 4410 / 1747 невідомий (у моделей немає dataset_manifest); це верхня межа за тим самим правилом'}


# ───────────────────────── verified-files ─────────────────────────
def verified_files(profile: Path, db: Path, out: Path) -> dict:
    from jurimetrics_ai.legal23.fulltext import check_link, extract_requisites
    d = profile / 'downloads' / 'verified_texts'
    files = sorted(d.glob('*.txt')) if d.is_dir() else []
    c = ro(db)
    res, cnt = [], collections.Counter()
    for f in files:
        raw = f.read_bytes()
        text = raw.decode('utf-8', 'replace')
        did = f.stem
        m = c.execute("SELECT d.id, d.doc_id, d.cause_num, d.adjudication_date, d.data_level, d.doc_url, d.has_text, d.text_sha256, "
                      "jf.name AS form, ct.name AS court FROM decisions d LEFT JOIN courts ct ON ct.id=d.court_id LEFT JOIN dictionaries "
                      "jf ON jf.kind='judgment_forms' AND jf.code=d.judgment_code WHERE d.doc_id=? AND d.owner_id IS NULL", (did,)).fetchone()
        rec = {'file': f.name, 'sha256_file': hashlib.sha256(raw).hexdigest(), 'in_db': bool(m)}
        if m and m['data_level'] == 'official_metadata':
            meta = dict(m)
            meta['adjudication_date'] = (meta['adjudication_date'] or '')[:10]
            lk = check_link(meta, extract_requisites(text), by='doc_id')
            same = None
            if m['has_text']:
                s = c.execute('SELECT text FROM source_documents WHERE decision_id=? AND sha256=?', (m['id'], m['text_sha256'])).fetchone()
                same = bool(s) and re.sub(r'\s+', ' ', s['text'] or '').strip() == re.sub(r'\s+', ' ', text).strip()
            rec.update({'link_status': lk['status'], 'checks': lk['checks'], 'db_has_text': bool(m['has_text']),
                        'same_as_db_text': same, 'doc_url': m['doc_url']})
            cnt['requisites_' + lk['status']] += 1
        else:
            cnt['not_in_official_metadata'] += 1
        res.append(rec)
    out_ = {'files': len(files), 'summary': dict(cnt), 'items': res,
            'decision': 'TXT без оригінальних байтів: при збігу реквізитів — «відновлений, зв\'язок з офіційним записом підтверджено», '
                        'але до навчання лише після повторного отримання оригіналу за doc_url (fetch-one / grow)'}
    save(out, 'verified_files.json', out_)
    log('verified-files:', dict(cnt))
    return out_


# ───────────────────────── apply-recovery ─────────────────────────
def apply_recovery(profile: Path, out: Path) -> dict:
    """TXT з verified_texts, реквізити яких збігаються з офіційними метаданими, а тексту в базі немає → імпорт як «відновлений»
    (text_level='user_text', provenance.original_bytes=false): видно в пошуку з позначкою, НЕ для навчання до отримання оригіналу."""
    from jurimetrics_ai.legal22.corpus import LegalCorpus22
    from jurimetrics_ai.legal22.opendata import store_text
    vf = json.loads((out / 'verified_files.json').read_text(encoding='utf-8'))
    corpus = LegalCorpus22(profile)
    n = 0
    with corpus.db.write() as c:
        for it in vf['items']:
            if it.get('link_status') != 'verified' or it.get('db_has_text'):
                continue
            did = c.execute("SELECT id FROM decisions WHERE doc_id=? AND data_level='official_metadata' AND owner_id IS NULL",
                            (it['file'][:-4],)).fetchone()
            if not did:
                continue
            raw = (profile / 'downloads' / 'verified_texts' / it['file']).read_bytes()
            store_text(c, did[0], raw, raw.decode('utf-8', 'replace'), kind='full_text', origin=str(profile / 'downloads' / 'verified_texts' / it['file']),
                       encoding='utf-8', mime='text/plain', text_level='user_text',
                       provenance={'recovered_from': 'downloads/verified_texts', 'original_bytes': False,
                                   'requisites_match_official_metadata': True, 'official_url': it.get('doc_url'),
                                   'note': 'оригінальний RTF відсутній; підтвердження — повторним отриманням за doc_url'})
            n += 1
    res = {'recovered_txt_imported': n}
    save(out, 'apply_recovery.json', res)
    return res




def pick_candidate(c, exclude=(), category_codes=None) -> dict | None:
    cond = " AND d.category_code IN (%s)" % ','.join('?' * len(category_codes)) if category_codes else ''
    r = c.execute("SELECT d.id, d.doc_id, d.doc_url, d.cause_num, d.category_code, d.justice_kind_code FROM decisions d "
                  "WHERE d.data_level='official_metadata' AND d.owner_id IS NULL AND coalesce(d.reg_status,'active')='active' "
                  "AND (coalesce(d.has_text,0)=0 OR EXISTS (SELECT 1 FROM source_documents s WHERE s.decision_id=d.id AND "
                  "s.sha256=d.text_sha256 AND s.provenance LIKE '%\"original_bytes\": false%')) "
                  "AND d.doc_url LIKE 'https://od.reyestr.court.gov.ua/files/%.rtf' "
                  "AND d.judgment_code IN ('1','2','3') AND length(d.doc_id) BETWEEN 5 AND 12" + cond +
                  " ORDER BY coalesce(d.has_text,0) DESC, d.adjudication_date DESC LIMIT 1", tuple(category_codes or ())).fetchone()
    return dict(r) if r else None


# ───────────────────────── V25.1.2: офлайн-переперевірка старих текстів ─────────────────────────
OFFLINE_NOTE = ('офлайн-переперевірка V25.1.2: оригінальні байти, отримані програмою з офіційного doc_url (origin = doc_url), '
                'SHA-256 цілісний, формат RTF, текст перекодовано з оригіналу, реквізити = офіційні метадані')


def _norm_url(u: str | None) -> str:
    u = (u or '').strip().lower()
    return u.split('://', 1)[-1].rstrip('/')


def _norm_text(t: str | None) -> str:
    return re.sub(r'\s+', ' ', t or '').strip()


CONTENT_FAILURES = ('corrupted_bytes', 'sha256_mismatch', 'not_rtf', 'decode_failed', 'empty_text')


def offline_reverify(db_path: Path, out: Path, *, write_db=None, backup: dict | None = None, batch: int = 500,
                     limit: int | None = None, progress=None, recheck_all: bool = False, only_ids=None) -> dict:
    """Старі тексти (наприклад, 5826 текстів V23) БЕЗ повторного завантаження: текст вважається підтвердженим, лише якщо
    ВСІ умови виконано — офіційні метадані; документ — повний текст, отриманий ПРОГРАМОЮ саме з doc_url цього запису
    (origin / provenance.url = doc_url на od.reyestr.court.gov.ua); оригінальні байти є і їхній SHA-256 = збереженому;
    формат за сигнатурою — RTF; текст, заново декодований з оригіналу, непорожній; реквізити (номер справи, дата, форма,
    суд) збігаються з офіційними метаданими; документ не в карантині й без позначок синтетики.
    Решта — у списку «потрібне повторне отримання» (з причиною) або «реквізити не підтверджено» (повторне отримання тих
    самих байтів не допоможе). ``write_db=None`` — лише підрахунок (read-only); із ``write_db`` — запис перевірок
    (text_link_checks) пакетами, лише після резервної копії."""
    from jurimetrics_ai.legal22.fetch import MIN_TEXT_CHARS, document_format
    from jurimetrics_ai.legal22.opendata import decode_document, fixtures_allowed, now
    from jurimetrics_ai.legal23.fulltext import check_link, extract_requisites
    if write_db is not None:
        from jurimetrics_ai.legal24.realcheck import require_backup
        require_backup(backup, 'офлайн-переперевірка старих текстів')
    from jurimetrics_ai.legal24.realcheck import ro as _ro
    c = _ro(Path(db_path))
    t0 = time.time()
    have_q = 'text_quarantine' in tables(c)
    official = ('official_metadata', 'synthetic') if fixtures_allowed() else ('official_metadata',)
    cnt = collections.Counter()
    per_doc = {}
    refetch, unconfirmed, examples = [], [], collections.defaultdict(list)
    last, n = 0, 0
    q = ("SELECT s.id sid, s.decision_id did, s.kind, s.sha256, s.content, s.compressed, s.text, s.origin, s.provenance, "
         "d.doc_id, d.doc_url, d.cause_num, d.adjudication_date, d.data_level, d.owner_id, d.reg_status, jf.name AS form, "
         "ct.name AS court FROM source_documents s JOIN decisions d ON d.id=s.decision_id AND s.sha256=d.text_sha256 "
         "LEFT JOIN courts ct ON ct.id=d.court_id LEFT JOIN dictionaries jf ON jf.kind='judgment_forms' AND jf.code=d.judgment_code "
         "WHERE s.id > ? " + ("" if recheck_all else
                              "AND NOT EXISTS (SELECT 1 FROM text_link_checks t WHERE t.source_document_id=s.id AND t.status='verified') ")
         + "ORDER BY s.id LIMIT ?")
    # V25.1.3: recheck_all — переперевірити ПОТОЧНИМ екстрактором і тексти з давнішою позначкою «verified» (перед навчанням:
    # у навчальну вибірку не потрапить текст, чиї реквізити зараз не підтверджуються). Позитивний результат для вже
    # підтвердженого документа не дописується повторно; негативний — записується й виключає текст (provenance.NEG_LINK_CLAUSE).
    already_ok = set()
    if recheck_all:
        already_ok = {r[0] for r in c.execute("SELECT DISTINCT source_document_id FROM text_link_checks WHERE status='verified' "
                                              "AND source_document_id IS NOT NULL")}
    while True:
        rows = c.execute(q, (last, batch)).fetchall()
        if not rows:
            break
        writes = []
        for r in rows:
            last = r['sid']
            if only_ids is not None and r['did'] not in only_ids:
                continue
            n += 1

            def fail(why, *, need_refetch=True, _r=r):
                cnt[why] += 1
                per_doc[_r['did']] = (_r['doc_id'], why)
                (refetch if need_refetch else unconfirmed).append((_r['doc_id'], _r['did'], why))
                if len(examples[why]) < 5:
                    examples[why].append(_r['doc_id'])
                if need_refetch and why in CONTENT_FAILURES:
                    # пошкоджений / не-RTF / порожній документ не може лишатися «підтвердженим» через давню позначку
                    writes.append((_r['did'], _r['sid'], 'unverifiable', {'reason': why}, None, False))
            if r['data_level'] not in official or r['owner_id'] is not None or (r['reg_status'] or 'active') == 'removed':
                cnt['not_official_or_removed'] += 1
                per_doc[r['did']] = (r['doc_id'], 'not_official_or_removed')
                continue
            prov = {}
            try:
                prov = json.loads(r['provenance'] or '{}') or {}
            except ValueError:
                pass
            if not fixtures_allowed() and 'synthetic' in (r['provenance'] or '').lower():
                cnt['synthetic_marker'] += 1
                per_doc[r['did']] = (r['doc_id'], 'synthetic_marker')
                continue
            if r['kind'] != 'full_text':
                fail('not_full_text')
                continue
            if prov.get('original_bytes') is False:
                fail('no_original_bytes')
                continue
            doc = _norm_url(r['doc_url'])
            if not doc.startswith('od.reyestr.court.gov.ua/files/') or doc != _norm_url(r['origin']):
                fail('origin_not_official_doc_url')
                continue
            try:
                raw = zlib.decompress(r['content']) if r['compressed'] else (r['content'] or b'')
            except zlib.error:
                fail('corrupted_bytes')
                continue
            if hashlib.sha256(raw).hexdigest() != r['sha256']:
                fail('sha256_mismatch')
                continue
            if document_format(raw, '') != 'rtf':
                fail('not_rtf')
                continue
            if have_q and c.execute("SELECT 1 FROM text_quarantine WHERE decision_id=? AND sha256=? AND status IN ('pending','rejected')",
                                    (r['did'], r['sha256'])).fetchone():
                cnt['quarantined'] += 1
                per_doc[r['did']] = (r['doc_id'], 'quarantined')
                continue
            try:
                text, _enc = decode_document('doc.rtf', raw)
            except Exception:  # noqa: BLE001
                fail('decode_failed')
                continue
            if len(text.strip()) < MIN_TEXT_CHARS:
                fail('empty_text')
                continue
            meta = {'cause_num': r['cause_num'], 'adjudication_date': (r['adjudication_date'] or '')[:10], 'form': r['form'],
                    'court': r['court']}
            link = check_link(meta, extract_requisites(text), by='doc_id')
            redecoded = _norm_text(text) != _norm_text(r['text'])
            if link['status'] != 'verified':
                fail(f'requisites_{link["status"]}', need_refetch=False)       # ті самі байти дадуть той самий результат
                writes.append((r['did'], r['sid'], link['status'], link['checks'], None, False))
                continue
            cnt['verified_offline'] += 1
            per_doc[r['did']] = (r['doc_id'], 'verified')
            cnt['text_redecoded'] += int(redecoded)
            if r['sid'] in already_ok and not redecoded:
                cnt['still_verified_no_write'] += 1
                continue
            writes.append((r['did'], r['sid'], 'verified', link['checks'], text if redecoded else None, True))
            if limit and n >= limit:
                break
        if write_db is not None and writes:
            with write_db.write() as w:
                for did, sid, status, checks, new_text, ok in writes:
                    w.execute('INSERT INTO text_link_checks(decision_id, source_document_id, checked_at, status, checks, note) '
                              'VALUES(?,?,?,?,?,?)', (did, sid, now(), status, json.dumps(checks, ensure_ascii=False),
                                                      OFFLINE_NOTE if ok else 'офлайн-переперевірка V25.1.2: реквізити не підтверджено'))
                    if new_text is not None:                   # текст похідний від ПЕРЕВІРЕНИХ оригінальних байтів
                        w.execute("UPDATE source_documents SET text=? WHERE id=?", (new_text, sid))
                        w.execute("UPDATE decisions SET text_len=?, pipeline_state='pending', pipeline_version=NULL WHERE id=?",
                                  (len(new_text), did))
        if progress:
            progress({'stage': 'офлайн-переперевірка', 'done': n})
        if limit and n >= limit:
            break
    res = {'mode': ('dry-run (без запису)' if write_db is None else 'запис перевірок') + (' · переперевірка ВСІХ' if recheck_all else ''),
           'checked': n, 'outcomes': dict(cnt),
           'verified_offline': cnt['verified_offline'], 'needs_refetch': len(refetch), 'requisites_not_confirmed': len(unconfirmed),
           'examples': examples, 'seconds': round(time.time() - t0, 1),
           'per_doc': per_doc if only_ids is not None else None,
           'rule': 'походження підтверджується без мережі лише для байтів, отриманих програмою з офіційного doc_url цього запису'}
    out.mkdir(parents=True, exist_ok=True)
    (out / 'offline_reverify_refetch.tsv').write_text('doc_id\tdecision_id\treason\n' + '\n'.join(
        f'{a}\t{b}\t{c_}' for a, b, c_ in refetch), encoding='utf-8')
    save(out, 'offline_reverify.json', res)
    log('offline-reverify:', json.dumps({k: res[k] for k in ('checked', 'verified_offline', 'needs_refetch',
                                                              'requisites_not_confirmed')}, ensure_ascii=False))
    return res
