"""JuriMetrics V25.1 — FullText Recovery & Real AI Activation (запускає JURIMETRICS_V25_1_FULLTEXT.bat).

Підкоманди (кожна пише JSON у --out; база користувача відкривається ЛИШЕ для читання, крім кроків зі згодою):
  scan            — знайти всі бази JuriMetrics і кеші текстів (профіль, резервні копії, %USERPROFILE%\\Downloads\\JuriMetrics_*)
  audit-texts     — перевірити КОЖЕН повний текст у базі: SHA-256 оригінальних байтів, формат, сторінки помилок, реквізити ↔
                    офіційні метадані; відтворити старі корпуси 4410 / 1747 (скільки документів доступні зараз)
  verified-files  — перевірити downloads\\verified_texts\\*.txt (назві теки не довіряємо): ID у метаданих, реквізити
  fetch-one       — [запис 1 документа] отримати ОДИН офіційний документ за doc_url і задокументувати кожен крок
  apply-recovery  — [запис] позначити перевірені тексти; TXT без оригінальних байтів імпортувати як «відновлені» (не для навчання)
  grow N          — [запис] поступово отримувати документи (10 → 100 → N) з паузою 2 с, різні категорії; стоп при блокуванні
Нічого не видаляє. Записи в базу — лише після резервної копії бази (якщо вистачає місця) або явної згоди без неї.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
os.environ.pop('JM_TEST_FIXTURES', None)


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def save(out: Path, name: str, obj):  # noqa: F811
    (out / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    log('  →', out / name)


from jurimetrics_ai.legal24.recovery import (apply_recovery, audit_texts, pick_candidate, ro, scan, verified_files)  # noqa: E402


# ───────────────────────── fetch-one ─────────────────────────
class RecordingOpener:
    """Обгортка над дозволеним opener TextFetcher: фіксує HTTP-статус, заголовки, байти — для протоколу P1."""
    def __init__(self, inner):
        self.inner, self.log = inner, []

    def open(self, req, timeout=None):
        resp = self.inner.open(req, timeout=timeout)
        rec = {'url': req.full_url, 'status': getattr(resp, 'status', None), 'content_type': resp.headers.get('Content-Type'),
               'content_length': resp.headers.get('Content-Length'), 'final_url': resp.geturl()}
        data = resp.read(30 * 1024 * 1024 + 1)
        rec['bytes'] = len(data)
        rec['sha256'] = hashlib.sha256(data).hexdigest()
        self.log.append((rec, data))

        class R:
            status, headers = rec['status'], resp.headers

            def read(s, n=-1):
                return data if n is None or n < 0 else data[:n]

            def geturl(s):
                return rec['final_url']

            def __enter__(s):
                return s

            def __exit__(s, *a):
                resp.close()
                return False
        return R()


def fetch_one(profile: Path, out: Path, *, backup: dict | None = None, doc_id: str | None = None, opener=None) -> dict:
    """[ЗАПИС 1 документа] Лише після підтвердженої резервної копії бази (legal24.realcheck.ensure_backup)."""
    import urllib.request

    from jurimetrics_ai.legal24.realcheck import _meta_row, eligibility, require_backup
    require_backup(backup, 'отримання й запис одного документа')

    from jurimetrics_ai.juridata import JuriData
    from jurimetrics_ai.legal22.corpus import LegalCorpus22
    from jurimetrics_ai.legal22.fetch import _TextRedirect, TextFetcher, check_url, document_format
    from jurimetrics_ai.legal22.opendata import decode_document
    corpus = LegalCorpus22(profile)
    c = ro(Path(corpus.db.path))
    if doc_id:
        row = _meta_row(c, doc_id)
        bad = eligibility(row)
        cand = None if bad else {k: row[k] for k in ('id', 'doc_id', 'doc_url', 'cause_num', 'category_code', 'justice_kind_code')}
        if bad:
            P = {'step': 'fetch-one', 'doc_id': doc_id, 'result': 'запис не підходить: ' + '; '.join(bad)}
            save(out, 'fetch_one.json', P)
            return P
    else:
        cand = pick_candidate(c)
    P = {'step': 'fetch-one', 'candidate': cand, 'backup': backup.get('path')}
    if not cand:
        P['result'] = 'немає запису, що відповідає умовам (числовий doc_id, офіційні метадані, без обмежень, doc_url .rtf, без тексту)'
        save(out, 'fetch_one.json', P)
        return P
    chk = check_url(cand['doc_url'], purpose='text')
    P['url_allowed'] = {'ok': chk.ok, 'host': chk.host, 'reasons': chk.reasons}
    if not chk.ok:
        P['result'] = 'URL не дозволений політикою'
        save(out, 'fetch_one.json', P)
        return P
    rec_op = RecordingOpener(opener or urllib.request.build_opener(_TextRedirect()))
    rep = TextFetcher(corpus.db, opener=rec_op, delay=2.0).run([cand['id']], limit=1, reverify=True)
    P['fetch_report'] = rep.to_dict()
    if rec_op.log:
        http, data = rec_op.log[0]
        P['http'] = http
        P['format_by_signature'] = document_format(data, (http['content_type'] or '').lower())
        try:
            text, enc = decode_document('x.rtf', data)
            P['decode'] = {'ok': True, 'encoding': enc, 'chars': len(text), 'first_200': text.strip()[:200]}
        except Exception as e:  # noqa: BLE001
            P['decode'] = {'ok': False, 'error': str(e)}
        (out / f'fetched_{cand["doc_id"]}.bin').write_bytes(data)      # оригінальні байти для незалежної перевірки
    row = corpus.db.rows("SELECT has_text, text_level, text_sha256 FROM decisions WHERE id=?", (cand['id'],))[0]
    P['stored'] = row
    P['link_checks'] = corpus.db.rows('SELECT status, checks, note FROM text_link_checks WHERE decision_id=? ORDER BY id', (cand['id'],))
    P['quarantine'] = corpus.db.rows("SELECT id, status, reason FROM text_quarantine WHERE decision_id=?", (cand['id'],))
    jd = JuriData(corpus)
    d = jd.document(cand['doc_id'])
    P['juridata'] = {'availability': d.availability, 'text_status': d.text_status, 'text_sha256': d.text_sha256,
                     'official_url': d.official_url, 'full_text_ok': jd.full_text(cand['doc_id']).get('ok')}
    P['result'] = ('УСПІХ: офіційний документ отримано, перевірено, збережено й доступний через JuriData Core'
                   if d.availability == 'full_text_verified' else
                   f'НЕ ПІДТВЕРДЖЕНО: {rep.stopped or (rep.failed[0]["error"] if rep.failed else "") or d.availability}')
    save(out, 'fetch_one.json', P)
    log('fetch-one:', P['result'])
    return P


# ───────────────────────── grow (адаптивний) ─────────────────────────
def grow(profile: Path, out: Path, max_docs: int, *, backup: dict | None, ask) -> dict:
    """[ЗАПИС] Адаптивне поетапне отримання 1 → 10 → 100 → 500 → 1000 (legal24.realcheck.grow_adaptive): лише після
    резервної копії, кожен етап — за згодою ``ask``, поріг успішності — окремо для кожного етапу."""
    from jurimetrics_ai.legal22.corpus import LegalCorpus22
    from jurimetrics_ai.legal24.realcheck import grow_adaptive
    return grow_adaptive(LegalCorpus22(profile), out, backup=backup, ask=ask, max_docs=max_docs)


def _ask_tty(info: dict) -> bool:
    try:
        return input(f"\nЕтап {info['checkpoint']}: {info['requests']} запитів до {info['host']} (~{info['minutes_estimate']} хв, "
                     f"{info['classes']} класів). Продовжити? [y/N] ").strip().lower() in ('y', 'yes', 'т', 'так')
    except EOFError:
        return False


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['scan', 'audit-texts', 'verified-files', 'check-one', 'fetch-one', 'apply-recovery', 'grow'])
    ap.add_argument('n', nargs='?', type=int, default=1000, help='grow: найбільша кількість документів (типово 1000)')
    ap.add_argument('--doc-id')
    ap.add_argument('--backup-dir', type=Path)
    ap.add_argument('--profile', type=Path, default=Path(os.environ.get('LOCALAPPDATA', '.')) / 'JuriMetricsDesktop')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--extra-root', type=Path, action='append', default=[])
    ap.add_argument('--limit', type=int)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    db = a.profile / 'corpus_v22.sqlite3'
    backup = None
    if a.cmd in ('fetch-one', 'apply-recovery', 'grow'):
        from jurimetrics_ai.legal24.realcheck import ensure_backup
        backup = ensure_backup(db, a.backup_dir or (a.profile / 'backups'))
        save(a.out, 'backup.json', backup)
        if not backup.get('ok'):
            log('ЗАПИС ЗАБОРОНЕНО — резервну копію не створено:', backup.get('reason'))
            sys.exit(1)
    if a.cmd == 'check-one':
        from jurimetrics_ai.legal24.realcheck import check_one_document
        P = check_one_document(db, a.out, doc_id=a.doc_id)
        log(P.get('result'))
    elif a.cmd == 'scan':
        scan(a.profile, a.out, a.extra_root)
    elif a.cmd == 'audit-texts':
        audit_texts(db, a.out, a.limit)
    elif a.cmd == 'verified-files':
        verified_files(a.profile, db, a.out)
    elif a.cmd == 'fetch-one':
        fetch_one(a.profile, a.out, backup=backup, doc_id=a.doc_id)
    elif a.cmd == 'apply-recovery':
        apply_recovery(a.profile, a.out)
    elif a.cmd == 'grow':
        grow(a.profile, a.out, a.n, backup=backup, ask=_ask_tty)


if __name__ == '__main__':
    main()
