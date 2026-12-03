"""V27.0.1-hf2 · ЗМІСТОВНИЙ PDF-звіт (шлях «answered») на ізольованій копії підтвердженого корпусу: десктоп і Django.

  python scripts/v2701_claim_answered_check.py --profile <копія> [--export verified_corpus_v261.jsonl.gz] --out <тека>

Критерій приймання (основна заява — claim_alimony_text.pdf, НЕЗМІНЕНА) — PASS ЛИШЕ якщо:
- обидва інтерфейси дали статус «answered», а їхні звіти однакові;
- серед джерел, КРІМ рішення, з якого взято текст заяви (і крім його справи), є щонайменше 2 РЕЛЕВАНТНІ рішення з
  РІЗНИХ справ. Релевантне = той самий вид судочинства, що й заява, і повний текст рішення містить ≥ 50 % ключових
  основ предмета й вимог заяви (правило зафіксовано до прогону; без навчання);
- КОЖНУ цитату звірено з повним текстом підтвердженого походження в копії: позиція [start:end] і SHA-256 тексту;
  за наявності експорту — ще й з експортом (рішення, яких в експорті немає, позначено окремо);
- кожен уривок доречний: містить основу предмета заяви (або ≥ 2 основи вимог, якщо предмет загальний);
- на екрані десктопа видно цитати; у трасі пошуку немає тексту документа; сирий документ ніде не збережено.

Додаткові заяви інших типів (розірвання шлюбу, позика, адміністративний позов) перевіряються за тими самими правилами й
звітуються окремо (additional_claims). Відмова, брак джерел, нерелевантність чи невдала звірка — FAIL; відсутність
передумов (копії, Django) — NOT_RUN. Коди (за основною заявою): 0 — PASS; 32 — FAIL; 20 — NOT_RUN.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'apps'))
FIXDIR = ROOT / 'tests_v27' / 'fixtures' / 'claim'
FIX = FIXDIR / 'claim_alimony_text.pdf'
ORIGIN_DOC = '138369524'                      # рішення, з якого взято обставини основної тестової заяви
PRIMARY = 'claim_alimony_text.pdf'
CLAIMS = {PRIMARY: ORIGIN_DOC, 'claim_divorce_text.pdf': '133541484', 'claim_loan_text.pdf': '133495253',
          'claim_admin_indexation_text.pdf': '133062848'}
MARKERS = ['JM2701-ПЗ-К9Ф3Ш', 'JM2701-ОБ-Ж7Ц2Щ', 'JM2702-РШ-Т4Л8Д', 'JM2702-ПЗ-Н6К2Р', 'JM2702-АП-С3В9Ж']
REL_MIN = 0.5                                 # частка ключових основ заяви в тексті рішення (зафіксовано до прогону)
_STOP_WORDS = ('особа ОСОБА_1 інформація ІНФОРМАЦІЯ_1 номер НОМЕР_1 адреса позивач позивачка відповідач відповідача прошу '
               'стягнути стягнення стягувати зобов`язати зобов\'язати визнати розмір розмірі вимоги України закону частки '
               'всіх видів менше сума шляхом щодо також період періоду вчинити дії')


def _stop() -> set:
    from jurimetrics_ai.legal23 import neural23 as nn
    return {s_[:5] for s_ in nn.stems_of(_STOP_WORDS)}


def claim_keys(rep: dict) -> set:
    """Ключові основи (префікс 5 символів) предмета й вимог заяви — для перевірки релевантності джерел."""
    from jurimetrics_ai.legal23 import neural23 as nn
    c = rep.get('claim') or {}
    txt = ' '.join([c.get('subject') or ''] + list(c.get('requests') or []))
    stop = _stop()
    return {s_[:5] for s_ in nn.stems_of(txt) if len(s_) >= 4 and not s_.isdigit() and s_[:5] not in stop}


def relevance(keys: set, text: str) -> float:
    from jurimetrics_ai.legal23 import neural23 as nn
    if not keys:
        return 0.0
    have = {s_[:5] for s_ in nn.stems_of(text or '')}
    return round(len(keys & have) / len(keys), 3)


def _check(ok, detail=None, not_run=False):
    return {'status': 'NOT_RUN' if not_run else ('PASS' if ok else 'FAIL'), 'detail': detail}


def verify_quotes(sources: list[dict], texts_by_doc: dict, export_by_doc: dict | None) -> dict:
    """Кожна цитата: текст копії за позицією і SHA-256; за наявності експорту — так само з експортом
    (export_match=None — рішення в експорті немає, напр. додане після V26.1)."""
    rows, bad_db, bad_ex = [], 0, 0
    for s in sources:
        t = texts_by_doc.get(str(s['doc_id']))
        db_ok = bool(t) and t[s['start']:s['end']] == s['quote'] and hashlib.sha256(t.encode('utf-8')).hexdigest() == s['text_sha256']
        ex_ok = None
        if export_by_doc is not None:
            e = export_by_doc.get(str(s['doc_id']))
            if e is not None:
                ex_ok = e[s['start']:s['end']] == s['quote'] and hashlib.sha256(e.encode('utf-8')).hexdigest() == s['text_sha256']
        bad_db += not db_ok
        bad_ex += ex_ok is False
        rows.append({'doc_id': s['doc_id'], 'start': s['start'], 'end': s['end'], 'text_sha256': s['text_sha256'],
                     'db_match': db_ok, 'export_match': ex_ok, 'quote_head': s['quote'][:120]})
    return {'quotes': len(sources), 'mismatches_db': bad_db, 'mismatches_export': bad_ex, 'mismatches': bad_db + bad_ex,
            'rows': rows}


def evaluate(rep_d: dict | None, rep_w: dict | None, *, texts_by_doc: dict, export_by_doc: dict | None,
             shown: str = '', persisted_hits: list | None = None, web_reason: str | None = None,
             origin: str = ORIGIN_DOC, meta_by_doc: dict | None = None, claim_text: str = '') -> dict:
    """Чиста функція оцінки однієї заяви (тестується окремо). meta_by_doc: {doc_id: {'case', 'category'}}."""
    from jurimetrics_ai.legal27.claim_report import canonical
    meta_by_doc = meta_by_doc or {}
    ch = {}
    if rep_d is None:
        ch['desktop_answered'] = _check(False, 'десктоп не дав звіту', not_run=True)
    else:
        ch['desktop_answered'] = _check(rep_d.get('status') == 'answered', rep_d.get('status') if rep_d.get('status') != 'refused'
                                        else f'відмова: {(rep_d.get("refusal") or {}).get("reason")}')
        srcs = rep_d.get('sources') or []
        keys = claim_keys(rep_d)
        proc = (rep_d.get('claim') or {}).get('procedure')
        origin_case = (meta_by_doc.get(str(origin)) or {}).get('case')
        rows = []
        for d in sorted({str(s_['doc_id']) for s_ in srcs}):
            m = meta_by_doc.get(d) or {}
            rel = relevance(keys, texts_by_doc.get(d, ''))
            same_proc = (not proc) or m.get('category') == proc
            rows.append({'doc_id': d, 'case': m.get('case'), 'category': m.get('category'), 'key_coverage': rel,
                         'is_origin': d == str(origin) or (origin_case is not None and m.get('case') == origin_case),
                         'relevant': bool(same_proc and rel >= REL_MIN)})
        good = [r for r in rows if r['relevant'] and not r['is_origin']]
        cases = sorted({r['case'] for r in good if r['case']})
        ch['relevant_sources_min2_different_cases_excluding_origin'] = _check(
            len(cases) >= 2, {'counted_cases': cases, 'sources': rows, 'rule': f'той самий вид судочинства ({proc}) і '
                              f'≥ {REL_MIN:.0%} ключових основ заяви ({len(keys)}) у тексті рішення; рішення-джерело заяви '
                              f'{origin} і його справа не зараховуються'})
        from jurimetrics_ai.legal26.evidence_answer import _stems, focus_ok
        from jurimetrics_ai.legal27.claim_report import focus_keys
        fk = focus_keys(rep_d.get('claim') or {})
        qrows = [{'doc_id': str(s_['doc_id']), 'case': (meta_by_doc.get(str(s_['doc_id'])) or {}).get('case'),
                  'relevant': focus_ok(_stems(s_['quote']), fk), 'quote_head': s_['quote'][:200]} for s_ in srcs]
        ch['quotes_relevant_to_claim'] = _check(bool(srcs) and all(r['relevant'] for r in qrows),
                                                {'rule': 'уривок містить основу предмета заяви (або ≥ 2 основи вимог, якщо '
                                                         'предмет загальний)', 'quotes': qrows})
        vq = verify_quotes(srcs, texts_by_doc, export_by_doc)
        ch['quotes_match_verified_text_position_sha256'] = _check(bool(srcs) and vq['mismatches_db'] == 0, vq)
        if export_by_doc is None:
            ch['quotes_match_export'] = _check(False, 'експорт не надано', not_run=True)
        else:
            inexp = [r for r in vq['rows'] if r['export_match'] is not None]
            ch['quotes_match_export'] = _check(bool(inexp) and all(r['export_match'] for r in inexp),
                                               {'checked_in_export': len(inexp),
                                                'not_in_export': sorted({r['doc_id'] for r in vq['rows'] if r['export_match'] is None}),
                                                'mismatches': [r for r in inexp if not r['export_match']]},
                                               not_run=bool(srcs) and not inexp)
        ch['desktop_screen_shows_quotes'] = _check(bool(srcs) and all(s_['quote'][:60] in shown for s_ in srcs))
        tr = json.dumps(rep_d.get('search_trace'), ensure_ascii=False)
        leaks = [m for m in MARKERS if m in tr]
        sents = [x.strip() for x in re.split(r'[.\n]', claim_text or '') if len(x.strip()) >= 30]
        leaks += [x[:40] for x in sents if x in tr]
        ch['search_trace_without_document_text'] = _check(bool(rep_d.get('search_trace')) and not leaks,
                                                          {'leaks': leaks, 'trace_present': bool(rep_d.get('search_trace'))})
    if rep_w is None:
        ch['web_answered'] = _check(False, web_reason or 'веб не перевірявся', not_run=True)
        ch['web_equals_desktop'] = _check(False, web_reason or 'веб не перевірявся', not_run=True)
    else:
        ch['web_answered'] = _check(rep_w.get('status') == 'answered', rep_w.get('status'))
        ch['web_equals_desktop'] = _check(rep_d is not None and canonical(rep_d) == canonical(rep_w))
    ch['raw_document_not_persisted'] = _check(persisted_hits == [], persisted_hits,
                                              not_run=persisted_hits is None)
    st = [c['status'] for c in ch.values()]
    overall = 'FAIL' if 'FAIL' in st else ('NOT_RUN' if 'NOT_RUN' in st else 'PASS')
    return {'checks': ch, 'overall': overall,
            'pass': [k for k, v in ch.items() if v['status'] == 'PASS'],
            'fail': [k for k, v in ch.items() if v['status'] == 'FAIL'],
            'not_run': [k for k, v in ch.items() if v['status'] == 'NOT_RUN']}


def _export(path: Path | None, ids: set) -> dict | None:
    if not path or not Path(path).is_file():
        return None
    out = {}
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            if str(r.get('doc_id')) in ids:
                out[str(r['doc_id'])] = r['text']
    return out


def _scan(root: Path, since: float) -> list:
    hits = []
    for p in Path(root).rglob('*'):
        try:
            if not p.is_file() or p.stat().st_mtime < since - 1:
                continue
            b = p.read_bytes()
        except OSError:
            continue
        hits += [f'{p.name}: {m}' for m in MARKERS if m.encode('utf-8') in b or m.encode('utf-16-le') in b]
    return hits


def _desktop(profile: Path, names: list[str]) -> dict:
    """Справжнє вікно Tk: екран «Позовна заява (PDF)» — для кожної заяви звіт і повний текст екрана."""
    import tkinter as tk
    from tkinter import ttk
    import v262_gui_check as G
    from desktop_app.native_store import Store
    from desktop_app.native_tk import App
    app = App(tk, ttk, G._FD(), G._MB(), Store(), start_background=False)
    out = {}
    try:
        app.root.update()
        for n in names:
            app.claim_open()
            rep = app.claim_analyze_path(str(FIXDIR / n), sync=True)
            app.root.update()
            out[n] = (rep, app.claim_rendered_text())
            app.claim_close()
        return out
    finally:
        try:
            app.close()
        except Exception:  # noqa: BLE001
            pass


def _web(profile: Path, names: list[str]) -> tuple[dict, str | None]:
    """Django: той самий сервіс через /legal-ai/claim-report/?format=json (тестова БД користувачів, корпус — копія)."""
    try:
        import django  # noqa: F401
    except ImportError:
        return {}, 'Django не встановлено в цьому середовищі Python'
    os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'config.settings.test')
    import django
    django.setup()
    from django.contrib.auth import get_user_model
    from django.db import connection
    from django.test import Client
    from django.test.utils import setup_test_environment
    try:
        setup_test_environment()
    except RuntimeError:                      # уже налаштовано (напр. під pytest-django)
        pass
    old = connection.creation.create_test_db(verbosity=0, autoclobber=True)
    out = {}
    try:
        from jurimetrics_ai.legal22.corpus import LegalCorpus22
        from legal_ai import claim_views
        corpus = LegalCorpus22(profile)
        claim_views.get_corpus = lambda: corpus
        u = get_user_model().objects.create_user(username='claim_answered', password='pw-hf2-2701')
        cl = Client()
        cl.force_login(u)
        for n in names:
            up = io.BytesIO((FIXDIR / n).read_bytes())
            up.name = n
            r = cl.post('/legal-ai/claim-report/?format=json', {'pdf': up})
            out[n] = r.json() if r.status_code == 200 else {'status': f'HTTP {r.status_code}'}
        return out, None
    finally:
        connection.creation.destroy_test_db(old, verbosity=0)


def _claim_text(name: str) -> str:
    try:
        from jurimetrics_ai.legal27.claim_report import read_pdf
        return read_pdf((FIXDIR / name).read_bytes())['text']
    except Exception:  # noqa: BLE001
        return ''


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--profile', type=Path, required=True)
    ap.add_argument('--export', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--no-web', action='store_true')
    ap.add_argument('--only-primary', action='store_true')
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    os.environ['JURIMETRICS_DESKTOP_HOME'] = str(a.profile)
    names = [PRIMARY] if a.only_primary else list(CLAIMS)
    res = {'profile': str(a.profile), 'environment': 'windows' if os.name == 'nt' else 'linux', 'primary': PRIMARY,
           'claims': names, 'origins': {n: CLAIMS[n] for n in names}, 'relevance_rule_min_key_coverage': REL_MIN}
    db = a.profile / 'corpus_v22.sqlite3'
    n_ver = 0
    if db.is_file():
        from jurimetrics_ai.legal22.corpus import LegalCorpus22
        from jurimetrics_ai.legal24.provenance import where_clause
        c = LegalCorpus22(a.profile)
        n_ver = c.db.scalar(f'SELECT count(*) FROM decisions d JOIN source_documents s ON s.decision_id=d.id WHERE {where_clause(c.db)}') or 0
        cnt0 = {t: c.db.scalar(f'SELECT count(*) FROM {t}') for t in ('analyst_history', 'research_results')}
    res['verified_docs_in_copy'] = n_ver
    if n_ver < 2:
        res.update(overall='NOT_RUN', reason=f'у копії {n_ver} рішень з підтвердженим походженням (потрібно ≥ 2)')
        (a.out / 'claim_answered_check.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
        print(json.dumps(res, ensure_ascii=False))
        return 20
    t0 = time.time()
    desk = _desktop(a.profile, names)
    web, web_reason = ({}, '--no-web') if a.no_web else _web(a.profile, names)
    from jurimetrics_ai.legal24.provenance import verified_texts
    ids = {str(s['doc_id']) for n in names for r in (desk.get(n, (None, ''))[0], web.get(n)) if r for s in r.get('sources') or []}
    ids |= {CLAIMS[n] for n in names}
    texts, meta = {}, {}
    if ids:
        rows = c.db.rows(f"SELECT id, doc_id, cause_num, category FROM decisions WHERE doc_id IN ({','.join('?' * len(ids))})", list(ids))
        m = {str(r['doc_id']): r['id'] for r in rows}
        meta = {str(r['doc_id']): {'case': r['cause_num'], 'category': r['category']} for r in rows}
        tv = verified_texts(c.db, list(m.values()))
        texts = {d: tv[i] for d, i in m.items() if i in tv}
    cnt1 = {t: c.db.scalar(f'SELECT count(*) FROM {t}') for t in cnt0}
    hits = _scan(a.profile, t0) + ([] if cnt0 == cnt1 else [f'історія змінилась: {cnt0} → {cnt1}'])
    exp = _export(a.export, ids) if a.export else None
    per = {}
    for n in names:
        rd, shown = desk.get(n, (None, ''))
        ev = evaluate(rd, web.get(n), texts_by_doc=texts, export_by_doc=exp, shown=shown, persisted_hits=hits,
                      web_reason=web_reason, origin=CLAIMS[n], meta_by_doc=meta, claim_text=_claim_text(n))
        per[n] = dict(ev, desktop_report=rd, web_report=web.get(n), screen_text=(shown or '')[:8000])
    prim = per[PRIMARY]
    res.update({k: prim[k] for k in ('checks', 'overall', 'pass', 'fail', 'not_run')})
    res['desktop_report'], res['web_report'], res['screen_text'] = prim['desktop_report'], prim['web_report'], prim['screen_text']
    res['additional_claims'] = {n: {k: per[n][k] for k in ('overall', 'pass', 'fail', 'not_run', 'checks')}
                                for n in names if n != PRIMARY}
    res['additional_reports'] = {n: {'desktop': per[n]['desktop_report'], 'web': per[n]['web_report']} for n in names if n != PRIMARY}
    res['additional_overall'] = ('FAIL' if any(v['overall'] == 'FAIL' for v in res['additional_claims'].values()) else
                                 'NOT_RUN' if any(v['overall'] == 'NOT_RUN' for v in res['additional_claims'].values()) else
                                 'PASS') if res['additional_claims'] else None
    (a.out / 'claim_answered_check.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    print(json.dumps({'primary': {k: res[k] for k in ('overall', 'pass', 'fail', 'not_run')},
                      'additional': {n: v['overall'] for n, v in res['additional_claims'].items()}}, ensure_ascii=False, indent=1))
    return {'PASS': 0, 'FAIL': 32, 'NOT_RUN': 20}[res['overall']]


if __name__ == '__main__':
    sys.exit(main())
