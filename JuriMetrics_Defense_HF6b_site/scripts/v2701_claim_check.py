"""V27.0.1 · перевірка екрана «PDF → звіт» на РЕАЛЬНОМУ профілі (ноутбук): справжнє вікно програми, той самий сервіс,
що й веб; знеособлена заява з tests_v27/fixtures/claim. Записує звіт (без тексту документа), видимий текст екрана і
перевірку «сирий документ не збережено» (лічильники історії / журналу досліджень + пошук фрагментів заяви в усіх
файлах профілю, змінених під час перевірки).

  python scripts/v2701_claim_check.py --out <тека>        (профіль — JURIMETRICS_DESKTOP_HOME)
Коди (hf1): 0 — усе PASS, зокрема змістовна відповідь з перевіреними цитатами; 32 — FAIL (відмова за наявності
підтвердженого корпусу, невдала звірка цитати, сирий документ знайдено, хибна реакція на поганий PDF); 20 — змістовний
тест NOT_RUN (у профілі < 2 підтверджених текстів); 1 — технічна помилка.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
FIX = ROOT / 'tests_v27' / 'fixtures' / 'claim'
MARKERS = ['JM2701-ПЗ-К9Ф3Ш', 'JM2701-ОБ-Ж7Ц2Щ']    # технічні маркери заяви (див. fixtures/claim/make_fixtures.py)


def _changed_files(root: Path, since: float) -> list[Path]:
    out = []
    for p in root.rglob('*'):
        try:
            if p.is_file() and p.stat().st_mtime >= since - 1:
                out.append(p)
        except OSError:
            pass
    return out


def _contains(p: Path, markers: list[str]) -> list[str]:
    hits = []
    enc = [(m, m.encode('utf-8')) for m in markers] + [(m, m.encode('utf-16-le')) for m in markers]
    tail = b''
    try:
        with open(p, 'rb') as fh:
            while True:
                chunk = fh.read(16 * 1024 * 1024)
                if not chunk:
                    break
                buf = tail + chunk
                for m, b in enc:
                    if b in buf and m not in hits:
                        hits.append(m)
                tail = buf[-200:]
    except OSError:
        pass
    return hits


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    import tkinter as tk
    from tkinter import ttk
    import v262_gui_check as G
    from desktop_app.native_store import Store
    from desktop_app.native_tk import App
    from desktop_app.runtime import profile_root
    from jurimetrics_ai.legal27 import claim_report as C
    prof = profile_root()
    res = {'profile': str(prof), 'environment': 'laptop' if os.name == 'nt' else 'sandbox', 'cases': {}}
    app = App(tk, ttk, G._FD(), G._MB(), Store(), start_background=False)
    t_start = time.time()
    shown_full = {}
    try:
        app.root.update()
        c = app.corpus22
        cnt0 = {t: c.db.rows(f'SELECT count(*) n FROM {t}')[0]['n'] for t in ('analyst_history', 'research_results')}
        for name in ('claim_alimony_text.pdf', 'claim_alimony_scan.pdf', 'claim_alimony_truncated.pdf', 'claim_alimony_encrypted.pdf'):
            app.claim_open()
            t0 = time.time()
            rep = app.claim_analyze_path(str(FIX / name), sync=True)
            app.root.update()
            shown = app.claim_rendered_text()
            shown_full[name] = shown
            res['cases'][name] = {'status': rep.get('status'), 'error': rep.get('error'), 'seconds': round(time.time() - t0, 1),
                                  'report': rep,
                                  'sources': rep.get('sources'), 'refusal': rep.get('refusal'), 'facts': rep.get('facts'),
                                  'hypotheses': rep.get('hypotheses'), 'uncertainty': rep.get('uncertainty'),
                                  'trace': rep.get('trace'), 'screen_text': shown[:6000]}
            app.claim_close()
        cnt1 = {t: c.db.rows(f'SELECT count(*) n FROM {t}')[0]['n'] for t in cnt0}
    finally:
        try:
            app.close()
        except Exception:  # noqa: BLE001
            pass
    changed = _changed_files(prof, t_start)
    found = {str(p): h for p in changed if (h := _contains(p, MARKERS))}
    txt = res['cases'].get('claim_alimony_text.pdf') or {}
    res['checks'] = {
        'text_pdf_analysed': txt.get('status') in ('answered', 'refused'),
        'scan_rejected': (res['cases']['claim_alimony_scan.pdf'].get('error') or {}).get('code') == 'scan_no_text_layer',
        'truncated_rejected': (res['cases']['claim_alimony_truncated.pdf'].get('error') or {}).get('code') == 'corrupted',
        'encrypted_rejected': (res['cases']['claim_alimony_encrypted.pdf'].get('error') or {}).get('code') == 'encrypted',
        'history_unchanged': cnt0 == cnt1, 'history_counts': [cnt0, cnt1],
        'files_changed_during_check': len(changed), 'raw_document_found_in': found,
        'sources_verbatim_checked': None}
    # V27.0.1-hf1: ЗМІСТОВНИЙ тест — PASS лише за «answered», ≥ 2 незалежних джерел і звірки КОЖНОЇ цитати
    # (позиція + SHA-256) з повним текстом підтвердженого походження. Відмова за наявності підтвердженого корпусу — FAIL.
    from jurimetrics_ai.legal22.corpus import LegalCorpus22
    from jurimetrics_ai.legal24.provenance import VERIFIED_TEXT_WHERE, verified_texts
    from v2701_claim_answered_check import evaluate
    cc = LegalCorpus22(prof)
    n_ver = cc.db.scalar(f'SELECT count(*) FROM decisions d JOIN source_documents s ON s.decision_id=d.id WHERE {VERIFIED_TEXT_WHERE}') or 0
    srcs = txt.get('sources') or []
    texts = {}
    for s_ in srcs:
        r = cc.db.rows('SELECT id FROM decisions WHERE doc_id=?', (s_['doc_id'],))
        t = verified_texts(cc.db, [r[0]['id']]).get(r[0]['id']) if r else None
        if t:
            texts[str(s_['doc_id'])] = t
    if n_ver < 2:
        sub = {'overall': 'NOT_RUN', 'reason': f'у профілі {n_ver} рішень з повним текстом підтвердженого походження (потрібно ≥ 2)'}
    else:
        ev = evaluate(txt.get('report'), None, texts_by_doc=texts, export_by_doc=None, shown=shown_full.get('claim_alimony_text.pdf', ''),
                      persisted_hits=list(found))
        keys = ('desktop_answered', 'desktop_sources_min2_excluding_origin', 'quotes_match_verified_text_position_sha256',
                'desktop_screen_shows_quotes')
        st = [ev['checks'][k]['status'] for k in keys]
        sub = {'overall': 'FAIL' if 'FAIL' in st else ('NOT_RUN' if 'NOT_RUN' in st else 'PASS'),
               'checks': {k: ev['checks'][k] for k in keys}}
    res['substantive_answer'] = sub
    res['verified_docs_in_profile'] = n_ver
    basic = all(res['checks'][k] for k in ('text_pdf_analysed', 'scan_rejected', 'truncated_rejected', 'encrypted_rejected',
                                           'history_unchanged')) and not found
    res['ok'] = basic and sub['overall'] == 'PASS'
    res['summary'] = {'PASS': [k for k in ('text_pdf_analysed', 'scan_rejected', 'truncated_rejected', 'encrypted_rejected',
                                           'history_unchanged') if res['checks'][k]] + (['raw_document_not_persisted'] if not found else [])
                      + (['substantive_answer'] if sub['overall'] == 'PASS' else []),
                      'FAIL': [k for k in ('text_pdf_analysed', 'scan_rejected', 'truncated_rejected', 'encrypted_rejected',
                                           'history_unchanged') if not res['checks'][k]] + (['raw_document_not_persisted'] if found else [])
                      + (['substantive_answer'] if sub['overall'] == 'FAIL' else []),
                      'NOT_RUN': ['substantive_answer'] if sub['overall'] == 'NOT_RUN' else []}
    good = res['ok']
    (a.out / 'claim_check.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    print(json.dumps(res['summary'], ensure_ascii=False, indent=1))
    if not basic or sub['overall'] == 'FAIL':
        return 32
    return 0 if good else 20                      # 20: змістовний тест NOT_RUN (немає підтвердженого корпусу)


if __name__ == '__main__':
    sys.exit(main())
