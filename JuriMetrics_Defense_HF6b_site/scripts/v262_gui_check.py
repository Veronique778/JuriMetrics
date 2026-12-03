"""JuriMetrics V26.2 P0/P1: перевірка ФАКТИЧНОГО використання нейромережі в GUI.

Запускає справжнє вікно програми (той самий клас App, що й ярлик), відкриває «AI-аналітик», вставляє запит у поле й
натискає «Надіслати» програмно, чекає відповіді фонового потоку й читає текст вкладок «Право» та «Основа».
Окремо фіксує, чи справді під час відповіді викликався inference JM-Deep (лічильник викликів predict) і з якою моделлю.
Діалоги замінено заглушками, щоб перевірка не чекала кліків. Результат — gui_check.json.

  python scripts/v262_gui_check.py --out <тека> [--query "..."]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

QUERIES = [
    'Водій керував автомобілем у стані алкогольного сп’яніння і відмовився від огляду, поліція склала протокол',
    'Роботодавець звільнив працівника без попередження і не виплатив заробітну плату за два місяці',
    'Банк вимагає повернути споживчий кредит разом зі штрафами, які я вважаю незаконними',
]


class _MB:
    def __getattr__(self, name):
        return lambda *a, **k: True


class _FD:
    def __getattr__(self, name):
        return lambda *a, **k: ''


def _widget_text(w) -> str:
    try:
        return w.get('1.0', 'end')
    except Exception:  # noqa: BLE001
        return ''


def run(out: Path, queries: list[str], timeout_s: int = 600) -> dict:
    import tkinter as tk
    from tkinter import ttk
    from desktop_app.native_store import Store
    from desktop_app.native_tk import App
    from jurimetrics_ai.legal26.deep_kinds import KINDS
    calls = []
    K = KINDS['deep_category']
    orig = K.predict

    def counted(profile_dir, text, **kw):
        r = orig(profile_dir, text, **kw)
        calls.append({'at': time.strftime('%H:%M:%S'), 'returned': r is not None,
                      'model_id': (r or {}).get('model_id'), 'top': ((r or {}).get('candidates') or [{}])[0]})
        return r
    K.predict = counted
    app = App(tk, ttk, _FD(), _MB(), Store(), start_background=False)
    res_all = {'started': time.strftime('%Y-%m-%dT%H:%M:%S'), 'queries': []}
    try:
        app.root.update()
        app.show('ai22')
        app.root.update()
        for q in queries:
            n0 = len(calls)
            app._a22_last = None
            app._a22_input.delete('1.0', 'end')
            app._a22_input.insert('1.0', q)
            t0 = time.time()
            app._a22_send()
            while getattr(app, '_a22_last', None) is None and time.time() - t0 < timeout_s:
                app.root.update()
                time.sleep(0.05)
            res = getattr(app, '_a22_last', None) or {}
            for _ in range(20):
                app.root.update()
            T = app._a22_tabs
            law = _widget_text(T.get('law'))
            basis = _widget_text(T.get('basis'))
            nr = res.get('neural') or {}
            rec = {'query': q, 'seconds': round(time.time() - t0, 1), 'answered': bool(res),
                   'deep_predict_calls_during_answer': calls[n0:],
                   'neural_in_result': {k: nr.get(k) for k in ('model_name', 'model_id', 'kind', 'verification', 'blocked',
                                                               'status')},
                   'top3_in_result': nr.get('candidates'),
                   'law_tab_neural_lines': [ln for ln in law.splitlines() if 'Нейромережа' in ln or 'найближчі офіційні' in ln],
                   'basis_tab_engine_lines': [ln for ln in basis.splitlines() if 'JM-' in ln or 'Конвеєр' in ln][:14],
                   'model_shown_in_gui': bool(nr.get('model_id')) and str(nr.get('model_id')) in law}
            rec['ok'] = (rec['answered'] and nr.get('kind') == 'deep_category' and bool(rec['deep_predict_calls_during_answer'])
                         and rec['model_shown_in_gui'])
            res_all['queries'].append(rec)
    finally:
        K.predict = orig
        try:
            app.close()
        except Exception:  # noqa: BLE001
            pass
    res_all['ok'] = bool(res_all['queries']) and all(q['ok'] for q in res_all['queries'])
    res_all['finished'] = time.strftime('%Y-%m-%dT%H:%M:%S')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'gui_check.json').write_text(json.dumps(res_all, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    return res_all


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--query', action='append')
    a = ap.parse_args(argv)
    r = run(a.out, a.query or QUERIES)
    for q in r['queries']:
        print(('OK ' if q['ok'] else 'FAIL ') + q['query'][:70], '→', q['neural_in_result'].get('model_id'),
              q['top3_in_result'][:1] if q['top3_in_result'] else '', f'{q["seconds"]} с')
    print('GUI-перевірка:', 'ok' if r['ok'] else 'НЕ пройдена', '→', a.out / 'gui_check.json')
    return 0 if r['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
