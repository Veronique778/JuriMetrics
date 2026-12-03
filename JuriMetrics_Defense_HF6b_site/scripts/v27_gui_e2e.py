"""V27 · Наскрізна перевірка GUI: справжнє вікно програми, вкладка «AI-аналітик», багатокроковий діалог, етапи V27
(JM-Reasoning, JUI-27, JM-Dialogue V2, перевірка доказів, траса), пам'ять, відновлення після збою модуля, повторний запуск.

  python scripts/v27_gui_e2e.py --out <тека> [--turns-json файл]   (профіль — JURIMETRICS_DESKTOP_HOME або типовий)
Нічого не записує в моделі; база лише читається (історія відповідей — як у звичайній роботі програми).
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

DEFAULT_TURNS = [
    'Мене зупинила поліція, я керував автомобілем після того як випив пиво, від огляду на місці відмовився. Що мені загрожує?',
    'а якщо протокол склали без свідків?',
    'Насправді я не відмовлявся від огляду, а погодився пройти його в лікарні',
    'Як я писав у першому повідомленні, мене зупинила поліція. Чи можна оскаржити постанову?',
]


def _rss_mb():
    try:
        import psutil
        return round(psutil.Process().memory_info().rss / 2**20, 1)
    except Exception:  # noqa: BLE001
        try:
            return round(int(open('/proc/self/statm').read().split()[1]) * os.sysconf('SC_PAGE_SIZE') / 2**20, 1)
        except Exception:  # noqa: BLE001
            return None


def session(turns: list[str], *, inject_failure: bool = False, timeout_s: int = 900) -> dict:
    import tkinter as tk
    from tkinter import ttk
    import v262_gui_check as G
    from desktop_app.native_store import Store
    from desktop_app.native_tk import App
    restore = None
    if inject_failure:                                       # відновлення після помилки: збій модуля міркування
        from jurimetrics_ai.legal27 import core
        restore = core.reasoning_stage

        def boom(*a, **k):
            raise RuntimeError('штучний збій модуля для перевірки відновлення (технічний тест)')
        core.reasoning_stage = boom
    app = App(tk, ttk, G._FD(), G._MB(), Store(), start_background=False)
    out = {'turns': [], 'rss_mb_start': _rss_mb()}
    try:
        app.root.update()
        app.show('ai22')
        app.root.update()
        for q in turns:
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
            basis = G._widget_text(app._a22_tabs.get('basis'))
            cg = res.get('cognitive') or {}
            ea = cg.get('evidence_answer') or {}
            dv = cg.get('dialogue_v2') or {}
            out['turns'].append({
                'query': q, 'seconds': round(time.time() - t0, 1), 'answered': bool(res),
                'effective_question': res.get('effective_question'), 'dialogue_kind': (res.get('dialogue') or {}).get('kind'),
                'stages': {s['stage']: s['status'] for s in cg.get('stages') or []},
                'stage_errors': [s['summary'] for s in cg.get('stages') or [] if s['status'] == 'error'],
                'hypotheses': [(h['norm'], h['p_association'], h['argumentation']['status']) for h in (cg.get('reasoning') or {}).get('hypotheses') or []],
                'clarifying_questions': [x['question'] for x in dv.get('questions') or []],
                'dialogue_facts': {k: v.get('value') for k, v in (dv.get('facts') or {}).items()},
                'corrections': dv.get('corrections'), 'refers_to_turn': dv.get('refers_to_turn'),
                'jui27': {k: (cg.get('uncertainty') or {}).get('practice', {}).get(k) for k in ('U_P', 'U_D', 'U_P_cri95')},
                'answer_refused': ea.get('refused'), 'answer_reason': ea.get('reason'),
                'quotes': [{'doc_id': s['doc_id'], 'start': s['start'], 'end': s['end']} for s in ea.get('statements') or []
                           if s.get('type') == 'цитата з рішення'][:6],
                'trace': {k: (cg.get('trace') or {}).get(k) for k in ('trained_components', 'models_active', 'refusal', 'generative_model_used')},
                'gui_shows_v27': 'Cognitive AI Engine V27' in basis, 'gui_basis_excerpt': basis[:1500], 'rss_mb': _rss_mb()})
    finally:
        if restore is not None:
            from jurimetrics_ai.legal27 import core
            core.reasoning_stage = restore
        try:
            app.close()
        except Exception:  # noqa: BLE001
            pass
    out['rss_mb_end'] = _rss_mb()
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--turns-json', type=Path)
    a = ap.parse_args(argv)
    turns = json.loads(a.turns_json.read_text(encoding='utf-8')) if a.turns_json else DEFAULT_TURNS
    res = {'profile': os.environ.get('JURIMETRICS_DESKTOP_HOME') or 'типовий', 'started': time.strftime('%Y-%m-%dT%H:%M:%S')}
    res['run1'] = session(turns)
    res['run2_relaunch'] = session(turns[:2])                                  # повторний запуск вікна
    res['run3_module_failure'] = session(turns[:1], inject_failure=True)       # відновлення після збою модуля
    t1 = res['run1']['turns']
    checks = {
        'all_answered': all(t['answered'] for t in t1),
        'v27_shown_in_gui': all(t['gui_shows_v27'] for t in t1),
        'refinement_uses_context': len(t1) > 1 and t1[1]['dialogue_kind'] == 'refinement' and bool(t1[1]['effective_question']),
        'correction_recorded': len(t1) > 2 and bool(t1[2]['corrections']),
        'reference_resolved': len(t1) > 3 and t1[3]['refers_to_turn'] == 1,
        'no_stage_errors': all(not t['stage_errors'] for t in t1),
        'relaunch_ok': all(t['answered'] for t in res['run2_relaunch']['turns']),
        'module_failure_isolated': (res['run3_module_failure']['turns'][0]['answered']
                                    and bool(res['run3_module_failure']['turns'][0]['stage_errors'])),
        'memory_after_warmup_growth_mb': (round(t1[-1]['rss_mb'] - t1[1]['rss_mb'], 1) if len(t1) > 2 and t1[1]['rss_mb'] else None),
        'memory_first_turn_mb': t1[0]['rss_mb'] if t1 else None,
        'generative_model_used': any(t['trace'].get('generative_model_used') for t in t1),
    }
    res['checks'] = checks
    mem = checks['memory_after_warmup_growth_mb']
    checks['memory_stable'] = mem is not None and mem < 100
    res['ok'] = all(v for k, v in checks.items() if k not in ('memory_after_warmup_growth_mb', 'memory_first_turn_mb', 'generative_model_used')) \
        and not checks['generative_model_used']
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / 'gui_e2e_v27.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    print(json.dumps(checks, ensure_ascii=False))
    return 0 if res['ok'] else 32                         # V27.0.1: 32 — перевірку не пройдено (не збій програми)


if __name__ == '__main__':
    sys.exit(main())
