"""V27.0.1 · запуск кроку BAT і ОКРЕМИЙ облік результатів (prepare, estimate, відхилені кандидати, технічні помилки).

  python v2701_run_step.py step --name <крок> --log <steps.jsonl> --logdir <тека> -- <команда …>
  python v2701_run_step.py summary --log <steps.jsonl> --out <summary.md>

Класи результату за кодом завершення (realcheck.EXIT):
   0  ok                      — виконано
  10  ok_diagnostics          — діагностика успішна
  20  precondition_not_met    — передумову не виконано / недостатньо даних (НЕ помилка програми)
  30  trained_not_activated   — навчання завершено, нічого не активовано (так задумано)
  31  candidates_rejected     — перевірку виконано, кандидатів / моделі відхилено (НЕ помилка програми)
  32  check_failed            — перевірку (аудит синтетики, GUI, автентичність, PDF) не пройдено (НЕ помилка програми)
  40  activated               — модель активовано (у BAT V27 не трапляється: автоматичної активації немає)
  інше technical_error        — технічна помилка (виняток, збій процесу, невідомий код)
Сам запускач завжди повертає 0, щоб BAT продовжував наступні кроки; підсумок робить summary.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

CLASSES = {0: 'ok', 10: 'ok_diagnostics', 20: 'precondition_not_met', 30: 'trained_not_activated',
           31: 'candidates_rejected', 32: 'check_failed', 40: 'activated'}
UA = {'ok': 'виконано', 'ok_diagnostics': 'діагностика успішна', 'precondition_not_met': 'передумову не виконано (код 20)',
      'trained_not_activated': 'навчено, не активовано (код 30)', 'candidates_rejected': 'кандидатів / моделі відхилено (код 31)', 'check_failed': 'перевірку не пройдено (код 32)',
      'activated': 'модель активовано (код 40)', 'technical_error': 'ТЕХНІЧНА ПОМИЛКА', 'skipped': 'пропущено'}


def classify(code: int | None) -> str:
    return CLASSES.get(code, 'technical_error') if code is not None else 'technical_error'


def run_step(name: str, cmd: list[str], log: Path, logdir: Path, timeout_h: float | None = None) -> dict:
    logdir.mkdir(parents=True, exist_ok=True)
    out = logdir / f'{name}.log'
    t0 = time.time()
    rec = {'step': name, 'started': time.strftime('%Y-%m-%dT%H:%M:%S'), 'cmd': [Path(cmd[0]).name] + cmd[1:]}
    env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUTF8='1')
    try:
        with open(out, 'w', encoding='utf-8', errors='replace') as fh:
            p = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env,
                               timeout=timeout_h * 3600 if timeout_h else None)
        rec['exit_code'] = p.returncode
    except subprocess.TimeoutExpired:
        rec['exit_code'] = None
        rec['error'] = f'перевищено ліміт часу {timeout_h} год'
    except OSError as e:
        rec['exit_code'] = None
        rec['error'] = f'не вдалося запустити: {type(e).__name__}: {e}'
    rec['class'] = classify(rec['exit_code'])
    rec['seconds'] = round(time.time() - t0, 1)
    try:
        tail = out.read_text(encoding='utf-8', errors='replace').splitlines()[-12:]
    except OSError:
        tail = []
    if rec['class'] == 'technical_error':
        rec['log_tail'] = tail
    with open(log, 'a', encoding='utf-8') as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + '\n')
    print(f'[{name}] код {rec["exit_code"]} → {UA[rec["class"]]} ({rec["seconds"]} с; журнал: {out})')
    return rec


def summary(log: Path, out: Path | None) -> dict:
    recs = []
    if log.is_file():
        for ln in log.read_text(encoding='utf-8').splitlines():
            if ln.strip():
                recs.append(json.loads(ln))
    last = {}
    for r in recs:
        last[r['step']] = r                                 # повторний запуск кроку замінює попередній запис
    groups = {}
    for r in last.values():
        groups.setdefault(r['class'], []).append(r)
    res = {'steps': len(last), 'by_class': {k: [r['step'] for r in v] for k, v in groups.items()},
           'technical_errors': [{'step': r['step'], 'exit_code': r.get('exit_code'), 'error': r.get('error'),
                                 'log_tail': r.get('log_tail')} for r in groups.get('technical_error', [])],
           'auto_activation': [r['step'] for r in groups.get('activated', [])],
           'ok': not groups.get('technical_error') and not groups.get('activated')}
    lines = ['# Підсумок кроків', '', '| Крок | Код | Результат | с |', '|---|---|---|---|']
    for r in last.values():
        lines.append(f'| {r["step"]} | {r.get("exit_code")} | {UA[r["class"]]} | {r.get("seconds")} |')
    lines += ['', '## Окремо']
    for cls in ('ok', 'ok_diagnostics', 'precondition_not_met', 'trained_not_activated', 'candidates_rejected', 'check_failed',
                'activated',
                'technical_error'):
        lines.append(f'- **{UA[cls]}**: ' + (', '.join(r['step'] for r in groups.get(cls, [])) or '—'))
    for e in res['technical_errors']:
        lines += ['', f'### Технічна помилка: {e["step"]} (код {e["exit_code"]})', '```', *(e.get('log_tail') or [e.get('error') or '']), '```']
    if out:
        out.write_text('\n'.join(lines) + '\n', encoding='utf-8')
        out.with_suffix('.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    print('\n'.join(lines))
    return res


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = []
    if '--' in argv:
        i = argv.index('--')
        argv, cmd = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['step', 'summary'])
    ap.add_argument('--name')
    ap.add_argument('--log', type=Path, required=True)
    ap.add_argument('--logdir', type=Path)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--timeout-h', type=float)
    a = ap.parse_args(argv)
    if a.mode == 'step':
        if not a.name or not cmd:
            ap.error('step потребує --name і команди після --')
        run_step(a.name, cmd, a.log, a.logdir or a.log.parent / 'logs', a.timeout_h)
        return 0
    res = summary(a.log, a.out)
    return 0 if res['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
