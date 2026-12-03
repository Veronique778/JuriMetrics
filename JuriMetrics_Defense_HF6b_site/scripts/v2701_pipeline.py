"""V27.0.1 · кроки BAT A / B як один перевірюваний сценарій.

  python scripts/v2701_pipeline.py A --profile <профіль> [--out <тека>] [--app <тека програми>]
  python scripts/v2701_pipeline.py B --profile <профіль> [--out <тека>] [--hours-scale 1.0]

Кожен крок має передумови (файли). Якщо передумову не виконано, крок НЕ запускається і фіксується з кодом 20
(«передумову не виконано»), а не як помилка. Результати обліковуються окремо (v2701_run_step):
prepare, estimate, відхилені кандидати (31), навчено-не-активовано (30), технічні помилки.
Після кожного кроку перевіряється, що активні моделі не змінились: автоматичної активації немає.
Код завершення: 0 — технічних помилок і автоактивацій немає; 1 — є.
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
import v2701_run_step as RS  # noqa: E402

KINDS_DIRS = ('jm_neural23', 'jm_factlaw23', 'jm_deep26_category', 'jm_deep26_norm', 'jm_semantic26')


def active_models(prof: Path) -> dict:
    out = {}
    for d in KINDS_DIRS:
        p = prof / 'models' / d / 'active.json'
        try:
            out[d] = json.loads(p.read_text(encoding='utf-8')).get('model_id') if p.is_file() else None
        except (OSError, ValueError):
            out[d] = 'unreadable'
    return out


def _has(mod: str) -> bool:
    import importlib.util
    try:
        return importlib.util.find_spec(mod) is not None
    except (ImportError, ValueError):
        return False


def steps_a(P: dict) -> list[tuple]:
    py, s = P['py'], P['scripts']
    return [
        ('audit_models', [P['db']], [py, s / 'v26_models.py', 'audit', '--profile', P['prof'], '--out', P['out'] / 'audit_models'], {}),
        ('audit_synthetic', [], [py, s / 'v263_synthetic_audit.py', '--profile', P['prof'], '--out', P['out'] / 'audit_synthetic'], {}),
        ('extract', [P['exp']], [py, s / 'v27_research.py', 'extract', '--export', P['exp'], '--out', P['out'] / 'data'], {}),
        ('jui', [P['out'] / 'data' / 'analysis_v27.jsonl'],
         [py, s / 'v27_research.py', 'jui', '--analysis', P['out'] / 'data' / 'analysis_v27.jsonl', '--out', P['out'] / 'jui'], {}),
        ('reasoning', [P['out'] / 'data' / 'analysis_v27.jsonl', P['man']],
         [py, s / 'v27_research.py', 'reasoning', '--analysis', P['out'] / 'data' / 'analysis_v27.jsonl', '--manifest', P['man'],
          '--out', P['out'] / 'reasoning'], {}),
        ('factlaw_ml', [P['exp'], P['man']],
         [py, s / 'v27_research.py', 'factlaw-ml', '--export', P['exp'], '--manifest', P['man'], '--out', P['out'] / 'factlaw_ml'], {}),
        ('corpus_plan', [P['db']], [py, s / 'v27_research.py', 'corpus-plan', '--profile', P['prof'], '--out', P['out'] / 'corpus_plan'], {}),
        ('gui_e2e', [P['db']], [py, s / 'v27_gui_e2e.py', '--out', P['out'] / 'gui_e2e'], {'gui': True}),
        ('claim_pdf_check', [P['db']], [py, s / 'v2701_claim_check.py', '--out', P['out'] / 'claim_check'], {'gui': True}),
        ('gui_weights', [P['db']], [py, s / 'v263_gui_weights.py', '--profile', P['prof'], '--out', P['out'] / 'gui_weights'], {'gui': True}),
        ('authenticity', [P['db'], P['exp']],
         [py, s / 'v27_authenticity_audit.py', '--environment', P['env'], '--profile', P['prof'], '--export', P['exp'],
          '--config', P['app'] / 'docs' / 'V27_authenticity_config_laptop.json', '--out', P['out'] / 'authenticity'], {}),
        ('primary_evidence', [P['prof'] / 'models' / 'jm_deep26_category' / 'active.json'],
         [py, s / 'v2701_primary_evidence.py', '--profile', P['prof'], '--out', P['out'] / 'primary_evidence'], {}),
        ('tests_v27', [], [py, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', '-rfE', P['app'] / 'tests_v27']
         + (['--timeout', '600'] if _has('pytest_timeout') else []), {'cwd': P['app'], 'modules': ['pytest']}),
    ]


def steps_b(P: dict, scale: float) -> list[tuple]:
    py, s, lm = P['py'], P['scripts'], P['lm']
    h = lambda x: str(round(x * scale, 3))  # noqa: E731
    return [
        ('prepare', [P['exp'], P['man']], [py, s / 'v262_language.py', 'prepare', '--export', P['exp'], '--holdout-manifest', P['man'],
                                           '--work', P['out'] / 'language_prep'], {}),
        ('estimate', [P['out'] / 'language_prep' / 'tokens' / 'tokens_meta.json'],
         [py, s / 'v262_language.py', 'estimate', '--work', P['out'] / 'language_prep', '--hours', '3'], {}),
        ('multitask', [lm / 'encoder.pt', P['exp'], P['man']],
         [py, s / 'v27_research.py', 'multitask', '--lm', lm, '--export', P['exp'], '--manifest', P['man'], '--out', P['out'] / 'multitask',
          '--hours', h(1)], {}),
        ('generator', [lm / 'tokens' / 'train.npy'],
         [py, s / 'v27_research.py', 'generator', '--lm', lm, '--out', P['out'] / 'generator', '--hours', h(1)], {}),
        ('lm_eval', [lm / 'encoder.pt', P['out'] / 'multitask' / 'encoder.pt'],
         [py, s / 'v27_research.py', 'lm-eval', '--lm', lm, '--export', P['exp'], '--manifest', P['man'], '--out', P['out'] / 'lm_eval',
          '--enc', 'random_init=random', '--enc', f'encoder_v262={lm / "encoder.pt"}', '--enc',
          f'multitask_v27={P["out"] / "multitask" / "encoder.pt"}'], {}),
        ('retrieval', [P['out'] / 'multitask' / 'encoder.pt', P['out'] / 'data' / 'analysis_v27.jsonl'],
         [py, s / 'v27_research.py', 'retrieval', '--lm', lm, '--encoder', P['out'] / 'multitask' / 'encoder.pt', '--analysis',
          P['out'] / 'data' / 'analysis_v27.jsonl', '--export', P['exp'], '--manifest', P['man'], '--out', P['out'] / 'retrieval',
          '--hours', h(0.8)], {}),
        ('pair_pool', [P['out'] / 'retrieval' / 'rankings_test_top10.json'],
         [py, s / 'v27_pair_judgments.py', 'pool', '--rankings', P['out'] / 'retrieval' / 'rankings_test_top10.json', '--db',
          P['prof'] / 'pair_judgments_v27.sqlite3', '--k', '5', '--queries', '60'], {}),
    ]


def run(part: str, prof: Path, out: Path, app: Path, *, scale: float = 1.0, only: list[str] | None = None) -> int:
    out.mkdir(parents=True, exist_ok=True)
    P = {'py': sys.executable, 'scripts': app / 'scripts', 'prof': prof, 'out': out, 'app': app,
         'db': prof / 'corpus_v22.sqlite3', 'exp': prof / 'v26_run' / 'v261' / 'verified_corpus_v261.jsonl.gz',
         'man': prof / 'models' / 'jm_deep26_category' / 'jdc_20261127_172347' / 'dataset_manifest.json',
         'lm': prof / 'v26_run' / 'v262' / 'language', 'env': 'laptop' if os.name == 'nt' else 'sandbox'}
    log = out / f'steps_{part}.jsonl'
    before = active_models(prof)
    os.environ['JURIMETRICS_DESKTOP_HOME'] = str(prof)
    steps = steps_a(P) if part == 'A' else steps_b(P, scale)
    for name, req, cmd, opt in steps:
        if only and name not in only:
            continue
        missing = [str(p) for p in req if not Path(p).exists()]
        missing += [f'модуль Python «{m}» не встановлено' for m in opt.get('modules') or [] if not _has(m)]
        if missing:
            rec = {'step': name, 'started': time.strftime('%Y-%m-%dT%H:%M:%S'), 'exit_code': 20, 'class': 'precondition_not_met',
                   'seconds': 0.0, 'not_run': True, 'missing': missing}
            with open(log, 'a', encoding='utf-8') as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + '\n')
            print(f'[{name}] передумову не виконано (код 20): бракує {missing[0]}' + (f' і ще {len(missing) - 1}' if len(missing) > 1 else ''))
            continue
        cwd = opt.get('cwd')
        old = os.getcwd()
        if cwd:
            os.chdir(cwd)
        try:
            RS.run_step(name, [str(x) for x in cmd], log, out / 'logs')
        finally:
            os.chdir(old)
        now = active_models(prof)
        if now != before:                               # жодної автоматичної активації
            with open(log, 'a', encoding='utf-8') as fh:
                fh.write(json.dumps({'step': f'{name}:active_models_changed', 'exit_code': None, 'class': 'technical_error',
                                     'error': f'активні моделі змінилися: {before} → {now}'}, ensure_ascii=False) + '\n')
            before = now
    res = RS.summary(log, out / f'summary_{part}.md')
    return 0 if res['ok'] else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('part', choices=['A', 'B'])
    ap.add_argument('--profile', type=Path, required=True)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--app', type=Path, default=ROOT)
    ap.add_argument('--hours-scale', type=float, default=1.0)
    ap.add_argument('--only', action='append')
    a = ap.parse_args(argv)
    out = a.out or (a.profile / 'v2701_run')
    return run(a.part, a.profile, out, a.app, scale=a.hours_scale, only=a.only)


if __name__ == '__main__':
    sys.exit(main())
