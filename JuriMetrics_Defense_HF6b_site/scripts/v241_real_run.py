"""JuriMetrics V24.1 — реальний прогін на комп'ютері користувача (неінтерактивний; лог кожного кроку).

1) read-only аудит corpus_v22.sqlite3 (mode=ro) + перевірка походження текстів на рівні source_document;
2) резервна копія теки models; 3) навчання JM-Neural і JM-FactLaw лише на перевірених офіційних текстах (поділ за справами,
критерії активації без змін; індекс векторів у базу НЕ пишеться); 4) в ОКРЕМОМУ процесі (як після перезапуску) — стан моделей
і реальні запити: обставини з відкладених тестових рішень → FactLaw → гіпотези → пошук підтверджених рішень у БД;
5) тести (якщо є pytest). Усе зберігається в --out. Користувацькі дані не видаляються.

V25.1 hotfix — коди завершення (legal24.realcheck.EXIT): 0 — inference ОБОХ моделей підтверджено; 40 — модель активована,
але inference не підтверджено; 30 — навчання завершено без активації; 20 — недостатньо даних; 10 — успішна діагностика;
1 — помилка. Звіт report.json / report.md зберігається після кожного кроку й при збої.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))


def jdump(path: Path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), encoding='utf-8')


class Log:
    def __init__(self, out: Path):
        self.f = (out / 'run_log.txt').open('a', encoding='utf-8')

    def __call__(self, *a):
        line = time.strftime('%H:%M:%S ') + ' '.join(str(x) for x in a)
        print(line, flush=True)
        self.f.write(line + '\n')
        self.f.flush()


class RODB:
    """Мінімальний read-only адаптер з API .rows/.scalar для legal24.provenance."""
    def __init__(self, path: Path):
        import sqlite3
        self.c = sqlite3.connect(f'file:{path.as_posix()}?mode=ro', uri=True, timeout=60)
        self.c.row_factory = sqlite3.Row
        self.c.execute('PRAGMA query_only=ON')

    def rows(self, sql, args=()):
        return self.c.execute(sql, args).fetchall()

    def scalar(self, sql, args=()):
        r = self.c.execute(sql, args).fetchone()
        return r[0] if r else None


def step_audit(db: Path, out: Path, log):
    import audit_corpus_readonly as A
    log('АУДИТ (read-only) …')
    res = A.audit(db, log=lambda m: log('  ·', m))
    from jurimetrics_ai.legal24.provenance import audit_counts
    ro = RODB(db)
    res['text_provenance'] = audit_counts(ro)
    res['quarantine'] = {r[0]: r[1] for r in ro.rows('SELECT status, count(*) FROM text_quarantine GROUP BY 1')} \
        if ro.scalar("SELECT count(*) FROM sqlite_master WHERE name='text_quarantine'") else 'таблиці немає'
    res['by_justice_kind'] = {str(r[0]): r[1] for r in ro.rows('SELECT justice_kind_code, count(*) FROM decisions GROUP BY 1')}
    jdump(out / 'audit.json', res)
    (out / 'audit.md').write_text(A.to_markdown(res), encoding='utf-8')
    log('АУДИТ готово:', json.dumps({k: res.get(k) for k in ('decisions_total', 'with_text', 'official_with_text', 'synthetic_count',
                                                          'training_suitable')}, ensure_ascii=False), res['text_provenance'])
    return res


def step_backup(profile: Path, out: Path, log):
    src = profile / 'models'
    if not src.is_dir():
        log('Моделей ще немає — копія не потрібна')
        return None
    dst = profile / 'backups' / f'models_before_v241_{time.strftime("%Y%m%d_%H%M%S")}'
    shutil.copytree(src, dst)
    log('Резервна копія моделей:', dst)
    return str(dst)


def step_train(profile: Path, out: Path, log, *, keep_active: bool = True):
    """V26 P0: за замовчуванням активна модель НЕ замінюється — нова, що пройшла критерії, стає кандидатом
    (models/<kind>/candidates.json); підвищення — лише командою scripts/v26_models.py promote."""
    from contextlib import nullcontext

    from jurimetrics_ai.legal24.model_registry import archive_model, keep_active as _keep
    for k in ('neural', 'factlaw'):
        a = archive_model(profile, k)
        log(f'АРХІВ активної моделі {k}:', json.dumps({x: a.get(x) for x in ('ok', 'model_id', 'path', 'already_archived', 'reason')},
                                                       ensure_ascii=False))
    with (_keep(profile) if keep_active else nullcontext({'candidates': {}})) as kst:
        res = _step_train(profile, out, log)
    for k, mid in (kst or {}).get('candidates', {}).items():
        res.setdefault(k, {})['candidate'] = mid
        res[k]['activated'] = False
        res[k]['note'] = 'пройшла критерії, але активна модель закріплена (V26 P0); підвищення — promote'
        log(f'КАНДИДАТ {k}: {mid} — активну модель не замінено')
    return res


def _step_train(profile: Path, out: Path, log):
    from jurimetrics_ai.legal22.corpus import LegalCorpus22
    from jurimetrics_ai.legal23 import factlaw, neural23
    corpus = LegalCorpus22(profile)
    res = {}

    def prog(info):
        if isinstance(info, dict) and info.get('stage'):
            log('   ', info.get('stage'), info.get('done', ''), '/', info.get('total', ''), info.get('epoch', ''))

    for name, fn, md in (('neural', lambda: neural23.train_and_maybe_activate(corpus, progress=prog, index=False), neural23.report_markdown),
                         ('factlaw', lambda: factlaw.train_and_maybe_activate(corpus, progress=prog), factlaw.report_markdown)):
        log(f'НАВЧАННЯ {name} …')
        t = time.time()
        try:
            rep = fn()
            rep['wall_seconds'] = round(time.time() - t, 1)
            jdump(out / f'train_{name}.json', rep)
            (out / f'train_{name}.md').write_text(md(rep), encoding='utf-8')
            ev = rep.get('evaluation') or {}
            log(f'  {name}: trained={rep.get("trained")} activated={rep.get("activated")} n_docs={rep["data"]["n_docs"]} '
                f'acc={ev.get("accuracy")} macroF1={ev.get("macro_f1")} reasons={(rep.get("decision") or {}).get("reasons")}')
            res[name] = {'trained': rep.get('trained'), 'activated': rep.get('activated'), 'model_id': rep.get('model_id')}
        except Exception as e:  # noqa: BLE001
            log(f'  {name}: ПОМИЛКА {e}')
            (out / f'train_{name}_error.txt').write_text(traceback.format_exc(), encoding='utf-8')
            res[name] = {'error': str(e)}
    return res


def step_inference(profile: Path, out: Path, log, n_queries: int = 40):
    """Запускається в ОКРЕМОМУ процесі (як після перезапуску). Для КОЖНОЇ моделі окремо (legal24.realcheck.verify_inference):
    модель активна → реальні запити з тексту відкладених тестових рішень підтвердженого походження → імовірності →
    знайдені справи з ID, URL і підтвердженим походженням повного тексту. База відкривається лише для читання."""
    from jurimetrics_ai.legal24 import realcheck as RC
    from jurimetrics_ai.legal24.model_state import all_states
    states = all_states(profile)
    log('СТАН МОДЕЛЕЙ після перезапуску:', json.dumps(states, ensure_ascii=False))
    res = {'states': states}
    db = RC.RODB(profile / 'corpus_v22.sqlite3')
    for kind in ('neural', 'factlaw'):
        try:
            r = RC.verify_inference(profile, db, kind, n_queries=n_queries, state=states[kind])
        except Exception as e:  # noqa: BLE001
            r = {'kind': kind, 'status': RC.ERROR, 'reasons': [f'{type(e).__name__}: {e}'], 'traceback': traceback.format_exc()}
        try:
            vt = RC.verify_training(profile, db, kind, model_id=states[kind].get('model_id') if states[kind].get('state') == 'active' else None)
        except Exception as e:  # noqa: BLE001
            vt = {'ok': False, 'problems': [f'{type(e).__name__}: {e}']}
        r['training_check'] = vt
        log(f'ПЕРЕВІРКА НАВЧАННЯ {kind}:', 'OK' if vt.get('ok') else 'ПРОБЛЕМИ', '; '.join(vt.get('problems') or []),
            json.dumps(vt.get('metrics'), ensure_ascii=False))
        if vt.get('model_id') and vt.get('model_id') == states[kind].get('model_id') and not vt.get('ok'):
            r['status'] = RC.ERROR                      # витік / непідтверджені документи у вибірці активної моделі
            r.setdefault('reasons', []).append('перевірка навчання: ' + '; '.join(vt.get('problems') or []))
        res[kind] = r
        log(f'INFERENCE {kind}:', RC.LABELS.get(r['status'], r['status']), json.dumps(r.get('summary'), ensure_ascii=False),
            '; '.join(r.get('reasons') or []))
    # наскрізна перевірка AI-аналітика (той самий шлях, що в інтерфейсі) на реальних обставинах з відкладених рішень
    try:
        from jurimetrics_ai.legal22.corpus import LegalCorpus22
        res['e2e'] = RC.e2e_check(LegalCorpus22(profile), profile)
    except Exception as e:  # noqa: BLE001
        res['e2e'] = {'ok': False, 'reasons': [f'{type(e).__name__}: {e}'], 'traceback': traceback.format_exc()}
    log('НАСКРІЗНА ПЕРЕВІРКА AI:', 'OK' if res['e2e'].get('ok') else 'НЕ ПІДТВЕРДЖЕНО',
        json.dumps(res['e2e'].get('summary'), ensure_ascii=False), '; '.join(res['e2e'].get('reasons') or []))
    return res


def step_tests(out: Path, log):
    try:
        import pytest  # noqa: F401
    except ImportError:
        log('pytest не встановлено — спроба встановити …')
        r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'pytest', 'pytest-timeout'], capture_output=True, text=True)
        log('  pip:', r.returncode, (r.stdout + r.stderr)[-300:])
    suites = [s for s in ('tests_v24', 'tests_verified_only', 'tests_v23') if (ROOT / s).is_dir()]
    if not suites:
        log('Тестів у цій збірці немає (production)')
        return None
    env = dict(os.environ, PYTHONUTF8='1')
    cmd = [sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', '-rfEs', '--timeout=600', '-k', 'not perf', *suites]
    log('ТЕСТИ:', ' '.join(cmd[3:]))
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding='utf-8', errors='replace', env=env, timeout=7200)
    (out / 'tests_output.txt').write_text(r.stdout + r.stderr, encoding='utf-8')
    last = [x for x in (r.stdout or '').splitlines() if x.strip()][-1:] or ['']
    log('  результат:', last[0], 'код', r.returncode)
    return {'returncode': r.returncode, 'summary': last[0]}


def _combine(train_status: str | None, inf: dict | None, RC) -> tuple[str, str]:
    """Статус моделі за підсумком прогону: успіх inference — лише якщо модель навчена/активна і реальний запит підтверджено."""
    if train_status == RC.ERROR:
        return RC.ERROR, 'помилка навчання'
    if inf is None:
        return RC.ERROR, 'перевірку inference не виконано (процес завершився з помилкою / таймаут)'
    st = inf.get('status') or RC.ERROR
    why = '; '.join(inf.get('reasons') or []) or ('реальні запити виконано, справи з підтвердженим походженням знайдено'
                                                   if st == RC.CONFIRMED else '')
    if train_status in (RC.INSUFFICIENT, RC.TRAINED) and st not in (RC.ERROR,):
        # навчання цього прогону не активувало модель: стара активна версія (якщо є) НЕ рахується як результат навчання
        return train_status, why or 'модель не активована цим навчанням'
    return st, why


def main(argv=None) -> int:
    from jurimetrics_ai.legal24 import realcheck as RC
    ap = argparse.ArgumentParser()
    ap.add_argument('--profile', type=Path, default=Path(os.environ.get('LOCALAPPDATA', '.')) / 'JuriMetricsDesktop')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--only', choices=['inference'])
    ap.add_argument('--skip-train', action='store_true')
    ap.add_argument('--skip-tests', action='store_true')
    ap.add_argument('--inference-timeout', type=int, default=3600)
    ap.add_argument('--allow-replace-active', action='store_true',
                    help='дозволити новій моделі автоматично замінити активну (за замовчуванням — лише кандидат)')
    a = ap.parse_args(argv)
    out = a.out or (a.profile / 'v241_run')
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out)
    if a.only == 'inference':
        res = step_inference(a.profile, out, log)
        jdump(out / 'inference.json', res)
        st = RC.overall({k: res[k]['status'] for k in ('neural', 'factlaw')})
        if st == RC.CONFIRMED and not (res.get('e2e') or {}).get('ok'):
            st = RC.ACTIVATED                           # моделі працюють, але наскрізну роботу AI не підтверджено
        return RC.to_exit(st)
    rep = RC.Report(out, 'JuriMetrics — навчання й перевірка inference')

    def run() -> int:
        (out / 'DONE.txt').unlink(missing_ok=True)
        summary = {'python': sys.version, 'platform': platform.platform(), 'root': str(ROOT), 'profile': str(a.profile)}
        try:
            import numpy
            summary['numpy'] = numpy.__version__
        except ImportError:
            summary['numpy'] = None
        rep.set(environment=summary)
        log('JuriMetrics real run', json.dumps(summary, ensure_ascii=False))
        db = a.profile / 'corpus_v22.sqlite3'
        try:
            res = step_audit(db, out, log)
            rep.step('Аудит бази (read-only)', 'ok', text_provenance=res.get('text_provenance'))
        except Exception as e:  # noqa: BLE001
            log('АУДИТ ПОМИЛКА', e)
            (out / 'audit_error.txt').write_text(traceback.format_exc(), encoding='utf-8')
            rep.step('Аудит бази (read-only)', 'fail', error=str(e))
        train_status = {'neural': None, 'factlaw': None}
        if not a.skip_train:
            rep.step('Резервна копія моделей', 'ok', path=step_backup(a.profile, out, log))
            tr = step_train(a.profile, out, log, keep_active=not a.allow_replace_active)
            for k in train_status:
                r = tr.get(k) or {}
                train_status[k] = RC.status_from_training(r if 'error' not in r else None, r.get('error'))
                rep.step(f'Навчання {k}', train_status[k], **r)
        log('INFERENCE в окремому процесі (як після перезапуску) …')
        inf = None
        try:
            r = subprocess.run([sys.executable, str(Path(__file__)), '--profile', str(a.profile), '--out', str(out), '--only', 'inference'],
                               capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=a.inference_timeout)
            (out / 'inference_process.txt').write_text(r.stdout + r.stderr, encoding='utf-8')
            if (out / 'inference.json').is_file():
                inf = json.loads((out / 'inference.json').read_text(encoding='utf-8'))
            rep.step('Inference в окремому процесі', 'ok' if inf else 'fail', returncode=r.returncode)
        except subprocess.TimeoutExpired:
            rep.step('Inference в окремому процесі', 'fail', error=f'таймаут {a.inference_timeout} с')
        models = {}
        for k in ('neural', 'factlaw'):
            st, why = _combine(train_status[k], (inf or {}).get(k), RC)
            models[k] = {'status': st, 'reason': why, 'trained_this_run': train_status[k],
                         'inference_summary': ((inf or {}).get(k) or {}).get('summary')}
        rep.set(models=models, e2e=(inf or {}).get('e2e'),
                training_checks={k: ((inf or {}).get(k) or {}).get('training_check') for k in ('neural', 'factlaw')})
        if not a.skip_tests:
            try:
                rep.step('Тести', 'ok', **(step_tests(out, log) or {}))
            except Exception as e:  # noqa: BLE001
                rep.step('Тести', 'fail', error=str(e))
        st = RC.overall({k: v['status'] for k, v in models.items()})
        if st == RC.CONFIRMED and not ((inf or {}).get('e2e') or {}).get('ok'):
            st = RC.ACTIVATED
            rep.data['e2e_note'] = 'обидві моделі підтвердили inference, але наскрізну роботу AI-аналітика не підтверджено'
        rep.finish(st)
        jdump(out / 'summary.json', rep.data)
        (out / 'DONE.txt').write_text(f'{st} {rep.data["finished"]}', encoding='utf-8')
        log('ПІДСУМОК:', RC.LABELS[st], '| код', RC.to_exit(st))
        return RC.to_exit(st)

    return rep.guard(run)


if __name__ == '__main__':
    sys.exit(main())
