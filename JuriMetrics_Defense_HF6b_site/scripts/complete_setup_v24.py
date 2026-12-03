"""JuriMetrics V24 — оркестратор повної перевірки на Windows (його викликає JURIMETRICS_COMPLETE_SETUP.bat).

Кроки: середовище → залежності → пошук БД → read-only аудит → походження даних навчання → тести → (за згодою) навчання й оцінювання →
перевірка релізу / підготовка EXE → діагностичний звіт. Користувацькі дані не видаляються; перед навчанням робиться резервна копія
моделей; нова модель активується лише якщо пройшла критерії (логіка JM-Neural/JM-FactLaw), старий active.json зберігається.
Параметри: --yes (без запитань), --no-train, --no-tests, --no-exe, --db ШЛЯХ, --out ПАПКА, --export-verified N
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
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

# V24.1: поріг береться з критеріїв активації моделей (а не окремим числом), щоб не було розбіжності 300 ≠ 500
from jurimetrics_ai.legal23.factlaw import CRITERIA as _FL_CRIT  # noqa: E402
from jurimetrics_ai.legal23.neural23 import CRITERIA as _NN_CRIT  # noqa: E402
MIN_TRAIN_DOCS = min(_NN_CRIT['min_docs'], _FL_CRIT['min_docs'])
steps: list[dict] = []


def say(msg=''):
    print(msg, flush=True)


def record(name: str, status: str, detail: str = '', **extra):
    steps.append({'step': name, 'status': status, 'detail': detail, **extra})
    mark = {'ok': 'OK  ', 'warn': 'УВАГА', 'fail': 'ПОМИЛКА', 'skip': 'ПРОПУЩЕНО'}.get(status, status)
    say(f'  [{mark}] {name}: {detail}')


def ask(prompt: str, yes: bool, default=False) -> bool:
    if yes:
        return True
    try:
        a = input(f'{prompt} [{"Y/n" if default else "y/N"}] ').strip().lower()
    except EOFError:
        return default
    return default if not a else a in ('y', 'yes', 'т', 'так', 'д', 'да')


def run(cmd, timeout=None, env=None):
    p = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=timeout, cwd=ROOT, env=env)
    return p.returncode, (p.stdout or '') + (p.stderr or '')


def profile_dir() -> Path:
    base = os.environ.get('LOCALAPPDATA') or str(Path.home() / '.local' / 'share')
    return Path(base) / 'JuriMetricsDesktop'


def step_env():
    say('\n[1/9] Середовище')
    ok = sys.version_info >= (3, 11)
    record('Python', 'ok' if ok else 'fail', f'{platform.python_version()} ({platform.system()} {platform.release()})')
    try:
        import tkinter
        record('Tkinter', 'ok', f'Tk {tkinter.TkVersion}')
    except ImportError:
        record('Tkinter', 'fail', 'відсутній — встановіть офіційний Python 3.13 з Tcl/Tk (інакше вікно не відкриється)')
    try:
        import psutil  # noqa: F401
        record('psutil', 'ok', 'є (точні CPU/RAM у Training Center)')
    except ImportError:
        record('psutil', 'warn', 'немає — Training Center покаже ресурси через запасні методи або «Немає даних»')
    try:
        import numpy
        record('numpy', 'ok', numpy.__version__)
    except ImportError:
        record('numpy', 'warn', 'немає — навчання працюватиме чистим Python (повільніше, результат той самий)')
    free = shutil.disk_usage(profile_dir().anchor or '.').free / 1e9 if profile_dir().anchor else None
    record('Вільне місце', 'ok' if (free or 99) > 5 else 'warn', f'{free:.1f} ГБ' if free else NO)


NO = 'Немає даних'


def step_db(arg_db):
    say('\n[2/9] Пошук бази корпусу')
    cands = [Path(arg_db)] if arg_db else [profile_dir() / 'corpus_v22.sqlite3']
    for c in cands:
        if c.is_file():
            record('База', 'ok', f'{c} ({c.stat().st_size / 1e9:.2f} ГБ)')
            return c
    record('База', 'fail', 'corpus_v22.sqlite3 не знайдено (вкажіть --db). Кроки, що потребують бази, пропущено.')
    return None


def step_audit(db, out, export_n):
    say('\n[3/9] Read-only аудит бази (запис у базу неможливий)')
    if not db:
        record('Аудит', 'skip', 'немає бази')
        return None
    import audit_corpus_readonly as A
    res = A.audit(db, log=lambda m: say('   · ' + m))
    (out / 'corpus_audit.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    (out / 'corpus_audit.md').write_text(A.to_markdown(res), encoding='utf-8')
    if export_n:
        res['export'] = A.export_verified(db, out / 'verified_cases_sample.jsonl', export_n)
        record('Експорт перевірених справ', 'ok', f'{res["export"]["exported"]} (PII замасковано) → {out}')
    record('Аудит', 'ok' if res.get('integrity_quick') == 'ok' else 'fail',
           f'рішень {res.get("decisions_total")}, з текстом {res.get("with_text")}, придатних до навчання {res.get("training_suitable")}, '
           f'синтетичних {res.get("synthetic_count")}, цілісність: {res.get("integrity_quick")}')
    if res.get('synthetic_count'):
        record('Синтетичні записи', 'warn', f'{res["synthetic_count"]} у базі — у production вони відсіяні, видаліть через «Якість бази даних» (після копії)')
    return res


def step_provenance(audit_res):
    say('\n[4/9] Походження даних навчання та стан моделей')
    from jurimetrics_ai.legal24 import training_center as TC
    p = profile_dir()
    info = {}
    for kind in ('neural', 'factlaw'):
        vs = TC.list_versions(p, kind)
        info[kind] = [{k: v.get(k) for k in ('model_id', 'active', 'status', 'source_policy', 'synthetic', 'n_docs', 'accuracy')} for v in vs]
        bad = [v for v in vs if v.get('source_policy') != 'official_fulltext_verified_v1']
        record(f'Моделі {kind}', 'warn' if bad else 'ok',
               f'{len(vs)} версій; без політики джерел «official_fulltext_verified_v1» (неактивні за поточних правил): {len(bad)}' if vs else 'моделей немає')
    n = (audit_res or {}).get('training_suitable')
    record('Дані для навчання', 'ok' if (n or 0) >= MIN_TRAIN_DOCS else 'warn',
           f'{n if n is not None else NO} документів (офіційні метадані + офіційний текст ≥300 симв. + відома категорія)')
    return info, n


def step_tests(skip, out):
    say('\n[5/9] Тести')
    if skip:
        record('Тести', 'skip', '--no-tests')
        return
    rc, o = run([sys.executable, '-c', 'import pytest'])
    if rc:
        record('Тести', 'skip', 'pytest не встановлено (pip install pytest) — тести не запускались')
        return
    suites = [d for d in ('tests_v24', 'tests_verified_only', 'tests_v23', 'tests_v22') if (ROOT / d).is_dir()]
    if not suites:
        record('Тести', 'skip', 'у збірці немає тестових тек (так і має бути у релізі: тести не входять до EXE/інсталятора)')
        return
    env = dict(os.environ, PYTHONUTF8='1')
    rc, o = run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', '-k', 'not perf', '--timeout=300', *suites], timeout=3600, env=env)
    if 'unrecognized arguments: --timeout' in o:
        rc, o = run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', '-k', 'not perf', *suites], timeout=3600, env=env)
    (out / 'tests_output.txt').write_text(o, encoding='utf-8')
    tail = [x for x in o.strip().splitlines() if x.strip()][-1:] or ['']
    record('Тести', 'ok' if rc == 0 else 'warn', tail[0], returncode=rc)


def backup_models(out) -> Path | None:
    src = profile_dir() / 'models'
    if not src.is_dir():
        return None
    dst = profile_dir() / 'backups' / f'models_before_train_{time.strftime("%Y%m%d_%H%M%S")}'
    shutil.copytree(src, dst)
    return dst


def step_train(n_docs, yes, no_train, out):
    say('\n[6/9] Навчання та оцінювання JM-Neural / JM-FactLaw')
    if no_train:
        record('Навчання', 'skip', '--no-train')
        return
    if n_docs is None or n_docs < MIN_TRAIN_DOCS:
        record('Навчання', 'skip', f'недостатньо верифікованих даних ({n_docs if n_docs is not None else NO} < {MIN_TRAIN_DOCS}). '
               'Система не вигадує дані: завантажте офіційні тексти (TRAIN_NEURAL_V23_WINDOWS.bat, крок fetch) і повторіть.')
        return
    say(f'  УВАГА: навчання навантажує CPU і RAM на десятки хвилин (документів: {n_docs}). Закрийте JuriMetrics. Нову модель буде '
        'активовано лише якщо вона пройде критерії; старий active.json і всі версії моделей зберігаються.')
    if not ask('  Продовжити навчання?', yes):
        record('Навчання', 'skip', 'скасовано користувачем')
        return
    b = backup_models(out)
    record('Резервна копія моделей', 'ok' if b else 'skip', str(b) if b else 'моделей ще немає')
    for kind, script in (('neural', 'train_neural23.py'), ('factlaw', 'train_factlaw23.py')):
        if not (ROOT / 'scripts' / script).is_file():
            record(f'Навчання {kind}', 'skip', f'немає scripts/{script}')
            continue
        t = time.time()
        rc, o = run([sys.executable, str(ROOT / 'scripts' / script), 'train'], timeout=6 * 3600)
        (out / f'train_{kind}.txt').write_text(o, encoding='utf-8')
        record(f'Навчання {kind}', 'ok' if rc == 0 else 'warn', f'код {rc}, {time.time() - t:.0f} с; '
               + ('модель активовано' if rc == 0 else 'модель НЕ активовано (не пройшла критерії) — див. train_*.txt; попередня лишається'))


def step_exe(no_exe, yes):
    say('\n[7/9] Реліз і EXE')
    rc, o = run([sys.executable, str(ROOT / 'scripts' / 'check_release_clean.py'), str(ROOT)]) if (ROOT / 'scripts' / 'check_release_clean.py').is_file() else (None, '')
    if rc is not None:
        record('Чистота релізу', 'warn' if rc else 'ok',
               'у теці розробки є тестові теки/фікстури — це нормально для розробки; EXE збирається БЕЗ них' if rc else 'без фікстур')
    if no_exe:
        record('EXE', 'skip', '--no-exe')
        return
    rc, _ = run([sys.executable, '-m', 'PyInstaller', '--version'])
    if rc:
        record('EXE', 'skip', 'PyInstaller не встановлено. Запустіть BUILD_JURIMETRICS_NATIVE_EXE_WINDOWS.bat (встановить сам; потрібен інтернет).')
        return
    if not ask('  Зібрати EXE зараз (кілька хвилин)?', yes):
        record('EXE', 'skip', 'скасовано')
        return
    rc, o = run([sys.executable, '-m', 'PyInstaller', '--noconfirm', '--clean', '--onefile', '--windowed', '--name', 'JuriMetricsNative',
                 '--paths', 'apps', '--add-data', f'jurimetrics_ai{os.pathsep}jurimetrics_ai', '--exclude-module', 'tests_common',
                 'native_entry.py'], timeout=3600)
    record('EXE', 'ok' if rc == 0 else 'fail', 'dist\\JuriMetricsNative.exe' if rc == 0 else o[-400:])


def step_report(out, started):
    say('\n[8/9] Діагностичний звіт')
    rep = {'generated': time.strftime('%Y-%m-%dT%H:%M:%S'), 'seconds': round(time.time() - started, 1), 'platform': platform.platform(),
           'python': sys.version, 'steps': steps}
    (out / 'diagnostic_report.json').write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding='utf-8')
    L = ['# JuriMetrics V24 — діагностичний звіт', '', f'{rep["generated"]} · {rep["platform"]}', '', '| Крок | Статус | Деталі |', '|---|---|---|']
    L += [f'| {s["step"]} | {s["status"]} | {str(s["detail"]).replace("|", "/")[:300]} |' for s in steps]
    L += ['', 'Статуси: ok — виконано; warn — виконано з застереженням; skip — не виконувалось (причина в деталях); fail — помилка.',
          'Жодного успіху не заявлено без виконаної перевірки.']
    (out / 'diagnostic_report.md').write_text('\n'.join(L), encoding='utf-8')
    record('Звіт', 'ok', str(out / 'diagnostic_report.md'))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--yes', action='store_true')
    ap.add_argument('--no-train', action='store_true')
    ap.add_argument('--no-tests', action='store_true')
    ap.add_argument('--no-exe', action='store_true')
    ap.add_argument('--db')
    ap.add_argument('--out', type=Path, default=ROOT / 'setup_results' / time.strftime('%Y%m%d_%H%M%S'))
    ap.add_argument('--export-verified', type=int, default=0)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    say('JuriMetrics V24 · повна перевірка · дані користувача не видаляються')
    step_env()
    db = step_db(a.db)
    audit_res = step_audit(db, a.out, a.export_verified)
    _, n = step_provenance(audit_res)
    step_tests(a.no_tests, a.out)
    step_train(n, a.yes, a.no_train, a.out)
    step_exe(a.no_exe, a.yes)
    step_report(a.out, t0)
    say(f'\n[9/9] Готово. Результати: {a.out}')
    return 1 if any(s['status'] == 'fail' for s in steps) else 0


if __name__ == '__main__':
    sys.exit(main())
