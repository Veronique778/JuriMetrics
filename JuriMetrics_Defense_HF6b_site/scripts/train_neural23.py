"""JuriMetrics 23.1 — навчання власної нейромережі JM-Neural на РЕАЛЬНИХ рішеннях ЄДРСР (той самий код, що й у програмі).

    py -3.13 scripts\\train_neural23.py status                   (скільки текстів є, стан моделі)
    py -3.13 scripts\\train_neural23.py fetch [--classes 15 --per-class 60] [--yes]
                                                                (завантажити повні тексти з od.reyestr.court.gov.ua за doc_url)
    py -3.13 scripts\\train_neural23.py train                    (навчити → оцінити → увімкнути, якщо пройшла критерії)
    py -3.13 scripts\\train_neural23.py all [--yes]              (fetch + train)
    py -3.13 scripts\\train_neural23.py auto [--step 30]         (швидко: колами по step рішень + навчання після кожного кола)
    py -3.13 scripts\\train_neural23.py index                    (вектори для нових текстів)
    py -3.13 scripts\\train_neural23.py disable                  (вимкнути модель)

Профіль — %LOCALAPPDATA%\\JuriMetricsDesktop (або --profile). Закрийте програму перед запуском.
Мережа використовується лише командою fetch і лише для офіційного сервера відкритих даних (список дозволених адрес
у legal22/fetch.py): послідовно, пауза 2 с між запитами, зупинка на першій відмові сервера (403 / 429 / CAPTCHA) без
обходів. Повторний запуск продовжує з того місця, де зупинилися.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _retry_locked(fn, *args, tries: int = 40, wait: float = 30.0, sleep=time.sleep, **kw):
    """База SQLite може бути тимчасово зайнята відкритою програмою JuriMetrics (фонова обробка, аналітик). Замість
    аварійного завершення — пауза й повтор (до ~20 хв); уже завантажені тексти не втрачаються."""
    import sqlite3
    for t in range(tries):
        try:
            return fn(*args, **kw)
        except sqlite3.OperationalError as exc:
            if 'locked' not in str(exc).lower() and 'busy' not in str(exc).lower() or t == tries - 1:
                raise
            print(f'\n  база зайнята іншою програмою (відкритий JuriMetrics?) — чекаю {wait:g} с і повторюю ({t + 1}/{tries})…',
                  flush=True)
            sleep(wait)


def _p(info):
    if not isinstance(info, dict):
        return
    st = info.get('stage', '')
    if st == 'навчання':
        print(f'  епоха {info["epoch"]}/{info["max_epochs"]}: втрата train {info["train_loss"]}, val {info["val_loss"]}, '
              f'точність val {info["val_acc"]:.1%}', flush=True)
    elif 'done' in info and info.get('total'):
        print(f'\r  {st}: {info["done"]}/{info["total"]}   ', end='', flush=True)
    elif st:
        print(f'\n  {st}…', flush=True)


def cmd_status(c) -> dict:
    from jurimetrics_ai.legal23 import neural23 as nn
    rows = nn.text_counts(c.db)
    ok = [r for r in rows if r['n'] >= nn.CRITERIA['min_per_class']]
    print('\nРішення з повним текстом і офіційною категорією ЄДРСР (лише офіційні метадані, без синтетики):')
    for r in rows[:30]:
        print(f'  {r["n"]:6}  {r["code"]:>8}  {r["name"][:90]}')
    if len(rows) > 30:
        print(f'  … ще {len(rows) - 30} категорій')
    print(f'\nПридатних категорій (≥ {nn.CRITERIA["min_per_class"]} рішень): {len(ok)}; рішень у них: {sum(r["n"] for r in ok)}. '
          f'Потрібно: ≥ {nn.CRITERIA["min_classes"]} категорій і ≥ {nn.CRITERIA["min_docs"]} рішень.')
    st = nn.status(c.profile_dir)
    print('Модель:', 'УВІМКНЕНО' if st.get('classify_active') else 'не увімкнено', '—', st.get('note', ''))
    return {'counts': rows, 'status': {k: v for k, v in st.items() if k != 'meta'}}


def plan_fetch(c, *, classes: int, per_class: int) -> list[dict]:
    from jurimetrics_ai.legal23 import neural23 as nn
    have = {r['code']: r['n'] for r in nn.text_counts(c.db)}
    print('Рахую рішення без тексту з офіційним посиланням doc_url за категоріями (на великій базі — до хвилини)…', flush=True)
    forms = nn.final_form_codes(c.db)       # лише документи по суті справи: вирок / постанова / рішення
    fsql = f" AND judgment_code IN ({','.join('?' * len(forms))})" if forms else ''
    pop = c.db.rows("SELECT category_code AS code, count(*) AS n FROM decisions WHERE data_level='official_metadata' AND has_text=0 "
                    "AND doc_url IS NOT NULL AND doc_url != '' AND coalesce(reg_status,'active') != 'removed' AND owner_id IS NULL "
                    f"AND category_code IS NOT NULL AND category_code != ''{fsql} GROUP BY 1 ORDER BY n DESC", forms)
    names = nn.category_names(c.db, [r['code'] for r in pop[:classes * 3]])
    plan = []
    for r in pop:
        if len(plan) >= classes:
            break
        code = str(r['code'])
        if int(r['n']) + have.get(code, 0) < per_class:
            continue
        need = max(0, per_class - have.get(code, 0))
        plan.append({'code': code, 'name': names.get(code, ''), 'population': int(r['n']), 'have': have.get(code, 0), 'need': need,
                     'forms': forms})
    return plan


def cmd_fetch(c, *, classes: int, per_class: int, yes: bool) -> dict:
    from jurimetrics_ai.legal22.fetch import DEFAULT_DELAY, MAX_TEXTS_PER_RUN
    from jurimetrics_ai.legal23.fulltext import make_sample, run_queue
    plan = plan_fetch(c, classes=classes, per_class=per_class)
    total = sum(p['need'] for p in plan)
    print(f'\nПлан: {len(plan)} категорій × до {per_class} рішень. Уже є текстів: {sum(p["have"] for p in plan)}; '
          f'завантажити: {total}.')
    for p in plan:
        print(f'  {p["code"]:>8}  є {p["have"]:4}  треба {p["need"]:4}  (у базі без тексту: {p["population"]})  {p["name"][:70]}')
    if not total:
        print('Завантажувати нічого не потрібно.')
        return {'fetched': 0, 'plan': plan}
    eta = total * (DEFAULT_DELAY + 0.8) / 60
    print(f'\nДжерело: офіційний сервер відкритих даних ЄДРСР od.reyestr.court.gov.ua (посилання doc_url з метаданих ДСА). '
          f'Приблизний час: {eta:.0f} хв (пауза {DEFAULT_DELAY:g} с між запитами).')
    if not yes:
        ans = input('Почати завантаження? [Y/N]: ').strip().lower()
        if ans not in ('y', 'yes', 'т', 'так', 'д', 'да'):
            print('Скасовано.')
            return {'fetched': 0, 'plan': plan, 'cancelled': True}
    fetched, stopped = 0, ''
    t0 = time.time()
    try:
        for i, p in enumerate(plan):
            left = p['need']
            if left <= 0:
                continue
            smp = make_sample(c, category_codes=[p['code']], n=left, seed=2311 + i, judgment_codes=p.get('forms') or None)
            print(f'\n[{i + 1}/{len(plan)}] {p["code"]} {p["name"][:60]} — вибірка {smp["sample_id"]}: {smp["n"]} рішень', flush=True)
            while left > 0:
                r = run_queue(c, smp['sample_id'], limit=min(left, MAX_TEXTS_PER_RUN), progress=_p)
                fetched += int(r.get('fetched') or 0)
                print(f'\n  отримано {r.get("fetched", 0)} (перевірено реквізити: {r.get("verified_links", 0)}, у карантині: '
                      f'{r.get("quarantined", 0)}); усього за сеанс: {fetched}; минуло {(time.time() - t0) / 60:.1f} хв', flush=True)
                if r.get('stopped'):
                    stopped = r['stopped']
                    break
                if not r.get('requested'):
                    break
                left -= int(r.get('requested') or 0)
            if stopped:
                break
    except KeyboardInterrupt:
        stopped = 'перервано користувачем (Ctrl+C) — повторний запуск продовжить'
    if stopped:
        print(f'\nЗУПИНЕНО: {stopped}. Уже отримані тексти збережено; повторіть пізніше — програма продовжить.')
    return {'fetched': fetched, 'stopped': stopped, 'plan': plan}


def cmd_auto(c, home: Path, *, classes: int, per_class: int, step: int, max_per_class: int | None) -> dict:
    """Швидкий режим: тексти завантажуються КОЛАМИ (по ``step`` рішень з кожної категорії за коло), а після кожного кола
    мережа перенавчається. Перша модель, що проходить критерії, вмикається вже після першого кола; наступні кола
    додають дані й замінюють модель кращою (кожна модель окремо проходить ті самі критерії)."""
    from jurimetrics_ai.legal22.fetch import DEFAULT_DELAY
    from jurimetrics_ai.legal23 import fulltext
    from jurimetrics_ai.legal23 import neural23 as nn
    plan = plan_fetch(c, classes=classes, per_class=per_class)
    if not plan:
        print('Немає категорій з достатньою кількістю рішень для завантаження.')
        return {'passes': 0}
    forms = plan[0].get('forms') or None
    codes = [p['code'] for p in plan]
    names = {p['code']: p['name'] for p in plan}
    passes = max(1, -(-per_class // max(1, step)))
    print(f'\nШвидкий режим: {len(plan)} категорій, до {per_class} рішень у кожній, колами по {step} '
          f'(≈ {len(plan) * step * (DEFAULT_DELAY + 0.5) / 60:.0f} хв на коло); навчання — після кожного кола.')
    stopped, total, reports = '', 0, []
    t0 = time.time()
    try:
        for k in range(1, passes + 1):
            goal = min(per_class, step * k)
            have = {r['code']: r['n'] for r in _retry_locked(nn.text_counts, c.db)}
            todo = [(i, code, goal - have.get(code, 0)) for i, code in enumerate(codes) if goal - have.get(code, 0) > 0]
            print(f'\n══ Коло {k}/{passes}: мета {goal} рішень на категорію; завантажити {sum(n for _, _, n in todo)} ══', flush=True)
            for i, code, need in todo:
                smp = _retry_locked(fulltext.make_sample, c, category_codes=[code], n=need, seed=2311 + 1000 * k + i,
                                    judgment_codes=forms)
                if not smp['n']:
                    continue
                r = _retry_locked(fulltext.run_queue, c, smp['sample_id'], limit=need, progress=_p)
                total += int(r.get('fetched') or 0)
                print(f'\n  {code} {names.get(code, "")[:50]}: +{r.get("fetched", 0)}; за сеанс {total}; '
                      f'минуло {(time.time() - t0) / 60:.1f} хв', flush=True)
                if r.get('stopped'):
                    stopped = r['stopped']
                    break
            print(f'\n── Навчання після кола {k} ──', flush=True)
            rep = _retry_locked(cmd_train, c, home, max_per_class=max_per_class)
            reports.append({'pass': k, 'model_id': rep.get('model_id'), 'activated': rep.get('activated'),
                            'accuracy': (rep.get('evaluation') or {}).get('accuracy')})
            print('JMN_PASS', json.dumps(reports[-1], ensure_ascii=False), flush=True)
            if stopped:
                break
    except KeyboardInterrupt:
        stopped = 'перервано користувачем (Ctrl+C) — повторний запуск продовжить'
    if stopped:
        print(f'\nЗУПИНЕНО: {stopped}. Уже отримані тексти збережено; повторний запуск продовжить.')
    st = nn.status(c.profile_dir)
    return {'passes': reports, 'stopped': stopped, 'fetched': total, 'activated': bool(st.get('classify_active'))}


def cmd_train(c, home: Path, *, max_per_class: int | None) -> dict:
    from jurimetrics_ai.legal23 import neural23 as nn
    print('\nНавчання JM-Neural на реальних рішеннях (мітки — офіційні категорії ЄДРСР)…', flush=True)
    print('Прискорення numpy:', 'так' if nn._np is not None else 'ні (чистий Python — повільніше, але результат той самий)')
    rep = nn.train_and_maybe_activate(c, progress=_p, max_per_class=max_per_class)
    md = nn.report_markdown(rep)
    out = home / 'reports' / 'neural23'
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    (out / f'neural23_{stamp}.md').write_text(md, encoding='utf-8')
    (out / f'neural23_{stamp}.json').write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    print('\n' + md)
    print(f'Звіт збережено: {out / f"neural23_{stamp}.md"}')
    return rep


class _Tee:
    """Вивід одночасно в консоль і в файл журналу (--log), щоб хід навчання можна було переглянути пізніше."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            try:
                s.write(data)
                s.flush()
            except Exception:  # noqa: BLE001
                pass
        return len(data)

    def flush(self):
        for s in self.streams:
            try:
                s.flush()
            except Exception:  # noqa: BLE001
                pass


def main(argv=None) -> int:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding='utf-8')
        except Exception:  # noqa: BLE001
            pass
    if argv is None and '--log' in sys.argv:
        i = sys.argv.index('--log')
        if i + 1 < len(sys.argv):
            lp = Path(sys.argv[i + 1])
            lp.parent.mkdir(parents=True, exist_ok=True)
            fh = open(lp, 'a', encoding='utf-8', buffering=1)
            fh.write(f'\n===== {time.strftime("%Y-%m-%d %H:%M:%S")} {" ".join(sys.argv[1:])} =====\n')
            sys.stdout = _Tee(sys.stdout, fh)
            sys.stderr = _Tee(sys.stderr, fh)
    from desktop_app.runtime import profile_root
    ap = argparse.ArgumentParser(description='JuriMetrics 23.1 — навчання нейромережі JM-Neural')
    ap.add_argument('command', choices=['status', 'fetch', 'train', 'all', 'auto', 'index', 'disable'])
    ap.add_argument('--step', type=int, default=30, help='auto: скільки рішень з кожної категорії за одне коло')
    ap.add_argument('--profile', type=Path)
    ap.add_argument('--classes', type=int, default=15)
    ap.add_argument('--per-class', type=int, default=60)
    ap.add_argument('--max-per-class', type=int)
    ap.add_argument('--yes', action='store_true', help='не питати підтвердження перед завантаженням')
    ap.add_argument('--log', type=Path, help='дублювати вивід у файл журналу')
    a = ap.parse_args(argv)
    home = a.profile or profile_root()
    from jurimetrics_ai.legal22.corpus import LegalCorpus22
    from jurimetrics_ai.legal23 import neural23 as nn
    print(f'Профіль: {home}')
    c = LegalCorpus22(home)
    for n in c.db.migration_notes:
        print('Міграція:', n)
    rc = 0
    if a.command == 'status':
        cmd_status(c)
    elif a.command == 'fetch':
        cmd_fetch(c, classes=a.classes, per_class=a.per_class, yes=a.yes)
        cmd_status(c)
    elif a.command == 'train':
        rep = cmd_train(c, home, max_per_class=a.max_per_class)
        rc = 0 if rep.get('activated') else 2
    elif a.command == 'all':
        cmd_fetch(c, classes=a.classes, per_class=a.per_class, yes=a.yes)
        cmd_status(c)
        rep = cmd_train(c, home, max_per_class=a.max_per_class)
        rc = 0 if rep.get('activated') else 2
    elif a.command == 'auto':
        r = cmd_auto(c, home, classes=a.classes, per_class=a.per_class, step=a.step, max_per_class=a.max_per_class)
        rc = 0 if r.get('activated') else 2
    elif a.command == 'index':
        print(json.dumps(nn.index_embeddings(c, progress=_p), ensure_ascii=False))
    elif a.command == 'disable':
        print('Модель вимкнено.' if nn.disable(home) else 'Увімкненої моделі не було.')
    return rc


if __name__ == '__main__':
    raise SystemExit(main())
