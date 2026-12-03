"""JuriMetrics 23.2 — навчання JM-FactLaw («обставини → стаття») на РЕАЛЬНИХ вироках і постановах ЄДРСР.

    py -3.13 scripts\\train_factlaw23.py status
    py -3.13 scripts\\train_factlaw23.py train
    py -3.13 scripts\\train_factlaw23.py auto [--categories 120 --per-class 40 --step 20]

auto: завантажує повні тексти кримінальних вироків і постанов у справах про адмінправопорушення КОЛАМИ (по step рішень
з кожної категорії ЄДРСР за коло; категорії — найпоширеніші в базі), після кожного кола перенавчає мережу. Модель
вмикається лише якщо проходить критерії (factlaw.CRITERIA). Повторний запуск продовжує з місця зупинки.
Мережа — лише офіційний сервер відкритих даних (legal22/fetch.py), пауза 2 с, зупинка на першій відмові без обходів.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from train_neural23 import _Tee, _p, _retry_locked  # noqa: E402


def plan(c, *, categories: int) -> dict:
    from jurimetrics_ai.legal23 import factlaw as fl
    from jurimetrics_ai.legal23 import neural23 as nn
    kinds = fl._criminal_admin_kinds(c.db)
    forms = nn.final_form_codes(c.db)
    if not kinds:
        return {'codes': [], 'forms': forms, 'names': {}}
    ks = ','.join('?' * len(kinds))
    fs = f" AND judgment_code IN ({','.join('?' * len(forms))})" if forms else ''
    print('Рахую кримінальні й адмінсправи з офіційним посиланням на текст (на великій базі — до хвилини)…', flush=True)
    rows = c.db.rows(f"SELECT category_code AS code, count(*) AS n FROM decisions WHERE data_level='official_metadata' "
                     f"AND doc_url IS NOT NULL AND doc_url != '' AND coalesce(reg_status,'active') != 'removed' AND owner_id IS NULL "
                     f"AND category_code IS NOT NULL AND category_code != '' AND justice_kind_code IN ({ks}){fs} "
                     f"GROUP BY 1 HAVING n >= 20 ORDER BY n DESC LIMIT ?", (*kinds, *forms, categories))
    codes = [str(r['code']) for r in rows]
    return {'codes': codes, 'forms': forms, 'names': nn.category_names(c.db, codes)}


def have_counts(c, codes, forms) -> dict:
    if not codes:
        return {}
    cs = ','.join('?' * len(codes))
    fs = f" AND judgment_code IN ({','.join('?' * len(forms))})" if forms else ''
    return {str(r['code']): int(r['n']) for r in c.db.rows(
        f"SELECT category_code AS code, count(*) AS n FROM decisions WHERE has_text=1 AND data_level='official_metadata' "
        f"AND category_code IN ({cs}){fs} GROUP BY 1", (*codes, *forms))}


def cmd_train(c, home: Path, *, max_per_class=None) -> dict:
    from jurimetrics_ai.legal23 import factlaw as fl
    from jurimetrics_ai.legal23 import neural23 as nn
    print('\nНавчання JM-FactLaw: обставини з реальних вироків / постанов → стаття з резолютивної частини…', flush=True)
    print('Прискорення numpy:', 'так' if nn._np is not None else 'ні (чистий Python — повільніше, результат той самий)')
    rep = fl.train_and_maybe_activate(c, progress=_p, max_per_class=max_per_class)
    md = fl.report_markdown(rep)
    out = home / 'reports' / 'factlaw23'
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    (out / f'factlaw23_{stamp}.md').write_text(md, encoding='utf-8')
    (out / f'factlaw23_{stamp}.json').write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    print('\n' + md)
    print(f'Звіт збережено: {out / f"factlaw23_{stamp}.md"}')
    return rep


def cmd_auto(c, home: Path, *, categories: int, per_class: int, step: int) -> dict:
    from jurimetrics_ai.legal22.fetch import DEFAULT_DELAY
    from jurimetrics_ai.legal23 import factlaw as fl
    from jurimetrics_ai.legal23 import fulltext
    pl = _retry_locked(plan, c, categories=categories)
    codes, forms, names = pl['codes'], pl['forms'] or None, pl['names']
    if not codes:
        print('У базі немає кримінальних / адмінсправ з посиланням на текст. Спершу імпортуйте метадані ЄДРСР.')
        return {'passes': []}
    passes = max(1, -(-per_class // max(1, step)))
    print(f'\n{len(codes)} категорій кримінальних і адмінсправ, до {per_class} рішень у кожній, колами по {step} '
          f'(≈ {len(codes) * step * (DEFAULT_DELAY + 0.5) / 60:.0f} хв на коло); навчання — після кожного кола.', flush=True)
    stopped, total, reports = '', 0, []
    t0 = time.time()
    try:
        for k in range(1, passes + 1):
            goal = min(per_class, step * k)
            have = _retry_locked(have_counts, c, codes, forms or [])
            todo = [(i, code, goal - have.get(code, 0)) for i, code in enumerate(codes) if goal - have.get(code, 0) > 0]
            print(f'\n══ Коло {k}/{passes}: мета {goal} рішень на категорію; завантажити {sum(n for _, _, n in todo)} ══', flush=True)
            for i, code, need in todo:
                smp = _retry_locked(fulltext.make_sample, c, category_codes=[code], n=need, seed=5231 + 1000 * k + i,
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
            print(f'\n── Навчання JM-FactLaw після кола {k} ──', flush=True)
            rep = _retry_locked(cmd_train, c, home)
            ev = rep.get('evaluation') or {}
            reports.append({'pass': k, 'model_id': rep.get('model_id'), 'activated': rep.get('activated'),
                            'n_docs': (rep.get('data') or {}).get('n_docs'), 'articles': (rep.get('data') or {}).get('classes'),
                            'accuracy': ev.get('accuracy'), 'expert_top1': (rep.get('expert_eval') or {}).get('top1')})
            print('JMF_PASS', json.dumps(reports[-1], ensure_ascii=False), flush=True)
            if stopped:
                break
    except KeyboardInterrupt:
        stopped = 'перервано користувачем (Ctrl+C) — повторний запуск продовжить'
    if stopped:
        print(f'\nЗУПИНЕНО: {stopped}. Уже отримані тексти збережено; повторний запуск продовжить.')
    return {'passes': reports, 'stopped': stopped, 'fetched': total, 'activated': bool(fl.status(c.profile_dir).get('active'))}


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
    ap = argparse.ArgumentParser(description='JuriMetrics 23.2 — навчання JM-FactLaw')
    ap.add_argument('command', choices=['status', 'train', 'auto', 'disable'])
    ap.add_argument('--profile', type=Path)
    ap.add_argument('--categories', type=int, default=120)
    ap.add_argument('--per-class', type=int, default=40)
    ap.add_argument('--step', type=int, default=20)
    ap.add_argument('--max-per-class', type=int)
    ap.add_argument('--log', type=Path)
    a = ap.parse_args(argv)
    home = a.profile or profile_root()
    from jurimetrics_ai.legal22.corpus import LegalCorpus22
    from jurimetrics_ai.legal23 import factlaw as fl
    from jurimetrics_ai.legal23 import neural23 as nn
    print(f'Профіль: {home}')
    c = LegalCorpus22(home)
    rc = 0
    if a.command == 'status':
        print('JM-FactLaw:', fl.status(home).get('note'))
    elif a.command == 'train':
        rc = 0 if cmd_train(c, home, max_per_class=a.max_per_class).get('activated') else 2
    elif a.command == 'auto':
        rc = 0 if cmd_auto(c, home, categories=a.categories, per_class=a.per_class, step=a.step).get('activated') else 2
    elif a.command == 'disable':
        nn._write_active(fl.models_root(home), None)
        print('JM-FactLaw вимкнено.')
    return rc


if __name__ == '__main__':
    raise SystemExit(main())
