"""JuriMetrics 23.0 — імпорт та індексація з командного рядка (той самий код, що й у програмі).

    py -3.13 scripts\\import_index_v23.py status
    py -3.13 scripts\\import_index_v23.py lawbase [--path знімок.zip|тека] [--only 2341-14 8073-10]
    py -3.13 scripts\\import_index_v23.py edrsr  edrsr_data_2026.zip            (метадані ЄДРСР; повтор — без дублікатів)
    py -3.13 scripts\\import_index_v23.py fulltexts <файл|тека|zip> [--replace]  (повні тексти + перевірка прив'язки)
    py -3.13 scripts\\import_index_v23.py process                               (обробка необроблених текстів)
    py -3.13 scripts\\import_index_v23.py catmap                                (зіставлення категорій ЄДРСР зі статтями)
    py -3.13 scripts\\import_index_v23.py archive-legacy                        (перевірена копія legacy; оригінал не змінюється)
    py -3.13 scripts\\import_index_v23.py metastats [--kind admin_offence]      (аналітика метаданих → JSON)
    py -3.13 scripts\\import_index_v23.py report [--demo]                       (науковий звіт: MD + HTML + JSON)

Профіль — %LOCALAPPDATA%\\JuriMetricsDesktop (або --profile). Закрийте програму перед великим імпортом. Мережа не
використовується (крім edrsr, якщо передано URL, — не підтримується: завантажуйте архів у програмі або браузером).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _progress(info):
    if isinstance(info, dict):
        st = info.get('stage', '')
        if 'done' in info and info.get('total'):
            print(f'\r  {st}: {info["done"]}/{info["total"]}', end='', flush=True)
        elif 'record' in info:
            print(f'\r  {st}: запис {info["record"]}', end='', flush=True)


def main(argv=None) -> int:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding='utf-8')
        except Exception:  # noqa: BLE001
            pass
    from desktop_app.runtime import profile_root
    ap = argparse.ArgumentParser(description='JuriMetrics 23 import & indexing')
    ap.add_argument('command', choices=['status', 'lawbase', 'edrsr', 'fulltexts', 'process', 'catmap', 'archive-legacy', 'metastats',
                                        'report'])
    ap.add_argument('path', nargs='?')
    ap.add_argument('--profile', type=Path)
    ap.add_argument('--path', dest='path_opt')
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--replace', action='store_true')
    ap.add_argument('--kind')
    ap.add_argument('--demo', action='store_true')
    a = ap.parse_args(argv)
    home = a.profile or profile_root()
    from jurimetrics_ai.legal22.corpus import LegalCorpus22
    from jurimetrics_ai.legal23.sources import counters
    t0 = time.time()
    c = LegalCorpus22(home)
    for n in c.db.migration_notes:
        print('Міграція:', n)
    path = a.path or a.path_opt
    if a.command == 'status':
        r = counters(c)
    elif a.command == 'lawbase':
        r = c.import_lawbase(path, only=a.only, progress=_progress)
    elif a.command == 'edrsr':
        if not path:
            ap.error('вкажіть шлях до edrsr_data_<рік>.zip')
        r = c.import_opendata(path, progress=_progress)
        r = {k: v for k, v in (r.items() if isinstance(r, dict) else vars(r).items()) if not str(k).startswith('_')}
    elif a.command == 'fulltexts':
        if not path:
            ap.error('вкажіть файл, теку або ZIP із текстами')
        r = c.import_fulltexts(path, replace=a.replace, progress=_progress)
        r['items'] = [it for it in r['items'] if it['result'] != 'linked'][:200]      # у консоль — лише проблемні
    elif a.command == 'process':
        r = c.process(progress=_progress)
    elif a.command == 'catmap':
        r = c.refresh_category_map()
    elif a.command == 'archive-legacy':
        from jurimetrics_ai.legal23.sources import archive_legacy
        r = archive_legacy(c)
    elif a.command == 'metastats':
        from jurimetrics_ai.legal23.metastats import analyze
        r = analyze(c.db, categories=[a.kind] if a.kind else None)
        out = home / 'reports' / f'metastats_{a.kind or "all"}_{time.strftime("%Y%m%d_%H%M%S")}.json'
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(r, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
        print('Збережено:', out)
        r = {'interpretation': r.get('interpretation') or r.get('status'), 'n': r['n'], 'file': str(out)}
    else:
        from jurimetrics_ai.legal23.report import build
        r = build(c, include_synthetic=a.demo)
        r.pop('text', None)
    print()
    print(json.dumps(r, ensure_ascii=False, indent=1, default=str)[:20000])
    print(f'Готово за {time.time() - t0:.1f} с. Профіль: {home}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
