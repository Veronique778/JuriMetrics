"""Командний рядок автономного AI (діагностика, імпорт, запит, навчання) — для Windows .bat і перевірок.

Приклади:
  py -3.13 -m jurimetrics_ai.autonomous_engine.cli diagnose
  py -3.13 -m jurimetrics_ai.autonomous_engine.cli import D:\\data\\edrsr.csv --official
  py -3.13 -m jurimetrics_ai.autonomous_engine.cli ask "Водій відмовився від огляду, ч. 1 ст. 130 КУпАП" --demo
  py -3.13 -m jurimetrics_ai.autonomous_engine.cli train-semantic
  py -3.13 -m jurimetrics_ai.autonomous_engine.cli train-model
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def default_db() -> Path:
    """Той самий профіль, що й у настільної програми (desktop_app.runtime.profile_root)."""
    explicit = os.environ.get('JURIMETRICS_DESKTOP_HOME')
    if explicit:
        root = Path(explicit).expanduser()
    elif os.environ.get('LOCALAPPDATA') or os.environ.get('APPDATA'):
        root = Path(os.environ.get('LOCALAPPDATA') or os.environ.get('APPDATA')) / 'JuriMetricsDesktop'
    else:
        root = Path.home() / '.local' / 'share' / 'JuriMetricsDesktop'
    return root / 'autonomous_ai.sqlite3'


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding='utf-8')
        except Exception:  # noqa: BLE001
            pass
    p = argparse.ArgumentParser(prog='jurimetrics-ai', description='JuriMetrics v20 — автономний локальний юридичний AI')
    p.add_argument('--db', default=str(default_db()), help='шлях до бази autonomous_ai.sqlite3')
    sub = p.add_subparsers(dest='cmd', required=True)
    sub.add_parser('diagnose', help='перевірка компонентів')
    pi = sub.add_parser('import', help='імпорт файлу/теки/ZIP')
    pi.add_argument('path')
    pi.add_argument('--official', action='store_true', help='відкритий набір ЄДРСР з data.gov.ua (CC BY 4.0)')
    pi.add_argument('--user', type=int, default=0)
    pa = sub.add_parser('ask', help='запит до AI')
    pa.add_argument('prompt')
    pa.add_argument('--demo', action='store_true')
    pa.add_argument('--json', action='store_true')
    pa.add_argument('--user', type=int, default=0)
    pa.add_argument('--export', default='')
    sub.add_parser('train-semantic', help='навчити семантичну модель RI на вашому корпусі')
    tm = sub.add_parser('train-model', help='навчити JM-PairNet на перевіреній розмітці')
    tm.add_argument('--user', type=int, default=0)
    sub.add_parser('reindex', help='перебудувати профілі та індекси')
    pv = sub.add_parser('verify', help='встановити рівень перевірки запису (журнал змін — у відповіді)')
    pv.add_argument('case_id', type=int)
    pv.add_argument('--level', required=True, choices=['unverified', 'source_linked', 'source_checked', 'expert_verified'])
    ps = sub.add_parser('stats', help='юриметрія по базі')
    ps.add_argument('--article', default='')
    ps.add_argument('--demo', action='store_true')
    a = p.parse_args(argv)
    from . import AutonomousLegalAI
    ai = AutonomousLegalAI(a.db)
    if a.cmd == 'diagnose':
        print(json.dumps(ai.diagnose(), ensure_ascii=False, indent=2))
    elif a.cmd == 'import':
        rep = ai.importer(a.user).import_path(a.path, source_kind='official_open_data' if a.official else 'user_file',
                                              progress=lambda m: print(m, flush=True))
        print(rep.summary_uk())
        for m in rep.messages[:30]:
            print(' -', m)
        res = ai.maybe_train_semantic(progress=lambda m: print(m, flush=True))
        if res:
            print('Семантична модель:', json.dumps(res, ensure_ascii=False))
    elif a.cmd == 'ask':
        r = ai.ask(a.prompt, user_id=a.user, demo=a.demo, save=False)
        print(json.dumps(r.to_dict(), ensure_ascii=False, indent=2, default=str) if a.json else r.text)
        if a.export:
            from .reports import export
            print('Збережено:', export(r.to_dict(), a.export))
    elif a.cmd == 'train-semantic':
        print(json.dumps(ai.indexer.train_semantic(progress=lambda m: print(m, flush=True)), ensure_ascii=False, indent=2))
    elif a.cmd == 'train-model':
        from .training import train_and_evaluate
        rep = train_and_evaluate(ai.storage, ai.onto, user_id=a.user, progress=lambda m: print(m, flush=True))
        print(json.dumps({k: v for k, v in rep.items() if k != 'fit'}, ensure_ascii=False, indent=2, default=str))
    elif a.cmd == 'verify':
        before = ai.storage.get_case(a.case_id, with_text=False)
        if not before:
            print('Запис не знайдено.')
            return 1
        ai.storage.set_verification(a.case_id, a.level)
        print(f'Запис #{a.case_id} (№ {before["case_number"]}): {before["verification"]} → {a.level}')
    elif a.cmd == 'reindex':
        print('Переіндексовано:', ai.indexer.reindex_all(progress=lambda m: print(m, flush=True)))
    elif a.cmd == 'stats':
        print(json.dumps(ai.statistics(article=a.article, demo=a.demo), ensure_ascii=False, indent=2)[:20000])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
