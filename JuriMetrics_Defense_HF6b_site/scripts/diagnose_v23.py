"""JuriMetrics 23.0 — діагностика баз даних (ЛИШЕ ЧИТАННЯ). Нічого не змінює, не друкує тексти рішень і персональні дані.

    py -3.13 scripts\\diagnose_v23.py                      (профіль %LOCALAPPDATA%\\JuriMetricsDesktop)
    py -3.13 scripts\\diagnose_v23.py --profile D:\\JM --output звіт.txt --json звіт.json

Доповнює аудит v22.1.1 (scripts/audit_data_flow.py) перевірками v23: схема 5, нормативна база, повні тексти й перевірки
прив'язки, зіставлення категорій зі статтями, архів legacy, що саме побачить AI-аналітик у строгому режимі.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from audit_data_flow import default_profile, format_report, run  # noqa: E402


def _q(con, sql, args=()):
    try:
        row = con.execute(sql, args).fetchone()
        return row[0] if row else None
    except sqlite3.Error:
        return None


def _d(con, sql):
    try:
        return dict(con.execute(sql).fetchall())
    except sqlite3.Error:
        return None


def v23_checks(profile: Path) -> dict:
    p = profile / 'corpus_v22.sqlite3'
    out = {'corpus_file': str(p), 'exists': p.is_file()}
    if not p.is_file():
        return out
    con = sqlite3.connect(p.resolve().as_uri() + '?mode=ro', uri=True, timeout=10)
    try:
        con.execute('PRAGMA query_only=ON')
        out['schema_version'] = _q(con, "SELECT value FROM schema_meta WHERE key='schema_version'")
        out['official_metadata'] = _q(con, "SELECT count(*) FROM decisions WHERE data_level='official_metadata'")
        out['strict_mode_eligible'] = _q(con, "SELECT count(*) FROM decisions WHERE data_level='official_metadata' "
                                              "AND coalesce(reg_status,'active') != 'removed'")
        out['official_fulltext'] = _q(con, "SELECT count(*) FROM decisions WHERE data_level='official_metadata' AND has_text=1")
        out['by_text_level'] = _d(con, "SELECT text_level, count(*) FROM decisions WHERE data_level='official_metadata' GROUP BY 1")
        out['with_doc_url'] = _q(con, "SELECT count(*) FROM decisions WHERE data_level='official_metadata' AND doc_url LIKE 'http%'")
        out['category_dictionary'] = _q(con, "SELECT count(*) FROM dictionaries WHERE kind='cause_categories'")
        out['norm_category_map'] = _q(con, 'SELECT count(*) FROM norm_category_map WHERE confirmed >= 0')
        out['norm_category_map_by_method'] = _d(con, 'SELECT method, count(*) FROM norm_category_map GROUP BY 1')
        out['legal_acts_with_text'] = _q(con, 'SELECT count(*) FROM legal_acts WHERE has_text=1')
        out['legal_articles'] = _q(con, 'SELECT count(*) FROM legal_articles')
        out['decision_legal_references'] = _q(con, 'SELECT count(*) FROM decision_legal_references')
        out['text_link_checks'] = _d(con, 'SELECT status, count(*) FROM text_link_checks GROUP BY 1')
        # доопрацювання 2026-11-09: тексти в карантині (до ручної перевірки не використовуються); у старих базах таблиці ще немає
        out['text_quarantine'] = _d(con, 'SELECT status, count(*) FROM text_quarantine GROUP BY 1')
        out['legacy_archived'] = _q(con, "SELECT value FROM schema_meta WHERE key='legacy_archived'")
        try:
            out['fulltext_import_jobs'] = [dict(zip(('id', 'status', 'linked', 'duplicates', 'errors', 'warnings'), r)) for r in con.execute(
                "SELECT id, status, inserted, duplicates, errors, warnings FROM import_jobs WHERE kind='fulltext' ORDER BY id DESC LIMIT 5")]
        except sqlite3.Error:
            out['fulltext_import_jobs'] = None
    finally:
        con.close()
    du = shutil.disk_usage(str(profile))
    out['disk_free_gb'] = round(du.free / 1e9, 2)
    arch = profile / 'archive'
    out['legacy_archives'] = sorted(str(x) for x in arch.glob('legacy_*')) if arch.is_dir() else []
    return out


def format_v23(v: dict) -> str:
    L = ['', '=== ПЕРЕВІРКИ v23.0 ===', f'Файл корпусу, з якого читає програма: {v["corpus_file"]}']
    if not v.get('exists'):
        return '\n'.join(L + ['Файл корпусу не знайдено.']) + '\n'
    labels = [('schema_version', 'Версія схеми (5 — v23; 4 — до першого запуску v23)'),
              ('official_metadata', 'Офіційних метаданих ЄДРСР'), ('strict_mode_eligible', 'Доступно AI-аналітику в строгому режимі'),
              ('official_fulltext', 'Офіційних записів із повним текстом'), ('with_doc_url', 'З офіційним посиланням на текст (doc_url)'),
              ('category_dictionary', 'Категорій у довіднику cause_categories'), ('norm_category_map', 'Зіставлень «стаття → категорія»'),
              ('legal_acts_with_text', 'Актів нормативної бази з текстом'), ('legal_articles', 'Статей нормативної бази'),
              ('decision_legal_references', 'Посилань рішень на норми (з текстів)'), ('disk_free_gb', 'Вільно на диску, ГБ')]
    for k, lbl in labels:
        L.append(f'  {lbl}: {v.get(k) if v.get(k) is not None else "— (таблиці ще немає: запустіть v23 один раз)"}')
    for k, lbl in (('by_text_level', 'Рівні текстів'), ('norm_category_map_by_method', 'Зіставлення за методом'),
                   ('text_link_checks', 'Перевірки прив\'язки текстів'),
                   ('text_quarantine', 'Карантин текстів (pending — не використовуються до ручної перевірки)')):
        if v.get(k) is not None:
            L.append(f'  {lbl}: {json.dumps(v[k], ensure_ascii=False)}')
    L.append(f'  Архів legacy: {v.get("legacy_archived") or "ще не створено"}')
    if v.get('official_metadata') and not v.get('official_fulltext'):
        L.append('ВИСНОВОК: є лише метадані. Пошук і статистика метаданих працюють; факти, докази й результати справ з\'являться після '
                 'імпорту повних текстів («Повні тексти» або IMPORT_AND_INDEX_V23_WINDOWS.bat fulltexts <тека>).')
    if v.get('category_dictionary') and not v.get('norm_category_map'):
        L.append('УВАГА: довідник категорій є, але зіставлень зі статтями немає — відкрийте «Нормативна база» → «Імпортувати вбудований '
                 'знімок» (або IMPORT_AND_INDEX_V23_WINDOWS.bat lawbase).')
    return '\n'.join(L) + '\n'


def main(argv=None) -> int:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding='utf-8')
        except Exception:  # noqa: BLE001
            pass
    ap = argparse.ArgumentParser(description='JuriMetrics 23 read-only diagnostics')
    ap.add_argument('--profile', type=Path, default=default_profile())
    ap.add_argument('--output', type=Path)
    ap.add_argument('--json', type=Path)
    a = ap.parse_args(argv)
    base = run(a.profile)
    v = v23_checks(a.profile)
    text = format_report(base) + format_v23(v)
    print(text)
    if a.output:
        a.output.write_text(text, encoding='utf-8')
    if a.json:
        a.json.write_text(json.dumps({'v22': base, 'v23': v}, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    return 0


if __name__ == '__main__':
    sys.exit(main())
